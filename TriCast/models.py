import torch
import torch.nn as nn
import torch.nn.functional as F
import functions as fn
import copy
from torch_cluster import random_walk
import numpy as np

use_cuda = True
device = torch.device("cuda:0" if use_cuda and torch.cuda.is_available() else "cpu")
fn.set_seed(seed=2023, flag=True)


class FC(nn.Module):
    def __init__(self, input_dims, units, activations):
        super(FC, self).__init__()
        self.units = units
        self.activations = activations
        self.linear = nn.Linear(input_dims, units)

    def forward(self, inputs):
        x = self.linear(inputs)
        if self.activations is not None:
            x = self.activations(x)
        return x


class MultiHeadAttentionBlock(nn.Module):

    def __init__(self, K, d, input_dim, output_dim):
        super(MultiHeadAttentionBlock, self).__init__()
        D = K * d
        self.K = K
        self.d = d
        self.FC_q = FC(input_dims=11, units=D, activations=F.relu)
        self.FC_k = FC(input_dims=11, units=D, activations=F.relu)
        self.FC_v = FC(input_dims=11, units=D, activations=F.relu)
        self.FC = FC(input_dims=D, units=11, activations=F.relu)

    def forward(self, Q, K, batch_size):
        query = self.FC_q(Q)
        key = self.FC_k(K)
        value = self.FC_v(K)

        query = torch.cat(torch.split(query, self.d, dim=-1), dim=0)
        key = torch.cat(torch.split(key, self.d, dim=-1), dim=0)
        value = torch.cat(torch.split(value, self.d, dim=-1), dim=0)

        attention = torch.matmul(query, key.transpose(2, 3))
        attention /= (self.d ** 0.5)
        attention_weights = F.softmax(attention, dim=-1)
        result = torch.matmul(attention_weights, value)

        result = torch.cat(torch.split(result, batch_size, dim=0), dim=-1)
        result = self.FC(result)

        return result, attention_weights


class InducedSetAttention(nn.Module):

    def __init__(self, K, d, set_dim):
        super(InducedSetAttention, self).__init__()
        D = K * d
        self.d = d
        self.K = K
        self.set_dim = set_dim
        self.I = nn.Parameter(torch.Tensor(1, 1, set_dim, 11))
        nn.init.xavier_uniform_(self.I)
        self.mab0 = MultiHeadAttentionBlock(K, d, 11, 11)
        self.mab1 = MultiHeadAttentionBlock(K, d, 11, 11)

    def forward(self, X):
        batch_size = X.shape[0]
        X = X.reshape(batch_size, -1, 11)
        X = X.unsqueeze(1)

        I = self.I.repeat(batch_size, 1, 1, 1)
        H, attn_weights_0 = self.mab0(I, X, batch_size)
        result, attn_weights_1 = self.mab1(X, H, batch_size)
        result = result.squeeze(1)

        return result, attn_weights_0, attn_weights_1


class Chomp1d(nn.Module):
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size]


class CausalTemporalBlock(nn.Module):


    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(CausalTemporalBlock, self).__init__()
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        self.net = nn.Sequential(
            self.conv1, self.chomp1, self.relu1, self.dropout1,
            self.conv2, self.chomp2, self.relu2, self.dropout2
        )
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TACT(nn.Module):


    def __init__(self, num_inputs, num_channels, kernel_size=2, dropout=0.2):
        super(TACT, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i - 1]
            out_channels = num_channels[i]
            layers += [CausalTemporalBlock(in_channels, out_channels, kernel_size,
                                           stride=1, dilation=dilation_size,
                                           padding=(kernel_size - 1) * dilation_size,
                                           dropout=dropout)]
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        # x shape: [batch, seq, feature]
        x = x.transpose(1, 2)  # Convert to [batch, feature, seq]
        x = self.network(x)
        x = x.transpose(1, 2)  # Convert back to [batch, seq, feature]
        return x


class SAGE(nn.Module):


    def __init__(self, seq_length, kcnn=2):
        super(SAGE, self).__init__()
        self.seq_length = seq_length
        self.kcnn = kcnn
        self.output_dim = seq_length - kcnn + 1

        # Spatial convolution for feature extraction
        self.spatial_conv = nn.Conv2d(1, 1, (kcnn, 2))

        # Induced set attention layers for semantic encoding
        self.semantic_attention1 = InducedSetAttention(K=11, d=1, set_dim=32)
        self.semantic_attention2 = InducedSetAttention(K=11, d=1, set_dim=32)

        # Feature projection layers
        self.feature_proj1 = nn.Linear(in_features=self.output_dim, out_features=self.output_dim)
        self.feature_proj2 = nn.Linear(in_features=self.output_dim, out_features=self.output_dim)

        self.dropout = nn.Dropout(p=0.5)
        self.activation = nn.LeakyReLU()
        self.alpha = 0.5  # Fusion coefficient

    def forward(self, features):

        b, n, s, _ = features.shape

        # Spatial convolution
        data = features.reshape(b * n, s, -1).unsqueeze(1)
        h_conv = self.spatial_conv(data)
        h_conv = h_conv.squeeze().reshape(b, n, -1)

        # First semantic attention layer
        h1, attn_w_01, attn_w_11 = self.semantic_attention1(h_conv)
        z1 = self.dropout(self.activation(self.feature_proj1(h1)))

        # Second semantic attention layer
        h2, attn_w_02, attn_w_12 = self.semantic_attention2(z1)
        z2 = self.dropout(self.activation(self.feature_proj2(h2)))

        # Multi-level feature fusion
        inner_fusion = (1 - self.alpha) * z1 + self.alpha * h_conv
        outer_fusion = (1 - self.alpha) * z2 + self.alpha * inner_fusion

        return outer_fusion, (attn_w_01, attn_w_11, attn_w_02, attn_w_12)


class PEM(nn.Module):


    def __init__(self, a_sparse, seq_length, walk_length=5):
        super(PEM, self).__init__()
        self.seq_length = seq_length
        self.walk_length = walk_length
        self.a_sparse = a_sparse
        self.nodes = a_sparse.shape[0]
        self.device = device

        # Random walk components for price influence propagation
        self.price_transform = nn.Linear(seq_length, seq_length)
        self.price_attention = nn.Linear(seq_length, seq_length)

        # Initialize random walk adjacency matrix
        self.rw_adj = None
        self._create_random_walk_matrix()

    def _create_random_walk_matrix(self):

        indices = self.a_sparse.indices()
        row, col = indices[0].to(self.device), indices[1].to(self.device)

        # Generate random walks from each node
        start = torch.arange(self.nodes, device=self.device)
        walk = random_walk(row, col, start, walk_length=self.walk_length)

        # Build random walk adjacency matrix
        self.rw_adj = torch.zeros((self.nodes, self.nodes), device=self.device)
        self.rw_adj = torch.scatter(self.rw_adj, 1, walk, 1).to_sparse()

        # Normalize by degree
        degree = torch.sparse.sum(self.rw_adj, dim=1).to_dense()
        degree = torch.pow(degree, -1)
        degree[torch.isinf(degree)] = 0
        D_inverse = torch.diag(degree, diagonal=0).to_sparse()

        self.rw_adj = torch.sparse.mm(D_inverse, self.rw_adj)

    def forward(self, occupancy, price):

        batch_size = occupancy.size(0)

        # Modulate occupancy (additive adjustment)
        occ_enhanced = []
        for i in range(batch_size):
            current_occ = occupancy[i]
            rw_occ = torch.matmul(self.rw_adj.to_dense(), current_occ)
            attn_weights = torch.sigmoid(self.price_attention(rw_occ))
            transformed = self.price_transform(rw_occ)
            enhanced = current_occ + attn_weights * transformed
            occ_enhanced.append(enhanced)

        # Modulate price (multiplicative adjustment)
        prc_enhanced = []
        for i in range(batch_size):
            current_prc = price[i]
            rw_prc = torch.matmul(self.rw_adj.to_dense(), current_prc)
            attn_weights = torch.sigmoid(self.price_attention(rw_prc))
            transformed = self.price_transform(rw_prc)
            enhanced = current_prc * (1 + attn_weights * transformed)
            prc_enhanced.append(enhanced)

        return torch.stack(occ_enhanced), torch.stack(prc_enhanced)


class TriCast(nn.Module):


    def __init__(self, a_sparse, seq=12, kcnn=2, k=6, m=2, walk_length=5):
        super(TriCast, self).__init__()
        self.feature = seq
        self.seq = seq - kcnn + 1
        self.m = m
        self.nodes = a_sparse.shape[0]
        self.device = device

        # Module 1: PEM - Price Elasticity Modulator
        self.pem = PEM(a_sparse.to(device), seq, walk_length)

        # Module 2: SAGE - Semantic-Aware Graph Encoder
        self.sage = SAGE(seq, kcnn)

        # Module 3: TACT - Temporal Alignment with Causal Transformation
        num_channels = [m, m]
        self.tact = TACT(
            num_inputs=m,
            num_channels=num_channels,
            kernel_size=3,
            dropout=0.2
        )

        # Prediction head with attention mechanism
        self.fc1 = nn.Linear(in_features=self.seq - 1, out_features=k)
        self.fc2 = nn.Linear(in_features=k, out_features=m)
        self.fc3 = nn.Linear(in_features=k + m, out_features=1)

        self.dropout = nn.Dropout(p=0.5)

    def forward(self, occ, prc):

        b, n, s = occ.shape

        # Step 1: Price Elasticity Modulation (PEM)
        occ_modulated, prc_modulated = self.pem(occ, prc)

        # Stack features for spatial encoding
        stacked_features = torch.stack([occ_modulated, prc_modulated], dim=3)

        # Step 2: Semantic-Aware Graph Encoding (SAGE)
        spatial_encoded, attention_weights = self.sage(stacked_features)

        # Step 3: Temporal Alignment with Causal Transformation (TACT)
        spatial_encoded = spatial_encoded.view(b * n, self.seq)
        # Duplicate for TACT input (simulating multi-channel temporal input)
        x = torch.stack([spatial_encoded, spatial_encoded], dim=2)
        temporal_features = self.tact(x)

        # Temporal attention mechanism
        ht = temporal_features[:, -1, :]  # Last timestep
        hw = temporal_features[:, :-1, :]  # Historical window
        hw = torch.transpose(hw, 1, 2)

        Hc = self.fc1(hw)
        Hn = self.fc2(Hc)
        ht = torch.unsqueeze(ht, dim=2)

        # Attention-based aggregation
        a = torch.bmm(Hn, ht)
        a = torch.sigmoid(a)
        a = torch.transpose(a, 1, 2)
        vt = torch.matmul(a, Hc)

        # Final prediction
        ht = torch.transpose(ht, 1, 2)
        hx = torch.cat((vt, ht), dim=2)
        y = self.fc3(hx)
        y = y.view(b, n)

        return y, attention_weights