"""
Dynamic Graph Encoder
=====================
Graph Convolutional Network with learnable adjacency matrix
and dual attention (spatial + frequency) for EEG channels.

Supports 14-channel (PHYMER/Emotiv), 32-channel (MultiPhysio-HRC),
and 62-channel (SEED-VII) EEG montages.

Inspired by: DAMGCN (Chen et al. 2024, 99.42% on SEED)
             DGCNN (Song et al. 2020)
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConvLayer(nn.Module):
    """Single graph convolution layer: X' = σ(A · X · W + b)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.bias = nn.Parameter(torch.FloatTensor(out_features)) if bias else None
        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Node features (batch, num_nodes, in_features)
            adj: Adjacency matrix (batch, num_nodes, num_nodes) or (num_nodes, num_nodes)
        Returns:
            Updated node features (batch, num_nodes, out_features)
        """
        support = torch.matmul(x, self.weight)  # (batch, N, out)
        if adj.dim() == 2:
            adj = adj.unsqueeze(0)  # (1, N, N)
        output = torch.bmm(adj.expand(x.size(0), -1, -1), support)  # (batch, N, out)
        if self.bias is not None:
            output = output + self.bias
        return output


class SpatialAttention(nn.Module):
    """Attention over EEG channels — learns which brain regions matter most."""

    def __init__(self, node_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(node_dim, node_dim),
            nn.Tanh(),
            nn.Linear(node_dim, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, num_nodes, dim)
        Returns:
            weighted: (batch, dim) — attention-pooled graph embedding
            weights: (batch, num_nodes) — per-channel attention weights
        """
        scores = self.attn(x).squeeze(-1)       # (batch, N)
        weights = F.softmax(scores, dim=-1)      # (batch, N)
        weighted = torch.bmm(
            weights.unsqueeze(1), x
        ).squeeze(1)                             # (batch, dim)
        return weighted, weights


class FrequencyAttention(nn.Module):
    """Attention over frequency bands — learns which EEG bands matter most."""

    def __init__(self, num_bands: int = 5, band_dim: int = 1):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(band_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 1, bias=False),
        )
        self.num_bands = num_bands

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, num_bands, band_dim) — per-band features
        Returns:
            weighted: (batch, band_dim)
            weights: (batch, num_bands)
        """
        scores = self.attn(x).squeeze(-1)
        weights = F.softmax(scores, dim=-1)
        weighted = torch.bmm(weights.unsqueeze(1), x).squeeze(1)
        return weighted, weights


class DynamicGraphEncoder(nn.Module):
    """
    Dynamic Graph Convolutional Network for EEG signals.

    Key features:
    - Learnable adjacency matrix (discovers channel correlations)
    - 3 GCN layers with residual connections
    - Dual attention: spatial (channels) + frequency (bands)
    - Graph-level readout via attention pooling
    """

    def __init__(
        self,
        num_channels: int = 62,
        node_feature_dim: int = 5,  # e.g. 5 band DE features per channel
        hidden_dim: int = 128,
        num_gcn_layers: int = 3,
        dropout: float = 0.3,
        learnable_adjacency: bool = True,
        use_dual_attention: bool = True,
        num_frequency_bands: int = 5,
    ):
        super().__init__()
        self.num_channels = num_channels
        self.hidden_dim = hidden_dim
        self.use_dual_attention = use_dual_attention

        # ── Learnable adjacency matrix ──
        if learnable_adjacency:
            # Initialise as identity + small noise (will be learned)
            init_adj = torch.eye(num_channels) + 0.1 * torch.randn(num_channels, num_channels)
            self.adjacency = nn.Parameter(init_adj)
        else:
            self.register_buffer("adjacency", torch.eye(num_channels))

        # ── GCN layers with residual connections ──
        dims = [node_feature_dim] + [hidden_dim] * num_gcn_layers
        self.gcn_layers = nn.ModuleList()
        self.gcn_norms = nn.ModuleList()
        self.gcn_projections = nn.ModuleList()  # For residual when dims differ

        for i in range(num_gcn_layers):
            self.gcn_layers.append(GraphConvLayer(dims[i], dims[i + 1]))
            self.gcn_norms.append(nn.LayerNorm(dims[i + 1]))
            if dims[i] != dims[i + 1]:
                self.gcn_projections.append(nn.Linear(dims[i], dims[i + 1]))
            else:
                self.gcn_projections.append(nn.Identity())

        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

        # ── Dual attention ──
        self.spatial_attention = SpatialAttention(hidden_dim)
        if use_dual_attention:
            self.frequency_attention = FrequencyAttention(
                num_bands=num_frequency_bands, band_dim=hidden_dim
            )

        # ── Final projection ──
        out_dim = hidden_dim * 2 if use_dual_attention else hidden_dim
        self.output_proj = nn.Sequential(
            nn.Linear(out_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def _get_normalised_adjacency(self) -> torch.Tensor:
        """Normalise the adjacency matrix (symmetry + row-normalisation)."""
        # Make symmetric
        adj = (self.adjacency + self.adjacency.T) / 2.0
        # ReLU to ensure non-negative
        adj = F.relu(adj)
        # Add self-loops
        adj = adj + torch.eye(self.num_channels, device=adj.device)
        # Row normalisation: D^{-1/2} A D^{-1/2}
        degree = adj.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        d_inv_sqrt = torch.pow(degree, -0.5)
        adj = adj * d_inv_sqrt * d_inv_sqrt.T
        return adj

    def forward(
        self,
        node_features: torch.Tensor,
        return_attention: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            node_features: (batch, num_channels, node_feature_dim)
                           e.g. 5 DE band features per channel
            return_attention: Whether to return attention weights

        Returns:
            Dict with:
                'embedding': (batch, hidden_dim) — graph-level embedding
                'adjacency': (num_channels, num_channels) — learned adjacency
                'spatial_attention': (batch, num_channels) — per-channel weights
                'frequency_attention': (batch, num_bands) — per-band weights
        """
        adj = self._get_normalised_adjacency()
        x = node_features  # (batch, N, F)

        # GCN layers with residual
        for i, (gcn, norm, proj) in enumerate(
            zip(self.gcn_layers, self.gcn_norms, self.gcn_projections)
        ):
            residual = proj(x)
            x = gcn(x, adj)
            x = norm(x)
            x = self.activation(x)
            x = self.dropout(x)
            x = x + residual  # Residual connection

        # Spatial attention readout
        spatial_embed, spatial_weights = self.spatial_attention(x)

        result = {"adjacency": adj.detach()}

        if self.use_dual_attention:
            # Frequency attention: reshape to (batch, bands, hidden_dim)
            # Treat groups of features as "bands" for attention
            n_bands = min(5, x.shape[1])
            band_size = x.shape[1] // n_bands
            band_features = []
            for b in range(n_bands):
                start = b * band_size
                end = start + band_size if b < n_bands - 1 else x.shape[1]
                band_feat = x[:, start:end, :].mean(dim=1)  # (batch, hidden)
                band_features.append(band_feat)
            band_stack = torch.stack(band_features, dim=1)  # (batch, bands, hidden)

            freq_embed, freq_weights = self.frequency_attention(band_stack)

            combined = torch.cat([spatial_embed, freq_embed], dim=-1)
            embedding = self.output_proj(combined)

            result["frequency_attention"] = freq_weights
        else:
            embedding = self.output_proj(
                torch.cat([spatial_embed, spatial_embed], dim=-1)
            )

        result["embedding"] = embedding
        result["spatial_attention"] = spatial_weights

        return result
