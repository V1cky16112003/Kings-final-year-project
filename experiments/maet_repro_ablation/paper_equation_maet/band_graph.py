"""
Band-Graph Tokenizer (Feature C)
=================================
A per-frequency-band spatial GNN that replaces the flat
MultiViewEmbedding EEG tokenizer in PaperEquationMAET.

SEED-VII DE features are band-major: eeg_dim=310 = 5 bands × 62 channels,
i.e. eeg.view(B, 5, 62) → (B, band, channel) (see band_attention.py).

Architecture per band k (k = δ/θ/α/β/γ):
  1. Lift scalar DE value: Linear(1 → gcn_hidden)    → (B, 62, gcn_hidden)
  2. Two-layer GCN with normalised (62,62) adjacency
  3. SpatialAttention pool over 62 channels           → (B, gcn_hidden)
  4. Project: Linear(gcn_hidden → embed_dim)          → (B, embed_dim)
Stack 5 bands → (B, 5, embed_dim), mapping 1-to-1 onto MAET's 5 view-tokens.
Nothing downstream changes (eeg_seq_len = num_views = 5 is preserved).

Adjacency: nn.Parameter shape (5, 62, 62), each band initialised from an
electrode-distance Gaussian spatial prior built from channel_62_pos.locs.
Falls back to (identity + 0.1·randn) when locs file is absent.
"""

import math
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.graph_encoder import GraphConvLayer, SpatialAttention


def parse_channel_locs(locs_path: str) -> dict:
    """Parse an EEGLAB .locs file and return {name: (x, y)} 2-D scalp coords.

    Format: index  angle_deg  radius  name  (whitespace-separated, one channel per line)
    Cartesian conversion: x = r·cos(θ), y = r·sin(θ), θ in radians.
    """
    coords = {}
    with open(locs_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                angle_deg = float(parts[1])
                radius = float(parts[2])
                name = parts[3]
            except ValueError:
                continue
            theta = math.radians(angle_deg)
            coords[name] = (radius * math.cos(theta), radius * math.sin(theta))
    return coords


def spatial_prior_adjacency(
    num_channels: int,
    channel_names: Optional[list],
    locs_dict: Optional[dict],
    sigma: float = 0.15,
) -> torch.Tensor:
    """Gaussian adjacency A_ij = exp(-||p_i - p_j||² / (2σ²)) from electrode positions.

    Falls back to eye + 0.1·randn if positions are unavailable (same init as
    DynamicGraphEncoder in graph_encoder.py:136).
    """
    if locs_dict is not None and channel_names is not None:
        positions = []
        for name in channel_names:
            coord = locs_dict.get(name)
            if coord is None:
                positions = []
                break
            positions.append(coord)
        if len(positions) == num_channels:
            pos = torch.tensor(positions, dtype=torch.float32)   # (N, 2)
            diff = pos.unsqueeze(0) - pos.unsqueeze(1)           # (N, N, 2)
            dist_sq = (diff ** 2).sum(-1)                        # (N, N)
            return torch.exp(-dist_sq / (2 * sigma ** 2))

    return torch.eye(num_channels) + 0.1 * torch.randn(num_channels, num_channels)


def normalise_adjacency(adj: torch.Tensor) -> torch.Tensor:
    """Symmetric D^{-1/2} A D^{-1/2} normalisation.

    Replicates DynamicGraphEncoder._get_normalised_adjacency (graph_encoder.py:173-185):
    symmetrize → ReLU → add self-loops → degree-normalise.
    """
    adj = (adj + adj.t()) / 2
    adj = F.relu(adj)
    adj = adj + torch.eye(adj.size(0), device=adj.device)
    deg = adj.sum(-1)
    d_inv_sqrt = deg.pow(-0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
    return d_inv_sqrt.unsqueeze(-1) * adj * d_inv_sqrt.unsqueeze(-2)


class _BandGCN(nn.Module):
    """Two-layer GCN + residual for one frequency band."""

    def __init__(self, gcn_hidden: int):
        super().__init__()
        self.gcn1 = GraphConvLayer(gcn_hidden, gcn_hidden)
        self.norm1 = nn.LayerNorm(gcn_hidden)
        self.gcn2 = GraphConvLayer(gcn_hidden, gcn_hidden)
        self.norm2 = nn.LayerNorm(gcn_hidden)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """x: (B, num_channels, gcn_hidden); adj: (num_channels, num_channels)."""
        h = self.act(self.norm1(self.gcn1(x, adj)))
        h = self.act(self.norm2(self.gcn2(h, adj))) + h  # residual
        return h


class BandGraphTokenizer(nn.Module):
    """Per-band spatial GNN producing (B, num_bands, embed_dim) EEG view-tokens.

    Drop-in replacement for PaperMultiViewEmbedding on the EEG branch.
    Output shape (B, 5, embed_dim) matches eeg_seq_len = num_views = 5, so
    CLS/pos/type/fusion downstream are unchanged.
    """

    def __init__(
        self,
        num_bands: int = 5,
        num_channels: int = 62,
        embed_dim: int = 64,
        gcn_hidden: int = 64,
        locs_path: Optional[str] = None,
        channel_names: Optional[list] = None,
        sigma: float = 0.15,
    ):
        super().__init__()
        self.num_bands = num_bands
        self.num_channels = num_channels

        self.band_lift = nn.Linear(1, gcn_hidden)
        self.band_gcn = nn.ModuleList([_BandGCN(gcn_hidden) for _ in range(num_bands)])
        self.spatial_pool = SpatialAttention(gcn_hidden)
        self.proj = nn.Linear(gcn_hidden, embed_dim)

        locs_dict = None
        if locs_path and os.path.isfile(locs_path):
            locs_dict = parse_channel_locs(locs_path)

        prior = spatial_prior_adjacency(num_channels, channel_names, locs_dict, sigma)
        adj_init = prior.unsqueeze(0).expand(num_bands, -1, -1).contiguous()
        self.adjacency = nn.Parameter(adj_init)  # (num_bands, num_channels, num_channels)

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        """
        Args:
            eeg: (B, 310) band-major DE features
        Returns:
            tokens: (B, num_bands, embed_dim)
        """
        B = eeg.size(0)
        # band-major reshape then permute: (B,5,62) → (B,62,5)
        x = eeg.view(B, self.num_bands, self.num_channels).permute(0, 2, 1)
        x = x.unsqueeze(-1)  # (B, 62, 5, 1) for Linear(1 → gcn_hidden)

        tokens = []
        for k in range(self.num_bands):
            h = self.band_lift(x[:, :, k, :])              # (B, 62, gcn_hidden)
            adj_k = normalise_adjacency(self.adjacency[k]) # (62, 62)
            h = self.band_gcn[k](h, adj_k)                 # (B, 62, gcn_hidden)
            pooled, _ = self.spatial_pool(h)               # (B, gcn_hidden)
            tokens.append(self.proj(pooled))               # (B, embed_dim)

        return torch.stack(tokens, dim=1)                   # (B, num_bands, embed_dim)
