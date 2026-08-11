# Band-graph tokenizer, feature C in the ablation.
#
# A per-frequency-band spatial GNN standing in for the flat MultiViewEmbedding
# EEG tokenizer inside PaperEquationMAET.
#
# The SEED-VII DE features are band-major: eeg_dim=310 is 5 bands by 62
# channels, so eeg.view(B, 5, 62) gives (B, band, channel). See
# band_attention.py for the same reshape.
#
# For each band k (delta, theta, alpha, beta, gamma):
#   1. lift the scalar DE value, Linear(1 -> gcn_hidden), (B, 62, gcn_hidden)
#   2. two-layer GCN over a normalised (62, 62) adjacency
#   3. SpatialAttention pool across the 62 channels, (B, gcn_hidden)
#   4. project down, Linear(gcn_hidden -> embed_dim), (B, embed_dim)
#
# Stacking the 5 bands gives (B, 5, embed_dim), which maps one-to-one onto
# MAET's 5 view-tokens. That is the whole reason for the shape: eeg_seq_len and
# num_views both stay at 5, so nothing downstream needs touching.
#
# The adjacency is an nn.Parameter of shape (5, 62, 62). Each band starts from
# a Gaussian spatial prior over electrode distances, built from
# channel_62_pos.locs. If that file is missing it falls back to
# identity + 0.1·randn.

import math
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.graph_encoder import GraphConvLayer, SpatialAttention


def parse_channel_locs(locs_path: str) -> dict:
    # Parse an EEGLAB .locs file into {name: (x, y)} 2-D scalp coordinates.
    #
    # Each line is whitespace-separated: index, angle_deg, radius, name.
    # Converting to Cartesian: x = r·cos(θ), y = r·sin(θ), with θ in radians.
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
    # Gaussian adjacency A_ij = exp(-||p_i - p_j||² / (2σ²)) from the electrode
    # positions. If the positions are not available it falls back to
    # eye + 0.1·randn, the same init DynamicGraphEncoder uses over in
    # graph_encoder.py:136.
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
    # Symmetric D^{-1/2} A D^{-1/2} normalisation.
    #
    # Same steps as DynamicGraphEncoder._get_normalised_adjacency over in
    # graph_encoder.py:173-185: symmetrise, ReLU, add self-loops, then
    # degree-normalise.
    adj = (adj + adj.t()) / 2
    adj = F.relu(adj)
    adj = adj + torch.eye(adj.size(0), device=adj.device)
    deg = adj.sum(-1)
    d_inv_sqrt = deg.pow(-0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
    return d_inv_sqrt.unsqueeze(-1) * adj * d_inv_sqrt.unsqueeze(-2)


class _BandGCN(nn.Module):
    # Two-layer GCN with a residual, for a single frequency band.

    def __init__(self, gcn_hidden: int):
        super().__init__()
        self.gcn1 = GraphConvLayer(gcn_hidden, gcn_hidden)
        self.norm1 = nn.LayerNorm(gcn_hidden)
        self.gcn2 = GraphConvLayer(gcn_hidden, gcn_hidden)
        self.norm2 = nn.LayerNorm(gcn_hidden)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x is (B, num_channels, gcn_hidden), adj is (num_channels, num_channels).
        h = self.act(self.norm1(self.gcn1(x, adj)))
        h = self.act(self.norm2(self.gcn2(h, adj))) + h  # residual
        return h


class BandGraphTokenizer(nn.Module):
    # Per-band spatial GNN that emits (B, num_bands, embed_dim) EEG view-tokens.
    #
    # Drops straight in where PaperMultiViewEmbedding sits on the EEG branch.
    # The (B, 5, embed_dim) output matches eeg_seq_len = num_views = 5, which
    # leaves the CLS, positional, type and fusion machinery downstream alone.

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
        # eeg is (B, 310), band-major DE features.
        # Returns tokens of shape (B, num_bands, embed_dim).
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
