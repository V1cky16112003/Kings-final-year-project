# Multi-view embedding module.
#
# Replicated from the official MAET repository at
# https://github.com/935963004/MAET.
#
# Takes one feature vector x and turns it into v token embeddings, using a
# shared linear projection, a learned view-specific gate, and batch
# normalisation.

import torch
import torch.nn as nn


class MultiViewEmbedding(nn.Module):
    # The multi-view embedding module, official implementation.
    #
    # Args:
    #     input_dim:  input feature dimension, 310 for EEG or 33 for eye
    #     output_dim: embedding dimension d_e
    #     heads:      number of views v, the paper uses 5

    def __init__(self, input_dim: int, output_dim: int, heads: int):
        super().__init__()
        self.output_dim = output_dim
        self.heads = heads

        # Shared linear projection: x → R^d_e
        self.transform1 = nn.Linear(input_dim, output_dim)
        # View-specific gates: x → R^(d_e * heads), sigmoid → reshape to (heads, d_e)
        self.transform2 = nn.Linear(input_dim, output_dim * heads)
        self.sigmoid = nn.Sigmoid()
        # Batch norm is applied over the d_e dimension (i.e. per-channel across views)
        self.bn = nn.BatchNorm1d(output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is (B, input_dim). Returns (B, heads, output_dim).
        B, _ = x.size()
        # Shared features, repeated v times: (B, heads, d_e)
        x1 = self.transform1(x).unsqueeze(1).repeat(1, self.heads, 1)
        # View-specific sigmoid gates: (B, heads, d_e)
        x2 = self.sigmoid(self.transform2(x)).reshape(B, self.heads, self.output_dim)

        # Element-wise gating
        x = torch.mul(x1, x2)                         # (B, heads, d_e)
        # BatchNorm1d expects (B, C, L): permute → (B, d_e, heads)
        x = self.bn(x.permute(0, 2, 1))               # (B, d_e, heads)
        x = x.permute(0, 2, 1)                        # (B, heads, d_e)
        return x
