"""
Multi-View Embedding Module
============================
Exact replication from the official MAET GitHub repository:
    https://github.com/935963004/MAET

Takes a single feature vector x and transforms it into v token embeddings
via a shared linear projection with a learned view-specific gating mechanism
and batch normalization.
"""

import torch
import torch.nn as nn


class MultiViewEmbedding(nn.Module):
    """
    Multi-View Embedding Module (official implementation).

    Args:
        input_dim:  Dimensionality of the input feature (310 for EEG, 33 for Eye)
        output_dim: Embedding dimensionality d_e
        heads:      Number of views v (paper uses v=5)
    """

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
        """
        Args:
            x: (B, input_dim)

        Returns:
            (B, heads, output_dim)
        """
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
