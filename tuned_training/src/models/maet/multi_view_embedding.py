"""
Multi-View Embedding Module — paper-faithful (Eqs. 1-3).

Change 1: paper has v INDEPENDENT linears + 1 shared gate.
Official code had 1 shared linear + v independent gates (inverted).
"""

import torch
import torch.nn as nn


class MultiViewEmbedding(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, heads: int):
        super().__init__()
        self.output_dim = output_dim
        self.heads = heads
        # Eq.1: v independent linear layers, each with own weights
        self.linears = nn.ModuleList(
            [nn.Linear(input_dim, output_dim) for _ in range(heads)]
        )
        # Eq.2: 1 shared gate (same ê broadcast to all views)
        self.gate = nn.Linear(input_dim, output_dim)
        self.sigmoid = nn.Sigmoid()
        self.bn = nn.BatchNorm1d(output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _ = x.size()
        # v independent projections → (B, v, d_e)
        e = torch.stack([lin(x) for lin in self.linears], dim=1)
        # 1 shared gate broadcast → (B, 1, d_e)
        gate = self.sigmoid(self.gate(x)).unsqueeze(1)
        # Eq.3: E = BN(stack(ê ⊙ e_i))
        x = gate * e                               # (B, v, d_e)
        x = self.bn(x.permute(0, 2, 1))           # (B, d_e, v)
        x = x.permute(0, 2, 1)                    # (B, v, d_e)
        return x
