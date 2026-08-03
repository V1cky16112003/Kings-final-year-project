# Paper-equation multi-view embedding.
#
# The multi-view embedding exactly as written in the SEED-VII MAET paper
# (Jiang et al., IEEE TAFFC 2025), Eqs. (1)-(3):
#
#     h_i = W_i x + b_i          for view i = 1..v, v INDEPENDENT projections
#     g   = sigmoid(W_g x + b_g)                    ONE SHARED gate
#     z_i = h_i ⊙ g                                 gated per-view embeddings
#
# That differs from the official GitHub code in src/models/maet/:
#     official:      ONE shared linear projection repeated v times, with v
#                    view-specific sigmoid gates. transform1 is shared,
#                    transform2 produces the v gates.
#     paper Eqs 1-3: v INDEPENDENT linear projections, with ONE shared gate.
#
# The two are inverted, and that inversion is the architecture hypothesis the
# ablation exists to test. BatchNorm over the embedding dimension is left
# identical to the official module, so the projection and gate structure is the
# only embedding-level difference.

import torch
import torch.nn as nn


class PaperMultiViewEmbedding(nn.Module):
    # Multi-view embedding following paper Eqs. (1)-(3).
    #
    # Args:
    #     input_dim:  feature dimension, 310 for EEG or 33 for eye
    #     output_dim: embedding dimension d_e
    #     heads:      number of views v, the paper uses 5

    def __init__(self, input_dim: int, output_dim: int, heads: int):
        super().__init__()
        self.output_dim = output_dim
        self.heads = heads

        # Eq. (1)-(2): v independent linear projections, one per view.
        self.view_projections = nn.ModuleList(
            [nn.Linear(input_dim, output_dim) for _ in range(heads)]
        )
        # Eq. (3): a single shared sigmoid gate, broadcast across all views.
        self.shared_gate = nn.Linear(input_dim, output_dim)
        self.sigmoid = nn.Sigmoid()

        # Same normalisation as the official module (over d_e, across views).
        self.bn = nn.BatchNorm1d(output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x goes from (B, input_dim) to (B, heads, output_dim).
        # (B, heads, d_e): each view has its OWN projection.
        views = torch.stack([proj(x) for proj in self.view_projections], dim=1)
        # (B, 1, d_e): ONE shared gate, broadcast across the v views.
        gate = self.sigmoid(self.shared_gate(x)).unsqueeze(1)
        x = views * gate                              # (B, heads, d_e)
        # BatchNorm1d expects (B, C, L): permute -> (B, d_e, heads) -> back.
        x = self.bn(x.permute(0, 2, 1)).permute(0, 2, 1)
        return x
