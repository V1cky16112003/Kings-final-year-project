"""
Cross-Modal Attention Fusion
==============================
Multi-head cross-attention fusion with modality dropout.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple


class CrossModalAttentionFusion(nn.Module):
    """
    Cross-modal attention fusion with modality dropout.

    Each modality attends to all others via multi-head attention.
    During training, entire modalities are randomly dropped to force
    each branch to be independently informative.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_modalities: int = 3,
        modality_dropout: float = 0.2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_modalities = num_modalities
        self.modality_dropout = modality_dropout

        # Modality-specific input projections
        self.modality_projections = nn.ModuleList([
            nn.Linear(embed_dim, embed_dim) for _ in range(num_modalities)
        ])

        # Cross-attention
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # FFN after attention
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout),
        )

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        # Final aggregation
        self.aggregate = nn.Sequential(
            nn.Linear(embed_dim * num_modalities, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def _apply_modality_dropout(
        self, embeddings: List[torch.Tensor]
    ) -> List[torch.Tensor]:
        """Randomly zero-out entire modality embeddings during training."""
        if not self.training or self.modality_dropout <= 0:
            return embeddings

        dropped = []
        num_active = 0
        for emb in embeddings:
            if torch.rand(1).item() < self.modality_dropout:
                dropped.append(torch.zeros_like(emb))
            else:
                dropped.append(emb)
                num_active += 1

        # Ensure at least one modality remains active
        if num_active == 0:
            idx = torch.randint(0, len(embeddings), (1,)).item()
            dropped[idx] = embeddings[idx]

        return dropped

    def forward(
        self,
        embeddings: List[torch.Tensor],
        return_weights: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            embeddings: List of (batch, embed_dim) tensors, one per modality.
            return_weights: Whether to return attention weights.

        Returns:
            Dict with:
                'embedding': (batch, embed_dim)
                'attention_weights': List of (batch, num_heads, 1, num_mod)
        """
        # Apply modality dropout
        embeddings = self._apply_modality_dropout(embeddings)

        # Pad missing modalities to expected count
        while len(embeddings) < self.num_modalities:
            embeddings.append(torch.zeros_like(embeddings[0]))

        # Project each modality
        projected = []
        for i, emb in enumerate(embeddings):
            if i < len(self.modality_projections):
                projected.append(self.modality_projections[i](emb))
            else:
                projected.append(emb)

        # Stack as sequence: (batch, num_mod, embed_dim)
        modality_seq = [emb.unsqueeze(1) for emb in projected]
        kv = torch.cat(modality_seq, dim=1)

        attended = []
        all_weights = []

        for i, query in enumerate(modality_seq):
            attn_out, attn_w = self.cross_attention(query=query, key=kv, value=kv)
            out = self.norm1(query + attn_out)
            out = self.norm2(out + self.ffn(out))
            attended.append(out.squeeze(1))
            if return_weights:
                all_weights.append(attn_w)

        # Concatenate and project
        fused = self.aggregate(torch.cat(attended, dim=-1))

        result = {"embedding": fused}
        if return_weights:
            result["attention_weights"] = all_weights

        return result
