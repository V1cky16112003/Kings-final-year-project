"""
Multi-Scale Temporal Transformer
================================
Processes signals at multiple temporal resolutions simultaneously.
Each scale has its own Transformer encoder; outputs are fused.
"""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, seq_len, d_model)"""
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TemporalTransformerEncoder(nn.Module):
    """Single-scale Transformer encoder for temporal modelling."""

    def __init__(
        self,
        input_dim: int,
        d_model: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        ffn_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,  # Pre-norm for stability
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        self.norm = nn.LayerNorm(d_model)
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_dim)
        Returns:
            (batch, d_model)
        """
        x = self.input_proj(x)      # (batch, seq_len, d_model)
        x = self.pos_enc(x)
        x = self.transformer(x)     # (batch, seq_len, d_model)
        x = self.norm(x)

        # Global average pooling over sequence
        x = x.transpose(1, 2)       # (batch, d_model, seq_len)
        x = self.pool(x).squeeze(-1)  # (batch, d_model)
        return x


class MultiScaleTemporalTransformer(nn.Module):
    """
    Multi-scale temporal processing.

    Processes the same signal at multiple temporal resolutions
    (e.g., 1s, 3s, 5s windows) and fuses scale-wise embeddings.

    This captures different temporal dynamics:
    - Short scale (1s): rapid responses (startle, BVP peaks)
    - Medium scale (3s): event-related changes (SCR, HR shifts)
    - Long scale (5s): sustained states (stress build-up, mood)
    """

    def __init__(
        self,
        input_dim: int = 128,
        d_model: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        ffn_dim: int = 512,
        dropout: float = 0.1,
        num_scales: int = 3,
        output_dim: int = 256,
    ):
        super().__init__()
        self.num_scales = num_scales

        # One Transformer per scale
        self.scale_encoders = nn.ModuleList([
            TemporalTransformerEncoder(
                input_dim=input_dim,
                d_model=d_model,
                num_heads=num_heads,
                num_layers=num_layers,
                ffn_dim=ffn_dim,
                dropout=dropout,
            )
            for _ in range(num_scales)
        ])

        # Scale fusion
        self.scale_attn = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Tanh(),
            nn.Linear(d_model, 1, bias=False),
        )

        self.output_proj = nn.Sequential(
            nn.Linear(d_model, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        multi_scale_inputs: List[torch.Tensor],
        return_scale_weights: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            multi_scale_inputs: List of tensors, one per scale.
                Each: (batch, seq_len_i, input_dim)
                Different scales can have different seq_len.
            return_scale_weights: Whether to return attention weights.

        Returns:
            Dict with:
                'embedding': (batch, output_dim) — fused temporal embedding
                'scale_weights': (batch, num_scales) — importance per scale
        """
        # Encode each scale
        scale_embeddings = []
        for i, (encoder, x) in enumerate(zip(self.scale_encoders, multi_scale_inputs)):
            emb = encoder(x)  # (batch, d_model)
            scale_embeddings.append(emb)

        # Stack: (batch, num_scales, d_model)
        stacked = torch.stack(scale_embeddings, dim=1)

        # Attention over scales
        scores = self.scale_attn(stacked).squeeze(-1)  # (batch, num_scales)
        weights = torch.softmax(scores, dim=-1)         # (batch, num_scales)

        # Weighted sum
        fused = torch.bmm(
            weights.unsqueeze(1), stacked
        ).squeeze(1)  # (batch, d_model)

        embedding = self.output_proj(fused)

        result = {"embedding": embedding}
        if return_scale_weights:
            result["scale_weights"] = weights

        return result


def create_multi_scale_windows(
    signal: torch.Tensor,
    scales_sec: List[float],
    sampling_rate: int,
) -> List[torch.Tensor]:
    """
    Create multi-scale windows from a signal for the temporal transformer.

    Args:
        signal: (batch, channels, total_samples) or (batch, total_samples)
        scales_sec: List of window sizes in seconds [1.0, 3.0, 5.0]
        sampling_rate: Signal sampling rate

    Returns:
        List of (batch, num_windows, channels) tensors, one per scale
    """
    if signal.dim() == 2:
        signal = signal.unsqueeze(1)  # (batch, 1, samples)

    batch, channels, total_samples = signal.shape
    multi_scale = []

    for scale in scales_sec:
        win_samples = int(scale * sampling_rate)
        if win_samples > total_samples:
            # Pad or use full signal
            multi_scale.append(signal.transpose(1, 2))  # (batch, 1, channels)
            continue

        num_windows = total_samples // win_samples
        # Reshape into windows
        usable = num_windows * win_samples
        windowed = signal[:, :, :usable].reshape(batch, channels, num_windows, win_samples)
        # Average each window to get features: (batch, num_windows, channels)
        window_features = windowed.mean(dim=-1).transpose(1, 2)
        multi_scale.append(window_features)

    return multi_scale
