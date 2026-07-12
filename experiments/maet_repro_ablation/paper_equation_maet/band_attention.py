"""
Band-Channel Squeeze-Excite Gate (Feature B)
=============================================
A lightweight spectral-spatial attention module applied to the raw EEG
differential-entropy (DE) features before they enter `PaperMultiViewEmbedding`.

SEED-VII DE features are laid out band-major: `eeg_dim=310 == 5 bands x 62
channels`, i.e. `eeg.view(B, 5, 62)` recovers `(band, channel)` (see
CLAUDE.md "EEG: 62 channels x 5 frequency bands -> 310-dim DE features").

Two squeeze-excite branches re-weight the input before the transformer sees
it:
    - band gate:    global-average-pool over the 62 channels -> per-band
                     importance in {beta/gamma-heavy bands carry most
                     emotion-discriminative signal in the DE-EEG literature}.
    - channel gate:  global-average-pool over the 5 bands -> per-channel
                     (lateral-temporal / prefrontal sites) importance.

Both gates are initialised near-identity (final linear layer's weight is
zero-initialised, bias is zero, so sigmoid(0)=0.5... to get gate==1 at init
we instead offset the bias to a large positive value, see `_init_near_one`)
so that `use_band_se=True` reproduces the un-gated baseline at step 0 and the
gating is learned purely from data. This keeps the reproduced 71.45% leaky
baseline as ablation-clean starting point per the council's mandatory
"parameter-matched, mechanism-ablatable" control.

Param budget: ~1k (negligible next to the ~100k-param transformer), so this
acts as feature re-weighting / regularisation rather than added capacity —
see council ML-architect verdict.
"""

import torch
import torch.nn as nn


def _init_near_one(linear: nn.Linear, bias_init: float = 6.0) -> None:
    """Zero the weight and set a large positive bias so sigmoid(gate) ~ 1.0
    at initialisation -> the gated model matches the ungated baseline
    before any training has happened."""
    nn.init.zeros_(linear.weight)
    nn.init.constant_(linear.bias, bias_init)


class BandChannelSEGate(nn.Module):
    """Squeeze-excite gating over the (band, channel) axes of DE-EEG input.

    Args:
        num_bands: number of frequency bands (SEED-VII: 5).
        num_channels: number of EEG channels (SEED-VII: 62).
        reduction: SE bottleneck reduction ratio for both branches.
    """

    def __init__(self, num_bands: int = 5, num_channels: int = 62, reduction: int = 2):
        super().__init__()
        self.num_bands = num_bands
        self.num_channels = num_channels

        band_hidden = max(1, num_bands // reduction)
        self.band_mlp = nn.Sequential(
            nn.Linear(num_bands, band_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(band_hidden, num_bands),
        )

        channel_hidden = max(1, num_channels // reduction)
        self.channel_mlp = nn.Sequential(
            nn.Linear(num_channels, channel_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(channel_hidden, num_channels),
        )

        # Near-identity init: gates start at ~1.0 so the module is a no-op
        # at step 0 (clean ablation baseline; see module docstring).
        _init_near_one(self.band_mlp[-1])
        _init_near_one(self.channel_mlp[-1])

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        """
        Args:
            eeg: (B, num_bands * num_channels) flat DE features, band-major.
        Returns:
            (B, num_bands * num_channels) gated DE features, same shape.
        """
        b = eeg.size(0)
        x = eeg.view(b, self.num_bands, self.num_channels)

        band_desc = x.mean(dim=2)                       # (B, num_bands)
        band_gate = torch.sigmoid(self.band_mlp(band_desc)).unsqueeze(-1)  # (B, num_bands, 1)

        channel_desc = x.mean(dim=1)                     # (B, num_channels)
        channel_gate = torch.sigmoid(self.channel_mlp(channel_desc)).unsqueeze(1)  # (B, 1, num_channels)

        x = x * band_gate * channel_gate
        return x.reshape(b, self.num_bands * self.num_channels)
