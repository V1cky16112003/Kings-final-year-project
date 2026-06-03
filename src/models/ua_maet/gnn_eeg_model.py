import torch


def eeg_vector_to_nodes(eeg: torch.Tensor, num_bands: int = 5, num_channels: int = 62) -> torch.Tensor:
    """Map a band-major EEG DE vector (B, num_bands*num_channels) to graph nodes.

    SEED-VII features are flattened from (T, 5, 62) as band*62 + channel, so we
    reshape to (B, num_bands, num_channels) then transpose to put channels first:
    (B, num_channels, num_bands) — one node per electrode, num_bands features each.
    """
    b = eeg.shape[0]
    x = eeg.view(b, num_bands, num_channels)          # (B, 5, 62)
    x = x.permute(0, 2, 1).contiguous()               # (B, 62, 5)
    return x


class GnnEyeModel:
    pass


def build_gnn_eye_model(*args, **kwargs):
    raise NotImplementedError
