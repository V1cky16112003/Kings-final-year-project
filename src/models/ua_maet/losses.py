import torch
import torch.nn.functional as F


def weighted_cross_entropy(logits: torch.Tensor, labels: torch.Tensor,
                           weights: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-sample-weighted cross-entropy, normalised by the weight sum.

    weights all == 1 reduces to torch's mean-reduction cross_entropy.
    """
    losses = F.cross_entropy(logits, labels, reduction="none")  # (B,)
    return (losses * weights).sum() / (weights.sum() + eps)
