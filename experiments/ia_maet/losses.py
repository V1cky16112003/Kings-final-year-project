"""Pure loss functions for Intensity-Aware MAET. No model or IO deps."""
import torch
import torch.nn.functional as F


def intensity_weighted_ce(logits, labels, weights, eps=1e-8):
    """Per-sample CE weighted by intensity in [0, 1]; normalised so the mean
    weight is 1 (keeps loss scale comparable to plain CE)."""
    per = F.cross_entropy(logits, labels, reduction="none")
    if weights.max() < eps:
        weights = torch.ones_like(weights)
    w = weights / (weights.mean() + eps)
    return (per * w).mean()


def multitask_loss(logits, labels, weights, pred_intensity, true_intensity,
                   lambda_intensity=0.3):
    """Weighted CE + lambda * MSE(intensity regression)."""
    ce = intensity_weighted_ce(logits, labels, weights)
    mse = F.mse_loss(pred_intensity, true_intensity)
    return ce + lambda_intensity * mse
