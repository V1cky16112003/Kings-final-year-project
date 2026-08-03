# Loss functions for Intensity-Aware MAET. Kept free of model and IO
# dependencies so they stay easy to test on their own.
import torch
import torch.nn.functional as F


def intensity_weighted_ce(logits, labels, weights, eps=1e-8):
    # Per-sample cross-entropy, weighted by an intensity in [0, 1]. The weights
    # are normalised so the mean weight is 1, which keeps the loss on the same
    # scale as plain CE and makes the two directly comparable.
    per = F.cross_entropy(logits, labels, reduction="none")
    if weights.max() < eps:
        weights = torch.ones_like(weights)
    w = weights / (weights.mean() + eps)
    return (per * w).mean()


def multitask_loss(logits, labels, weights, pred_intensity, true_intensity,
                   lambda_intensity=0.3):
    # Weighted CE plus lambda times the MSE of the intensity regression.
    ce = intensity_weighted_ce(logits, labels, weights)
    mse = F.mse_loss(pred_intensity, true_intensity)
    return ce + lambda_intensity * mse
