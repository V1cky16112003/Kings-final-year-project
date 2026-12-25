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


def balanced_class_weights(labels, num_classes, eps=1e-8):
    # Inverse-frequency class weights, normalised so the mean weight over the
    # classes actually present is 1. That keeps the loss on the same scale as
    # plain CE. This mirrors sklearn's compute_class_weight("balanced"), which
    # is n / (n_classes * count), but it reads only the label tensor it is
    # given, so calling it per fold on the training split alone leaks nothing.
    # Classes absent from `labels` keep weight 1.0, so the result is always
    # positive and finite.
    labels = labels.long().view(-1)
    counts = torch.bincount(labels, minlength=num_classes).float()
    present = counts > 0
    n = labels.numel()
    n_present = int(present.sum().item())
    w = torch.ones(num_classes, dtype=torch.float32)
    w[present] = n / (n_present * counts[present] + eps)
    w[present] = w[present] / (w[present].mean() + eps)
    return w


def weighted_ce(logits, labels, class_weights):
    # Class-weighted cross-entropy, equivalent to passing `weight=` straight to
    # F.cross_entropy. `class_weights` is a (num_classes,) tensor, usually from
    # balanced_class_weights above.
    return F.cross_entropy(logits, labels,
                           weight=class_weights.to(logits.dtype).to(logits.device))
