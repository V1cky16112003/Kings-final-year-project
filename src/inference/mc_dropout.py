"""Monte Carlo Dropout inference for calibrated confidence estimates.

Works with any model whose forward() accepts eeg/eye tensors and returns a
dict containing "logits" (MAET's build_maet() models and DAMS-GCT's
DAMSGCTAdapter both satisfy this).
"""

import torch
import torch.nn.functional as F


def predict_with_uncertainty(model, eeg, eye, n_samples=30, forward_kwargs=None):
    """Run stochastic forward passes with dropout active and summarize uncertainty.

    Args:
        model: nn.Module with forward(eeg=..., eye=..., **forward_kwargs) -> {"logits": ...}
        eeg: (B, eeg_dim) tensor
        eye: (B, eye_dim) tensor
        n_samples: number of stochastic forward passes
        forward_kwargs: extra kwargs passed to model.forward (e.g. alpha_=0 for MAET)

    Returns:
        dict with:
            predicted_class: (B,) long tensor, argmax of mean_probs
            mean_probs: (B, C) tensor, MC-averaged class probabilities
            confidence: (B,) tensor, max(mean_probs) per sample
            predictive_entropy: (B,) tensor, entropy of mean_probs (total uncertainty)
            epistemic_uncertainty: (B,) tensor, predictive_entropy minus mean per-sample
                entropy (mutual information between prediction and model posterior)
            all_sample_probs: (n_samples, B, C) tensor, raw per-pass softmax probs
    """
    if forward_kwargs is None:
        forward_kwargs = {}

    was_training = model.training
    model.train()  # enable dropout / drop-path at inference time

    sample_probs = []
    with torch.no_grad():
        for _ in range(n_samples):
            out = model(eeg=eeg, eye=eye, **forward_kwargs)
            logits = out["logits"]
            sample_probs.append(F.softmax(logits, dim=-1))

    model.train(was_training)

    all_sample_probs = torch.stack(sample_probs, dim=0)  # (n_samples, B, C)
    mean_probs = all_sample_probs.mean(dim=0)  # (B, C)

    eps = 1e-12
    predictive_entropy = -(mean_probs * torch.log(mean_probs + eps)).sum(dim=-1)  # (B,)
    per_sample_entropy = -(all_sample_probs * torch.log(all_sample_probs + eps)).sum(dim=-1)  # (n_samples, B)
    expected_entropy = per_sample_entropy.mean(dim=0)  # (B,)
    epistemic_uncertainty = predictive_entropy - expected_entropy  # (B,), mutual information

    confidence, predicted_class = mean_probs.max(dim=-1)

    return {
        "predicted_class": predicted_class,
        "mean_probs": mean_probs,
        "confidence": confidence,
        "predictive_entropy": predictive_entropy,
        "epistemic_uncertainty": epistemic_uncertainty,
        "all_sample_probs": all_sample_probs,
    }
