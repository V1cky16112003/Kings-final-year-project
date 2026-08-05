# Monte Carlo dropout inference, for calibrated confidence estimates.
#
# Works with any model whose forward() takes eeg/eye tensors and returns a dict
# containing "logits". Both the build_maet() MAET models and DAMS-GCT's
# DAMSGCTAdapter satisfy that.

import torch
import torch.nn as nn
import torch.nn.functional as F


def _enable_stochastic_layers(model, include_drop_path=False):
    # Put the model in eval mode, then re-enable only the layers whose
    # stochasticity we actually want to sample over.
    #
    # A blanket model.train() would also switch BatchNorm to batch-statistics
    # mode. MAET carries two BatchNorm1d layers, so with the batch size of 1
    # the demo uses, each window would be normalised by its own mean and
    # variance and the prediction collapses below chance. Running statistics
    # are what inference should use, so BatchNorm stays in eval.
    model.eval()
    n = 0
    for module in model.modules():
        is_dropout = isinstance(module, nn.modules.dropout._DropoutNd)
        is_drop_path = include_drop_path and type(module).__name__ == "DropPath"
        if is_dropout or is_drop_path:
            module.train()
            n += 1
    return n


def predict_with_uncertainty(model, eeg, eye, n_samples=30, forward_kwargs=None,
                             include_drop_path=False):
    # Run repeated stochastic forward passes with dropout left active, then
    # summarise the spread as uncertainty.
    #
    # Args:
    #     model: nn.Module whose forward(eeg=..., eye=..., **forward_kwargs)
    #            returns {"logits": ...}
    #     eeg: (B, eeg_dim) tensor
    #     eye: (B, eye_dim) tensor
    #     n_samples: how many stochastic passes to run
    #     forward_kwargs: extra kwargs handed to model.forward, e.g. alpha_=0
    #                     for MAET
    #
    # The returned dict holds:
    #     predicted_class:       (B,) long, argmax of mean_probs
    #     mean_probs:            (B, C), the MC-averaged class probabilities
    #     confidence:            (B,), max(mean_probs) per sample
    #     predictive_entropy:    (B,), entropy of mean_probs, i.e. total
    #                            uncertainty
    #     epistemic_uncertainty: (B,), predictive_entropy minus the mean
    #                            per-sample entropy. This is the mutual
    #                            information between the prediction and the
    #                            model posterior.
    #     all_sample_probs:      (n_samples, B, C), the raw per-pass softmax
    #                            probabilities
    if forward_kwargs is None:
        forward_kwargs = {}

    was_training = model.training
    _enable_stochastic_layers(model, include_drop_path=include_drop_path)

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
