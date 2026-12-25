# Evidential uncertainty heads: Dirichlet-based classification and NIG
# regression, both there to decompose the uncertainty.

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


class EvidentialClassifier(nn.Module):
    # Dirichlet prior network, for classification that also reports its own
    # uncertainty. It outputs the alpha parameters, which is what lets the
    # aleatoric and epistemic parts be separated.

    def __init__(self, input_dim: int = 256, num_classes: int = 7, dropout: float = 0.3):
        super().__init__()
        self.num_classes = num_classes
        self.head = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(input_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits = self.head(x)
        # Use a more stable transformation for alpha
        # Clamp logits to prevent extreme exponentiation/softplus values
        clipped_logits = torch.clamp(logits, min=-20, max=20)
        evidence = F.softplus(clipped_logits)
        alpha = evidence + 1.0

        S = alpha.sum(dim=-1, keepdim=True)
        probs = alpha / S
        K = alpha.shape[-1]

        # Uncertainty decomposition (with eps for stability)
        eps = 1e-10
        total = -torch.sum(probs * torch.log(probs + eps), dim=-1)
        
        # Dirichlet uncertainties
        digamma_S = torch.digamma(S)
        digamma_alpha = torch.digamma(alpha)
        aleatoric = -torch.sum(probs * (digamma_alpha - digamma_S), dim=-1)
        epistemic = total - aleatoric
        epistemic_simple = K / S.squeeze(-1)

        return {
            "alpha": alpha, 
            "probs": probs, 
            "logits": logits,
            "uncertainty": total, 
            "aleatoric": aleatoric,
            "epistemic": epistemic, 
            "epistemic_simple": epistemic_simple,
        }

    def predict_with_reject(self, x: torch.Tensor, threshold: float = 0.5):
        out = self.forward(x)
        preds = out["probs"].argmax(dim=-1)
        unc = out["epistemic_simple"]
        return preds, unc, unc > threshold


class EvidentialRegressor(nn.Module):
    # Normal-inverse-gamma regression, for predicting continuous valence,
    # arousal and dominance. The uncertainty decomposition here needs no
    # sampling.

    def __init__(self, input_dim: int = 256, output_dim: int = 3, dropout: float = 0.3):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, input_dim), nn.GELU(), nn.Dropout(dropout),
        )
        self.gamma_head = nn.Linear(input_dim, output_dim)
        self.nu_head = nn.Linear(input_dim, output_dim)
        self.alpha_head = nn.Linear(input_dim, output_dim)
        self.beta_head = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        h = self.shared(x)
        gamma = self.gamma_head(h)
        # Clamp inputs to softplus to avoid explosion
        nu = F.softplus(torch.clamp(self.nu_head(h), max=20)) + 1e-6
        alpha = F.softplus(torch.clamp(self.alpha_head(h), max=20)) + 1.1 # alpha > 1
        beta = F.softplus(torch.clamp(self.beta_head(h), max=20)) + 1e-6

        aleatoric = beta / (alpha - 1.0 + 1e-6)
        epistemic = beta / (nu * (alpha - 1.0 + 1e-6))

        return {
            "gamma": gamma, "nu": nu, "alpha": alpha, "beta": beta,
            "prediction": gamma, "aleatoric": aleatoric, "epistemic": epistemic,
        }

    def predict_with_reject(self, x: torch.Tensor, threshold: float = 0.5):
        out = self.forward(x)
        return out["prediction"], out["epistemic"], out["epistemic"].mean(dim=-1) > threshold
