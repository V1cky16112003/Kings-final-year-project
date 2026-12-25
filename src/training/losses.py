# Loss functions: focal, evidential (both the classification and regression
# flavours), and a combined wrapper. Label smoothing is supported throughout.

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class FocalLoss(nn.Module):
    # Focal loss, for when the classes are imbalanced.
    # FL = -α(1-p_t)^γ log(p_t).

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0,
                 class_weights: Optional[torch.Tensor] = None,
                 label_smoothing: float = 0.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.reduction = reduction
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights)
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        n_cls = logits.shape[-1]
        targets_oh = F.one_hot(targets, n_cls).float()

        if self.label_smoothing > 0:
            targets_oh = targets_oh * (1 - self.label_smoothing) + self.label_smoothing / n_cls

        p_t = (probs * targets_oh).sum(dim=-1)
        focal_weight = (1 - p_t) ** self.gamma
        alpha_t = self.class_weights[targets] if self.class_weights is not None else self.alpha
        ce = F.cross_entropy(logits, targets, reduction="none",
                             label_smoothing=self.label_smoothing)
        loss = alpha_t * focal_weight * ce

        return loss.mean() if self.reduction == "mean" else loss


class EvidentialClassificationLoss(nn.Module):
    # Dirichlet NLL plus a KL regulariser, annealed in over training.

    def __init__(self, num_classes: int = 7, lambda_kl: float = 0.1,
                 annealing_epochs: int = 10):
        super().__init__()
        self.num_classes = num_classes
        self.lambda_kl = lambda_kl
        self.annealing_epochs = annealing_epochs

    def forward(self, alpha: torch.Tensor, targets: torch.Tensor,
                epoch: int = 0) -> torch.Tensor:
        targets_oh = F.one_hot(targets, self.num_classes).float()
        S = alpha.sum(dim=-1, keepdim=True)

        # Type-II MLE
        # Add epsilon to digamma inputs for stability
        eps = 1e-8
        loss_nll = torch.sum(
            targets_oh * (torch.digamma(S + eps) - torch.digamma(alpha + eps)), dim=-1
        )

        # KL to uniform (remove correct class evidence)
        alpha_tilde = targets_oh + (1 - targets_oh) * (alpha - 1) + 1
        kl = self._kl_dirichlet(alpha_tilde)

        coef = min(1.0, epoch / max(self.annealing_epochs, 1))
        # Clamp KL to avoid NaNs from inf
        kl = torch.clamp(kl, max=1e5)
        
        return (loss_nll + coef * self.lambda_kl * kl).mean()

    def _kl_dirichlet(self, alpha: torch.Tensor) -> torch.Tensor:
        eps = 1e-8
        ones = torch.ones_like(alpha)
        sum_a = alpha.sum(-1)
        sum_o = ones.sum(-1)
        
        return (
            torch.lgamma(sum_a + eps) - torch.lgamma(sum_o + eps)
            - torch.sum(torch.lgamma(alpha + eps), -1)
            + torch.sum(torch.lgamma(ones + eps), -1)
            + torch.sum((alpha - ones) * (torch.digamma(alpha + eps) - torch.digamma(sum_a.unsqueeze(-1) + eps)), -1)
        )


class EvidentialRegressionLoss(nn.Module):
    # NIG NLL plus a regulariser driven by the prediction error.

    def __init__(self, lambda_reg: float = 0.1):
        super().__init__()
        self.lambda_reg = lambda_reg

    def forward(self, gamma, nu, alpha, beta, targets) -> torch.Tensor:
        eps = 1e-8
        omega = 2 * beta * (1 + nu)
        nll = (
            0.5 * torch.log(torch.pi / (nu + eps))
            - alpha * torch.log(omega + eps)
            + (alpha + 0.5) * torch.log((targets - gamma) ** 2 * nu + omega + eps)
            + torch.lgamma(alpha + eps) - torch.lgamma(alpha + 0.5 + eps)
        )
        reg = (targets - gamma).abs() * (2 * nu + alpha)
        return (nll + self.lambda_reg * reg).mean()


class CombinedLoss(nn.Module):
    # Weighted sum of the task loss and the uncertainty loss.

    def __init__(self, task_loss, uncertainty_loss=None,
                 task_weight=1.0, uncertainty_weight=0.1):
        super().__init__()
        self.task_loss = task_loss
        self.uncertainty_loss = uncertainty_loss
        self.task_weight = task_weight
        self.uncertainty_weight = uncertainty_weight

    def forward(self, outputs: Dict, targets: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        losses = {}

        if "logits" in outputs:
            losses["task_loss"] = self.task_loss(outputs["logits"], targets)
        elif "prediction" in outputs:
            losses["task_loss"] = self.task_loss(outputs["prediction"], targets)
        else:
            losses["task_loss"] = torch.tensor(0.0, device=targets.device)

        if self.uncertainty_loss is not None:
            # Type-safe check for evidential modules
            if "alpha" in outputs and not "gamma" in outputs:
                # Likely EvidentialClassificationLoss
                try:
                    losses["uncertainty_loss"] = self.uncertainty_loss(
                        outputs["alpha"], targets, **kwargs)
                except Exception as e:
                    print(f"Exception in uncertainty_loss (EvidentialClassificationLoss): {e}")
                    losses["uncertainty_loss"] = torch.tensor(0.0, device=targets.device)
            elif "gamma" in outputs:
                # Likely EvidentialRegressionLoss
                try:
                    losses["uncertainty_loss"] = self.uncertainty_loss(
                        outputs["gamma"], outputs["nu"], 
                        outputs.get("reg_alpha", outputs.get("alpha")),
                        outputs.get("reg_beta", outputs.get("beta")), targets)
                except:
                    losses["uncertainty_loss"] = torch.tensor(0.0, device=targets.device)
            else:
                losses["uncertainty_loss"] = torch.tensor(0.0, device=targets.device)
        else:
            losses["uncertainty_loss"] = torch.tensor(0.0, device=targets.device)

        # Final NaN check to prevent gradient explosion if anything slipped through
        for k in ["task_loss", "uncertainty_loss"]:
             if torch.isnan(losses[k]):
                 losses[k] = torch.tensor(0.0, device=targets.device, requires_grad=True)

        losses["total_loss"] = (
            self.task_weight * losses["task_loss"]
            + self.uncertainty_weight * losses["uncertainty_loss"]
        )
        return losses
