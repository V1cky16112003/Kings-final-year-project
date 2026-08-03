# Evaluation metrics: the classification and regression ones, plus the metrics
# specific to uncertainty.

import logging
from typing import Dict, List, Optional

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                              precision_recall_curve, auc, classification_report)

logger = logging.getLogger(__name__)


def compute_classification_metrics(y_true, y_pred, class_names=None):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class_f1": {
            (class_names[i] if class_names and i < len(class_names) else f"c{i}"): float(f)
            for i, f in enumerate(f1_score(y_true, y_pred, average=None, zero_division=0))
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "report": classification_report(y_true, y_pred, target_names=class_names, zero_division=0),
    }


def concordance_correlation_coefficient(y_true, y_pred):
    mean_t, mean_p = np.mean(y_true), np.mean(y_pred)
    var_t, var_p = np.var(y_true), np.var(y_pred)
    covar = np.mean((y_true - mean_t) * (y_pred - mean_p))
    return float(2 * covar / (var_t + var_p + (mean_t - mean_p) ** 2 + 1e-10))


def compute_regression_metrics(y_true, y_pred):
    return {
        "ccc": concordance_correlation_coefficient(y_true, y_pred),
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "mae": float(np.mean(np.abs(y_true - y_pred))),
    }


def compute_uncertainty_metrics(y_true, y_pred, uncertainties):
    is_error = (y_true != y_pred).astype(np.int32)

    # AUPR for error detection
    aupr = 0.0
    if len(np.unique(is_error)) > 1:
        prec, rec, _ = precision_recall_curve(is_error, uncertainties)
        aupr = float(auc(rec, prec))

    # Uncertainty-error correlation
    corr = 0.0
    if len(uncertainties) > 2:
        corr, _ = spearmanr(uncertainties, is_error)

    # Reject-option accuracy curve
    reject_acc = compute_reject_curve(y_true, y_pred, uncertainties)

    # ECE
    ece = compute_ece(y_true, y_pred, uncertainties)

    return {"aupr": aupr, "uncertainty_error_corr": float(corr),
            "reject_accuracy_curve": reject_acc, "ece": ece}


def compute_reject_curve(y_true, y_pred, uncertainties, n_points=20):
    sorted_idx = np.argsort(uncertainties)
    results = []
    for i in range(n_points + 1):
        keep = 1.0 - i / n_points
        if keep <= 0:
            break
        n = max(1, int(len(sorted_idx) * keep))
        idx = sorted_idx[:n]
        results.append({
            "keep_fraction": float(keep),
            "accuracy": float(accuracy_score(y_true[idx], y_pred[idx])),
            "n_samples": n,
        })
    return results


def compute_ece(y_true, y_pred, confidences, n_bins=10):
    is_correct = (y_true == y_pred).astype(float)
    # Normalise confidences to [0,1]
    c_min, c_max = confidences.min(), confidences.max()
    conf = (confidences - c_min) / (c_max - c_min + 1e-10)

    # Invert if higher = more uncertain
    if np.mean(conf[y_true == y_pred]) > np.mean(conf[y_true != y_pred]):
        conf = 1.0 - conf

    boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf >= boundaries[i]) & (conf < boundaries[i + 1])
        n_in = mask.sum()
        if n_in > 0:
            ece += (n_in / len(conf)) * abs(is_correct[mask].mean() - conf[mask].mean())
    return float(ece)
