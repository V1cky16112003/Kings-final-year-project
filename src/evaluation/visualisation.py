"""
Visualisation Utilities — Plots for model analysis.
"""

import os
import logging
from typing import Dict, List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)
plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("husl")


def plot_confusion_matrix(cm, class_names, title="Confusion Matrix",
                          save_path=None, normalise=True):
    fig, ax = plt.subplots(figsize=(8, 6))
    data = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-10) if normalise else cm
    fmt = ".2%" if normalise else "d"
    sns.heatmap(data, annot=True, fmt=fmt, cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontweight="bold")
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_uncertainty_distribution(uncertainties, labels, class_names=None,
                                  title="Uncertainty by Class", save_path=None):
    fig, ax = plt.subplots(figsize=(10, 6))
    for cls in np.unique(labels):
        mask = labels == cls
        name = class_names[cls] if class_names and cls < len(class_names) else f"C{cls}"
        ax.hist(uncertainties[mask], bins=30, alpha=0.6, label=f"{name} (n={mask.sum()})", density=True)
    ax.set_xlabel("Uncertainty"); ax.set_ylabel("Density"); ax.set_title(title, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_reject_curve(reject_results, title="Reject-Option Accuracy", save_path=None):
    fig, ax = plt.subplots(figsize=(8, 6))
    fracs = [r["keep_fraction"] for r in reject_results]
    accs = [r["accuracy"] for r in reject_results]
    ax.plot(fracs, accs, "o-", color="#2196F3", linewidth=2, markersize=5)
    ax.fill_between(fracs, accs, alpha=0.1, color="#2196F3")
    if fracs:
        ax.axhline(accs[0], color="gray", linestyle="--", alpha=0.5, label=f"All: {accs[0]:.3f}")
    ax.set_xlabel("Kept Fraction"); ax.set_ylabel("Accuracy")
    ax.set_title(title, fontweight="bold"); ax.legend(); ax.invert_xaxis()
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_training_history(history, title="Training History", save_path=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history["train_loss"]) + 1)
    ax1.plot(epochs, history["train_loss"], label="Train", lw=2)
    ax1.plot(epochs, history["val_loss"], label="Val", lw=2)
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss"); ax1.set_title("Loss"); ax1.legend()
    ax2.plot(epochs, history["train_acc"], label="Train", lw=2)
    ax2.plot(epochs, history["val_acc"], label="Val", lw=2)
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy"); ax2.set_title("Accuracy"); ax2.legend()
    fig.suptitle(title, fontweight="bold"); plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_graph_adjacency(adj_matrix, channel_names=None, title="Learned Adjacency",
                         save_path=None):
    """Visualise the learned graph adjacency matrix."""
    fig, ax = plt.subplots(figsize=(10, 8))
    labels = channel_names or [f"Ch{i}" for i in range(adj_matrix.shape[0])]
    # Truncate labels if too many
    if len(labels) > 32:
        tick_labels = False
    else:
        tick_labels = labels

    sns.heatmap(adj_matrix, cmap="viridis", ax=ax,
                xticklabels=tick_labels, yticklabels=tick_labels,
                square=True)
    ax.set_title(title, fontweight="bold")
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_spatial_attention(weights, channel_names=None, title="Channel Attention",
                           save_path=None):
    """Bar chart of per-channel spatial attention weights."""
    fig, ax = plt.subplots(figsize=(14, 5))
    labels = channel_names or [f"Ch{i}" for i in range(len(weights))]
    colors = plt.cm.viridis(weights / (weights.max() + 1e-10))
    ax.bar(range(len(weights)), weights, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Attention Weight"); ax.set_title(title, fontweight="bold")
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
