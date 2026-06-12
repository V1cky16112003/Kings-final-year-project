#!/usr/bin/env python3
"""
Generate a confusion-matrix heatmap from predictions.json saved by train_maet.py.

Usage:
    python scripts/plot_confusion_matrix.py \
        --preds runs/maet_confusion/predictions.json \
        --out   docs/presentation_assets/confusion_matrix.png
"""
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

DARK_BG  = "#0F1923"
CARD_BG  = "#1A2535"
WHITE    = "#E8EDF2"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds", required=True, help="Path to predictions.json")
    parser.add_argument("--out",   default="docs/presentation_assets/confusion_matrix.png")
    args = parser.parse_args()

    with open(args.preds) as f:
        data = json.load(f)

    y_true  = np.array(data["y_true"])
    y_pred  = np.array(data["y_pred"])
    labels  = data["emotion_labels"]
    n_cls   = len(labels)
    n_subj  = data.get("num_subjects", "?")

    # Raw confusion matrix
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    # Row-normalised (recall per class)
    with np.errstate(divide="ignore", invalid="ignore"):
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        cm_norm = np.nan_to_num(cm_norm)

    overall_acc = (y_true == y_pred).mean() * 100

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), facecolor=DARK_BG)

    for ax, matrix, title, fmt, vmax, cmap in [
        (axes[0], cm_norm, "Normalised (Row = Recall)", ".2f", 1.0, "Blues"),
        (axes[1], cm,      "Raw Counts",                "d",   None, "YlOrRd"),
    ]:
        ax.set_facecolor(CARD_BG)
        sns.heatmap(
            matrix,
            ax=ax,
            annot=True,
            fmt=fmt,
            cmap=cmap,
            linewidths=0.5,
            linecolor="#0F1923",
            xticklabels=[l.capitalize() for l in labels],
            yticklabels=[l.capitalize() for l in labels],
            vmin=0,
            vmax=vmax,
            annot_kws={"size": 11, "color": "white"},
            cbar_kws={"shrink": 0.8},
        )
        ax.set_title(title, color=WHITE, fontsize=13, fontweight="bold", pad=12)
        ax.set_xlabel("Predicted", color=WHITE, fontsize=11, labelpad=8)
        ax.set_ylabel("True", color=WHITE, fontsize=11, labelpad=8)
        ax.tick_params(colors=WHITE, labelsize=10)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", color=WHITE)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, color=WHITE)
        for _, spine in ax.spines.items():
            spine.set_visible(False)
        cbar = ax.collections[0].colorbar
        cbar.ax.tick_params(colors=WHITE, labelsize=9)
        cbar.outline.set_edgecolor(CARD_BG)

    fig.suptitle(
        f"MAET Confusion Matrix — 7 Emotions | {n_subj} subjects | "
        f"Overall acc: {overall_acc:.1f}%",
        fontsize=14, fontweight="bold", color=WHITE, y=1.01,
    )
    fig.tight_layout()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    print(f"Saved: {out_path}")

    print("\nPer-class recall:")
    for i, lbl in enumerate(labels):
        print(f"  {lbl:<10} {cm_norm[i,i]*100:.1f}%")

if __name__ == "__main__":
    main()
