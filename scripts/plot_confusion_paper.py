#!/usr/bin/env python3
"""
Paper-style confusion-matrix heatmap (matches Fig. 4 in Jiang et al., TAFFC 2025).

A single row-normalised confusion matrix (diagonal = per-emotion recall),
light background, blue colormap, percentages in each cell — the same layout
the SEED-VII paper uses for its per-emotion accuracy heatmaps.

Usage:
    python scripts/plot_confusion_paper.py \
        --preds runs/maet_canonical_noval/predictions.json \
        --out   docs/presentation_assets/confusion_matrix_paper_style.png
"""
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Paper Fig. 4 reference per-emotion accuracies (diagonal), for side-by-side sanity.
PAPER_EEG_ONLY = {        # Fig. 4a (EEG-only, total band)
    "happy": 52.68, "sad": 51.90, "fear": 66.78, "disgust": 45.85,
    "surprise": 73.57, "anger": 53.95, "neutral": 59.91,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds", required=True, help="Path to predictions.json")
    parser.add_argument("--out", default="docs/presentation_assets/confusion_matrix_paper_style.png")
    parser.add_argument("--title", default=None, help="Override the figure title")
    args = parser.parse_args()

    with open(args.preds) as f:
        data = json.load(f)

    y_true = np.array(data["y_true"])
    y_pred = np.array(data["y_pred"])
    labels = data["emotion_labels"]
    n_cls = len(labels)
    n_subj = data.get("num_subjects", "?")

    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    with np.errstate(divide="ignore", invalid="ignore"):
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        cm_norm = np.nan_to_num(cm_norm) * 100.0  # percentages, paper style

    overall_acc = (y_true == y_pred).mean() * 100

    disp = [l.capitalize() for l in labels]
    fig, ax = plt.subplots(figsize=(8.5, 7), facecolor="white")
    sns.heatmap(
        cm_norm,
        ax=ax,
        annot=True,
        fmt=".1f",
        cmap="Blues",
        vmin=0,
        vmax=100,
        linewidths=0.5,
        linecolor="white",
        xticklabels=disp,
        yticklabels=disp,
        annot_kws={"size": 11},
        cbar_kws={"shrink": 0.85, "label": "Recall (%)"},
        square=True,
    )
    ax.set_xlabel("Predicted label", fontsize=12, labelpad=10)
    ax.set_ylabel("True label", fontsize=12, labelpad=10)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    title = args.title or (
        f"MAET — 7-Emotion Confusion Matrix (row-normalised recall)\n"
        f"{n_subj} subjects, subject-dependent 4-fold CV  |  overall acc {overall_acc:.2f}%"
    )
    ax.set_title(title, fontsize=12.5, fontweight="bold", pad=14)
    fig.tight_layout()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_path}")

    print("\nPer-emotion recall (diagonal)  vs  paper Fig. 4a (EEG-only):")
    print(f"  {'emotion':<10} {'ours':>7}   {'paper':>7}")
    for i, lbl in enumerate(labels):
        paper = PAPER_EEG_ONLY.get(lbl, float("nan"))
        print(f"  {lbl:<10} {cm_norm[i,i]:>6.1f}%  {paper:>6.1f}%")


if __name__ == "__main__":
    main()
