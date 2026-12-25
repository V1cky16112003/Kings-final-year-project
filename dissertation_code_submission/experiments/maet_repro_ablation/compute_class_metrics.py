# Post-hoc per-class metrics for the headline honest-baseline run: macro-F1,
# per-class recall and the confusion matrix.
#
# The run in question is job 35337654, paper_equation model under the
# paper_like protocol, 53.40% +/- 9.77%.
#
# This reads the saved predictions.json, so there is no retraining and no need
# for HPC or dataset access.
#
# Usage:
#     python experiments/maet_repro_ablation/compute_class_metrics.py
import json
import os

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score

HERE = os.path.dirname(os.path.abspath(__file__))
PRED_PATH = os.path.join(HERE, "data", "predictions_35337654.json")
OUT_JSON = os.path.join(HERE, "data", "class_metrics_35337654.json")
OUT_FIG = os.path.join(HERE, "figures", "confusion_matrix.png")

CLASS_NAMES = ["happy", "sad", "fear", "disgust", "surprise", "anger", "neutral"]


def load_all_preds_labels(pred_path):
    with open(pred_path) as f:
        data = json.load(f)
    all_preds, all_labels = [], []
    for sid, subj in data["subjects"].items():
        for fold in subj["folds"]:
            all_preds.extend(fold["preds"])
            all_labels.extend(fold["labels"])
    return np.array(all_preds), np.array(all_labels)


def main():
    y_pred, y_true = load_all_preds_labels(PRED_PATH)
    print(f"Total windows: {len(y_true)} (across 20 subjects x 4 folds)")

    macro_f1 = f1_score(y_true, y_pred, average="macro")
    per_class_recall = recall_score(y_true, y_pred, average=None, labels=list(range(7)))
    report = classification_report(
        y_true, y_pred, labels=list(range(7)), target_names=CLASS_NAMES, output_dict=True
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(7)))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    print(f"\nMacro-F1: {macro_f1:.4f}")
    print("\nPer-class recall:")
    for name, r in zip(CLASS_NAMES, per_class_recall):
        print(f"  {name:>9s}: {r:.4f}")

    summary = {
        "source": "job 35337654, paper_equation + paper_like, 53.40% +/- 9.77% headline baseline",
        "n_windows": int(len(y_true)),
        "macro_f1": float(macro_f1),
        "per_class_recall": {name: float(r) for name, r in zip(CLASS_NAMES, per_class_recall)},
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_row_normalised": cm_norm.tolist(),
    }
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved numeric summary -> {OUT_JSON}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(7))
    ax.set_yticks(range(7))
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"MAET honest baseline (53.40%) — confusion matrix\nmacro-F1={macro_f1:.3f}")
    for i in range(7):
        for j in range(7):
            ax.text(
                j, i, f"{cm_norm[i, j]:.2f}",
                ha="center", va="center",
                color="white" if cm_norm[i, j] > 0.5 else "black",
                fontsize=8,
            )
    fig.colorbar(im, ax=ax, label="row-normalised fraction")
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT_FIG), exist_ok=True)
    fig.savefig(OUT_FIG, dpi=150)
    print(f"Saved confusion matrix figure -> {OUT_FIG}")


if __name__ == "__main__":
    main()
