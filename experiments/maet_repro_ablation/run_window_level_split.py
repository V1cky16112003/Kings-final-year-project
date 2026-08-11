#!/usr/bin/env python3
# Testing the window-level split leakage hypothesis.
#
# After the 2x2 ablation and the HP sweep, architecture (~0.5pp), protocol
# (~7pp) and HP tuning (~5.5pp) between them still leave 11-16pp of the
# SEED-VII Table IV gap at 71.28% unaccounted for.
#
# The leading remaining hypothesis concerns split granularity. Our CV splits at
# CLIP level, so all windows of a video stay entirely in train or entirely in
# test. If the paper instead splits at WINDOW level, assigning individual
# 1-second DE windows to folds at random, then windows from the same clip can
# land in both train and test. Windows adjacent within a clip are heavily
# autocorrelated, being the same stimulus seconds apart, so a window-level
# split feeds near-duplicate information into training and would inflate the
# reported accuracy without the model changing at all.
#
# This script pins the winning config from Plan A (paper_equation model,
# paper_like protocol, lr=3e-4, wd=1e-4, dim=64 by default) and swaps only the
# fold-assignment granularity:
#     clip-level    the existing conditions, fold = ((video-1)%20)//5, from
#                   train_maet.load_seed_vii_for_maet
#     window-level  this script, StratifiedKFold over individual windows,
#                   ignoring clip identity entirely
#
# Both use the same paper-like normalisation, a global per-subject z-score fit
# before the split, and the same fixed-epoch, no-early-stopping training loop
# via train_one_fold with val_*=None. So whatever accuracy difference appears
# isolates the effect of split granularity.
#
# src/models/maet/ and MAET model.py are never modified.
#
# Usage
# -----
#   # Smoke test: subject 1, 3 epochs:
#   python experiments/maet_repro_ablation/run_window_level_split.py \
#       --data-dir <SEED-VII> --subject 1 --epochs 3 \
#       --output-dir runs/window_split_smoke
#
#   # Subjects 1-3, matching the Plan A HP-sweep subjects for a like-for-like
#   # comparison:
#   python experiments/maet_repro_ablation/run_window_level_split.py \
#       --data-dir <SEED-VII> --subject 1,2,3 \
#       --output-dir runs/window_split_1_3

import argparse
import json
import logging
import os
import sys

import numpy as np
import torch
import yaml
from sklearn.model_selection import StratifiedKFold

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from train_maet import (  # noqa: E402
    NUM_FOLDS,
    load_seed_vii_for_maet,
    select_subjects,
    train_one_fold,
    zscore_fit,
)
from experiments.maet_repro_ablation.run_ablation import (  # noqa: E402
    build_model,
    resolve_device,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("window_split")

TARGET_ACCURACY = 0.7128


def run_window_level(subjects, config, device, variant, seed, out_dir):
    # 4-fold CV per subject, with a WINDOW-level random split rather than a
    # clip-level one.
    #
    # Normalisation is a global per-subject z-score fit over ALL windows before
    # the split, the paper-like convention. That matches the clip-level
    # paper_like condition deliberately, so split granularity stays the only
    # variable. Training is fixed epochs, no val split, no early stopping,
    # again paper-like.
    os.makedirs(out_dir, exist_ok=True)
    per_subject_acc, per_subject_folds, predictions = {}, {}, {}
    all_accs = []

    for subj in subjects:
        sid = subj["subject_id"]
        eeg_raw, eye_raw, labels = subj["eeg"], subj["eye"], subj["labels"]

        em, es = zscore_fit(eeg_raw)
        ym, ys = zscore_fit(eye_raw)
        eeg_norm = (eeg_raw - em) / es
        eye_norm = (eye_raw - ym) / ys

        skf = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=seed)
        fold_accs, fold_preds = [], []
        for fold_idx, (train_idx, test_idx) in enumerate(skf.split(eeg_norm, labels)):
            model = build_model(config, variant)
            result = train_one_fold(
                model,
                eeg_norm[train_idx], eye_norm[train_idx], labels[train_idx],
                eeg_norm[test_idx], eye_norm[test_idx], labels[test_idx],
                config, device,
            )
            fold_accs.append(result["accuracy"])
            fold_preds.append({
                "fold": fold_idx,
                "accuracy": result["accuracy"],
                "test_window_idx": test_idx.tolist(),
                "preds": result["preds"],
                "labels": result["labels"],
            })
            logger.info("  Subject %s fold %d/%d — train=%d test=%d -> acc=%.4f",
                        sid, fold_idx + 1, NUM_FOLDS,
                        len(train_idx), len(test_idx), result["accuracy"])

        subj_acc = float(np.mean(fold_accs))
        per_subject_acc[sid] = subj_acc
        per_subject_folds[sid] = [float(a) for a in fold_accs]
        predictions[sid] = {"folds": fold_preds}
        all_accs.append(subj_acc)
        logger.info("Subject %s — 4-fold mean (window-level split): %.4f", sid, subj_acc)

    mean_acc = float(np.mean(all_accs)) if all_accs else 0.0
    std_acc = float(np.std(all_accs)) if all_accs else 0.0
    results = {
        "split": "window_level",
        "model_variant": variant,
        "protocol": "paper_like",
        "mean_accuracy": mean_acc,
        "std_accuracy": std_acc,
        "n_subjects": len(all_accs),
        "per_subject_accuracy": per_subject_acc,
        "per_subject_fold_accuracy": per_subject_folds,
        "target_accuracy": TARGET_ACCURACY,
        "config": config,
    }
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(out_dir, "predictions.json"), "w") as f:
        json.dump({"split": "window_level", "subjects": predictions}, f, indent=2)

    print("\n" + "=" * 72)
    print("WINDOW-LEVEL SPLIT RESULT")
    print("=" * 72)
    print(f"Target (paper Table IV):            {TARGET_ACCURACY*100:.2f}%")
    print(f"Window-level split mean accuracy:    {mean_acc*100:.2f}% ± {std_acc*100:.2f}%  (n={len(all_accs)})")
    print(f"Gap to target:                       {(TARGET_ACCURACY-mean_acc)*100:+.2f}pp")
    print("Per-subject:")
    for sid in sorted(per_subject_acc, key=int):
        print(f"  subj {sid}: {per_subject_acc[sid]*100:6.2f}%  (folds: "
              + ", ".join(f"{a*100:.1f}%" for a in per_subject_folds[sid]) + ")")
    print("=" * 72)
    print(f"Wrote {os.path.join(out_dir, 'results.json')}")
    return results


def main():
    p = argparse.ArgumentParser(description="Window-level split leakage test")
    p.add_argument("--config", default="configs/maet_seed_vii.yaml")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--output-dir", default="runs/window_level_split")
    p.add_argument("--subject", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--model-variant", choices=["official", "paper_equation"],
                   default="paper_equation")
    # Defaults = Plan A's best-of-grid config (lr=3e-4, wd=1e-4, dim=64).
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--embed-dim", type=int, default=64)
    args = p.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    if args.epochs is not None:
        config.setdefault("training", {})["epochs"] = args.epochs
    if args.data_dir:
        config.setdefault("dataset", {})["data_dir"] = args.data_dir
    config["training"]["learning_rate"] = args.lr
    config["training"]["weight_decay"] = args.weight_decay
    config["model"]["embed_dim"] = args.embed_dim

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = resolve_device(args.device)
    logger.info("Device: %s | model=%s | lr=%g wd=%g dim=%d",
                device, args.model_variant, args.lr, args.weight_decay, args.embed_dim)

    data_dir = config.get("dataset", {}).get("data_dir")
    subjects = load_seed_vii_for_maet(data_dir)
    subjects = select_subjects(subjects, args.subject)
    logger.info("Loaded %d subjects: %s",
                len(subjects), [s["subject_id"] for s in subjects])

    run_window_level(subjects, config, device, args.model_variant,
                     args.seed, args.output_dir)


if __name__ == "__main__":
    main()
