#!/usr/bin/env python3
# W3 Phase-2 evaluation for DAMS-GCT.
#
# Evaluates the DAMSGCTAdapter on SEED-VII under the W3 canonical paper_like
# protocol, which is what makes its results directly comparable to the 53.40%
# honest baseline.
#
# The SEED-VII data loader, the CV fold logic and the training loop primitives
# all come from the root train_maet.py, unchanged.
#
# Usage:
#     python train_dams_gct.py --data-dir <path>

import argparse
import json
import logging
import os
import sys

import numpy as np
import torch
import yaml

# Make the repo root importable
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from train_maet import (
    NUM_FOLDS,
    load_seed_vii_for_maet,
    select_subjects,
    train_one_fold,
    zscore_fit,
)
from src.models.dams_gct import build_dams_gct_adapter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("dams_gct")


def run_evaluation(subjects, config, device, output_dir, seed=42):
    # Subject-dependent 4-fold CV under the W3 canonical paper_like protocol.
    #
    # The reference implementation is
    # experiments/maet_repro_ablation/run_ablation.py:130-229. Two things
    # define it: the global per-subject z-score is fit once, before the fold
    # loop, and there is no val split or early stopping. Training runs the full
    # epoch count and the final model is what gets evaluated.
    os.makedirs(output_dir, exist_ok=True)
    results_path = os.path.join(output_dir, "results.json")
    preds_path = os.path.join(output_dir, "predictions.json")

    all_subject_accs, per_subject, predictions = [], {}, {}
    per_subject_folds = {}

    # Check for resume state
    if os.path.exists(preds_path):
        logger.info(f"Checking {preds_path} for existing progress to resume...")
        try:
            with open(preds_path, "r") as f:
                existing_preds = json.load(f)
            # Recover completed subjects
            for sid, subj_data in existing_preds.get("subjects", {}).items():
                predictions[sid] = subj_data
                folds = subj_data["folds"]
                fold_accs = [f["accuracy"] for f in folds]
                subj_acc = float(np.mean(fold_accs))
                all_subject_accs.append(subj_acc)
                per_subject[sid] = subj_acc
                per_subject_folds[sid] = fold_accs
                logger.info(f"  Resuming: Subject {sid} already completed ({subj_acc:.4f})")
        except Exception as e:
            logger.warning(f"Could not load resume state: {e}")

    for subj in subjects:
        sid = subj["subject_id"]
        # Skip if already fully evaluated
        if str(sid) in predictions or int(sid) in predictions or sid in predictions:
            logger.info(f"Skipping Subject {sid} — already completed.")
            continue

        eeg_raw, eye_raw = subj["eeg"], subj["eye"]
        labels = subj["labels"]
        folds, videos = subj["fold_ids"], subj["video_ids"]
        logger.info(f"\n{'='*64}\nSubject {sid} | protocol=paper_like\n{'='*64}")

        # paper_like: global z-score once per subject
        em, es = zscore_fit(eeg_raw)
        ym, ys = zscore_fit(eye_raw)
        eeg_norm = (eeg_raw - em) / es
        eye_norm = (eye_raw - ym) / ys

        fold_accs = []
        fold_preds = []
        for fold_idx in range(NUM_FOLDS):
            test_mask  = folds == fold_idx
            train_mask = ~test_mask
            if test_mask.sum() == 0 or train_mask.sum() == 0:
                logger.warning(f"  Fold {fold_idx}: empty split, skipping")
                continue

            # No val carve-out; train on all 3 folds, no early stopping.
            tr_eeg, tr_eye = eeg_norm[train_mask], eye_norm[train_mask]
            te_eeg, te_eye = eeg_norm[test_mask],  eye_norm[test_mask]

            logger.info(
                f"\n  Fold {fold_idx+1}/{NUM_FOLDS} — "
                f"train={int(train_mask.sum())} val=0 (paper_like) "
                f"test={int(test_mask.sum())} windows"
            )

            model = build_dams_gct_adapter(config)

            # val_eeg=None implies fixed epochs, no early stop, final checkpoint
            result = train_one_fold(
                model,
                tr_eeg, tr_eye, labels[train_mask],
                te_eeg, te_eye, labels[test_mask],
                config, device,
            )

            fold_accs.append(result["accuracy"])
            fold_preds.append({
                "fold": fold_idx,
                "accuracy": result["accuracy"],
                "video_ids": videos[test_mask].tolist(),
                "preds": result["preds"],
                "labels": result["labels"],
            })
            logger.info(f"  Fold {fold_idx+1} accuracy: {result['accuracy']:.4f}")

        if fold_accs:
            subj_acc = float(np.mean(fold_accs))
            all_subject_accs.append(subj_acc)
            per_subject[sid] = subj_acc
            per_subject_folds[sid] = [float(a) for a in fold_accs]
            predictions[sid] = {"folds": fold_preds}
            logger.info(f"\n  Subject {sid} — 4-fold mean accuracy: {subj_acc:.4f}")

            # Checkpoint progress incrementally
            with open(preds_path, "w") as f:
                json.dump({
                    "model": "dams_gct_adapter",
                    "protocol": "paper_like",
                    "subjects": predictions,
                }, f, indent=2)

    if all_subject_accs:
        mean_acc = float(np.mean(all_subject_accs))
        std_acc = float(np.std(all_subject_accs))
        logger.info(f"\n{'='*64}")
        logger.info(f"FINAL: {mean_acc*100:.2f}% ± {std_acc*100:.2f}%  "
                    f"(n={len(all_subject_accs)} subjects)")
        logger.info(f"Honest baseline (to beat): 53.40% ± 9.77%%")
        logger.info(f"{'='*64}")

        with open(results_path, "w") as f:
            json.dump({
                "model": "dams_gct_adapter",
                "protocol": "paper_like",
                "per_subject_accuracy": per_subject,
                "per_subject_fold_accuracy": per_subject_folds,
                "mean_accuracy": mean_acc,
                "std_accuracy": std_acc,
                "honest_baseline": 0.5340,
                "config": config,
            }, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Train DAMS-GCT (W3 paper_like protocol)")
    parser.add_argument("--config", type=str, default="configs/maet_seed_vii.yaml",
                        help="Path to MAET base config (reused for dataset/optimiser)")
    parser.add_argument("--dams-config", type=str, default="configs/base.yaml",
                        help="Path to DAMS-GCT specific config overrides")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="runs/dams_gct")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subject", type=str, default=None,
                        help="Run only these subject IDs (comma-separated, e.g. '1' or '1,2,3')")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    with open(args.dams_config) as f:
        dams_cfg = yaml.safe_load(f)

    # Merge DAMS-GCT model block into the config so build_dams_gct_adapter finds it
    config["model"] = dams_cfg.get("model", {})
    config["_config_path"] = args.config
    config["_dams_config_path"] = args.dams_config

    if args.epochs:
        config["training"]["epochs"] = args.epochs
    if args.lr:
        config["training"]["learning_rate"] = args.lr
    if args.weight_decay is not None:
        config["training"]["weight_decay"] = args.weight_decay
    if args.data_dir:
        config["dataset"]["data_dir"] = args.data_dir

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    logger.info("=" * 64)
    logger.info("DAMS-GCT — SEED-VII, `paper_like` protocol (W3 canonical)")
    logger.info("=" * 64)

    subjects = load_seed_vii_for_maet(config["dataset"]["data_dir"])
    if not subjects:
        logger.error("No subjects loaded!")
        sys.exit(1)
    subjects = select_subjects(subjects, args.subject)

    run_evaluation(subjects, config, device, args.output_dir, seed=args.seed)


if __name__ == "__main__":
    main()
