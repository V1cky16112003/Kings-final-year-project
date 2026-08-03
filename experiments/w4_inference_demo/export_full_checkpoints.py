#!/usr/bin/env python3
# Persist all 20x4 checkpoints for a headline run.
#
# The canonical analysis scripts, run_ablation.py and run_partial_leakage.py,
# train each CV fold into a NamedTemporaryFile that gets deleted the moment its
# accuracy has been read. So the original 80 fold-models behind the headline
# numbers were never written to disk and cannot be recovered. This tool
# re-trains them under an identical protocol, config and seed, and this time
# keeps every fold's weights.
#
# Worth being honest about what that does and does not give you. GPU and cuDNN
# non-determinism mean the re-trained models are not bit-identical to the
# original job. They are fresh models from the same pipeline, landing at the
# same accuracy up to seed noise. That is the most that is recoverable.
#
# Two modes. Both use model_variant=paper_equation and paper_like normalisation
# (a global per-subject z-score fit once before the split), fixed 200 epochs,
# no val split:
#
#   honest  run_ablation.py run_condition (paper_equation_paper_like), 53.40%.
#           Folds are clip-level, from subj["fold_ids"], 5 clips per session
#           per fold.
#   leaky   run_partial_leakage.py run_block_level, block_size=44, 71.45%.
#           Folds are StratifiedKFold over contiguous 44-window blocks.
#
# Per subject and fold it writes:
#     <out>/<mode>/subject_<sid>_fold_<f>/model.pt         state_dict
#     <out>/<mode>/subject_<sid>_fold_<f>/norm_stats.json  eeg/eye mean+std
#     <out>/<mode>/subject_<sid>_fold_<f>/summary.json     fold test accuracy
# and once per mode:
#     <out>/<mode>/model_config.json   variant plus the config needed to rebuild
#     <out>/<mode>/manifest.json       running per-subject accuracies
#
# Resumable: any subject whose NUM_FOLDS fold-dirs already hold a model.pt gets
# skipped, so a preempted interruptible_gpu job picks up where it stopped.
#
# Usage (HPC):
#     python experiments/w4_inference_demo/export_full_checkpoints.py \
#         --mode honest \
#         --data-dir /scratch/prj/inf_emotion_recognition/DataSet/SEED-VII \
#         --output-dir runs/full_checkpoints
#     python experiments/w4_inference_demo/export_full_checkpoints.py \
#         --mode leaky  --block-size 44 \
#         --data-dir /scratch/prj/inf_emotion_recognition/DataSet/SEED-VII \
#         --output-dir runs/full_checkpoints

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

from train_maet import (
    NUM_FOLDS,
    load_seed_vii_for_maet,
    select_subjects,
    train_one_fold,
    zscore_fit,
)
# build_model (variant dispatcher) + build_block_ids live in the ablation package.
from experiments.maet_repro_ablation.run_ablation import build_model
from experiments.maet_repro_ablation.run_partial_leakage import build_block_ids

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("full_ckpt")

VARIANT = "paper_equation"  # both headlines used the paper-equation MAET variant


def build_config(args):
    # Load the base yaml, then apply the headline overrides: lr, wd, embed_dim
    # and epochs.
    with open(args.config) as f:
        config = yaml.safe_load(f)
    config.setdefault("training", {})
    config.setdefault("model", {})
    config["training"]["epochs"] = args.epochs
    config["training"]["learning_rate"] = args.lr
    config["training"]["weight_decay"] = args.weight_decay
    config["model"]["embed_dim"] = args.embed_dim
    config["dataset"] = config.get("dataset", {})
    config["dataset"]["data_dir"] = args.data_dir
    return config


def fold_splits(subj, mode, block_size, seed):
    # Yield (fold_idx, train_mask, test_mask), replicating the canonical loop.
    #
    # honest: test_mask = fold_ids == fold_idx, i.e. clip-level folds
    # leaky:  StratifiedKFold over the unique blocks of `block_size` windows
    labels = subj["labels"]
    if mode == "honest":
        folds = subj["fold_ids"]
        for fold_idx in range(NUM_FOLDS):
            test_mask = folds == fold_idx
            train_mask = ~test_mask
            if test_mask.sum() == 0 or train_mask.sum() == 0:
                continue
            yield fold_idx, train_mask, test_mask
    elif mode == "leaky":
        block_ids = build_block_ids(subj["video_ids"], block_size)
        unique_blocks = np.unique(block_ids)
        block_labels = np.array([labels[block_ids == b][0] for b in unique_blocks])
        skf = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=seed)
        for fold_idx, (tr_b, te_b) in enumerate(skf.split(unique_blocks, block_labels)):
            train_mask = np.isin(block_ids, unique_blocks[tr_b])
            test_mask = np.isin(block_ids, unique_blocks[te_b])
            yield fold_idx, train_mask, test_mask
    else:
        raise ValueError(f"Unknown mode: {mode!r}")


def subject_done(mode_dir, sid, n_expected):
    # True when every expected fold checkpoint for this subject is already on disk.
    have = sum(
        os.path.isfile(os.path.join(mode_dir, f"subject_{sid}_fold_{f}", "model.pt"))
        for f in range(n_expected)
    )
    return have >= n_expected


def main():
    p = argparse.ArgumentParser(description="Persist all 20x4 headline checkpoints")
    p.add_argument("--mode", choices=["honest", "leaky"], required=True)
    p.add_argument("--block-size", type=int, default=44,
                   help="Block size for leaky mode (ignored for honest)")
    p.add_argument("--config", default="configs/maet_seed_vii.yaml")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output-dir", default="runs/full_checkpoints")
    p.add_argument("--subject", default=None,
                   help="Comma-separated subset (default: all 20)")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--embed-dim", type=int, default=64)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    config = build_config(args)
    block_size = args.block_size if args.mode == "leaky" else None

    mode_dir = os.path.join(args.output_dir, args.mode)
    os.makedirs(mode_dir, exist_ok=True)

    # Write the reload recipe once.
    with open(os.path.join(mode_dir, "model_config.json"), "w") as f:
        json.dump({
            "model_variant": VARIANT,
            "mode": args.mode,
            "block_size": block_size,
            "protocol": "paper_like",
            "model": config["model"],
            "training": config["training"],
        }, f, indent=2)

    logger.info("Loading SEED-VII from %s ...", args.data_dir)
    subjects = load_seed_vii_for_maet(args.data_dir)
    if args.subject:
        subjects = select_subjects(subjects, args.subject)
    logger.info("mode=%s | variant=%s | block_size=%s | %d subjects | device=%s",
                args.mode, VARIANT, block_size, len(subjects), device)

    manifest = {"mode": args.mode, "block_size": block_size, "variant": VARIANT,
                "protocol": "paper_like", "seed": args.seed, "subjects": {}}
    all_subj_acc = []

    for subj in subjects:
        sid = subj["subject_id"]
        if subject_done(mode_dir, sid, NUM_FOLDS):
            logger.info("Subject %s — already complete, skipping (resume)", sid)
            # Recover its accuracy from saved summaries for the manifest.
            accs = []
            for f in range(NUM_FOLDS):
                sp = os.path.join(mode_dir, f"subject_{sid}_fold_{f}", "summary.json")
                if os.path.isfile(sp):
                    accs.append(json.load(open(sp))["test_accuracy"])
            if accs:
                manifest["subjects"][sid] = {"mean_accuracy": float(np.mean(accs)),
                                             "fold_accuracies": accs}
                all_subj_acc.append(float(np.mean(accs)))
            continue

        eeg_raw, eye_raw, labels = subj["eeg"], subj["eye"], subj["labels"]

        # paper_like: global per-subject z-score fit ONCE, before any split.
        em, es = zscore_fit(eeg_raw)
        ym, ys = zscore_fit(eye_raw)
        eeg_norm = (eeg_raw - em) / es
        eye_norm = (eye_raw - ym) / ys
        norm_stats = {
            "eeg_mean": em.flatten().tolist(), "eeg_std": es.flatten().tolist(),
            "eye_mean": ym.flatten().tolist(), "eye_std": ys.flatten().tolist(),
        }

        fold_accs = []
        for fold_idx, train_mask, test_mask in fold_splits(
            subj, args.mode, block_size, args.seed
        ):
            model = build_model(config, VARIANT)
            result = train_one_fold(
                model,
                eeg_norm[train_mask], eye_norm[train_mask], labels[train_mask],
                eeg_norm[test_mask], eye_norm[test_mask], labels[test_mask],
                config, device,
            )
            acc = float(result["accuracy"])
            fold_accs.append(acc)

            sub_dir = os.path.join(mode_dir, f"subject_{sid}_fold_{fold_idx}")
            os.makedirs(sub_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(sub_dir, "model.pt"))
            with open(os.path.join(sub_dir, "norm_stats.json"), "w") as f:
                json.dump(norm_stats, f)
            with open(os.path.join(sub_dir, "summary.json"), "w") as f:
                json.dump({"model": "maet", "variant": VARIANT, "mode": args.mode,
                           "subject_id": str(sid), "fold_idx": fold_idx,
                           "block_size": block_size, "protocol": "paper_like",
                           "test_accuracy": acc,
                           "n_test_windows": int(test_mask.sum())}, f, indent=2)
            logger.info("  Subject %s fold %d/%d -> acc=%.4f  [saved]",
                        sid, fold_idx + 1, NUM_FOLDS, acc)

        subj_mean = float(np.mean(fold_accs)) if fold_accs else 0.0
        all_subj_acc.append(subj_mean)
        manifest["subjects"][sid] = {"mean_accuracy": subj_mean,
                                     "fold_accuracies": fold_accs}
        logger.info("Subject %s — 4-fold mean: %.4f", sid, subj_mean)

        # Rewrite manifest after each subject so preemption never loses progress.
        manifest["running_mean_accuracy"] = float(np.mean(all_subj_acc))
        manifest["n_subjects_done"] = len(all_subj_acc)
        with open(os.path.join(mode_dir, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)

    mean_acc = float(np.mean(all_subj_acc)) if all_subj_acc else 0.0
    logger.info("MODE %s DONE: %.2f%% (n=%d) -> %s",
                args.mode, mean_acc * 100, len(all_subj_acc), mode_dir)


if __name__ == "__main__":
    main()
