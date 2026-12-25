#!/usr/bin/env python3
# W4: persist deployable model artifacts.
#
# Picks one showcase subject and one showcase fold, held out as the "unseen"
# test set for the demo, and trains MAET and/or DAMS-GCTAdapter on the rest
# under the same `paper_like` protocol that produced the headline baselines:
#
#     MAET      53.40% ± 9.77%  (experiments/maet_repro_ablation/run_ablation.py)
#     DAMS-GCT  42.34%          (experiments/w3_dams_gct/train_dams_gct.py)
#
# It then writes out everything the CPU inference demo needs to reload and run
# on a laptop with no dataset and no GPU:
#
#     <output_dir>/<model>/subject_<sid>_fold_<f>/model.pt         state_dict
#     <output_dir>/<model>/subject_<sid>_fold_<f>/norm_stats.json  eeg/eye mean+std
#     <output_dir>/<model>/subject_<sid>_fold_<f>/model_config.json
#     <output_dir>/<model>/subject_<sid>_fold_<f>/test_windows.npz
#     <output_dir>/<model>/subject_<sid>_fold_<f>/summary.json
#
# `paper_like` means a global per-subject z-score, fit once over ALL of the
# subject's windows before the fold split (paper §V-D), with no val carve-out,
# fixed epochs, and the final model rather than an early-stopped one.
#
# That is still leak-free for the showcase fold, which is worth spelling out
# since it looks wrong at first glance. The fold split is clip-level and the
# test clips are never trained on. The z-score statistics do include the test
# clips, but that is exactly what the paper does, and the leakage that actually
# mattered was within-clip window overlap rather than z-score statistics. See
# handoff.md for the evidence.
#
# The demo's example windows come from the showcase TEST fold, so that
# checkpoint has genuinely never seen them.
#
# Usage (HPC):
#     python export_checkpoint.py --model both --subject 1 --fold 0 \
#         --data-dir /scratch/prj/inf_emotion_recognition/DataSet/SEED-VII \
#         --output-dir demo_artifacts

import argparse
import json
import logging
import os
import sys

import numpy as np
import torch
import yaml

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
from src.models.maet import build_maet
from src.models.dams_gct import build_dams_gct_adapter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("w4_export")


# config building: mirror each model's canonical script

def build_maet_config(args):
    # Merge the MAET base yaml with the CLI overrides, using the same keys
    # build_maet reads.
    with open(args.config) as f:
        config = yaml.safe_load(f)
    config["_config_path"] = args.config
    if args.epochs:
        config["training"]["epochs"] = args.epochs
    if args.lr:
        config["training"]["learning_rate"] = args.lr
    if args.weight_decay is not None:
        config["training"]["weight_decay"] = args.weight_decay
    return config


def build_dams_config(args):
    # Assemble the config the same way experiments/w3_dams_gct/train_dams_gct.py
    # does, so the two stay in step.
    with open(args.config) as f:
        config = yaml.safe_load(f)
    with open(args.dams_config) as f:
        dams_cfg = yaml.safe_load(f)
    config["model"] = dams_cfg.get("model", {})
    config["_config_path"] = args.config
    config["_dams_config_path"] = args.dams_config
    if args.epochs:
        config["training"]["epochs"] = args.epochs
    if args.lr:
        config["training"]["learning_rate"] = args.lr
    if args.weight_decay is not None:
        config["training"]["weight_decay"] = args.weight_decay
    return config


# training for one showcase fold, paper_like protocol

def train_showcase(model_factory, model_name, config, subj, fold_idx, device):
    # Train the model on the 3 non-showcase folds under paper_like, and hand it
    # back loaded.
    #
    # Returns (model, norm_stats, test_windows). test_windows is the RAW,
    # un-normalised showcase test fold, because the demo applies norm_stats on
    # its own end.
    sid = subj["subject_id"]
    eeg_raw, eye_raw = subj["eeg"], subj["eye"]
    labels = subj["labels"]
    folds = subj["fold_ids"]

    # paper_like: global per-subject z-score fit ONCE
    em, es = zscore_fit(eeg_raw)
    ym, ys = zscore_fit(eye_raw)
    eeg_norm = (eeg_raw - em) / es
    eye_norm = (eye_raw - ym) / ys
    norm_stats = {
        "eeg_mean": em.flatten().tolist(),
        "eeg_std":  es.flatten().tolist(),
        "eye_mean": ym.flatten().tolist(),
        "eye_std":  ys.flatten().tolist(),
    }

    test_mask = folds == fold_idx
    train_mask = ~test_mask
    if test_mask.sum() == 0 or train_mask.sum() == 0:
        raise ValueError(f"Subject {sid} fold {fold_idx}: empty split")

    tr_eeg, tr_eye = eeg_norm[train_mask], eye_norm[train_mask]
    te_eeg, te_eye = eeg_norm[test_mask],  eye_norm[test_mask]

    logger.info(
        "[%s] Subject %s fold %d/%d — train=%d val=0 (paper_like) test=%d windows",
        model_name, sid, fold_idx + 1, NUM_FOLDS,
        int(train_mask.sum()), int(test_mask.sum()),
    )

    model = model_factory(config)
    result = train_one_fold(
        model,
        tr_eeg, tr_eye, labels[train_mask],
        te_eeg, te_eye, labels[test_mask],
        config, device,
    )
    logger.info("[%s] showcase fold test accuracy: %.4f", model_name, result["accuracy"])

    # Raw (un-normalised) showcase test windows, demo re-applies norm_stats.
    test_windows = {
        "eeg": eeg_raw[test_mask],
        "eye": eye_raw[test_mask],
        "labels": labels[test_mask],
        "video_ids": subj["video_ids"][test_mask],
    }
    return model, norm_stats, test_windows, float(result["accuracy"])


# persistence

def save_artifacts(model, config, norm_stats, test_windows, acc,
                   model_name, sid, fold_idx, out_dir):
    # Write out model.pt, norm_stats.json, model_config.json and
    # test_windows.npz.
    sub_dir = os.path.join(out_dir, model_name, f"subject_{sid}_fold_{fold_idx}")
    os.makedirs(sub_dir, exist_ok=True)

    torch.save(model.state_dict(), os.path.join(sub_dir, "model.pt"))

    with open(os.path.join(sub_dir, "norm_stats.json"), "w") as f:
        json.dump(norm_stats, f)

    # The exact config dict the factory was called with, minus non-serializable
    # bits, so the demo can reconstruct an architecturally-identical model.
    serialisable_config = {
        k: v for k, v in config.items()
        if k in ("dataset", "model", "training")
    }
    with open(os.path.join(sub_dir, "model_config.json"), "w") as f:
        json.dump(serialisable_config, f, indent=2)

    np.savez(
        os.path.join(sub_dir, "test_windows.npz"),
        eeg=test_windows["eeg"],
        eye=test_windows["eye"],
        labels=test_windows["labels"],
        video_ids=test_windows["video_ids"],
    )

    with open(os.path.join(sub_dir, "summary.json"), "w") as f:
        json.dump({
            "model": model_name,
            "subject_id": str(sid),
            "fold_idx": fold_idx,
            "test_accuracy": acc,
            "protocol": "paper_like",
            "n_test_windows": int(len(test_windows["labels"])),
        }, f, indent=2)

    logger.info("[%s] artifacts written to %s", model_name, sub_dir)
    return sub_dir


# main

MODELS = {
    "maet": ("maet", build_maet, build_maet_config),
    "dams_gct": ("dams_gct", build_dams_gct_adapter, build_dams_config),
}


def main():
    parser = argparse.ArgumentParser(description="W4: export a deployable checkpoint")
    parser.add_argument("--model", choices=["maet", "dams_gct", "both"], default="both")
    parser.add_argument("--subject", default="1",
                        help="Showcase subject id (default '1')")
    parser.add_argument("--fold", type=int, default=0,
                        help="Showcase fold idx 0..3 held out as demo test set")
    parser.add_argument("--config", default="configs/maet_seed_vii.yaml")
    parser.add_argument("--dams-config", default="configs/base.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output-dir", default="demo_artifacts")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    chosen = ["maet", "dams_gct"] if args.model == "both" else [args.model]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # Load once, share across models (raw features are identical).
    data_dir = args.data_dir
    if data_dir is None:
        # Fall back to a config default if present.
        with open(args.config) as f:
            data_dir = yaml.safe_load(f).get("dataset", {}).get("data_dir")
    if not data_dir:
        parser.error("--data-dir is required (or set dataset.data_dir in config)")

    logger.info("Loading SEED-VII from %s ...", data_dir)
    subjects = load_seed_vii_for_maet(data_dir)
    if not subjects:
        logger.error("No subjects loaded!")
        sys.exit(1)
    subjects = select_subjects(subjects, args.subject)
    if not args.subject:
        parser.error("--subject is required for export (pick one showcase subject)")
    subj = subjects[0]

    if not (0 <= args.fold < NUM_FOLDS):
        parser.error(f"--fold must be in 0..{NUM_FOLDS - 1}")

    os.makedirs(args.output_dir, exist_ok=True)
    manifest = {"protocol": "paper_like", "subject_id": str(args.subject),
                "fold_idx": args.fold, "models": {}}

    for name in chosen:
        label, factory, cfg_builder = MODELS[name]
        cfg = cfg_builder(args)
        cfg.setdefault("dataset", {})["data_dir"] = data_dir

        model, norm_stats, test_windows, acc = train_showcase(
            factory, label, cfg, subj, args.fold, device,
        )
        sub_dir = save_artifacts(
            model, cfg, norm_stats, test_windows, acc,
            label, args.subject, args.fold, args.output_dir,
        )
        manifest["models"][label] = {
            "dir": sub_dir,
            "test_accuracy": acc,
            "n_test_windows": int(len(test_windows["labels"])),
        }

    with open(os.path.join(args.output_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Done. Manifest at %s", os.path.join(args.output_dir, "manifest.json"))


if __name__ == "__main__":
    main()
