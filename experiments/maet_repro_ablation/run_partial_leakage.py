#!/usr/bin/env python3
# Where does 71.28% fall on the leakage spectrum?
#
# The window-level split test in run_window_level_split.py proved the leakage
# hypothesis, but it proved it too strongly. Fully random window-level
# splitting gives 100.00%, perfect memorisation, while the honest clip-level
# split gives roughly 44-53%. The paper reports 71.28%, strictly between those
# two extremes, so a full random window shuffle is not a faithful model of
# whatever produced their number.
#
# This script parametrises the DEGREE of leakage by splitting at block level.
# Windows inside each clip are grouped into contiguous blocks of `block_size`
# consecutive windows, and the four CV folds are assigned over BLOCKS through
# StratifiedKFold, rather than over whole clips or over individual windows.
#
#     block_size = 1          every window is its own block. Identical to
#                             run_window_level_split.py, maximum leakage.
#     block_size = None       one block per clip. Identical to the standard
#                             clip-level split, zero leakage.
#     1 < block_size < clip   partial leakage. Only windows within block_size
#                             of each other can end up on opposite sides of a
#                             fold boundary inside the same clip.
#
# Sweeping block_size traces an accuracy-against-leakage curve, and wherever
# that curve crosses 71.28% tells us how much leakage, and what kind, would be
# needed to reproduce the paper's number.
#
# Held fixed throughout: the paper_equation model, the paper_like protocol
# (global per-subject z-score before the split, fixed 200 epochs, no early
# stopping), and by default the Plan-A winning config of lr=3e-4, wd=1e-4,
# dim=64. Those are the same settings both endpoints already used, clip-level
# at ~44% and block=1 at 100%, which is what makes the sweep directly
# comparable to those two known points.
#
# src/models/maet/ and MAET model.py are never modified.
#
# Usage
# -----
#   # Smoke test: subject 1, 2 block sizes, 3 epochs:
#   python experiments/maet_repro_ablation/run_partial_leakage.py \
#       --data-dir <SEED-VII> --subject 1 --epochs 3 \
#       --block-sizes 1,clip --output-dir runs/leakage_smoke
#
#   # Full sweep, subjects 1-3, matching the earlier experiments:
#   python experiments/maet_repro_ablation/run_partial_leakage.py \
#       --data-dir <SEED-VII> --subject 1,2,3 \
#       --block-sizes 1,2,4,8,16,clip \
#       --output-dir runs/partial_leakage_1_3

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
logger = logging.getLogger("partial_leakage")

TARGET_ACCURACY = 0.7128


def parse_block_size(tok):
    # 'clip' means None, one block per clip. Anything else is an int.
    tok = tok.strip()
    return None if tok.lower() == "clip" else int(tok)


def block_tag(block_size):
    return "clip" if block_size is None else str(block_size)


def build_block_ids(video_ids, block_size):
    # Give every window a block id: contiguous runs of `block_size` windows
    # inside each clip, or the whole clip when block_size is None.
    #
    # A clip's windows are already contiguous in the per-subject arrays, since
    # the loader appends clips in order, so grouping with np.where keeps the
    # temporal order within the clip intact.
    block_ids = np.full(len(video_ids), -1, dtype=np.int64)
    next_id = 0
    for v in np.unique(video_ids):
        idxs = np.where(video_ids == v)[0]
        if block_size is None:
            block_ids[idxs] = next_id
            next_id += 1
        else:
            n = len(idxs)
            n_blocks = int(np.ceil(n / block_size))
            for b in range(n_blocks):
                chunk = idxs[b * block_size:(b + 1) * block_size]
                block_ids[chunk] = next_id
                next_id += 1
    assert (block_ids >= 0).all()
    return block_ids


def run_block_level(subjects, config, device, variant, seed, block_size, out_dir):
    # 4-fold CV per subject, with the folds assigned over BLOCKS of
    # `block_size` consecutive windows. block_size=None means whole clips and
    # zero leakage; block_size=1 means every window is independent, which is
    # maximum leakage.
    #
    # Normalisation is a global per-subject z-score fit over ALL windows before
    # the split, the paper-like convention, matching the two endpoint
    # experiments. Training is fixed epochs with no val split and no early
    # stopping, again paper-like.
    #
    # This is resumable. Per-subject intermediates get written to
    # out_dir/subjects/ as each subject finishes, and a resubmit loads those
    # back and skips them. That matters for the slower models: DAMS-GCT runs
    # about 24 min/subject and cannot get through 20 subjects inside a single
    # interruptible_gpu slot.
    os.makedirs(out_dir, exist_ok=True)
    subj_dir = os.path.join(out_dir, "subjects")
    os.makedirs(subj_dir, exist_ok=True)

    per_subject_acc, per_subject_folds = {}, {}
    all_accs = []

    for subj in subjects:
        sid = subj["subject_id"]

        # Resume: load completed subject from intermediate file and skip.
        subj_file = os.path.join(subj_dir, f"block_{block_tag(block_size)}_subj{sid}.json")
        if os.path.isfile(subj_file):
            with open(subj_file) as f:
                cached = json.load(f)
            per_subject_acc[sid] = cached["mean_accuracy"]
            per_subject_folds[sid] = cached["fold_accuracies"]
            all_accs.append(cached["mean_accuracy"])
            logger.info("Subject %s — loaded from cache (block_size=%s): %.4f",
                        sid, block_tag(block_size), cached["mean_accuracy"])
            continue

        eeg_raw, eye_raw, labels, video_ids = (
            subj["eeg"], subj["eye"], subj["labels"], subj["video_ids"]
        )

        em, es = zscore_fit(eeg_raw)
        ym, ys = zscore_fit(eye_raw)
        eeg_norm = (eeg_raw - em) / es
        eye_norm = (eye_raw - ym) / ys

        block_ids = build_block_ids(video_ids, block_size)
        unique_blocks = np.unique(block_ids)
        block_labels = np.array(
            [labels[block_ids == b][0] for b in unique_blocks]
        )
        # Feature A: temporal delta, [eeg_norm, delta_eeg] augmentation.
        # Delta is zeroed at block boundaries; no cross-block info is added.
        if variant == "temporal_delta":
            from experiments.maet_repro_ablation.paper_equation_maet.temporal_context import (
                compute_temporal_delta,
            )
            eeg_feat = compute_temporal_delta(eeg_norm, block_ids)
        else:
            eeg_feat = eeg_norm

        skf = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=seed)
        fold_accs = []
        for fold_idx, (tr_b_idx, te_b_idx) in enumerate(
            skf.split(unique_blocks, block_labels)
        ):
            train_blocks = unique_blocks[tr_b_idx]
            test_blocks = unique_blocks[te_b_idx]
            train_mask = np.isin(block_ids, train_blocks)
            test_mask = np.isin(block_ids, test_blocks)

            model = build_model(config, variant)
            result = train_one_fold(
                model,
                eeg_feat[train_mask], eye_norm[train_mask], labels[train_mask],
                eeg_feat[test_mask], eye_norm[test_mask], labels[test_mask],
                config, device,
            )
            fold_accs.append(result["accuracy"])
            logger.info(
                "  Subject %s fold %d/%d — n_blocks=%d train=%d test=%d -> acc=%.4f",
                sid, fold_idx + 1, NUM_FOLDS, len(unique_blocks),
                int(train_mask.sum()), int(test_mask.sum()), result["accuracy"],
            )

        subj_acc = float(np.mean(fold_accs))
        per_subject_acc[sid] = subj_acc
        per_subject_folds[sid] = [float(a) for a in fold_accs]
        all_accs.append(subj_acc)
        logger.info("Subject %s — 4-fold mean (block_size=%s): %.4f",
                    sid, block_tag(block_size), subj_acc)

        # Write per-subject intermediate so preemption only loses current subject.
        with open(subj_file, "w") as f:
            json.dump({"subject_id": sid, "mean_accuracy": subj_acc,
                       "fold_accuracies": [float(a) for a in fold_accs]}, f)

    mean_acc = float(np.mean(all_accs)) if all_accs else 0.0
    std_acc = float(np.std(all_accs)) if all_accs else 0.0
    unit = {
        "block_size": block_tag(block_size),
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
    with open(os.path.join(out_dir, "configs", f"block_{block_tag(block_size)}.json"), "w") as f:
        json.dump(unit, f, indent=2)
    logger.info("BLOCK SIZE %s DONE: %.2f%% +/- %.2f%% (n=%d)",
                block_tag(block_size), mean_acc * 100, std_acc * 100, len(all_accs))
    return unit


def summarise(out_dir):
    cfg_dir = os.path.join(out_dir, "configs")
    units = []
    if os.path.isdir(cfg_dir):
        for fn in sorted(os.listdir(cfg_dir)):
            if fn.endswith(".json"):
                with open(os.path.join(cfg_dir, fn)) as f:
                    units.append(json.load(f))

    def sort_key(u):
        bs = u["block_size"]
        return float("inf") if bs == "clip" else int(bs)

    units.sort(key=sort_key)

    closest = min(units, key=lambda u: abs(u["mean_accuracy"] - TARGET_ACCURACY)) if units else None

    summary = {
        "target_accuracy": TARGET_ACCURACY,
        "n_units": len(units),
        "curve": [{"block_size": u["block_size"], "mean_accuracy": u["mean_accuracy"],
                   "std_accuracy": u["std_accuracy"]} for u in units],
        "closest_to_target": ({"block_size": closest["block_size"],
                               "mean_accuracy": closest["mean_accuracy"],
                               "gap_pp": (closest["mean_accuracy"] - TARGET_ACCURACY) * 100}
                              if closest else None),
    }
    with open(os.path.join(out_dir, "leakage_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 72)
    print("PARTIAL-LEAKAGE CURVE  (block size = windows per leakage unit)")
    print("=" * 72)
    print(f"Target (paper Table IV): {TARGET_ACCURACY*100:.2f}%\n")
    print(f"{'block_size':>10}  {'mean acc':>10}  {'gap to target':>14}")
    for u in units:
        gap = (u["mean_accuracy"] - TARGET_ACCURACY) * 100
        marker = "  <-- closest" if closest and u is closest else ""
        print(f"{u['block_size']:>10}  {u['mean_accuracy']*100:9.2f}%  {gap:+13.2f}pp{marker}")
    print("=" * 72)
    if closest:
        print(f"Closest to target: block_size={closest['block_size']} "
              f"-> {closest['mean_accuracy']*100:.2f}% "
              f"({(closest['mean_accuracy']-TARGET_ACCURACY)*100:+.2f}pp)")
    print(f"Wrote {os.path.join(out_dir, 'leakage_summary.json')}")
    return summary


def main():
    p = argparse.ArgumentParser(description="Partial window-level leakage sweep")
    p.add_argument("--config", default="configs/maet_seed_vii.yaml")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--output-dir", default="runs/partial_leakage")
    p.add_argument("--subject", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--model-variant",
                   choices=["official", "paper_equation", "band_se", "temporal_delta",
                            "dams_gct", "band_graph"],
                   default="paper_equation")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--embed-dim", type=int, default=64)
    p.add_argument("--block-sizes", default="1,2,4,8,16,clip",
                   help="Comma-separated list; 'clip' = one block per clip (no leakage).")
    p.add_argument("--summary-only", action="store_true")
    args = p.parse_args()

    out_dir = args.output_dir
    os.makedirs(os.path.join(out_dir, "configs"), exist_ok=True)

    if args.summary_only:
        summarise(out_dir)
        return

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

    data_dir = config.get("dataset", {}).get("data_dir")
    subjects = load_seed_vii_for_maet(data_dir)
    subjects = select_subjects(subjects, args.subject)
    logger.info("Loaded %d subjects: %s",
                len(subjects), [s["subject_id"] for s in subjects])

    block_sizes = [parse_block_size(t) for t in args.block_sizes.split(",") if t.strip()]
    logger.info("Device: %s | model=%s | lr=%g wd=%g dim=%d | block_sizes=%s",
                device, args.model_variant, args.lr, args.weight_decay, args.embed_dim,
                [block_tag(b) for b in block_sizes])

    for bs in block_sizes:
        unit_path = os.path.join(out_dir, "configs", f"block_{block_tag(bs)}.json")
        if os.path.exists(unit_path):
            logger.info("SKIP block_size=%s (already done)", block_tag(bs))
            continue
        logger.info("=" * 72)
        logger.info("BLOCK SIZE = %s", block_tag(bs))
        logger.info("=" * 72)
        run_block_level(subjects, config, device, args.model_variant,
                        args.seed, bs, out_dir)

    summarise(out_dir)


if __name__ == "__main__":
    main()
