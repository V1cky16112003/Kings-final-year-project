#!/usr/bin/env python3
# W1: isolate the 34.34% against 53.40% inconsistency.
#
# Two different "zero-leakage" numbers turned up in this investigation:
#
#   34.34%, on subjects 1-3, from run_partial_leakage.py's block_size=clip
#   unit. That pipeline uses the paper_equation model variant, a GLOBAL
#   per-subject z-score fit over ALL windows before the split (so the test
#   windows are inside the z-score statistics), a fixed 200 epochs with no
#   early stopping and no val, and StratifiedKFold(shuffle=True) over whole
#   clips.
#
#   53.40%, on the full 20 subjects, from train_maet.py's run_evaluation().
#   That uses the official model variant from src/models/maet/, a z-score fit
#   on INNER-TRAIN ONLY within each fold, val-based early stopping with the
#   test fold never touched for selection, and the deterministic clip_to_fold()
#   mapping, fold = ((video_idx-1) % 20) // 5.
#
# So the two differ in at least four confounded ways at once: the subject set,
# the model variant, the z-score leakage, the training and early-stopping
# protocol, and on top of all that the fold-assignment mechanism itself,
# StratifiedKFold-over-clips against clip_to_fold().
#
# This script isolates only the last of those. It pins the canonical honest
# protocol (official model, train-only z-score, val-based early stopping, which
# is run_evaluation()'s per-fold logic reused verbatim) and swaps nothing but
# the fold-assignment mechanism, on the same subject set. Any accuracy delta
# that survives can therefore only come from how folds are assigned.
#
# The two methods being compared:
#   clip_to_fold      the paper's deterministic 4-clips-per-session-per-fold
#                     mapping, from train_maet.py.
#   stratified_clip   StratifiedKFold(shuffle=True) over whole clips, which is
#                     block_size=clip in run_partial_leakage.py's sense,
#                     emotion-stratified, on the same seeds the canonical
#                     harness uses for its val split.
#
# --seeds averages over several seeds. W1 asked for this because the previously
# reported std captured subject variance only, leaving the seed-noise axis
# missing.
#
# src/models/maet/, MAET model.py and train_maet.py are never modified. This
# script imports from train_maet.py and reimplements the per-fold loop locally
# with an injected fold-id source, the same pattern run_partial_leakage.py and
# run_window_level_split.py already use in this directory.
#
# Usage
# -----
#   # Smoke test: subject 1, 2 seeds, few epochs
#   python experiments/maet_repro_ablation/run_split_method_comparison.py \
#       --data-dir <SEED-VII> --subject 1 --epochs 3 --seeds 42,43 \
#       --output-dir runs/w1_split_smoke
#
#   # Full W1 diagnostic: subjects 1-3 (fast), 3 seeds, full epochs
#   python experiments/maet_repro_ablation/run_split_method_comparison.py \
#       --data-dir <SEED-VII> --subject 1,2,3 --seeds 42,43,44 \
#       --output-dir runs/w1_split_comparison_1_3
#
#   # Full-20 apples-to-apples reconfirmation, the actual W1 deliverable
#   python experiments/maet_repro_ablation/run_split_method_comparison.py \
#       --data-dir <SEED-VII> --seeds 42,43,44 \
#       --output-dir runs/w1_split_comparison_full20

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
    build_maet,
    clip_level_val_split,
    clip_to_fold,
    load_seed_vii_for_maet,
    select_subjects,
    train_one_fold,
    zscore_fit,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("split_method_comparison")

TARGET_ACCURACY = 0.7128
HONEST_BASELINE_FULL20 = 0.5340  # run_evaluation(), full 20 subjects, job 35337654


def fold_ids_clip_to_fold(video_ids: np.ndarray, labels: np.ndarray, seed: int) -> np.ndarray:
    # The canonical deterministic mapping, the one run_evaluation() already uses.
    return np.array([clip_to_fold(int(v)) for v in video_ids], dtype=np.int64)


def fold_ids_stratified_clip(video_ids: np.ndarray, labels: np.ndarray, seed: int) -> np.ndarray:
    # StratifiedKFold(shuffle=True) over WHOLE CLIPS, i.e. block_size=clip,
    # emotion-stratified, then broadcast back out to windows.
    #
    # This is exactly the fold-assignment mechanism from run_partial_leakage.py's
    # block_size=clip unit, pulled out on its own and away from that pipeline's
    # other protocol differences.
    clips = np.unique(video_ids)
    clip_label = np.array([labels[video_ids == c][0] for c in clips])
    skf = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=seed)
    clip_fold = np.full(len(clips), -1, dtype=np.int64)
    for fold_idx, (_, te_idx) in enumerate(skf.split(clips, clip_label)):
        clip_fold[te_idx] = fold_idx
    assert (clip_fold >= 0).all()
    clip_to_fold_map = dict(zip(clips.tolist(), clip_fold.tolist()))
    return np.array([clip_to_fold_map[int(v)] for v in video_ids], dtype=np.int64)


FOLD_METHODS = {
    "clip_to_fold": fold_ids_clip_to_fold,
    "stratified_clip": fold_ids_stratified_clip,
}


def run_one_method(subjects, config, device, method_name, fold_id_fn, val_frac, seed, out_dir):
    # A replica of train_maet.run_evaluation()'s per-fold logic: val-based
    # early stopping, train-only z-score, the official build_maet model. The
    # one change is that the fold assignment comes from fold_id_fn(...) instead
    # of subj['fold_ids'].
    #
    # Keeping the rest verbatim is deliberate. The fold-id source is meant to
    # be the only difference, otherwise the comparison means nothing.
    all_subject_accs, per_subject = [], {}

    for subj in subjects:
        sid = subj["subject_id"]
        eeg, eye, labels = subj["eeg"], subj["eye"], subj["labels"]
        videos = subj["video_ids"]
        folds = fold_id_fn(videos, labels, seed)
        logger.info(f"\n{'='*64}\n[{method_name}] Subject {sid} (seed={seed})\n{'='*64}")

        fold_accs = []
        for fold_idx in range(NUM_FOLDS):
            test_mask = folds == fold_idx
            train_mask = ~test_mask
            if test_mask.sum() == 0 or train_mask.sum() == 0:
                logger.warning(f"  Fold {fold_idx}: empty split, skipping")
                continue

            val_within = clip_level_val_split(
                videos[train_mask], labels[train_mask], val_frac, seed + fold_idx
            )
            inner_train = train_mask.copy()
            inner_train[np.where(train_mask)[0][val_within]] = False
            val_mask_global = np.zeros(len(folds), dtype=bool)
            val_mask_global[np.where(train_mask)[0][val_within]] = True

            eeg_mean, eeg_std = zscore_fit(eeg[inner_train])
            eye_mean, eye_std = zscore_fit(eye[inner_train])
            def zs_eeg(x, m=eeg_mean, s=eeg_std): return (x - m) / s
            def zs_eye(x, m=eye_mean, s=eye_std): return (x - m) / s

            logger.info(
                f"  Fold {fold_idx+1}/{NUM_FOLDS} — inner_train={int(inner_train.sum())} "
                f"val={int(val_mask_global.sum())} test={int(test_mask.sum())} windows"
            )
            model = build_maet(config)
            result = train_one_fold(
                model,
                zs_eeg(eeg[inner_train]), zs_eye(eye[inner_train]), labels[inner_train],
                zs_eeg(eeg[test_mask]),   zs_eye(eye[test_mask]),   labels[test_mask],
                config, device,
                val_eeg=zs_eeg(eeg[val_mask_global]),
                val_eye=zs_eye(eye[val_mask_global]),
                val_labels=labels[val_mask_global],
            )
            fold_accs.append(result["accuracy"])
            logger.info(f"  Fold {fold_idx+1} accuracy: {result['accuracy']:.4f}")

        if fold_accs:
            subj_acc = float(np.mean(fold_accs))
            all_subject_accs.append(subj_acc)
            per_subject[sid] = subj_acc
            logger.info(f"  Subject {sid} — 4-fold mean ({method_name}, seed={seed}): {subj_acc:.4f}")

    mean_acc = float(np.mean(all_subject_accs)) if all_subject_accs else 0.0
    std_acc = float(np.std(all_subject_accs)) if all_subject_accs else 0.0
    unit = {
        "method": method_name,
        "seed": seed,
        "mean_accuracy": mean_acc,
        "std_accuracy": std_acc,
        "n_subjects": len(all_subject_accs),
        "per_subject_accuracy": per_subject,
    }
    os.makedirs(os.path.join(out_dir, "configs"), exist_ok=True)
    with open(os.path.join(out_dir, "configs", f"{method_name}_seed{seed}.json"), "w") as f:
        json.dump(unit, f, indent=2)
    logger.info(f"[{method_name} seed={seed}] DONE: {mean_acc*100:.2f}% ± {std_acc*100:.2f}% (n={len(all_subject_accs)})")
    return unit


def summarise(out_dir):
    cfg_dir = os.path.join(out_dir, "configs")
    units = []
    for fn in sorted(os.listdir(cfg_dir)):
        if fn.endswith(".json"):
            with open(os.path.join(cfg_dir, fn)) as f:
                units.append(json.load(f))

    by_method = {}
    for u in units:
        by_method.setdefault(u["method"], []).append(u["mean_accuracy"])

    summary = {
        "target_accuracy": TARGET_ACCURACY,
        "honest_baseline_full20_reference": HONEST_BASELINE_FULL20,
        "by_method_seed_averaged": {
            m: {"mean_accuracy": float(np.mean(accs)), "std_accuracy": float(np.std(accs)), "n_seeds": len(accs)}
            for m, accs in by_method.items()
        },
        "units": units,
    }
    with open(os.path.join(out_dir, "split_comparison_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 72)
    print("SPLIT-METHOD COMPARISON (isolating fold-assignment mechanism only)")
    print("=" * 72)
    for m, stats in summary["by_method_seed_averaged"].items():
        print(f"  {m:>18}: {stats['mean_accuracy']*100:6.2f}% ± {stats['std_accuracy']*100:.2f}% "
              f"(seed-averaged over {stats['n_seeds']} seeds)")
    print("=" * 72)
    if len(summary["by_method_seed_averaged"]) == 2:
        vals = list(summary["by_method_seed_averaged"].values())
        delta = abs(vals[0]["mean_accuracy"] - vals[1]["mean_accuracy"]) * 100
        print(f"|delta| between fold-assignment methods: {delta:.2f}pp")
        print("  -> small delta = splitting mechanism is NOT the cause of the")
        print("     34.34%/53.40% gap (the other 3 confounds explain it).")
        print("     large delta = fold-assignment mechanism itself matters.")
    print(f"Wrote {os.path.join(out_dir, 'split_comparison_summary.json')}")
    return summary


def main():
    p = argparse.ArgumentParser(description="W1: isolate the split-method vs protocol confound")
    p.add_argument("--config", default="configs/maet_seed_vii.yaml")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--output-dir", default="runs/w1_split_comparison")
    p.add_argument("--subject", default=None, help="Comma-separated subject IDs; default = all loaded")
    p.add_argument("--device", default="auto")
    p.add_argument("--seeds", default="42,43,44", help="Comma-separated seeds to average over")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--methods", default="clip_to_fold,stratified_clip")
    p.add_argument("--lr", type=float, default=None,
                   help="Override learning_rate; default = whatever --config specifies. "
                        "Pass 3e-4 to match the winning tuned config (job 35337654's 53.40%% baseline).")
    p.add_argument("--weight-decay", type=float, default=None,
                   help="Override weight_decay; pass 1e-4 to match the winning tuned config.")
    p.add_argument("--embed-dim", type=int, default=None,
                   help="Override model embed_dim; the winning tuned config already uses 64 (config default).")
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
    if args.lr is not None:
        config.setdefault("training", {})["learning_rate"] = args.lr
    if args.weight_decay is not None:
        config.setdefault("training", {})["weight_decay"] = args.weight_decay
    if args.embed_dim is not None:
        config.setdefault("model", {})["embed_dim"] = args.embed_dim

    from experiments.maet_repro_ablation.run_ablation import resolve_device  # noqa: E402
    device = resolve_device(args.device)

    data_dir = config.get("dataset", {}).get("data_dir")
    subjects = load_seed_vii_for_maet(data_dir)
    subjects = select_subjects(subjects, args.subject)
    logger.info("Loaded %d subjects: %s", len(subjects), [s["subject_id"] for s in subjects])

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    logger.info("Device: %s | methods=%s | seeds=%s", device, methods, seeds)

    for method_name in methods:
        fold_id_fn = FOLD_METHODS[method_name]
        for seed in seeds:
            unit_path = os.path.join(out_dir, "configs", f"{method_name}_seed{seed}.json")
            if os.path.exists(unit_path):
                logger.info("SKIP %s seed=%d (already done)", method_name, seed)
                continue
            torch.manual_seed(seed)
            np.random.seed(seed)
            run_one_method(subjects, config, device, method_name, fold_id_fn, args.val_frac, seed, out_dir)

    summarise(out_dir)


if __name__ == "__main__":
    main()
