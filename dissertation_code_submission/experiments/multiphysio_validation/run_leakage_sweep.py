#!/usr/bin/env python3
# Does the SEED-VII leakage cliff reproduce elsewhere?
#
# External validation of the central dissertation finding. On SEED-VII,
# splitting CV folds at sub-clip granularity inflates MAET's accuracy from
# around 53% (honest, clip-level) up to 100% (window-level), with the paper's
# reported 71.28% landing at a block_size of roughly 44. That currently rests
# on one dataset.
#
# This script runs the same block-size sweep on MultiPhysio-HRC, which shares
# no lab, no hardware, no elicitation paradigm, and most importantly no LDS
# smoothing with SEED-VII.
#
# Interpreting the outcome
# ------------------------
# SEED-VII's cliff comes from LDS temporal smoothing making adjacent windows
# near-duplicates. MultiPhysio's features are unsmoothed PSD and entropy, so:
#
#   A comparable cliff  means leakage is intrinsic to within-trial windowing
#                       and the SEED-VII result generalises. Strongest outcome.
#   A shallower cliff   means LDS smoothing amplifies a leakage effect that is
#                       there regardless. Also a real result, and it sharpens
#                       the SEED-VII claim rather than weakening it.
#   No cliff at all     means the mechanism is specific to smoothed features.
#                       Still publishable, and a genuine limit on the claim.
#
# None of those is a failure, and the results section should be written to
# accept whichever one turns up.
#
# Why not just call run_partial_leakage.run_block_level?
# ------------------------------------------------------
# build_block_ids, the function that actually defines the leakage, is imported
# verbatim from that module, so the split semantics are provably identical. The
# surrounding loop is reimplemented here for one reason only: it has to record
# macro-F1 as well. MultiPhysio's binary STAI target has a majority-class floor
# around 61.6%, so raw accuracy would flatter a null result. run_block_level
# records accuracy alone and hardcodes SEED-VII's 71.28% target.
#
# Usage
# -----
#   # Smoke test: 3 participants, endpoints only, 3 epochs
#   python experiments/multiphysio_validation/run_leakage_sweep.py \
#       --subject 1002,1003,1004 --block-sizes 1,clip --epochs 3 \
#       --output-dir runs/mp_smoke
#
#   # Full sweep
#   python experiments/multiphysio_validation/run_leakage_sweep.py \
#       --block-sizes 1,2,4,8,16,32,clip \
#       --output-dir runs/mp_leakage

import argparse
import json
import logging
import os
import sys

import numpy as np
import torch
import yaml
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from train_maet import NUM_FOLDS, select_subjects, train_one_fold, zscore_fit  # noqa: E402
from experiments.maet_repro_ablation.run_ablation import build_model, resolve_device  # noqa: E402
# The leakage definition itself, imported, never copied, so MultiPhysio and
# SEED-VII provably use the same block construction.
from experiments.maet_repro_ablation.run_partial_leakage import (  # noqa: E402
    block_tag,
    build_block_ids,
    parse_block_size,
)
from experiments.multiphysio_validation.load_multiphysio_for_maet import (  # noqa: E402
    DEFAULT_TARGET,
    SUPPORTED_TARGETS,
    load_multiphysio_for_maet,
    majority_class_floor,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("mp_leakage")

# SEED-VII reference points, for the comparison table only. Sources:
# plot_leakage_curve.py FULL20 table and the honest-baseline reconfirmation.
SEED_VII_REFERENCE = {
    "window_seconds": 4.0,
    "leaky_block_44": 0.7145,   # closest match to the paper's 71.28%
    "honest_clip": 0.5340,      # paper-faithful honest baseline
    "window_level": 1.0000,     # block_size=1, perfect memorisation
}


def run_block_level_mp(subjects, config, device, variant, seed, block_size, out_dir):
    # 4-fold CV per participant, folds assigned over BLOCKS of `block_size`
    # consecutive windows within a trial.
    #
    # Mirrors run_partial_leakage.run_block_level, with two differences: it also
    # records macro-F1, since the binary target is imbalanced, and it bakes in
    # no SEED-VII target accuracy.
    #
    # Normalisation and training follow the same paper_like protocol as the
    # SEED-VII sweep: global per-participant z-score fit before the split,
    # fixed epochs, no validation split, no early stopping. Holding all that
    # constant is what makes the two curves comparable in the first place.
    #
    # Resumable: per-participant intermediates get written as each participant
    # finishes, so a preempted interruptible_gpu slot only loses whichever
    # participant was in flight.
    os.makedirs(out_dir, exist_ok=True)
    subj_dir = os.path.join(out_dir, "subjects")
    os.makedirs(subj_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "configs"), exist_ok=True)

    per_subject_acc, per_subject_f1, per_subject_folds = {}, {}, {}
    all_accs, all_f1s = [], []

    for subj in subjects:
        sid = subj["subject_id"]
        subj_file = os.path.join(subj_dir, f"block_{block_tag(block_size)}_subj{sid}.json")
        if os.path.isfile(subj_file):
            with open(subj_file) as f:
                cached = json.load(f)
            per_subject_acc[sid] = cached["mean_accuracy"]
            per_subject_f1[sid] = cached["mean_macro_f1"]
            per_subject_folds[sid] = cached["fold_accuracies"]
            all_accs.append(cached["mean_accuracy"])
            all_f1s.append(cached["mean_macro_f1"])
            logger.info("Participant %s — cached (block=%s): acc=%.4f f1=%.4f",
                        sid, block_tag(block_size), cached["mean_accuracy"],
                        cached["mean_macro_f1"])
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
        block_labels = np.array([labels[block_ids == b][0] for b in unique_blocks])

        # StratifiedKFold needs >= n_splits members of each class among blocks.
        # The loader guarantees this at trial level; assert rather than let
        # sklearn silently emit degenerate folds.
        min_class = min(int((block_labels == 0).sum()), int((block_labels == 1).sum()))
        if min_class < NUM_FOLDS:
            logger.warning(
                "Participant %s block=%s: only %d blocks in the minority class "
                "(< %d folds) — skipping",
                sid, block_tag(block_size), min_class, NUM_FOLDS,
            )
            continue

        skf = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=seed)
        fold_accs, fold_f1s = [], []
        for fold_idx, (tr_b, te_b) in enumerate(skf.split(unique_blocks, block_labels)):
            train_mask = np.isin(block_ids, unique_blocks[tr_b])
            test_mask = np.isin(block_ids, unique_blocks[te_b])

            model = build_model(config, variant)
            result = train_one_fold(
                model,
                eeg_norm[train_mask], eye_norm[train_mask], labels[train_mask],
                eeg_norm[test_mask], eye_norm[test_mask], labels[test_mask],
                config, device,
            )
            f1 = f1_score(result["labels"], result["preds"],
                          average="macro", zero_division=0)
            fold_accs.append(result["accuracy"])
            fold_f1s.append(float(f1))
            logger.info(
                "  Participant %s fold %d/%d — n_blocks=%d train=%d test=%d "
                "-> acc=%.4f f1=%.4f",
                sid, fold_idx + 1, NUM_FOLDS, len(unique_blocks),
                int(train_mask.sum()), int(test_mask.sum()), result["accuracy"], f1,
            )

        subj_acc = float(np.mean(fold_accs))
        subj_f1 = float(np.mean(fold_f1s))
        per_subject_acc[sid] = subj_acc
        per_subject_f1[sid] = subj_f1
        per_subject_folds[sid] = [float(a) for a in fold_accs]
        all_accs.append(subj_acc)
        all_f1s.append(subj_f1)
        logger.info("Participant %s — 4-fold mean (block=%s): acc=%.4f f1=%.4f",
                    sid, block_tag(block_size), subj_acc, subj_f1)

        with open(subj_file, "w") as f:
            json.dump({"subject_id": sid, "mean_accuracy": subj_acc,
                       "mean_macro_f1": subj_f1,
                       "fold_accuracies": [float(a) for a in fold_accs],
                       "fold_macro_f1": fold_f1s}, f)

    mean_acc = float(np.mean(all_accs)) if all_accs else 0.0
    std_acc = float(np.std(all_accs)) if all_accs else 0.0
    mean_f1 = float(np.mean(all_f1s)) if all_f1s else 0.0
    std_f1 = float(np.std(all_f1s)) if all_f1s else 0.0

    win_s = config.get("dataset", {}).get("window_seconds", 5.0)
    unit = {
        "block_size": block_tag(block_size),
        "block_seconds": None if block_size is None else block_size * win_s,
        "model_variant": variant,
        "protocol": "paper_like",
        "dataset": "multiphysio_hrc",
        "target": config.get("dataset", {}).get("target", DEFAULT_TARGET),
        "mean_accuracy": mean_acc,
        "std_accuracy": std_acc,
        "mean_macro_f1": mean_f1,
        "std_macro_f1": std_f1,
        "n_subjects": len(all_accs),
        "majority_class_floor": config.get("_floor"),
        "per_subject_accuracy": per_subject_acc,
        "per_subject_macro_f1": per_subject_f1,
        "per_subject_fold_accuracy": per_subject_folds,
    }
    with open(os.path.join(out_dir, "configs", f"block_{block_tag(block_size)}.json"), "w") as f:
        json.dump(unit, f, indent=2)
    logger.info("BLOCK %s DONE: acc %.2f%% +/- %.2f%% | macro-F1 %.4f (n=%d)",
                block_tag(block_size), mean_acc * 100, std_acc * 100, mean_f1, len(all_accs))
    return unit


def summarise(out_dir, floor=None):
    cfg_dir = os.path.join(out_dir, "configs")
    units = []
    if os.path.isdir(cfg_dir):
        for fn in sorted(os.listdir(cfg_dir)):
            if fn.endswith(".json"):
                with open(os.path.join(cfg_dir, fn)) as f:
                    units.append(json.load(f))

    units.sort(key=lambda u: float("inf") if u["block_size"] == "clip"
               else int(u["block_size"]))

    honest = next((u for u in units if u["block_size"] == "clip"), None)
    leaky = next((u for u in units if u["block_size"] == "1"), None)
    floor = floor if floor is not None else (units[0].get("majority_class_floor") if units else None)

    inflation = None
    if honest and leaky:
        inflation = (leaky["mean_accuracy"] - honest["mean_accuracy"]) * 100

    summary = {
        "dataset": "multiphysio_hrc",
        "n_units": len(units),
        "majority_class_floor": floor,
        "seed_vii_reference": SEED_VII_REFERENCE,
        "honest_accuracy": honest["mean_accuracy"] if honest else None,
        "honest_macro_f1": honest["mean_macro_f1"] if honest else None,
        "leaky_accuracy": leaky["mean_accuracy"] if leaky else None,
        "leaky_macro_f1": leaky["mean_macro_f1"] if leaky else None,
        "inflation_pp": inflation,
        "curve": [{"block_size": u["block_size"], "block_seconds": u.get("block_seconds"),
                   "mean_accuracy": u["mean_accuracy"], "std_accuracy": u["std_accuracy"],
                   "mean_macro_f1": u["mean_macro_f1"], "n_subjects": u["n_subjects"]}
                  for u in units],
    }
    with open(os.path.join(out_dir, "leakage_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 78)
    print("MULTIPHYSIO-HRC PARTIAL-LEAKAGE CURVE  (external validation)")
    print("=" * 78)
    if floor is not None:
        print(f"Majority-class floor: {floor*100:.2f}%  "
              "<- accuracy below this is worse than guessing\n")
    print(f"{'block':>7}  {'seconds':>8}  {'accuracy':>10}  {'macro-F1':>9}  {'n':>3}")
    print("-" * 78)
    for u in units:
        secs = u.get("block_seconds")
        secs_s = "trial" if secs is None else f"{secs:.0f}s"
        print(f"{u['block_size']:>7}  {secs_s:>8}  {u['mean_accuracy']*100:9.2f}%  "
              f"{u['mean_macro_f1']:9.4f}  {u['n_subjects']:>3}")
    print("-" * 78)
    if inflation is not None:
        print(f"Honest (trial-level) : {honest['mean_accuracy']*100:.2f}%  "
              f"macro-F1 {honest['mean_macro_f1']:.4f}")
        print(f"Leaky  (window-level): {leaky['mean_accuracy']*100:.2f}%  "
              f"macro-F1 {leaky['mean_macro_f1']:.4f}")
        print(f"Leakage inflation    : {inflation:+.2f}pp")
        sv = SEED_VII_REFERENCE
        sv_infl = (sv["window_level"] - sv["honest_clip"]) * 100
        print(f"SEED-VII inflation   : {sv_infl:+.2f}pp "
              f"({sv['honest_clip']*100:.2f}% -> {sv['window_level']*100:.2f}%)")
    print("=" * 78)
    print(f"Wrote {os.path.join(out_dir, 'leakage_summary.json')}")
    return summary


def main():
    p = argparse.ArgumentParser(description="MultiPhysio-HRC leakage sweep")
    p.add_argument("--config", default="configs/multiphysio_maet.yaml")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--output-dir", default="runs/mp_leakage")
    p.add_argument("--subject", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--target", choices=SUPPORTED_TARGETS, default=None)
    # 'official' is the only safe variant here: paper_equation/band_se/band_graph
    # all reshape EEG as (B, 5, 62), which is meaningless for 88 flat features.
    p.add_argument("--model-variant", choices=["official"], default="official")
    p.add_argument("--block-sizes", default="1,2,4,8,16,32,clip")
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
    if args.target:
        config.setdefault("dataset", {})["target"] = args.target

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = resolve_device(args.device)

    ds = config.get("dataset", {})
    subjects = load_multiphysio_for_maet(
        ds.get("data_dir"),
        eye_dim=ds.get("eye_dim", 1),
        target=ds.get("target", DEFAULT_TARGET),
        label_mode=ds.get("label_mode", "median"),
    )
    subjects = select_subjects(subjects, args.subject)

    floor = majority_class_floor(subjects)
    config["_floor"] = floor
    logger.info("Loaded %d participants | majority-class floor %.2f%%",
                len(subjects), floor * 100)
    logger.info("Device: %s | variant=%s | eeg_dim=%d | target=%s",
                device, args.model_variant, ds.get("eeg_dim"),
                ds.get("target", DEFAULT_TARGET))

    block_sizes = [parse_block_size(t) for t in args.block_sizes.split(",") if t.strip()]
    for bs in block_sizes:
        unit_path = os.path.join(out_dir, "configs", f"block_{block_tag(bs)}.json")
        if os.path.exists(unit_path):
            logger.info("SKIP block=%s (already done)", block_tag(bs))
            continue
        logger.info("=" * 72)
        logger.info("BLOCK SIZE = %s", block_tag(bs))
        logger.info("=" * 72)
        run_block_level_mp(subjects, config, device, args.model_variant,
                           args.seed, bs, out_dir)

    summarise(out_dir, floor=floor)


if __name__ == "__main__":
    main()
