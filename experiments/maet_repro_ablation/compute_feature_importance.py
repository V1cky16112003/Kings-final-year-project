# Feature importance by feature-group ablation, retraining for each condition.
#
# Runs the full 4-fold CV evaluation under the honest protocol (block_size=64,
# paper_like) with one feature group zeroed at a time. Retraining per condition
# is the point: it makes the result a fair accuracy-based importance rather
# than an out-of-distribution inference artifact from feeding zeros to a model
# that never saw them.
#
# The feature groups, 8 conditions in all:
#   full_multimodal   baseline, everything present
#   eeg_only          eye features zeroed before training AND evaluation
#   eye_only          EEG features zeroed before training AND evaluation
#   drop_band_delta   EEG band 0, delta, cols 0-61, zeroed
#   drop_band_theta   EEG band 1, theta, cols 62-123, zeroed
#   drop_band_alpha   EEG band 2, alpha, cols 124-185, zeroed
#   drop_band_beta    EEG band 3, beta, cols 186-247, zeroed
#   drop_band_gamma   EEG band 4, gamma, cols 248-309, zeroed
#
# Runtime is around 2 min/subject on an A100, times 4 folds, times 8
# conditions, times however many subjects.
#
# The default is 5 representative subjects, 1, 5, 7, 12 and 14, chosen to cover
# low, mid and high performers from the MAET honest baseline distribution.
#
# Usage:
#     python experiments/maet_repro_ablation/compute_feature_importance.py \
#         --data-dir /scratch/prj/inf_emotion_recognition/DataSet/SEED-VII \
#         --output-dir runs/feature_importance \
#         --subject 1,5,7,12,14   # or 'all' for all 20

import argparse
import json
import logging
import os
import sys
from pathlib import Path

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
from experiments.maet_repro_ablation.run_ablation import build_model, resolve_device

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("feature_importance")

N_CHANNELS = 62
N_BANDS = 5
EEG_DIM = N_BANDS * N_CHANNELS   # 310
EYE_DIM = 33
BLOCK_SIZE = 64    # honest protocol

BAND_NAMES = ["delta", "theta", "alpha", "beta", "gamma"]

# Representative default subjects: one low (1,3), two mid (7,9), two high (12,14)
DEFAULT_SUBJECTS = "1,3,7,12,14"


# ---------------------------------------------------------------------------
# Feature mask functions, applied after z-score normalisation
# ---------------------------------------------------------------------------

def mask_eeg_only(eeg: np.ndarray, eye: np.ndarray):
    # Zero the eye features, keep the EEG.
    return eeg, np.zeros_like(eye)


def mask_eye_only(eeg: np.ndarray, eye: np.ndarray):
    # Zero the EEG features, keep the eye.
    return np.zeros_like(eeg), eye


def mask_drop_band(band_idx: int):
    def _fn(eeg: np.ndarray, eye: np.ndarray):
        out = eeg.copy()
        out[:, band_idx * N_CHANNELS:(band_idx + 1) * N_CHANNELS] = 0.0
        return out, eye
    return _fn


CONDITIONS = [
    ("full_multimodal", None),
    ("eeg_only",        mask_eeg_only),
    ("eye_only",        mask_eye_only),
] + [
    (f"drop_band_{BAND_NAMES[i]}", mask_drop_band(i))
    for i in range(N_BANDS)
]


# ---------------------------------------------------------------------------
# Block ID builder (same logic as run_partial_leakage.py)
# ---------------------------------------------------------------------------

def build_block_ids(video_ids, block_size):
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


def eval_condition(subjects, config, device, out_dir, condition_name, mask_fn, seed=42):
    # Run the full honest-protocol evaluation, optionally masking a feature group.
    cond_dir = Path(out_dir) / condition_name
    cond_dir.mkdir(parents=True, exist_ok=True)
    result_path = cond_dir / "result.json"

    if result_path.exists():
        logger.info("SKIP %s (already done)", condition_name)
        with open(result_path) as f:
            return json.load(f)

    per_subject_acc = {}
    all_accs = []

    for subj in subjects:
        sid = subj["subject_id"]
        subj_path = cond_dir / f"subj_{sid}.json"
        if subj_path.exists():
            with open(subj_path) as f:
                cached = json.load(f)
            per_subject_acc[sid] = cached["mean_accuracy"]
            all_accs.append(cached["mean_accuracy"])
            logger.info("RESUME %s subj %s: %.4f", condition_name, sid, cached["mean_accuracy"])
            continue

        eeg_raw, eye_raw, labels, video_ids = (
            subj["eeg"], subj["eye"], subj["labels"], subj["video_ids"]
        )

        em, es = zscore_fit(eeg_raw)
        ym, ys = zscore_fit(eye_raw)
        eeg_norm = (eeg_raw - em) / es
        eye_norm = (eye_raw - ym) / ys

        # Apply feature mask if specified
        if mask_fn is not None:
            eeg_norm, eye_norm = mask_fn(eeg_norm, eye_norm)

        block_ids = build_block_ids(video_ids, BLOCK_SIZE)
        unique_blocks = np.unique(block_ids)
        block_labels = np.array([labels[block_ids == b][0] for b in unique_blocks])

        skf = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=seed)
        fold_accs = []
        for fold_idx, (tr_b_idx, te_b_idx) in enumerate(
            skf.split(unique_blocks, block_labels)
        ):
            train_blocks = unique_blocks[tr_b_idx]
            test_blocks  = unique_blocks[te_b_idx]
            train_mask = np.isin(block_ids, train_blocks)
            test_mask  = np.isin(block_ids, test_blocks)

            model = build_model(config, "paper_equation")
            result = train_one_fold(
                model,
                eeg_norm[train_mask], eye_norm[train_mask], labels[train_mask],
                eeg_norm[test_mask],  eye_norm[test_mask],  labels[test_mask],
                config, device,
            )
            fold_accs.append(result["accuracy"])
            logger.info(
                "  [%s] subj %s fold %d/%d -> acc=%.4f",
                condition_name, sid, fold_idx + 1, NUM_FOLDS, result["accuracy"],
            )

        subj_acc = float(np.mean(fold_accs))
        per_subject_acc[sid] = subj_acc
        all_accs.append(subj_acc)
        with open(subj_path, "w") as f:
            json.dump({"subject_id": sid, "mean_accuracy": subj_acc,
                       "fold_accuracies": fold_accs}, f)
        logger.info("[%s] Subject %s: %.4f", condition_name, sid, subj_acc)

    mean_acc = float(np.mean(all_accs)) if all_accs else 0.0
    std_acc  = float(np.std(all_accs, ddof=1)) if len(all_accs) > 1 else 0.0
    result = {
        "condition": condition_name,
        "block_size": BLOCK_SIZE,
        "mean_accuracy": mean_acc,
        "std_accuracy":  std_acc,
        "n_subjects": len(all_accs),
        "per_subject_accuracy": per_subject_acc,
    }
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    logger.info("[%s] DONE: %.2f%% ± %.2f%%", condition_name, mean_acc * 100, std_acc * 100)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--output-dir", default="runs/feature_importance")
    p.add_argument("--subject", default=DEFAULT_SUBJECTS)
    p.add_argument("--device", default="auto")
    p.add_argument("--config", default="configs/maet_seed_vii.yaml")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    config["dataset"]["data_dir"] = args.data_dir
    config["training"]["learning_rate"] = 3e-4
    config["training"]["weight_decay"] = 1e-4
    config["model"]["embed_dim"] = 64

    device = resolve_device(args.device)

    if args.subject.lower() == "all":
        subj_arg = None
    else:
        subj_arg = args.subject

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    subjects = load_seed_vii_for_maet(config["dataset"]["data_dir"])
    subjects = select_subjects(subjects, subj_arg)
    logger.info("Subjects: %s | device: %s | block_size: %d",
                [s["subject_id"] for s in subjects], device, BLOCK_SIZE)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for cond_name, mask_fn in CONDITIONS:
        res = eval_condition(subjects, config, device, out_dir, cond_name, mask_fn, args.seed)
        results[cond_name] = res

    # Print summary table
    baseline = results["full_multimodal"]["mean_accuracy"]
    print("\n" + "=" * 68)
    print("FEATURE IMPORTANCE SUMMARY")
    print(f"Protocol: honest (block_size={BLOCK_SIZE}), paper_like, seed={args.seed}")
    print(f"Subjects: {[s['subject_id'] for s in subjects]}")
    print(f"\n  Baseline (full multimodal): {baseline*100:.2f}%\n")
    print(f"  {'Condition':<28}  {'Mean Acc':>9}  {'Drop (pp)':>10}")
    print("  " + "-" * 52)
    for name, res in results.items():
        if name == "full_multimodal":
            continue
        drop = (baseline - res["mean_accuracy"]) * 100
        print(f"  {name:<28}  {res['mean_accuracy']*100:8.2f}%  {drop:+9.2f}pp")
    print("=" * 68)

    summary_path = out_dir / "feature_importance_summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {summary_path}")


if __name__ == "__main__":
    main()
