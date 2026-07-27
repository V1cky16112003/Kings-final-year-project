#!/usr/bin/env python3
"""
load_multiphysio_for_maet.py — MultiPhysio-HRC adapter for the leakage sweep
============================================================================
External validation of the SEED-VII leakage finding on a genuinely independent
dataset. This module emits the *same per-subject dict contract* as
`train_maet.load_seed_vii_for_maet`, so `run_partial_leakage.build_block_ids`
and `run_block_level` work against MultiPhysio-HRC essentially unchanged.

Why this dataset
----------------
MultiPhysio-HRC (SUPSI) differs from SEED-VII on every axis that matters for
the claim: different lab, 12-channel *dry* Bitbrain Diadem vs 62-channel wet
NeuroScan, PSD+entropy features with **no LDS smoothing**, and industrial
human-robot-collaboration stress rather than film clips. If the leakage cliff
reproduces here it is a property of within-trial windowing, not of SEED-VII.

Contract mapping
----------------
    SEED-VII                        MultiPhysio-HRC
    --------                        ---------------
    subject                         ID (participant)
    clip / video_id                 (ID, Class, Repetition) group
    within-clip window order        Window column (ascending)
    eeg (T, 310) DE_LDS             eeg (T, 88) PSD + entropy + ratios
    eye (T, 33)                     zeros (T, eye_dim) — EEG-only, see below

EEG-only by design
------------------
The leakage mechanism under test is EEG-feature autocorrelation, so this
validation is deliberately unimodal. MAET supports unimodal EEG natively.
The eye branch is fed zeros purely to satisfy the existing call signature;
`zscore_fit` clamps zero-variance features to std=1.0 (train_maet.py:243), so
the branch contributes a constant and cannot leak. Facial action units were
considered and rejected: `aus_data.csv` has no Window column, and the only
alternative second modality (`bio_features_60s.csv`) is windowed at 60s
against EEG's 5s, so broadcasting it would *manufacture* within-trial leakage
and confound the very effect being measured.

⚠️ Two join landmines in the published CSVs
-------------------------------------------
1. `Repetition` is 0-indexed in eeg_features_5s.csv but 1-indexed in labels.csv.
2. `Class` casing differs: EEG has `hanoi`/`mat`/`n-back`; labels have
   `Hanoi`/`MAT`/`N-Back`. There is also one genuine name difference,
   `vr-job-sim` vs `vr-job simulator`.

Measured join match rates on the real files (all three fixes are needed):
    naive                                  448 / 824 trials  (54.4%)
    Repetition+1 only                      575 / 824         (69.8%)
    + Class.lower()                        724 / 824         (87.9%)
    + vr-job-sim alias                     732 / 824         (88.8%)  <- correct

Both fixes are applied below and the result is asserted, because a silent
partial join would corrupt every downstream number without raising anything.

Usage
-----
    python experiments/multiphysio_validation/load_multiphysio_for_maet.py \
        --data-dir "/scratch/prj/inf_emotion_recognition/DataSet/Multiphysio HRC" \
        --verify
"""

import argparse
import logging
import os
from typing import Dict, List

import numpy as np
import pandas as pd

logger = logging.getLogger("multiphysio_loader")

# ── Join normalisation ───────────────────────────────────────────────────────
# Applied after lowercasing both sides. Only one genuine name difference exists.
CLASS_ALIASES = {
    "vr-job simulator": "vr-job-sim",
}

# Non-feature key columns in eeg_features_5s.csv; everything else is a feature.
KEY_COLS = ["ID", "Class", "Repetition", "Window"]

# ── Classification target ────────────────────────────────────────────────────
# Default: STAI-Y1 state anxiety. Day 1 of the MultiPhysio protocol is explicitly
# "Baseline and Stress Induction", so state anxiety is the dataset's headline
# affective label and the closest analogue to SEED-VII's emotion labels.
#
# Chosen empirically. Measured usable cohort under a per-participant median
# split, requiring >= 4 trials per class (see MIN_TRIALS_PER_CLASS):
#
#     target            unique values   participants   windows   window floor
#     ---------------   -------------   ------------   -------   ------------
#     STAI                         51             45     32275          61.5%
#     NASA                         48             46     32595          61.9%
#     Mental_Demand                11             43     31465          67.1%
#     Dominance                     5             31     23061          65.0%
#     Valence                       5             28     20867          67.1%
#     Arousal                       5             27     19414          67.4%
#
# The SAM scales (Valence/Arousal/Dominance) are coarse 1-5 integers, so a
# per-participant median split ties heavily and strands ~40% of the cohort
# below the 4-trials-per-class threshold. STAI and NASA are effectively
# continuous and keep nearly the whole cohort.
DEFAULT_TARGET = "STAI"
SUPPORTED_TARGETS = [
    "STAI", "NASA", "Valence", "Arousal", "Dominance",
    "Effort", "Frustration", "Mental_Demand", "Temporal_Demand",
]

# Binarisation mode.
#   "median" (default) — split each participant at their OWN median trial score.
#       Standard for subject-dependent affective classification, since
#       participants use rating scales very differently (measured positive rates
#       under a fixed valence threshold ranged from 16% to 95% across
#       participants). Keeps the majority-class floor low and, critically,
#       leaves enough minority-class trials per participant for 4-fold CV.
#   "global" — one cohort-wide threshold at the pooled median. Retained for
#       comparison only; it reproduces the imbalance described above.
#
# Each participant needs at least MIN_TRIALS_PER_CLASS trials in BOTH classes,
# otherwise StratifiedKFold(4) degenerates into folds with no minority-class
# members and the per-fold accuracy becomes meaningless.
MIN_TRIALS_PER_CLASS = 4

# Minimum joined groups expected. Real value is 724/824; anything materially
# below this means the join regressed and must fail loudly rather than degrade.
MIN_JOINED_GROUPS = 700

# Windows per trial: median 38, p25 24. Groups shorter than this cannot support
# a meaningful block-size sweep (a block would be the whole trial).
MIN_WINDOWS_PER_GROUP = 8

EEG_WINDOW_SECONDS = 5.0  # vs SEED-VII's 4.0 — matters for the x-axis rescaling


def _normalise_class(series: pd.Series) -> pd.Series:
    """Lowercase, strip, then apply the alias map. Both sides of the join."""
    out = series.astype(str).str.strip().str.lower()
    return out.replace(CLASS_ALIASES)


def load_multiphysio_for_maet(
    data_dir: str,
    eye_dim: int = 1,
    min_windows: int = MIN_WINDOWS_PER_GROUP,
    target: str = DEFAULT_TARGET,
    label_mode: str = "median",
    min_trials_per_class: int = MIN_TRIALS_PER_CLASS,
    strict: bool = True,
) -> List[Dict]:
    """Load MultiPhysio-HRC EEG features and a binarised questionnaire target.

    Returns per-subject dicts matching `load_seed_vii_for_maet`:
      {
        "subject_id": str,
        "eeg":       ndarray (T, 88)  raw, un-normalised,
        "eye":       ndarray (T, eye_dim)  zeros (EEG-only validation),
        "labels":    ndarray (T,)     0/1  (target below/above split point),
        "fold_ids":  ndarray (T,)     0..3 (trial-level, informational),
        "video_ids": ndarray (T,)     dense trial ids, contiguous per trial,
        "intensity": ndarray (T,)     1.0  (no analogue in this dataset),
      }
    """
    if target not in SUPPORTED_TARGETS:
        raise ValueError(f"Unsupported target {target!r}; choose from {SUPPORTED_TARGETS}")

    feat_dir = os.path.join(data_dir, "features")
    eeg_path = os.path.join(feat_dir, "eeg_features_5s.csv")
    lab_path = os.path.join(feat_dir, "labels.csv")

    for p in (eeg_path, lab_path):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Required MultiPhysio file missing: {p}")

    eeg_df = pd.read_csv(eeg_path)
    lab_df = pd.read_csv(lab_path)
    logger.info("Read eeg_features_5s.csv %s, labels.csv %s",
                eeg_df.shape, lab_df.shape)

    feature_cols = [c for c in eeg_df.columns if c not in KEY_COLS]
    if len(feature_cols) != 88:
        logger.warning("Expected 88 EEG feature columns, found %d", len(feature_cols))

    # ── Landmine 1 + 2: align Repetition indexing and Class casing ───────────
    eeg_df = eeg_df.copy()
    eeg_df["_class"] = _normalise_class(eeg_df["Class"])
    eeg_df["_rep"] = eeg_df["Repetition"].astype(int) + 1  # 0-indexed -> 1-indexed

    lab_df = lab_df.copy()
    lab_df["_class"] = _normalise_class(lab_df["Class"])
    lab_df["_rep"] = lab_df["Repetition"].astype(int)      # already 1-indexed

    lab_small = lab_df[["ID", "_class", "_rep", target]].dropna(subset=[target])
    lab_small = lab_small.drop_duplicates(subset=["ID", "_class", "_rep"])

    merged = eeg_df.merge(lab_small, on=["ID", "_class", "_rep"], how="inner")

    n_joined = merged.groupby(["ID", "_class", "_rep"], sort=False).ngroups
    n_label_groups = lab_small.groupby(["ID", "_class", "_rep"], sort=False).ngroups
    logger.info("Joined %d groups (label file has %d) — %.1f%% matched",
                n_joined, n_label_groups, 100.0 * n_joined / max(n_label_groups, 1))
    if strict and n_joined < MIN_JOINED_GROUPS:
        raise AssertionError(
            f"Join produced only {n_joined} groups, expected >= {MIN_JOINED_GROUPS}. "
            "The Repetition offset or Class alias map has regressed — refusing to "
            "continue, since a partial join corrupts every downstream number."
        )

    # ── NaN guard on features ───────────────────────────────────────────────
    n_nan_rows = int(merged[feature_cols].isna().any(axis=1).sum())
    if n_nan_rows:
        logger.warning("Dropping %d rows containing NaN feature values", n_nan_rows)
        merged = merged[~merged[feature_cols].isna().any(axis=1)]

    # ── Binarise the target ─────────────────────────────────────────────────
    if label_mode == "global":
        # One cohort-wide threshold at the pooled median of trial scores.
        trial_vals = (
            merged.groupby(["ID", "_class", "_rep"], sort=False)[target].first()
        )
        merged["_label"] = (merged[target] > trial_vals.median()).astype(np.int64)
    elif label_mode == "median":
        # Split each participant at their own median TRIAL score (not median
        # window, which would weight long trials more heavily).
        trial_vals = (
            merged.groupby(["ID", "_class", "_rep"], sort=False)[target]
            .first()
            .reset_index()
        )
        medians = trial_vals.groupby("ID")[target].median()
        merged["_median"] = merged["ID"].map(medians)
        merged["_label"] = (merged[target] > merged["_median"]).astype(np.int64)

        # Coarse targets (the 1-5 SAM scales) tie heavily at the median, so
        # `> median` can collapse a participant to a single class. For those,
        # retry at `>= median`, which splits the tie the other way. STAI/NASA
        # are effectively continuous and rarely need this.
        for pid, pdf in merged.groupby("ID", sort=False):
            trial_lab = pdf.groupby(["_class", "_rep"], sort=False)["_label"].first()
            if trial_lab.nunique() >= 2:
                continue
            mask = merged["ID"] == pid
            merged.loc[mask, "_label"] = (
                merged.loc[mask, target] >= merged.loc[mask, "_median"]
            ).astype(np.int64)
    else:
        raise ValueError(f"Unknown label_mode {label_mode!r}; use 'median' or 'global'")

    # ── Contiguity: windows must be in temporal order within each trial ─────
    # build_block_ids() slices contiguous runs out of the per-subject arrays,
    # so this sort is a correctness requirement, not a cosmetic one.
    merged = merged.sort_values(["ID", "_class", "_rep", "Window"], kind="mergesort")

    # ── Drop trials too short for a block sweep ─────────────────────────────
    grp_keys = ["ID", "_class", "_rep"]
    sizes = merged.groupby(grp_keys, sort=False)["Window"].transform("size")
    n_before = merged.groupby(grp_keys, sort=False).ngroups
    merged = merged[sizes >= min_windows]
    n_after = merged.groupby(grp_keys, sort=False).ngroups
    if n_after < n_before:
        logger.info("Dropped %d trials with < %d windows (%d remain)",
                    n_before - n_after, min_windows, n_after)

    subjects: List[Dict] = []
    dropped_single_class = []
    dropped_thin = []

    for pid, pdf in merged.groupby("ID", sort=True):
        trial_labels = pdf.groupby(grp_keys, sort=False)["_label"].first()
        if trial_labels.nunique() < 2:
            dropped_single_class.append(str(pid))
            continue

        # StratifiedKFold(k) over TRIALS needs >= k trials in each class. Without
        # this guard some folds contain no minority-class test trials at all and
        # the reported per-fold accuracy becomes meaningless.
        n_pos = int((trial_labels == 1).sum())
        n_neg = int((trial_labels == 0).sum())
        if min(n_pos, n_neg) < min_trials_per_class:
            dropped_thin.append(f"{pid}({n_neg}/{n_pos})")
            continue

        # Dense, contiguous trial ids. build_block_ids() groups by np.unique on
        # this array, so values only need to be unique per trial, not global.
        codes, _ = pd.factorize(
            pd.Series(list(zip(pdf["ID"], pdf["_class"], pdf["_rep"]))), sort=False
        )
        video_ids = codes.astype(np.int64) + 1

        eeg = pdf[feature_cols].to_numpy(dtype=np.float32)
        labels = pdf["_label"].to_numpy(dtype=np.int64)
        T = len(pdf)

        # fold_ids is informational only: run_block_level() derives its own folds
        # from block_ids. Assign round-robin over trials so the field is coherent.
        n_trials = int(video_ids.max())
        trial_to_fold = {t: (i % 4) for i, t in enumerate(range(1, n_trials + 1))}
        fold_ids = np.array([trial_to_fold[int(v)] for v in video_ids], dtype=np.int64)

        subjects.append({
            "subject_id": str(pid),
            "eeg": eeg,
            "eye": np.zeros((T, eye_dim), dtype=np.float32),
            "labels": labels,
            "fold_ids": fold_ids,
            "video_ids": video_ids,
            "intensity": np.ones(T, dtype=np.float32),
        })

        pos = int(labels.sum())
        logger.info(
            "  Participant %s: %d windows, %d trials, EEG=%s, "
            "%s high/low = %d/%d (%.0f%% high)",
            pid, T, n_trials, eeg.shape, target, pos, T - pos, 100.0 * pos / T,
        )

    if dropped_single_class:
        logger.info("Dropped %d single-class participants: %s",
                    len(dropped_single_class), ", ".join(dropped_single_class))
    if dropped_thin:
        logger.info("Dropped %d participants with < %d trials in a class (neg/pos): %s",
                    len(dropped_thin), min_trials_per_class, ", ".join(dropped_thin))
    logger.info("Loaded %d participants total (target=%s, label_mode=%s)",
                len(subjects), target, label_mode)
    return subjects


def majority_class_floor(subjects: List[Dict]) -> float:
    """Per-participant majority-class rate, averaged. Valence is imbalanced
    (~68% positive), so accuracy alone would flatter a null result — every
    reported number must be read against this floor.
    """
    rates = []
    for s in subjects:
        lab = s["labels"]
        rates.append(max(float((lab == 0).mean()), float((lab == 1).mean())))
    return float(np.mean(rates)) if rates else 0.0


def _verify(subjects: List[Dict]) -> bool:
    """Verification steps 1-2 from the plan. Returns True if all pass."""
    import sys
    sys.path.insert(0, os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..")))
    from experiments.maet_repro_ablation.run_partial_leakage import build_block_ids

    ok = True
    print("\n" + "=" * 72)
    print("VERIFICATION")
    print("=" * 72)

    n = len(subjects)
    print(f"Participants loaded            : {n}")
    if n < 20:
        print("  !! WARNING: cohort smaller than SEED-VII's 20 — check the filters")
        ok = False

    total_windows = sum(len(s["labels"]) for s in subjects)
    total_trials = sum(int(s["video_ids"].max()) for s in subjects)
    print(f"Total windows                  : {total_windows}")
    print(f"Total trials                   : {total_trials}")
    print(f"Mean trials per participant    : {total_trials / max(n, 1):.1f}")
    print(f"EEG feature dim                : {subjects[0]['eeg'].shape[1]}")
    print(f"Majority-class floor           : {majority_class_floor(subjects)*100:.2f}%")

    # Contiguity + block arithmetic on every participant.
    bad_contig, bad_blocks = [], []
    for s in subjects:
        v = s["video_ids"]
        # Windows of a trial must occupy one contiguous run.
        for t in np.unique(v):
            idx = np.where(v == t)[0]
            if len(idx) != idx[-1] - idx[0] + 1:
                bad_contig.append((s["subject_id"], int(t)))
                break
        blocks = build_block_ids(v, 4)
        expected = sum(int(np.ceil((v == t).sum() / 4)) for t in np.unique(v))
        if len(np.unique(blocks)) != expected:
            bad_blocks.append(s["subject_id"])

    print(f"Contiguity violations          : {len(bad_contig)}  (expected 0)")
    print(f"Block-count mismatches (B=4)   : {len(bad_blocks)}  (expected 0)")
    if bad_contig or bad_blocks:
        print(f"  !! contiguity: {bad_contig[:5]}")
        print(f"  !! blocks:     {bad_blocks[:5]}")
        ok = False

    # Every participant must have both classes, else stratified CV will fail.
    single = [s["subject_id"] for s in subjects if len(np.unique(s["labels"])) < 2]
    print(f"Single-class participants      : {len(single)}  (expected 0)")
    if single:
        print(f"  !! {single}")
        ok = False

    # StratifiedKFold(4) needs >= 4 members of the minority class among blocks.
    thin = []
    for s in subjects:
        blocks = build_block_ids(s["video_ids"], None)  # trial-level = honest
        ub = np.unique(blocks)
        bl = np.array([s["labels"][blocks == b][0] for b in ub])
        if min(int((bl == 0).sum()), int((bl == 1).sum())) < 4:
            thin.append((s["subject_id"], int((bl == 0).sum()), int((bl == 1).sum())))
    print(f"Too thin for 4-fold at trial   : {len(thin)}  (expected 0)")
    if thin:
        print(f"  !! these would give degenerate honest folds: {thin[:8]}")
        ok = False

    print("=" * 72)
    print("RESULT:", "PASS" if ok else "FAIL")
    print("=" * 72 + "\n")
    return ok


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    p = argparse.ArgumentParser(description="Load/verify MultiPhysio-HRC for MAET")
    p.add_argument(
        "--data-dir",
        default="/scratch/prj/inf_emotion_recognition/DataSet/Multiphysio HRC",
    )
    p.add_argument("--eye-dim", type=int, default=1)
    p.add_argument("--min-windows", type=int, default=MIN_WINDOWS_PER_GROUP)
    p.add_argument("--target", choices=SUPPORTED_TARGETS, default=DEFAULT_TARGET)
    p.add_argument("--label-mode", choices=["median", "global"], default="median")
    p.add_argument("--min-trials-per-class", type=int, default=MIN_TRIALS_PER_CLASS)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()

    subjects = load_multiphysio_for_maet(
        args.data_dir,
        eye_dim=args.eye_dim,
        min_windows=args.min_windows,
        target=args.target,
        label_mode=args.label_mode,
        min_trials_per_class=args.min_trials_per_class,
    )
    if args.verify:
        import sys
        sys.exit(0 if _verify(subjects) else 1)


if __name__ == "__main__":
    main()
