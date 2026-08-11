#!/usr/bin/env python3
# Measure how similar DE feature windows are to their temporal neighbours
# inside a clip.
#
# This is the empirical basis for the claim that LDS smoothing turns windows
# within a clip into near-duplicates, which is what makes within-clip splitting
# leak in the first place.
#
# There is a complication: the dataset ships only LDS-smoothed DE features
# (de_LDS_*), so a raw-against-smoothed comparison is not possible. The way
# round it is a control the dataset does provide. The 33-dim eye features are
# recorded from the same clips but are not LDS-smoothed, so comparing how the
# two modalities' within-clip similarity decays isolates the effect of the
# smoothing rather than of windowing in general.
#
# Method, per subject:
#   1. Load the raw features, then z-score each modality per dimension across
#      all of that subject's windows. That is the global per-subject convention
#      the paper-faithful protocol uses.
#   2. Within each clip, take the cosine similarity between standardised window
#      vectors L windows apart, for L = 1..MAX_LAG. Windows inside a clip are
#      contiguous and in temporal order, since that is how the loader
#      concatenates them.
#   3. For a floor, sample random pairs of windows from different clips of the
#      same subject. That is the similarity two windows have when the subject
#      is all they share.
#
# Aggregate across all 20 subjects and report the mean per lag. The gap between
# the within-clip curve and the between-clip floor is the redundancy a
# window-level split can exploit, and the lag where the curve meets the floor
# is the horizon past which there is nothing left to leak.
#
# Run on the HPC login node, since that is where the dataset lives:
#     python3 experiments/maet_repro_ablation/compute_window_similarity.py \
#         --data-dir /scratch/prj/inf_emotion_recognition/DataSet/SEED-VII
#
# Out: experiments/maet_repro_ablation/data/window_similarity.json
#      experiments/maet_repro_ablation/figures/window_similarity.{png,pdf}
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

MAX_LAG = 60
BETWEEN_PAIRS_PER_SUBJECT = 100_000
EXAMPLE_SUBJECT = "1"
EXAMPLE_CLIP = 1
SEED = 42

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
DATA_DIR = os.path.join(HERE, "data")


def zscore_all(x: np.ndarray) -> np.ndarray:
    # Standardise per dimension, across every window belonging to one subject.
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    sd[sd < 1e-8] = 1.0
    return (x - mu) / sd


def unit_rows(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n < 1e-8] = 1.0
    return x / n


def clip_slices(video_ids: np.ndarray) -> list[tuple[int, int, int]]:
    # The contiguous (start, stop, video_id) runs, one per clip.
    out = []
    start = 0
    for i in range(1, len(video_ids) + 1):
        if i == len(video_ids) or video_ids[i] != video_ids[start]:
            out.append((start, i, int(video_ids[start])))
            start = i
    return out


def analyse_modality(feats: np.ndarray, spans, rng) -> tuple[np.ndarray, np.ndarray, float]:
    # Returns the sum of similarities per lag, the pair count per lag, and the
    # between-clip mean.
    u = unit_rows(zscore_all(feats))

    lag_sum = np.zeros(MAX_LAG + 1)
    lag_n = np.zeros(MAX_LAG + 1)
    for start, stop, _ in spans:
        block = u[start:stop]
        n = block.shape[0]
        for lag in range(1, min(MAX_LAG, n - 1) + 1):
            sims = np.einsum("ij,ij->i", block[:-lag], block[lag:])
            lag_sum[lag] += sims.sum()
            lag_n[lag] += sims.size

    # between-clip floor: random pairs from two different clips of the same subject
    clip_of = np.empty(u.shape[0], dtype=np.int64)
    for idx, (start, stop, _) in enumerate(spans):
        clip_of[start:stop] = idx
    a = rng.integers(0, u.shape[0], BETWEEN_PAIRS_PER_SUBJECT)
    b = rng.integers(0, u.shape[0], BETWEEN_PAIRS_PER_SUBJECT)
    keep = clip_of[a] != clip_of[b]
    between = float(np.einsum("ij,ij->i", u[a[keep]], u[b[keep]]).mean())

    return lag_sum, lag_n, between


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    args = ap.parse_args()

    from train_maet import load_seed_vii_for_maet

    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    subjects = load_seed_vii_for_maet(args.data_dir)
    print(f"loaded {len(subjects)} subjects")

    totals = {
        "eeg": [np.zeros(MAX_LAG + 1), np.zeros(MAX_LAG + 1), []],
        "eye": [np.zeros(MAX_LAG + 1), np.zeros(MAX_LAG + 1), []],
    }
    clip_lengths: list[int] = []
    example_matrix = None

    for sub in subjects:
        spans = clip_slices(sub["video_ids"])
        clip_lengths.extend(stop - start for start, stop, _ in spans)

        # Drop clips whose eye block is all zeros: the loader pads missing eye data with
        # zeros, and a constant block would report a similarity that is an artefact.
        eye_ok = [s for s in spans if np.abs(sub["eye"][s[0]:s[1]]).max() > 0]

        for name, feats, use_spans in (("eeg", sub["eeg"], spans),
                                       ("eye", sub["eye"], eye_ok)):
            if not use_spans:
                continue
            lag_sum, lag_n, between = analyse_modality(feats, use_spans, rng)
            totals[name][0] += lag_sum
            totals[name][1] += lag_n
            totals[name][2].append(between)

        if sub["subject_id"] == EXAMPLE_SUBJECT and example_matrix is None:
            # Use the clip closest to the cohort mean length, so the illustration is
            # typical rather than a short outlier.
            u = unit_rows(zscore_all(sub["eeg"]))
            start, stop, vid = min(spans, key=lambda s: abs((s[1] - s[0]) - 43.6))
            blk = u[start:stop]
            example_matrix = (blk @ blk.T).astype(float).tolist()
            globals()["EXAMPLE_CLIP"] = vid

    result = {
        "max_lag": MAX_LAG,
        "n_subjects": len(subjects),
        "clip_length_windows": {
            "mean": float(np.mean(clip_lengths)),
            "min": int(np.min(clip_lengths)),
            "max": int(np.max(clip_lengths)),
        },
        "example": {"subject": EXAMPLE_SUBJECT, "clip": EXAMPLE_CLIP,
                    "similarity_matrix": example_matrix},
    }
    for name in ("eeg", "eye"):
        lag_sum, lag_n, betweens = totals[name]
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_by_lag = np.where(lag_n > 0, lag_sum / np.maximum(lag_n, 1), np.nan)
        result[name] = {
            "mean_similarity_by_lag": [None if np.isnan(v) else float(v)
                                       for v in mean_by_lag],
            "pairs_by_lag": [int(v) for v in lag_n],
            "between_clip_mean": float(np.mean(betweens)),
        }
        print(f"{name}: lag1={mean_by_lag[1]:.4f}  lag10={mean_by_lag[10]:.4f}  "
              f"lag44={mean_by_lag[44]:.4f}  between-clip={np.mean(betweens):.4f}")

    out = os.path.join(DATA_DIR, "window_similarity.json")
    with open(out, "w") as fh:
        json.dump(result, fh, indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
