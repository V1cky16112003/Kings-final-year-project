#!/usr/bin/env python3
"""Diagnose whether the clip->fold assignment yields emotion-balanced folds.

Paper §III-C requires each fold to contain "all the emotional videos ... equal
in number". This script tests two candidate clip->fold mappings against that
requirement, using ONLY the per-clip emotion labels (no EEG/Eye loaded):

  A) CONTIGUOUS //5 (current train_maet.clip_to_fold):
        fold = (trial_within_session) // 5      -> clips 1-5=f0, 6-10=f1, ...
  B) INTERLEAVED %4:
        fold = (trial_within_session) %  4      -> round-robin across folds

If the paper arranged adjacent clips to be valence-similar (§III-B, p.6), the
contiguous mapping makes each fold valence-homogeneous (imbalanced), while the
interleaved mapping spreads emotions evenly. Whichever mapping makes each fold's
per-emotion counts roughly equal is the one matching the paper.

Read-only. Run on HPC where the dataset lives, e.g.:
    DATA=/rds/prj/inf_emotion_recognition/DataSet/SEED-VII
    python scripts/diagnose_fold_balance.py --data-dir $DATA --subject 1
    # or aggregate across all subjects:
    python scripts/diagnose_fold_balance.py --data-dir $DATA --subject all
"""
import argparse
import csv
import os

import numpy as np

EMOTION_MAP = {"happy": 0, "sad": 1, "fear": 2, "disgust": 3,
               "surprise": 4, "anger": 5, "neutral": 6}
EMO_NAMES = ["happy", "sad", "fear", "disgust", "surprise", "anger", "neutral"]
NUM_TRIALS_PER_SESSION = 20


def parse_labels(save_dir, sid):
    """{video_global_idx (1..80): emotion} from save_info CSVs (same as train_maet)."""
    files = sorted(
        f for f in os.listdir(save_dir)
        if f.startswith(f"{sid}_") and f.endswith("_save_info.csv")
    )
    labels = {}
    for sf in files:
        sess = int(sf.replace("_save_info.csv", "").split("_")[-1]) - 1
        with open(os.path.join(save_dir, sf), encoding="utf-8-sig") as fh:
            for ridx, row in enumerate(csv.reader(fh)):
                vg = sess * NUM_TRIALS_PER_SESSION + ridx + 1
                lab = 6  # default neutral
                if len(row) >= 2:
                    path = row[1].replace("\\", "/").lower()
                    for name, idx in EMOTION_MAP.items():
                        if f"/{name}/" in path:
                            lab = idx
                            break
                labels[vg] = lab
    return labels


def fold_contiguous(v):  # current code
    return ((v - 1) % NUM_TRIALS_PER_SESSION) // 5


def fold_interleaved(v):
    return ((v - 1) % NUM_TRIALS_PER_SESSION) % 4


def count_matrix(labels, foldfn):
    m = np.zeros((4, 7), dtype=int)
    for v, lab in labels.items():
        m[foldfn(v), lab] += 1
    return m


def imbalance_score(m):
    """Sum over emotions of the std of that emotion's count across the 4 folds.
    0 = each emotion is perfectly evenly split across folds."""
    return float(np.sum(np.std(m, axis=0)))


def print_matrix(name, m):
    print(f"\n=== {name} ===")
    print("fold\\emo  " + " ".join(f"{e[:5]:>5}" for e in EMO_NAMES) + "  | total")
    for f in range(4):
        print(f"  {f}     " + " ".join(f"{m[f, i]:>5}" for i in range(7)) +
              f"  | {m[f].sum()}")
    empty = int((m == 0).sum())
    print(f"empty (fold,emotion) cells: {empty}   "
          f"imbalance score (lower = more balanced): {imbalance_score(m):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--subject", default="1",
                    help="subject id, or 'all' to aggregate over every subject")
    args = ap.parse_args()
    save_dir = os.path.join(args.data_dir, "save_info")

    if args.subject == "all":
        sids = sorted({f.split("_")[0] for f in os.listdir(save_dir)
                       if f.endswith("_save_info.csv")}, key=int)
    else:
        sids = [args.subject]

    agg = {}
    for sid in sids:
        labels = parse_labels(save_dir, sid)
        for v, lab in labels.items():
            agg.setdefault(v, lab)  # clip->emotion is identical across subjects
        if args.subject != "all":
            totals = {EMO_NAMES[i]: sum(1 for l in labels.values() if l == i)
                      for i in range(7)}
            print(f"Subject {sid}: {len(labels)} clips, emotion totals: {totals}")

    if args.subject == "all":
        totals = {EMO_NAMES[i]: sum(1 for l in agg.values() if l == i) for i in range(7)}
        print(f"Aggregated over {len(sids)} subjects "
              f"({len(agg)} unique clips), emotion totals: {totals}")

    for name, fn in [("CONTIGUOUS //5 (current train_maet.clip_to_fold)", fold_contiguous),
                     ("INTERLEAVED %4 (candidate fix)", fold_interleaved)]:
        print_matrix(name, count_matrix(agg, fn))

    print("\n--> The paper (§III-C) requires roughly EQUAL emotion counts per fold.")
    print("    The mapping with the LOWER imbalance score / FEWER empty cells is")
    print("    the one consistent with Table IV's protocol.")


if __name__ == "__main__":
    main()
