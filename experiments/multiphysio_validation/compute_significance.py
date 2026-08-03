#!/usr/bin/env python3
# Paired significance tests for the MultiPhysio-HRC external validation.
#
# Mirrors experiments/maet_repro_ablation/compute_significance_tests.py, so the
# external-validation claims stand on the same statistical footing as the
# SEED-VII ones: Wilcoxon signed-rank as the primary non-parametric test, a
# paired t-test as secondary, Cohen's d for effect size, and Bonferroni
# correction on top.
#
# One difference from the SEED-VII script: the per-participant accuracies are
# read straight out of the sweep's output JSONs rather than transcribed by
# hand, so they cannot drift out of sync with the run that produced them.
#
# Two comparisons:
#   1. Leaky (block=1, window-level) against honest (clip, trial-level), which
#      quantifies the leakage inflation on a dataset with no LDS smoothing.
#   2. Honest (clip) against each participant's own majority-class rate, which
#      answers whether the honest result actually clears the floor or is a null.
#
# Usage:
#   python experiments/multiphysio_validation/compute_significance.py \
#       --run-dir runs/mp_leakage

import argparse
import json
import os
import sys

import numpy as np
from scipy import stats

N_COMPARISONS = 2
ALPHA = 0.05


def cohens_d_paired(a, b):
    # Cohen's d for paired samples: the mean difference over its own SD.
    d = np.asarray(a) - np.asarray(b)
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else float("inf")


def paired_report(name, x, y, labels):
    # x and y are paired per-participant vectors, with x standing as the
    # 'higher' hypothesis.
    x, y = np.asarray(x, float), np.asarray(y, float)
    diff = x - y
    n = len(diff)

    if np.allclose(diff, 0):
        print(f"\n{name}: all differences zero — no test performed")
        return

    try:
        w_stat, w_p = stats.wilcoxon(x, y)
    except ValueError as exc:               # e.g. all-zero differences
        w_stat, w_p = float("nan"), float("nan")
        print(f"  (Wilcoxon unavailable: {exc})")
    t_stat, t_p = stats.ttest_rel(x, y)
    d = cohens_d_paired(x, y)

    # 95% CI on the mean paired difference, in percentage points.
    sem = diff.std(ddof=1) / np.sqrt(n)
    crit = stats.t.ppf(0.975, n - 1)
    lo, hi = (diff.mean() - crit * sem) * 100, (diff.mean() + crit * sem) * 100

    bonf = ALPHA / N_COMPARISONS
    verdict = "SIGNIFICANT" if w_p < bonf else "not significant"

    print(f"\n{name}")
    print(f"  {labels[0]:<28} mean = {x.mean()*100:6.2f}%")
    print(f"  {labels[1]:<28} mean = {y.mean()*100:6.2f}%")
    print(f"  mean difference             = {diff.mean()*100:+6.2f} pp")
    print(f"  95% CI on difference        = [{lo:+.2f}, {hi:+.2f}] pp")
    print(f"  n participants              = {n}  "
          f"({int((diff > 0).sum())} higher, {int((diff < 0).sum())} lower)")
    print(f"  Wilcoxon signed-rank        W = {w_stat:.1f}, p = {w_p:.3g}")
    print(f"  paired t-test               t = {t_stat:.3f}, p = {t_p:.3g}")
    print(f"  Cohen's d (paired)          = {d:.3f}")
    print(f"  vs Bonferroni alpha={bonf:.4f}  -> {verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="runs/mp_leakage")
    args = ap.parse_args()

    cfg = os.path.join(args.run_dir, "configs")
    leaky_p = os.path.join(cfg, "block_1.json")
    honest_p = os.path.join(cfg, "block_clip.json")
    for p in (leaky_p, honest_p):
        if not os.path.isfile(p):
            sys.exit(f"Missing {p} — the sweep has not finished both endpoints yet.")

    leaky = json.load(open(leaky_p))
    honest = json.load(open(honest_p))

    # Pair strictly by participant id; never zip two dicts and hope the orders match.
    shared = sorted(set(leaky["per_subject_accuracy"]) & set(honest["per_subject_accuracy"]))
    dropped = (set(leaky["per_subject_accuracy"]) ^ set(honest["per_subject_accuracy"]))
    if dropped:
        print(f"NOTE: {len(dropped)} participant(s) present in only one condition, "
              f"excluded from the paired tests: {sorted(dropped)}")

    lk = [leaky["per_subject_accuracy"][s] for s in shared]
    hn = [honest["per_subject_accuracy"][s] for s in shared]

    print("=" * 72)
    print("MULTIPHYSIO-HRC EXTERNAL VALIDATION — PAIRED SIGNIFICANCE TESTS")
    print("=" * 72)
    print(f"Participants paired: {len(shared)}")
    print(f"Bonferroni correction for {N_COMPARISONS} comparisons "
          f"(alpha = {ALPHA/N_COMPARISONS:.4f})")

    paired_report(
        "1. Leakage inflation: window-level (block=1) vs trial-level (clip)",
        lk, hn, ("leaky (block=1)", "honest (trial-level)"),
    )

    floor = honest.get("majority_class_floor")
    if floor is not None:
        # A single cohort-level floor is the weaker comparison, but per-participant
        # floors are not stored in the unit file; use the cohort value for all.
        paired_report(
            "2. Honest result vs majority-class floor",
            hn, [floor] * len(hn), ("honest (trial-level)", "majority-class floor"),
        )

    print("\n" + "=" * 72)
    print("Note: comparison 2 uses the cohort-mean floor for every participant, so "
          "it is a weaker\ntest than comparison 1, which is genuinely paired.")
    print("=" * 72)


if __name__ == "__main__":
    main()
