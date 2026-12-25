#!/usr/bin/env python3
# Overlay the SEED-VII and MultiPhysio-HRC leakage curves on one axis.
#
# The dissertation's central claim is that MAET's reported 71.28% on SEED-VII
# is an evaluation-leakage artifact. This figure asks whether that mechanism is
# specific to SEED-VII or holds more generally.
#
# Getting the two curves onto a single axis takes care in two places:
#
# 1. Window duration differs. SEED-VII uses 4s DE frames, MultiPhysio 5s PSD
#    frames, so a block_size of B means 4B seconds on one dataset and 5B on the
#    other. Plotting raw block counts against each other would be an
#    apples-to-oranges error, so the shared x-axis is seconds of contiguous
#    leaked context instead.
#
# 2. Chance level differs. SEED-VII is 7-class balanced, chance 14.3%.
#    MultiPhysio is a binary median split with a majority-class floor around
#    61.6%. Raw accuracies are therefore not comparable, so the right panel
#    normalises accuracy into headroom recovered above the floor:
#
#        headroom = (accuracy - floor) / (1 - floor)
#
#    0.0 means no better than always guessing the majority class, 1.0 means
#    perfect. That is what makes the two cliffs visually comparable.
#
# Run:  python experiments/multiphysio_validation/plot_external_validation.py \
#           --summary runs/mp_leakage/leakage_summary.json
# Out:  experiments/multiphysio_validation/figures/external_validation.{png,pdf}
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# SEED-VII reference curve
# Transcribed from experiments/maet_repro_ablation/plot_leakage_curve.py
# (full-20 population sweep; provenance jobs 35363660 / 35374539 / 35422784).
SEED_VII_FULL20 = {
    32: 83.61, 40: 70.57, 44: 71.45, 48: 70.16,
    52: 67.47, 56: 56.80, 64: 48.25, 96: 46.85,
}
# The full-20 sweep only covers block >= 32 (>= 128s), because the small-block
# region was explored on a 3-subject cohort (jobs 35344039 / 35350179). Both are
# needed here: MultiPhysio's sweep spans 5-160s, so without the dense series the
# two datasets would share almost no x-range and the comparison would be vacuous.
SEED_VII_SUBJ123 = {
    1: 100.00, 2: 100.00, 4: 100.00, 8: 100.00, 16: 94.92,
    20: 92.28, 24: 84.56, 28: 82.10, 32: 79.29, 36: 81.77,
}
SEED_VII_WINDOW_S = 4.0
SEED_VII_HONEST = 53.40
SEED_VII_CHANCE = 100.0 / 7.0   # 7 balanced classes
PAPER_TARGET = 71.28

# The trial-level ("clip") condition has no single block length, so it is plotted
# at the mean trial duration: 31,733 windows / 665 trials = 47.7 windows x 5s.
# Without this the honest endpoint is invisible and the curve appears to stop
# short of the very point the experiment exists to measure.
MP_MEAN_TRIAL_SECONDS = (31733 / 665) * 5.0   # ~238.6 s

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")


def _style():
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 120,
    })


def headroom(acc_pct: float, floor_pct: float) -> float:
    # What fraction of the available headroom above the majority-class floor
    # has actually been recovered.
    return (acc_pct - floor_pct) / (100.0 - floor_pct)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="runs/mp_leakage/leakage_summary.json")
    ap.add_argument("--out-dir", default=OUT_DIR)
    args = ap.parse_args()

    with open(args.summary) as f:
        mp = json.load(f)

    floor = (mp.get("majority_class_floor") or 0.0) * 100.0
    curve = [c for c in mp["curve"] if c.get("block_seconds") is not None]
    curve.sort(key=lambda c: c["block_seconds"])
    mp_secs = [c["block_seconds"] for c in curve]
    mp_acc = [c["mean_accuracy"] * 100 for c in curve]
    mp_std = [c["std_accuracy"] * 100 for c in curve]

    honest = next((c for c in mp["curve"] if c["block_size"] == "clip"), None)
    mp_honest = honest["mean_accuracy"] * 100 if honest else None
    mp_honest_std = honest["std_accuracy"] * 100 if honest else None

    _style()
    os.makedirs(args.out_dir, exist_ok=True)
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Panel A: raw accuracy, shared seconds axis
    sv_secs = [b * SEED_VII_WINDOW_S for b in sorted(SEED_VII_FULL20)]
    sv_acc = [SEED_VII_FULL20[b] for b in sorted(SEED_VII_FULL20)]

    s3_secs = [b * SEED_VII_WINDOW_S for b in sorted(SEED_VII_SUBJ123)]
    s3_acc = [SEED_VII_SUBJ123[b] for b in sorted(SEED_VII_SUBJ123)]

    axA.plot(sv_secs, sv_acc, marker="o", ms=6, lw=2, color="#1f3a93",
             label="SEED-VII, 20 subj (7-class, LDS-smoothed DE)")
    axA.plot(s3_secs, s3_acc, marker="^", ms=5, lw=1.6, ls="--", color="#5b7bd5",
             label="SEED-VII, 3 subj (dense small-block sweep)")
    axA.errorbar(mp_secs, mp_acc, yerr=mp_std, marker="s", ms=6, lw=2, capsize=3,
                 color="#c0392b", label="MultiPhysio-HRC (binary STAI, unsmoothed)")

    axA.axhline(PAPER_TARGET, ls="--", lw=1.4, color="#1f3a93", alpha=0.6)
    axA.annotate(f"paper {PAPER_TARGET:.2f}%", xy=(sv_secs[-1], PAPER_TARGET),
                 xytext=(-8, 5), textcoords="offset points",
                 fontsize=8.5, color="#1f3a93", ha="right")
    axA.axhline(SEED_VII_HONEST, ls=":", lw=1.4, color="#1f3a93", alpha=0.6)
    if mp_honest is not None:
        # Plot the honest endpoint at the mean trial duration, connected to the
        # curve, so the drop to it is visible rather than implied.
        axA.errorbar([MP_MEAN_TRIAL_SECONDS], [mp_honest], yerr=[mp_honest_std],
                     marker="D", ms=9, lw=2, capsize=3, color="#16a085",
                     label=f"MultiPhysio honest / trial-level ({mp_honest:.2f}%)",
                     zorder=6)
        axA.plot([mp_secs[-1], MP_MEAN_TRIAL_SECONDS], [mp_acc[-1], mp_honest],
                 ls="-", lw=2, color="#c0392b", zorder=4)
    axA.axhline(floor, ls="-.", lw=1.6, color="#7f8c8d",
                label=f"MultiPhysio majority-class floor ({floor:.1f}%)")

    axA.set_title("(A) Raw accuracy vs leaked context")
    axA.set_xlabel("seconds of contiguous leaked context per split  →  less leakage")
    axA.set_ylabel("4-fold CV accuracy (%)")
    axA.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

    # Panel B: headroom-normalised, the like-for-like comparison
    sv_head = [headroom(a, SEED_VII_CHANCE) for a in sv_acc]
    mp_head = [headroom(a, floor) for a in mp_acc]

    axB.plot(sv_secs, sv_head, marker="o", ms=6, lw=2, color="#1f3a93",
             label="SEED-VII, 20 subj (floor = 1/7 chance)")
    axB.plot(s3_secs, [headroom(a, SEED_VII_CHANCE) for a in s3_acc],
             marker="^", ms=5, lw=1.6, ls="--", color="#5b7bd5",
             label="SEED-VII, 3 subj (dense sweep)")
    axB.plot(mp_secs + [MP_MEAN_TRIAL_SECONDS],
             mp_head + [headroom(mp_honest, floor)],
             marker="s", ms=6, lw=2, color="#c0392b",
             label=f"MultiPhysio-HRC (floor = {floor:.1f}%)")
    axB.plot([MP_MEAN_TRIAL_SECONDS], [headroom(mp_honest, floor)],
             marker="D", ms=9, color="#16a085", zorder=6,
             label="MultiPhysio honest (trial-level)")
    axB.axhline(0.0, ls="-.", lw=1.4, color="#7f8c8d")
    axB.annotate("no better than the floor", xy=(0.02, 0.02),
                 xycoords="axes fraction", fontsize=8.5, color="#7f8c8d")

    axB.set_title("(B) Headroom above chance — like-for-like")
    axB.set_xlabel("seconds of contiguous leaked context per split  →  less leakage")
    axB.set_ylabel("fraction of headroom above floor recovered")
    axB.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

    infl = mp.get("inflation_pp")
    sv_infl = (1.0 - SEED_VII_HONEST / 100.0) * 100.0
    sub = ("External validation on MultiPhysio-HRC: leakage inflation reproduces, "
           "the cliff does not")
    if infl is not None:
        sub += (f"\nInflation {infl:+.2f}pp (vs SEED-VII {sv_infl:+.2f}pp); "
                "smooth ramp, not a cliff; honest result sits at the floor")
    fig.suptitle(sub, fontsize=12.5, y=1.05)
    fig.tight_layout()

    png = os.path.join(args.out_dir, "external_validation.png")
    pdf = os.path.join(args.out_dir, "external_validation.pdf")
    fig.savefig(png, bbox_inches="tight", dpi=200)
    fig.savefig(pdf, bbox_inches="tight")
    print(f"wrote {png}")
    print(f"wrote {pdf}")

    print("\nMultiPhysio-HRC curve:")
    print(f"  majority-class floor: {floor:.2f}%")
    for c in mp["curve"]:
        secs = c.get("block_seconds")
        secs_s = "trial" if secs is None else f"{secs:.0f}s"
        print(f"  block={c['block_size']:>5} ({secs_s:>6}): "
              f"{c['mean_accuracy']*100:6.2f}%  macro-F1 {c['mean_macro_f1']:.4f}")


if __name__ == "__main__":
    main()
