#!/usr/bin/env python3
# Plot the leakage-degree against accuracy curve for the SEED-VII / MAET
# reproducibility study.
#
# This is the W2 centrepiece figure for the dissertation. It shows that the
# paper's reported 71.28% is reproduced almost exactly by a quantified amount
# of within-clip window-level train/test leakage, and that the relationship is
# a sharp cliff rather than a smooth ramp.
#
# Leakage is parametrised by block_size. Intra-clip windows are grouped into
# contiguous block_size-window blocks, and StratifiedKFold splits over those
# blocks. See run_partial_leakage.py.
#   block_size = 1     maximum leakage, a single-window split, so memorisation
#                      at around 100%
#   block_size large   less leakage, whole contiguous chunks, approaching the
#                      honest ceiling
#
# Each window is a 4 s non-overlapping DE feature frame, so a block_size of B
# means 4*B seconds of contiguous leaked context per split. B=48 works out at
# roughly 192 s.
#
# The numbers below are transcribed from handoff.md along with the HPC job IDs
# they came from. When the pending fine-sweep job finishes, its points go into
# FULL20_PENDING_BLOCKS results.
#
# Run:  python3 experiments/maet_repro_ablation/plot_leakage_curve.py
# Out:  experiments/maet_repro_ablation/figures/leakage_curve.{png,pdf}
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")  # headless / no display needed
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------------------
# Data (mean accuracy %, std %). Provenance = HPC job id.
# --------------------------------------------------------------------------------------

# Full 20-subject population sweep. block_size -> (mean, std).
#   block=32 : job 35363660
#   block=48/64/96 : job 35374539
#   block=40/44/52/56 : job 35422784 (resubmit of preempted 35386494; SLURM
#   reported TIMEOUT at the 24h wall, but all 4 blocks + the summary file
#   completed and saved before the wall hit, verified via the per-block
#   JSON outputs, so these numbers are trustworthy despite the TIMEOUT status)
FULL20 = {
    32: (83.61, 2.66),
    40: (70.57, 5.07),
    44: (71.45, 3.72),   # new closest match: +0.17pp from the paper's 71.28%
    48: (70.16, 4.97),
    52: (67.47, 5.26),
    56: (56.80, 6.50),
    64: (48.25, 8.13),
    96: (46.85, 8.48),
}
FULL20_PENDING_BLOCKS = []  # fine sweep complete as of job 35422784

# Exploratory dense sweep on the hard cohort (subjects 1-3).
#   blocks 1-16 + clip : job 35344039 (coarse)
#   blocks 20-36       : job 35350179 (fine)
# 'clip' == whole-clip split (zero leakage); mean clip length ~= 43.6 windows -> plotted at 43.6.
SUBJ123 = {
    1: 100.00, 2: 100.00, 4: 100.00, 8: 100.00,
    16: 94.92, 20: 92.28, 24: 84.56, 28: 82.10,
    32: 79.29, 36: 81.77,
}
SUBJ123_CLIP = (43.6, 34.34)  # (mean-clip-length-in-windows, accuracy)

PAPER_TARGET = 71.28          # Jiang et al. IEEE TAFFC 2025, Table IV (multimodal, subj-dependent)
HONEST_BASELINE = 53.40       # full-20, paper-faithful protocol (global z-score matching
HONEST_BASELINE_STD = 9.77   # paper Sec V-D, no early stopping), job 35337654. Headline
                              # honest baseline per W1 (7 Jul 2026); a stricter fully
                              # train/test-isolated protocol gives 48.20% +/- 0.90% as a
                              # robustness-check footnote -- see handoff.md for why both
                              # are legitimate and why 53.40% is the one reported here.

WINDOW_SECONDS = 4.0          # 4 s non-overlapping DE frames

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")


def _style():
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 120,
    })


def main() -> None:
    _style()
    os.makedirs(OUT_DIR, exist_ok=True)

    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13, 5.2))

    # ---------------- Panel A: full-20 population curve (the thesis figure) -------------
    blocks = sorted(FULL20)
    means = [FULL20[b][0] for b in blocks]
    stds = [FULL20[b][1] for b in blocks]

    axA.errorbar(blocks, means, yerr=stds, marker="o", ms=7, lw=2, capsize=4,
                 color="#1f3a93", label="MAET, full 20 subjects (mean ± std)", zorder=5)

    # reference lines
    axA.axhline(PAPER_TARGET, ls="--", lw=1.6, color="#c0392b",
                label=f"Paper target {PAPER_TARGET:.2f}%")
    axA.axhline(HONEST_BASELINE, ls="--", lw=1.6, color="#27ae60",
                label=f"Honest clip-level baseline {HONEST_BASELINE:.2f}%")
    axA.axhspan(HONEST_BASELINE - HONEST_BASELINE_STD, HONEST_BASELINE + HONEST_BASELINE_STD,
                color="#27ae60", alpha=0.07)

    # crossing annotation at block=44 (closest match: +0.17pp)
    axA.annotate(f"block=44 -> {FULL20[44][0]:.2f}%\n({FULL20[44][0]-PAPER_TARGET:+.2f} pp vs paper, closest match)",
                 xy=(44, FULL20[44][0]), xytext=(50, 60),
                 fontsize=9.5, color="#c0392b",
                 arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.2))
    # cliff annotation 52 -> 64 (56 is the transition point within the cliff)
    axA.annotate("sharp cliff\n44->64: -23 pp", xy=(64, FULL20[64][0]), xytext=(72, 78),
                 fontsize=9.5, color="#555",
                 arrowprops=dict(arrowstyle="->", color="#555", lw=1.1))

    axA.set_title("(A) Leakage degree vs accuracy — full 20-subject population")
    axA.set_xlabel("block size (windows)   —   larger = less leakage  →")
    axA.set_ylabel("4-fold CV accuracy (%)")
    axA.set_xlim(28, 100)
    axA.set_ylim(40, 92)
    axA.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    # secondary axis: seconds of leaked context
    secax = axA.secondary_xaxis("top", functions=(lambda b: b * WINDOW_SECONDS,
                                                   lambda s: s / WINDOW_SECONDS))
    secax.set_xlabel("seconds of contiguous leaked context per split", fontsize=9)

    # ---------------- Panel B: subjects 1-3 dense exploratory sweep (cliff shape) --------
    sb = sorted(SUBJ123)
    sm = [SUBJ123[b] for b in sb]
    axB.plot(sb, sm, marker="s", ms=6, lw=1.8, color="#8e44ad",
             label="MAET, subjects 1-3 (exploratory)")
    axB.plot([SUBJ123_CLIP[0]], [SUBJ123_CLIP[1]], marker="D", ms=9, color="#16a085",
             label=f"whole-clip / zero-leakage ({SUBJ123_CLIP[1]:.2f}%)", zorder=6)
    axB.annotate("zero leakage\n(clip-level)", xy=SUBJ123_CLIP, xytext=(30, 45),
                 fontsize=9, color="#16a085",
                 arrowprops=dict(arrowstyle="->", color="#16a085", lw=1.1))
    axB.axhline(PAPER_TARGET, ls="--", lw=1.6, color="#c0392b",
                label=f"Paper target {PAPER_TARGET:.2f}%")

    axB.set_title("(B) Dense sweep, subjects 1-3 — the cliff from full leakage to none")
    axB.set_xlabel("block size (windows)   —   larger = less leakage  →")
    axB.set_ylabel("4-fold CV accuracy (%)")
    axB.set_xlim(0, 48)
    axB.set_ylim(30, 103)
    axB.legend(loc="lower left", fontsize=8.5, framealpha=0.9)

    fig.suptitle("SEED-VII / MAET: the reported 71.28% is reproduced by quantified evaluation leakage",
                 fontsize=13, y=1.02)
    fig.tight_layout()

    png = os.path.join(OUT_DIR, "leakage_curve.png")
    pdf = os.path.join(OUT_DIR, "leakage_curve.pdf")
    fig.savefig(png, bbox_inches="tight", dpi=200)
    fig.savefig(pdf, bbox_inches="tight")
    print(f"wrote {png}")
    print(f"wrote {pdf}")

    # quick sanity summary to stdout
    print("\nFull-20 crossing summary:")
    for b in blocks:
        m, s = FULL20[b]
        print(f"  block={b:>3}: {m:5.2f}% ± {s:4.2f}   ({m - PAPER_TARGET:+.2f} pp vs paper)")
    print(f"  honest baseline: {HONEST_BASELINE:.2f}% ± {HONEST_BASELINE_STD:.2f}")


if __name__ == "__main__":
    main()
