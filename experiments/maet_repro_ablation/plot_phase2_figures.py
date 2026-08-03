#!/usr/bin/env python3
# Plot the two Phase-2 dissertation figures: the inflation matrix and the
# honest-protocol summary.
#
# Figure 1, inflation_matrix.png, shows the leakage inflation each model
# suffers, honest arm against leaky arm, across six architecturally unrelated
# models. The clustering is the whole point of the figure: every inflation
# lands inside a band of about 2.5 pp even though the models share nothing but
# the data-partitioning scheme.
#
# Figure 2, phase2_summary.png, shows every Phase-2 method under an honest
# protocol, grouped by which honest arm it was actually measured on. The
# grouping is not cosmetic. The arms differ in z-score convention and cohort
# size, so pooling them would overstate the comparison. Reference lines mark
# the leaky figure, the headline honest baseline and uniform chance.
#
# Provenance of every number below
# --------------------------------
# MAET / DAMS-GCT honest(b=64) and leaky(b=44), 20 subjects, paired per-subject:
#     experiments/maet_repro_ablation/data/significance_results.json
# IA-MAET baseline / iw_loss / aux_head, 3-seed means over 20 subjects:
#     runs/ia_maet/matrix.json
# IA-MAET class_weighted, 3-seed mean over 20 subjects:
#     runs/ia_maet/class_weighted.json
# MAET headline honest baseline 53.40 +/- 9.77 (paper-faithful, job 35337654),
# MAET fully-isolated 48.20 +/- 0.90 (3 seeds, job 35469189),
# DAMS-GCT paper-faithful 42.34 +/- 7.73 (seed 42),
# SSL go/no-go screen on subjects 1-3 (scratch 42.83, fine-tune 42.48,
# probe 31.38):
#     handoff.md and PROGRESS_LOG.md
#
# Run:  python3 experiments/maet_repro_ablation/plot_phase2_figures.py
# Out:  experiments/maet_repro_ablation/figures/inflation_matrix.{png,pdf}
#       experiments/maet_repro_ablation/figures/phase2_summary.{png,pdf}
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")  # headless / no display needed
import matplotlib.pyplot as plt
import numpy as np

# --------------------------------------------------------------------------------------
# Reference levels
# --------------------------------------------------------------------------------------
PAPER_TARGET = 71.28      # Jiang et al. IEEE TAFFC 2025, Table IV (multimodal, subj-dependent)
HEADLINE_HONEST = 53.40   # full-20, paper-faithful protocol (global z-score, fixed epochs)
CHANCE = 100.0 / 7.0      # uniform chance over 7 classes = 14.29%

# --------------------------------------------------------------------------------------
# Figure 1 data: (label, honest %, leaky %, inflation pp), honest arm = b=64,
# leaky arm = b=44. All six pairs are measured inside the same block-size sweep
# harness, so the honest->leaky delta is a paired within-harness contrast for every
# row. Inflation is taken from the recorded source rather than recomputed from the
# rounded means, so the figure agrees with the chapter to the second decimal.
# --------------------------------------------------------------------------------------
INFLATION_PAIRS = [
    ("MAET",                     48.25, 71.45, 23.19),
    ("DAMS-GCT",                 44.03, 66.85, 22.82),
    ("IA-MAET, baseline",        48.06, 72.59, 24.54),
    ("IA-MAET, intensity loss",  47.12, 72.47, 25.35),
    ("IA-MAET, aux. head",       47.80, 72.35, 24.56),
    ("IA-MAET, class-weighted",  48.37, 72.81, 24.45),
]

# --------------------------------------------------------------------------------------
# Figure 2 data: honest-protocol accuracy, grouped by the arm it was measured on.
# (arm label, [(method, accuracy, std or None)])  std=None where no std is on record.
# --------------------------------------------------------------------------------------
HONEST_ARMS = [
    ("Paper-faithful protocol, 20 subjects", [
        ("MAET (headline baseline)", HEADLINE_HONEST, 9.77),
        ("DAMS-GCT",                 42.34, 7.73),
    ]),
    ("Fully train/test-isolated, 20 subjects, 3 seeds", [
        ("MAET",                     48.20, 0.90),
    ]),
    ("Block-size sweep harness at $b=64$, 20 subjects", [
        ("MAET",                     48.25, 8.13),
        ("IA-MAET, class-weighted",  48.37, None),
        ("IA-MAET, baseline",        48.06, None),
        ("IA-MAET, aux. head",       47.80, None),
        ("IA-MAET, intensity loss",  47.12, None),
        ("DAMS-GCT",                 44.03, None),
    ]),
    ("SSL go/no-go screen, subjects 1-3", [
        ("From scratch",             42.83, None),
        ("Pretrained, fine-tuned",   42.48, None),
        ("Frozen linear probe",      31.38, None),
    ]),
]

HONEST_C = "#27ae60"
LEAKY_C = "#c0392b"
BAND_C = "#1f3a93"

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")


def _style() -> None:
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 120,
    })


def plot_inflation_matrix() -> None:
    labels = [row[0] for row in INFLATION_PAIRS]
    honest = np.array([row[1] for row in INFLATION_PAIRS])
    leaky = np.array([row[2] for row in INFLATION_PAIRS])
    inflation = np.array([row[3] for row in INFLATION_PAIRS])

    y = np.arange(len(labels))[::-1]  # first row at the top
    h = 0.36

    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(13.2, 4.6), gridspec_kw={"width_ratios": [1.65, 1.0]}
    )

    # ---------------- Panel A: honest vs leaky, per model ----------------
    axA.barh(y + h / 2, leaky, height=h, color=LEAKY_C, alpha=0.9,
             label="Leaky protocol ($b=44$)")
    axA.barh(y - h / 2, honest, height=h, color=HONEST_C, alpha=0.9,
             label="Honest protocol ($b=64$)")

    for yi, hv, lv in zip(y, honest, leaky):
        axA.text(lv + 0.9, yi + h / 2, f"{lv:.2f}", va="center", fontsize=8.5,
                 color=LEAKY_C)
        axA.text(hv + 0.9, yi - h / 2, f"{hv:.2f}", va="center", fontsize=8.5,
                 color=HONEST_C)

    axA.axvline(PAPER_TARGET, ls="--", lw=1.5, color="#333",
                label=f"Paper's reported {PAPER_TARGET:.2f}%")
    axA.axvline(CHANCE, ls=":", lw=1.4, color="#777",
                label=f"Chance {CHANCE:.2f}%")

    axA.set_yticks(y)
    axA.set_yticklabels(labels, fontsize=9.5)
    axA.set_xlim(0, 88)
    axA.set_xlabel("4-fold CV accuracy (%)")
    axA.set_title("(A) The same six models under both protocols")
    axA.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4,
               fontsize=8.5, frameon=False)

    # ---------------- Panel B: the inflation itself ----------------
    axB.barh(y, inflation, height=0.5, color=BAND_C, alpha=0.85)
    for yi, iv in zip(y, inflation):
        axB.text(iv + 0.35, yi, f"+{iv:.2f}", va="center", fontsize=9,
                 color=BAND_C)

    lo, hi = inflation.min(), inflation.max()
    axB.axvspan(lo, hi, color=BAND_C, alpha=0.10)
    axB.annotate(
        f"all six within {hi - lo:.2f} pp\ndespite unrelated architectures",
        xy=((lo + hi) / 2, y.max() + 0.62), ha="center", va="bottom",
        fontsize=9, color=BAND_C,
    )

    axB.set_yticks(y)
    axB.set_yticklabels([])
    axB.tick_params(axis="y", length=0)
    axB.set_xlim(0, 34)
    axB.set_ylim(y.min() - 0.7, y.max() + 1.5)
    axB.set_xlabel("leakage inflation (pp)")
    axB.set_title("(B) Inflation is a property of the split, not the model")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = os.path.join(OUT_DIR, f"inflation_matrix.{ext}")
        fig.savefig(path, bbox_inches="tight", dpi=200 if ext == "png" else None)
        print(f"wrote {path}")
    plt.close(fig)


def plot_phase2_summary() -> None:
    # Flatten the arms into bar rows, inserting a gap row between arms.
    rows: list[tuple[str, float, float | None, int]] = []
    arm_spans: list[tuple[str, float, float]] = []
    cursor = 0.0
    for arm_idx, (arm_label, methods) in enumerate(HONEST_ARMS):
        start = cursor
        for method, acc, std in methods:
            rows.append((method, acc, std, arm_idx))
            cursor += 1.0
        arm_spans.append((arm_label, start, cursor - 1.0))
        cursor += 0.8  # gap between arms

    y = np.array([-i for i, _ in enumerate(rows)], dtype=float)
    # recompute y honouring the gaps
    y = []
    cursor = 0.0
    for arm_idx, (_, methods) in enumerate(HONEST_ARMS):
        for _ in methods:
            y.append(-cursor)
            cursor += 1.0
        cursor += 0.8
    y = np.array(y)

    accs = np.array([r[1] for r in rows])
    stds = [r[2] for r in rows]
    arm_of = [r[3] for r in rows]
    arm_colours = ["#1f3a93", "#2e8b87", "#7a4f9e", "#d08c2e"]
    colours = [arm_colours[a] for a in arm_of]

    fig, ax = plt.subplots(figsize=(11.4, 6.4))

    # honest ceiling band, 45-55%, the range the chapter argues for
    ax.axvspan(45, 55, color="#27ae60", alpha=0.08, zorder=0)
    ax.text(50, y.min() - 1.05, "honest ceiling, 45-55%", ha="center",
            fontsize=9, color="#1e7a45")

    ax.barh(y, accs, height=0.62, color=colours, alpha=0.9, zorder=3)
    for yi, acc, std in zip(y, accs, stds):
        txt = f"{acc:.2f}" if std is None else f"{acc:.2f} ± {std:.2f}"
        ax.text(acc + 0.7, yi, txt, va="center", fontsize=8.5, color="#333",
                zorder=4)

    ax.axvline(PAPER_TARGET, ls="--", lw=1.6, color=LEAKY_C, zorder=2,
               label=f"Paper's reported {PAPER_TARGET:.2f}% (leaky)")
    ax.axvline(HEADLINE_HONEST, ls="--", lw=1.6, color=HONEST_C, zorder=2,
               label=f"Headline honest baseline {HEADLINE_HONEST:.2f}%")
    ax.axvline(CHANCE, ls=":", lw=1.5, color="#777", zorder=2,
               label=f"Chance {CHANCE:.2f}%")

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.5)

    # arm brackets down the left-hand side
    for (arm_label, _, _), colour, arm_idx in zip(
        arm_spans, arm_colours, range(len(arm_spans))
    ):
        ys = [yi for yi, a in zip(y, arm_of) if a == arm_idx]
        ax.text(1.2, max(ys) + 0.55, arm_label, fontsize=9, style="italic",
                color=colour, va="bottom", zorder=5)

    ax.set_xlim(0, 84)
    ax.set_ylim(y.min() - 1.6, y.max() + 1.2)
    ax.set_xlabel("4-fold CV accuracy (%)")
    ax.set_title("Every Phase-2 method under an honest protocol, grouped by "
                 "the arm it was measured on", fontsize=12)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.95)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = os.path.join(OUT_DIR, f"phase2_summary.{ext}")
        fig.savefig(path, bbox_inches="tight", dpi=200 if ext == "png" else None)
        print(f"wrote {path}")
    plt.close(fig)


def main() -> None:
    _style()
    os.makedirs(OUT_DIR, exist_ok=True)
    plot_inflation_matrix()
    plot_phase2_summary()

    print("\nInflation summary (leaky b=44 against honest b=64):")
    for label, honest, leaky, infl in INFLATION_PAIRS:
        print(f"  {label:<26} {honest:5.2f} -> {leaky:5.2f}  ({infl:+.2f} pp)")
    infls = [row[3] for row in INFLATION_PAIRS]
    print(f"  spread across all six: {max(infls) - min(infls):.2f} pp")


if __name__ == "__main__":
    main()
