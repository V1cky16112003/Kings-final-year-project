#!/usr/bin/env python3
# Plot the within-clip window-similarity figure that
# compute_window_similarity.py produces.
#
# Panel A is the mean cosine similarity between standardised DE windows L apart
# inside a clip, for the LDS-smoothed EEG features and for the eye features,
# which come from the same clips but are not LDS-smoothed. Both go against the
# between-clip floor, the similarity two windows have when the subject is all
# they share.
#
# Panel B is the full similarity matrix for one representative clip's EEG
# windows, so the reader can see the redundancy is not just between immediate
# neighbours.
#
# Reads:  experiments/maet_repro_ablation/data/window_similarity.json
# Writes: experiments/maet_repro_ablation/figures/window_similarity.{png,pdf}
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "window_similarity.json")
FIG_DIR = os.path.join(HERE, "figures")

EEG_C = "#1f3a93"
EYE_C = "#d08c2e"
MARK_C = "#c0392b"


def main() -> None:
    with open(DATA) as fh:
        d = json.load(fh)

    os.makedirs(FIG_DIR, exist_ok=True)
    plt.rcParams.update({
        "font.size": 11, "axes.titlesize": 12,
        "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120,
    })

    max_lag = d["max_lag"]
    lags = np.arange(1, max_lag + 1)
    eeg = np.array(d["eeg"]["mean_similarity_by_lag"][1:max_lag + 1], dtype=float)
    eye = np.array(d["eye"]["mean_similarity_by_lag"][1:max_lag + 1], dtype=float)
    mean_len = d["clip_length_windows"]["mean"]

    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(13.0, 4.8), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )

    # ---------------- Panel A: similarity decay ----------------
    axA.plot(lags, eeg, lw=2.2, color=EEG_C,
             label="EEG differential entropy (LDS-smoothed)")
    axA.plot(lags, eye, lw=2.2, color=EYE_C,
             label="Eye movement features (not smoothed)")
    axA.axhline(d["eeg"]["between_clip_mean"], ls=":", lw=1.5, color=EEG_C, alpha=0.8)
    axA.axhline(d["eye"]["between_clip_mean"], ls=":", lw=1.5, color=EYE_C, alpha=0.8)
    axA.text(max_lag * 0.60, 0.045, "between-clip floor (both modalities)",
             fontsize=9, color="#555")

    axA.axvline(44, ls="--", lw=1.5, color=MARK_C, alpha=0.9)
    axA.annotate(
        f"$b=44$, the block size that\nreproduces 71.28%:\nEEG still at {eeg[43]:.3f}",
        xy=(44, eeg[43]), xytext=(30.5, 0.80), fontsize=9, color=MARK_C,
        arrowprops=dict(arrowstyle="->", color=MARK_C, lw=1.1),
    )
    axA.plot([1], [eeg[0]], marker="o", ms=6, color=EEG_C)
    axA.annotate(f"adjacent windows: {eeg[0]:.5f}", xy=(1, eeg[0]), xytext=(5, 1.055),
                 fontsize=9, color=EEG_C)

    axA.axvspan(mean_len, max_lag, color="black", alpha=0.045)
    axA.text((mean_len + max_lag) / 2, 0.19,
             "beyond the mean clip\nlength, only longer\nclips contribute",
             fontsize=8, color="#666", ha="center")

    axA.set_xlim(1, max_lag)
    axA.set_ylim(-0.05, 1.13)
    axA.set_xlabel("separation between windows within a clip (windows)")
    axA.set_ylabel("mean cosine similarity")
    axA.set_title("(A) How fast a window stops resembling its neighbours")
    axA.legend(loc="lower left", bbox_to_anchor=(0.01, 0.05), fontsize=9,
               framealpha=0.95)

    # ---------------- Panel B: one clip's similarity matrix ----------------
    # The colour scale spans the matrix's own range rather than 0-1: every entry sits
    # above 0.9, so a 0-1 scale renders the panel a uniform block and hides the
    # structure. The scale minimum is stated on the colourbar and in the caption.
    mat = np.array(d["example"]["similarity_matrix"], dtype=float)
    lo = float(np.floor(mat.min() * 100) / 100)
    im = axB.imshow(mat, cmap="Blues", vmin=lo, vmax=1.0, origin="upper")
    fig.colorbar(im, ax=axB, fraction=0.046, pad=0.04,
                 label=f"cosine similarity (scale starts at {lo:.2f})")
    axB.set_xlabel("window index within clip")
    axB.set_ylabel("window index within clip")
    axB.set_title(f"(B) One clip's {mat.shape[0]} EEG windows, pairwise\n"
                  f"every pair is at least {mat.min():.3f} similar", fontsize=11)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = os.path.join(FIG_DIR, f"window_similarity.{ext}")
        fig.savefig(path, bbox_inches="tight", dpi=200 if ext == "png" else None)
        print(f"wrote {path}")

    print(f"\nEEG  lag 1: {eeg[0]:.5f}   lag 44: {eeg[43]:.5f}   "
          f"floor: {d['eeg']['between_clip_mean']:.5f}")
    print(f"Eye  lag 1: {eye[0]:.5f}   lag 44: {eye[43]:.5f}   "
          f"floor: {d['eye']['between_clip_mean']:.5f}")
    print(f"example clip: subject {d['example']['subject']}, clip "
          f"{d['example']['clip']}, {mat.shape[0]} windows")
    print(f"clip length: mean {mean_len:.2f}, range "
          f"{d['clip_length_windows']['min']}-{d['clip_length_windows']['max']}")


if __name__ == "__main__":
    main()
