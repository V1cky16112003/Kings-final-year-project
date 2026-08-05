#!/usr/bin/env python3
# Reproducibility demonstration, for the video presentation and the viva.
#
# Run:
#     python demo/reproduce_demo.py
#
# Three beats, all offline on CPU, none of which need the SEED-VII dataset:
#
#   1. Environment self-test. Builds MAET and DAMS-GCT and pushes a synthetic
#      batch through both. Same check as verify_install.py, inlined here so the
#      whole demonstration is one command.
#
#   2. A saved checkpoint scoring windows it never saw. Loads the exported
#      weights together with the exact z-score statistics that checkpoint was
#      trained under, then scores the held-out fold shipped alongside it. The
#      live accuracy is printed next to the accuracy recorded at export time;
#      those two agreeing is the point of the exercise.
#
#   3. The cohort manifests. Reads the recorded per-subject accuracies for all
#      20 subjects under both protocols and prints the two headline numbers of
#      the dissertation side by side.
#
# Beat 2 reports a single fold of a single subject, which is the only fully
# self-contained artefact in the repository. Subject 1 is one of the weaker
# subjects, so that number sits well below the cohort mean printed in beat 3.
# This is stated in the output so it cannot be misread.

import contextlib
import io
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")  # keep the terminal clean on camera

import numpy as np
import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.models.maet import build_maet
from src.models.dams_gct import build_dams_gct_adapter

ARTIFACT_DIR = os.path.join(_REPO_ROOT, "demo_artifacts", "maet", "subject_1_fold_0")
CHECKPOINT_ROOT = os.path.join(_REPO_ROOT, "runs", "full_checkpoints")

WIDTH = 78


def rule(char="-"):
    print(char * WIDTH)


def beat(n, title):
    print()
    rule("=")
    print(f"  {n}.  {title}")
    rule("=")


# --------------------------------------------------------------------------
# Beat 1 — the environment builds and runs
# --------------------------------------------------------------------------

def check_environment():
    beat(1, "Environment self-test")
    print("  No dataset, no GPU. Anyone can run this before committing compute.\n")

    config = {
        "dataset": {"num_classes": 7},
        "model": {
            "eeg_dim": 310, "eye_dim": 33, "embed_dim": 64, "depth": 3,
            "num_views": 5, "num_heads": 4, "mlp_ratio": 4.0, "qkv_bias": True,
            "dropout": 0.0, "attn_drop": 0.0, "drop_path_rate": 0.0,
            "layer_scale_init_values": 0.1, "mixffn_start_layer_index": 2,
            "graph_encoder": {"hidden_dim": 128, "num_gcn_layers": 3, "dropout": 0.3},
            "fusion": {"embed_dim": 256, "attention_heads": 8},
        },
    }

    eeg = torch.randn(2, 310)
    eye = torch.randn(2, 33)

    for name, factory in (("MAET", build_maet), ("DAMS-GCT", build_dams_gct_adapter)):
        # the DAMS-GCT adapter prints its own parameter count on construction
        with contextlib.redirect_stdout(io.StringIO()):
            model = factory(config)
        out = model(eeg=eeg, eye=eye)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  {name:<10} built  ({n_params:,} parameters)   "
              f"forward pass -> logits {tuple(out['logits'].shape)}")

    print(f"\n  torch {torch.__version__}   all architectures load and run.")


# --------------------------------------------------------------------------
# Beat 2 — a checkpoint scores a fold it never saw
# --------------------------------------------------------------------------

def score_held_out_fold():
    beat(2, "A saved checkpoint scoring windows it never saw")

    if not os.path.isdir(ARTIFACT_DIR):
        print(f"  demo_artifacts not found at {ARTIFACT_DIR}")
        print("  Run scripts/w4_export_checkpoint.slurm on the HPC, then sync_from_hpc.sh.")
        return

    config = json.load(open(os.path.join(ARTIFACT_DIR, "model_config.json")))
    stats = json.load(open(os.path.join(ARTIFACT_DIR, "norm_stats.json")))
    summary = json.load(open(os.path.join(ARTIFACT_DIR, "summary.json")))
    data = np.load(os.path.join(ARTIFACT_DIR, "test_windows.npz"))

    n_clips = len(set(data["video_ids"].tolist()))
    print(f"  Subject {summary['subject_id']}, fold {summary['fold_idx']}, "
          f"protocol '{summary['protocol']}'")
    print(f"  Held-out test fold: {len(data['labels'])} windows drawn from "
          f"{n_clips} clips,")
    print("  none of which contributed a single window to this checkpoint's training.\n")

    model = build_maet(config)
    model.load_state_dict(torch.load(os.path.join(ARTIFACT_DIR, "model.pt"),
                                     map_location="cpu"))
    model.eval()

    # The exported statistics are the ones fitted on this fold's training split.
    # Standardising with anything else would itself be a leak.
    eeg = (data["eeg"] - np.array(stats["eeg_mean"])) / np.array(stats["eeg_std"])
    eye = (data["eye"] - np.array(stats["eye_mean"])) / np.array(stats["eye_std"])

    with torch.no_grad():
        logits = model(eeg=torch.tensor(eeg, dtype=torch.float32),
                       eye=torch.tensor(eye, dtype=torch.float32))["logits"]

    live = (logits.argmax(1).numpy() == data["labels"]).mean() * 100
    recorded = summary["test_accuracy"] * 100

    print(f"  accuracy computed live now  :  {live:.2f}%")
    print(f"  accuracy recorded at export :  {recorded:.2f}%")
    rule()
    verdict = "match" if abs(live - recorded) < 0.01 else f"differ by {abs(live-recorded):.2f} pp"
    print(f"  The archive's claim and the code's output {verdict}.")
    print("\n  Note: one fold of one subject, the only self-contained artefact here.")
    print("  Subject 1 is among the weaker subjects. The cohort figure follows.")


# --------------------------------------------------------------------------
# Beat 3 — the recorded cohort results, both protocols
# --------------------------------------------------------------------------

def show_cohort_results():
    beat(3, "Recorded results across all 20 subjects, both protocols")

    rows = []
    for mode, label in (("honest", "Honest (clip-level)"),
                        ("leaky", "Leaky (block_size=44)")):
        path = os.path.join(CHECKPOINT_ROOT, mode, "manifest.json")
        if not os.path.exists(path):
            print(f"  {mode} manifest not found at {path}")
            return
        m = json.load(open(path))
        accs = np.array([s["mean_accuracy"] for s in m["subjects"].values()]) * 100
        rows.append((label, m, accs))

    print(f"  {'Protocol':<24}{'Subjects':>9}{'Mean':>9}{'Std':>8}{'Min':>8}{'Max':>8}")
    rule()
    for label, m, accs in rows:
        print(f"  {label:<24}{m['n_subjects_done']:>9}{accs.mean():>8.2f}%"
              f"{accs.std():>7.2f}{accs.min():>8.2f}{accs.max():>8.2f}")
    rule()

    honest, leaky = rows[0][2].mean(), rows[1][2].mean()
    n_higher = int((rows[1][2] > rows[0][2]).sum())
    print(f"  Inflation from the split alone: {leaky - honest:+.2f} pp")
    print(f"  Subjects scoring higher under the leaky split: {n_higher} of {len(rows[0][2])}")
    print("\n  Paper's reported figure: 71.28%. Same model, same features, same code.")
    print("  The only thing that changed is where the fold boundary falls.")
    print("\n  These weights were re-trained under an identical protocol, config and")
    print("  seed, and land within 0.3 pp of the figures reported in the dissertation")
    print("  (53.40% and 71.45%). See runs/full_checkpoints/CHECKPOINTS_README.md.")


def main():
    print()
    rule("=")
    print("  MULTIMODAL EMOTION RECOGNITION ON SEED-VII")
    print("  Reproducibility demonstration, CPU only, no dataset required")
    rule("=")

    check_environment()
    score_held_out_fold()
    show_cohort_results()

    print()
    rule("=")
    print("  Full procedure: REPRODUCE.md    Checkpoints: runs/full_checkpoints/")
    rule("=")
    print()


if __name__ == "__main__":
    main()
