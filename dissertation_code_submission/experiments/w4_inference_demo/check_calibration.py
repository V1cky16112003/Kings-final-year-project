#!/usr/bin/env python3
# W4: is the MC-Dropout confidence actually calibrated?
#
# Takes the artifacts export_checkpoint.py produces, once they have been
# rsynced back from the HPC, and reports the Expected Calibration Error along
# with a reliability diagram. Both are computed over the held-out showcase test
# windows using Monte Carlo Dropout uncertainty.
#
# ECE = sum_b (|B_b|/N) * | acc_b - conf_b |
#
# Predictions are binned by their MC-Dropout mean confidence into B equal-width
# bins. acc_b is the empirical accuracy inside bin b, conf_b the mean
# confidence there. Lower is better, and an ECE of 0 means confidence tracks
# accuracy perfectly.
#
# Output:
#     experiments/w4_inference_demo/figures/<model>_reliability.png
#
# It also prints the ECE, mean confidence, accuracy, and the predictive-entropy
# gap between correct and incorrect predictions. That last one is the real test
# of whether the uncertainty is worth anything: it should be higher on the
# wrong predictions.
#
# Usage:
#     python check_calibration.py --artifacts demo_artifacts/maet/subject_1_fold_0 \
#         --model maet --n-samples 30 --device cpu

import argparse
import json
import os
import sys

import numpy as np
import torch

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.models.maet import build_maet
from src.models.dams_gct import build_dams_gct_adapter
from src.inference.mc_dropout import predict_with_uncertainty

FACTORIES = {"maet": build_maet, "dams_gct": build_dams_gct_adapter}


def load_artifacts(art_dir):
    with open(os.path.join(art_dir, "model_config.json")) as f:
        config = json.load(f)
    with open(os.path.join(art_dir, "norm_stats.json")) as f:
        norm = {k: np.array(v, dtype=np.float32) for k, v in json.load(f).items()}
    tw = np.load(os.path.join(art_dir, "test_windows.npz"))
    state = torch.load(
        os.path.join(art_dir, "model.pt"),
        map_location="cpu",
        weights_only=True,
    )
    return config, norm, tw, state


def normalize(eeg, eye, norm):
    return (
        (eeg - norm["eeg_mean"]) / norm["eeg_std"],
        (eye - norm["eye_mean"]) / norm["eye_std"],
    )


def expected_calibration_error(confidences, correctness, n_bins=10):
    # ECE over equal-width confidence bins spanning [0, 1].
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece, totals = 0.0, 0.0
    rows = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        in_bin = (confidences > lo) & (confidences <= hi) if i > 0 else \
                 (confidences >= lo) & (confidences <= hi)
        n_b = int(in_bin.sum())
        if n_b == 0:
            continue
        acc_b = float(correctness[in_bin].mean())
        conf_b = float(confidences[in_bin].mean())
        ece += (n_b / len(confidences)) * abs(acc_b - conf_b)
        totals += n_b
        rows.append((lo, hi, n_b, acc_b, conf_b))
    return ece, rows


def main():
    parser = argparse.ArgumentParser(description="W4 calibration check (MC-Dropout)")
    parser.add_argument("--artifacts", required=True,
                        help="Path to a demo_artifacts/<model>/subject_<sid>_fold_<f>/ dir")
    parser.add_argument("--model", choices=list(FACTORIES), required=True)
    parser.add_argument("--n-samples", type=int, default=30)
    parser.add_argument("--n-bins", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    device = torch.device(args.device)
    config, norm, tw, state = load_artifacts(args.artifacts)

    factory = FACTORIES[args.model]
    model = factory(config)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    eeg_raw = tw["eeg"]
    eye_raw = tw["eye"]
    labels = tw["labels"]
    eeg_n, eye_n = normalize(eeg_raw.astype(np.float32), eye_raw.astype(np.float32), norm)

    N = eeg_n.shape[0]
    confidences = np.empty(N, dtype=np.float32)
    preds = np.empty(N, dtype=np.int64)
    entropies = np.empty(N, dtype=np.float32)
    epistemic = np.empty(N, dtype=np.float32)

    bs = args.batch_size
    for s in range(0, N, bs):
        e = torch.from_numpy(eeg_n[s:s + bs]).to(device)
        y = torch.from_numpy(eye_n[s:s + bs]).to(device)
        out = predict_with_uncertainty(model, e, y, n_samples=args.n_samples)
        b = out["predicted_class"].shape[0]
        confidences[s:s + bs] = out["confidence"].cpu().numpy()[:b]
        preds[s:s + bs] = out["predicted_class"].cpu().numpy()[:b]
        entropies[s:s + bs] = out["predictive_entropy"].cpu().numpy()[:b]
        epistemic[s:s + bs] = out["epistemic_uncertainty"].cpu().numpy()[:b]

    correctness = (preds == labels).astype(np.float32)
    accuracy = float(correctness.mean())
    mean_conf = float(confidences.mean())
    ece, rows = expected_calibration_error(confidences, correctness, args.n_bins)

    correct_ent = float(entropies[correctness == 1].mean()) if (correctness == 1).any() else float("nan")
    wrong_ent = float(entropies[correctness == 0].mean()) if (correctness == 0).any() else float("nan")

    print(f"\n=== Calibration report: {args.model} ===")
    print(f"  N test windows   : {N}")
    print(f"  MC-Dropout samples: {args.n_samples}")
    print(f"  Accuracy         : {accuracy:.4f}")
    print(f"  Mean confidence  : {mean_conf:.4f}")
    print(f"  ECE ({args.n_bins} bins)   : {ece:.4f}")
    print(f"  Pred. entropy (correct): {correct_ent:.4f}")
    print(f"  Pred. entropy (wrong)  : {wrong_ent:.4f}")
    print(f"  Entropy gap (wrong-correct): {wrong_ent - correct_ent:+.4f}  "
          f"(positive => uncertainty higher on errors, as desired)")
    print("  Reliability per bin:")
    print(f"    {'bin':>12} {'n':>6} {'acc':>7} {'conf':>7} {'gap':>7}")
    for lo, hi, n_b, acc_b, conf_b in rows:
        print(f"    [{lo:.2f},{hi:.2f}] {n_b:>6d} {acc_b:>7.4f} {conf_b:>7.4f} "
              f"{(acc_b - conf_b):>+7.4f}")

    # reliability diagram
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig_dir = os.path.join(os.path.dirname(__file__), "figures")
        os.makedirs(fig_dir, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))

        xs = [(lo + hi) / 2 for lo, hi, *_ in rows]
        accs = [r[3] for r in rows]
        confs = [r[4] for r in rows]
        ax = axes[0]
        ax.bar(xs, accs, width=0.08, alpha=0.6, label="empirical accuracy")
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("confidence"); ax.set_ylabel("accuracy")
        ax.set_title(f"{args.model}: reliability diagram (ECE={ece:.3f})")

        ax = axes[1]
        mask_c = correctness == 1
        ax.hist(entropies[mask_c], bins=30, alpha=0.6, label="correct", density=True)
        ax.hist(entropies[~mask_c], bins=30, alpha=0.6, label="wrong", density=True)
        ax.set_xlabel("predictive entropy"); ax.set_ylabel("density")
        ax.set_title("entropy: correct vs wrong"); ax.legend()

        out_png = os.path.join(fig_dir, f"{args.model}_reliability.png")
        fig.tight_layout(); fig.savefig(out_png, dpi=120)
        print(f"  saved figure -> {out_png}")
    except Exception as e:
        print(f"  (matplotlib unavailable, skipped figure: {e})")


if __name__ == "__main__":
    main()
