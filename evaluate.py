#!/usr/bin/env python3
"""
evaluate.py — Model Evaluation & Visualisation
"""

import argparse
import json
import logging
import os
import sys

import yaml
import torch

from src.evaluation.visualisation import plot_training_history, plot_graph_adjacency

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Evaluate DAMS-GCT")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="evaluation_results")
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load checkpoint
    if not os.path.exists(args.checkpoint):
        logger.error(f"Not found: {args.checkpoint}")
        sys.exit(1)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    logger.info(f"Checkpoint epoch: {ckpt.get('epoch', '?')}")
    logger.info(f"Metrics: {ckpt.get('metrics', {})}")

    # History
    hist_path = os.path.join(os.path.dirname(args.checkpoint), "history.json")
    if os.path.exists(hist_path) and args.plots:
        with open(hist_path) as f:
            history = json.load(f)
        plot_training_history(history, save_path=os.path.join(args.output_dir, "training_history.png"))

    # LOSO summary
    loso_path = os.path.join(os.path.dirname(os.path.dirname(args.checkpoint)), "loso_summary.json")
    if os.path.exists(loso_path):
        with open(loso_path) as f:
            loso = json.load(f)
        logger.info(f"LOSO: {loso['avg_accuracy']:.4f} ± {loso['std_accuracy']:.4f}")

    # Save report
    report = {
        "checkpoint": args.checkpoint,
        "epoch": ckpt.get("epoch"),
        "metrics": ckpt.get("metrics", {}),
    }
    with open(os.path.join(args.output_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info(f"✅ Report → {args.output_dir}")


if __name__ == "__main__":
    main()
