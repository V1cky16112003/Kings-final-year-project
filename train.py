#!/usr/bin/env python3
"""
train.py — DAMS-GCT Training Script
=====================================
Train the uncertainty-aware DAMS-GCT on SEED-VII or MultiPhysio-HRC.

Usage:
    python train.py --config configs/seed_vii.yaml
    python train.py --config configs/multiphysio_hrc.yaml --epochs 200 --batch-size 128
"""

import argparse
import logging
import os
import sys

import yaml
import torch

from src.data import SEEDVIILoader, MultiPhysioHRCLoader, Preprocessor, get_loso_splits
from src.models.dams_gct import build_dams_gct
from src.training.losses import (
    FocalLoss, EvidentialClassificationLoss, CombinedLoss
)
from src.training.trainer import Trainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config(config_path, base_path="configs/base.yaml"):
    with open(base_path, "r") as f:
        base = yaml.safe_load(f)
    with open(config_path, "r") as f:
        dataset = yaml.safe_load(f)
    return {**base, **dataset}


def get_loader(config):
    name = config["dataset"]["name"]
    data_dir = config["dataset"]["data_dir"]
    if name == "seed_vii":
        return SEEDVIILoader(data_dir=data_dir)
    elif name == "multiphysio_hrc":
        return MultiPhysioHRCLoader(data_dir=data_dir)
    else:
        raise ValueError(f"Unknown dataset: {name}")


def main():
    parser = argparse.ArgumentParser(description="Train DAMS-GCT")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--base-config", type=str, default="configs/base.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=str, default=None)
    args = parser.parse_args()

    config = load_config(args.config, args.base_config)
    if args.epochs:
        config["training"]["epochs"] = args.epochs
    if args.batch_size:
        config["training"]["batch_size"] = args.batch_size
    if args.lr:
        config["training"]["learning_rate"] = args.lr

    output_dir = args.output_dir or config.get("experiment", {}).get("output_dir", "runs")

    logger.info("=" * 60)
    logger.info("DAMS-GCT — Uncertainty-Aware Multimodal Emotion Recognition")
    logger.info("=" * 60)
    logger.info(f"Dataset: {config['dataset']['name']}")
    logger.info(f"Device:  {args.device}")

    # Load data
    logger.info("\n📂 Loading dataset...")
    loader = get_loader(config)
    subjects = loader.load_all()
    if not subjects:
        logger.error("No subjects loaded!")
        sys.exit(1)

    # ── Preprocessing ───────────────────────────────────────────────────────
    # Both SEED-VII (DE features) and MultiPhysio-HRC in 'features' mode
    # provide pre-windowed data — skip sliding-window segmentation.
    # Only MultiPhysio-HRC in 'filtered' mode (raw 256 Hz signals) needs
    # the full Preprocessor pipeline.
    dataset_name  = config["dataset"]["name"]
    loader_mode   = config["dataset"].get("loader_mode", "features")
    use_prewindow = (dataset_name == "seed_vii") or \
                    (dataset_name == "multiphysio_hrc" and loader_mode == "features")

    if use_prewindow:
        logger.info(f"\n🔧 Pre-extracted features detected — applying z-score normalisation only.")
        for subj in subjects:
            for key, arr in subj["signals"].items():
                mean = arr.mean(axis=0, keepdims=True)
                std  = arr.std(axis=0, keepdims=True)
                std[std < 1e-8] = 1.0
                subj["signals"][key] = ((arr - mean) / std).astype("float32")
        processed = subjects
    else:
        logger.info("\n🔧 Preprocessing raw signals (windowing + filtering)...")
        from src.data.preprocessing import Preprocessor
        preprocessor = Preprocessor(
            normalisation=config.get("data", {}).get("normalisation", "zscore"),
            window_size_sec=config.get("data", {}).get("window_size_sec", 5.0),
            window_overlap=config.get("data", {}).get("window_overlap", 0.5),
        )
        processed = [preprocessor.process_subject(s) for s in subjects]

    processed = [p for p in processed if p.get("signals")]


    # LOSO splits
    logger.info("\n📊 Creating LOSO splits...")
    mixup = config.get("training", {}).get("mixup_alpha", 0.0)
    splits = get_loso_splits(processed, mixup_alpha=mixup)

    # Build model
    logger.info("\n🏗️  Building DAMS-GCT...")
    model = build_dams_gct(config)

    # Loss
    num_classes = config["dataset"].get("num_classes", 7)
    task_loss = FocalLoss(
        label_smoothing=config["training"].get("label_smoothing", 0.1)
    )
    unc_loss = EvidentialClassificationLoss(
        num_classes=num_classes,
        lambda_kl=config["training"]["loss"].get("evidential_lambda", 0.1),
    )
    criterion = CombinedLoss(task_loss, unc_loss)

    # Train
    trainer = Trainer(model=model, criterion=criterion, device=args.device,
                      config=config.get("training", {}))

    logger.info("\n🚀 Starting LOSO cross-validation...")
    results = trainer.loso_cv(
        loso_splits=splits,
        num_epochs=config["training"]["epochs"],
        batch_size=config["training"]["batch_size"],
        base_dir=output_dir,
    )

    logger.info(f"\n✅ Done — Accuracy: {results['avg_accuracy']:.4f} ± {results['std_accuracy']:.4f}")


if __name__ == "__main__":
    main()
