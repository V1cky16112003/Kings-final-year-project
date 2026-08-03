#!/usr/bin/env python3
# Self-supervised masked-feature pretraining, Path B.
#
# Pretrains the MAET encoder with a tabular masked-autoencoder objective over
# the pooled, unlabelled windows from all subjects, then saves the encoder
# weights alone for transfer. Finetuning happens afterwards through:
#
#     python train_maet.py --pretrained-encoder runs/pretrain/encoder.pt ...
#
# Protocol notes
# --------------
# Labels never enter this script. It is purely self-supervised.
#
# One global z-score is fit over the pooled windows and saved next to the
# encoder for reference. Supervised finetuning still uses its own per-fold
# z-score, which is fine because the encoder's first Linear absorbs the affine
# difference between the two.
#
# Masking works per sample: a fraction `mask_ratio` of the 310 EEG dims and the
# 33 eye dims get zeroed. Zeroing is a valid mask after z-scoring, where the
# mean is about 0. MSE is then computed on the masked positions only, MAE-style.
#
# load_seed_vii_for_maet, zscore_fit, CosineWarmupScheduler and select_subjects
# all come from train_maet.py, which stays the single source of truth for data
# loading.
#
# Usage:
#     python pretrain_maet.py --config configs/pretrain_seed_vii.yaml \
#         --data-dir <SEED-VII path> --output-dir runs/pretrain

import argparse
import json
import logging
import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from train_maet import (
    load_seed_vii_for_maet,
    zscore_fit,
    CosineWarmupScheduler,
    select_subjects,
)
from src.models.maet.pretrain import MAETPretrainer

logger = logging.getLogger("pretrain_maet")


def masked_mse(recon: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # Mean squared error over the masked positions only. `mask` is 1 where a
    # position was masked.
    diff = (recon - target) ** 2 * mask
    return diff.sum() / mask.sum().clamp(min=1.0)


def pretrain(config, device, output_dir, data_dir, subject_arg, seed):
    os.makedirs(output_dir, exist_ok=True)
    pre = config.get("pretrain", {})
    mask_ratio  = pre.get("mask_ratio", 0.5)
    epochs      = pre.get("epochs", 100)
    batch_size  = pre.get("batch_size", 256)
    lr          = pre.get("learning_rate", 3e-4)
    wd          = pre.get("weight_decay", 0.01)
    warmup      = pre.get("warmup_epochs", 10)
    num_workers = pre.get("num_workers", 4)
    grad_clip   = pre.get("gradient_clip", 1.0)
    use_amp     = device.type == "cuda" and pre.get("use_amp", True)
    pin         = device.type == "cuda"

    # Pool unlabelled windows across all (selected) subjects
    subjects = load_seed_vii_for_maet(data_dir)
    subjects = select_subjects(subjects, subject_arg)
    eeg = np.concatenate([s["eeg"] for s in subjects], axis=0).astype(np.float32)
    eye = np.concatenate([s["eye"] for s in subjects], axis=0).astype(np.float32)
    logger.info(f"Pretraining pool: {eeg.shape[0]} windows from "
                f"{len(subjects)} subjects (EEG {eeg.shape}, Eye {eye.shape})")

    # Global z-score (fit on the whole pool)
    eeg_mean, eeg_std = zscore_fit(eeg)
    eye_mean, eye_std = zscore_fit(eye)
    eeg = (eeg - eeg_mean) / eeg_std
    eye = (eye - eye_mean) / eye_std
    np.savez(os.path.join(output_dir, "scaler.npz"),
             eeg_mean=eeg_mean, eeg_std=eeg_std, eye_mean=eye_mean, eye_std=eye_std)

    ds = TensorDataset(torch.tensor(eeg), torch.tensor(eye))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True,
                        num_workers=num_workers, pin_memory=pin)

    # Model / optim / sched / amp (mirrors train_one_fold setup)
    model = MAETPretrainer(config).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = CosineWarmupScheduler(optimiser, warmup, epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    logger.info(f"Pretrain: epochs={epochs} batch={batch_size} lr={lr} wd={wd} "
                f"mask_ratio={mask_ratio} amp={use_amp} device={device}")

    best_loss = float("inf")
    for epoch in range(epochs):
        model.train()
        running, n = 0.0, 0
        for eeg_b, eye_b in loader:
            eeg_b = eeg_b.to(device, non_blocking=True)
            eye_b = eye_b.to(device, non_blocking=True)
            # Bernoulli masks: 1 = masked (predict), 0 = visible.
            eeg_mask = (torch.rand_like(eeg_b) < mask_ratio).float()
            eye_mask = (torch.rand_like(eye_b) < mask_ratio).float()
            eeg_in = eeg_b * (1.0 - eeg_mask)
            eye_in = eye_b * (1.0 - eye_mask)

            optimiser.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                recon_eeg, recon_eye = model(eeg_in, eye_in)
                loss = masked_mse(recon_eeg, eeg_b, eeg_mask) + \
                       masked_mse(recon_eye, eye_b, eye_mask)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimiser)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimiser)
            scaler.update()
            running += loss.item() * eeg_b.size(0)
            n += eeg_b.size(0)
        scheduler.step()

        epoch_loss = running / max(n, 1)
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.encoder_state_dict(), os.path.join(output_dir, "encoder.pt"))
        if epoch % 10 == 0 or epoch == epochs - 1:
            logger.info(f"  Epoch {epoch:3d} | recon loss={epoch_loss:.5f} "
                        f"(best={best_loss:.5f}) | lr={optimiser.param_groups[0]['lr']:.2e}")

    with open(os.path.join(output_dir, "pretrain_meta.json"), "w") as f:
        json.dump({
            "mask_ratio": mask_ratio, "epochs": epochs, "batch_size": batch_size,
            "learning_rate": lr, "weight_decay": wd, "warmup_epochs": warmup,
            "best_recon_loss": best_loss,
            "num_windows": int(eeg.shape[0]),
            "subjects_used": [s["subject_id"] for s in subjects],
            "encoder_path": os.path.join(output_dir, "encoder.pt"),
        }, f, indent=2)
    logger.info(f"Saved encoder -> {os.path.join(output_dir, 'encoder.pt')} "
                f"(best recon loss {best_loss:.5f})")


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(description="MAET self-supervised pretraining (Path B)")
    parser.add_argument("--config", type=str, default="configs/pretrain_seed_vii.yaml")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="runs/pretrain")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--mask-ratio", type=float, default=None)
    parser.add_argument("--subject", type=str, default=None,
                        help="Restrict the pretraining pool to these subject IDs "
                             "(comma-separated). Default: all subjects.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    if args.epochs:            config["pretrain"]["epochs"] = args.epochs
    if args.batch_size:        config["pretrain"]["batch_size"] = args.batch_size
    if args.lr:                config["pretrain"]["learning_rate"] = args.lr
    if args.weight_decay is not None: config["pretrain"]["weight_decay"] = args.weight_decay
    if args.mask_ratio is not None:   config["pretrain"]["mask_ratio"] = args.mask_ratio
    data_dir = args.data_dir or config["dataset"]["data_dir"]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    pretrain(config, device, args.output_dir, data_dir, args.subject, args.seed)


if __name__ == "__main__":
    main()
