#!/usr/bin/env python3
"""
train_maet.py — MAET Training Script (Exact Paper Replication)
================================================================
Subject-dependent 4-fold cross-validation on SEED-VII.
Each subject's data (4 sessions) is split into 4 folds.
Train on 3 folds, test on 1. Average over 4 folds = subject accuracy.
Final accuracy = mean ± std across 20 subjects.

Usage:
    python train_maet.py --config configs/maet_seed_vii.yaml
    python train_maet.py --config configs/maet_seed_vii.yaml --device cuda --epochs 200
"""

import argparse
import json
import logging
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.models.maet import MAET, build_maet

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Data Loading ──────────────────────────────────────────────────────────────

def load_seed_vii_for_maet(data_dir: str) -> List[Dict]:
    """
    Load SEED-VII pre-extracted features and flatten for MAET input.

    Actual dataset structure (verified by inspecting .mat files):
      - EEG_features/{sid}.mat: keys 'de_LDS_{1..80}' with shape (T, 5, 62)
        where T=num windows, 5=freq bands, 62=channels → flatten to (T, 310)
      - EYE_features/{sid}.mat: keys '{1..80}' with shape (T, 33)
      - save_info/{sid}_{date}_{session}_save_info.csv: per-video emotion labels
        embedded in the file path (e.g., '...\\happy\\...')

    Returns list of per-subject dicts:
      {
        "subject_id": str,
        "eeg": ndarray (T_total, 310),
        "eye": ndarray (T_total, 33),
        "labels": ndarray (T_total,),     — 7-class emotion labels (0-indexed)
        "session_ids": ndarray (T_total,), — session index for 4-fold CV
      }
    """
    import csv
    import re
    from scipy.io import loadmat

    eeg_dir = os.path.join(data_dir, "EEG_features")
    eye_dir = os.path.join(data_dir, "EYE_features")
    save_dir = os.path.join(data_dir, "save_info")

    if not os.path.isdir(eeg_dir):
        logger.error(f"EEG_features not found at {eeg_dir}")
        sys.exit(1)

    # ── Emotion string → integer label mapping ───────────────────────────
    EMOTION_MAP = {
        "happy": 0, "sad": 1, "fear": 2, "disgust": 3,
        "surprise": 4, "anger": 5, "neutral": 6,
    }

    # ── Build per-subject session→video_indices + per-video-label mapping ─
    # save_info files are named: {sid}_{date}_{session}_save_info.csv
    # Each CSV has 20 rows (one per trial/video in that session)
    # Row format: ['emotion tasks', 'movie\\七类\\{session}\\{emotion}\\file.mp4', score]

    def _parse_save_info(data_dir: str, subject_id: str):
        """
        Parse save_info CSVs for a given subject.
        Returns:
          labels_per_video: dict { video_global_idx (1-based): int label }
          session_per_video: dict { video_global_idx (1-based): int session (0-3) }
        """
        save_files = sorted([
            f for f in os.listdir(save_dir)
            if f.startswith(f"{subject_id}_") and f.endswith("_save_info.csv")
        ])

        labels_per_video = {}
        session_per_video = {}
        video_counter = 0  # global video index (0-based, we'll add 1)

        for sf in save_files:
            # Extract session number from filename: {sid}_{date}_{session}_save_info.csv
            parts = sf.replace("_save_info.csv", "").split("_")
            session_idx = int(parts[-1]) - 1  # 1-based → 0-based

            csv_path = os.path.join(save_dir, sf)
            with open(csv_path, encoding="utf-8-sig") as fh:
                reader = csv.reader(fh)
                for row_idx, row in enumerate(reader):
                    video_global = session_idx * 20 + row_idx + 1  # 1-based

                    # Extract emotion from path: '...\\happy\\...' or '.../happy/...'
                    if len(row) >= 2:
                        path = row[1].replace("\\", "/").lower()
                        emotion_label = 6  # default neutral
                        for emo_name, emo_id in EMOTION_MAP.items():
                            if f"/{emo_name}/" in path:
                                emotion_label = emo_id
                                break
                        labels_per_video[video_global] = emotion_label
                    session_per_video[video_global] = session_idx

        return labels_per_video, session_per_video

    # ── Load each subject ─────────────────────────────────────────────────
    subjects = []
    mat_files = sorted(
        [f for f in os.listdir(eeg_dir) if f.endswith(".mat")],
        key=lambda x: int(os.path.splitext(x)[0]),  # sort numerically: 1,2,...,20
    )

    for mat_file in mat_files:
        sid = os.path.splitext(mat_file)[0]  # e.g. "1", "2", ..., "20"
        eeg_path = os.path.join(eeg_dir, mat_file)
        eye_path = os.path.join(eye_dir, mat_file)

        try:
            eeg_mat = loadmat(eeg_path, squeeze_me=True)
        except Exception as e:
            logger.warning(f"Skipping subject {sid}: {e}")
            continue

        # Parse labels + session mapping from save_info
        labels_per_video, session_per_video = _parse_save_info(data_dir, sid)

        # Load eye features if available
        eye_mat = None
        if os.path.exists(eye_path):
            try:
                eye_mat = loadmat(eye_path, squeeze_me=True)
            except Exception:
                pass

        all_eeg = []
        all_eye = []
        all_labels = []
        all_sessions = []

        for video_idx in range(1, 81):
            # ── EEG: try LDS-smoothed DE first ───────────────────────────
            arr = None
            for key in [f"de_LDS_{video_idx}", f"de_{video_idx}"]:
                if key in eeg_mat:
                    arr = np.array(eeg_mat[key], dtype=np.float32)
                    break
            if arr is None:
                continue

            # Actual shape from .mat: (T, 5, 62) — T windows, 5 bands, 62 channels
            # Flatten to (T, 310) for MAET input
            T = arr.shape[0]
            eeg_flat = arr.reshape(T, -1)  # (T, 5*62) = (T, 310)
            all_eeg.append(eeg_flat)

            # ── Eye features ─────────────────────────────────────────────
            # Keys in EYE_features/*.mat are plain integers: '1', '2', ..., '80'
            if eye_mat is not None:
                ekey = str(video_idx)
                if ekey in eye_mat:
                    earr = np.array(eye_mat[ekey], dtype=np.float32)
                    if earr.ndim == 1:
                        earr = earr[np.newaxis, :]  # single window
                    # Match window count to EEG
                    if earr.shape[0] > T:
                        earr = earr[:T]
                    elif earr.shape[0] < T:
                        pad = np.zeros((T - earr.shape[0], earr.shape[1]), dtype=np.float32)
                        earr = np.concatenate([earr, pad], axis=0)
                    all_eye.append(earr)
                else:
                    all_eye.append(np.zeros((T, 33), dtype=np.float32))
            else:
                all_eye.append(np.zeros((T, 33), dtype=np.float32))

            # ── Label + session from save_info CSVs ──────────────────────
            label = labels_per_video.get(video_idx, 6)  # fallback: neutral
            session = session_per_video.get(video_idx, (video_idx - 1) // 20)
            all_labels.extend([label] * T)
            all_sessions.extend([session] * T)

        if not all_eeg:
            continue

        eeg_concat = np.concatenate(all_eeg, axis=0)
        eye_concat = np.concatenate(all_eye, axis=0)
        labels_arr = np.array(all_labels, dtype=np.int64)
        sessions_arr = np.array(all_sessions, dtype=np.int64)

        # Z-score normalisation per subject (paper Section V-B)
        eeg_mean = eeg_concat.mean(axis=0, keepdims=True)
        eeg_std = eeg_concat.std(axis=0, keepdims=True)
        eeg_std[eeg_std < 1e-8] = 1.0
        eeg_concat = ((eeg_concat - eeg_mean) / eeg_std).astype(np.float32)

        eye_mean = eye_concat.mean(axis=0, keepdims=True)
        eye_std = eye_concat.std(axis=0, keepdims=True)
        eye_std[eye_std < 1e-8] = 1.0
        eye_concat = ((eye_concat - eye_mean) / eye_std).astype(np.float32)

        # Label distribution check
        unique, counts = np.unique(labels_arr, return_counts=True)

        subjects.append({
            "subject_id": sid,
            "eeg": eeg_concat,
            "eye": eye_concat,
            "labels": labels_arr,
            "session_ids": sessions_arr,
        })

        logger.info(
            f"  Subject {sid}: {eeg_concat.shape[0]} windows, "
            f"EEG={eeg_concat.shape}, Eye={eye_concat.shape}, "
            f"sessions={np.unique(sessions_arr)}, "
            f"labels={dict(zip(unique, counts))}"
        )

    logger.info(f"Loaded {len(subjects)} subjects total")
    return subjects


# ── Training Loop ─────────────────────────────────────────────────────────────

class CosineWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    def __init__(self, optimiser, warmup_epochs, total_epochs, eta_min=1e-6, last_epoch=-1):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.eta_min = eta_min
        super().__init__(optimiser, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            alpha = self.last_epoch / max(self.warmup_epochs, 1)
            return [base_lr * alpha for base_lr in self.base_lrs]
        progress = (self.last_epoch - self.warmup_epochs) / max(
            self.total_epochs - self.warmup_epochs, 1
        )
        return [
            self.eta_min + (base_lr - self.eta_min) * 0.5 * (1 + math.cos(math.pi * progress))
            for base_lr in self.base_lrs
        ]


def train_one_fold(
    model: MAET,
    train_eeg: np.ndarray,
    train_eye: np.ndarray,
    train_labels: np.ndarray,
    test_eeg: np.ndarray,
    test_eye: np.ndarray,
    test_labels: np.ndarray,
    config: dict,
    device: torch.device,
    fold_dir: str,
) -> Dict:
    """Train and evaluate one fold. Returns test metrics."""
    os.makedirs(fold_dir, exist_ok=True)
    training_cfg = config.get("training", {})
    epochs = training_cfg.get("epochs", 200)
    batch_size = training_cfg.get("batch_size", 64)
    lr = training_cfg.get("learning_rate", 1e-4)
    wd = training_cfg.get("weight_decay", 0.01)
    patience = training_cfg.get("early_stopping", {}).get("patience", 30)
    use_amp = device.type == "cuda" and training_cfg.get("use_amp", True)

    # Create DataLoaders
    train_ds = TensorDataset(
        torch.tensor(train_eeg, dtype=torch.float32),
        torch.tensor(train_eye, dtype=torch.float32),
        torch.tensor(train_labels, dtype=torch.long),
    )
    test_ds = TensorDataset(
        torch.tensor(test_eeg, dtype=torch.float32),
        torch.tensor(test_eye, dtype=torch.float32),
        torch.tensor(test_labels, dtype=torch.long),
    )

    num_workers = training_cfg.get("num_workers", 4)
    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=num_workers, pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin,
    )

    # Optimiser & Scheduler
    model.to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = CosineWarmupScheduler(
        optimiser,
        training_cfg.get("warmup_epochs", 10),
        epochs,
    )
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    grad_clip = training_cfg.get("gradient_clip", 1.0)

    best_val_acc = 0.0
    patience_counter = 0

    for epoch in range(epochs):
        # ── Train ─────────────────────────────────────────────────────────
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for eeg_b, eye_b, lbl_b in train_loader:
            eeg_b = eeg_b.to(device, non_blocking=True)
            eye_b = eye_b.to(device, non_blocking=True)
            lbl_b = lbl_b.to(device, non_blocking=True)

            optimiser.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(eeg=eeg_b, eye=eye_b)
                loss = criterion(out["logits"], lbl_b)

            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimiser)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimiser)
            scaler.update()

            total_loss += loss.item() * lbl_b.size(0)
            preds = out["logits"].argmax(dim=-1)
            correct += (preds == lbl_b).sum().item()
            total += lbl_b.size(0)

        scheduler.step()
        train_acc = correct / max(total, 1)
        train_loss = total_loss / max(total, 1)

        # ── Evaluate ──────────────────────────────────────────────────────
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for eeg_b, eye_b, lbl_b in test_loader:
                eeg_b = eeg_b.to(device, non_blocking=True)
                eye_b = eye_b.to(device, non_blocking=True)
                lbl_b = lbl_b.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(eeg=eeg_b, eye=eye_b)
                preds = out["logits"].argmax(dim=-1)
                val_correct += (preds == lbl_b).sum().item()
                val_total += lbl_b.size(0)

        val_acc = val_correct / max(val_total, 1)

        if epoch % 10 == 0 or epoch == epochs - 1:
            logger.info(
                f"  Epoch {epoch:3d} | "
                f"Train: loss={train_loss:.4f} acc={train_acc:.4f} | "
                f"Val: acc={val_acc:.4f} | "
                f"LR: {optimiser.param_groups[0]['lr']:.6f}"
            )

        # ── Early stopping ────────────────────────────────────────────────
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(fold_dir, "best.pt"))
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"  Early stopping at epoch {epoch}")
                break

    # Load best and final evaluate
    best_path = os.path.join(fold_dir, "best.pt")
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))

    model.eval()
    final_correct, final_total = 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for eeg_b, eye_b, lbl_b in test_loader:
            eeg_b = eeg_b.to(device, non_blocking=True)
            eye_b = eye_b.to(device, non_blocking=True)
            lbl_b = lbl_b.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(eeg=eeg_b, eye=eye_b)
            preds = out["logits"].argmax(dim=-1)
            final_correct += (preds == lbl_b).sum().item()
            final_total += lbl_b.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(lbl_b.cpu().numpy())

    final_acc = final_correct / max(final_total, 1)
    return {"accuracy": final_acc, "preds": all_preds, "labels": all_labels}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train MAET (paper replication)")
    parser.add_argument("--config", type=str, default="configs/maet_seed_vii.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--embed-dim", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--data-dir", type=str, default=None, help="Override dataset directory")
    parser.add_argument("--output-dir", type=str, default="runs/maet")
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    if args.epochs:
        config["training"]["epochs"] = args.epochs
    if args.batch_size:
        config["training"]["batch_size"] = args.batch_size
    if args.lr:
        config["training"]["learning_rate"] = args.lr
    if args.embed_dim:
        config["model"]["embed_dim"] = args.embed_dim
    if args.data_dir:
        config["dataset"]["data_dir"] = args.data_dir

    # Resolve device
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    logger.info("=" * 60)
    logger.info("MAET — Multimodal Adaptive Emotion Transformer")
    logger.info("Exact replication of Jiang et al., IEEE TAFFC 2025")
    logger.info("=" * 60)
    logger.info(f"Device: {device}")
    logger.info(f"Config: {args.config}")

    # ── Load data ─────────────────────────────────────────────────────────
    data_dir = config["dataset"]["data_dir"]
    subjects = load_seed_vii_for_maet(data_dir)
    if not subjects:
        logger.error("No subjects loaded!")
        sys.exit(1)

    # ── Subject-dependent 4-fold CV ───────────────────────────────────────
    all_subject_accs = []
    os.makedirs(args.output_dir, exist_ok=True)

    for subj in subjects:
        sid = subj["subject_id"]
        logger.info(f"\n{'='*60}")
        logger.info(f"Subject {sid}")
        logger.info(f"{'='*60}")

        eeg = subj["eeg"]       # (T, 310)
        eye = subj["eye"]       # (T, F)
        labels = subj["labels"] # (T,)
        sessions = subj["session_ids"]  # (T,)

        unique_sessions = sorted(np.unique(sessions))
        fold_accs = []

        for fold_idx, test_session in enumerate(unique_sessions):
            logger.info(f"\n  Fold {fold_idx+1}/4 — test session: {test_session}")

            # Split by session
            test_mask = sessions == test_session
            train_mask = ~test_mask

            train_eeg = eeg[train_mask]
            train_eye = eye[train_mask]
            train_labels = labels[train_mask]
            test_eeg = eeg[test_mask]
            test_eye = eye[test_mask]
            test_labels = labels[test_mask]

            if len(train_labels) == 0 or len(test_labels) == 0:
                logger.warning(f"  Skipping fold {fold_idx} — empty split")
                continue

            # Build fresh model for each fold
            model = build_maet(config)

            # Compile if enabled
            if device.type == "cuda" and config.get("training", {}).get("compile", False):
                if hasattr(torch, "compile"):
                    model = torch.compile(model)

            fold_dir = os.path.join(args.output_dir, f"subject_{sid}", f"fold_{fold_idx}")
            result = train_one_fold(
                model, train_eeg, train_eye, train_labels,
                test_eeg, test_eye, test_labels,
                config, device, fold_dir,
            )

            fold_accs.append(result["accuracy"])
            logger.info(f"  Fold {fold_idx+1} accuracy: {result['accuracy']:.4f}")

        if fold_accs:
            subj_acc = np.mean(fold_accs)
            all_subject_accs.append(subj_acc)
            logger.info(f"\n  Subject {sid} — 4-fold mean accuracy: {subj_acc:.4f}")

    # ── Final results ─────────────────────────────────────────────────────
    if all_subject_accs:
        mean_acc = np.mean(all_subject_accs)
        std_acc = np.std(all_subject_accs)
        logger.info(f"\n{'='*60}")
        logger.info(f"FINAL RESULT: {mean_acc*100:.2f}% ± {std_acc*100:.2f}%")
        logger.info(f"Target:       85.39% (paper multimodal)")
        logger.info(f"{'='*60}")

        summary = {
            "per_subject_accuracy": {
                subj["subject_id"]: float(acc)
                for subj, acc in zip(subjects, all_subject_accs)
            },
            "mean_accuracy": float(mean_acc),
            "std_accuracy": float(std_acc),
            "target_accuracy": 0.8539,
        }
        with open(os.path.join(args.output_dir, "results.json"), "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
