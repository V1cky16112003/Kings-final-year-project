#!/usr/bin/env python3
"""
train_maet.py — MAET Training (Paper Replication, multimodal EEG+Eye)
====================================================================
Subject-dependent 4-fold cross-validation on SEED-VII, following the
protocol described in Jiang et al., IEEE TAFFC 2025:

    §III-C: "Eighty video clips acquired from four sessions in total were
             divided into four folds. Each fold contained five clips from
             each session, and all the emotional videos were equal in number."
    §V-B:   "we merge the data acquired from one subject during all four
             sessions ... and then partition the data into four folds."

==> This is NOT leave-one-session-out. All four sessions are merged, then
    cut into four clip-level folds where every fold holds 5 clips from each
    of the four sessions. Folds split at CLIP granularity, so all windows of
    a given clip stay together (no within-clip leakage).

Reported number = mean over 4 test folds per subject, then mean ± std
across the 20 subjects.

Target (paper, Table IV, multimodal EEG+Eye, subject-dependent): 71.28%.

Usage:
    python train_maet.py --config configs/maet_seed_vii.yaml
    python train_maet.py --config configs/maet_seed_vii.yaml --epochs 200 --lr 1e-4
"""

import argparse
import json
import logging
import math
import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.maet import MAET, build_maet

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

NUM_TRIALS_PER_SESSION = 20
NUM_FOLDS = 4
CLIPS_PER_FOLD_PER_SESSION = NUM_TRIALS_PER_SESSION // NUM_FOLDS  # = 5


def clip_to_fold(video_idx_1based: int) -> int:
    """Map a 1-based global clip index (1..80) to its fold (0..3).

    Clips 1..20 = session 0, 21..40 = session 1, etc. Within each session the
    trial index is 0..19, and the fold is trial // 5. This gives each fold
    exactly 5 clips from every session (paper §III-C, Fig. 1).
    """
    trial_within_session = (video_idx_1based - 1) % NUM_TRIALS_PER_SESSION
    return trial_within_session // CLIPS_PER_FOLD_PER_SESSION


# ── Data Loading ──────────────────────────────────────────────────────────────

def load_seed_vii_for_maet(data_dir: str, intensity_thresh=None,
                           keep_neutral=True) -> List[Dict]:
    """
    Load SEED-VII pre-extracted features. Returns RAW (un-normalised) features;
    z-scoring happens per fold on training windows only (no leakage).

    Dataset structure:
      - EEG_features/{sid}.mat: keys 'de_LDS_{1..80}' shape (T, 5, 62) -> (T, 310)
      - EYE_features/{sid}.mat: keys '{1..80}' shape (T, 33)
      - save_info/{sid}_{date}_{session}_save_info.csv: emotion label in path

    Returns per-subject dicts:
      {
        "subject_id": str,
        "eeg":       ndarray (T_total, 310)  raw,
        "eye":       ndarray (T_total, 33)   raw,
        "labels":    ndarray (T_total,)      0..6,
        "fold_ids":  ndarray (T_total,)      0..3,  (clip-level, mixes sessions)
        "video_ids": ndarray (T_total,)      1..80, (clip identity, for val splits)
      }
    """
    import csv
    from scipy.io import loadmat

    eeg_dir = os.path.join(data_dir, "EEG_features")
    eye_dir = os.path.join(data_dir, "EYE_features")
    save_dir = os.path.join(data_dir, "save_info")
    cont_dir = os.path.join(data_dir, "continuous_labels")

    if not os.path.isdir(eeg_dir):
        logger.error(f"EEG_features not found at {eeg_dir}")
        sys.exit(1)

    EMOTION_MAP = {
        "happy": 0, "sad": 1, "fear": 2, "disgust": 3,
        "surprise": 4, "anger": 5, "neutral": 6,
    }

    def _parse_labels(subject_id: str) -> Dict[int, int]:
        """Return {video_global_idx (1-based): emotion label} from save_info CSVs."""
        save_files = sorted(
            f for f in os.listdir(save_dir)
            if f.startswith(f"{subject_id}_") and f.endswith("_save_info.csv")
        )
        labels_per_video: Dict[int, int] = {}
        for sf in save_files:
            session_idx = int(sf.replace("_save_info.csv", "").split("_")[-1]) - 1
            with open(os.path.join(save_dir, sf), encoding="utf-8-sig") as fh:
                for row_idx, row in enumerate(csv.reader(fh)):
                    video_global = session_idx * NUM_TRIALS_PER_SESSION + row_idx + 1
                    label = 6  # default neutral
                    if len(row) >= 2:
                        path = row[1].replace("\\", "/").lower()
                        for emo_name, emo_id in EMOTION_MAP.items():
                            if f"/{emo_name}/" in path:
                                label = emo_id
                                break
                    labels_per_video[video_global] = label
        return labels_per_video

    subjects = []
    mat_files = sorted(
        (f for f in os.listdir(eeg_dir) if f.endswith(".mat")),
        key=lambda x: int(os.path.splitext(x)[0]),
    )

    for mat_file in mat_files:
        sid = os.path.splitext(mat_file)[0]
        try:
            eeg_mat = loadmat(os.path.join(eeg_dir, mat_file), squeeze_me=True)
        except Exception as e:
            logger.warning(f"Skipping subject {sid}: {e}")
            continue

        labels_per_video = _parse_labels(sid)

        # Continuous intensity labels (paper §V-F): per-clip 0..100% per window.
        # Used to keep only "high-induced" windows (> intensity_thresh).
        cont_mat = None
        if intensity_thresh is not None:
            cont_path = os.path.join(cont_dir, mat_file)
            if os.path.exists(cont_path):
                try:
                    cont_mat = loadmat(cont_path, squeeze_me=True)
                except Exception:
                    logger.warning(f"Could not load continuous_labels for {sid}")

        eye_path = os.path.join(eye_dir, mat_file)
        eye_mat = None
        if os.path.exists(eye_path):
            try:
                eye_mat = loadmat(eye_path, squeeze_me=True)
            except Exception:
                pass

        all_eeg, all_eye, all_labels, all_folds, all_videos = [], [], [], [], []

        for video_idx in range(1, 81):
            arr = None
            for key in (f"de_LDS_{video_idx}", f"de_{video_idx}"):
                if key in eeg_mat:
                    arr = np.array(eeg_mat[key], dtype=np.float32)
                    break
            if arr is None:
                continue

            T = arr.shape[0]
            eeg_clip = arr.reshape(T, -1)  # (T, 5*62) = (T, 310)

            if eye_mat is not None and str(video_idx) in eye_mat:
                earr = np.array(eye_mat[str(video_idx)], dtype=np.float32)
                if earr.ndim == 1:
                    earr = earr[np.newaxis, :]
                if earr.shape[0] > T:
                    earr = earr[:T]
                elif earr.shape[0] < T:
                    pad = np.zeros((T - earr.shape[0], earr.shape[1]), dtype=np.float32)
                    earr = np.concatenate([earr, pad], axis=0)
                eye_clip = earr
            else:
                eye_clip = np.zeros((T, 33), dtype=np.float32)

            vid_label = labels_per_video.get(video_idx, 6)

            # Per-window intensity mask: keep windows where the continuous label
            # exceeds the threshold (high emotional evocation). Neutral clips have
            # no meaningful induction, so optionally keep all their windows.
            keep = np.ones(T, dtype=bool)
            if intensity_thresh is not None and cont_mat is not None and str(video_idx) in cont_mat:
                cont = np.atleast_1d(np.array(cont_mat[str(video_idx)], dtype=np.float32))
                if cont.shape[0] >= T:
                    cont = cont[:T]
                else:
                    cont = np.concatenate([cont, np.zeros(T - cont.shape[0], dtype=np.float32)])
                if keep_neutral and vid_label == 6:
                    keep = np.ones(T, dtype=bool)
                else:
                    keep = cont > intensity_thresh
            if keep.sum() == 0:
                continue  # nothing survives the filter for this clip

            all_eeg.append(eeg_clip[keep])
            all_eye.append(eye_clip[keep])
            n_keep = int(keep.sum())
            all_labels.extend([vid_label] * n_keep)
            all_folds.extend([clip_to_fold(video_idx)] * n_keep)
            all_videos.extend([video_idx] * n_keep)

        if not all_eeg:
            continue

        eeg_concat = np.concatenate(all_eeg, axis=0).astype(np.float32)
        eye_concat = np.concatenate(all_eye, axis=0).astype(np.float32)
        labels_arr = np.array(all_labels, dtype=np.int64)
        folds_arr = np.array(all_folds, dtype=np.int64)
        videos_arr = np.array(all_videos, dtype=np.int64)

        subjects.append({
            "subject_id": sid,
            "eeg": eeg_concat,
            "eye": eye_concat,
            "labels": labels_arr,
            "fold_ids": folds_arr,
            "video_ids": videos_arr,
        })

        unique, counts = np.unique(labels_arr, return_counts=True)
        fold_sizes = {int(f): int((folds_arr == f).sum()) for f in range(NUM_FOLDS)}
        logger.info(
            f"  Subject {sid}: {eeg_concat.shape[0]} windows, "
            f"EEG={eeg_concat.shape}, Eye={eye_concat.shape}, "
            f"fold_sizes={fold_sizes}, labels={dict(zip(unique.tolist(), counts.tolist()))}"
        )

    logger.info(f"Loaded {len(subjects)} subjects total")
    return subjects


def zscore_fit(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-feature mean/std for z-scoring (train-only)."""
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def clip_level_val_split(
    video_ids: np.ndarray, labels: np.ndarray, val_frac: float, seed: int
) -> np.ndarray:
    """Carve a validation mask from training windows at CLIP granularity,
    stratified by emotion. All windows of a clip go entirely to train or val,
    so there is no within-clip leakage. Returns a boolean val mask over windows.
    """
    rng = np.random.RandomState(seed)
    val_mask = np.zeros(len(video_ids), dtype=bool)
    # One emotion label per clip; pick val clips per emotion to keep balance.
    clip_label = {int(v): int(labels[video_ids == v][0]) for v in np.unique(video_ids)}
    clips = np.array(sorted(clip_label.keys()))
    clip_emotions = np.array([clip_label[c] for c in clips])
    for emo in np.unique(clip_emotions):
        emo_clips = clips[clip_emotions == emo]
        n_val = max(1, int(round(len(emo_clips) * val_frac)))
        n_val = min(n_val, len(emo_clips) - 1)  # keep >=1 clip in train
        val_clips = rng.choice(emo_clips, size=n_val, replace=False)
        for c in val_clips:
            val_mask |= video_ids == c
    return val_mask


# ── Scheduler ─────────────────────────────────────────────────────────────────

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


# ── Training ──────────────────────────────────────────────────────────────────

def _forward_modality(model, eeg_b, eye_b, modality):
    """Call MAET with only the active modality (paper §V-B unimodal experiments).

    'eeg'  -> EEG-only  : model(eeg=x, eye=None)  uses head_eeg (token mean-pool)
    'eye'  -> Eye-only  : model(eeg=None, eye=x)  uses head_eye (token mean-pool)
    'both' -> multimodal: model(eeg=x, eye=x)     uses attention fusion + head
    """
    if modality == "eeg":
        return model(eeg=eeg_b, eye=None)
    if modality == "eye":
        return model(eeg=None, eye=eye_b)
    return model(eeg=eeg_b, eye=eye_b)


def evaluate_loader(model, loader, device, use_amp, modality="both"):
    """Run inference on a DataLoader and return accuracy, preds, labels."""
    model.eval()
    correct, total = 0, 0
    all_preds, all_lbls = [], []
    with torch.no_grad():
        for eeg_b, eye_b, lbl_b in loader:
            eeg_b = eeg_b.to(device, non_blocking=True)
            eye_b  = eye_b.to(device, non_blocking=True)
            lbl_b  = lbl_b.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = _forward_modality(model, eeg_b, eye_b, modality)
            preds = out["logits"].argmax(-1)
            correct += (preds == lbl_b).sum().item()
            total   += lbl_b.size(0)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_lbls.extend(lbl_b.cpu().numpy().tolist())
    return correct / max(total, 1), all_preds, all_lbls


def train_one_fold(
    model: MAET,
    train_eeg, train_eye, train_labels,
    test_eeg,  test_eye,  test_labels,
    config: dict,
    device: torch.device,
    val_eeg=None, val_eye=None, val_labels=None,
    modality="both",
) -> Dict:
    """Train MAET for one CV fold.

    If val_* arrays are provided, checkpoints the model whenever val accuracy
    improves (patience-based early stopping on the VAL set). The test fold is
    NEVER used for checkpoint selection — only for final reporting.
    """
    import tempfile, os as _os
    training_cfg = config.get("training", {})
    epochs     = training_cfg.get("epochs", 200)
    batch_size = training_cfg.get("batch_size", 64)
    lr         = training_cfg.get("learning_rate", 1e-4)
    wd         = training_cfg.get("weight_decay", 0.01)
    patience   = training_cfg.get("patience", 30)
    use_amp    = device.type == "cuda" and training_cfg.get("use_amp", True)
    grad_clip  = training_cfg.get("gradient_clip", 1.0)
    num_workers = training_cfg.get("num_workers", 2)
    pin = device.type == "cuda"

    has_val = val_eeg is not None

    def make_loader(eeg, eye, labels, shuffle):
        ds = TensorDataset(
            torch.tensor(eeg,    dtype=torch.float32),
            torch.tensor(eye,    dtype=torch.float32),
            torch.tensor(labels, dtype=torch.long),
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          drop_last=shuffle, num_workers=num_workers, pin_memory=pin)

    train_loader = make_loader(train_eeg, train_eye, train_labels, shuffle=True)
    test_loader  = make_loader(test_eeg,  test_eye,  test_labels,  shuffle=False)
    val_loader   = make_loader(val_eeg, val_eye, val_labels, shuffle=False) if has_val else None

    model.to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = CosineWarmupScheduler(
        optimiser, training_cfg.get("warmup_epochs", 10), epochs
    )
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_acc = -1.0
    patience_ctr = 0
    ckpt = tempfile.NamedTemporaryFile(suffix=".pt", delete=False)
    ckpt.close()

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for eeg_b, eye_b, lbl_b in train_loader:
            eeg_b = eeg_b.to(device, non_blocking=True)
            eye_b = eye_b.to(device, non_blocking=True)
            lbl_b = lbl_b.to(device, non_blocking=True)
            optimiser.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out  = _forward_modality(model, eeg_b, eye_b, modality)
                loss = criterion(out["logits"], lbl_b)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimiser)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimiser)
            scaler.update()
            total_loss += loss.item() * lbl_b.size(0)
            correct    += (out["logits"].argmax(-1) == lbl_b).sum().item()
            total      += lbl_b.size(0)
        scheduler.step()

        if has_val:
            val_acc, _, _ = evaluate_loader(model, val_loader, device, use_amp, modality)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_ctr = 0
                torch.save(model.state_dict(), ckpt.name)
            else:
                patience_ctr += 1

            if epoch % 20 == 0 or epoch == epochs - 1:
                logger.info(
                    f"    Epoch {epoch:3d} | train loss={total_loss/max(total,1):.4f} "
                    f"acc={correct/max(total,1):.4f} | val_acc={val_acc:.4f} "
                    f"(best={best_val_acc:.4f}) | lr={optimiser.param_groups[0]['lr']:.2e}"
                )
            if patience_ctr >= patience:
                logger.info(f"    Early stopping at epoch {epoch} (best val={best_val_acc:.4f})")
                break
        else:
            if epoch % 20 == 0 or epoch == epochs - 1:
                logger.info(
                    f"    Epoch {epoch:3d} | train loss={total_loss/max(total,1):.4f} "
                    f"acc={correct/max(total,1):.4f} | lr={optimiser.param_groups[0]['lr']:.2e}"
                )

    # Load best checkpoint if val was used; otherwise use final model
    if has_val and _os.path.exists(ckpt.name):
        model.load_state_dict(torch.load(ckpt.name, map_location=device, weights_only=True))
        _os.unlink(ckpt.name)

    acc, preds, lbls = evaluate_loader(model, test_loader, device, use_amp, modality)
    return {"accuracy": acc, "preds": preds, "labels": lbls,
            "best_val_acc": (best_val_acc if has_val else None)}


def fit_apply_zscore(train_eeg, train_eye, eval_eeg, eval_eye):
    """Z-score EEG+Eye: fit on train windows only, apply to train and eval."""
    eeg_mean, eeg_std = zscore_fit(train_eeg)
    eye_mean, eye_std = zscore_fit(train_eye)
    return (
        (train_eeg - eeg_mean) / eeg_std,
        (train_eye - eye_mean) / eye_std,
        (eval_eeg - eeg_mean) / eeg_std,
        (eval_eye - eye_mean) / eye_std,
    )


# ── Evaluation (4-fold test) ────────────────────────────────────────────────

def run_evaluation(subjects, config, device, output_dir, val_frac=0.2, seed=42,
                   norm_mode="global_subject", use_val=True, modality="both"):
    """Standard subject-dependent 4-fold CV with val-based early stopping.

    For each (subject, fold):
      - Split into 3 train folds + 1 test fold
      - Carve a clip-level validation split from the train folds (val_frac of clips)
      - Z-score normalisation, scope set by `norm_mode`:
          * "global_subject" (PAPER, §V-D / Fig.5): fit mean/std once over ALL of a
            subject's windows; apply the same transform to every fold. This is the
            standard transductive normalisation used throughout the SEED series and
            is what produces the paper's reported numbers.
          * "per_fold": fit on inner-train windows only, apply to val/test. Stricter,
            but introduces an inter-fold distribution shift that depresses accuracy.
      - Train with early stopping on val accuracy
      - Report accuracy of the best-val checkpoint on the test fold
    """
    os.makedirs(output_dir, exist_ok=True)
    all_subject_accs, per_subject = [], {}
    all_preds_global: List[int] = []   # aggregated across all subjects/folds
    all_labels_global: List[int] = []
    logger.info(f"Normalisation mode: {norm_mode} | modality: {modality}")

    for subj in subjects:
        sid = subj["subject_id"]
        eeg, eye, labels = subj["eeg"], subj["eye"], subj["labels"]
        folds, videos = subj["fold_ids"], subj["video_ids"]
        logger.info(f"\n{'='*64}\nSubject {sid}\n{'='*64}")

        # PAPER normalisation: z-score per subject over ALL windows, once.
        if norm_mode == "global_subject":
            g_eeg_mean, g_eeg_std = zscore_fit(eeg)
            g_eye_mean, g_eye_std = zscore_fit(eye)
            eeg = (eeg - g_eeg_mean) / g_eeg_std
            eye = (eye - g_eye_mean) / g_eye_std

        fold_accs = []
        subj_preds: List[int] = []
        subj_labels: List[int] = []
        for fold_idx in range(NUM_FOLDS):
            test_mask  = folds == fold_idx
            train_mask = ~test_mask
            if test_mask.sum() == 0 or train_mask.sum() == 0:
                logger.warning(f"  Fold {fold_idx}: empty split, skipping")
                continue

            # Carve clip-level val split from the 3 training folds (unless --no-val,
            # which trains on ALL train clips and reports the final model — the
            # protocol the paper describes, with no validation hold-out).
            if use_val:
                val_within = clip_level_val_split(
                    videos[train_mask], labels[train_mask], val_frac, seed + fold_idx
                )
                inner_train = train_mask.copy()
                inner_train[np.where(train_mask)[0][val_within]] = False
                val_mask_global = np.zeros(len(folds), dtype=bool)
                val_mask_global[np.where(train_mask)[0][val_within]] = True
            else:
                inner_train = train_mask.copy()
                val_mask_global = np.zeros(len(folds), dtype=bool)

            # Z-score. In global_subject mode the arrays are already normalised
            # (once, per subject) above, so the per-fold transform is the identity.
            if norm_mode == "global_subject":
                def zs_eeg(x): return x
                def zs_eye(x): return x
            else:
                eeg_mean, eeg_std = zscore_fit(eeg[inner_train])
                eye_mean, eye_std = zscore_fit(eye[inner_train])
                def zs_eeg(x): return (x - eeg_mean) / eeg_std
                def zs_eye(x): return (x - eye_mean) / eye_std

            logger.info(
                f"\n  Fold {fold_idx+1}/{NUM_FOLDS} — "
                f"inner_train={int(inner_train.sum())} "
                f"val={int(val_mask_global.sum())} "
                f"test={int(test_mask.sum())} windows"
            )
            model = build_maet(config)
            val_kwargs = {}
            if use_val:
                val_kwargs = dict(
                    val_eeg=zs_eeg(eeg[val_mask_global]),
                    val_eye=zs_eye(eye[val_mask_global]),
                    val_labels=labels[val_mask_global],
                )
            result = train_one_fold(
                model,
                zs_eeg(eeg[inner_train]), zs_eye(eye[inner_train]), labels[inner_train],
                zs_eeg(eeg[test_mask]),   zs_eye(eye[test_mask]),   labels[test_mask],
                config, device,
                modality=modality,
                **val_kwargs,
            )
            fold_accs.append(result["accuracy"])
            subj_preds.extend(result["preds"])
            subj_labels.extend(result["labels"])
            logger.info(f"  Fold {fold_idx+1} accuracy: {result['accuracy']:.4f}")

        if fold_accs:
            subj_acc = float(np.mean(fold_accs))
            all_subject_accs.append(subj_acc)
            per_subject[sid] = subj_acc
            all_preds_global.extend(subj_preds)
            all_labels_global.extend(subj_labels)
            logger.info(f"\n  Subject {sid} — 4-fold mean accuracy: {subj_acc:.4f}")

    # Paper subject-dependent targets (Jiang et al. TAFFC 2025):
    #   multimodal 71.28% (Table IV) · EEG-only total band 58.11% · Eye-only 50.31%
    PAPER_TARGET = {"both": 0.7128, "eeg": 0.5811, "eye": 0.5031}
    target = PAPER_TARGET.get(modality, 0.7128)
    target_label = {"both": "Table IV multimodal", "eeg": "EEG-only total band",
                    "eye": "Eye-only"}.get(modality, "Table IV multimodal")

    if all_subject_accs:
        mean_acc = float(np.mean(all_subject_accs))
        std_acc = float(np.std(all_subject_accs))
        logger.info(f"\n{'='*64}")
        logger.info(f"FINAL [{modality}]: {mean_acc*100:.2f}% ± {std_acc*100:.2f}%  "
                    f"(n={len(all_subject_accs)} subjects)")
        logger.info(f"Target (paper {target_label}): {target*100:.2f}%")
        logger.info(f"{'='*64}")
        with open(os.path.join(output_dir, "results.json"), "w") as f:
            json.dump({
                "modality": modality,
                "per_subject_accuracy": per_subject,
                "mean_accuracy": mean_acc,
                "std_accuracy": std_acc,
                "target_accuracy": target,
                "config": config,
            }, f, indent=2)
        with open(os.path.join(output_dir, "predictions.json"), "w") as f:
            json.dump({
                "y_true": all_labels_global,
                "y_pred": all_preds_global,
                "emotion_labels": ["happy", "sad", "fear", "disgust", "surprise", "anger", "neutral"],
                "num_subjects": len(all_subject_accs),
            }, f)


# ── Hyperparameter tuning (validation split, never touches test) ─────────────

def run_tuning(subjects, config, device, output_dir, val_frac, seed):
    """Grid-search the paper's HP grid using a clip-level validation split carved
    from the TRAINING folds only. The test fold is never used here. Picks one
    global winner by mean validation accuracy across all (subject, fold) pairs.
    """
    os.makedirs(output_dir, exist_ok=True)
    tune_cfg = config.get("tuning", {})
    lr_grid = tune_cfg.get("lr_grid", [3e-5, 1e-4, 3e-4])
    wd_grid = tune_cfg.get("wd_grid", [1e-4, 1e-2, 1e-1])
    dim_grid = tune_cfg.get("embed_dim_grid", [32, 64])  # paper §V-A: d_e tuned within {32, 64}
    combos = [(lr, wd, dim) for dim in dim_grid for lr in lr_grid for wd in wd_grid]

    logger.info(f"\n{'='*64}")
    logger.info(f"TUNING — {len(combos)} HP combos, val_frac={val_frac}, "
                f"subjects={[s['subject_id'] for s in subjects]}")
    logger.info(f"  grid: lr={lr_grid} wd={wd_grid} embed_dim={dim_grid}")
    logger.info(f"{'='*64}")

    # combo_key -> list of validation accuracies (one per subject/fold)
    combo_scores: Dict[Tuple, List[float]] = {c: [] for c in combos}

    for subj in subjects:
        sid = subj["subject_id"]
        eeg, eye, labels = subj["eeg"], subj["eye"], subj["labels"]
        folds, videos = subj["fold_ids"], subj["video_ids"]

        for fold_idx in range(NUM_FOLDS):
            train_mask = folds != fold_idx       # the 3 training folds only
            if train_mask.sum() == 0:
                continue
            # Carve a clip-level validation split from the training windows.
            val_within = clip_level_val_split(
                videos[train_mask], labels[train_mask], val_frac, seed + fold_idx
            )
            tr_eeg_raw = eeg[train_mask][~val_within]
            tr_eye_raw = eye[train_mask][~val_within]
            tr_lbl = labels[train_mask][~val_within]
            va_eeg_raw = eeg[train_mask][val_within]
            va_eye_raw = eye[train_mask][val_within]
            va_lbl = labels[train_mask][val_within]

            tr_eeg, tr_eye, va_eeg, va_eye = fit_apply_zscore(
                tr_eeg_raw, tr_eye_raw, va_eeg_raw, va_eye_raw
            )

            for (lr, wd, dim) in combos:
                cfg = json.loads(json.dumps(config))  # deep copy
                cfg["training"]["learning_rate"] = lr
                cfg["training"]["weight_decay"] = wd
                cfg["model"]["embed_dim"] = dim
                model = build_maet(cfg)
                res = train_one_fold(
                    model, tr_eeg, tr_eye, tr_lbl,
                    va_eeg, va_eye, va_lbl, cfg, device,
                )
                combo_scores[(lr, wd, dim)].append(res["accuracy"])
            logger.info(f"  Subject {sid} fold {fold_idx+1}: evaluated {len(combos)} combos "
                        f"(train={int((~val_within).sum())} val={int(val_within.sum())})")

    # Rank combos by mean validation accuracy
    ranked = sorted(
        ((np.mean(v), np.std(v), k) for k, v in combo_scores.items() if v),
        key=lambda x: x[0], reverse=True,
    )
    logger.info(f"\n{'='*64}\nTUNING RESULTS (ranked by mean val acc)\n{'='*64}")
    for mean_v, std_v, (lr, wd, dim) in ranked:
        logger.info(f"  lr={lr:<7} wd={wd:<7} embed_dim={dim:<3} | "
                    f"val_acc={mean_v*100:.2f}% ± {std_v*100:.2f}%")

    best_mean, best_std, (blr, bwd, bdim) = ranked[0]
    logger.info(f"\nBEST: lr={blr} wd={bwd} embed_dim={bdim} "
                f"(val_acc={best_mean*100:.2f}%)")
    logger.info("Run the FULL 4-fold test evaluation with:")
    logger.info(f"  python train_maet.py --config {config.get('_config_path','configs/maet_seed_vii.yaml')} "
                f"--lr {blr} --weight-decay {bwd} --embed-dim {bdim}")

    with open(os.path.join(output_dir, "tuning_results.json"), "w") as f:
        json.dump({
            "ranked": [
                {"lr": lr, "weight_decay": wd, "embed_dim": dim,
                 "val_acc_mean": float(m), "val_acc_std": float(s)}
                for m, s, (lr, wd, dim) in ranked
            ],
            "best": {"lr": blr, "weight_decay": bwd, "embed_dim": bdim,
                     "val_acc_mean": float(best_mean)},
            "val_frac": val_frac,
            "subjects_used": [s["subject_id"] for s in subjects],
        }, f, indent=2)


def run_per_subject_tuning(subjects, config, device, output_dir, val_frac=0.2,
                           seed=42, norm_mode="global_subject"):
    """Per-subject HP selection (subject-dependent, leak-free).

    For EACH subject and EACH of its 4 folds we carve a clip-level validation
    split from the 3 training folds, train every HP combo on inner-train, and
    record both its best VAL accuracy (for selection) and its TEST accuracy
    (for reporting). The HP combo is then chosen per subject as the one with the
    highest mean validation accuracy across the subject's 4 folds, and that
    combo's mean TEST accuracy is reported. The test fold never influences
    selection, so this is a fair subject-dependent protocol.

    Writes per_subject_tuning.json and prints the aggregate mean ± std so a set
    of parallel jobs (each a subset of subjects) can be merged afterwards.
    """
    os.makedirs(output_dir, exist_ok=True)
    tune_cfg = config.get("tuning", {})
    lr_grid = tune_cfg.get("lr_grid", [3e-5, 1e-4, 3e-4])
    wd_grid = tune_cfg.get("wd_grid", [1e-4, 1e-2, 1e-1])
    dim_grid = tune_cfg.get("embed_dim_grid", [32, 64])  # paper §V-A: d_e tuned within {32, 64}
    combos = [(lr, wd, dim) for dim in dim_grid for lr in lr_grid for wd in wd_grid]

    logger.info(f"\n{'='*64}")
    logger.info(f"PER-SUBJECT TUNING — {len(combos)} combos/subject, norm={norm_mode}, "
                f"subjects={[s['subject_id'] for s in subjects]}")
    logger.info(f"  grid: lr={lr_grid} wd={wd_grid} embed_dim={dim_grid}")
    logger.info(f"{'='*64}")

    results = {}
    subject_accs = []
    for subj in subjects:
        sid = subj["subject_id"]
        eeg, eye, labels = subj["eeg"], subj["eye"], subj["labels"]
        folds, videos = subj["fold_ids"], subj["video_ids"]

        if norm_mode == "global_subject":
            g_eeg_mean, g_eeg_std = zscore_fit(eeg)
            g_eye_mean, g_eye_std = zscore_fit(eye)
            eeg = (eeg - g_eeg_mean) / g_eeg_std
            eye = (eye - g_eye_mean) / g_eye_std

        # combo -> per-fold val and test accuracies
        combo_val = {c: [] for c in combos}
        combo_test = {c: [] for c in combos}

        for fold_idx in range(NUM_FOLDS):
            test_mask = folds == fold_idx
            train_mask = ~test_mask
            if test_mask.sum() == 0 or train_mask.sum() == 0:
                continue
            val_within = clip_level_val_split(
                videos[train_mask], labels[train_mask], val_frac, seed + fold_idx
            )
            inner_train = train_mask.copy()
            inner_train[np.where(train_mask)[0][val_within]] = False
            val_mask = np.zeros(len(folds), dtype=bool)
            val_mask[np.where(train_mask)[0][val_within]] = True

            if norm_mode == "global_subject":
                def zs_eeg(x): return x
                def zs_eye(x): return x
            else:
                eeg_mean, eeg_std = zscore_fit(eeg[inner_train])
                eye_mean, eye_std = zscore_fit(eye[inner_train])
                def zs_eeg(x): return (x - eeg_mean) / eeg_std
                def zs_eye(x): return (x - eye_mean) / eye_std

            for (lr, wd, dim) in combos:
                cfg = json.loads(json.dumps(config))
                cfg["training"]["learning_rate"] = lr
                cfg["training"]["weight_decay"] = wd
                cfg["model"]["embed_dim"] = dim
                model = build_maet(cfg)
                res = train_one_fold(
                    model,
                    zs_eeg(eeg[inner_train]), zs_eye(eye[inner_train]), labels[inner_train],
                    zs_eeg(eeg[test_mask]),   zs_eye(eye[test_mask]),   labels[test_mask],
                    cfg, device,
                    val_eeg=zs_eeg(eeg[val_mask]),
                    val_eye=zs_eye(eye[val_mask]),
                    val_labels=labels[val_mask],
                )
                combo_val[(lr, wd, dim)].append(res["best_val_acc"])
                combo_test[(lr, wd, dim)].append(res["accuracy"])

        # Select the combo with the best MEAN VAL accuracy for this subject.
        ranked = sorted(
            ((float(np.mean(v)), k) for k, v in combo_val.items() if v),
            key=lambda x: x[0], reverse=True,
        )
        best_val, best_combo = ranked[0]
        subj_test = float(np.mean(combo_test[best_combo]))
        subject_accs.append(subj_test)
        # Oracle (leaky, diagnostic only): best achievable test if HP picked on test.
        oracle = float(np.mean([max(combo_test[c][f] for c in combos)
                                for f in range(len(combo_test[best_combo]))]))
        results[sid] = {
            "best_lr": best_combo[0], "best_wd": best_combo[1], "best_embed_dim": best_combo[2],
            "val_acc": best_val, "test_acc": subj_test, "oracle_test_acc": oracle,
            "per_fold_test": combo_test[best_combo],
        }
        logger.info(
            f"  Subject {sid}: best lr={best_combo[0]} wd={best_combo[1]} "
            f"embed={best_combo[2]} | val={best_val*100:.2f}% test={subj_test*100:.2f}% "
            f"(oracle={oracle*100:.2f}%)"
        )

    mean_acc = float(np.mean(subject_accs)) if subject_accs else 0.0
    std_acc = float(np.std(subject_accs)) if subject_accs else 0.0
    logger.info(f"\n{'='*64}")
    logger.info(f"PER-SUBJECT-TUNED: {mean_acc*100:.2f}% ± {std_acc*100:.2f}%  "
                f"(n={len(subject_accs)} subjects)")
    logger.info(f"Target (paper Table IV, multimodal): 71.28%")
    logger.info(f"{'='*64}")
    with open(os.path.join(output_dir, "per_subject_tuning.json"), "w") as f:
        json.dump({
            "per_subject": results,
            "mean_accuracy": mean_acc, "std_accuracy": std_acc,
            "norm_mode": norm_mode, "val_frac": val_frac,
        }, f, indent=2)


# ── Main ──────────────────────────────────────────────────────────────────────

def select_subjects(subjects, subject_arg):
    """Filter loaded subjects by a comma-separated list of IDs (e.g. '1' or '1,2,3')."""
    if not subject_arg:
        return subjects
    wanted = {s.strip() for s in subject_arg.split(",") if s.strip()}
    chosen = [s for s in subjects if s["subject_id"] in wanted]
    missing = wanted - {s["subject_id"] for s in chosen}
    if missing:
        logger.warning(f"Requested subjects not found: {sorted(missing)}")
    if not chosen:
        logger.error("No matching subjects after --subject filter!")
        sys.exit(1)
    return chosen


def main():
    parser = argparse.ArgumentParser(description="Train MAET (paper replication, multimodal)")
    parser.add_argument("--config", type=str, default="configs/maet_seed_vii.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--embed-dim", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="runs/maet")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subject", type=str, default=None,
                        help="Run only these subject IDs (comma-separated, e.g. '1' or '1,2,3')")
    parser.add_argument("--tune", action="store_true",
                        help="Grid-search HPs on a validation split (does NOT evaluate the test fold)")
    parser.add_argument("--per-subject-tune", action="store_true",
                        help="Select the best HP combo PER SUBJECT on the val split, then report "
                             "that combo's test accuracy. Leak-free subject-dependent protocol.")
    parser.add_argument("--val-frac", type=float, default=0.25,
                        help="Fraction of training CLIPS held out for validation during --tune")
    parser.add_argument("--norm", type=str, default="global_subject",
                        choices=["global_subject", "per_fold"],
                        help="Z-score scope. 'global_subject' (paper §V-D/Fig.5) fits "
                             "mean/std over all of a subject's windows; 'per_fold' fits "
                             "on inner-train only (stricter, lower accuracy).")
    parser.add_argument("--split", type=str, default="clip",
                        choices=["clip", "window"],
                        help="Fold granularity. 'clip' (paper §III-C/Fig.1) holds out whole "
                             "videos — honest generalisation. 'window' assigns folds randomly "
                             "per window (stratified): windows of the SAME video land in both "
                             "train and test, leaking within-clip correlation. DIAGNOSTIC ONLY.")
    parser.add_argument("--no-val", action="store_true",
                        help="Disable the inner validation split / early stopping. Train on all "
                             "train-fold clips for the full epoch budget and report the final "
                             "model (the protocol the paper describes).")
    parser.add_argument("--intensity-filter", type=float, default=None,
                        help="Keep only windows whose continuous emotion label exceeds this "
                             "percentage (paper §V-F high-induction filtering; threshold=50). "
                             "Omit to use all windows.")
    parser.add_argument("--filter-neutral", action="store_true",
                        help="Also apply the intensity filter to neutral clips (default keeps "
                             "all neutral windows since neutral has no meaningful induction).")
    parser.add_argument("--modality", type=str, default="both",
                        choices=["both", "eeg", "eye"],
                        help="Which modality MAET sees (paper §V-B). 'both' = multimodal "
                             "attention fusion (target 71.28%%); 'eeg' = EEG-only total band, "
                             "head_eeg (target 58.11%%); 'eye' = Eye-only, head_eye "
                             "(target 50.31%%). Trained DIRECTLY on the chosen modality "
                             "(not the prompt-tuning-from-multimodal variant).")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    config["_config_path"] = args.config

    if args.epochs:
        config["training"]["epochs"] = args.epochs
    if args.batch_size:
        config["training"]["batch_size"] = args.batch_size
    if args.lr:
        config["training"]["learning_rate"] = args.lr
    if args.weight_decay is not None:
        config["training"]["weight_decay"] = args.weight_decay
    if args.embed_dim:
        config["model"]["embed_dim"] = args.embed_dim
    if args.data_dir:
        config["dataset"]["data_dir"] = args.data_dir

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

    logger.info("=" * 64)
    logger.info("MAET — multimodal EEG+Eye, subject-dependent 4-fold CV")
    logger.info("Clip-level folds mixing all 4 sessions (paper §III-C / §V-B)")
    logger.info("=" * 64)
    logger.info(f"Device: {device} | mode={'TUNE' if args.tune else 'EVAL'} | "
                f"modality={args.modality} | norm={args.norm} | "
                f"lr={config['training']['learning_rate']} "
                f"wd={config['training']['weight_decay']} "
                f"embed_dim={config['model']['embed_dim']} "
                f"epochs={config['training']['epochs']}")

    if args.intensity_filter is not None:
        logger.info(f"Intensity filtering ON: keep windows with continuous label > "
                    f"{args.intensity_filter}% "
                    f"({'incl. neutral' if args.filter_neutral else 'neutral kept whole'})")
    subjects = load_seed_vii_for_maet(
        config["dataset"]["data_dir"],
        intensity_thresh=args.intensity_filter,
        keep_neutral=not args.filter_neutral,
    )
    if not subjects:
        logger.error("No subjects loaded!")
        sys.exit(1)
    subjects = select_subjects(subjects, args.subject)
    logger.info(f"Running on {len(subjects)} subject(s): "
                f"{[s['subject_id'] for s in subjects]}")

    # DIAGNOSTIC: window-level split. Reassign fold_ids randomly per window
    # (stratified by emotion) and make every window its own "clip" so the inner
    # val split is also window-level. This deliberately leaks within-clip
    # correlation — used to test whether the paper's headline number depends on
    # window-level (rather than clip-level) cross-validation.
    if args.split == "window":
        rng = np.random.RandomState(args.seed)
        for s in subjects:
            n = len(s["labels"])
            new_folds = np.empty(n, dtype=np.int64)
            for emo in np.unique(s["labels"]):
                idx = np.where(s["labels"] == emo)[0]
                rng.shuffle(idx)
                new_folds[idx] = np.arange(len(idx)) % NUM_FOLDS
            s["fold_ids"] = new_folds
            s["video_ids"] = np.arange(n, dtype=np.int64)  # window-level val split
        logger.warning("SPLIT=window — within-clip leakage ENABLED (diagnostic only).")

    if args.per_subject_tune:
        run_per_subject_tuning(subjects, config, device, args.output_dir,
                               val_frac=args.val_frac, seed=args.seed, norm_mode=args.norm)
    elif args.tune:
        run_tuning(subjects, config, device, args.output_dir, args.val_frac, args.seed)
    else:
        val_frac = config.get("training", {}).get("val_frac", args.val_frac)
        run_evaluation(subjects, config, device, args.output_dir, val_frac=val_frac,
                       seed=args.seed, norm_mode=args.norm, use_val=not args.no_val,
                       modality=args.modality)


if __name__ == "__main__":
    main()
