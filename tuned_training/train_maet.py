#!/usr/bin/env python3
"""
train_maet.py — MAET Training (Paper-Faithful, tuned_training/)
===============================================================
Subject-dependent 4-fold cross-validation on SEED-VII (Jiang et al.,
IEEE TAFFC 2025, §III-C / §V-B).

Changes vs ../train_maet.py:
  Change 5: --prompt-tune-from <ckpt_dir>  Two-stage unimodal protocol:
              Stage 1 (multimodal): train normally, save per-fold checkpoint.
              Stage 2 (unimodal): load Stage 1 ckpt, freeze backbone,
              tune only prompts + unimodal head (head_eeg / head_eye).
              Uses --save-checkpoints to persist Stage 1 models.
  Change 9: scheduler="none" → constant LR (no CosineWarmup, no warmup ramp).

Usage:
    # Stage 1 — multimodal (save checkpoints for Stage 2)
    python train_maet.py --config configs/maet_seed_vii.yaml --data-dir <path> \\
        --no-val --save-checkpoints --output-dir runs/stage1

    # Stage 2 — EEG-only prompt-tuning from Stage 1
    python train_maet.py --config configs/maet_seed_vii.yaml --data-dir <path> \\
        --no-val --modality eeg --prompt-tune-from runs/stage1 \\
        --output-dir runs/stage2_eeg

    # Stage 2 — Eye-only prompt-tuning from Stage 1
    python train_maet.py --config configs/maet_seed_vii.yaml --data-dir <path> \\
        --no-val --modality eye --prompt-tune-from runs/stage1 \\
        --output-dir runs/stage2_eye
"""

import argparse
import json
import logging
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
    """Map a 1-based global clip index (1..80) to its fold (0..3)."""
    trial_within_session = (video_idx_1based - 1) % NUM_TRIALS_PER_SESSION
    return trial_within_session // CLIPS_PER_FOLD_PER_SESSION


# ── Data Loading ──────────────────────────────────────────────────────────────

def load_seed_vii_for_maet(data_dir: str, intensity_thresh=None,
                           keep_neutral=True) -> List[Dict]:
    """Load SEED-VII features. Returns raw (un-normalised) arrays."""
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
                    label = 6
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
            eeg_clip = arr.reshape(T, -1)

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
                continue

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
            f"fold_sizes={fold_sizes}, labels={dict(zip(unique.tolist(), counts.tolist()))}"
        )

    logger.info(f"Loaded {len(subjects)} subjects total")
    return subjects


def zscore_fit(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def clip_level_val_split(
    video_ids: np.ndarray, labels: np.ndarray, val_frac: float, seed: int
) -> np.ndarray:
    """Clip-granularity, emotion-stratified validation mask."""
    rng = np.random.RandomState(seed)
    val_mask = np.zeros(len(video_ids), dtype=bool)
    clip_label = {int(v): int(labels[video_ids == v][0]) for v in np.unique(video_ids)}
    clips = np.array(sorted(clip_label.keys()))
    clip_emotions = np.array([clip_label[c] for c in clips])
    for emo in np.unique(clip_emotions):
        emo_clips = clips[clip_emotions == emo]
        n_val = max(1, int(round(len(emo_clips) * val_frac)))
        n_val = min(n_val, len(emo_clips) - 1)
        val_clips = rng.choice(emo_clips, size=n_val, replace=False)
        for c in val_clips:
            val_mask |= video_ids == c
    return val_mask


# ── Training ──────────────────────────────────────────────────────────────────

def _forward_modality(model, eeg_b, eye_b, modality):
    if modality == "eeg":
        return model(eeg=eeg_b, eye=None)
    if modality == "eye":
        return model(eeg=None, eye=eye_b)
    return model(eeg=eeg_b, eye=eye_b)


def evaluate_loader(model, loader, device, use_amp, modality="both"):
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
    ckpt_save_path=None,
) -> Dict:
    """Train MAET for one CV fold.

    Change 9: scheduler="none" → constant LR (no cosine decay, no warmup).
    If ckpt_save_path is given the best (or final) model is saved there.
    """
    import tempfile, os as _os
    training_cfg = config.get("training", {})
    epochs      = training_cfg.get("epochs", 100)
    batch_size  = training_cfg.get("batch_size", 64)
    lr          = training_cfg.get("learning_rate", 1e-4)
    wd          = training_cfg.get("weight_decay", 0.01)
    patience    = training_cfg.get("patience", 30)
    use_amp     = device.type == "cuda" and training_cfg.get("use_amp", True)
    grad_clip   = training_cfg.get("gradient_clip", 1.0)
    num_workers = training_cfg.get("num_workers", 2)
    # Change 9: read scheduler setting; default "none" for this config
    scheduler_name = training_cfg.get("scheduler", "none")
    warmup_epochs  = training_cfg.get("warmup_epochs", 0)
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

    # Only optimise parameters that require grad (supports frozen backbone in Stage 2)
    optimiser = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd
    )

    # Change 9: scheduler="none" → no LR stepping; constant LR throughout
    if scheduler_name == "cosine_warmup":
        from math import cos, pi
        class _CosineWarmup(torch.optim.lr_scheduler._LRScheduler):
            def __init__(self, opt, warmup, total, eta_min=1e-6, last_epoch=-1):
                self.warmup = warmup
                self.total = total
                self.eta_min = eta_min
                super().__init__(opt, last_epoch)
            def get_lr(self):
                e = self.last_epoch
                if e < self.warmup:
                    return [b * e / max(self.warmup, 1) for b in self.base_lrs]
                prog = (e - self.warmup) / max(self.total - self.warmup, 1)
                return [self.eta_min + (b - self.eta_min) * 0.5 * (1 + cos(pi * prog))
                        for b in self.base_lrs]
        scheduler = _CosineWarmup(optimiser, warmup_epochs, epochs)
    else:
        scheduler = None  # constant LR

    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_acc = -1.0
    patience_ctr = 0
    ckpt_tmp = tempfile.NamedTemporaryFile(suffix=".pt", delete=False)
    ckpt_tmp.close()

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

        if scheduler is not None:
            scheduler.step()

        if has_val:
            val_acc, _, _ = evaluate_loader(model, val_loader, device, use_amp, modality)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_ctr = 0
                torch.save(model.state_dict(), ckpt_tmp.name)
            else:
                patience_ctr += 1

            if epoch % 20 == 0 or epoch == epochs - 1:
                logger.info(
                    f"    Epoch {epoch:3d} | loss={total_loss/max(total,1):.4f} "
                    f"acc={correct/max(total,1):.4f} | val={val_acc:.4f} "
                    f"(best={best_val_acc:.4f}) | lr={optimiser.param_groups[0]['lr']:.2e}"
                )
            if patience_ctr >= patience:
                logger.info(f"    Early stopping at epoch {epoch} (best val={best_val_acc:.4f})")
                break
        else:
            if epoch % 20 == 0 or epoch == epochs - 1:
                logger.info(
                    f"    Epoch {epoch:3d} | loss={total_loss/max(total,1):.4f} "
                    f"acc={correct/max(total,1):.4f} | lr={optimiser.param_groups[0]['lr']:.2e}"
                )

    if has_val and _os.path.exists(ckpt_tmp.name):
        model.load_state_dict(torch.load(ckpt_tmp.name, map_location=device, weights_only=True))

    # Persist fold checkpoint for Stage 2 (two-stage unimodal protocol)
    if ckpt_save_path is not None:
        _os.makedirs(_os.path.dirname(ckpt_save_path), exist_ok=True)
        torch.save(model.state_dict(), ckpt_save_path)
        logger.info(f"    Saved fold checkpoint → {ckpt_save_path}")

    if _os.path.exists(ckpt_tmp.name):
        _os.unlink(ckpt_tmp.name)

    acc, preds, lbls = evaluate_loader(model, test_loader, device, use_amp, modality)
    return {"accuracy": acc, "preds": preds, "labels": lbls,
            "best_val_acc": (best_val_acc if has_val else None)}


def fit_apply_zscore(train_eeg, train_eye, eval_eeg, eval_eye):
    eeg_mean, eeg_std = zscore_fit(train_eeg)
    eye_mean, eye_std = zscore_fit(train_eye)
    return (
        (train_eeg - eeg_mean) / eeg_std,
        (train_eye - eye_mean) / eye_std,
        (eval_eeg - eeg_mean) / eeg_std,
        (eval_eye - eye_mean) / eye_std,
    )


# ── Stage 2 helpers (Change 5) ────────────────────────────────────────────────

def _freeze_backbone(model: MAET, modality: str):
    """Freeze everything except prompts and the unimodal head for Stage 2.

    Paper §IV-A4: load multimodal checkpoint, freeze backbone, tune only:
      - eeg_prompt / eye_prompt tokens (in each Block)
      - head_eeg (EEG-only classification head)  — when modality == "eeg"
      - head_eye (Eye-only classification head)  — when modality == "eye"
    """
    head_name = "head_eeg" if modality == "eeg" else "head_eye"
    trainable = []
    for name, param in model.named_parameters():
        if "prompt" in name or name.startswith(head_name):
            param.requires_grad = True
            trainable.append(name)
        else:
            param.requires_grad = False
    logger.info(
        f"    Stage 2 freeze: {len(trainable)} trainable params "
        f"(prompts + {head_name}): {trainable[:6]}{'...' if len(trainable) > 6 else ''}"
    )


def _load_fold_checkpoint(ckpt_dir: str, subject_id: str, fold_idx: int,
                           device: torch.device) -> str:
    """Return path to the Stage 1 checkpoint for a given subject/fold."""
    path = os.path.join(ckpt_dir, f"subj{subject_id}_fold{fold_idx}.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Stage 1 checkpoint not found: {path}\n"
            f"Run Stage 1 with --save-checkpoints first."
        )
    return path


# ── Evaluation (4-fold test) ────────────────────────────────────────────────

def run_evaluation(subjects, config, device, output_dir, val_frac=0.2, seed=42,
                   norm_mode="global_subject", use_val=True, modality="both",
                   save_checkpoints=False, prompt_tune_from=None):
    """Subject-dependent 4-fold CV.

    Change 5: if prompt_tune_from is set, performs the two-stage unimodal protocol
    (load Stage 1 checkpoint → freeze backbone → prompt-tune for EEG or Eye).
    Change 9: constant LR used when config scheduler="none".
    """
    os.makedirs(output_dir, exist_ok=True)
    all_subject_accs, per_subject = [], {}
    all_preds_global: List[int] = []
    all_labels_global: List[int] = []
    logger.info(f"Normalisation: {norm_mode} | modality: {modality} | "
                f"stage2={'yes' if prompt_tune_from else 'no'}")

    # Stage 2 requires unimodal modality
    if prompt_tune_from and modality == "both":
        logger.error("--prompt-tune-from requires --modality eeg or --modality eye")
        sys.exit(1)

    prompt_len = config.get("model", {}).get("prompt_len", 2)

    for subj in subjects:
        sid = subj["subject_id"]
        eeg, eye, labels = subj["eeg"], subj["eye"], subj["labels"]
        folds, videos = subj["fold_ids"], subj["video_ids"]
        logger.info(f"\n{'='*64}\nSubject {sid}\n{'='*64}")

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
                continue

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

            # Change 5: Stage 2 — load Stage 1 checkpoint + freeze backbone
            if prompt_tune_from:
                ckpt_path = _load_fold_checkpoint(prompt_tune_from, sid, fold_idx, device)
                model = build_maet(config, prompt=True, prompt_len=prompt_len)
                state = torch.load(ckpt_path, map_location=device, weights_only=True)
                # Load with strict=False: Stage 1 had no prompt tokens
                missing, unexpected = model.load_state_dict(state, strict=False)
                logger.info(
                    f"    Loaded Stage 1 ckpt: {ckpt_path} "
                    f"(missing={len(missing)} unexpected={len(unexpected)})"
                )
                _freeze_backbone(model, modality)
            else:
                model = build_maet(config)

            # Stage 1: optionally save checkpoint per fold for Stage 2
            fold_ckpt_path = None
            if save_checkpoints:
                fold_ckpt_path = os.path.join(output_dir, "checkpoints",
                                               f"subj{sid}_fold{fold_idx}.pt")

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
                ckpt_save_path=fold_ckpt_path,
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
            logger.info(f"\n  Subject {sid} — 4-fold mean: {subj_acc:.4f}")

    PAPER_TARGET = {"both": 0.7128, "eeg": 0.5811, "eye": 0.5031}
    target = PAPER_TARGET.get(modality, 0.7128)
    target_label = {"both": "Table IV multimodal", "eeg": "EEG-only total band",
                    "eye": "Eye-only"}.get(modality, "Table IV multimodal")

    if all_subject_accs:
        mean_acc = float(np.mean(all_subject_accs))
        std_acc  = float(np.std(all_subject_accs))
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


# ── Hyperparameter tuning ─────────────────────────────────────────────────────

def run_tuning(subjects, config, device, output_dir, val_frac, seed):
    """Grid-search using clip-level validation split (test fold never touched)."""
    os.makedirs(output_dir, exist_ok=True)
    tune_cfg = config.get("tuning", {})
    lr_grid   = tune_cfg.get("lr_grid", [3e-5, 1e-4, 3e-4])
    wd_grid   = tune_cfg.get("wd_grid", [1e-4, 1e-2, 1e-1])
    dim_grid  = tune_cfg.get("embed_dim_grid", [32, 64])
    combos = [(lr, wd, dim) for dim in dim_grid for lr in lr_grid for wd in wd_grid]

    logger.info(f"TUNING — {len(combos)} HP combos, val_frac={val_frac}, "
                f"subjects={[s['subject_id'] for s in subjects]}")

    combo_scores: Dict[Tuple, List[float]] = {c: [] for c in combos}

    for subj in subjects:
        sid = subj["subject_id"]
        eeg, eye, labels = subj["eeg"], subj["eye"], subj["labels"]
        folds, videos = subj["fold_ids"], subj["video_ids"]

        for fold_idx in range(NUM_FOLDS):
            train_mask = folds != fold_idx
            if train_mask.sum() == 0:
                continue
            val_within = clip_level_val_split(
                videos[train_mask], labels[train_mask], val_frac, seed + fold_idx
            )
            tr_eeg, tr_eye, va_eeg, va_eye = fit_apply_zscore(
                eeg[train_mask][~val_within], eye[train_mask][~val_within],
                eeg[train_mask][val_within],  eye[train_mask][val_within],
            )
            tr_lbl = labels[train_mask][~val_within]
            va_lbl = labels[train_mask][val_within]

            for (lr, wd, dim) in combos:
                cfg = json.loads(json.dumps(config))
                cfg["training"]["learning_rate"] = lr
                cfg["training"]["weight_decay"]  = wd
                cfg["model"]["embed_dim"]         = dim
                model = build_maet(cfg)
                res = train_one_fold(model, tr_eeg, tr_eye, tr_lbl,
                                     va_eeg, va_eye, va_lbl, cfg, device)
                combo_scores[(lr, wd, dim)].append(res["accuracy"])
            logger.info(f"  Subject {sid} fold {fold_idx+1}: {len(combos)} combos evaluated")

    ranked = sorted(
        ((np.mean(v), np.std(v), k) for k, v in combo_scores.items() if v),
        key=lambda x: x[0], reverse=True,
    )
    logger.info(f"\nTUNING RESULTS (ranked by mean val acc)")
    for mean_v, std_v, (lr, wd, dim) in ranked:
        logger.info(f"  lr={lr:<7} wd={wd:<7} embed_dim={dim:<3} | "
                    f"val_acc={mean_v*100:.2f}% ± {std_v*100:.2f}%")

    best_mean, best_std, (blr, bwd, bdim) = ranked[0]
    logger.info(f"\nBEST: lr={blr} wd={bwd} embed_dim={bdim} (val={best_mean*100:.2f}%)")

    with open(os.path.join(output_dir, "tuning_results.json"), "w") as f:
        json.dump({
            "ranked": [{"lr": lr, "weight_decay": wd, "embed_dim": dim,
                        "val_acc_mean": float(m), "val_acc_std": float(s)}
                       for m, s, (lr, wd, dim) in ranked],
            "best": {"lr": blr, "weight_decay": bwd, "embed_dim": bdim,
                     "val_acc_mean": float(best_mean)},
        }, f, indent=2)


# ── Main ──────────────────────────────────────────────────────────────────────

def select_subjects(subjects, subject_arg):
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
    parser = argparse.ArgumentParser(
        description="Train MAET — paper-faithful (tuned_training/)"
    )
    parser.add_argument("--config", type=str, default="configs/maet_seed_vii.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--embed-dim", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="runs/maet_tuned")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subject", type=str, default=None,
                        help="Comma-separated subject IDs (e.g. '1' or '1,2,3')")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--val-frac", type=float, default=0.25)
    parser.add_argument("--norm", type=str, default="global_subject",
                        choices=["global_subject", "per_fold"])
    parser.add_argument("--no-val", action="store_true",
                        help="No inner val split; train on all train clips (paper §V-B).")
    parser.add_argument("--modality", type=str, default="both",
                        choices=["both", "eeg", "eye"])
    parser.add_argument("--intensity-filter", type=float, default=None,
                        help="Intensity threshold (paper §V-F only; omit for Table IV).")
    parser.add_argument("--filter-neutral", action="store_true")

    # Change 5: two-stage unimodal protocol
    parser.add_argument("--save-checkpoints", action="store_true",
                        help="Save per-fold checkpoints (required for Stage 2 prompt-tuning).")
    parser.add_argument("--prompt-tune-from", type=str, default=None,
                        help="Stage 2: dir containing Stage 1 checkpoints. "
                             "Loads each fold's checkpoint, freezes backbone, "
                             "then trains only prompts + unimodal head.")
    parser.add_argument("--prompt-len", type=int, default=None,
                        help="Number of prompt tokens per block (overrides config; "
                             "paper tunes {1, 2}). Only active with --prompt-tune-from.")

    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    config["_config_path"] = args.config

    if args.epochs:       config["training"]["epochs"]          = args.epochs
    if args.batch_size:   config["training"]["batch_size"]      = args.batch_size
    if args.lr:           config["training"]["learning_rate"]   = args.lr
    if args.weight_decay is not None:
                          config["training"]["weight_decay"]    = args.weight_decay
    if args.embed_dim:    config["model"]["embed_dim"]          = args.embed_dim
    if args.data_dir:     config["dataset"]["data_dir"]         = args.data_dir
    if args.prompt_len:   config["model"]["prompt_len"]         = args.prompt_len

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
    logger.info("MAET — paper-faithful (tuned_training/)")
    logger.info("=" * 64)
    logger.info(
        f"Device: {device} | modality={args.modality} | norm={args.norm} | "
        f"lr={config['training']['learning_rate']} wd={config['training']['weight_decay']} "
        f"embed_dim={config['model']['embed_dim']} epochs={config['training']['epochs']} "
        f"scheduler={config['training'].get('scheduler','none')}"
    )
    if args.prompt_tune_from:
        logger.info(f"Stage 2: prompt-tune from {args.prompt_tune_from} "
                    f"(prompt_len={config['model'].get('prompt_len', 2)})")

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

    if args.tune:
        run_tuning(subjects, config, device, args.output_dir, args.val_frac, args.seed)
    else:
        val_frac = config.get("training", {}).get("val_frac", args.val_frac)
        run_evaluation(
            subjects, config, device, args.output_dir,
            val_frac=val_frac, seed=args.seed, norm_mode=args.norm,
            use_val=not args.no_val, modality=args.modality,
            save_checkpoints=args.save_checkpoints,
            prompt_tune_from=args.prompt_tune_from,
        )


if __name__ == "__main__":
    main()
