"""Probe data loading: mirrors train_maet.load_seed_vii_for_maet but also returns
a per-window continuous-intensity array, plus filter/weight helpers. Phase-1 code
is imported read-only; nothing here modifies it."""
import csv
import logging
import os
import sys
from typing import Dict, List

import numpy as np
from scipy.io import loadmat

logger = logging.getLogger(__name__)

NUM_TRIALS_PER_SESSION = 20
NUM_FOLDS = 4
CLIPS_PER_FOLD_PER_SESSION = NUM_TRIALS_PER_SESSION // NUM_FOLDS  # 5
NEUTRAL_LABEL = 6
EMOTION_MAP = {"happy": 0, "sad": 1, "fear": 2, "disgust": 3,
               "surprise": 4, "anger": 5, "neutral": 6}


def clip_to_fold(video_idx_1based: int) -> int:
    trial = (video_idx_1based - 1) % NUM_TRIALS_PER_SESSION
    return trial // CLIPS_PER_FOLD_PER_SESSION


def _parse_labels(save_dir: str, subject_id: str) -> Dict[int, int]:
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
                label = NEUTRAL_LABEL
                if len(row) >= 2:
                    path = row[1].replace("\\", "/").lower()
                    for emo_name, emo_id in EMOTION_MAP.items():
                        if f"/{emo_name}/" in path:
                            label = emo_id
                            break
                labels_per_video[video_global] = label
    return labels_per_video


def load_seed_vii_with_intensity(data_dir: str, intensity_thresh=None,
                                 keep_neutral: bool = True) -> List[Dict]:
    """Like train_maet.load_seed_vii_for_maet but also returns per-window
    'intensity' (continuous emotion-intensity 0..100; missing -> 100.0)."""
    eeg_dir = os.path.join(data_dir, "EEG_features")
    eye_dir = os.path.join(data_dir, "EYE_features")
    save_dir = os.path.join(data_dir, "save_info")
    cont_dir = os.path.join(data_dir, "continuous_labels")
    if not os.path.isdir(eeg_dir):
        logger.error(f"EEG_features not found at {eeg_dir}")
        sys.exit(1)

    subjects = []
    mat_files = sorted((f for f in os.listdir(eeg_dir) if f.endswith(".mat")),
                       key=lambda x: int(os.path.splitext(x)[0]))
    for mat_file in mat_files:
        sid = os.path.splitext(mat_file)[0]
        try:
            eeg_mat = loadmat(os.path.join(eeg_dir, mat_file), squeeze_me=True)
        except Exception as e:
            logger.warning(f"Skipping subject {sid}: {e}")
            continue
        labels_per_video = _parse_labels(save_dir, sid)

        cont_mat = None
        cont_path = os.path.join(cont_dir, mat_file)
        if os.path.exists(cont_path):
            try:
                cont_mat = loadmat(cont_path, squeeze_me=True)
            except Exception:
                logger.warning(f"Could not load continuous_labels for {sid}")

        eye_mat = None
        eye_path = os.path.join(eye_dir, mat_file)
        if os.path.exists(eye_path):
            try:
                eye_mat = loadmat(eye_path, squeeze_me=True)
            except Exception:
                pass

        all_eeg, all_eye, all_lab, all_fold, all_vid, all_int = [], [], [], [], [], []
        for v in range(1, 81):
            arr = None
            for key in (f"de_LDS_{v}", f"de_{v}"):
                if key in eeg_mat:
                    arr = np.array(eeg_mat[key], dtype=np.float32)
                    break
            if arr is None:
                continue
            T = arr.shape[0]
            eeg_clip = arr.reshape(T, -1)  # (T, 310)

            if eye_mat is not None and str(v) in eye_mat:
                earr = np.array(eye_mat[str(v)], dtype=np.float32)
                if earr.ndim == 1:
                    earr = earr[np.newaxis, :]
                if earr.shape[0] > T:
                    earr = earr[:T]
                elif earr.shape[0] < T:
                    earr = np.concatenate(
                        [earr, np.zeros((T - earr.shape[0], earr.shape[1]), np.float32)], 0)
                eye_clip = earr
            else:
                eye_clip = np.zeros((T, 33), dtype=np.float32)

            vid_label = labels_per_video.get(v, NEUTRAL_LABEL)

            # Per-window intensity (default 100.0 when absent).
            cont = np.full(T, 100.0, dtype=np.float32)
            if cont_mat is not None and str(v) in cont_mat:
                c = np.atleast_1d(np.array(cont_mat[str(v)], dtype=np.float32))
                if c.shape[0] >= T:
                    cont = c[:T]
                else:
                    cont = np.concatenate([c, np.full(T - c.shape[0], 0.0, np.float32)])

            keep = np.ones(T, dtype=bool)
            if intensity_thresh is not None:
                if keep_neutral and vid_label == NEUTRAL_LABEL:
                    keep = np.ones(T, dtype=bool)
                else:
                    keep = cont > intensity_thresh
            if keep.sum() == 0:
                continue

            all_eeg.append(eeg_clip[keep])
            all_eye.append(eye_clip[keep])
            n = int(keep.sum())
            all_lab.extend([vid_label] * n)
            all_fold.extend([clip_to_fold(v)] * n)
            all_vid.extend([v] * n)
            all_int.append(cont[keep])

        if not all_eeg:
            continue
        subjects.append({
            "subject_id": sid,
            "eeg": np.concatenate(all_eeg, 0).astype(np.float32),
            "eye": np.concatenate(all_eye, 0).astype(np.float32),
            "labels": np.array(all_lab, dtype=np.int64),
            "fold_ids": np.array(all_fold, dtype=np.int64),
            "video_ids": np.array(all_vid, dtype=np.int64),
            "intensity": np.concatenate(all_int, 0).astype(np.float32),
        })
        logger.info(f"  Subject {sid}: {subjects[-1]['eeg'].shape[0]} windows")
    logger.info(f"Loaded {len(subjects)} subjects (with intensity)")
    return subjects


def apply_hard_filter(subj: Dict, thresh: float, keep_neutral: bool = True) -> Dict:
    """Return a copy of subj keeping windows with intensity > thresh (neutral kept
    whole when keep_neutral). Equivalent to the load-time filter in train_maet."""
    labels = subj["labels"]
    intensity = subj["intensity"]
    keep = intensity > thresh
    if keep_neutral:
        keep = keep | (labels == NEUTRAL_LABEL)
    out = dict(subj)
    for k in ("eeg", "eye", "labels", "fold_ids", "video_ids", "intensity"):
        out[k] = subj[k][keep]
    return out


def intensity_to_weights(intensity: np.ndarray, labels: np.ndarray,
                         w_min: float = 0.1, neutral_label: int = NEUTRAL_LABEL) -> np.ndarray:
    """Map intensity (0..100) to a soft loss weight in [w_min, 1]. Neutral windows
    get full weight (no meaningful induction to down-weight)."""
    w = np.clip(intensity / 100.0, w_min, 1.0).astype(np.float32)
    w[labels == neutral_label] = 1.0
    return w
