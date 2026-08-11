# Loader for the SEED-VII pre-extracted features.
#
# Reads the pre-extracted DE features and the eye movement features out of the
# official SEED-VII dataset structure.
#
# The directory layout it expects, matching the official repository:
#     data/raw/seed_vii/
#       EEG_features/
#         1.mat        DE features for subject 1, all sessions
#         2.mat
#         ...          one .mat per subject, 20 subjects in total
#       EYE_features/
#         1.mat
#         ...
#       save_info/
#         1_20221001_1_trigger_info.csv  trial start and end times
#         1_20221001_1_save_info.csv     self-report scores, 0-1
#         ...
#       emotion_label_and_stimuli_order.xlsx  ground truth labels
#
# Inside an EEG_features .mat, per subject:
#     keys de_LDS_1 ... de_LDS_80    LDS-smoothed DE, which is what we use
#          de_1     ... de_80        raw DE, no smoothing
#     each value is an ndarray of shape (62, 5, T):
#         62 EEG channels
#         5  frequency bands, delta through gamma
#         T  time windows, one second each
#
# Inside an EYE_features .mat, per subject:
#     keys eye_1 ... eye_80
#     each value is (T, F_eye), T time windows by F_eye eye features
#
# Reference:
#     Wei-Bang Jiang et al., "SEED-VII: A Multimodal Dataset of Six Basic
#     Emotions with Continuous Labels for Emotion Recognition",
#     IEEE TAFFC 2025. DOI: 10.1109/TAFFC.2024.3485057

import glob
import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

logger = logging.getLogger(__name__)

# Constants

NUM_SUBJECTS = 20
NUM_VIDEOS   = 80          # 80 video stimuli per subject

# 7 discrete emotion classes (0-indexed as stored in the label file)
EMOTION_CLASSES = ["happy", "sad", "fear", "disgust", "neutral", "anger", "surprise"]

# 5 EEG frequency bands (in order stored in the DE feature arrays)
FREQUENCY_BANDS = ["delta", "theta", "alpha", "beta", "gamma"]

# 62-channel standard montage used in SEED datasets
CHANNELS_62 = [
    "FP1","FPZ","FP2","AF3","AF4",
    "F7","F5","F3","F1","FZ","F2","F4","F6","F8",
    "FT7","FC5","FC3","FC1","FCZ","FC2","FC4","FC6","FT8",
    "T7","C5","C3","C1","CZ","C2","C4","C6","T8",
    "TP7","CP5","CP3","CP1","CPZ","CP2","CP4","CP6","TP8",
    "P7","P5","P3","P1","PZ","P2","P4","P6","P8",
    "PO7","PO5","PO3","POZ","PO4","PO6","PO8",
    "CB1","O1","OZ","O2","CB2",
]


class SEEDVIILoader:
    # Loads the SEED-VII pre-extracted differential-entropy EEG features and
    # the eye movement features, emitting them in the standardised dict format
    # the DAMS-GCT preprocessing pipeline expects.
    #
    # Each time window's EEG node feature tensor comes out as (62, 5), that is
    # 62 nodes by 5 frequency-band DE values, which drops straight into
    # DynamicGraphEncoder without reshaping.

    def __init__(
        self,
        config_path: Optional[str] = None,
        data_dir:    Optional[str] = None,
        use_lds:     bool = True,      # Use LDS-smoothed features (recommended)
        include_eye: bool = True,      # Include eye movement features
    ):
        self.config: Dict = {}
        if config_path and os.path.exists(config_path):
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f).get("dataset", {})

        self.data_dir    = data_dir or self.config.get("data_dir", "data/raw/seed_vii")
        self.use_lds     = use_lds
        self.include_eye = include_eye

        # Paths to sub-folders
        self.eeg_features_dir = os.path.join(self.data_dir, "EEG_features")
        self.eye_features_dir = os.path.join(self.data_dir, "EYE_features")
        self.save_info_dir    = os.path.join(self.data_dir, "save_info")
        self.label_file       = os.path.join(self.data_dir, "emotion_label_and_stimuli_order.xlsx")

    # Label Loading

    def _load_emotion_labels(self) -> Optional[np.ndarray]:
        # Load the global emotion labels from
        # emotion_label_and_stimuli_order.xlsx.
        #
        # The official SEED-VII spreadsheet puts the labels on rows 1, 3, 5 and
        # 7, one per session, with 20 labels across columns 1-20 of each row.
        # Returns a 1-D array of length 80, 0-indexed.
        if not os.path.exists(self.label_file):
            logger.warning(f"Label file not found: {self.label_file}")
            return None

        try:
            import pandas as pd
            # Read without header to handle the multi-row structure
            df = pd.read_excel(self.label_file, header=None)

            all_labels = []
            # Sessions are in rows 1, 3, 5, 7 (header rows are 0, 2, 4, 6)
            for row_idx in [1, 3, 5, 7]:
                # Labels are in columns 1 through 20
                session_labels = df.iloc[row_idx, 1:21].values
                all_labels.extend(session_labels)

            if len(all_labels) != 80:
                logger.warning(f"Expected 80 labels, found {len(all_labels)}")
                if not all_labels: return None

            # Convert string emotion names -> integer indices
            name_to_idx = {name.lower(): i for i, name in enumerate(EMOTION_CLASSES)}

            # Map labels, logging any that don't match
            int_labels = []
            for i, l in enumerate(all_labels):
                s_label = str(l).strip().lower()
                idx = name_to_idx.get(s_label, -1)
                if idx == -1:
                    logger.debug(f"Unknown label '{l}' at video {i+1}")
                int_labels.append(idx)

            labels_arr = np.array(int_labels, dtype=np.int64)
            logger.info(f"Successfully parsed {len(labels_arr)} emotion labels from Excel.")
            return labels_arr

        except Exception as e:
            logger.warning(f"Could not load label file: {e}")

        return None

    def _load_self_report_scores(self, subject_id: str) -> Dict[int, float]:
        # Load the per-video self-report intensity scores, 0-1, out of
        # save_info/*.csv. Returns a {video_idx: score} dict.
        scores: Dict[int, float] = {}
        pattern = os.path.join(self.save_info_dir, f"{subject_id}_*_save_info.csv")
        files = sorted(glob.glob(pattern))

        for fp in files:
            try:
                import pandas as pd
                df = pd.read_csv(fp)
                for col in ["score", "Score", "feedback", "success"]:
                    if col in df.columns:
                        for i, v in enumerate(df[col].values):
                            scores[i] = float(v)
                        break
            except Exception as e:
                logger.debug(f"Score file skip {fp}: {e}")

        return scores

    # Per-Subject Loading

    def load_subject(self, subject_id: int) -> Optional[Dict]:
        # Load everything for one subject.
        #
        # subject_id is the 1-based integer index, matching the filename.
        #
        # Comes back as the standardised dict:
        #     {
        #         'signals': {
        #             'EEG':          ndarray (T_total, 62, 5), node features
        #             'eye_tracking': ndarray (T_total, F_eye), when available
        #         },
        #         'labels':       ndarray (T_total,), per-window discrete label
        #         'scores':       ndarray (T_total,), continuous intensity 0-1
        #         'video_ids':    ndarray (T_total,), the video each window came from
        #         'subject_id':   str
        #         'sampling_rates': {'EEG': 1, 'eye_tracking': 1}
        #     }
        #
        # The sampling rates are 1 because these features are already
        # per-window rather than raw signal.
        sid_str = str(subject_id)
        eeg_path = os.path.join(self.eeg_features_dir, f"{sid_str}.mat")
        eye_path = os.path.join(self.eye_features_dir, f"{sid_str}.mat")

        if not os.path.exists(eeg_path):
            logger.warning(f"No EEG features file for subject {sid_str}: {eeg_path}")
            return None

        logger.info(f"Loading SEED-VII subject {sid_str}")

        from scipy.io import loadmat

        # EEG features
        try:
            eeg_mat = loadmat(eeg_path, squeeze_me=True)
        except Exception as e:
            logger.error(f"Failed to load EEG features {eeg_path}: {e}")
            return None

        global_labels = self._load_emotion_labels()
        self_scores   = self._load_self_report_scores(sid_str)

        all_eeg_windows:   List[np.ndarray] = []
        all_labels:        List[int]         = []
        all_scores:        List[float]       = []
        all_video_ids:     List[int]         = []

        for video_idx in range(1, NUM_VIDEOS + 1):
            # Choose LDS-smoothed or raw key
            lds_key  = f"de_LDS_{video_idx}"
            raw_key  = f"de_{video_idx}"
            key      = lds_key if (self.use_lds and lds_key in eeg_mat) else raw_key

            if key not in eeg_mat:
                logger.debug(f"  Video {video_idx}: key '{key}' not found — skipping")
                continue

            arr = np.array(eeg_mat[key], dtype=np.float32)

            # Expected shape variants: (62, 5, T) or (T, 62, 5) or (5, 62, T)
            if arr.ndim == 3:
                if arr.shape[0] == 62 and arr.shape[1] == 5:
                    # (62, 5, T) → (T, 62, 5)
                    arr = arr.transpose(2, 0, 1)
                elif arr.shape[1] == 62 and arr.shape[2] == 5:
                    # Already (T, 62, 5), good
                    pass
                elif arr.shape[0] == 5 and arr.shape[1] == 62:
                    # (5, 62, T) → (T, 62, 5)
                    arr = arr.transpose(2, 1, 0)
                elif arr.shape[1] == 5 and arr.shape[2] == 62:
                    # (T, 5, 62) → (T, 62, 5)
                    arr = arr.transpose(0, 2, 1)
                else:
                    logger.debug(f"  Unexpected shape {arr.shape} for video {video_idx}")
                    # Best-effort reshape: assume last axis is T
                    arr = arr.transpose(2, 0, 1)
            elif arr.ndim == 2:
                # (62, 5), single time window
                arr = arr[np.newaxis, ...]  # → (1, 62, 5)
            else:
                logger.debug(f"  Unexpected ndim {arr.ndim} for video {video_idx} — skip")
                continue

            T = arr.shape[0]  # number of 1-second windows

            # Determine discrete label for this video
            label = -1
            if global_labels is not None and video_idx - 1 < len(global_labels):
                label = int(global_labels[video_idx - 1])

            # Self-report intensity score
            score = self_scores.get(video_idx - 1, float("nan"))

            all_eeg_windows.append(arr)
            all_labels.extend([label] * T)
            all_scores.extend([score] * T)
            all_video_ids.extend([video_idx] * T)

        if not all_eeg_windows:
            logger.warning(f"No EEG windows extracted for subject {sid_str}")
            return None

        eeg_stacked = np.concatenate(all_eeg_windows, axis=0)  # (T_total, 62, 5)
        labels_arr  = np.array(all_labels,    dtype=np.int64)
        scores_arr  = np.array(all_scores,    dtype=np.float32)
        video_arr   = np.array(all_video_ids, dtype=np.int64)

        logger.info(
            f"  Subject {sid_str}: {eeg_stacked.shape[0]} windows, "
            f"shape {eeg_stacked.shape}, labels {np.unique(labels_arr)}"
        )

        signals: Dict[str, np.ndarray] = {"EEG": eeg_stacked}

        # Eye features
        if self.include_eye and os.path.exists(eye_path):
            try:
                eye_mat = loadmat(eye_path, squeeze_me=True)
                all_eye: List[np.ndarray] = []

                for video_idx in range(1, NUM_VIDEOS + 1):
                    ekey = f"eye_{video_idx}"
                    if ekey not in eye_mat:
                        continue
                    earr = np.array(eye_mat[ekey], dtype=np.float32)
                    if earr.ndim == 1:
                        earr = earr[np.newaxis, :]  # (1, F)
                    all_eye.append(earr)

                if all_eye:
                    eye_stacked = np.concatenate(all_eye, axis=0)
                    # Align length with EEG windows (truncate/pad to match)
                    T_eeg, T_eye = eeg_stacked.shape[0], eye_stacked.shape[0]
                    if T_eye > T_eeg:
                        eye_stacked = eye_stacked[:T_eeg]
                    elif T_eye < T_eeg:
                        pad = np.zeros((T_eeg - T_eye, eye_stacked.shape[1]), dtype=np.float32)
                        eye_stacked = np.concatenate([eye_stacked, pad], axis=0)
                    signals["eye_tracking"] = eye_stacked
                    logger.info(f"  Eye features: {eye_stacked.shape}")

            except Exception as e:
                logger.debug(f"Eye features loading failed for subject {sid_str}: {e}")

        return {
            "signals":        signals,
            "labels":         labels_arr,
            "scores":         scores_arr,
            "video_ids":      video_arr,
            "subject_id":     sid_str,
            "sampling_rates": {"EEG": 1, "eye_tracking": 1},  # features are already per-window
        }

    # Batch Loading

    def load_all(self, subject_ids: Optional[List[int]] = None) -> List[Dict]:
        # Load every subject, or just the ones named.
        #
        # subject_ids is a list of 1-based subject IDs. Leave it out and all 20
        # get loaded.
        if subject_ids is None:
            # Auto-discover from files present in EEG_features/
            if os.path.isdir(self.eeg_features_dir):
                found = sorted([
                    int(os.path.splitext(f)[0])
                    for f in os.listdir(self.eeg_features_dir)
                    if f.endswith(".mat") and os.path.splitext(f)[0].isdigit()
                ])
                subject_ids = found if found else list(range(1, NUM_SUBJECTS + 1))
            else:
                subject_ids = list(range(1, NUM_SUBJECTS + 1))

        logger.info(f"Loading SEED-VII — {len(subject_ids)} subjects, "
                    f"LDS={'on' if self.use_lds else 'off'}, Eye={'on' if self.include_eye else 'off'}")

        results = []
        for sid in subject_ids:
            subj = self.load_subject(sid)
            if subj is not None:
                results.append(subj)

        logger.info(f"Successfully loaded {len(results)}/{len(subject_ids)} subjects")
        return results
