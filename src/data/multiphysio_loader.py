# Loader for the MultiPhysio-HRC dataset, written against the structure the
# dataset actually ships with.
#
# The layout, per its README.md:
#     MultiPhysio-HRC/
#       physiological_data/
#         filtered/               use this one, artifacts removed and filtered
#           subj1/
#             task1.csv           columns: time, EEG_ch1..12, ECG, EDA, EMG, RESP
#             task2.csv
#             ...
#           subj2/ ...
#         raw/                    skip, unfiltered
#       features/                 pre-extracted, pooled across all subjects
#         bio_features_60s.csv    HRV/ECG, EDA, EMG, RESP, 60s windows
#         eeg_features_5s.csv     EEG PSD + entropy per band, 5s windows
#         aus_data.csv            facial action units
#         speech_features.csv     MFCCs, shimmer, jitter, prosodic stats
#         nlp_embeddings.csv      Whisper text and sentence embeddings
#         labels.csv              STAI-Y1, NASA-TLX, SAM (V/A/D), NARS
#
# The facts from the README worth having to hand:
#   EEG is 12-channel dry (Bitbrain Diadem) at 256 Hz, channels AF7 Fp1 Fp2 AF8
#   F3 F4 P3 P4 PO7 O1 O2 PO8. ECG, EDA, EMG and RESP are also 256 Hz, on a
#   Bitbrain Versatile Bio. There are 52 participants on day 1 and 42 on day 2.
#   The tasks are rest, Stroop (easy and hard), N-back, arithmetic, Tower of
#   Hanoi, VR plank, manual disassembly and robot-assisted disassembly with a
#   cobot. Labels are STAI-Y1 for stress, NASA-TLX for cognitive load, and SAM
#   for valence, arousal and dominance.
#
# Two modes:
#   Mode 1, the default, loads the pre-extracted features from features/*.csv.
#     bio_features_60s.csv gives ECG/HRV, EDA, EMG and RESP per window
#     eeg_features_5s.csv  gives EEG PSD and entropy per 5s window
#     aus_data.csv         gives the facial AUs
#     speech_features.csv  gives the voice features
#     labels.csv           gives STAI, NASA-TLX and SAM per subject and task
#   Mode 2 loads the filtered CSVs from physiological_data/filtered/ instead,
#   one CSV per subject per task with every signal column, and leans on
#   Preprocessor to window them and extract features on the fly.
#
# Reference:
#     MultiPhysio-HRC Dataset, SUPSI / Automation Robotics Machines Lab.
#     https://automation-robotics-machines.github.io/MultiPhysio-HRC.github.io/

import glob
import logging
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)

# Constants

# 12 EEG channels (Bitbrain Diadem dry EEG headset)
EEG_CHANNELS_12 = ["AF7", "Fp1", "Fp2", "AF8", "F3", "F4",
                    "P3", "P4", "PO7", "O1", "O2", "PO8"]

SAMPLING_RATE = 256          # Hz for all physiological signals

# Task names as they appear in the CSV filenames/columns
TASK_NAMES = [
    "rest", "stroop_easy", "stroop_hard", "nback", "arithmetic",
    "hanoi", "vr_plank", "manual_disassembly", "robot_disassembly",
]


class MultiPhysioHRCLoader:
    # Loader for the MultiPhysio-HRC dataset.
    #
    # Two modes:
    #   mode='features', the default, reads the pre-extracted feature CSVs out
    #                    of features/
    #   mode='filtered'  reads the filtered signal CSVs out of
    #                    physiological_data/filtered/
    #
    # Either way what comes out is the standard dict format dataset.py expects.

    def __init__(
        self,
        config_path: Optional[str] = None,
        data_dir: Optional[str] = None,
        mode: str = "features",        # "features" or "filtered"
        include_eeg: bool = True,
        include_bio: bool = True,      # ECG, EDA, EMG, RESP
        include_facial: bool = True,
        include_speech: bool = False,  # MFCCs etc, high-dim, optional
        include_nlp: bool = False,     # Sentence embeddings, optional
    ):
        self.config: Dict = {}
        if config_path and os.path.exists(config_path):
            with open(config_path, "r") as f:
                self.config = yaml.safe_load(f).get("dataset", {})

        self.data_dir = data_dir or self.config.get("data_dir", "data/raw/multiphysio_hrc")
        self.mode = mode
        self.include_eeg = include_eeg
        self.include_bio = include_bio
        self.include_facial = include_facial
        self.include_speech = include_speech
        self.include_nlp = include_nlp

        # Sub-folder paths
        self.features_dir = os.path.join(self.data_dir, "features")
        self.filtered_dir = os.path.join(self.data_dir, "physiological_data", "filtered")

    # Helpers

    def _read_csv_safe(self, path: str) -> Optional[pd.DataFrame]:
        if not os.path.exists(path):
            logger.warning(f"File not found: {path}")
            return None
        try:
            return pd.read_csv(path)
        except Exception as e:
            logger.error(f"Failed to read {path}: {e}")
            return None

    def _get_subject_column(self, df: pd.DataFrame) -> Optional[str]:
        # Find whichever column holds the subject identifier.
        for col in ["subject", "Subject", "subj", "Subj", "participant", "id", "ID"]:
            if col in df.columns:
                return col
        return None

    def _get_task_column(self, df: pd.DataFrame) -> Optional[str]:
        # Find whichever column holds the task identifier.
        for col in ["task", "Task", "condition", "Condition", "phase", "Phase"]:
            if col in df.columns:
                return col
        return None

    # MODE 1: Pre-extracted features

    def _load_feature_csv_by_subject(
        self,
        path: str,
        feature_label: str,
    ) -> Dict[str, np.ndarray]:
        # Read one flat feature CSV, which holds every subject crossed with
        # every task, and split it up by subject.
        #
        # Returns {subject_id_str: ndarray (n_windows, n_features)}.
        df = self._read_csv_safe(path)
        if df is None:
            return {}

        subj_col = self._get_subject_column(df)
        if subj_col is None:
            logger.warning(f"{feature_label}: no subject column found — treating as single subject")
            feat_cols = [c for c in df.columns
                         if df[c].dtype in [np.float32, np.float64, np.int64, np.int32]]
            return {"0": df[feat_cols].values.astype(np.float32)}

        subjects_out: Dict[str, np.ndarray] = {}
        # Drop non-numeric columns for features (keep subject/task for grouping only)
        skip_cols = {subj_col}
        task_col = self._get_task_column(df)
        if task_col:
            skip_cols.add(task_col)

        feat_cols = [c for c in df.columns
                     if c not in skip_cols
                     and pd.api.types.is_numeric_dtype(df[c])]

        for subj_id, grp in df.groupby(subj_col):
            arr = grp[feat_cols].values.astype(np.float32)
            # Replace any NaN with 0
            arr = np.nan_to_num(arr, nan=0.0)
            subjects_out[str(subj_id)] = arr

        logger.info(
            f"  {feature_label}: {len(subjects_out)} subjects, "
            f"{len(feat_cols)} features"
        )
        return subjects_out

    def _load_labels_by_subject(self) -> Dict[str, Dict]:
        # Read labels.csv into a per-subject label dict, shaped
        # {subject_id: {"stress": ndarray, "valence": ndarray, ...}}.
        label_path = os.path.join(self.features_dir, "labels.csv")
        df = self._read_csv_safe(label_path)
        if df is None:
            return {}

        subj_col = self._get_subject_column(df)
        if subj_col is None:
            return {}

        task_col = self._get_task_column(df)
        all_labels: Dict[str, Dict] = {}

        # Identify label columns
        stai_cols  = [c for c in df.columns if "stai" in c.lower() or "stress" in c.lower()]
        nasa_cols  = [c for c in df.columns if "nasa" in c.lower() or "tlx" in c.lower() or "workload" in c.lower()]
        sam_v_cols = [c for c in df.columns if "valence" in c.lower() or "sam_v" in c.lower()]
        sam_a_cols = [c for c in df.columns if "arousal" in c.lower() or "sam_a" in c.lower()]
        sam_d_cols = [c for c in df.columns if "dominan" in c.lower() or "sam_d" in c.lower()]
        nars_cols  = [c for c in df.columns if "nars" in c.lower()]

        for subj_id, grp in df.groupby(subj_col):
            labels = {}
            if stai_cols:
                labels["stress"] = grp[stai_cols[0]].values.astype(np.float32)
            if nasa_cols:
                labels["cognitive_load"] = grp[nasa_cols[0]].values.astype(np.float32)
            if sam_v_cols:
                labels["valence"] = grp[sam_v_cols[0]].values.astype(np.float32)
            if sam_a_cols:
                labels["arousal"] = grp[sam_a_cols[0]].values.astype(np.float32)
            if sam_d_cols:
                labels["dominance"] = grp[sam_d_cols[0]].values.astype(np.float32)
            if nars_cols:
                labels["nars"] = grp[nars_cols[0]].values.astype(np.float32)
            if task_col:
                labels["task"] = grp[task_col].values
            all_labels[str(subj_id)] = labels

        logger.info(f"  Labels: {len(all_labels)} subjects")
        return all_labels

    def _load_feature_mode(self) -> List[Dict]:
        # Load from the pre-extracted CSVs under features/.
        logger.info("MultiPhysio-HRC: loading pre-extracted features mode")

        # EEG features (5s windows)
        eeg_by_subj: Dict[str, np.ndarray] = {}
        if self.include_eeg:
            eeg_by_subj = self._load_feature_csv_by_subject(
                os.path.join(self.features_dir, "eeg_features_5s.csv"), "EEG features"
            )

        # Bio features (60s windows: HRV, EDA, EMG, RESP)
        bio_by_subj: Dict[str, np.ndarray] = {}
        if self.include_bio:
            bio_by_subj = self._load_feature_csv_by_subject(
                os.path.join(self.features_dir, "bio_features_60s.csv"), "Bio features"
            )

        # Facial AUs
        aus_by_subj: Dict[str, np.ndarray] = {}
        if self.include_facial:
            aus_by_subj = self._load_feature_csv_by_subject(
                os.path.join(self.features_dir, "aus_data.csv"), "Facial AUs"
            )

        # Speech features
        speech_by_subj: Dict[str, np.ndarray] = {}
        if self.include_speech:
            speech_by_subj = self._load_feature_csv_by_subject(
                os.path.join(self.features_dir, "speech_features.csv"), "Speech"
            )

        # NLP embeddings
        nlp_by_subj: Dict[str, np.ndarray] = {}
        if self.include_nlp:
            nlp_by_subj = self._load_feature_csv_by_subject(
                os.path.join(self.features_dir, "nlp_embeddings.csv"), "NLP"
            )

        # Labels
        labels_by_subj = self._load_labels_by_subject()

        # Build per-subject dicts
        # Collect all subject IDs across all modalities
        all_subj_ids = set(eeg_by_subj) | set(bio_by_subj) | set(aus_by_subj)
        if not all_subj_ids:
            logger.error("No features loaded. Check features/ directory path.")
            return []

        results: List[Dict] = []
        for sid in sorted(all_subj_ids):
            signals: Dict[str, np.ndarray] = {}
            sampling_rates: Dict[str, int] = {}

            # EEG features → flat vector of 88 features.
            # We need to reshape the first 60 features (5 bands * 12 channels)
            # into (T, 12 channels, 5 bands) for the graph encoder.
            if sid in eeg_by_subj:
                eeg_arr = eeg_by_subj[sid]
                # Keep only the 5 frequency bands (first 60 columns)
                # Order in CSV: Gamma(12), Beta(12), Alpha(12), Theta(12), Delta(12)
                if eeg_arr.shape[1] >= 60:
                    eeg_bands = eeg_arr[:, :60]
                    # Reshape to (T_eeg, 5 bands, 12 channels)
                    eeg_reshaped = eeg_bands.reshape(-1, 5, 12)
                    # Transpose to (T_eeg, 12 channels, 5 bands)
                    eeg_reshaped = np.transpose(eeg_reshaped, (0, 2, 1))
                    signals["EEG"] = eeg_reshaped
                else:
                    signals["EEG"] = eeg_arr
                sampling_rates["EEG"] = 1          # features are per-window

            if sid in bio_by_subj:
                signals["bio"] = bio_by_subj[sid]  # (T_bio, n_bio_feats)
                sampling_rates["bio"] = 1

            if sid in aus_by_subj:
                signals["facial"] = aus_by_subj[sid]
                sampling_rates["facial"] = 1

            if sid in speech_by_subj:
                signals["speech"] = speech_by_subj[sid]
                sampling_rates["speech"] = 1

            if sid in nlp_by_subj:
                signals["nlp"] = nlp_by_subj[sid]
                sampling_rates["nlp"] = 1

            if not signals:
                continue

            # Labels: create a single integer label array
            raw_labels = labels_by_subj.get(sid, {})
            label_arr  = self._make_label_array(signals, raw_labels)

            logger.info(
                f"  Subject {sid}: "
                + ", ".join(f"{k}={v.shape}" for k, v in signals.items())
            )

            results.append({
                "signals":        signals,
                "labels":         label_arr,
                "raw_labels":     raw_labels,    # keep originals for regression targets
                "subject_id":     sid,
                "sampling_rates": sampling_rates,
            })

        logger.info(f"MultiPhysio-HRC features: loaded {len(results)} subjects")
        return results

    def _make_label_array(
        self,
        signals: Dict[str, np.ndarray],
        raw_labels: Dict,
    ) -> np.ndarray:
        # Build the per-window integer label array used for classification.
        #
        # First choice is STAI-Y1 stress, binarised at the median. Failing
        # that, NASA-TLX cut into tertiles for low, medium and high. If neither
        # is present everything gets label 0.
        #
        # Whichever label is chosen then gets broadcast or interpolated out to
        # match the window count of the shortest signal modality.
        # Determine number of windows from signals
        n_windows = min(v.shape[0] for v in signals.values())

        # 1. Try stress (binary: 0=low, 1=high split at median)
        if "stress" in raw_labels and len(raw_labels["stress"]) > 0:
            stress = raw_labels["stress"]
            threshold = np.median(stress)
            binary = (stress >= threshold).astype(np.int64)
            return _interpolate_labels(binary, n_windows)

        # 2. Try cognitive load (3 classes at tertile boundaries)
        if "cognitive_load" in raw_labels and len(raw_labels["cognitive_load"]) > 0:
            cl = raw_labels["cognitive_load"]
            t33, t66 = np.percentile(cl, [33, 66])
            cls = np.where(cl < t33, 0, np.where(cl < t66, 1, 2)).astype(np.int64)
            return _interpolate_labels(cls, n_windows)

        # 3. Fallback: zeros
        return np.zeros(n_windows, dtype=np.int64)

    # MODE 2: Filtered signal CSVs

    def _load_filtered_mode(self) -> List[Dict]:
        # Load the per-subject, per-task filtered signal CSVs from
        # physiological_data/filtered/subjN/taskN.csv.
        #
        # What comes back is raw continuous signal, so run it through
        # Preprocessor before doing anything else with it.
        logger.info("MultiPhysio-HRC: loading filtered signal mode")

        if not os.path.isdir(self.filtered_dir):
            logger.error(f"Filtered data directory not found: {self.filtered_dir}")
            return []

        results: List[Dict] = []
        for subj_dir in sorted(os.listdir(self.filtered_dir)):
            full_path = os.path.join(self.filtered_dir, subj_dir)
            if not os.path.isdir(full_path):
                continue

            task_csvs = sorted(glob.glob(os.path.join(full_path, "*.csv")))
            if not task_csvs:
                continue

            all_signals: Dict[str, List[np.ndarray]] = {
                k: [] for k in ["EEG", "ECG", "EDA", "EMG", "RESP"]
            }

            for csv_path in task_csvs:
                try:
                    df = pd.read_csv(csv_path)
                    cols_lower = {c.lower(): c for c in df.columns}

                    # Extract EEG channels (look for AF7, Fp1, etc. or eeg_ prefix)
                    eeg_cols = [
                        cols_lower[c] for c in cols_lower
                        if any(ch.lower() in c for ch in EEG_CHANNELS_12)
                        or c.startswith("eeg")
                    ]
                    if eeg_cols:
                        all_signals["EEG"].append(df[eeg_cols].values.astype(np.float32))

                    # Extract other signals
                    for sig in ["ecg", "eda", "emg", "resp"]:
                        matching = [cols_lower[c] for c in cols_lower if sig in c]
                        if matching:
                            arr = df[matching].values.astype(np.float32)
                            all_signals[sig.upper()].append(arr)

                except Exception as e:
                    logger.debug(f"Skipping {csv_path}: {e}")

            # Concatenate tasks for each modality
            signals: Dict[str, np.ndarray] = {}
            sampling_rates: Dict[str, int] = {}
            for sig_name, segments in all_signals.items():
                if segments:
                    signals[sig_name] = np.concatenate(segments, axis=0)
                    sampling_rates[sig_name] = SAMPLING_RATE

            if not signals:
                continue

            # Use zero labels (labels come from features/labels.csv after windowing)
            n = next(iter(signals.values())).shape[0]
            labels = np.zeros(n, dtype=np.int64)

            logger.info(
                f"  {subj_dir}: "
                + ", ".join(f"{k}={v.shape}" for k, v in signals.items())
            )

            results.append({
                "signals":        signals,
                "labels":         labels,
                "subject_id":     subj_dir,
                "sampling_rates": sampling_rates,
            })

        logger.info(f"MultiPhysio-HRC filtered: loaded {len(results)} subjects")
        return results

    # Public API

    def load_all(self) -> List[Dict]:
        # Load every subject, using whichever mode was configured. Returns a
        # list of standardised subject dicts.
        if not os.path.isdir(self.data_dir):
            logger.error(f"Data directory not found: {self.data_dir}")
            logger.error(
                "Place the MultiPhysio-HRC dataset in: "
                f"{self.data_dir}"
            )
            return []

        if self.mode == "features":
            return self._load_feature_mode()
        elif self.mode == "filtered":
            return self._load_filtered_mode()
        else:
            raise ValueError(f"Unknown mode: {self.mode}. Use 'features' or 'filtered'.")

    def load_subject(self, subject_id: str) -> Optional[Dict]:
        # Load one subject by ID. Features mode only.
        all_subjects = self.load_all()
        for subj in all_subjects:
            if subj["subject_id"] == str(subject_id):
                return subj
        return None


# Utility

def _interpolate_labels(labels: np.ndarray, target_len: int) -> np.ndarray:
    # Resize a label array to target_len by nearest-neighbour interpolation.
    #
    # This is what broadcasts the questionnaire labels, which come one per task
    # or session, out to the number of signal windows.
    if len(labels) == target_len:
        return labels
    if len(labels) == 0:
        return np.zeros(target_len, dtype=np.int64)
    indices = np.round(np.linspace(0, len(labels) - 1, target_len)).astype(int)
    return labels[indices]
