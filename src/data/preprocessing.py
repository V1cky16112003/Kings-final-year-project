# The preprocessing pipeline shared by every physiological signal dataset:
# bandpass filtering, normalisation, resampling and sliding-window segmentation.

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import signal as scipy_signal

logger = logging.getLogger(__name__)


class Preprocessor:
    # Configurable preprocessing pipeline for the physiological signals.

    DEFAULT_FILTERS = {
        "ECG":  {"low": 0.5,  "high": 40.0},
        "EDA":  {"low": 0.05, "high": 5.0},
        "BVP":  {"low": 0.5,  "high": 8.0},
        "EMG":  {"low": 20.0, "high": 450.0},
        "RESP": {"low": 0.1,  "high": 0.5},
        "EEG":  {"low": 0.5,  "high": 45.0},
        "TEMP": None,
        "GSR":  {"low": 0.05, "high": 5.0},
    }

    def __init__(
        self,
        normalisation: str = "zscore",
        window_size_sec: float = 5.0,
        window_overlap: float = 0.5,
        target_sr: Optional[int] = None,
        filter_signals: bool = True,
    ):
        self.normalisation = normalisation
        self.window_size_sec = window_size_sec
        self.window_overlap = window_overlap
        self.target_sr = target_sr
        self.filter_signals = filter_signals

    def bandpass_filter(
        self, data: np.ndarray, sampling_rate: int,
        low: float, high: float, order: int = 4,
    ) -> np.ndarray:
        # Apply a Butterworth bandpass filter.
        nyquist = sampling_rate / 2.0
        low_n = max(low / nyquist, 0.001)
        high_n = min(high / nyquist, 0.999)
        if low_n >= high_n:
            return data
        b, a = scipy_signal.butter(order, [low_n, high_n], btype="band")
        try:
            return scipy_signal.filtfilt(b, a, data, axis=0).astype(np.float32)
        except ValueError:
            return data

    def filter_signal(self, data: np.ndarray, modality: str, sampling_rate: int) -> np.ndarray:
        # Pick the bandpass appropriate to this modality and apply it.
        base_mod = modality.split("_")[-1].upper()
        fp = self.DEFAULT_FILTERS.get(base_mod, None)
        if fp is None:
            return data
        return self.bandpass_filter(data, sampling_rate, fp["low"], fp["high"])

    def normalise(self, data: np.ndarray) -> np.ndarray:
        # Normalise with whichever method the config selected.
        if self.normalisation == "zscore":
            mean = np.mean(data, axis=0, keepdims=True)
            std = np.std(data, axis=0, keepdims=True)
            std[std < 1e-8] = 1.0
            return ((data - mean) / std).astype(np.float32)
        elif self.normalisation == "minmax":
            dmin = np.min(data, axis=0, keepdims=True)
            dmax = np.max(data, axis=0, keepdims=True)
            dr = dmax - dmin
            dr[dr < 1e-8] = 1.0
            return ((data - dmin) / dr).astype(np.float32)
        elif self.normalisation == "robust":
            median = np.median(data, axis=0, keepdims=True)
            iqr = np.percentile(data, 75, axis=0, keepdims=True) - np.percentile(data, 25, axis=0, keepdims=True)
            iqr[iqr < 1e-8] = 1.0
            return ((data - median) / iqr).astype(np.float32)
        return data

    def resample(self, data: np.ndarray, original_sr: int, target_sr: int) -> np.ndarray:
        # Resample the signal to the target rate.
        if original_sr == target_sr:
            return data
        n = int(len(data) * target_sr / original_sr)
        return scipy_signal.resample(data, n, axis=0).astype(np.float32)

    def segment_windows(
        self, data: np.ndarray, sampling_rate: int,
        labels: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        # Cut the data into overlapping sliding windows.
        ws = int(self.window_size_sec * sampling_rate)
        step = max(int(ws * (1.0 - self.window_overlap)), 1)
        n = data.shape[0]
        if n < ws:
            return np.array([]), None

        starts = list(range(0, n - ws + 1, step))
        windows = np.array([data[s:s + ws] for s in starts], dtype=np.float32)

        win_labels = None
        if labels is not None:
            win_labels = []
            for s in starts:
                wl = labels[s:s + ws]
                vals, counts = np.unique(wl, return_counts=True)
                win_labels.append(vals[np.argmax(counts)])
            win_labels = np.array(win_labels, dtype=np.int64)

        return windows, win_labels

    def process_signal(
        self, data: np.ndarray, modality: str, sampling_rate: int,
        labels: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        # The full pipeline, in order: filter, resample, normalise, segment.
        processed = data.copy()

        if self.filter_signals:
            processed = self.filter_signal(processed, modality, sampling_rate)

        effective_sr = sampling_rate
        if self.target_sr and sampling_rate != self.target_sr:
            if labels is not None:
                labels = np.round(
                    self.resample(labels.astype(np.float32), sampling_rate, self.target_sr)
                ).astype(np.int64)
            processed = self.resample(processed, sampling_rate, self.target_sr)
            effective_sr = self.target_sr

        processed = self.normalise(processed)
        return self.segment_windows(processed, effective_sr, labels)

    def process_subject(self, subject_data: Dict) -> Dict:
        # Run every signal belonging to one subject through the pipeline.
        signals = subject_data["signals"]
        sampling_rates = subject_data["sampling_rates"]
        labels = subject_data.get("labels", None)

        processed_signals = {}
        processed_labels = None

        for modality, data in signals.items():
            sr = sampling_rates.get(modality, 128)

            # Determine per-sample labels for this modality
            mod_labels = None
            if isinstance(labels, np.ndarray) and labels.ndim == 1:
                if len(labels) != len(data):
                    mod_labels = np.round(
                        self.resample(labels.astype(np.float32), len(labels), len(data))
                    ).astype(np.int64)
                else:
                    mod_labels = labels

            windows, win_labels = self.process_signal(data, modality, sr, mod_labels)
            if len(windows) > 0:
                processed_signals[modality] = windows
                if win_labels is not None and processed_labels is None:
                    processed_labels = win_labels

        return {
            "signals": processed_signals,
            "labels": processed_labels,
            "subject_id": subject_data["subject_id"],
        }
