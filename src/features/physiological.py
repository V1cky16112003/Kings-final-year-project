# Feature extraction for the physiological signals and for EEG.

import logging
from typing import Dict
import numpy as np
from scipy import signal as scipy_signal
from scipy.stats import kurtosis, skew

logger = logging.getLogger(__name__)


class PhysiologicalFeatureExtractor:
    # Time and frequency domain features for the peripheral signals.

    def __init__(self, sampling_rate=128):
        self.sampling_rate = sampling_rate

    def time_domain_features(self, data):
        return {
            "mean": float(np.mean(data)), "std": float(np.std(data)),
            "min": float(np.min(data)), "max": float(np.max(data)),
            "rms": float(np.sqrt(np.mean(data ** 2))),
            "skewness": float(skew(data)), "kurtosis": float(kurtosis(data)),
            "zcr": float(np.sum(np.abs(np.diff(np.sign(data))) > 0) / len(data)),
        }

    def frequency_domain_features(self, data):
        nperseg = min(len(data), 256)
        freqs, psd = scipy_signal.welch(data, fs=self.sampling_rate, nperseg=nperseg)
        total = np.sum(psd)
        bands = {"vlf": (0.003, 0.04), "lf": (0.04, 0.15), "hf": (0.15, 0.4)}
        features = {
            "total_power": float(total),
            "dominant_freq": float(freqs[np.argmax(psd)] if total > 0 else 0),
        }
        for name, (lo, hi) in bands.items():
            features[f"power_{name}"] = float(np.sum(psd[(freqs >= lo) & (freqs <= hi)]))
        return features

    def extract_all(self, data, modality):
        f = {**self.time_domain_features(data), **self.frequency_domain_features(data)}
        return {f"{modality}_{k}": v for k, v in f.items()}


class EEGFeatureExtractor:
    # Band power, differential entropy and asymmetry, for EEG.

    BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13),
             "beta": (13, 30), "gamma": (30, 45)}

    def __init__(self, sampling_rate=1000, channel_names=None):
        self.sampling_rate = sampling_rate
        self.channel_names = channel_names or []

    def differential_entropy(self, data, band):
        nyq = self.sampling_rate / 2.0
        lo, hi = max(band[0] / nyq, 0.001), min(band[1] / nyq, 0.999)
        if lo >= hi: return 0.0
        try:
            b, a = scipy_signal.butter(4, [lo, hi], btype="band")
            filtered = scipy_signal.filtfilt(b, a, data)
            v = np.var(filtered)
            return float(0.5 * np.log(2 * np.pi * np.e * v)) if v > 0 else 0.0
        except Exception:
            return 0.0

    def extract_node_features(self, multi_ch_data):
        # DE features per channel, (num_channels, 5), shaped for the GCN input.
        n_ch = multi_ch_data.shape[0]
        features = np.zeros((n_ch, len(self.BANDS)), dtype=np.float32)
        for ch in range(n_ch):
            for b, (band_name, freq_range) in enumerate(self.BANDS.items()):
                features[ch, b] = self.differential_entropy(multi_ch_data[ch], freq_range)
        return features
