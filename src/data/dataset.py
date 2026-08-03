# The unified PyTorch Dataset.
#
# Wraps the preprocessed physiological data and handles the stacking of
# multiple modalities, the LOSO cross-validation splits, mixup augmentation,
# and class weighting for when the data is imbalanced.

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class PhysioEmotionDataset(Dataset):
    # PyTorch Dataset for physiological emotion recognition.
    #
    # Each sample is {'features': Tensor, 'label': int, 'subject_id': str}.

    def __init__(
        self,
        processed_subjects: List[Dict],
        modalities: Optional[List[str]] = None,
        transform=None,
        mixup_alpha: float = 0.0,
    ):
        self.transform = transform
        self.mixup_alpha = mixup_alpha
        self.samples: List = []
        self.labels: List = []
        self.scores: List = []          # continuous self-report scores (SEED-VII)
        self.subject_ids: List = []


        for subj in processed_subjects:
            signals = subj["signals"]
            labels = subj.get("labels", None)
            scores = subj.get("scores", None)      # continuous intensity (SEED-VII)
            subject_id = subj["subject_id"]

            if not signals or labels is None:
                continue

            available = list(signals.keys())
            use_mods = modalities if modalities else available
            use_mods = [m for m in use_mods if m in available]

            if not use_mods:
                continue

            n_windows = min(signals[m].shape[0] for m in use_mods)
            if isinstance(labels, np.ndarray):
                n_windows = min(n_windows, len(labels))

            for i in range(n_windows):
                feature_list = []
                for m in use_mods:
                    feat = signals[m][i]  # shape varies by modality
                    if feat.ndim == 1:
                        # Raw 1-D signal → add channel dim → (1, T)
                        feat = feat[np.newaxis, :]
                    elif feat.ndim == 2:
                        # Could be (62, 5) node features (SEED-VII EEG)
                        # or (channels, T) raw windows.
                        # Heuristic: if second dim is ≤ 16 treat as (nodes, features)
                        # and keep as-is; otherwise treat as (channels, T).
                        pass  # keep (62, 5) or (channels, T) unmodified
                    feature_list.append(feat)

                # Stack modalities: keep node-feature matrices separate so the
                # model can index them individually via modality_inputs.
                # For single-modality (e.g. pure SEED-VII EEG), features = (62,5).
                if len(feature_list) == 1:
                    features = feature_list[0]
                else:
                    # Flatten and concatenate only if all are 1-D or 2-D row arrays
                    try:
                        features = np.concatenate(
                            [f.reshape(f.shape[0], -1) if f.ndim == 2 else f[np.newaxis]
                             for f in feature_list], axis=0
                        )
                    except Exception:
                        features = feature_list[0]  # fallback

                label = int(labels[i]) if isinstance(labels, np.ndarray) else labels
                if label < 0:
                    continue

                score = float(scores[i]) if (scores is not None and i < len(scores)) else float("nan")

                self.samples.append(features)
                self.labels.append(label)
                self.scores.append(score)
                self.subject_ids.append(subject_id)


        self.samples = [torch.tensor(np.array(s), dtype=torch.float32) for s in self.samples]
        self.labels  = torch.tensor(self.labels, dtype=torch.long)
        self.scores  = torch.tensor(
            [0.0 if (s != s) else s for s in self.scores],  # NaN → 0
            dtype=torch.float32
        )


        logger.info(
            f"PhysioEmotionDataset: {len(self)} samples, "
            f"{len(set(self.subject_ids))} subjects, "
            f"{len(torch.unique(self.labels))} classes"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        features = self.samples[idx]
        label = self.labels[idx]

        # Mixup augmentation
        if self.mixup_alpha > 0 and self.training_mode:
            features, label = self._mixup(features, label)

        if self.transform:
            features = self.transform(features)

        return {
            "features":   features,
            "label":      label,
            "score":      self.scores[idx],
            "subject_id": self.subject_ids[idx],
        }


    def _mixup(
        self, features: torch.Tensor, label: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Apply mixup augmentation.
        lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)
        idx2 = np.random.randint(0, len(self))
        features2 = self.samples[idx2]
        label2 = self.labels[idx2]

        # Size-match via truncation/padding
        min_len = min(features.shape[-1], features2.shape[-1])
        features = features[..., :min_len]
        features2 = features2[..., :min_len]

        mixed = lam * features + (1 - lam) * features2
        # For hard labels, keep the dominant one
        mixed_label = label if lam > 0.5 else label2
        return mixed, mixed_label

    @property
    def training_mode(self):
        return getattr(self, "_training", False)

    def train(self):
        self._training = True
        return self

    def eval(self):
        self._training = False
        return self

    def get_class_distribution(self) -> Dict[int, int]:
        unique, counts = torch.unique(self.labels, return_counts=True)
        return {int(u): int(c) for u, c in zip(unique, counts)}

    def get_class_weights(self) -> torch.Tensor:
        # Inverse-frequency class weights, so training stays balanced.
        dist = self.get_class_distribution()
        total = sum(dist.values())
        n_cls = max(dist.keys()) + 1
        weights = torch.ones(n_cls)
        for cls, count in dist.items():
            weights[cls] = total / (n_cls * count)
        return weights


def get_loso_splits(
    processed_subjects: List[Dict],
    modalities: Optional[List[str]] = None,
    transform=None,
    mixup_alpha: float = 0.0,
) -> List[Tuple[PhysioEmotionDataset, PhysioEmotionDataset]]:
    # Build the leave-one-subject-out cross-validation splits.
    subject_ids = [s["subject_id"] for s in processed_subjects]
    unique_subjects = sorted(set(subject_ids), key=str)

    splits = []
    for test_subj in unique_subjects:
        train_data = [s for s in processed_subjects if s["subject_id"] != test_subj]
        test_data = [s for s in processed_subjects if s["subject_id"] == test_subj]

        train_ds = PhysioEmotionDataset(
            train_data, modalities=modalities, transform=transform,
            mixup_alpha=mixup_alpha,
        )
        test_ds = PhysioEmotionDataset(
            test_data, modalities=modalities, transform=transform,
        )

        train_ds.train()
        test_ds.eval()

        logger.info(
            f"LOSO fold: test={test_subj} | "
            f"train={len(train_ds)}, test={len(test_ds)}"
        )
        splits.append((train_ds, test_ds))

    return splits
