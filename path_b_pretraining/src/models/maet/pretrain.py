"""
pretrain.py — Self-supervised masked-feature reconstruction for MAET
====================================================================
Path B (see pretrainedmodelapproach.md for the deferred Path A).

The SEED-VII inputs are already feature-engineered (310-dim DE EEG, 33-dim eye),
not raw signal — so off-the-shelf raw-EEG foundation models (LaBraM, BENDR, …)
do not drop in. Instead we pretrain the MAET *encoder* with a tabular masked
autoencoder objective on the pooled, unlabelled windows of all subjects, then
fine-tune per subject with the existing supervised pipeline.

This module wraps a standard ``MAET`` (built via ``build_maet``) and reuses its
``forward_encoder`` seam — the encoder weights it learns load straight back into
a fresh ``MAET`` via ``load_state_dict(strict=False)``, leaving the classifier
head freshly initialised.
"""

import torch
import torch.nn as nn

from src.models.maet.maet import build_maet


# Prefixes of the MAET parameters that constitute the ENCODER (everything up to
# and including ``self.norm``). Used both to export only encoder weights after
# pretraining and to freeze the encoder for linear-probe fine-tuning. Anything
# NOT matching these (fusion, head, head_eeg, head_eye, domain_classifier) is
# part of a task head and is intentionally excluded.
ENCODER_PREFIXES = (
    "eeg_transform.", "eye_transform.",
    "eeg_cls_token", "eye_cls_token",
    "eeg_pos_embed", "eye_pos_embed",
    "eeg_type_embed", "eye_type_embed",
    "blocks.", "norm.",
)


def is_encoder_key(key: str) -> bool:
    """True if a state_dict key belongs to the MAET encoder (not a task head)."""
    return any(key.startswith(p) for p in ENCODER_PREFIXES)


class MAETPretrainer(nn.Module):
    """Masked-feature autoencoder built around the MAET encoder.

    forward(masked_eeg, masked_eye) -> (recon_eeg (B,310), recon_eye (B,33))

    The encoder is exercised in multimodal mode so the Mixture block (cross-modal
    FFN) is pretrained too. Per-modality token groups are mean-pooled into a
    single vector that a linear head maps back to the full feature dimension.
    """

    def __init__(self, config: dict):
        super().__init__()
        self.maet = build_maet(config)

        model_cfg = config.get("model", {})
        embed_dim = model_cfg.get("embed_dim", 64)
        self.eeg_dim = model_cfg.get("eeg_dim", 310)
        self.eye_dim = model_cfg.get("eye_dim", 33)
        # Index where the eye token group begins in the multimodal sequence:
        # [eeg_cls, eeg×v, eye_cls, eye×v]  ->  eye group starts at eeg_seq_len+1.
        self.eye_start = self.maet.eeg_seq_len + 1

        self.recon_eeg = nn.Linear(embed_dim, self.eeg_dim)
        self.recon_eye = nn.Linear(embed_dim, self.eye_dim)

    def forward(self, eeg, eye):
        x, _ = self.maet.forward_encoder(eeg=eeg, eye=eye)   # (B, 2v+2, d_e)
        eeg_feat = x[:, : self.eye_start].mean(dim=1)        # pool eeg cls+views
        eye_feat = x[:, self.eye_start :].mean(dim=1)        # pool eye cls+views
        return self.recon_eeg(eeg_feat), self.recon_eye(eye_feat)

    def encoder_state_dict(self):
        """State dict of just the encoder weights, keyed exactly as in MAET so it
        loads via ``MAET.load_state_dict(..., strict=False)``."""
        return {
            k: v.detach().cpu()
            for k, v in self.maet.state_dict().items()
            if is_encoder_key(k)
        }
