# Intensity-Aware MAET: the canonical MAET with an optional auxiliary
# intensity head bolted on.
import torch
import torch.nn as nn
from src.models.maet import MAET

class IAMAET(MAET):
    def __init__(self, *args, aux_intensity=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.aux_intensity = aux_intensity
        if aux_intensity:
            d = self.head.in_features  # embed_dim
            self.intensity_head = nn.Sequential(
                nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1)
            )

    def forward(self, eeg=None, eye=None, alpha_=0):
        x, modality_type = self.forward_encoder(eeg, eye)
        if modality_type is None:  # multimodal
            eeg_cls = x[:, 0]
            eye_cls = x[:, self.eeg_seq_len + 1]
            fused = self.fusion(eeg_cls, eye_cls)
        elif modality_type == "eeg":
            fused = self.fc_norm(x.mean(1)) if hasattr(self, "fc_norm") else x[:, 0]
        else:
            fused = self.fc_norm(x.mean(1)) if hasattr(self, "fc_norm") else x[:, 0]
        logits = self.head(fused)
        out = {"logits": logits, "probs": logits.softmax(dim=-1)}
        if self.aux_intensity:
            out["intensity"] = self.intensity_head(fused).squeeze(-1)
        return out

def build_ia_maet(config, aux_intensity=True):
    # Mirrors build_maet's kwargs exactly. Keep the two in step, otherwise the
    # IA variant stops being a like-for-like comparison.
    m = config.get("model", {})
    d = config.get("dataset", {})
    return IAMAET(
        eeg_dim=m.get("eeg_dim", 310),
        eye_dim=m.get("eye_dim", 33),
        num_classes=d.get("num_classes", m.get("num_classes", 7)),
        embed_dim=m.get("embed_dim", 64),
        depth=m.get("depth", 3),
        eeg_seq_len=m.get("num_views", 5),
        eye_seq_len=m.get("num_views", 5),
        num_heads=m.get("num_heads", 4),
        mlp_ratio=m.get("mlp_ratio", 4.0),
        qkv_bias=m.get("qkv_bias", True),
        drop_rate=m.get("dropout", 0.0),
        attn_drop_rate=m.get("attn_drop", 0.0),
        drop_path_rate=m.get("drop_path_rate", 0.0),
        layer_scale_init_values=m.get("layer_scale_init_values", 0.1),
        mixffn_start_layer_index=m.get("mixffn_start_layer_index", 2),
        aux_intensity=aux_intensity,
    )
