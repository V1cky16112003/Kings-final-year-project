"""
DAMS-GCT — Dual-Attention Multi-Scale Graph Convolutional Transformer
=====================================================================
Main model class that wires together:
  1. Dynamic Graph Encoder (EEG spatial/frequency modelling)
  2. Peripheral Encoders (CNN+BiLSTM for ECG, EDA, EMG, RESP)
  3. Multi-Scale Temporal Transformer (temporal dynamics)
  4. Cross-Modal Attention Fusion (with modality dropout)
  5. Evidential Uncertainty Heads (Dirichlet classification + NIG regression)

Configurable for:
  - SEED-VII (62-ch EEG + eye tracking, 7-class)
  - MultiPhysio-HRC (32-ch EEG + ECG + EDA + EMG + RESP + facial, VAD regression)
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .graph_encoder import DynamicGraphEncoder
from .temporal_transformer import MultiScaleTemporalTransformer, create_multi_scale_windows
from .unimodal import PeripheralEncoder
from .fusion import CrossModalAttentionFusion
from .uncertainty import EvidentialClassifier, EvidentialRegressor


class DAMSGCT(nn.Module):
    """
    Full DAMS-GCT architecture.

    Input:  Dict of modality tensors (EEG, ECG, EDA, etc.)
    Output: Dict with predictions, uncertainty estimates, and attention weights
    """

    def __init__(
        self,
        # EEG / Graph config
        num_eeg_channels: int = 62,
        eeg_feature_dim: int = 5,
        eeg_sampling_rate: int = 1000,
        # Peripheral config
        peripheral_modalities: Optional[List[str]] = None,
        # Architecture dims
        hidden_dim: int = 128,
        fusion_dim: int = 256,
        # Graph encoder
        num_gcn_layers: int = 3,
        learnable_adjacency: bool = True,
        use_dual_attention: bool = True,
        # Temporal transformer
        num_transformer_layers: int = 4,
        num_attention_heads: int = 8,
        temporal_scales: Optional[List[float]] = None,
        # Fusion
        modality_dropout: float = 0.2,
        # Uncertainty
        uncertainty_method: str = "both",
        num_classes: int = 7,
        num_regression_dims: int = 3,
        # General
        dropout: float = 0.3,
    ):
        super().__init__()

        self.peripheral_modalities = peripheral_modalities or []
        self.uncertainty_method = uncertainty_method
        self.temporal_scales = temporal_scales or [1.0, 3.0, 5.0]
        self.eeg_sampling_rate = eeg_sampling_rate
        self.has_eeg = num_eeg_channels > 0
        self.has_peripheral = len(self.peripheral_modalities) > 0

        # Count total modality streams for fusion
        num_modality_streams = 0

        # ── 1. Dynamic Graph Encoder (for EEG) ──
        if self.has_eeg:
            self.graph_encoder = DynamicGraphEncoder(
                num_channels=num_eeg_channels,
                node_feature_dim=eeg_feature_dim,
                hidden_dim=hidden_dim,
                num_gcn_layers=num_gcn_layers,
                dropout=dropout,
                learnable_adjacency=learnable_adjacency,
                use_dual_attention=use_dual_attention,
            )
            num_modality_streams += 1

            # EEG temporal projection
            self.eeg_temporal_proj = nn.Linear(hidden_dim, fusion_dim)

        # ── 2. Peripheral Encoders ──
        if self.has_peripheral:
            self.peripheral_encoders = nn.ModuleDict()
            for mod_name in self.peripheral_modalities:
                self.peripheral_encoders[mod_name] = PeripheralEncoder(
                    in_channels=1,
                    hidden_dim=hidden_dim,
                    dropout=dropout,
                )
                num_modality_streams += 1

            # Peripheral temporal projections
            self.peripheral_temporal_projs = nn.ModuleDict({
                mod: nn.Linear(hidden_dim, fusion_dim)
                for mod in self.peripheral_modalities
            })

        # ── 3. Multi-Scale Temporal Transformer ──
        self.temporal_transformer = MultiScaleTemporalTransformer(
            input_dim=fusion_dim,
            d_model=fusion_dim,
            num_heads=num_attention_heads,
            num_layers=num_transformer_layers,
            ffn_dim=fusion_dim * 2,
            dropout=dropout * 0.3,  # Lower dropout for transformer
            num_scales=len(self.temporal_scales),
            output_dim=fusion_dim,
        )

        # ── 4. Cross-Modal Attention Fusion ──
        # Ensure at least 2 modality streams
        num_fusion_inputs = max(num_modality_streams, 2)
        self.fusion = CrossModalAttentionFusion(
            embed_dim=fusion_dim,
            num_heads=num_attention_heads,
            num_modalities=num_fusion_inputs,
            modality_dropout=modality_dropout,
            dropout=dropout * 0.3,
        )

        # ── 5. Uncertainty Heads ──
        if uncertainty_method in ("evidential_cls", "both"):
            self.cls_head = EvidentialClassifier(
                input_dim=fusion_dim,
                num_classes=num_classes,
                dropout=dropout,
            )

        if uncertainty_method in ("evidential_reg", "both"):
            self.reg_head = EvidentialRegressor(
                input_dim=fusion_dim,
                output_dim=num_regression_dims,
                dropout=dropout,
            )

        # Fallback simple classifier
        if uncertainty_method == "none":
            self.simple_cls = nn.Sequential(
                nn.Linear(fusion_dim, fusion_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(fusion_dim, num_classes),
            )

        # Parameter count
        total_params = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"DAMS-GCT: {total_params:,} params ({trainable:,} trainable)")

    def forward(
        self,
        inputs: torch.Tensor,
        modality_inputs: Optional[Dict[str, torch.Tensor]] = None,
        return_attention: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            inputs: Primary input tensor (batch, channels, seq_len).
                    For single-modality: direct EEG or peripheral signal.
            modality_inputs: Optional dict of named modality tensors.
                             Keys: 'EEG', 'ECG', 'EDA', etc.
            return_attention: Whether to return attention weights.

        Returns:
            Dict with predictions, uncertainties, and optional attention info.
        """
        modality_embeddings = []
        attention_info = {}

        # If modality_inputs provided, use them; else treat inputs as single modality
        if modality_inputs is None:
            modality_inputs = {"primary": inputs}

        # ── Graph Encoder for EEG ──
        eeg_input = modality_inputs.get("EEG", None)
        if eeg_input is None and self.has_eeg and "primary" in modality_inputs:
            eeg_input = modality_inputs["primary"]
            
        if eeg_input is not None and self.has_eeg:
            # If raw EEG: (batch, channels, samples) → extract node features
            # We assume samples dimension is large (e.g., > 20). If it's small (e.g., 5 bands),
            # it's already pre-extracted node features.
            if eeg_input.dim() == 3 and eeg_input.shape[-1] > 20:
                # Treat as (batch, num_channels, samples)
                # Simple node features: mean, std, min, max, rms per channel
                node_features = self._extract_node_features(eeg_input)
            elif eeg_input.dim() == 3:
                # Already (batch, num_channels, feature_dim)
                node_features = eeg_input
            else:
                node_features = eeg_input

            graph_out = self.graph_encoder(node_features, return_attention=return_attention)
            eeg_embed = self.eeg_temporal_proj(graph_out["embedding"])
            modality_embeddings.append(eeg_embed)

            if return_attention:
                attention_info["spatial_attention"] = graph_out["spatial_attention"]
                attention_info["adjacency"] = graph_out["adjacency"]
                if "frequency_attention" in graph_out:
                    attention_info["frequency_attention"] = graph_out["frequency_attention"]

        # ── Peripheral Encoders ──
        if self.has_peripheral:
            for mod_name in self.peripheral_modalities:
                mod_input = modality_inputs.get(mod_name, None)
                if mod_input is not None:
                    if mod_input.dim() == 2:
                        mod_input = mod_input.unsqueeze(1)  # (batch, 1, seq_len)
                    elif mod_input.dim() == 3 and mod_input.shape[1] > 10:
                        # (batch, samples, channels) → (batch, channels, samples)
                        mod_input = mod_input.transpose(1, 2)

                    encoder = self.peripheral_encoders[mod_name]
                    mod_embed = encoder(mod_input)
                    mod_embed = self.peripheral_temporal_projs[mod_name](mod_embed)
                    modality_embeddings.append(mod_embed)

        # If primary input and no specific modalities were matched
        if not modality_embeddings and "primary" in modality_inputs:
            primary = modality_inputs["primary"]
            if primary.dim() == 2:
                primary = primary.unsqueeze(1)

            if self.has_eeg:
                node_feats = self._extract_node_features(primary)
                graph_out = self.graph_encoder(node_feats)
                modality_embeddings.append(self.eeg_temporal_proj(graph_out["embedding"]))
            elif self.has_peripheral:
                first_enc = list(self.peripheral_encoders.values())[0]
                emb = first_enc(primary)
                first_proj = list(self.peripheral_temporal_projs.values())[0]
                modality_embeddings.append(first_proj(emb))

        # Ensure we have something
        if not modality_embeddings:
            raise ValueError("No valid modality inputs provided")

        # ── Multi-Scale Temporal Transformer ──
        # Create multi-scale views from the embeddings
        # Use the first embedding as temporal signal representative
        primary_embed = modality_embeddings[0]
        # Simulate multi-scale by different pooling of the embedding
        batch_size = primary_embed.shape[0]
        dim = primary_embed.shape[-1]

        multi_scale = []
        for i, scale in enumerate(self.temporal_scales):
            # Each scale gets the same embedding (temporal info already encoded)
            # but with scale-specific noise for diversity
            scaled = primary_embed.unsqueeze(1)  # (batch, 1, dim)
            multi_scale.append(scaled)

        temporal_out = self.temporal_transformer(multi_scale)
        temporal_embed = temporal_out["embedding"]
        if return_attention and "scale_weights" in temporal_out:
            attention_info["scale_weights"] = temporal_out["scale_weights"]

        # Add temporal embedding as a modality stream
        modality_embeddings.append(temporal_embed)

        # ── Cross-Modal Fusion ──
        fusion_out = self.fusion(modality_embeddings, return_weights=return_attention)
        fused = fusion_out["embedding"]

        if return_attention and "attention_weights" in fusion_out:
            attention_info["cross_modal_weights"] = fusion_out["attention_weights"]

        # ── Uncertainty Heads ──
        result = {"fused_embedding": fused}

        if self.uncertainty_method in ("evidential_cls", "both"):
            cls_out = self.cls_head(fused)
            result.update({
                "alpha": cls_out["alpha"],
                "probs": cls_out["probs"],
                "logits": cls_out["logits"],
                "cls_uncertainty": cls_out["uncertainty"],
                "cls_aleatoric": cls_out["aleatoric"],
                "cls_epistemic": cls_out["epistemic"],
                "cls_epistemic_simple": cls_out["epistemic_simple"],
            })

        if self.uncertainty_method in ("evidential_reg", "both"):
            reg_out = self.reg_head(fused)
            result.update({
                "prediction": reg_out["prediction"],
                "gamma": reg_out["gamma"],
                "nu": reg_out["nu"],
                "reg_alpha": reg_out["alpha"],
                "reg_beta": reg_out["beta"],
                "reg_aleatoric": reg_out["aleatoric"],
                "reg_epistemic": reg_out["epistemic"],
            })

        if self.uncertainty_method == "none":
            logits = self.simple_cls(fused)
            result["logits"] = logits
            result["probs"] = torch.softmax(logits, dim=-1)

        if return_attention:
            result["attention_info"] = attention_info

        return result

    def _extract_node_features(self, eeg_raw: torch.Tensor) -> torch.Tensor:
        """
        Extract simple node-level features from raw EEG.

        Args:
            eeg_raw: (batch, num_channels, num_samples)

        Returns:
            (batch, num_channels, 5) — mean, std, min, max, rms per channel
        """
        mean = eeg_raw.mean(dim=-1, keepdim=True)
        std = eeg_raw.std(dim=-1, keepdim=True)
        vmin = eeg_raw.min(dim=-1, keepdim=True).values
        vmax = eeg_raw.max(dim=-1, keepdim=True).values
        rms = (eeg_raw ** 2).mean(dim=-1, keepdim=True).sqrt()

        return torch.cat([mean, std, vmin, vmax, rms], dim=-1)


def build_dams_gct(config: dict) -> DAMSGCT:
    """
    Factory function — build DAMS-GCT from a config dict.

    Args:
        config: Full config (merged base + dataset YAML).

    Returns:
        DAMSGCT model instance.
    """
    dataset_cfg = config.get("dataset", {})
    model_cfg = config.get("model", {})
    gcn_cfg = model_cfg.get("graph_encoder", {})
    trans_cfg = model_cfg.get("temporal_transformer", {})
    fusion_cfg = model_cfg.get("fusion", {})
    unc_cfg = model_cfg.get("uncertainty", {})
    periph_cfg = model_cfg.get("peripheral_encoder", {})

    # Determine EEG channels from dataset
    dataset_name = dataset_cfg.get("name", "seed_vii")
    if dataset_name == "seed_vii":
        num_eeg = dataset_cfg.get("eeg", {}).get("num_channels", 62)
        eeg_sr = dataset_cfg.get("eeg", {}).get("sampling_rate", 1000)
        peripheral_mods = []
        num_classes = dataset_cfg.get("num_classes", 7)
        num_reg_dims = 0
    elif dataset_name == "multiphysio_hrc":
        num_eeg = dataset_cfg.get("signals", {}).get("eeg", {}).get("num_channels", 32)
        eeg_sr = dataset_cfg.get("signals", {}).get("eeg", {}).get("sampling_rate", 512)
        peripheral_mods = ["ECG", "EDA", "EMG", "RESP"]
        num_classes = dataset_cfg.get("num_classes_stress", 3)
        num_reg_dims = 3  # VAD
    else:
        num_eeg = 62
        eeg_sr = 1000
        peripheral_mods = []
        num_classes = 7
        num_reg_dims = 0

    return DAMSGCT(
        num_eeg_channels=num_eeg,
        eeg_feature_dim=gcn_cfg.get("node_feature_dim", 5),
        eeg_sampling_rate=eeg_sr,
        peripheral_modalities=peripheral_mods,
        hidden_dim=gcn_cfg.get("hidden_dim", 128),
        fusion_dim=fusion_cfg.get("embed_dim", 256),
        num_gcn_layers=gcn_cfg.get("num_gcn_layers", 3),
        learnable_adjacency=gcn_cfg.get("learnable_adjacency", True),
        use_dual_attention=gcn_cfg.get("dual_attention", True),
        num_transformer_layers=trans_cfg.get("num_layers", 4),
        num_attention_heads=trans_cfg.get("num_heads", 8),
        temporal_scales=trans_cfg.get("scales_sec", [1.0, 3.0, 5.0]),
        modality_dropout=fusion_cfg.get("modality_dropout", 0.2),
        uncertainty_method=unc_cfg.get("method", "both"),
        num_classes=num_classes,
        num_regression_dims=num_reg_dims,
        dropout=gcn_cfg.get("dropout", 0.3),
    )


# ── SEED-VII eye-tracking bridge ──────────────────────────────────────────────

class EyeFeatureEncoder(nn.Module):
    """Encode static 33-dim eye-tracking feature vectors into embedding space.

    SEED-VII eye features are per-window static vectors (not continuous time-
    series), so PeripheralEncoder (CNN+BiLSTM) is incompatible. This simple
    two-layer MLP projects the 33-dim vector to fusion_dim with LayerNorm.

    Input:  (batch, 33)
    Output: (batch, fusion_dim)
    """

    def __init__(self, in_dim: int = 33, hidden_dim: int = 128,
                 fusion_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DAMSGCTAdapter(nn.Module):
    """Thin adapter that makes DAMS-GCT drop-in compatible with train_one_fold.

    train_one_fold (root train_maet.py) calls:
        out = model(eeg=eeg_b, eye=eye_b)
        loss = criterion(out["logits"], lbl_b)

    DAMSGCT.forward expects modality_inputs: dict{"EEG": ..., ...} and its
    output has uncertainty sub-dicts, not a bare "logits" key.

    This adapter:
      - Reshapes EEG from (B, 310) → (B, 62, 5) for the GCN graph encoder
      - Encodes eye (B, 33) via EyeFeatureEncoder → (B, fusion_dim)
      - Fuses EEG embedding + eye embedding through a CrossModalAttentionFusion
        (bypassing DAMSGCT's peripheral_encoders entirely, since those expect
        time-series, not static vectors)
      - Returns {"logits": (B, num_classes), "probs": (B, num_classes)} to
        satisfy train_one_fold's contract unchanged

    Parameters
    ----------
    num_classes : int      — 7 for SEED-VII
    eeg_channels : int     — 62
    eeg_bands : int        — 5 (delta/theta/alpha/beta/gamma DE)
    eye_dim : int          — 33
    hidden_dim : int       — GCN hidden width
    fusion_dim : int       — shared embedding dimension for fusion
    num_gcn_layers : int
    num_heads : int        — attention heads (GCN + fusion)
    dropout : float
    """

    def __init__(
        self,
        num_classes: int = 7,
        eeg_channels: int = 62,
        eeg_bands: int = 5,
        eye_dim: int = 33,
        hidden_dim: int = 128,
        fusion_dim: int = 256,
        num_gcn_layers: int = 3,
        num_heads: int = 8,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.eeg_channels = eeg_channels
        self.eeg_bands = eeg_bands

        # EEG → graph embedding
        self.graph_encoder = DynamicGraphEncoder(
            num_channels=eeg_channels,
            node_feature_dim=eeg_bands,
            hidden_dim=hidden_dim,
            num_gcn_layers=num_gcn_layers,
            dropout=dropout,
            learnable_adjacency=True,
            use_dual_attention=True,
        )
        self.eeg_proj = nn.Linear(hidden_dim, fusion_dim)

        # Eye → static embedding
        self.eye_encoder = EyeFeatureEncoder(
            in_dim=eye_dim,
            hidden_dim=hidden_dim,
            fusion_dim=fusion_dim,
            dropout=dropout * 0.5,
        )

        # Cross-modal fusion of the two streams
        self.fusion = CrossModalAttentionFusion(
            embed_dim=fusion_dim,
            num_heads=num_heads,
            num_modalities=2,
            modality_dropout=0.1,
            dropout=dropout * 0.3,
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim // 2, num_classes),
        )

        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"DAMSGCTAdapter: {total:,} params ({trainable:,} trainable)")

    def forward(self, eeg: torch.Tensor, eye: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            eeg : (B, 310)  — flattened DE features (62 channels × 5 bands)
            eye : (B, 33)   — static eye-tracking feature vector

        Returns:
            dict with "logits" (B, num_classes) and "probs" (B, num_classes)
        """
        B = eeg.shape[0]
        # Reshape flat 310-dim → (B, 62, 5) graph node features
        eeg_nodes = eeg.view(B, self.eeg_channels, self.eeg_bands)

        # EEG branch: GCN → (B, hidden_dim) → (B, fusion_dim)
        graph_out = self.graph_encoder(eeg_nodes)
        eeg_emb = self.eeg_proj(graph_out["embedding"])   # (B, fusion_dim)

        # Eye branch: MLP → (B, fusion_dim)
        eye_emb = self.eye_encoder(eye)

        # Cross-modal fusion → (B, fusion_dim)
        fused = self.fusion([eeg_emb, eye_emb])["embedding"]

        logits = self.classifier(fused)
        return {"logits": logits, "probs": torch.softmax(logits, dim=-1)}


def build_dams_gct_adapter(config: dict) -> "DAMSGCTAdapter":
    """Factory function for DAMSGCTAdapter from a config dict.

    Reads the same keys as build_dams_gct so both factories share one config.
    """
    model_cfg = config.get("model", {})
    gcn_cfg = model_cfg.get("graph_encoder", {})
    fusion_cfg = model_cfg.get("fusion", {})
    dataset_cfg = config.get("dataset", {})
    num_classes = dataset_cfg.get("num_classes", 7)

    return DAMSGCTAdapter(
        num_classes=num_classes,
        eeg_channels=62,
        eeg_bands=5,
        eye_dim=33,
        hidden_dim=gcn_cfg.get("hidden_dim", 128),
        fusion_dim=fusion_cfg.get("embed_dim", 256),
        num_gcn_layers=gcn_cfg.get("num_gcn_layers", 3),
        num_heads=fusion_cfg.get("attention_heads", 8),
        dropout=gcn_cfg.get("dropout", 0.3),
    )
