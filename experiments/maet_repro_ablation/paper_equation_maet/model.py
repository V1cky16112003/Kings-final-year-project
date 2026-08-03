# The paper-equation MAET variant.
#
# A separate model variant for the reproducibility ablation. It is identical to
# the official MAET in src/models/maet/ apart from five things the paper's
# equations specify but the official GitHub code does not implement:
#
#     1. Multi-view embedding: v independent linear projections and one shared
#        sigmoid gate (paper Eqs. 1-3), rather than one shared projection and v
#        gates.
#     2. Attention scale of 1 / sqrt(embed_dim) (paper Eq. 5), rather than the
#        official head_dim ** -0.5.
#     3. LayerScale off, so plain residuals. The gamma_1/gamma_2 layer-scale
#        trick never appears in the paper.
#     4. Stochastic depth and DropPath off.
#     5. Dropout and attention dropout off unless explicitly overridden.
#
# Everything else is imported verbatim from the official package and never
# edited: the CLS tokens, the type and positional embeddings, the
# Adaptive+Mixture block routing, the attention-based CLS fusion, the
# classification heads, the weight init. That is what lets the ablation isolate
# exactly the five differences above and nothing else.

import math

import torch
import torch.nn as nn
from functools import partial
from timm.models.layers import trunc_normal_

# Reused verbatim from the official, read-only MAET package.
from src.models.maet.transformer_blocks import Block
from src.models.maet.maet import Fusion

from experiments.maet_repro_ablation.paper_equation_maet.embedding import (
    PaperMultiViewEmbedding,
)
from experiments.maet_repro_ablation.paper_equation_maet.band_attention import (
    BandChannelSEGate,
)
from experiments.maet_repro_ablation.paper_equation_maet.band_graph import (
    BandGraphTokenizer,
)


class PaperEquationMAET(nn.Module):
    # MAET carrying the five paper-equation changes listed at the top of the file.

    def __init__(
        self,
        eeg_dim=310,
        eye_dim=33,
        num_classes=7,
        embed_dim=64,
        depth=3,
        num_views=5,
        num_heads=4,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_rate=0.0,            # disabled unless explicitly overridden
        attn_drop_rate=0.0,       # disabled unless explicitly overridden
        drop_path_rate=0.0,       # stochastic depth disabled
        layer_scale_init_values=None,  # LayerScale disabled -> plain residuals
        mixffn_start_layer_index=2,
        norm_layer=nn.LayerNorm,
        use_abs_pos_emb=False,
        use_band_se=False,        # Feature B: spectral-spatial band-channel SE gate
        se_reduction=2,
        se_num_bands=5,
        se_num_channels=62,
        use_band_graph=False,     # Feature C: per-band spatial GNN tokenizer
        bg_gcn_hidden=64,
        bg_num_bands=5,
        bg_num_channels=62,
        bg_locs_path=None,
        bg_channel_names=None,
    ):
        super().__init__()
        self.use_abs_pos_emb = use_abs_pos_emb
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)

        # Feature B (council decision, 12 Jul 2026): near-identity-init SE gate
        # over (band, channel) applied to raw EEG DE features before embedding.
        # No-op at init -> preserves the reproduced 71.45% leaky baseline as a
        # clean ablation starting point. See band_attention.py for rationale.
        self.band_se = (
            BandChannelSEGate(
                num_bands=se_num_bands,
                num_channels=se_num_channels,
                reduction=se_reduction,
            )
            if use_band_se
            else None
        )

        # Feature C (16 Jul 2026): per-band spatial GNN tokenizer.
        # Replaces eeg_transform entirely when enabled, outputs (B,5,embed_dim)
        # matching eeg_seq_len=num_views=5 so nothing downstream changes.
        self.band_graph = (
            BandGraphTokenizer(
                num_bands=bg_num_bands,
                num_channels=bg_num_channels,
                embed_dim=embed_dim,
                gcn_hidden=bg_gcn_hidden,
                locs_path=bg_locs_path,
                channel_names=bg_channel_names,
            )
            if use_band_graph
            else None
        )

        # Paper-equation attention scale = 1 / sqrt(embed_dim) (Eq. 5).
        # Passed to every Block -> Attention; the official Attention honours an
        # explicit qk_scale and only falls back to head_dim ** -0.5 when None.
        qk_scale = 1.0 / math.sqrt(embed_dim)

        # Multi-View Embedding modules (paper Eqs. 1-3).
        self.eeg_transform = PaperMultiViewEmbedding(eeg_dim, embed_dim, num_views)
        self.eye_transform = PaperMultiViewEmbedding(eye_dim, embed_dim, num_views)

        self.eeg_seq_len = num_views
        self.eye_seq_len = num_views
        self.num_heads = num_heads
        self.mixffn_start_layer_index = mixffn_start_layer_index

        self.eeg_cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.eye_cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        self.eeg_pos_embed = nn.Parameter(torch.zeros(1, num_views + 1, embed_dim)) if not use_abs_pos_emb else None
        self.eye_pos_embed = nn.Parameter(torch.zeros(1, num_views + 1, embed_dim)) if not use_abs_pos_emb else None
        self.pos_drop = nn.Dropout(p=drop_rate)

        self.eeg_type_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.eye_type_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Stochastic depth disabled -> all DropPath rates are 0.
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,                       # 1/sqrt(embed_dim)
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                with_mixffn=(i >= mixffn_start_layer_index),
                layer_scale_init_values=layer_scale_init_values,  # None -> 1.0
                max_text_len=num_views + 1,
                prompt=False,
            )
            for i in range(depth)
        ])

        self.norm = norm_layer(embed_dim)

        self.fusion = Fusion(embed_dim)
        self.head     = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        self.head_eeg = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        self.head_eye = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        if self.eeg_pos_embed is not None:
            trunc_normal_(self.eeg_pos_embed, std=0.02)
        if self.eye_pos_embed is not None:
            trunc_normal_(self.eye_pos_embed, std=0.02)
        trunc_normal_(self.eeg_cls_token, std=0.02)
        trunc_normal_(self.eye_cls_token, std=0.02)
        trunc_normal_(self.eeg_type_embed, std=0.02)
        trunc_normal_(self.eye_type_embed, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, eeg, eye):
        if eeg is not None:
            if self.band_se is not None:
                eeg = self.band_se(eeg)
            if self.band_graph is not None:
                eeg = self.band_graph(eeg)   # (B,310) -> (B,5,embed_dim), replaces eeg_transform
            else:
                eeg = self.eeg_transform(eeg)
            eeg_cls_tokens = self.eeg_cls_token.expand(eeg.size(0), -1, -1)
        if eye is not None:
            eye = self.eye_transform(eye)
            eye_cls_tokens = self.eye_cls_token.expand(eye.size(0), -1, -1)

        if eye is None:
            x = torch.cat((eeg_cls_tokens, eeg), dim=1)
            modality_type = "eeg"
            x = x + self.eeg_type_embed.expand(x.size(0), x.size(1), -1)
            if self.eeg_pos_embed is not None:
                x = x + self.eeg_pos_embed.expand(x.size(0), -1, -1)
        elif eeg is None:
            x = torch.cat((eye_cls_tokens, eye), dim=1)
            modality_type = "eye"
            x = x + self.eye_type_embed.expand(x.size(0), x.size(1), -1)
            if self.eye_pos_embed is not None:
                x = x + self.eye_pos_embed.expand(x.size(0), -1, -1)
        else:
            x = torch.cat((eeg_cls_tokens, eeg, eye_cls_tokens, eye), dim=1)
            modality_type = None
            x = x + torch.cat([
                self.eeg_type_embed.expand(x.size(0), self.eeg_seq_len + 1, -1),
                self.eye_type_embed.expand(x.size(0), self.eye_seq_len + 1, -1),
            ], dim=1)
            pos_embed = torch.cat([
                self.eeg_pos_embed.expand(x.size(0), -1, -1),
                self.eye_pos_embed.expand(x.size(0), -1, -1),
            ], dim=1)
            x = x + pos_embed

        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x, modality_type=modality_type)

        x = self.norm(x)

        if modality_type is not None:
            logits = (
                self.head_eeg(x[:, 1:].mean(dim=1))
                if modality_type == "eeg"
                else self.head_eye(x[:, 1:].mean(dim=1))
            )
            return logits
        eeg_cls = x[:, 0]
        eye_cls = x[:, self.eeg_seq_len + 1]
        fused = self.fusion(eeg_cls, eye_cls)
        return self.head(fused)

    def forward(self, eeg=None, eye=None, alpha_=0):
        # Returns {'logits': (B, C), 'probs': (B, C)}, matching train_maet.py.
        logits = self.forward_features(eeg, eye)
        probs = torch.softmax(logits, dim=-1)
        return {"logits": logits, "probs": probs}


def build_paper_equation_maet(config: dict) -> PaperEquationMAET:
    # Mirrors build_maet, but builds the paper-equation variant.
    #
    # The four regularisation knobs (dropout, attn-drop, drop-path,
    # layer-scale) default to off. Turning any of them back on takes an
    # optional model.paper_equation override block in the YAML:
    #
    #     model:
    #       paper_equation:
    #         dropout: 0.1          # explicit override
    model_cfg = config.get("model", {})
    dataset_cfg = config.get("dataset", {})
    pe = model_cfg.get("paper_equation", {})  # optional explicit overrides

    return PaperEquationMAET(
        eeg_dim=model_cfg.get("eeg_dim", 310),
        eye_dim=model_cfg.get("eye_dim", 33),
        num_classes=dataset_cfg.get("num_classes", 7),
        embed_dim=model_cfg.get("embed_dim", 64),
        depth=model_cfg.get("depth", 3),
        num_views=model_cfg.get("num_views", 5),
        num_heads=model_cfg.get("num_heads", 4),
        mlp_ratio=model_cfg.get("mlp_ratio", 4.0),
        qkv_bias=model_cfg.get("qkv_bias", True),
        mixffn_start_layer_index=model_cfg.get("mixffn_start_layer_index", 2),
        # Paper-equation defaults: regularisation disabled unless overridden.
        drop_rate=pe.get("dropout", 0.0),
        attn_drop_rate=pe.get("attn_drop", 0.0),
        drop_path_rate=pe.get("drop_path_rate", 0.0),
        layer_scale_init_values=pe.get("layer_scale_init_values", None),
        # Feature B: spectral-spatial band-channel SE gate (off by default).
        use_band_se=pe.get("use_band_se", False),
        se_reduction=pe.get("se_reduction", 2),
        se_num_bands=pe.get("se_num_bands", 5),
        se_num_channels=pe.get("se_num_channels", 62),
        # Feature C: per-band spatial GNN tokenizer (off by default).
        use_band_graph=pe.get("use_band_graph", False),
        bg_gcn_hidden=pe.get("bg_gcn_hidden", 64),
        bg_num_bands=pe.get("bg_num_bands", 5),
        bg_num_channels=pe.get("bg_num_channels", 62),
        bg_locs_path=pe.get("bg_locs_path", None),
        bg_channel_names=dataset_cfg.get("eeg", {}).get("channels", None),
    )
