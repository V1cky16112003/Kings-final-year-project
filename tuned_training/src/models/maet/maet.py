"""
MAET — Multimodal Adaptive Emotion Transformer (paper-faithful).

Changes vs official code applied here:
  Change 5: build_maet() now accepts prompt/prompt_len for two-stage unimodal tuning
  Change 10: Xavier uniform init for Mixture block FFN layers after trunc_normal_ pass
"""

import torch
import torch.nn as nn
from functools import partial
from timm.models.layers import trunc_normal_

from src.models.maet.multi_view_embedding import MultiViewEmbedding
from src.models.maet.transformer_blocks import Block


class Fusion(nn.Module):
    """Attention-based fusion of EEG and Eye CLS tokens (Eqs. 6-7)."""
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim, 1))
        self.softmax = nn.Softmax(1)

    def forward(self, eeg, eye):
        o1 = eeg @ self.weight
        o2 = eye @ self.weight
        o = torch.cat([o1, o2], dim=-1)
        alpha = self.softmax(o)
        return eeg * alpha[:, 0].unsqueeze(1) + eye * alpha[:, 1].unsqueeze(1)


class MAET(nn.Module):
    def __init__(
        self,
        eeg_dim=310,
        eye_dim=33,
        num_classes=7,
        embed_dim=64,
        depth=3,
        eeg_seq_len=5,
        eye_seq_len=5,
        num_heads=4,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        use_abs_pos_emb=False,
        layer_scale_init_values=None,   # Change 3: None = plain residual (not in paper)
        mixffn_start_layer_index=2,
        use_mean_pooling=False,
        domain_generalization=False,
        num_domains=19,
        prompt=False,
        prompt_len=2,
    ):
        super().__init__()
        self.use_abs_pos_emb = use_abs_pos_emb
        self.prompt = prompt
        self.mixffn_start_layer_index = mixffn_start_layer_index

        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)

        self.eeg_transform = MultiViewEmbedding(eeg_dim, embed_dim, eeg_seq_len)
        self.eye_transform = MultiViewEmbedding(eye_dim, embed_dim, eye_seq_len)
        self.eeg_seq_len = eeg_seq_len
        self.eye_seq_len = eye_seq_len
        self.num_heads = num_heads
        self.mixffn_start_layer_index = mixffn_start_layer_index

        self.eeg_cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.eye_cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.eeg_pos_embed = nn.Parameter(torch.zeros(1, eeg_seq_len + 1, embed_dim)) if not use_abs_pos_emb else None
        self.eye_pos_embed = nn.Parameter(torch.zeros(1, eye_seq_len + 1, embed_dim)) if not use_abs_pos_emb else None
        self.pos_drop = nn.Dropout(p=drop_rate)
        self.eeg_type_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.eye_type_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
                norm_layer=norm_layer,
                with_mixffn=(i >= mixffn_start_layer_index),
                layer_scale_init_values=layer_scale_init_values,
                max_text_len=eeg_seq_len + 1,
                prompt=prompt,
                prompt_len=prompt_len,
                post_ln=(i >= mixffn_start_layer_index),  # Change 6: Post-LN for Mixture
            )
            for i in range(depth)
        ])

        self.norm = norm_layer(embed_dim)
        self.fc_norm = norm_layer(embed_dim) if use_mean_pooling else None

        self.fusion = Fusion(embed_dim)
        self.head     = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        self.head_eeg = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        self.head_eye = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        self.domain_generalization = domain_generalization
        self.domain_classifier = None
        if domain_generalization:
            self.domain_classifier = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, num_domains),
            )

        # Weight init: trunc_normal_ for all
        if self.eeg_pos_embed is not None:
            trunc_normal_(self.eeg_pos_embed, std=0.02)
        if self.eye_pos_embed is not None:
            trunc_normal_(self.eye_pos_embed, std=0.02)
        trunc_normal_(self.eeg_cls_token, std=0.02)
        trunc_normal_(self.eye_cls_token, std=0.02)
        trunc_normal_(self.eeg_type_embed, std=0.02)
        trunc_normal_(self.eye_type_embed, std=0.02)
        self.apply(self._init_weights)

        # Change 10: Xavier uniform for Mixture block FFN (vanilla Transformer init)
        for i, blk in enumerate(self.blocks):
            if i >= mixffn_start_layer_index and blk.mlp_vl is not None:
                nn.init.xavier_uniform_(blk.mlp_vl.fc1.weight)
                nn.init.xavier_uniform_(blk.mlp_vl.fc2.weight)
                if blk.mlp_vl.fc1.bias is not None:
                    nn.init.zeros_(blk.mlp_vl.fc1.bias)
                if blk.mlp_vl.fc2.bias is not None:
                    nn.init.zeros_(blk.mlp_vl.fc2.bias)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"eeg_pos_embed", "eye_pos_embed", "eeg_cls_token", "eye_cls_token",
                "eeg_type_embed", "eye_type_embed"}

    def forward_features(self, eeg, eye, alpha=0):
        if eeg is not None:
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

        domain_output = None
        if self.domain_generalization:
            from torch.autograd import Function

            class _ReverseLayerF(Function):
                @staticmethod
                def forward(ctx, inp, al):
                    ctx.alpha = al
                    return inp.view_as(inp)
                @staticmethod
                def backward(ctx, grad_output):
                    return grad_output.neg() * ctx.alpha, None

            reverse_x = _ReverseLayerF.apply(x[:, 0], alpha)
            domain_output = self.domain_classifier(reverse_x)

        if self.fc_norm is not None:
            return self.fc_norm(x.mean(1)), domain_output

        if modality_type is not None:
            logits = (
                self.head_eeg(x[:, 1:].mean(dim=1))
                if modality_type == "eeg"
                else self.head_eye(x[:, 1:].mean(dim=1))
            )
            return logits, domain_output
        else:
            eeg_cls = x[:, 0]
            eye_cls = x[:, self.eeg_seq_len + 1]
            fused = self.fusion(eeg_cls, eye_cls)
            return self.head(fused), domain_output

    def forward(self, eeg=None, eye=None, alpha_=0):
        logits, domain_output = self.forward_features(eeg, eye, alpha_)
        probs = torch.softmax(logits, dim=-1)
        result = {"logits": logits, "probs": probs}
        if domain_output is not None:
            result["domain_output"] = domain_output
        return result


def build_maet(config: dict, prompt: bool = False, prompt_len: int = 2) -> MAET:
    """Build MAET from config. Change 5: accepts prompt/prompt_len for unimodal tuning."""
    model_cfg = config.get("model", {})
    dataset_cfg = config.get("dataset", {})
    return MAET(
        eeg_dim=model_cfg.get("eeg_dim", 310),
        eye_dim=model_cfg.get("eye_dim", 33),
        num_classes=dataset_cfg.get("num_classes", 7),
        embed_dim=model_cfg.get("embed_dim", 64),
        depth=model_cfg.get("depth", 3),
        eeg_seq_len=model_cfg.get("num_views", 5),
        eye_seq_len=model_cfg.get("num_views", 5),
        num_heads=model_cfg.get("num_heads", 4),
        mlp_ratio=model_cfg.get("mlp_ratio", 4.0),
        qkv_bias=model_cfg.get("qkv_bias", True),
        drop_rate=model_cfg.get("dropout", 0.0),
        attn_drop_rate=model_cfg.get("attn_drop", 0.0),
        drop_path_rate=model_cfg.get("drop_path_rate", 0.0),
        layer_scale_init_values=model_cfg.get("layer_scale_init_values", None),
        mixffn_start_layer_index=model_cfg.get("mixffn_start_layer_index", 2),
        prompt=prompt,
        prompt_len=prompt_len,
    )
