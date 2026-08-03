# MAET, the multimodal adaptive emotion transformer.
#
# Replicated line-for-line from the official repository at
# https://github.com/935963004/MAET, so that any gap in the results is a
# protocol difference rather than an architecture difference.
#
# The paper is "SEED-VII: A Multimodal Dataset of Six Basic Emotions with
# Continuous Labels for Emotion Recognition", Jiang et al., IEEE TAFFC 2025.

import torch
import torch.nn as nn
from functools import partial
from timm.models.layers import trunc_normal_

from src.models.maet.multi_view_embedding import MultiViewEmbedding
from src.models.maet.transformer_blocks import Block


class Fusion(nn.Module):
    # Attention-based fusion of the EEG and Eye CLS tokens, equations 6 and 7
    # in the paper. Each CLS token is projected down to a scalar score, the
    # scores go through a softmax, and the result is the weighted sum.
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(dim, 1))
        self.softmax = nn.Softmax(1)

    def forward(self, eeg, eye):
        o1 = eeg @ self.weight          # (B, 1)
        o2 = eye @ self.weight          # (B, 1)
        o = torch.cat([o1, o2], dim=-1) # (B, 2)
        alpha = self.softmax(o)
        eeg = eeg * alpha[:, 0].unsqueeze(1)
        eye = eye * alpha[:, 1].unsqueeze(1)
        return eeg + eye


class MAET(nn.Module):
    # The multimodal adaptive emotion transformer, replicating the official
    # implementation exactly.
    #
    # Args:
    #     eeg_dim:                 EEG feature dimension, 310 for SEED-VII
    #     eye_dim:                 eye feature dimension, 33 for SEED-VII
    #     num_classes:             number of emotion classes, 7 for SEED-VII
    #     embed_dim:               transformer embedding dimension d_e
    #     depth:                   total transformer depth, La + Lm
    #     eeg_seq_len:             number of EEG view tokens, v
    #     eye_seq_len:             number of eye view tokens, v
    #     num_heads:               number of MHSA heads
    #     mlp_ratio:               FFN hidden dim multiplier
    #     qkv_bias:                whether to use q/v bias, BEiT-style
    #     drop_rate:               dropout rate
    #     attn_drop_rate:          attention dropout rate
    #     drop_path_rate:          stochastic depth max rate
    #     layer_scale_init_values: layer scale init, None disables it
    #     mixffn_start_layer_index: first layer index using Mix-FFN, i.e. where
    #                              the Mixture blocks begin
    #     domain_generalization:   whether to turn on domain adversarial training
    #     num_domains:             number of domains for the adversarial head
    #     prompt:                  whether to turn on prompt tuning
    #     prompt_len:              number of prompt tokens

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
        layer_scale_init_values=0.1,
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

        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)

        # Multi-View Embedding modules
        self.eeg_transform = MultiViewEmbedding(eeg_dim, embed_dim, eeg_seq_len)
        self.eye_transform = MultiViewEmbedding(eye_dim, embed_dim, eye_seq_len)

        self.eeg_seq_len = eeg_seq_len
        self.eye_seq_len = eye_seq_len
        self.num_heads = num_heads
        self.mixffn_start_layer_index = mixffn_start_layer_index

        # Separate CLS tokens for EEG and Eye
        self.eeg_cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.eye_cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Positional embeddings: (v+1) positions including CLS
        self.eeg_pos_embed = nn.Parameter(torch.zeros(1, eeg_seq_len + 1, embed_dim)) if not use_abs_pos_emb else None
        self.eye_pos_embed = nn.Parameter(torch.zeros(1, eye_seq_len + 1, embed_dim)) if not use_abs_pos_emb else None
        self.pos_drop = nn.Dropout(p=drop_rate)

        # Type (modality) embeddings
        self.eeg_type_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.eye_type_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Stochastic depth decay rule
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
                with_mixffn=(i >= mixffn_start_layer_index),   # True for Mixture blocks
                layer_scale_init_values=layer_scale_init_values,
                max_text_len=eeg_seq_len + 1,
                prompt=prompt,
                prompt_len=prompt_len,
            )
            for i in range(depth)
        ])

        self.norm = norm_layer(embed_dim)
        self.fc_norm = norm_layer(embed_dim) if use_mean_pooling else None

        # Attention-based fusion + 3 classification heads
        self.fusion = Fusion(embed_dim)
        self.head     = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        self.head_eeg = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()
        self.head_eye = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        # Optional domain adversarial head
        self.domain_generalization = domain_generalization
        self.domain_classifier = None
        if domain_generalization:
            self.domain_classifier = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, num_domains),
            )

        # Weight initialisation (trunc_normal_, std=0.02)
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

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"eeg_pos_embed", "eye_pos_embed", "eeg_cls_token", "eye_cls_token",
                "eeg_type_embed", "eye_type_embed"}

    def forward_encoder(self, eeg=None, eye=None):
        # Just the encoder body: assemble the tokens, run the transformer
        # blocks, apply the final norm.
        #
        # Returns the encoded token sequence x, with no classifier head on it,
        # plus the modality_type it worked out from which inputs were given:
        #     multimodal: x is (B, eeg_seq_len + eye_seq_len + 2, d_e), type None
        #     eeg-only:   x is (B, eeg_seq_len + 1, d_e),               type "eeg"
        #     eye-only:   x is (B, eye_seq_len + 1, d_e),               type "eye"
        #
        # This is the seam the self-supervised pretraining hooks into. It is
        # only a factoring-out of what forward_features already did before the
        # head, and forward_features() now calls it, so the supervised path
        # behaves exactly as it did.
        if eeg is not None:
            eeg = self.eeg_transform(eeg)                      # (B, v, d_e)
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
        return x, modality_type

    def forward_features(self, eeg, eye, alpha=0):
        x, modality_type = self.forward_encoder(eeg, eye)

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
            logits = self.head(fused)
            return logits, domain_output

    def forward(self, eeg=None, eye=None, alpha_=0):
        # Compatibility forward. Hands back a dict with 'logits' and 'probs',
        # which is the shape the train_maet.py training loop expects.
        #
        # eeg is (B, 310) EEG features, or None.
        # eye is (B, 33) eye features, or None.
        logits, domain_output = self.forward_features(eeg, eye, alpha_)
        probs = torch.softmax(logits, dim=-1)
        result = {"logits": logits, "probs": probs}
        if domain_output is not None:
            result["domain_output"] = domain_output
        return result


def build_maet(config: dict) -> MAET:
    # Build a MAET from a YAML config dict.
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
        layer_scale_init_values=model_cfg.get("layer_scale_init_values", 0.1),
        mixffn_start_layer_index=model_cfg.get("mixffn_start_layer_index", 2),
    )
