"""
Transformer Block Components — paper-faithful.

Changes vs official code:
  Change 2: qk_scale = 1/√d_e (paper Eq.5) not 1/√(d_e/h)
  Change 3: layer_scale_init_values=None → gamma=1.0 (plain residual, not in paper)
  Change 6: Mixture blocks use Post-LN + ReLU (vanilla Transformer, Vaswani 2017)
            Adaptive blocks keep Pre-LN + GELU (VLMo style, paper §IV-A2)
  Change 10: Xavier uniform init applied to Mixture block FFN in maet.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath, trunc_normal_


class Mlp(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        # Change 2: scale by full d_e (paper Eq.5: Q_i K_i^T / √d_e)
        self.scale = qk_scale or (dim ** -0.5)

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.q_bias = None
            self.v_bias = None

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, mask=None, relative_position_bias=None):
        B, N, C = x.shape
        qkv_bias = None
        if self.q_bias is not None:
            qkv_bias = torch.cat(
                (self.q_bias, torch.zeros_like(self.v_bias, requires_grad=False), self.v_bias)
            )
        qkv = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
        qkv = qkv.reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = q.float() @ k.float().transpose(-2, -1)

        if relative_position_bias is not None:
            attn = attn + relative_position_bias.unsqueeze(0)
        if mask is not None:
            mask = mask.bool()
            attn = attn.masked_fill(~mask[:, None, None, :], float("-inf"))

        attn = attn.softmax(dim=-1).type_as(x)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        with_mixffn=False,
        layer_scale_init_values=0.1,
        max_text_len=40,
        prompt=False,
        prompt_len=2,
        post_ln=False,         # Change 6: True for Mixture blocks (vanilla Post-LN)
    ):
        super().__init__()
        self.post_ln = post_ln
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

        mlp_hidden_dim = int(dim * mlp_ratio)

        # Modality-specific FFN experts — Adaptive blocks only (not Mixture)
        # Paper §IV-A2: Mixture block uses Mix-FFN, not EEG-FFN/EYE-FFN
        if not with_mixffn:
            self.norm2_text = norm_layer(dim)
            self.norm2_imag = norm_layer(dim)
            self.mlp_text = Mlp(in_features=dim, hidden_features=mlp_hidden_dim,
                                act_layer=act_layer, drop=drop)
            self.mlp_imag = Mlp(in_features=dim, hidden_features=mlp_hidden_dim,
                                act_layer=act_layer, drop=drop)

        # Mix-FFN (Mixture block only)
        # Change 6: Mixture block uses ReLU (vanilla Transformer)
        self.mlp_vl = None
        if with_mixffn:
            mix_act = nn.ReLU if post_ln else act_layer
            self.mlp_vl = Mlp(in_features=dim, hidden_features=mlp_hidden_dim,
                               act_layer=mix_act, drop=drop)
            self.norm2_vl = norm_layer(dim)

        # Change 3: layer_scale_init_values=None → gamma=1.0 (no learnable scaling)
        self.gamma_1 = (
            nn.Parameter(layer_scale_init_values * torch.ones(dim), requires_grad=True)
            if layer_scale_init_values is not None else 1.0
        )
        self.gamma_2 = (
            nn.Parameter(layer_scale_init_values * torch.ones(dim), requires_grad=True)
            if layer_scale_init_values is not None else 1.0
        )

        self.max_text_len = max_text_len
        self.prompt_len = prompt_len
        self.eeg_prompt = nn.Parameter(torch.zeros(1, prompt_len, dim), requires_grad=True) if prompt else None
        self.eye_prompt = nn.Parameter(torch.zeros(1, prompt_len, dim), requires_grad=True) if prompt else None
        if self.eeg_prompt is not None:
            trunc_normal_(self.eeg_prompt, std=0.02)
        if self.eye_prompt is not None:
            trunc_normal_(self.eye_prompt, std=0.02)

    def forward(self, x, mask=None, modality_type=None, relative_position_bias=None):
        # Prepend modality-specific prompts (unimodal prompt-tuning only)
        if modality_type == "eeg" and self.eeg_prompt is not None:
            x = torch.cat((x, self.eeg_prompt.expand(x.size(0), -1, -1)), dim=1)
        elif modality_type == "eye" and self.eye_prompt is not None:
            x = torch.cat((x, self.eye_prompt.expand(x.size(0), -1, -1)), dim=1)

        if self.post_ln:
            # Change 6: Mixture block — vanilla Transformer Post-LN (Vaswani 2017)
            x = self.norm1(x + self.drop_path(
                self.attn(x, mask=mask, relative_position_bias=relative_position_bias)
            ))
            x = self.norm2_vl(x + self.drop_path(self.mlp_vl(x)))
        else:
            # Adaptive block — Pre-LN + modality-expert FFN (VLMo style)
            x = x + self.drop_path(self.gamma_1 * self.attn(
                self.norm1(x), mask=mask, relative_position_bias=relative_position_bias
            ))
            if modality_type == "eye":
                x = x + self.drop_path(self.gamma_2 * self.mlp_imag(self.norm2_imag(x)))
            elif modality_type == "eeg":
                x = x + self.drop_path(self.gamma_2 * self.mlp_text(self.norm2_text(x)))
            else:
                x_text = x[:, :self.max_text_len]
                x_imag = x[:, self.max_text_len:]
                x_text = x_text + self.drop_path(self.gamma_2 * self.mlp_text(self.norm2_text(x_text)))
                x_imag = x_imag + self.drop_path(self.gamma_2 * self.mlp_imag(self.norm2_imag(x_imag)))
                x = torch.cat([x_text, x_imag], dim=1)

        # Remove prompt tokens
        if modality_type == "eeg" and self.eeg_prompt is not None:
            x = x[:, :-self.prompt_len, :]
        elif modality_type == "eye" and self.eye_prompt is not None:
            x = x[:, :-self.prompt_len, :]

        return x
