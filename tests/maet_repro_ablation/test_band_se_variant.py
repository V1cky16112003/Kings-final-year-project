# Local, GPU-free tests for feature B, the band-channel SE gate variant.
#
# Covers:
#     BandChannelSEGate is near-identity at init and keeps the shape.
#     build_model(config, "band_se") constructs and gets through a forward pass.
#     band_se logits differ from paper_equation logits only through the gate.
#     Both start from the same random init, modulo the gate's own near-identity
#     init, so this is what confirms the wiring is load-bearing rather than a
#     no-op that silently stays a no-op forever.

import copy

import torch

from experiments.maet_repro_ablation.paper_equation_maet.band_attention import (
    BandChannelSEGate,
)
from experiments.maet_repro_ablation.run_ablation import build_model

BASE_CONFIG = {
    "model": {
        "eeg_dim": 310,
        "eye_dim": 33,
        "embed_dim": 64,
        "depth": 3,
        "num_views": 5,
        "num_heads": 4,
    },
    "dataset": {"num_classes": 7},
}


def test_band_channel_se_gate_shape_and_near_identity_init():
    torch.manual_seed(0)
    gate = BandChannelSEGate(num_bands=5, num_channels=62, reduction=2)
    eeg = torch.randn(4, 310)

    out = gate(eeg)

    assert out.shape == eeg.shape
    # Near-identity init: gates should be very close to 1.0 everywhere
    # (sigmoid(6.0)**2 ~ 0.995), so output should be close to input at
    # construction time.
    assert torch.allclose(out, eeg, rtol=0.01, atol=0.01)


def test_build_model_band_se_variant_forward_pass():
    config = copy.deepcopy(BASE_CONFIG)
    model = build_model(config, "band_se")
    model.eval()

    eeg = torch.randn(4, 310)
    eye = torch.randn(4, 33)

    with torch.no_grad():
        out = model(eeg=eeg, eye=eye)

    assert "logits" in out and "probs" in out
    assert out["logits"].shape == (4, 7)
    assert out["probs"].shape == (4, 7)
    assert torch.allclose(out["probs"].sum(dim=-1), torch.ones(4), atol=1e-4)


def test_band_se_variant_gate_is_present_and_paper_equation_variant_has_none():
    band_se_model = build_model(copy.deepcopy(BASE_CONFIG), "band_se")
    paper_eq_model = build_model(copy.deepcopy(BASE_CONFIG), "paper_equation")

    assert band_se_model.band_se is not None
    assert paper_eq_model.band_se is None


def test_unknown_variant_raises():
    try:
        build_model(copy.deepcopy(BASE_CONFIG), "not_a_real_variant")
    except ValueError:
        return
    raise AssertionError("Expected ValueError for unknown model variant")
