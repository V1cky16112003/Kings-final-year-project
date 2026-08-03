# CPU-only shape tests for the band_graph variant.
#
# Run from the repo root:
#     python -m pytest tests/maet_repro_ablation/test_band_graph_variant.py -v

import torch
import pytest

from experiments.maet_repro_ablation.paper_equation_maet.band_graph import (
    BandGraphTokenizer,
    parse_channel_locs,
    spatial_prior_adjacency,
    normalise_adjacency,
)
from experiments.maet_repro_ablation.paper_equation_maet.model import (
    build_paper_equation_maet,
)


B = 2
EEG_DIM = 310
EYE_DIM = 33
NUM_CLASSES = 7
EMBED_DIM = 64


def test_normalise_adjacency_shape():
    adj = torch.eye(62) + 0.1 * torch.randn(62, 62)
    norm = normalise_adjacency(adj)
    assert norm.shape == (62, 62)


def test_normalise_adjacency_symmetric():
    adj = torch.rand(10, 10)
    norm = normalise_adjacency(adj)
    assert torch.allclose(norm, norm.t(), atol=1e-5)


def test_spatial_prior_fallback():
    prior = spatial_prior_adjacency(62, None, None)
    assert prior.shape == (62, 62)


def test_band_graph_tokenizer_output_shape():
    model = BandGraphTokenizer(num_bands=5, num_channels=62, embed_dim=EMBED_DIM)
    eeg = torch.randn(B, EEG_DIM)
    tokens = model(eeg)
    assert tokens.shape == (B, 5, EMBED_DIM), f"Expected ({B}, 5, {EMBED_DIM}), got {tokens.shape}"


def test_full_maet_band_graph_forward():
    config = {
        "model": {
            "eeg_dim": EEG_DIM,
            "eye_dim": EYE_DIM,
            "embed_dim": EMBED_DIM,
            "paper_equation": {"use_band_graph": True},
        },
        "dataset": {"num_classes": NUM_CLASSES},
    }
    model = build_paper_equation_maet(config)
    eeg = torch.randn(B, EEG_DIM)
    eye = torch.randn(B, EYE_DIM)
    out = model(eeg=eeg, eye=eye)
    assert "logits" in out and "probs" in out
    assert out["logits"].shape == (B, NUM_CLASSES)
    assert out["probs"].shape == (B, NUM_CLASSES)


def test_band_graph_does_not_affect_baseline():
    # Turning band_graph off has to give back the same graph as the default,
    # otherwise the flag has quietly changed the baseline.
    config_base = {
        "model": {"eeg_dim": EEG_DIM, "eye_dim": EYE_DIM, "embed_dim": EMBED_DIM},
        "dataset": {"num_classes": NUM_CLASSES},
    }
    config_bg = {
        "model": {
            "eeg_dim": EEG_DIM,
            "eye_dim": EYE_DIM,
            "embed_dim": EMBED_DIM,
            "paper_equation": {"use_band_graph": False},
        },
        "dataset": {"num_classes": NUM_CLASSES},
    }
    m1 = build_paper_equation_maet(config_base)
    m2 = build_paper_equation_maet(config_bg)
    # Both should have band_graph=None
    assert m1.band_graph is None
    assert m2.band_graph is None
