# Local, GPU-free tests for feature A, the temporal-delta augmentation variant.
#
# Covers:
#     compute_temporal_delta returns (N, 2*D) and concatenates in the right order.
#     The first window of every block has delta = 0, the boundary reset.
#     The delta values come out correct for a known input.
#     build_model(config, "temporal_delta") takes 620-dim EEG and gets through a
#     forward pass, returning {"logits", "probs"} of shape (B, 7).
#     build_model leaves the caller's config dict alone, verified via deepcopy.

import copy

import numpy as np
import torch

from experiments.maet_repro_ablation.paper_equation_maet.temporal_context import (
    compute_temporal_delta,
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


def test_compute_temporal_delta_shape_and_concatenation():
    eeg = np.arange(20).reshape(10, 2).astype(np.float64)  # D=2, N=10
    # 2 blocks of 5: block 0 = indices 0-4, block 1 = indices 5-9
    block_ids = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

    out = compute_temporal_delta(eeg, block_ids)

    assert out.shape == (10, 4)  # 2*D = 4
    # First half == original features
    assert np.allclose(out[:, :2], eeg)


def test_compute_temporal_delta_first_window_of_each_block_is_zero():
    eeg = np.arange(20).reshape(10, 2).astype(np.float64)
    block_ids = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])

    out = compute_temporal_delta(eeg, block_ids)
    delta = out[:, 2:]

    # First window of block 0 (index 0) and block 1 (index 5) must be zero
    assert np.allclose(delta[0], 0.0)
    assert np.allclose(delta[5], 0.0)
    # Non-boundary windows should generally be nonzero
    assert not np.allclose(delta[1], 0.0)


def test_compute_temporal_delta_values_are_correct():
    # Known small example: D=1, block of 3 windows [10, 30, 70]
    eeg = np.array([[10.0], [30.0], [70.0]])
    block_ids = np.array([0, 0, 0])

    out = compute_temporal_delta(eeg, block_ids)
    delta = out[:, 1]

    # delta[0]=0 (boundary), delta[1]=30-10=20, delta[2]=70-30=40
    assert np.allclose(delta, [0.0, 20.0, 40.0])


def test_build_model_temporal_delta_forward_pass():
    config = copy.deepcopy(BASE_CONFIG)
    model = build_model(config, "temporal_delta")
    model.eval()

    # temporal_delta doubles the EEG dim: 310 -> 620
    eeg = torch.randn(4, 620)
    eye = torch.randn(4, 33)

    with torch.no_grad():
        out = model(eeg=eeg, eye=eye)

    assert "logits" in out and "probs" in out
    assert out["logits"].shape == (4, 7)
    assert out["probs"].shape == (4, 7)
    assert torch.allclose(out["probs"].sum(dim=-1), torch.ones(4), atol=1e-4)


def test_build_model_temporal_delta_does_not_mutate_caller_config():
    config = copy.deepcopy(BASE_CONFIG)
    original_dim = config["model"]["eeg_dim"]

    _ = build_model(config, "temporal_delta")

    # The caller's config must be unchanged, build_model deepcopies internally.
    assert config["model"]["eeg_dim"] == original_dim
