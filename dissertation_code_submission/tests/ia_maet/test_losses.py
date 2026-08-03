import torch
from experiments.ia_maet.losses import intensity_weighted_ce, multitask_loss


def test_iw_ce_equals_plain_when_weights_uniform():
    torch.manual_seed(0)
    logits = torch.randn(8, 7)
    labels = torch.randint(0, 7, (8,))
    w = torch.ones(8)
    plain = torch.nn.functional.cross_entropy(logits, labels)
    assert torch.allclose(intensity_weighted_ce(logits, labels, w), plain, atol=1e-6)


def test_iw_ce_downweights_low_intensity():
    logits = torch.tensor([[10.0] + [0.0] * 6, [0.0] * 6 + [10.0]])
    labels = torch.tensor([0, 1])
    w_hi_first = intensity_weighted_ce(logits, labels, torch.tensor([1.0, 0.0]))
    w_hi_second = intensity_weighted_ce(logits, labels, torch.tensor([0.0, 1.0]))
    assert torch.isfinite(w_hi_first) and torch.isfinite(w_hi_second)
    assert not torch.allclose(w_hi_first, w_hi_second)


def test_iw_ce_handles_all_zero_weights():
    torch.manual_seed(0)
    logits = torch.randn(4, 7)
    labels = torch.randint(0, 7, (4,))
    w_zero = torch.zeros(4)
    w_ones = torch.ones(4)
    plain = torch.nn.functional.cross_entropy(logits, labels)
    result = intensity_weighted_ce(logits, labels, w_zero)
    assert torch.allclose(result, plain, atol=1e-6)
    assert torch.allclose(intensity_weighted_ce(logits, labels, w_ones), plain, atol=1e-6)


def test_multitask_adds_intensity_mse():
    torch.manual_seed(0)
    logits = torch.randn(4, 7)
    labels = torch.randint(0, 7, (4,))
    w = torch.ones(4)
    pred_i = torch.zeros(4)
    true_i = torch.ones(4)
    l0 = multitask_loss(logits, labels, w, pred_i, true_i, lambda_intensity=0.0)
    l1 = multitask_loss(logits, labels, w, pred_i, true_i, lambda_intensity=1.0)
    assert l1 > l0  # MSE term adds positive loss


import numpy as np
from train_maet import train_one_fold
from src.models.maet import build_maet

_CFG = {"model": {"embed_dim": 32, "num_views": 5, "num_heads": 4, "depth": 3,
                  "mlp_ratio": 4.0, "num_classes": 7, "eeg_dim": 310, "eye_dim": 33},
        "training": {"epochs": 1, "batch_size": 8, "learning_rate": 1e-4,
                     "weight_decay": 0.01, "num_workers": 0, "use_amp": False,
                     "warmup_epochs": 0, "patience": 5}}


def _fake(n):
    return (np.random.randn(n, 310).astype("float32"),
            np.random.randn(n, 33).astype("float32"),
            np.random.randint(0, 7, n).astype("int64"))


def test_train_one_fold_backcompat_no_intensity():
    e, y, l = _fake(16)
    te, ty, tl = _fake(8)
    out = train_one_fold(build_maet(_CFG), e, y, l, te, ty, tl, _CFG, torch.device("cpu"))
    assert 0.0 <= out["accuracy"] <= 1.0


def test_train_one_fold_accepts_intensity_weighting():
    e, y, l = _fake(16)
    te, ty, tl = _fake(8)
    inten = np.random.rand(16).astype("float32")
    out = train_one_fold(build_maet(_CFG), e, y, l, te, ty, tl, _CFG, torch.device("cpu"),
                         train_intensity=inten, loss_cfg={"mode": "iw"})
    assert 0.0 <= out["accuracy"] <= 1.0
