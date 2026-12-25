import torch
from src.models.ia_maet import build_ia_maet

_CFG = {"model": {"embed_dim": 32, "num_views": 5, "num_heads": 4, "depth": 3,
                  "mlp_ratio": 4.0, "num_classes": 7, "eeg_dim": 310, "eye_dim": 33},
        "dataset": {"num_classes": 7}}

def test_forward_returns_logits_probs_intensity():
    m = build_ia_maet(_CFG, aux_intensity=True)
    out = m(eeg=torch.randn(4, 310), eye=torch.randn(4, 33))
    assert out["logits"].shape == (4, 7)
    assert out["probs"].shape == (4, 7)
    assert out["intensity"].shape == (4,)

def test_logits_match_canonical_when_no_aux():
    m = build_ia_maet(_CFG, aux_intensity=False)
    out = m(eeg=torch.randn(2, 310), eye=torch.randn(2, 33))
    assert "intensity" not in out
    assert out["logits"].shape == (2, 7)
