import numpy as np
import torch


def test_package_imports():
    import src.models.ua_maet as ua
    assert hasattr(ua, "GnnEyeModel")
    assert hasattr(ua, "build_gnn_eye_model")
    assert hasattr(ua, "weighted_cross_entropy")


def test_eeg_vector_to_nodes_ordering():
    from src.models.ua_maet.gnn_eeg_model import eeg_vector_to_nodes
    # Build (1, 310) where value at band-major index encodes (band, channel).
    eeg = torch.zeros(1, 310)
    for band in range(5):
        for ch in range(62):
            eeg[0, band * 62 + ch] = band * 1000 + ch
    nodes = eeg_vector_to_nodes(eeg, num_bands=5, num_channels=62)
    assert nodes.shape == (1, 62, 5)
    # nodes[0, channel, band] must equal band*1000 + channel
    assert nodes[0, 2, 3].item() == 3 * 1000 + 2
    assert nodes[0, 61, 0].item() == 0 * 1000 + 61
    assert nodes[0, 0, 4].item() == 4 * 1000 + 0


def test_gnn_eye_model_forward_shapes():
    from src.models.ua_maet.gnn_eeg_model import GnnEyeModel
    model = GnnEyeModel(eeg_dim=310, eye_dim=33, num_classes=7,
                        embed_dim=64, gnn_hidden=32, gnn_layers=2, dropout=0.1)
    model.eval()
    eeg = torch.randn(4, 310)
    eye = torch.randn(4, 33)
    out = model(eeg=eeg, eye=eye)
    assert set(out.keys()) >= {"logits", "probs"}
    assert out["logits"].shape == (4, 7)
    assert out["probs"].shape == (4, 7)
    assert torch.allclose(out["probs"].sum(-1), torch.ones(4), atol=1e-5)


def test_gnn_eye_model_backward_runs():
    from src.models.ua_maet.gnn_eeg_model import GnnEyeModel
    import torch.nn.functional as F
    model = GnnEyeModel(embed_dim=32, gnn_hidden=32, gnn_layers=2, dropout=0.0)
    eeg = torch.randn(8, 310, requires_grad=False)
    eye = torch.randn(8, 33)
    labels = torch.randint(0, 7, (8,))
    out = model(eeg=eeg, eye=eye)
    loss = F.cross_entropy(out["logits"], labels)
    loss.backward()
    grads = [p.grad is not None for p in model.parameters() if p.requires_grad]
    assert any(grads)


def test_weighted_cross_entropy_uniform_matches_mean():
    from src.models.ua_maet.losses import weighted_cross_entropy
    import torch.nn.functional as F
    logits = torch.randn(16, 7)
    labels = torch.randint(0, 7, (16,))
    w = torch.ones(16)
    got = weighted_cross_entropy(logits, labels, w)
    ref = F.cross_entropy(logits, labels)  # mean reduction
    assert torch.allclose(got, ref, atol=1e-5)


def test_weighted_cross_entropy_zero_weight_excludes_sample():
    from src.models.ua_maet.losses import weighted_cross_entropy
    import torch.nn.functional as F
    logits = torch.randn(4, 7)
    labels = torch.randint(0, 7, (4,))
    w = torch.tensor([1.0, 1.0, 0.0, 0.0])
    got = weighted_cross_entropy(logits, labels, w)
    # Should equal the mean CE over only the first two samples.
    ref = F.cross_entropy(logits[:2], labels[:2])
    assert torch.allclose(got, ref, atol=1e-5)
