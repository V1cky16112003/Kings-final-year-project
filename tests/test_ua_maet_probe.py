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


# ── Task 4: Intensity-returning data loader + filters ─────────────────────────


def _make_fake_seed_vii(tmp_path, sid="99", T=10):
    """Create a minimal SEED-VII-shaped dataset: 2 clips (happy, sad), session 1."""
    import os
    from scipy.io import savemat
    eeg_dir = tmp_path / "EEG_features"
    eye_dir = tmp_path / "EYE_features"
    save_dir = tmp_path / "save_info"
    cont_dir = tmp_path / "continuous_labels"
    for d in (eeg_dir, eye_dir, save_dir, cont_dir):
        os.makedirs(d, exist_ok=True)
    # EEG: keys de_LDS_1, de_LDS_2, each (T, 5, 62)
    eeg = {f"de_LDS_{v}": np.random.randn(T, 5, 62).astype(np.float32) for v in (1, 2)}
    savemat(str(eeg_dir / f"{sid}.mat"), eeg)
    # Eye: keys '1', '2', each (T, 33)
    eye = {str(v): np.random.randn(T, 33).astype(np.float32) for v in (1, 2)}
    savemat(str(eye_dir / f"{sid}.mat"), eye)
    # Continuous intensity: clip1 ramps 0..90, clip2 flat 75
    cont = {"1": (np.arange(T) * 10.0).astype(np.float32),
            "2": np.full(T, 75.0, dtype=np.float32)}
    savemat(str(cont_dir / f"{sid}.mat"), cont)
    # save_info session 1: row0 -> happy(0), row1 -> sad(1) (label parsed from path)
    with open(save_dir / f"{sid}_2020_1_save_info.csv", "w", encoding="utf-8") as f:
        f.write("x,data/happy/clip1.avi\n")
        f.write("x,data/sad/clip2.avi\n")
    return str(tmp_path)


def test_loader_returns_aligned_intensity(tmp_path):
    from src.models.ua_maet.probe_data import load_seed_vii_with_intensity
    data_dir = _make_fake_seed_vii(tmp_path, sid="99", T=10)
    subjects = load_seed_vii_with_intensity(data_dir, intensity_thresh=None, keep_neutral=True)
    assert len(subjects) == 1
    s = subjects[0]
    assert s["eeg"].shape == (20, 310)
    assert s["eye"].shape == (20, 33)
    assert s["intensity"].shape == (20,)
    assert list(s["labels"]) == [0] * 10 + [1] * 10
    # intensity must align: first 10 = 0..90, next 10 = 75
    assert np.allclose(s["intensity"][:10], np.arange(10) * 10.0)
    assert np.allclose(s["intensity"][10:], 75.0)


def test_apply_hard_filter_keeps_neutral_and_high_intensity(tmp_path):
    from src.models.ua_maet.probe_data import load_seed_vii_with_intensity, apply_hard_filter
    data_dir = _make_fake_seed_vii(tmp_path, sid="99", T=10)
    subjects = load_seed_vii_with_intensity(data_dir, intensity_thresh=None, keep_neutral=True)
    filt = apply_hard_filter(subjects[0], thresh=50.0, keep_neutral=True)
    # clip1 (happy): keep windows with intensity > 50 -> values 60,70,80,90 => 4 windows
    # clip2 (sad): all 75 > 50 -> 10 windows
    assert filt["eeg"].shape[0] == 4 + 10
    assert filt["intensity"].min() > 50.0


def test_intensity_to_weights_neutral_full_and_floor():
    from src.models.ua_maet.probe_data import intensity_to_weights
    intensity = np.array([0.0, 50.0, 100.0, 10.0])
    labels = np.array([0, 1, 2, 6])  # last is neutral
    w = intensity_to_weights(intensity, labels, w_min=0.1, neutral_label=6)
    assert np.isclose(w[2], 1.0)      # 100% -> 1.0
    assert np.isclose(w[1], 0.5)      # 50% -> 0.5
    assert np.isclose(w[0], 0.1)      # 0% -> floored to w_min
    assert np.isclose(w[3], 1.0)      # neutral -> full weight regardless
