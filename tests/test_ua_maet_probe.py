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
