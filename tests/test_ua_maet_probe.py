import numpy as np
import torch


def test_package_imports():
    import src.models.ua_maet as ua
    assert hasattr(ua, "GnnEyeModel")
    assert hasattr(ua, "build_gnn_eye_model")
    assert hasattr(ua, "weighted_cross_entropy")
