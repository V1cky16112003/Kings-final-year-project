#!/usr/bin/env python3
# W5 synthetic smoke test.
#
# Checks that the Python environment, PyTorch and the unified model
# architectures all load without throwing compilation or import errors.
#
# Needs neither the SEED-VII dataset nor a GPU, which is the point: it can be
# run anywhere to confirm an install before committing to a real job.

import sys
import torch
import logging

from src.models.maet import build_maet
from src.models.dams_gct import build_dams_gct_adapter

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger("smoke_test")

def main():
    logger.info("Initializing W5 Synthetic Smoke Test...")

    # Shared default constants mimicking configs
    bs, eeg_dim, eye_dim = 2, 310, 33

    config = {
        "dataset": {"num_classes": 7},
        "model": {
            "eeg_dim": eeg_dim,
            "eye_dim": eye_dim,
            "embed_dim": 64,
            "depth": 3,
            "num_views": 5,
            "num_heads": 4,
            "mlp_ratio": 4.0,
            "qkv_bias": True,
            "dropout": 0.0,
            "attn_drop": 0.0,
            "drop_path_rate": 0.0,
            "layer_scale_init_values": 0.1,
            "mixffn_start_layer_index": 2,
            "graph_encoder": {
                "hidden_dim": 128,
                "num_gcn_layers": 3,
                "dropout": 0.3
            },
            "fusion": {
                "embed_dim": 256,
                "attention_heads": 8
            }
        }
    }

    try:
        # Test 1: Instantiation Base MAET
        logger.info("Building MAET...")
        model_maet = build_maet(config)

        # Test 2: Instantiation DAMS-GCT
        logger.info("Building DAMS-GCT Adapter...")
        model_dams = build_dams_gct_adapter(config)

        # Test 3: Synthetic Forward Pass
        eeg_mock = torch.randn(bs, eeg_dim)
        eye_mock = torch.randn(bs, eye_dim)

        logger.info("Executing synthetic forward pass (MAET)...")
        _ = model_maet(eeg=eeg_mock, eye=eye_mock)

        logger.info("Executing synthetic forward pass (DAMS-GCT)...")
        _ = model_dams(eeg=eeg_mock, eye=eye_mock)

        logger.info("✅ All systems go. The environment is verified.")

    except Exception as e:
        logger.error(f"❌ Verification failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
