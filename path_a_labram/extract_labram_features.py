#!/usr/bin/env python3
# Extract LaBraM-Base CLS-token embeddings from the SEED-VII
# EEG_preprocessed clips.
#
# Every 1-second window (62 channels by 200 samples) of every clip goes through
# a frozen LaBraM-Base, and what comes out is the mean-pooled patch token, 200
# dimensions. The result lands in labram_features/N.mat with keys '1'..'80',
# each (T_windows, 200).
#
# That is a drop-in for the DE features in EEG_features/, which are (T, 310).
# Only the dimension changes.
#
# Usage:
#     python extract_labram_features.py \
#         --data-dir /scratch/prj/inf_emotion_recognition/DataSet/SEED-VII \
#         --labram-dir /users/k25033735/Kings_Final_Year_Project_Sync/LaBraM \
#         --output-dir /scratch/prj/inf_emotion_recognition/DataSet/SEED-VII/labram_features \
#         --device cuda

import argparse
import json
import logging
import os
import sys

import numpy as np
import scipy.io as sio
import torch

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# SEED-VII channel names in the order they appear in EEG_preprocessed mats.
# Uppercased to match LaBraM's standard_1020 list.
SEED7_CH = [
    "FP1","FPZ","FP2","AF3","AF4","F7","F5","F3","F1","FZ","F2","F4","F6","F8",
    "FT7","FC5","FC3","FC1","FCZ","FC2","FC4","FC6","FT8","T7","C5","C3","C1","CZ",
    "C2","C4","C6","T8","TP7","CP5","CP3","CP1","CPZ","CP2","CP4","CP6","TP8",
    "P7","P5","P3","P1","PZ","P2","P4","P6","P8",
    "PO7","PO5","PO3","POZ","PO4","PO6","PO8","CB1","O1","OZ","O2","CB2",
]


def build_input_chans(labram_dir: str):
    # Build the input_chans list for the 62 SEED-VII channels.
    # Read standard_1020 without importing utils, which drags in tensorboardX
    # and h5py that we do not otherwise need.
    import importlib.util, types
    # A minimal stub, just enough for utils.py to be partially evaluated
    stub = types.ModuleType("utils_stub")
    spec = importlib.util.spec_from_file_location(
        "labram_utils", os.path.join(labram_dir, "utils.py")
    )
    # Instead of running the full module, just extract the list manually
    with open(os.path.join(labram_dir, "utils.py")) as f:
        src = f.read()
    # Find standard_1020 = [...]
    start = src.index("standard_1020 = [")
    end = src.index("]", start) + 1
    standard_1020 = eval(src[start + len("standard_1020 = "):end])

    input_chans = [0]  # slot 0 = CLS token positional embedding
    for ch in SEED7_CH:
        input_chans.append(standard_1020.index(ch) + 1)
    log.info(f"Channel mapping: {len(input_chans)-1} channels resolved, "
             f"max pos-embed index={max(input_chans)}")
    return input_chans


def load_labram(labram_dir: str, checkpoint: str, device: torch.device):
    # Load LaBraM-Base from a checkpoint, frozen.
    sys.path.insert(0, labram_dir)
    import modeling_finetune as labram_models  # noqa: F401
    import timm
    model = timm.create_model("labram_base_patch200_200", pretrained=False)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    # KD checkpoint: backbone weights live under "student.*" namespace
    if any(k.startswith("student.") for k in state.keys()):
        log.info("Detected KD checkpoint — stripping 'student.' prefix")
        state = {k[len("student."):]: v for k, v in state.items()
                 if k.startswith("student.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        log.warning(f"Missing keys ({len(missing)}): {missing[:5]} ...")
    if unexpected:
        log.warning(f"Unexpected keys ({len(unexpected)}): {unexpected[:5]} ...")
    model.eval()
    model.to(device)
    log.info(f"LaBraM-Base loaded ({sum(p.numel() for p in model.parameters()):,} params)")
    return model


def extract_subject(subject_id: int, preprocessed_dir: str, labram,
                    input_chans_t: torch.Tensor, device: torch.device,
                    batch_size: int = 256) -> dict:
    # Extract LaBraM embeddings for every clip belonging to one subject.
    mat_path = os.path.join(preprocessed_dir, f"{subject_id}.mat")
    m = sio.loadmat(mat_path)

    results = {}
    for vid_idx in range(1, 81):
        key = str(vid_idx)
        if key not in m:
            continue
        eeg = m[key].astype(np.float32)  # (62, T_samples)
        if eeg.ndim != 2 or eeg.shape[0] != 62:
            log.warning(f"  Subject {subject_id} clip {vid_idx}: unexpected shape {eeg.shape}")
            continue

        T = eeg.shape[1]
        n_windows = T // 200
        if n_windows == 0:
            continue

        # Slice into 1-second windows and reshape to LaBraM format:
        # (n_windows, 62, 1, 200) = (batch, n_channels, n_patches, patch_size)
        windows = np.stack([eeg[:, i*200:(i+1)*200] for i in range(n_windows)])
        x = torch.tensor(windows / 100.0, dtype=torch.float32).unsqueeze(2)

        embeddings = []
        for start in range(0, n_windows, batch_size):
            batch = x[start:start + batch_size].to(device)
            with torch.no_grad():
                # return_patch_tokens=True → mean over patch tokens (not CLS)
                # gives richer spatial representation than a single CLS
                emb = labram.forward_features(
                    batch,
                    input_chans=input_chans_t,
                    return_patch_tokens=True,
                )               # (B, n_channels, embed_dim) or (B, n_channels*n_patches, 200)
                emb = emb.mean(dim=1)   # (B, 200), average over channel-patch tokens
            embeddings.append(emb.cpu().numpy())
        results[key] = np.concatenate(embeddings, axis=0)  # (n_windows, 200)

    n_wins = sum(v.shape[0] for v in results.values())
    log.info(f"  Subject {subject_id}: {len(results)} clips, {n_wins} windows → 200-dim")
    return results


def main():
    parser = argparse.ArgumentParser(description="LaBraM offline feature extraction for SEED-VII")
    parser.add_argument("--data-dir", required=True,
                        help="Root of SEED-VII dataset (contains EEG_preprocessed/)")
    parser.add_argument("--labram-dir", required=True,
                        help="Path to cloned LaBraM repository")
    parser.add_argument("--checkpoint", default=None,
                        help="LaBraM checkpoint (.pth). Defaults to <labram-dir>/checkpoints/labram-base.pth")
    parser.add_argument("--output-dir", required=True,
                        help="Where to write labram_features/N.mat files")
    parser.add_argument("--subjects", default=None,
                        help="Comma-separated subject IDs (default: 1..20)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    checkpoint = args.checkpoint or os.path.join(
        args.labram_dir, "checkpoints", "labram-base.pth"
    )
    if not os.path.exists(checkpoint):
        log.error(f"Checkpoint not found: {checkpoint}")
        sys.exit(1)

    input_chans = build_input_chans(args.labram_dir)
    input_chans_t = torch.tensor(input_chans, dtype=torch.long).to(device)

    labram = load_labram(args.labram_dir, checkpoint, device)

    preprocessed_dir = os.path.join(args.data_dir, "EEG_preprocessed")
    if not os.path.isdir(preprocessed_dir):
        log.error(f"EEG_preprocessed not found at {preprocessed_dir}")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    subjects = list(range(1, 21))
    if args.subjects:
        subjects = [int(s.strip()) for s in args.subjects.split(",") if s.strip()]

    log.info(f"Extracting {len(subjects)} subjects → {args.output_dir}")
    for s in subjects:
        results = extract_subject(s, preprocessed_dir, labram, input_chans_t,
                                  device, args.batch_size)
        if not results:
            log.warning(f"  Subject {s}: no clips found, skipping")
            continue
        out_path = os.path.join(args.output_dir, f"{s}.mat")
        sio.savemat(out_path, results)

    meta = {
        "embed_dim": 200,
        "model": "labram_base_patch200_200",
        "checkpoint": checkpoint,
        "subjects": subjects,
        "patch_size_samples": 200,
        "sampling_rate_hz": 200,
        "normalization": "divide_by_100_uV",
        "output_keys": "str(video_idx) 1..80",
        "output_shape": "(T_windows, 200)",
    }
    with open(os.path.join(args.output_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    log.info("Done.")


if __name__ == "__main__":
    main()
