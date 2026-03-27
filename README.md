# DAMS-GCT — Uncertainty-Aware Multimodal Emotion Recognition

**D**ual-**A**ttention **M**ulti-**S**cale **G**raph **C**onvolutional **T**ransformer for emotion recognition using physiological signals with evidential uncertainty quantification.

## Architecture

```
Signals → [Dynamic GCN (EEG)] + [CNN+BiLSTM (peripheral)] →
        → [Multi-Scale Temporal Transformer (1s/3s/5s)] →
        → [Cross-Modal Attention Fusion (modality dropout)] →
        → [Evidential Heads (Dirichlet + NIG)] →
        → Predictions + Uncertainty Decomposition
```

## Datasets

| Dataset | Signals | Classes | Size |
|---|---|---|---|
| **SEED-VII** | 62-ch EEG + eye tracking | 7 emotions | ~170 GB |
| **MultiPhysio-HRC** | 32-ch EEG + ECG + EDA + EMG + RESP + facial | VAD + stress | ~20 GB |

## Quick Start

```bash
pip install -r requirements.txt

# SEED-VII
python train.py --config configs/seed_vii.yaml --device cuda

# MultiPhysio-HRC
python train.py --config configs/multiphysio_hrc.yaml --device cuda

# Evaluate
python evaluate.py --checkpoint runs/best.pt --config configs/seed_vii.yaml --plots

# On Rosalind HPC
sbatch scripts/run_rosalind.sh
```

## Project Structure

```
├── configs/                   # YAML configs (base + per-dataset)
├── src/
│   ├── data/                  # SEED-VII + MultiPhysio-HRC loaders
│   ├── features/              # EEG DE features, physiological features
│   ├── models/
│   │   ├── graph_encoder.py   # Dynamic GCN + dual attention
│   │   ├── temporal_transformer.py  # Multi-scale Transformer
│   │   ├── unimodal.py        # Peripheral CNN+BiLSTM
│   │   ├── fusion.py          # Cross-modal attention + modality dropout
│   │   ├── uncertainty.py     # Dirichlet + NIG evidential heads
│   │   └── dams_gct.py        # Main model
│   ├── training/              # Losses + trainer (LOSO, cosine warmup)
│   └── evaluation/            # Metrics + visualisation
├── scripts/run_rosalind.sh    # SLURM template for KCL HPC
├── train.py
└── evaluate.py
```

## Key Features

- **Dynamic GCN** with learnable adjacency (62-node EEG graph)
- **Multi-scale temporal Transformer** (captures fast + slow dynamics)
- **Modality dropout** (p=0.2 — forces robustness)
- **Evidential uncertainty** (sampling-free aleatoric/epistemic decomposition)
- **LOSO cross-validation** with cosine warmup + gradient accumulation
- **Mixup + label smoothing** for regularisation
