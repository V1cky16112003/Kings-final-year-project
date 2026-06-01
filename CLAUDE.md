# CLAUDE.md — Project Context for Claude

> This file gives you full context to continue work on this project without prior conversation history.
> Read this entirely before doing anything.

---

## 👤 Who You're Helping

- **Name:** Vignesh Ram Sivakumar
- **Student ID:** K25033735
- **University:** King's College London
- **Supervisor:** Helen Yannakoudakis
- **Project:** Final Year Project — Multimodal Emotion Recognition using EEG + Eye signals

---

## 🎯 Project Goal

**Phase 1 (Current):** Exactly replicate the **MAET (Multimodal Adaptive Emotion Transformer)** from the SEED-VII paper (Jiang et al., IEEE TAFFC 2025). Target accuracy: **85.39%** on subject-dependent 4-fold cross-validation.

**Phase 2 (Future):** Improve MAET with a novel architecture called **DAMS-GCT** (Dynamic Adaptive Multi-Scale Graph Convolutional Transformer) featuring:
- GCN spatial encoder for EEG electrode relationships
- Uncertainty quantification via Monte Carlo Dropout
- Cross-modal attention fusion with modality dropout

---

## 📁 Project Location

```
/Users/v1cky1611/Documents/King's final year project/
```

**GitHub (private):** https://github.com/V1cky16112003/Kings-final-year-project

---

## 📦 Datasets

### 1. SEED-VII — PRIMARY (In Use)
- **Paper:** Jiang et al., IEEE TAFFC 2025
- **Official MAET code:** https://github.com/935963004/MAET
- **20 subjects**, 4 sessions each, 80 video clips, **7 emotion classes**
- **EEG:** 62 channels × 5 frequency bands → **310-dim DE features** per time window (LDS-smoothed)
- **Eye:** **33-dim** eye movement features per time window
- **~3,487 windows** per subject
- **Labels:** 0=happy, 1=sad, 2=fear, 3=disgust, 4=surprise, 5=anger, 6=neutral
- **Local (Mac, mounted):** `/Volumes/inf_emotion_recognition/DataSet/SEED-VII`
- **HPC path:** `/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII`

**Data structure:**
```
SEED-VII/
├── EEG_features/1.mat ... 20.mat    # keys: de_LDS_1..80, shape (T, 5, 62)
├── EYE_features/1.mat ... 20.mat    # keys: '1'..'80', shape (T, 33)
├── save_info/*_save_info.csv        # emotion label (from path) + intensity score
└── emotion_label_and_stimuli_order.xlsx
```

### 2. Multiphysio HRC — Planned Phase 2
- Source: https://zenodo.org/records/18668043
- EEG + ECG + EMG + GSR during Human-Robot Collaboration
- Available on HPC

### 3. PhyMER — Future
- EEG + EDA + BVP + HR + Skin Temp + Big-5 Personality
- Local: `/Users/v1cky1611/Documents/project kings/Main datasets/PhyMER`

---

## 🏗️ Codebase Structure

```
King's final year project/
├── src/
│   └── models/
│       ├── maet/
│       │   ├── __init__.py                  # exports MAET, build_maet
│       │   ├── maet.py                      # Main MAET class (EXACT replication of GitHub)
│       │   ├── transformer_blocks.py        # Mlp, Attention, Block (with DropPath + LayerScale)
│       │   └── multi_view_embedding.py      # MultiViewEmbedding
│       ├── dams_gct.py                      # Phase 2 novel model
│       ├── fusion.py
│       └── uncertainty.py
├── configs/
│   ├── maet_seed_vii.yaml                   # Paper-exact hyperparameters
│   └── hpc_multiphysio_hrc.yaml
├── scripts/
│   └── train_maet.slurm                     # SLURM job for KCL Rosalind
├── train_maet.py                            # Main training script
├── evaluate.py
├── sync_to_hpc.sh                           # rsync to HPC
├── requirements.txt                         # includes: torch, timm, scipy, mne, etc.
├── MAET model.py                            # OFFICIAL reference code from GitHub (DO NOT MODIFY)
└── README.md
```

---

## 🧠 MAET Architecture (Exact Replication)

The implementation in `src/models/maet/` is an **exact replication** of https://github.com/935963004/MAET.

### Pipeline
```
EEG (310)  → MultiViewEmbedding (v=5) → [CLS_eeg | 5 tokens] ─┐
                                                                  ├→ Adaptive Transformer × 2 (La=2)
Eye  (33)  → MultiViewEmbedding (v=5) → [CLS_eye | 5 tokens] ─┘       │
                                                                  Mixture Transformer × 1 (Lm=1)
                                                                         │
                                                                  Attention Fusion (CLS tokens)
                                                                         │
                                                                  Linear → 7 classes
```

### Key hyperparameters (from configs/maet_seed_vii.yaml)
- `embed_dim: 64` (d_e)
- `num_views: 5` (v — multi-view tokens per modality)
- `num_heads: 4`
- `depth: 3` (2 Adaptive + 1 Mixture)
- `mlp_ratio: 4.0`
- `qkv_bias: true` (BEiT-style separate q/v bias)
- `layer_scale_init_values: 0.1` (γ₁, γ₂ learnable scalars)
- `mixffn_start_layer_index: 2` (layers 0,1 = Adaptive; layer 2 = Mixture)
- `lr: 1e-4`, `batch_size: 64`, `epochs: 200`
- `optimizer: adamw`, `weight_decay: 0.01`
- `scheduler: cosine_warmup` (10 warmup epochs)

### MAET.forward() signature
```python
model(eeg=eeg_tensor, eye=eye_tensor)
# Returns: {"logits": (B, 7), "probs": (B, 7)}
# NOT eeg_features= or eye_features= — that caused a bug
```

### Classes in src/models/maet/maet.py
- `MultiViewEmbedding` — shared linear + view-specific sigmoid gates (transform1 + transform2) + BatchNorm1d
- `Fusion` — attention-weighted sum: projects CLS tokens to scalars, softmax, weighted sum
- `MAET` — main class with separate `eeg_cls_token` and `eye_cls_token`, `trunc_normal_` init
- `build_maet(config)` — factory function used by train_maet.py

### Classes in src/models/maet/transformer_blocks.py
- `Mlp` — 2-layer GELU MLP
- `Attention` — custom MHSA with separate q_bias/v_bias (no k_bias), F.linear for efficiency
- `Block` — unified adaptive+mixture block:
  - `norm2_text` + `mlp_text` = EEG expert FFN
  - `norm2_imag` + `mlp_imag` = Eye expert FFN
  - `mlp_vl` + `norm2_vl` = Mix-FFN (only when `with_mixffn=True`)
  - `gamma_1`, `gamma_2` = layer scale parameters
  - `drop_path` = DropPath from timm

---

## 🖥️ HPC — KCL Rosalind

| Detail | Value |
|---|---|
| Login | `ssh k25033735@hpc.create.kcl.ac.uk` |
| GPU | NVIDIA A100-SXM4-40GB |
| Partition | `nmes_gpu` |
| Conda env | `emotion_env` (at `~/.conda/envs/emotion_env`) |
| Project dir | `~/Kings_Final_Year_Project_Sync/` |
| MFA required | Weekly at https://portal.er.kcl.ac.uk/mfa/ |

### HPC Storage
| Path | Type | Quota |
|---|---|---|
| `/users/k25033735/` | Home (backed up) | 50 GB |
| `/scratch/prj/inf_emotion_recognition/` | Fast scratch | 1 TB |
| `/rds/prj/inf_emotion_recognition/` | RDS (backed up) | 2.2 TB |

### Key HPC Commands
```bash
# Sync from Mac to HPC
bash sync_to_hpc.sh

# Submit training job
sbatch scripts/train_maet.slurm /scratch/prj/inf_emotion_recognition/DataSet/SEED-VII

# Monitor
squeue -u k25033735
tail -f logs/maet_<JOBID>.err

# Cancel job
scancel <JOBID>

# Load env on HPC login node
module load anaconda3/2022.10-gcc-13.2.0
source activate emotion_env
export PYTHONNOUSERSITE=1
```

### SLURM script location
`scripts/train_maet.slurm` — targets `nmes_gpu`, uses `#!/bin/bash -l` (login shell) so `module` works

---

## 📊 Current Results

**Run:** Job 32924775 | A100-SXM4-40GB | 27 March 2026

| Subject | Mean Acc | Subject | Mean Acc |
|---|---|---|---|
| 1 | 35.1% | 11 | 27.1% |
| 2 | 31.8% | 12 | 59.1% |
| 3 | 25.8% | 13 | 39.2% |
| 4 | 47.8% | 14 | 60.9% |
| 5 | 47.2% | 15 | 42.6% |
| 6 | 38.6% | 16 | 38.6% |
| 7 | 51.6% | 17 | 30.2% |
| 8 | 37.1% | 18 | 34.2% |
| 9 | 37.2% | 19 | 40.4% |
| 10 | 41.3% | 20 | 31.7% |

**Overall: 39.3% ± 9.4% vs Target: 85.39%**

### Saved Model Checkpoints
- **Scratch:** `/scratch/prj/inf_emotion_recognition/models/SEED_VII_paper_replication/`
- **RDS (backed up):** `/rds/prj/inf_emotion_recognition/models/SEED_VII_paper_replication/`
- Structure: `subject_<N>/fold_<K>/best.pt`

---

## 🐛 Known Bugs — MUST FIX BEFORE NEXT RUN

### Bug 1: Z-Score Data Leakage (HIGH PRIORITY)
**File:** `train_maet.py`, lines ~209–218  
**Problem:** Z-score mean/std is computed across ALL 4 sessions before the fold split:
```python
# WRONG — computed on all data including test session
eeg_mean = eeg_concat.mean(axis=0, keepdims=True)
eeg_std  = eeg_concat.std(axis=0, keepdims=True)
eeg_concat = (eeg_concat - eeg_mean) / eeg_std
```
**Fix:** Move Z-score computation INSIDE the fold loop, compute on training sessions only, then apply to test:
```python
# Inside fold loop, after train/test split:
eeg_mean = train_eeg.mean(axis=0, keepdims=True)
eeg_std  = train_eeg.std(axis=0, keepdims=True)
eeg_std[eeg_std < 1e-8] = 1.0
train_eeg = (train_eeg - eeg_mean) / eeg_std
test_eeg  = (test_eeg  - eeg_mean) / eeg_std   # use TRAIN stats on test
# Same for eye features
```

### Bug 2: Test Set Used as Validation (HIGH PRIORITY)
**File:** `train_maet.py`, `train_one_fold()` function  
**Problem:** The `test_loader` is used BOTH for early stopping (every epoch) AND final evaluation. This lets early stopping peak at the test set and saves the checkpoint that happened to score best on test data.  
**Fix:** The paper does NOT use early stopping. Train for full 200 epochs, save checkpoint at the last epoch (or track best on a proper held-out val split carved from training sessions only).

---

## ✅ What Is Correct (Don't Change These)

- The MAET architecture in `src/models/maet/` is an exact replication of the official GitHub
- `model.forward(eeg=..., eye=...)` returning `{"logits": ..., "probs": ...}` — correct
- 4-fold leave-one-session-out CV structure — correct
- Label extraction from save_info CSVs — correct
- EEG loading: `de_LDS_{video_idx}`, reshape `(T, 5, 62)` → `(T, 310)` — correct
- Eye loading: key = `str(video_idx)` — correct
- `timm` installed in `emotion_env` on HPC — confirmed working

---

## 🔜 Immediate Next Steps

1. **Fix Bug 1** — Z-score normalisation inside fold loop (train stats only)
2. **Fix Bug 2** — Remove early stopping, train full 200 epochs
3. **Re-run on HPC** — `bash sync_to_hpc.sh && sbatch scripts/train_maet.slurm /scratch/prj/...`
4. **Verify ~85% accuracy**
5. **Begin Phase 2** — DAMS-GCT (see `dams_gct_improvement_plan.md` in brain dir)

---

## 🔧 Environment & Dependencies

Key packages in `emotion_env`:
- `torch` (PyTorch with CUDA 11.8)
- `timm` — required for `DropPath`, `trunc_normal_` in transformer_blocks.py
- `scipy` — for `.mat` file loading
- `numpy`, `pandas`, `scikit-learn`
- `mne` — EEG processing
- `pyyaml`, `tqdm`, `openpyxl`

> **Important:** Always set `export PYTHONNOUSERSITE=1` in the SLURM script to prevent `~/.local` packages from overriding the conda env.

---

## 📝 Notes for Claude

- When making edits to training files, always check `train_maet.py` first — it has the data loading and training loop
- The official reference code is in `MAET model.py` (root) — compare against this when in doubt
- Never modify `MAET model.py` — it's the original GitHub code kept as reference
- Always sync to HPC with `bash sync_to_hpc.sh` before submitting any job
- GitHub username: `V1cky16112003`, repo: `Kings-final-year-project` (private)
- HPC username: `k25033735`
