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

**Phase 1 (Current):** Exactly replicate the **MAET (Multimodal Adaptive Emotion Transformer)** from the SEED-VII paper (Jiang et al., IEEE TAFFC 2025).

**Target: 71.28%** (paper Table IV, multimodal EEG+Eye, subject-dependent 4-fold CV)

> ⚠️ **85.39% does NOT appear in the published paper.** It is not a valid target. All paper accuracies:
> - Multimodal EEG+Eye, subject-dependent → **71.28%** ← this is the target
> - EEG-only, subject-dependent → 58.11%
> - Eye-only, subject-dependent → 50.31%
> - Cross-subject LOSO → 40.90%

**Phase 2 (Future):** Improve MAET with **DAMS-GCT** (Dynamic Adaptive Multi-Scale Graph Convolutional Transformer):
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
- **EEG:** 62 channels × 5 frequency bands → **310-dim DE features** per window (LDS-smoothed)
- **Eye:** **33-dim** eye movement features per window
- **~3,487 windows** per subject
- **Labels:** 0=happy, 1=sad, 2=fear, 3=disgust, 4=surprise, 5=anger, 6=neutral
- **HPC path:** `/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII`
- **Local (Mac, mounted when on campus):** `/Volumes/inf_emotion_recognition/DataSet/SEED-VII`

**Data structure:**
```
SEED-VII/
├── EEG_features/1.mat ... 20.mat    # keys: de_LDS_1..80, shape (T, 5, 62)
├── EYE_features/1.mat ... 20.mat    # keys: '1'..'80', shape (T, 33)
├── save_info/*_save_info.csv        # emotion label (from path) + intensity score
└── emotion_label_and_stimuli_order.xlsx
```

### 2. Multiphysio HRC — Planned Phase 2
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
│       │   ├── maet.py                      # Main MAET class (exact replication of GitHub)
│       │   ├── transformer_blocks.py        # Mlp, Attention, Block (DropPath + LayerScale)
│       │   └── multi_view_embedding.py      # MultiViewEmbedding
│       ├── dams_gct.py                      # Phase 2 novel model (not started)
│       ├── fusion.py
│       └── uncertainty.py
├── configs/
│   └── maet_seed_vii.yaml                   # All hyperparameters + tuning grid
├── scripts/
│   ├── train_maet.slurm                     # Full 20-subject eval job (nmes_gpu, 48h)
│   └── tune_maet.slurm                      # HP tuning job (nmes_gpu, 12h)
├── train_maet.py                            # Main training script (see below for design)
├── sync_to_hpc.sh                           # rsync Mac → HPC
├── requirements.txt
├── MAET model.py                            # OFFICIAL GitHub reference — DO NOT MODIFY
└── README.md
```

---

## 🧠 MAET Architecture (Exact Replication)

Implementation in `src/models/maet/` matches https://github.com/935963004/MAET line-for-line.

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

### Key hyperparameters (`configs/maet_seed_vii.yaml`)
- `embed_dim: 64` — tuned in {32, 64}
- `num_views: 5`, `num_heads: 4`, `depth: 3` (2 Adaptive + 1 Mixture)
- `mlp_ratio: 4.0`, `qkv_bias: true`, `layer_scale_init_values: 0.1`
- `mixffn_start_layer_index: 2`
- `dropout: 0.1`, `attn_drop: 0.1`, `drop_path_rate: 0.1`
- `lr: 1e-4` — tuned in {3e-5, 1e-4, 3e-4}
- `weight_decay: 0.01` — tuned in {1e-4, 1e-2, 1e-1}
- `batch_size: 64`, `epochs: 200`, `patience: 30`, `val_frac: 0.2`
- `optimizer: adamw`, `scheduler: cosine_warmup` (10 warmup epochs)

### Forward signature
```python
model(eeg=eeg_tensor, eye=eye_tensor)
# Returns: {"logits": (B, 7), "probs": (B, 7)}
```

---

## 📋 train_maet.py — Design (current as of 1 Jun 2026)

### CV Protocol (CRITICAL — this was the biggest bug)
The paper (§III-C, §V-B) does **NOT** use leave-one-session-out. All 4 sessions are merged, then cut into **4 clip-level folds** where each fold = 5 clips from every session.

```python
def clip_to_fold(video_idx_1based):
    trial_within_session = (video_idx_1based - 1) % 20
    return trial_within_session // 5   # 0..3
```

Result: each fold = 20 clips (5 from each of the 4 sessions). Verified correct.

### Training Loop per Fold
```
3 train folds + 1 test fold
    └── clip-level val split (val_frac=0.2) carved from train folds
            └── z-score: fit on inner-train only → apply to inner-train, val, test
            └── train with early stopping on VAL accuracy (patience=30)
            └── save best-val checkpoint
            └── evaluate best checkpoint on TEST fold (test never used for selection)
```

### Key functions
- `clip_to_fold(v)` — maps clip 1..80 to fold 0..3
- `load_seed_vii_for_maet(data_dir)` — returns raw (un-normalised) arrays + `video_ids` for val splits
- `clip_level_val_split(video_ids, labels, val_frac, seed)` — clip-granularity, emotion-stratified val split
- `zscore_fit(x)` — returns mean/std from training windows only
- `train_one_fold(...)` — accepts optional `val_eeg/eye/labels`; does early stopping on val
- `run_evaluation(subjects, config, device, output_dir)` — full 4-fold CV
- `run_tuning(subjects, config, device, output_dir)` — HP grid search (val only, test never touched)

### CLI flags
```bash
# Run all 20 subjects (full eval)
python train_maet.py --config configs/maet_seed_vii.yaml --data-dir <path>

# Run one subject only (smoke test)
python train_maet.py --subject 1 --data-dir <path>

# Run a few subjects (comma-separated)
python train_maet.py --subject 1,2,3 --data-dir <path>

# HP tuning (never touches test fold)
python train_maet.py --tune --subject 1,2,3 --data-dir <path>

# Override specific HPs
python train_maet.py --lr 3e-4 --weight-decay 0.1 --embed-dim 32
```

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

### Workflow: Mac → HPC
```bash
# 1. Commit changes on Mac
git add -A && git commit -m "..." && git push

# 2. Sync to HPC
bash sync_to_hpc.sh

# 3. SSH in
ssh k25033735@hpc.create.kcl.ac.uk
cd ~/Kings_Final_Year_Project_Sync
```

### SLURM commands (always use --chdir so relative paths resolve)

```bash
DATA=/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII

# Quick smoke test — subject 1 only (~8 min on A100)
sbatch --job-name=maet_test --partition=nmes_gpu --gres=gpu:1 \
       --mem=32G --time=02:00:00 \
       --output=logs/maet_test_%j.out --error=logs/maet_test_%j.err \
       --chdir=$HOME/Kings_Final_Year_Project_Sync \
       --wrap="source activate emotion_env && export PYTHONNOUSERSITE=1 && \
               python train_maet.py --config configs/maet_seed_vii.yaml \
               --data-dir $DATA --subject 1 --device cuda \
               --output-dir runs/maet_test"

# HP tuning on 3 subjects (~3–4h)
sbatch scripts/tune_maet.slurm $DATA 1,2,3

# Full 20-subject eval (48h limit)
sbatch scripts/train_maet.slurm $DATA

# Monitor
squeue -u k25033735
cat logs/maet_<JOBID>.out
cat logs/maet_<JOBID>.err

# Cancel
scancel <JOBID>

# Load env manually (login node)
module load anaconda3/2022.10-gcc-13.2.0
source activate emotion_env
export PYTHONNOUSERSITE=1
```

> ⚠️ **`module load` only works with `#!/bin/bash -l`** (login shell). The `--wrap` flag uses a non-login shell, so omit `module load` there and rely on the full conda path instead. The `source activate` works because emotion_env is in PATH via `.bashrc`.

---

## 📊 Results History

### Run 1 — Job 32924775 | 27 Mar 2026 | BROKEN PROTOCOL
**Protocol:** Leave-one-session-out + z-score leakage + early stopping on test set  
**Overall: 39.3% ± 9.4%** — invalid, all three bugs present

### Run 2 — Job 34370773 | 1 Jun 2026 | PARTIAL FIX (subject 1 only)
**Protocol:** Correct clip-level folds + z-score fixed, BUT no val split → used final (most overfit) model  
**Subject 1: 41.70%** (folds: 29.7%, 36.4%, 45.4%, 55.2%)  
Train accuracy hit 100% by epoch 20 → extreme overfitting → final model useless

### Run 3 — Pending (next run)
**Protocol:** Correct folds + correct z-score + val-based early stopping + dropout=0.1  
**Expected:** Significantly above 41.7% for subject 1. Target overall: **71.28%**

---

## ✅ What Is Correct (Do Not Change)

- MAET architecture in `src/models/maet/` — exact match to official GitHub
- `model(eeg=..., eye=...)` returning `{"logits": ..., "probs": ...}` — correct
- EEG loading: `de_LDS_{video_idx}`, reshape `(T, 5, 62)` → `(T, 310)` — correct
- Eye loading: key = `str(video_idx)` — correct
- Clip-to-fold mapping via `clip_to_fold()` — verified (5 clips/session/fold)
- Z-score fit on inner-train only inside each fold — correct
- Val-based early stopping (test fold never used for selection) — correct
- `timm` installed in `emotion_env` on HPC — confirmed working

---

## 🔜 Immediate Next Steps

1. **Sync and resubmit subject 1 smoke test** with the overfitting fix:
   ```bash
   bash sync_to_hpc.sh
   # then on HPC: sbatch --wrap (see SLURM commands above)
   ```
2. **Check subject 1 result** — should be well above 41.7% with early stopping on val
3. **If subject 1 looks healthy → run HP tuning** on subjects 1,2,3:
   ```bash
   sbatch scripts/tune_maet.slurm $DATA 1,2,3
   ```
4. **Read tuning results** → `runs/maet_tune_<JOBID>/tuning_results.json`
5. **Full 20-subject eval** with best HPs:
   ```bash
   sbatch scripts/train_maet.slurm $DATA
   # or with tuned HPs: python train_maet.py --lr <best> --weight-decay <best> --embed-dim <best>
   ```
6. **Target: 71.28%** — if not reached, next levers are wider HP grid and/or longer patience

---

## 🔧 Environment & Dependencies

Key packages in `emotion_env`:
- `torch` (PyTorch with CUDA 11.8)
- `timm` — required for `DropPath`, `trunc_normal_` in transformer_blocks.py
- `scipy` — for `.mat` file loading
- `numpy`, `pandas`, `scikit-learn`
- `mne` — EEG processing
- `pyyaml`, `tqdm`, `openpyxl`

> **Always set `export PYTHONNOUSERSITE=1`** in any SLURM job to prevent `~/.local` packages from overriding the conda env.

---

## 📝 Notes for Claude

- Read `train_maet.py` before touching anything — it is the single source of truth for the training loop
- `MAET model.py` (root) is the official GitHub reference — compare against it when in doubt, never modify it
- Always `bash sync_to_hpc.sh` before submitting any HPC job
- GitHub username: `V1cky16112003`, repo: `Kings-final-year-project` (private)
- HPC username: `k25033735`
- The `Project Backup files/` directory contains sensitive files (API keys, private key, VPN config) — it is gitignored and must never be committed
