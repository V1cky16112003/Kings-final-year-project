# AGENTS.md

## Project

Multimodal Emotion Recognition (EEG + Eye). Phase 1: replicate MAET (Jiang et al., IEEE TAFFC 2025) on SEED-VII, target **71.28%** subject-dependent accuracy. Phase 2: DAMS-GCT (in progress, not yet trained).

**85.39% is NOT a valid target** — it does not appear in the paper. README mentions it but it's stale.

## Critical: CV Protocol

The paper does **NOT** use leave-one-session-out. All 4 sessions are merged, then split into **4 clip-level folds** (5 clips per session per fold). Every window of a clip stays in the same fold.

```python
def clip_to_fold(video_idx_1based):
    trial_within_session = (video_idx_1based - 1) % 20
    return trial_within_session // 5   # 0..3
```

## Training Loop per Fold

1. 3 train folds + 1 test fold
2. Carve clip-level val split (20%) from train folds — emotion-stratified
3. Z-score: fit on inner-train **only**, apply to val + test
4. Early-stop on **val** accuracy (patience=30). Test fold is never used for model selection.
5. Evaluate best-val checkpoint on test fold

AI agents have broken this three times (data leakage, test-as-val, missing early stopping). Do not change this pipeline.

## Commands

```bash
# Smoke test (1 subject, ~8 min on A100)
python train_maet.py --config configs/maet_seed_vii.yaml --data-dir <SEED-VII path> --subject 1

# Full 20-subject eval
python train_maet.py --config configs/maet_seed_vii.yaml --data-dir <SEED-VII path>

# HP tuning (test fold never touched)
python train_maet.py --config configs/maet_seed_vii.yaml --tune --subject 1,2,3 --data-dir <path>

# Override HPs from CLI
python train_maet.py --lr 3e-4 --weight-decay 0.1 --embed-dim 32 --data-dir <path>
```

Data paths: Mac `/Volumes/inf_emotion_recognition/DataSet/SEED-VII`, HPC `/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII`. The SEED-VII directory must be mounted/cached locally — no download script exists.

## Do Not Modify

- `src/models/maet/` — exact replication of official GitHub code, verified matching
- `MAET model.py` — official reference copy at repo root, read-only

The MAET forward signature is `model(eeg=..., eye=...)` → `{"logits": (B, 7), "probs": (B, 7)}`.

## Architecture

```
EEG (310) → MultiViewEmbedding (v=5) → [CLS_eeg | 5 tokens] ─┐
                                                               ├→ Adaptive × 2 + Mixture × 1
Eye  (33)  → MultiViewEmbedding (v=5) → [CLS_eye | 5 tokens] ─┘       │
                                                           Attention Fusion → Linear → 7
```

- `transformer_blocks.py`: `Mlp`, `Attention` (BEiT-style qkv_bias), `Block` (DropPath + LayerScale)
- `multi_view_embedding.py`: shared linear + per-view sigmoid gates + BatchNorm1d
- First 2 blocks = Adaptive (separate EEG/Eye FFN experts), block 3 = Mixture (shared Mix-FFN)

## SEED-VII Data Loading

- EEG: `de_LDS_{1..80}` in `EEG_features/{sid}.mat`, shape `(T, 5, 62)` → reshape to `(T, 310)`
- Eye: key `str(video_idx)` in `EYE_features/{sid}.mat`, shape `(T, 33)`
- Labels: parsed from `save_info/*_save_info.csv` (emotion in file path, NOT a column)
- Labels: 0=happy, 1=sad, 2=fear, 3=disgust, 4=surprise, 5=anger, 6=neutral

## HPC (KCL Rosalind)

- `ssh k25033735@hpc.create.kcl.ac.uk`, partition `nmes_gpu`, GPU A100-SXM4-40GB
- Conda env: `emotion_env` (`source activate emotion_env`)
- Project dir on HPC: `~/Kings_Final_Year_Project_Sync/`
- **Always** `export PYTHONNOUSERSITE=1` in SLURM jobs (prevents `~/.local` override)
- `module load` only works with `#!/bin/bash -l` (login shell). SLURM `--wrap` uses non-login shell — omit `module load` there, use `source activate` instead.
- Sync: `bash sync_to_hpc.sh` (rsync, excludes `.git`)
- SLURM scripts need `--chdir` so relative paths resolve

```bash
# Submit full eval
sbatch scripts/train_maet.slurm /scratch/prj/inf_emotion_recognition/DataSet/SEED-VII

# Submit tuning
sbatch scripts/tune_maet.slurm $DATA 1,2,3

# Monitor
squeue -u k25033735
```

## Two Model Systems

| | MAET (Phase 1) | DAMS-GCT (Phase 2) |
|---|---|---|
| Entry | `train_maet.py` | `train.py` + `evaluate.py` |
| Config | `configs/maet_seed_vii.yaml` | `configs/base.yaml` + `configs/hpc_*.yaml` |
| Model | `src/models/maet/` | `src/models/dams_gct.py` + `graph_encoder.py`, `fusion.py`, etc. |
| Dataset | SEED-VII only | SEED-VII + Multiphysio HRC |
| CV | Subject-dependent 4-fold clip-level | LOSO (configurable) |

DAMS-GCT is implemented but not yet trained end-to-end. Its components (graph encoder, fusion, uncertainty heads) are in `src/models/`.

## Key Dependencies

- `timm` — required for `DropPath`, `trunc_normal_` in MAET transformer blocks. Not optional.
- `scipy` — `.mat` file loading for SEED-VII
- PyTorch with CUDA 11.8 on HPC

## Conventions

- No test suite exists. Smoke-test with `python train_maet.py --subject 1`.
- `test_forward.py` / `test_loader.py` are ad-hoc manual scripts, not pytest.
- `runs/` is gitignored (checkpoints, logs). Don't try to commit model weights.
- `Project Backup files/` contains credentials and is gitignored — never commit.
- Config overrides happen via CLI flags, not by editing YAML for one-off runs.
