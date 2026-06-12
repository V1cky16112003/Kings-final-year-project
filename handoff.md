# Handoff — MAET / SEED-VII Replication (Final Year Project)

**Last updated:** 2026-06-12  
**Owner:** Vignesh Ram Sivakumar (K25033735), KCL · Supervisor: Helen Yannakoudakis  
**Repo:** https://github.com/V1cky16112003/Kings-final-year-project (private)  
**Branch:** `phase2-hybrid-mer` (pushed, HPC synced)

---

## TL;DR (read this first)

- **Phase 1 honest baseline: 53.41% ± 9.66%** (paper claims 71.28% — proved irreproducible;
  oracle ceiling 58.21%). This is our comparison anchor for everything that follows.
- **This session:** built `tuned_training/` — a fully paper-faithful reimplementation with
  10 targeted changes vs the official GitHub code, none of which touched the original `src/`.
- **Immediate action:** SSH to HPC, run the smoke test, then Stage 1 full eval. Results will
  tell us whether the paper-faithful changes move the needle on the 53.41% baseline.
- **Phase 2 (after tuned_training results are in):** GCN spatial encoder over 62 EEG channels.

---

## What was done this session (12 Jun 2026, evening)

### 10 paper-faithful changes implemented in `tuned_training/`

All changes live in `tuned_training/`. The original `src/`, `configs/`, and `train_maet.py`
are **untouched**. Every change was verified against the paper PDF (Jiang et al., TAFFC 2025).

| # | Change | File | Why |
|---|--------|------|-----|
| 1 | Multi-View Embedding: v independent linears + 1 shared gate | `src/models/maet/multi_view_embedding.py` | Paper Eqs. 1–3; official code had it inverted |
| 2 | Attention scale = 1/√d_e (not 1/√(d_e/h)) | `src/models/maet/transformer_blocks.py` | Paper Eq. 5: Q_i K_i^T / √d_e |
| 3 | layer_scale_init_values=None → γ=1.0 plain residual | `transformer_blocks.py` + config | Layer scale not in paper |
| 4 | drop_path_rate=0.0 | config | Stochastic depth not in paper |
| 5 | Two-stage unimodal protocol (--prompt-tune-from) | `train_maet.py` + `maet.py` | Paper §IV-A4: freeze backbone, tune prompts + unimodal head |
| 6 | Mixture block: Post-LN + ReLU | `transformer_blocks.py` | "follows vanilla Transformer" = Vaswani 2017 |
| 7 | epochs: 100 (from 200) | config | ~5,400 iterations on SEED-VII (small dataset) |
| 8 | dropout=0.0, attn_drop=0.0 | config | No regularisation in paper on small dataset |
| 9 | scheduler="none" → constant LR | config + `train_maet.py` | No warmup or cosine decay |
| 10 | Xavier uniform init for Mixture block FFN | `maet.py` | Vanilla Transformer (Vaswani 2017) uses Xavier |

**Additional fix (verified during double-check):** `mlp_text`/`mlp_imag` (EEG-FFN/EYE-FFN)
are now only allocated in Adaptive blocks, not in the Mixture block — removing ~66K dead
parameters. Paper Fig. 3 + §IV-A2 confirm Mixture block only has Mix-FFN.

### What was verified correct (unchanged from original)

These were audited line-by-line against the paper and confirmed correct — no changes needed:

- CV protocol: clip-level 4-fold, mixing all sessions (`clip_to_fold`, paper §III-C)
- Global per-subject z-score normalisation (paper §V-D / Fig.5)
- Attention fusion of EEG + Eye CLS tokens (Eqs. 6–7)
- Three classification heads: `head` (multimodal), `head_eeg`, `head_eye`
- Gradient clipping = 1.0, mlp_ratio = 4.0 ✓ (paper §V-A confirmed)
- AdamW optimiser with tuning grid {3e-5, 1e-4, 3e-4} × {1e-4, 1e-2, 1e-1}

---

## `tuned_training/` directory layout

```
tuned_training/
├── configs/
│   └── maet_seed_vii.yaml          ← paper-faithful config (10 changes)
├── src/
│   └── models/maet/
│       ├── maet.py                 ← Changes 3, 5, 10
│       ├── transformer_blocks.py   ← Changes 2, 3, 6 + Adaptive-only FFN fix
│       └── multi_view_embedding.py ← Change 1
├── scripts/
│   ├── smoke_test.slurm            ← subject 1 only, ~8 min
│   ├── train_stage1.slurm          ← full 20-subject multimodal eval + saves checkpoints
│   ├── stage2_eeg.slurm            ← EEG-only prompt-tune from Stage 1
│   └── stage2_eye.slurm            ← Eye-only prompt-tune from Stage 1
└── train_maet.py                   ← Changes 5, 9 (constant LR, prompt-tune flags)
```

---

## How to run on HPC

```bash
ssh k25033735@hpc.create.kcl.ac.uk
cd ~/Kings_Final_Year_Project_Sync
DATA=/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII
mkdir -p logs
```

### Step 1 — Smoke test (subject 1, ~8 min)
```bash
sbatch tuned_training/scripts/smoke_test.slurm $DATA
# watch: squeue -u k25033735
# read:  cat logs/maet_tuned_smoke_<JOBID>.out
```
Healthy result: subject 1 should score somewhere between 40–65%. If it crashes, check the error log.

### Step 2 — Stage 1: full multimodal eval, 20 subjects (~48h)
```bash
sbatch tuned_training/scripts/train_stage1.slurm $DATA
# note the job ID, e.g. 12345
# result: tuned_training/runs/stage1_12345/results.json  (target 71.28%)
```
This also saves per-fold checkpoints at `tuned_training/runs/stage1_12345/checkpoints/`.

### Step 3 — Stage 2: EEG-only + Eye-only (after Stage 1 finishes, ~24h each)
```bash
# Replace 12345 with your actual Stage 1 job ID
sbatch tuned_training/scripts/stage2_eeg.slurm $DATA tuned_training/runs/stage1_12345
sbatch tuned_training/scripts/stage2_eye.slurm $DATA tuned_training/runs/stage1_12345
# results: tuned_training/runs/stage2_eeg_<ID>/results.json  (target 58.11%)
#          tuned_training/runs/stage2_eye_<ID>/results.json  (target 50.31%)
```

### Paper targets
| Mode | Paper Table IV | Our baseline |
|------|---------------|--------------|
| Multimodal EEG+Eye (Stage 1) | 71.28% | 53.41% |
| EEG-only (Stage 2) | 58.11% | not yet run |
| Eye-only (Stage 2) | 50.31% | not yet run |

---

## All measured results (history)

| Run | Config | Accuracy | Notes |
|-----|--------|----------|-------|
| Run 7 | no-val, paper-faithful, d_e=64 | **53.41% ± 9.66%** | ← honest baseline |
| Run 8 | val early-stopping, d_e=64 | 47.24% ± 9.00% | early stopping hurts |
| Run 9 | per-subject HP-tuned (val) | 47.23% ± 9.27% | val too small → bad selection |
| Run 9 oracle | best HP picked on test (cheating) | **58.21% ± 8.66%** | hard ceiling |
| Run 10 | d_e=256, no-val (exploratory) | 54.79% ± 10.20% | +1.38 pts only; not the fix |
| tuned Stage 1 | all 10 changes, no-val | **TBD** | submit smoke test |
| tuned Stage 2 EEG | prompt-tune from Stage 1 | **TBD** | after Stage 1 |
| tuned Stage 2 Eye | prompt-tune from Stage 1 | **TBD** | after Stage 1 |
| Paper claim | — | 71.28% | irreproducible |

---

## Why 71.28% is irreproducible

The paper's §V-B describes the exact same protocol we use (clip-level folds, global z-score,
no intensity filter, cross-entropy). Yet even an oracle peaks at 58.21%. The most likely
explanation: the paper used **window-level val splitting** for early stopping — never stated in
§V-B, but with LDS-smoothed features, consecutive windows are near-identical, giving a trivially
perfect stopping signal → inflated test accuracy. Supporting evidence: paper's own Table VI
unfiltered MAET = **52.86% ≈ our 53.41% ✓**.

---

## Git state

```
branch: phase2-hybrid-mer  (clean, pushed to GitHub, HPC synced)

Recent commits:
  86cbf37  feat(tuned_training): add SLURM scripts for smoke test, Stage 1, Stage 2
  41c01c4  fix(tuned_training): only allocate EEG-FFN/EYE-FFN in Adaptive blocks
  e63e802  feat(tuned_training): implement all 10 paper-faithful MAET changes
  9eaa2f6  (earlier phase 2 scaffold work)
```

---

## HPC operational notes

| Detail | Value |
|--------|-------|
| Login | `ssh k25033735@hpc.create.kcl.ac.uk` |
| Project dir | `~/Kings_Final_Year_Project_Sync/` |
| Data (compute nodes) | `/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII` |
| Data (login node only) | `/rds/prj/inf_emotion_recognition/DataSet/SEED-VII` |
| Python | `~/.conda/envs/emotion_env/bin/python` |
| GPU partition | `nmes_gpu` (A100-SXM4-40GB) |
| Always set | `export PYTHONNOUSERSITE=1` |

---

## Open items / caveats

- `preliminary_report.md` / `preliminary_report.tex` still cite **52.46%** (old invalid result).
  Update to **53.41%** before submission.
- Once `tuned_training/` Stage 1 results are in, decide whether they beat 53.41%.
  If yes → use tuned_training as the new baseline for Phase 2. If not → document why and
  proceed with 53.41% as Phase 2 starting point.
- Phase 2 GCN scaffold is at `src/models/graph_encoder.py` (DynamicGraphEncoder, 251 lines)
  and `src/models/fusion.py` (CrossModalAttentionFusion, 142 lines) — not yet integrated.
  Do not modify `src/models/dams_gct.py` (MultiPhysio-oriented, wrong target for SEED-VII).
