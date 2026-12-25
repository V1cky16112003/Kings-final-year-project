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

> **UPDATE (Dec 2026):** W6 is done. The MSc Data Science is completed (distinction on project
> and overall, 10 Nov 2026). The status block below is historical.
>
> **STATUS AS OF 10 JUL 2026 (W1–W5 CLOSED, W6 NEXT) — read this before anything below.**
> All experiments are complete. The dissertation contribution is: (1) a reproducibility
> critique proving 71.28% is a within-clip leakage artifact (cliff at block_size≈44,
> +0.17pp match); (2) Phase-2 leakage-robustness study — DAMS-GCT (42.34%), SSL
> pretraining (42.4%), and IA-MAET variants (47-48%) all null under honest protocol;
> (3) IA-MAET dual-protocol experiment showing ~24-25pp inflation is protocol-driven,
> not architecture-driven. **Only W6 (dissertation write-up) remains.**
>
> **BASELINE DECISION (10 Jul 2026):** The leaky protocol (~71.28%, reproduced at
> 71.45% with block_size=44) is the **primary baseline** for all future work and
> comparisons — we assume the paper used this protocol (inadvertently) and replicate
> it as-is. Honest-protocol numbers (53.4%, 48.2%) are kept aside as reference/footnote only.
> **Full roadmap:** `/Users/v1cky1611/.claude/plans/check-where-we-are-witty-mccarthy.md`
> **Latest session resume point:** `SESSION_HANDOFF.md` (disposable, always-latest).

**Phase 1 (original framing, now superseded above):** Exactly replicate the **MAET (Multimodal Adaptive Emotion Transformer)** from the SEED-VII paper (Jiang et al., IEEE TAFFC 2025).

**Target: 71.28%** (paper Table IV, multimodal EEG+Eye, subject-dependent 4-fold CV) — kept here as the number being explained, not a target still being chased.

> ⚠️ **85.39% does NOT appear in the published paper.** It is not a valid target. All paper accuracies:
> - Multimodal EEG+Eye, subject-dependent → **71.28%** ← the number the leakage investigation explains
> - EEG-only, subject-dependent → 58.11%
> - Eye-only, subject-dependent → 50.31%
> - Cross-subject LOSO → 40.90%

**Phase 2 (current, reframed 3 Jul 2026 via storm-research):** a **leakage-robustness study**, not a leaderboard chase:
- **Primary:** self-supervised masked-feature pretraining (`path_b_pretraining/`) — pool unlabelled windows from all 20 subjects, finetune per subject.
- **Comparison:** DAMS-GCT (`src/models/dams_gct.py`) — GCN spatial encoder + cross-modal attention + MC-dropout (uncertainty deferred to the W4 demo).
- **Cut:** LaBraM/raw-EEG foundation models (`path_a_labram/`) — input mismatch (they need raw EEG, we have DE features only); archived.
- Every model evaluated ONLY under the corrected leak-free protocol; the delta each method does/doesn't recover from the leaked ~18pp IS the result — a null counts.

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

### Run 3 — Job 34370773 follow-up | 1 Jun 2026 | CORRECT PROTOCOL, tuning not yet applied
Correct folds + correct z-score + val-based early stopping + dropout=0.1 confirmed working.

### Phase 3 — HP sweep + full-20 tuned baseline | Jun 2026
Paper's exact 18-config grid (lr×wd×embed_dim), then confirmed on all 20 subjects with the
winning config (**lr=3e-4, wd=1e-4, embed_dim=64**), job 35337654:
**53.40% ± 9.77%**, gap 17.88pp — HP tuning gives no reliable net gain at full-cohort scale
over the default config. **This is the confirmed "honest baseline" reference number** —
reconfirmed 7 Jul 2026 as the headline paper-faithful baseline (see W1 below).

### Phase 4–5 — Leakage investigation | Jun–Jul 2026 (see `handoff.md` for full detail)
Window-level split test: **100.00% accuracy** (perfect memorisation) when folds are split at
individual-window granularity instead of clip granularity — proves LDS-smoothed DE windows
within a clip are near-duplicates, so any within-clip leakage causes memorisation. A
partial-leakage block-size sweep (full 20 subjects) then pinpointed the population-level
crossing point for 71.28%:

| block_size | mean acc (full 20) | gap to 71.28% |
|---|---|---|
| 32 | 83.61% ± 2.66% | +12.33pp |
| 40 | 70.57% ± 5.07% | −0.71pp |
| **44** | **71.45% ± 3.72%** | **+0.17pp — closest match** |
| 48 | 70.16% ± 4.97% | −1.12pp |
| 52 | 67.47% ± 5.26% | −3.81pp |
| 56 | 56.80% ± 6.50% | −14.48pp |
| 64 | 48.25% ± 8.13% | −23.03pp |
| 96 | 46.85% ± 8.48% | −24.43pp |

Sharp cliff between block=44 and block=64 (−23pp), not a smooth ramp — a real qualitative
feature of how LDS-smoothed features leak information at short time horizons. Figure:
`experiments/maet_repro_ablation/figures/leakage_curve.png`.

### W1 — reconfirming the honest baseline | Jul 2026 | RESOLVED 7 Jul 2026
Two zero-leakage numbers existed that didn't match: 34.34% (subjects 1-3, an older
diagnostic pipeline) vs 53.40% (full-20, job 35337654 above). Isolated-worktree diagnostics
(`experiments/maet_repro_ablation/run_split_method_comparison.py`) cleared the
fold-assignment mechanism as the cause (`clip_to_fold()` vs `StratifiedKFold`-over-clips:
3.55pp delta, seed-noise-sized). The real explanation: `run_evaluation()` (official model,
train-only z-score, val-based early stopping — what this file calls "correct") and
`run_ablation.py --protocol paper_like` (the pipeline behind 53.40%: global per-subject
z-score matching paper §V-D, no early stopping, fixed 200 epochs) are genuinely different
protocols. A full-20, 3-seed-averaged, tuned-HP reconfirmation of the fully-isolated
`run_evaluation()` protocol gave **48.20% ± 0.90%** (job 35469189) — not 53.40% — which
independently reproduces an 11 Jun 2026 finding (see Results History above) that early
stopping underperforms fixed-epochs by ~6pp here, due to small/noisy per-subject val sets.

**Decision: 53.4% (paper-faithful, matches the leakage curve above) is the reported honest
baseline; 48.2% (fully train/test-isolated) is a robustness-check footnote.** Both are valid,
leak-free numbers — the ~5pp gap between them is itself a small methodological point about
how "honest baseline" depends on how strictly leak-free preprocessing is defined. **W1 is
closed** — see `handoff.md`'s "34.34% vs 53.40% inconsistency — RESOLVED" section for full detail.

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

> Superseded by the dissertation roadmap — always check
> `/Users/v1cky1611/.claude/plans/check-where-we-are-witty-mccarthy.md` (W1–W6)
> and `SESSION_HANDOFF.md` (live job IDs, exact resume point) FIRST. Summary:

1. **W1 (done, 7 Jul 2026):** honest baseline reconfirmed — 53.4% (paper-faithful, headline)
   and 48.2% (fully-isolated protocol, footnote). No further HPC jobs needed for this.
2. **W2 (done, 8 Jul 2026):** leakage curve figure finalised (`experiments/maet_repro_ablation/
   plot_leakage_curve.py` → `figures/leakage_curve.png`); per-class error analysis
   complete (`compute_class_metrics.py` → macro-F1 0.5325, per-class recall,
   `figures/confusion_matrix.png` — post-hoc from job 35337654's saved predictions,
   no new training). Disgust is the weakest class (0.38 recall); fear/surprise/neutral
   strongest. No further work needed for W2.
3. **W3 (done, 8 Jul 2026):** Phase-2 leakage-robustness study:
   - SSL pretraining (`path_b_pretraining/`) **(CLOSED)**: Stage 3 ablation yielded null result (Scratch 42.8% vs Finetune 42.4%); full-labels blocked SSL gain.
   - DAMS-GCT comparison **(CLOSED)**: Evaluated at 42.34% natively across all 20 subjects. Solidifies finding that isolated evaluations constrain accuracy below 55% regardless of model complexity. Null result.
4. **W4 (done, 9 Jul 2026):** checkpoint export pipeline built (`export_checkpoint.py`,
   `export_full_checkpoints.py`) — per-fold weights plus the exact z-score statistics each
   result depends on. This is the W4 deliverable the dissertation claims (§4.9,
   "Reproducibility Engineering"). The demonstration artefact is `demo/reproduce_demo.py`
   (offline, CPU, ~4 s: env self-test → checkpoint scores a held-out fold → recorded
   20-subject results under both protocols).
   - **Not a deliverable:** the MC-Dropout Streamlit app (`demo/app.py`) and
     `check_calibration.py`. Uncertainty calibration was cut from the write-up on
     25 Jul 2026 and appears nowhere in the chapters, so do not present it as project
     output. Code retained but unreferenced from `REPRODUCE.md`.
5. **W5 (done, 9 Jul 2026):** codebase consolidated. Single canonical eval source of truth mapped sequentially in `REPRODUCE.md` including a robust offline pre-test in `verify_install.py`.
6. **W6 (done; MSc completed with distinction):** dissertation write-up (runs in parallel from week 2) — hypothesis, research
   question, contributions summary, and the leakage finding as the lead contribution.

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
- **`handoff.md`** — permanent, curated log of the MAET reproducibility/leakage investigation. Read for full detail on any leakage number cited above.
- **`SESSION_HANDOFF.md`** — disposable, always-latest resume point for the current chat session (live job IDs, exact in-progress state). Overwritten each "chat transfer", not a history.
- **`PROGRESS_LOG.md`** — dated chronological log auto-maintained by a PostToolUse hook on dissertation-worthy file edits; don't hand-edit unless asked.
- **Dissertation roadmap:** `/Users/v1cky1611/.claude/plans/check-where-we-are-witty-mccarthy.md` — workstreams W1–W6, the actual source of truth for current priorities.
- **Isolated worktrees for exploratory/diagnostic work:** when asked to work in a worktree, untracked investigation files (e.g. `experiments/maet_repro_ablation/` scripts, `handoff.md`) do NOT come along automatically — a fresh worktree only has committed history. Copy needed files in manually (plain filesystem copy, not git) and sync to a *separate* HPC directory (not `~/Kings_Final_Year_Project_Sync`) so in-flight main-line jobs are never disturbed.
- **Bash positional-arg gotcha:** `${var:-default}` substitutes on unset OR empty string; use `${var-default}` (no colon) when an explicit empty string must mean something different from "not provided" (bit us once in a SLURM script this way).

## Interview prep docs

Whenever you create or update an interview prep doc (Q&A notes, STAR scripts, project walkthroughs, study guides written for interviews, technical due-diligence reviews, project explanations), push it to the private repo `V1cky16112003/interview-prep` in the same turn using the `export-interview-prep:export-interview-prep` skill. This is standing approval for that push only.

- Name new ones `INTERVIEW_PREP_<topic>.md` so the skill's scan and `.gitignore` both catch them.
- Never commit prep docs to this repo: it is public on GitHub. If a new one isn't matched by `.gitignore`, add it.
- If the skill reports a CONFLICT or SECRET, or can't confirm the target is private, stop and tell the user.
- Due-diligence reviews and project explanations (`PROJECT_REVIEW.md`, `project explanation document.html`) always count as interview prep.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- For codebase questions, first run `graphify query "<question>"` when graphify-out/graph.json exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
