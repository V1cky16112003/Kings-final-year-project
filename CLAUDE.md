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

**Phase 1 — COMPLETE (11 Jun 2026):** Faithfully replicate **MAET** from the SEED-VII paper
(Jiang et al., IEEE TAFFC 2025). The honest, paper-faithful replication scores **53.41% ± 9.66%**.

> ⚠️ **The paper's 71.28% (Table IV) is NOT reproducible from the public code + data + stated
> protocol.** Even an *oracle* (best HP per fold, picked on test = cheating) caps at **58.21%**.
> Architecture, folds, labels, normalization, and the full HP grid {32,64} are all verified correct.
>
> **Most likely explanation for the gap:** the paper almost certainly used **window-level val
> splitting for early stopping** — a protocol detail never stated in §V-B. With LDS features,
> consecutive windows within a clip are near-identical (proven: window-level split → 100% accuracy
> from autocorrelation). A window-level val set gives an artificially perfect early-stopping signal
> → inflated test accuracy. Our clip-level val split is the correct, leak-free approach.
>
> **Cross-check from the paper itself:** Table VI (§V-F, unfiltered, LDS disabled) reports MAET =
> **52.86%** — essentially identical to our 53.41%, confirming our implementation is correct for the
> honest protocol. The 71.28% discrepancy is in the stopping criterion, not the model code.
>
> Paper's claimed numbers: multimodal 71.28% · EEG-only 58.11% · Eye-only 50.31% · LOSO 40.90%.
> (85.39% never appeared in this paper at all.)

**⛔ The old "52.46%" is INVALID.** It applied an intensity filter (paper §V-F) on top of LDS
features — a hybrid that matches **neither** Table IV nor Table VI. Table IV uses NO filter. The
correct honest baseline is **53.41%** (no filter, no val split). See [[maet-replication-gap-correction]].

**Phase 2 (Current focus) — beat the 53.41% honest baseline** with a **GCN spatial encoder over the
62 EEG channels** (MAET flattens the 310-d DE vector and ignores electrode topology — the single
biggest unused signal; cf. RGNN/DGCNN/GCNCA in the paper). Reuse `graph_encoder.py` +
`fusion.py`. Keep the `forward(eeg=(B,310), eye=(B,33)) → {logits, probs}` interface.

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
- `embed_dim: 64` — paper §V-A tunes within **{32, 64}**. The "64 in subject-dependent / 256 in
  cross-subject" in §V-A is the **batch size**, not embed_dim — PDF drops the space before "in".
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

Result: each fold = 20 clips (5 from each of the 4 sessions). **Verified balanced** by
`scripts/diagnose_fold_balance.py` (every fold has 3 of each non-neutral emotion + 2 neutral;
both `//5` and `%4` mappings are equivalent). Folds are NOT the source of the gap.

### Training Loop per Fold
```
3 train folds + 1 test fold
    └── z-score (global per-subject, paper §V-B/Fig.5)
    └── PAPER-FAITHFUL (use --no-val): train all 3 folds for fixed epochs, report final model
        OR  with inner val split (val_frac): early-stop on VAL acc, eval best ckpt on TEST
    └── evaluate on TEST fold (test never used for selection)
```
> ⚠️ On the canonical **no-filter** protocol, `--no-val` (paper-faithful) **beats** val early
> stopping: **53.41%** vs 47.24% full-cohort. Early stopping only helped on the old (invalid)
> filtered hybrid, because the small filtered val set was a cleaner predictor. Use `--no-val`.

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

### Run 3 — Jobs 34378078 / 34390424 | 2 Jun 2026 | HONEST CEILING DIAGNOSED
**Protocol:** Correct folds + val early stopping. Per-fold z-score → **33.8%** (subj 1);
global per-subject z-score → **38.8%**; global + no-val → **42.5%**.
Conclusion: honest clip-level CV without intensity filtering caps ~38–42% for subject 1.

### 🔬 Protocol Forensics — 2 Jun 2026 (THE key investigation)
Verified our implementation is a **faithful, bug-free replication**: `maet.py`,
`transformer_blocks.py`, `multi_view_embedding.py` are exact matches to the official
`model.py`; labels match `emotion_label_and_stimuli_order.xlsx`; clip→fold matches Fig.1;
loss/HP-grids/batch-size match §V-A. Then bracketed the protocol on subject 1:
- **Clip-level split (honest, whole videos held out):** ~38–42%
- **Window-level split (windows of same video in train+test, leakage):** **100.00%**
  (LDS makes consecutive windows near-identical → trivially memorizable)
- Zero cross-fold video reuse confirmed — our clip split is genuinely leak-free.

**⛔ CORRECTION (11 Jun 2026): intensity filtering is NOT part of Table IV.** Re-reading the
paper disproved the claim below. **§V-B** (which produces Tables III & IV, the 71.28% headline)
says only: *"the input EEG and eye movement features are transformed by z score normalization"* —
LDS DE features + per-subject z-score + clip-4-fold + **ALL windows** + plain CE, **no filter**.
The 50%-intensity filtering is a SEPARATE experiment in **§V-F** (→ Table VI) that explicitly
states *"LDS is not applied in this experiment."* So applying `--intensity-filter 50` on top of
`de_LDS_*` is a hybrid the paper never ran. The old text below is WRONG and kept only for history:
> ~~Missing piece found = intensity filtering (paper §V-F)... The paper's Table IV (71.28%) uses
> this filtering.~~ — FALSE. Table IV uses no filter; filtering merely *inflated* the score by
> cleaning the test set.

### Run 4 — Jobs 34400233/34400234 | 2 Jun 2026 | INTENSITY FILTERING (subj 1)
**Config:** `--intensity-filter 50 --norm global_subject --embed-dim 64` (lr 1e-4, wd 0.01)
- Filtered + val early-stop: **61.03%** (folds 61.0/68.6/50.6/64.0) ← best
- Filtered + no-val (final model): 52.14%
With filtering the cleaner test set makes val a faithful predictor → **early stopping helps**.
Jump from 38.8% → 61.03% on subject 1 (+22 pts) confirms filtering is the main lever.

### Run 5 — Job 34400722 | 2 Jun 2026 | FULL 20-SUBJECT ⭐ BEST LEGIT RESULT
**Config (paper-faithful for Table IV):** intensity-filter 50 + global per-subject z-score
+ clip-level 4-fold + val early-stopping + embed_dim 64 + lr 1e-4 + wd 0.01.
**Result: 52.46% ± 11.58%** (`runs/maet_full_filtered/results.json`). Several subjects
already match the paper (S5 71.9%, S12 75.6%); weak subjects (S3 25.7%, S17 35.6%) drag
the mean and widen std vs paper's ±7.74%.

### Run 6 — Jobs 34412657-76 | 2 Jun 2026 | PER-SUBJECT HP TUNING (definitive)
Per-subject HP selection over the paper's full grid (lr×3, wd×3, embed×2 = 18 combos),
val-selected, leak-free. `run_per_subject_tuning()` / `--per-subject-tune`.
- **Per-subject-tuned (legit): 49.16% ± 11.17%** — WORSE than fixed-HP 52.46%.
  Filtered val sets are tiny (~150–700 windows) → val overfits → bad selection
  (e.g. S7 val 72%→test 42%; S12 val 92%→test 62%).
- **Oracle ceiling (best combo per fold, picked on TEST = cheating): 63.22% ± 9.78%.**
  Even cheating over the full paper grid caps at 63.22% < 71.28%.

> ⚠️ Runs 5 & 6 (52.46% / 49.16% / oracle 63.22%) were all measured on the **invalid filtered
> hybrid**. They do not represent Table IV. Superseded by Runs 7–9 below.

### Runs 7–9 — Jobs 34797972 / 34797973 / 34804462-66 | 11 Jun 2026 | CANONICAL (no filter) ⭐
Full 20-subject, the **actual Table IV recipe**: LDS + global per-subject z-score + clip-4-fold
+ **NO intensity filter** + plain CE (`configs/maet_seed_vii.yaml`, augmentation off).
- **Run 7 — no-val (paper-faithful): 53.41% ± 9.66%** ← THE honest baseline (`runs/maet_canonical_noval`)
- Run 8 — val early-stop: 47.24% ± 9.00% (`runs/maet_canonical_val`) — early stopping hurts here
- Run 9 — per-subject HP sweep, full grid (5 batches): legit **47.23%**, **oracle ceiling 58.21% ± 8.66%**

### Run 10 (exploratory) — `embed_dim=256` | HPC job 34867953 | 12 Jun 2026 | COMPLETE
Not a paper-faithful run — d_e=256 is NOT in the paper's {32,64} grid. The "256" in §V-A refers to
cross-subject **batch size**, not embed_dim (PDF dropped the space before "in", causing a misread).
Result: **54.79% ± 10.20%** — only +1.38 pts over d_e=64 baseline (53.41%). Output: `runs/maet_d256_noval`.
- Strong subjects (S12: 76.9%, S14: 75.2%) see minor improvement; weak subjects (S03: 38.6%, S10: 41.7%) unaffected.
- Higher std (±10.20% vs ±9.66%) suggests mild overfitting for weak subjects at larger capacity.
- **Verdict: d_e=256 is NOT the paper's missing ingredient.** Gap is not capacity-limited.
  Reinforces the window-level val split hypothesis — no capacity increase closes a stopping-criterion gap.

**CONCLUSION (11 Jun 2026): 71.28% is NOT reproducible from public artifacts.** Architecture
(byte-equivalent), labels, fold balance, normalization, and the full HP grid {32,64} are all
verified correct. Oracle cheating tops out at **58.21% ± 8.66%**, ~13 pts short of 71.28%.
The most likely unexplained factor: the paper used **window-level val splitting for early stopping**
(never stated in §V-B). With LDS features, consecutive windows are near-identical
(proven: window-level split → 100% accuracy from autocorrelation), so window-level val gives a
trivially perfect stopping signal → inflated test accuracy. Our clip-level (leak-free) val is
honest but noisy. Cross-check: paper's own Table VI unfiltered = **52.86%** ≈ our 53.41%,
confirming the model is correct. Adversarial training and prompt tuning are correctly excluded
(§V-A: cross-subject only / unimodal only). This is the legitimate Phase-1 finding.

### Reproduce the honest baseline
```bash
# compute nodes see /scratch, NOT /rds (see HPC notes)
DATA=/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII
python train_maet.py --config configs/maet_seed_vii.yaml --data-dir $DATA \
    --norm global_subject --embed-dim 64 --lr 1e-4 --weight-decay 0.01 \
    --no-val --device cuda --output-dir runs/maet_canonical_noval
```
`train_maet.py` flags: `--norm {global_subject,per_fold}`, `--split {clip,window}`, `--no-val`,
`--intensity-filter <pct>` (DIAGNOSTIC ONLY — not for Table IV), `--filter-neutral`,
`--per-subject-tune`. Diagnostic: `scripts/diagnose_fold_balance.py`.

---

## ✅ What Is Correct (Do Not Change)

- MAET architecture in `src/models/maet/` — exact match to official GitHub
- `model(eeg=..., eye=...)` returning `{"logits": ..., "probs": ...}` — correct
- EEG loading: `de_LDS_{video_idx}`, reshape `(T, 5, 62)` → `(T, 310)` — correct
- Eye loading: key = `str(video_idx)` — correct
- Clip-to-fold mapping via `clip_to_fold()` — verified balanced (3 per non-neutral emotion + 2
  neutral per fold) by `scripts/diagnose_fold_balance.py`
- **Normalization: GLOBAL per-subject z-score** (paper §V-B / Fig.5), via `--norm global_subject`.
  Per-fold z-score is stricter but ~5% lower; global per-subject is what the paper uses.
- **`--no-val` (no inner val split)** is the paper-faithful Table IV setting and scores higher
  (53.41% vs 47.24%) on the no-filter protocol.
- `timm` installed in `emotion_env` on HPC — confirmed working
- ⛔ **Do NOT use `--intensity-filter` for the Table IV baseline** — it is a §V-F-only experiment
  (which also disables LDS) and produces a non-paper hybrid. Diagnostic use only.

---

## 🏁 Phase 1 Status: COMPLETE — honest baseline 53.41%, 71.28% irreproducible

Phase 1 is done. Honest replication = **53.41% ± 9.66%** (canonical no-filter, no-val, embed_dim=64).
71.28% is not reproducible from public artifacts; oracle ceiling 58.21%. Most likely cause: paper used
window-level val split for early stopping (never disclosed). Full handoff: **`handoff.md`** (project
root). Diagnosis in memory: [[maet-replication-gap-correction]] and [[maet-embed-dim-grid-error]].

> ⚠️ **TODO before submission:** `preliminary_report.md` + `.tex` and the old
> `results/PHASE1_MAET_FINAL_52.46pct/` artefacts still cite **52.46%** with the wrong filtering
> narrative. Update them to **53.41%** + the reproducibility-gap framing.

---

## 🔜 Immediate Next Steps — Phase 2 (DAMS-GCT)

### Design (in progress)
A DAMS-GCT design brainstorm is underway. Before writing any model code:
1. **Agree the architecture** — GCN spatial encoder (reuse `graph_encoder.py` base) +
   MC Dropout uncertainty + cross-modal attention fusion with modality dropout.
2. **Resolve the interface** — must match `forward(eeg=(B,310), eye=(B,33)) → {logits, probs}`
   so `train_maet.py` can swap MAET → DAMS-GCT with minimal changes.
3. **Write the spec** → `docs/superpowers/specs/YYYY-MM-DD-dams-gct-design.md`
4. **Write the implementation plan** via `writing-plans` skill

### Existing Phase 2 scaffold (CAUTION)
`src/models/dams_gct.py` (393 lines) was scaffolded earlier but is **mismatched**:
- Oriented toward MultiPhysio (peripheral ECG/EDA/EMG encoders), not SEED-VII EEG+Eye
- Uses **Evidential** (Dirichlet) uncertainty, not the MC Dropout the report promises
- Imports from `graph_encoder`, `temporal_transformer`, `unimodal`, `fusion`, `uncertainty`
  (all exist: 251 / 222 / 64 / 142 / 103 lines respectively)
- **Do not modify until the design is approved** — the modules may be reusable as-is

### Once design is approved
```bash
# Run GCN/DAMS-GCT subject-1 smoke test — SAME canonical protocol as the 53.41% baseline
# (NO --intensity-filter; --no-val; global z-score) so any gain is attributable to the model.
DATA=/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII
sbatch --job-name=damsgct_smoke --partition=interruptible_gpu --gres=gpu:1 --mem=32G --time=02:00:00 --requeue \
  --output=logs/damsgct_%j.out --error=logs/damsgct_%j.err \
  --wrap="export PYTHONNOUSERSITE=1 && ~/.conda/envs/emotion_env/bin/python train_damsgct.py \
    --data-dir $DATA --subject 1 --norm global_subject --no-val --device cuda"
```

### Optional Phase 1 follow-up (low priority)
- Full-cohort EEG-only + Eye-only ablation runs (for direct comparison with paper Tables III–IV)
- Author contact email to clarify the preprocessing/training gap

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

### Phase 1 (MAET — complete)
- Read `train_maet.py` before touching anything — it is the single source of truth for the training loop
- `MAET model.py` (root) is the official GitHub reference — compare against it when in doubt, never modify it
- Honest Phase-1 result: **53.41%** (`runs/maet_canonical_noval`). The old
  `results/PHASE1_MAET_FINAL_52.46pct/` is the INVALID filtered hybrid — do not cite it.
- ⛔ **HPC data path differs by node:** `/rds/prj/inf_emotion_recognition/...` is **LOGIN-NODE ONLY**;
  SLURM compute nodes must use **`/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII`** (else
  "EEG_features not found"). Prefer partition `interruptible_gpu` (A100 80GB, fast alloc, `--requeue`).
- The synced HPC `train_maet.py` was replaced this session with the clean augmentation-free version
  that supports `--no-val`; backup at `~/Kings_Final_Year_Project_Sync/train_maet_aug_backup.py`.
  HPC result aggregators: `report_canonical.py`, `report_tune.py`.
- **Submission pattern for HPC jobs** (always use full python path — `source activate` fails in /bin/sh):
  ```bash
  --wrap="export PYTHONNOUSERSITE=1 && ~/.conda/envs/emotion_env/bin/python train_maet.py ..."
  ```
- SSH is key-based / non-interactive in-session (`ssh k25033735@hpc.create.kcl.ac.uk` works without an MFA prompt)
- rsync (sync_to_hpc.sh) occasionally fails with status 12 on large files — fall back to `scp` for individual files

### Phase 2 (DAMS-GCT — in design)
- `src/models/dams_gct.py` — existing scaffold (393 lines), currently MultiPhysio-oriented; **do not modify until design approved**
- `src/models/graph_encoder.py` — `DynamicGraphEncoder` (251 lines), likely reusable
- `src/models/fusion.py` — `CrossModalAttentionFusion` with modality dropout (142 lines), likely reusable
- `src/models/maet/` — MAET reference; DAMS-GCT must match its `forward(eeg=..., eye=...)` interface
- Design spec will land in `docs/superpowers/specs/`

### General
- Always `bash sync_to_hpc.sh` (or `scp`) before submitting any HPC job
- GitHub username: `V1cky16112003`, repo: `Kings-final-year-project` (private)
- HPC username: `k25033735`
- The `Project Backup files/` directory contains sensitive files (API keys, private key, VPN config) — it is gitignored and must never be committed

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- For codebase questions, first run `graphify query "<question>"` when graphify-out/graph.json exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
