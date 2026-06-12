# ⭐ PHASE 1 — MAET Replication: FINAL VERIFIED RESULT

**Headline:** **52.46% ± 11.58%** accuracy — multimodal (EEG + Eye), subject-dependent
4-fold cross-validation on SEED-VII, 7 emotion classes.

This is the **verified, leak-free, bug-free replication** of MAET (Jiang et al.,
IEEE TAFFC 2025). It is the canonical Phase 1 baseline that DAMS-GCT (Phase 2) builds on.

> Paper's reported number (Table IV): **71.28% ± 7.74%**. See "Why the gap" below — the
> residual gap is **not** a bug and **not** hyperparameters; it is structural / undisclosed.

---

## 📁 What's in this folder

| File | What it is |
|---|---|
| `best_result_52.46pct.json` | The headline run: per-subject accuracies + full config (Run 5, job 34400722) |
| `best_run_training_log.txt`  | Full training log for the headline run (all 20 subjects × 4 folds) |
| `per_subject_tuning/subjects_*.json` | Per-subject HP-tuning results (Run 6) → 49.16%, oracle ceiling 63.22% |
| `README.md` | This file |

---

## ✅ The winning configuration (how to reproduce)

```bash
DATA=/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII
python train_maet.py --config configs/maet_seed_vii.yaml --data-dir $DATA \
    --intensity-filter 50 \
    --norm global_subject \
    --embed-dim 64 \
    --lr 1e-4 --weight-decay 0.01 \
    --device cuda --output-dir runs/maet_full_filtered
```

| Setting | Value | Source |
|---|---|---|
| Modalities | EEG (310-d DE) + Eye (33-d) | paper Table IV |
| CV protocol | clip-level 4-fold (5 clips/session/fold) | paper §III-C / Fig. 1 |
| Normalisation | **global per-subject z-score** | paper §V-D / Fig. 5 |
| **Intensity filtering** | **keep windows with continuous label > 50%** | paper §V-F (the key lever, +14 pts) |
| Model | MAET, embed_dim 64, depth 3, 4 heads | official `model.py` (exact match) |
| Optimiser | AdamW, lr 1e-4, wd 0.01, cosine warmup | paper §V-A |
| Early stopping | on val split (test fold never used for selection) | leak-free |

---

## 📊 Per-subject accuracy (headline run)

| Subj | Acc | Subj | Acc |
|---|---|---|---|
| 1  | 61.0% | 11 | 44.8% |
| 2  | 40.7% | 12 | **75.6%** |
| 3  | 25.7% | 13 | 50.1% |
| 4  | 52.9% | 14 | 54.0% |
| 5  | **71.9%** | 15 | 49.7% |
| 6  | 45.0% | 16 | 59.8% |
| 7  | 60.2% | 17 | 35.6% |
| 8  | 53.5% | 18 | 61.2% |
| 9  | 57.4% | 19 | 60.2% |
| 10 | 40.6% | 20 | 49.3% |

**Mean 52.46% ± 11.58%.** Several subjects already match the paper (S5, S12); weak
subjects (S3, S17) widen the spread relative to the paper's ±7.74%.

---

## 🔬 Why the gap to 71.28% (the forensic summary)

The replication was verified correct against the official code and the paper. The gap is
**NOT** explained by any checkable factor:

- ✅ Architecture — `maet.py` / `transformer_blocks.py` / `multi_view_embedding.py` are
  line-for-line matches to the official `model.py`.
- ✅ Labels — match the ground-truth `emotion_label_and_stimuli_order.xlsx`.
- ✅ Fold protocol — clip-level 4-fold matches Fig. 1; **zero cross-fold video leakage**.
- ✅ Normalisation — global per-subject (paper §V-D) applied.
- ✅ Intensity filtering — paper's >50% high-induction filter applied (biggest lever).
- ✅ Eye/EEG alignment — exact, 400/400 clips.
- ✅ Hyperparameters — **exhausted**: per-subject tuning gives 49.16% (worse, val overfits);
  the **oracle ceiling** (best HP per fold, picked on test = cheating) is only **63.22%**,
  still below 71.28%. No HP choice in the paper's grid reaches the target.

**Bracketing experiments (subject 1):**
- Honest clip-level CV (whole videos held out): ~38%
- Window-level CV (same video's windows in train+test = leakage): **100.00%**
- ⇒ the paper's 71.28% sits between honest and leaky; LDS-smoothed windows are trivially
  memorisable, so window-level evaluation is degenerate.

**Conclusion:** 52.46% is the honest replication. The residual gap is most likely
undisclosed preprocessing/training details or optimistic reporting — itself a legitimate,
reportable reproducibility finding.

---

## 🧪 Per-subject HP tuning (Run 6) — for the record

Leak-free per-subject HP selection over the paper's full grid (lr×3, wd×3, embed×2):

- **Per-subject-tuned (val-selected, legit): 49.16% ± 11.17%** — *worse* than fixed-HP
  52.46%, because the intensity-filtered val sets are tiny (~150–700 windows) and val
  accuracy overfits (e.g. S7 val 72% → test 42%; S12 val 92% → test 62%).
- **Oracle ceiling (HP picked on test = cheating): 63.22% ± 9.78%.**

This is why the fixed-HP run is the reported result.

---

## 🗂 Provenance

| Item | Value |
|---|---|
| Headline run | SLURM job **34400722** (`maet_full_filtered`) |
| Per-subject tuning | SLURM jobs **34412657–34412676** (5 batches) |
| Date | 2 June 2026 |
| HPC | KCL CREATE, NVIDIA A100, `emotion_env` conda env |
| Dataset | SEED-VII, 20 subjects, `/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII` |

Full history and forensic trail: see `CLAUDE.md` → "Results History" (Runs 1–6).
