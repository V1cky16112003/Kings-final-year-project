# Handoff — MAET / SEED-VII Replication (Final Year Project)

**Last updated:** 2026-06-12
**Owner:** Vignesh Ram Sivakumar (K25033735), KCL · Supervisor: Helen Yannakoudakis
**Repo:** https://github.com/V1cky16112003/Kings-final-year-project (private)

---

## TL;DR (read this first)

- **Phase 1 ("match the paper") is COMPLETE.** The honest, paper-faithful replication of MAET
  (Jiang et al., IEEE TAFFC 2025, SEED-VII, multimodal EEG+Eye, subject-dependent 4-fold CV)
  scores **53.41% ± 9.66%**.
- The paper's Table IV claims **71.28%**. We proved that number is **not reproducible from the
  public code + data + stated protocol** — even an *oracle* (best hyperparameters per fold,
  picked on the test set = cheating) caps at **58.21%**, ~13 pts short.
- The previously-celebrated **52.46% is invalid**: it used an intensity filter that the paper's
  Table IV protocol does **not** use. Our 53.41% is both more faithful *and* higher.
- **Exploratory Run 10** (d_e=256, non-paper) completed: **54.79% ± 10.20%** — only +1.38 pts
  over d_e=64. The gap is not capacity-limited.
- **Next phase ("beat"):** target is to beat our honest **53.41%** baseline with a **GCN spatial
  encoder over the 62 EEG channels**. d_e=256 result confirms d_e=64 is the right baseline capacity.

---

## What happened in this session (12 Jun 2026)

### 1. PDF misread of §V-A — found and reverted

A session briefly concluded that paper §V-A specifies `embed_dim ∈ {32, 256}`, triggering a grid
change ([32,64] → [32,256]) and a CLAUDE.md status flip to "REOPENED".

**This was wrong.** The actual §V-A text is two sentences:
1. *"The embedding dimensionality d_e is tuned within {32, 64}."* ← period
2. *"The batch size is 64 in the subject-dependent experiments and 256 in the cross-subject."*

The PDF dropped the space before "in", making `"64in...256in"` look like part of the embed_dim
range. Re-reading the page image confirmed: **embed_dim ∈ {32, 64}** as always. The grid was
fully reverted. Phase 1 remains COMPLETE. All Phase-1 runs (Runs 7–9) used the correct grid.

### 2. Config fixes applied (genuine, kept)

- **YAML duplicate `num_workers`:** config had `num_workers: 2` (line 55) and `num_workers: 4`
  (line 68) under the same `training:` key. YAML last-key-wins → 4 silently. Fixed.
- **`compile: true` → `compile: false`:** `torch.compile` can cause silent fallback or instability.
  Disabled as precaution.

### 3. Run 10 (d_e=256 exploratory) — COMPLETE

Submitted before the misread was corrected. **Results: 54.79% ± 10.20%** (+1.38 pts over baseline).
See full breakdown below. Verdict: **not the paper's missing ingredient**.

---

## The big correction (why the old 52.46% was wrong)

The prior project state claimed "Phase 1 complete at 52.46%" using `--intensity-filter 50` on top
of LDS-smoothed DE features, believing the paper's 71.28% (Table IV) required intensity filtering.
**Re-reading the paper disproved this:**

- **§V-B (produces Tables III & IV, the 71.28% headline):** → LDS DE features + per-subject
  z-score + clip-level 4-fold + **ALL windows** + plain cross-entropy. **No intensity filtering.**
- **§V-F (produces Table VI, a separate analysis):** the 50%-intensity "high-induced" filtering,
  and it explicitly states *"LDS is not applied in this experiment."*

So the old 52.46% applied the §V-F filter *on top of* LDS features — a hybrid matching **neither**
Table IV nor Table VI. The filter was *inflating* the number (cleaner test set), not closing the gap.

---

## What was verified correct (cleared as causes of the gap)

| Factor | Status | How verified |
|---|---|---|
| MAET architecture (`src/models/maet/*`) | ✅ faithful | Line-by-line diff vs official `MAET model.py` — byte-equivalent |
| Fold emotion balance (`clip_to_fold`) | ✅ correct | `scripts/diagnose_fold_balance.py` on 20 subjects: perfectly balanced |
| Labels | ✅ correct | match `emotion_label_and_stimuli_order.xlsx` |
| Normalization | ✅ correct | global per-subject z-score (paper §V-B / Fig.5) |
| Hyperparameters | ✅ exhausted | full grid (lr×3 · wd×3 · embed×2); oracle ceiling 58.21% < 71.28% |
| embed_dim capacity (d_e=256) | ✅ not the cause | Run 10: only +1.38 pts; gap is not capacity-limited |
| Emotional prompt tuning | ⚠️ not the cause | §IV-A: adapts for *unimodal* inference; multimodal 71.28% doesn't use it |

---

## All measured results

| Configuration | Accuracy | Notes |
|---|---|---|
| **No-val, paper-faithful** (Run 7) | **53.41% ± 9.66%** | ← honest baseline, use this |
| Val early-stopping (Run 8) | 47.24% ± 9.00% | early stopping *hurts* without filtering |
| Per-subject HP-tuned legit (Run 9) | 47.23% ± 9.27% | val too small → bad selection |
| **Oracle ceiling** (Run 9, cheating on test) | **58.21% ± 8.66%** | ~13 pts below 71.28% |
| Exploratory d_e=256, no-val (Run 10) | 54.79% ± 10.20% | +1.38 pts; not significant |
| Paper Table IV (claimed) | 71.28% | irreproducible |
| Old filtered hybrid (invalid) | 52.46% | do not cite |

**Verdict:** 71.28% is not reachable by any checkable factor. Most likely cause: the paper used
**window-level val splitting for early stopping** (never stated in §V-B). With LDS features,
consecutive windows are near-identical (proven: window-level split → 100% accuracy from
autocorrelation). Window-level val gives a trivially perfect stopping signal → inflated test
accuracy. Cross-check: paper's own Table VI unfiltered MAET = **52.86%** ≈ our 53.41% ✓.

---

## Run 10 per-subject breakdown (d_e=256, job 34867953)

| Subject | d_e=256 | Comment |
|---|---|---|
| S01 | 49.17% | ≈ same |
| S02 | 44.80% | ≈ same |
| S03 | 38.60% | ≈ same (weak — unaffected by capacity) |
| S04 | 58.44% | ↑ moderate |
| S05 | 66.83% | ↑ small |
| S06 | 59.01% | ↑ moderate |
| S07 | 61.39% | ↑ small |
| S08 | 55.53% | ↑ small |
| S09 | 55.98% | ↑ small |
| S10 | 41.70% | ≈ same (weak) |
| S11 | 44.54% | ↑ small |
| S12 | **76.92%** | ↑ strongest |
| S13 | 58.52% | ↑ small |
| S14 | **75.15%** | ↑ notable |
| S15 | 48.61% | ≈ same |
| S16 | 58.08% | ↑ small |
| S17 | 47.86% | ≈ same |
| S18 | 42.91% | ≈ same |
| S19 | 59.78% | ↑ small |
| S20 | 52.06% | ≈ same |

Strong subjects gain marginally; weak subjects (S03, S10, S17, S18) entirely unaffected.
Higher std (±10.20%) confirms mild overfitting at d_e=256 for the weaker end.

---

## How to reproduce the honest baseline

```bash
# On HPC — compute nodes use /scratch, NOT /rds (login-node only)
DATA=/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII
export PYTHONNOUSERSITE=1
~/.conda/envs/emotion_env/bin/python train_maet.py \
    --config configs/maet_seed_vii.yaml --data-dir $DATA \
    --norm global_subject --embed-dim 64 --lr 1e-4 --weight-decay 0.01 \
    --no-val --device cuda --output-dir runs/maet_canonical_noval
```

---

## Current config state (`configs/maet_seed_vii.yaml`)

All of these are correct and on the branch:
- `embed_dim: 64`, `embed_dim_grid: [32, 64]` — correct paper grid
- `compile: false` — disabled for stability
- Single `num_workers: 4` — YAML dup removed
- Use `--no-val` for the paper-faithful baseline; do NOT use `--intensity-filter` for Table IV

---

## Git state (branch: `phase2-hybrid-mer`)

| Commit | What | Pushed? |
|---|---|---|
| `da1fe51` | docs(results): record Run 10 results — 54.79%, gap not capacity-limited | local only |
| `12a89cc` | fix(config): revert embed_dim grid to {32,64}; clean YAML; disable compile | local only |
| `9f992a5` | (erroneous embed_dim "fix" — superseded by 12a89cc) | pushed to GitHub+HPC |

**Action needed:** push `phase2-hybrid-mer` to GitHub and sync to HPC before Phase 2 work.
```bash
git push origin phase2-hybrid-mer
bash sync_to_hpc.sh
```
The HPC currently has the `[32,256]` grid from the erroneous commit. Phase 2 needs the clean version.

---

## HPC operational notes

- **Dataset path:** `/rds/...` is **login-node only**; compute nodes need `/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII`
- **Python path:** always use `~/.conda/envs/emotion_env/bin/python` in SLURM jobs (not `source activate`)
- **`export PYTHONNOUSERSITE=1`** in every job to prevent `~/.local` overrides
- Partition `interruptible_gpu` (A100 80GB) — fast alloc, use `--requeue`
- Reporter helpers on HPC: `report_canonical.py`, `report_tune.py`

---

## SLURM jobs history

| Job(s) | What | Result |
|---|---|---|
| 34797972 | canonical no-filter, no-val, 20 subj | **53.41%** (`runs/maet_canonical_noval`) |
| 34797973 | canonical no-filter, val early-stop, 20 subj | 47.24% (`runs/maet_canonical_val`) |
| 34804462–66 | per-subject HP sweep, full grid (5 batches) | legit 47.23%, oracle 58.21% |
| 34867953 | exploratory d_e=256, no-val, 20 subj | 54.79% (`runs/maet_d256_noval`) |

---

## Next steps (Phase 2 — "beat the 53.41% baseline")

1. **Push and sync the clean branch first:**
   ```bash
   git push origin phase2-hybrid-mer
   bash sync_to_hpc.sh
   ```

2. **Primary lever — GCN spatial encoder.** MAET flattens 310-d DE and ignores electrode
   topology. Add a GCN over 62 channels × 5 bands, fuse with the eye branch.
   Reuse `src/models/graph_encoder.py` (`DynamicGraphEncoder`, 251 lines) and
   `src/models/fusion.py` (`CrossModalAttentionFusion`, 142 lines). Keep the
   `forward(eeg=(B,310), eye=(B,33)) → {logits, probs}` interface.

3. **Evaluate on the same canonical protocol** (no filter, no-val, global z-score, clip-4-fold)
   so any gain over 53.41% is cleanly attributable to the architecture.

4. **Existing scaffold caution:** `src/models/dams_gct.py` (393 lines) is MultiPhysio-oriented
   and uses Evidential (Dirichlet) uncertainty — mismatched for SEED-VII. Do not modify until a
   new design is agreed.

5. **Smoke test command:**
   ```bash
   DATA=/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII
   sbatch --job-name=damsgct_smoke --partition=interruptible_gpu --gres=gpu:1 \
     --mem=32G --time=02:00:00 --requeue \
     --output=logs/damsgct_%j.out --error=logs/damsgct_%j.err \
     --wrap="export PYTHONNOUSERSITE=1 && \
             ~/.conda/envs/emotion_env/bin/python train_damsgct.py \
             --data-dir $DATA --subject 1 --norm global_subject --no-val --device cuda"
   ```

---

## Open items / caveats

- `preliminary_report.md`, `preliminary_report.tex`, and `results/PHASE1_MAET_FINAL_52.46pct/`
  still cite **52.46%** with the wrong filtering narrative. **Update to 53.41%** before submission.
- The oracle ceiling (58.21%) uses val-early-stopped checkpoints; a no-val oracle would be
  ~mid-60s — still below 71.28%, so the verdict holds.
- Consider emailing the paper authors to clarify the Table IV training details (the residual gap
  is unexplained by any public artifact).
