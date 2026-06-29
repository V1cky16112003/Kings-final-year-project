# MAET reproducibility ablation

Diagnoses why our MAET replication cannot reach the SEED-VII **Table IV**
target of **71.28%** (multimodal EEG+Eye, subject-dependent 4-fold CV).

It runs a clean **2×2 matrix** — model variant × protocol — over all 20
subjects with the **same** clip-level CV
(`fold = ((video_idx_1based - 1) % 20) // 5`), the same loaders, and the same
training loop (reused from `train_maet.py`). Only the model and the protocol
knobs change.

> This is a **Table IV** replication. Intensity filtering (paper §V-F / Table
> VI) is intentionally **not** applied.

## The four conditions

| folder | model | protocol | normalisation | val / early stop |
|---|---|---|---|---|
| `cond1_official_clean` | official (`src/models/maet/`) | clean | inner-train z-score | yes (early stop on val) |
| `cond2_official_paperlike` | official | paper-like | global per-subject z-score | no (fixed epochs, final ckpt) |
| `cond3_papereq_paperlike` | paper-equation | paper-like | global per-subject z-score | no (fixed epochs, final ckpt) |
| `cond4_papereq_clean` | paper-equation | clean | inner-train z-score | yes (early stop on val) |

**Clean protocol** = inner train/val split, z-score fit on inner-train only,
early stopping on validation accuracy. The test fold is never used for
checkpoint selection.

**Paper-like protocol** = no inner validation split, train on all 3 train
folds, global per-subject z-score applied *before* the fold split, fixed-epoch
training with no early stopping, report the final checkpoint.

## Paper-equation model (`paper_equation_maet/`)

A separate variant — `src/models/maet/` is **not** edited. It is identical to
the official model except for five paper-equation changes:

1. **Multi-View Embedding** — `v` independent linear projections + **one**
   shared sigmoid gate (paper Eqs. 1–3). The official code does the inverse:
   one shared projection + `v` view-specific gates.
2. **Attention scale** `1/√(embed_dim)` (paper Eq. 5), vs official
   `head_dim^-0.5`.
3. **LayerScale disabled** → plain residuals.
4. **Stochastic depth / DropPath disabled.**
5. **Dropout / attention dropout disabled** unless overridden via
   `model.paper_equation.*` in the YAML.

Everything else (CLS tokens, type/positional embeddings, Adaptive+Mixture
routing, attention-based CLS fusion, heads, init) is imported verbatim from the
official package, so the ablation isolates exactly these five differences.

## Run it

```bash
# Smoke test — full matrix on subject 1, 5 epochs (fast):
python experiments/maet_repro_ablation/run_ablation.py --matrix \
    --subject 1 --epochs 5 \
    --data-dir /scratch/prj/inf_emotion_recognition/DataSet/SEED-VII \
    --output-dir runs/maet_ablation_smoke

# Full 20-subject matrix:
python experiments/maet_repro_ablation/run_ablation.py --matrix \
    --data-dir /scratch/prj/inf_emotion_recognition/DataSet/SEED-VII \
    --output-dir runs/maet_ablation_matrix_local

# A single condition (explicit flags; --protocol fills norm/no-val defaults):
python experiments/maet_repro_ablation/run_ablation.py \
    --model-variant paper_equation --protocol paper_like \
    --subject 1 --data-dir <SEED-VII> --output-dir runs/single

# Re-print / write the summary for an existing matrix dir:
python experiments/maet_repro_ablation/aggregate_results.py runs/maet_ablation_matrix_<JOBID>
```

On HPC:

```bash
DATA=/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII
# Smoke (subject 1, 5 epochs):
sbatch scripts/maet_ablation_matrix.slurm $DATA 1 5
# Full 20-subject matrix:
sbatch scripts/maet_ablation_matrix.slurm $DATA
```

## Outputs

```
runs/maet_ablation_matrix_<JOBID>/
├── cond1_official_clean/{results.json, predictions.json}
├── cond2_official_paperlike/{results.json, predictions.json}
├── cond3_papereq_paperlike/{results.json, predictions.json}
├── cond4_papereq_clean/{results.json, predictions.json}
└── summary.json
```

- `results.json` — condition meta, mean/std accuracy, per-subject and
  per-fold accuracy, config.
- `predictions.json` — per-subject, per-fold `preds` / `labels` /
  `video_ids` (test-window order) for confusion-matrix / error analysis.

## Reading the diagnosis

`aggregate_results.py` prints isolated effects and a verdict:

- `cond1 → cond2` = **protocol** effect (architecture held = official)
- `cond1 → cond4` = **architecture** effect (protocol held = clean)
- `cond3` = the fully paper-faithful reproduction; its gap to 71.28% is what
  remains unexplained.

The verdict states whether the gap is due to **architecture**, **protocol**,
**both**, or **neither** (target not reached → other factors such as the HP
grid, feature pipeline, or label mapping).
