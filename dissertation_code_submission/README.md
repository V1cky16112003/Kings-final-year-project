# Source code archive: table of contents

**Project:** Leakage Artefacts in Multimodal Emotion Recognition (EEG + Eye)
**Author:** Vignesh Ram Sivakumar (K25033735)
**Institution:** King's College London, BSc/MSc Final Year Project
**Supervisor:** Helen Yannakoudakis
**Date:** 1 August 2026

This archive is the supplementary source-code submission for the dissertation. It contains
the complete source code written for the project and the raw experimental outputs (result
JSONs and HPC logs) behind every number reported in the dissertation.

> **Authorship and third-party code.** All programs here are my own, with one exception:
> the MAET model implementation in `src/models/maet/`. That is a re-implementation of the
> official MAET code released by Jiang et al. (https://github.com/935963004/MAET) for the
> SEED-VII paper, and the dissertation credits it as such. See `AUTHORSHIP.txt`. The
> well-known third-party libraries (PyTorch, timm, NumPy, SciPy, scikit-learn, pandas,
> matplotlib, MNE) are not bundled here. They are listed in `requirements.txt`
> and installed via pip.

> **The datasets are not included.** SEED-VII (Jiang et al., IEEE TAFFC 2025) and
> MultiPhysio-HRC have their own licences and EULAs, and are obtained separately. SEED-VII
> alone is over 100 GB and lives on the King's CREATE HPC storage. `DATASET_ACCESS.txt`
> explains why they are absent, how to apply for SEED-VII, and what can still be verified
> without them. The YAML files under `configs/` hold the paths to them.

---

## How to run (quick start)

```bash
# 1. Create environment and install dependencies
pip install -r requirements.txt

# 2. Verify the install works offline (no dataset or GPU needed)
python verify_install.py

# 3. Reproduce the headline results (see REPRODUCE.md for the full, ordered guide)
```

- `REPRODUCE.md` is the single ordered reproducibility guide. Use it to regenerate every
  headline number: the honest baseline (~53.40%), the leakage curve, the +0.17pp
  block_size=44 replication of the paper's 71.28%, DAMS-GCT, SSL, and IA-MAET.

---

## Top-level files

| File | Description |
|---|---|
| `README.md` | This table of contents. |
| `AUTHORSHIP.txt` | Sole-authorship declaration with typed signature and date (required). |
| `DATASET_ACCESS.txt` | Why the datasets are not bundled, how to apply for SEED-VII under its EULA, the directory layout the loaders expect, and what can still be checked without the data. |
| `REPRODUCE.md` | Ordered, step-by-step guide to reproduce every dissertation result. |
| `requirements.txt` | Python dependencies (the third-party libraries, installed via pip). |
| `train_maet.py` | The canonical MAET training and evaluation harness: 4-fold clip-level subject-dependent CV, train-only z-score, val-based early stopping. This is the single source of truth for the honest baseline. |
| `evaluate.py` | Standalone evaluation helper. |
| `train.py` | Early generic training scaffold. Legacy, kept for completeness. |
| `verify_install.py` | Offline self-test. Confirms all imports and the model forward pass work with no dataset or GPU. |
| `check_deps.py` | Minimal dependency-presence check. |
| `test_forward.py`, `test_loader.py` | Early smoke scripts for the model forward pass and the SEED-VII loader. |

## `src/`: core library (my own, except `src/models/maet/`)

| Path | Description |
|---|---|
| `src/models/maet/` | The MAET architecture, re-implemented from the official MAET (Jiang et al.). `maet.py` is the main model, `transformer_blocks.py` holds Attention/Mlp/Block with DropPath and LayerScale, `multi_view_embedding.py` the embedding, and `pretrain.py` the masked-feature pretraining head. |
| `src/models/dams_gct.py` | DAMS-GCT, the Phase-2 comparison model (GCN spatial encoder, cross-modal attention, MC-dropout). |
| `src/models/ia_maet.py` | IA-MAET, the intensity-aware MAET variants used in the dual-protocol experiment. |
| `src/models/graph_encoder.py` | Graph convolutional encoder for EEG channel relationships. |
| `src/models/temporal_transformer.py` | Temporal-context transformer variant. |
| `src/models/fusion.py` | Cross-modal attention fusion module. |
| `src/models/uncertainty.py` | Uncertainty and MC-dropout utilities. |
| `src/models/unimodal.py` | EEG-only and Eye-only baseline heads. |
| `src/data/seed_vii_loader.py` | SEED-VII loader (DE features to 310-dim EEG, 33-dim eye; clip-to-fold mapping). |
| `src/data/multiphysio_loader.py` | MultiPhysio-HRC loader for external validation. |
| `src/data/dataset.py`, `src/data/preprocessing.py` | Dataset wrappers and preprocessing (z-score, LDS handling). |
| `src/features/eeg_features.py`, `src/features/physiological.py` | Feature-extraction helpers. |
| `src/inference/mc_dropout.py` | Monte-Carlo dropout inference for calibrated confidence estimates. |
| `src/training/trainer.py`, `src/training/losses.py` | Training loop and loss functions. |
| `src/evaluation/metrics.py`, `src/evaluation/visualisation.py` | Metrics and plotting helpers. |

## `configs/`: experiment configuration (YAML)

| File | Description |
|---|---|
| `maet_seed_vii.yaml` | Main MAET hyperparameters and tuning grid for SEED-VII. |
| `seed_vii.yaml`, `hpc_seed_vii.yaml` | SEED-VII dataset and run configs (local and HPC paths). |
| `ia_maet.yaml` | IA-MAET dual-protocol config. |
| `multiphysio_hrc.yaml`, `hpc_multiphysio_hrc.yaml`, `multiphysio_maet.yaml` | MultiPhysio-HRC configs. |
| `base.yaml` | Shared defaults. |

## `experiments/`: study-specific code, small result data, and figures

| Path | Description |
|---|---|
| `experiments/maet_repro_ablation/` | The core reproducibility and leakage investigation. `run_ablation.py` runs the 2x2 clean-vs-paper_like matrix that gives the honest baseline. `run_partial_leakage.py` runs the block-size leakage sweep that finds the cliff at block=44. `run_window_level_split.py` is the 100% within-clip memorisation test. Also here: `run_hp_sweep.py`, `run_split_method_comparison.py`, `compute_class_metrics.py`, `compute_significance_tests.py`, `compute_feature_importance.py`, `compute_window_similarity.py`, and the `plot_*.py` figure generators. `paper_equation_maet/` holds the paper-equation MAET variant plus the band-graph, temporal, and band-SE modules. `data/` and `results_feature_importance/` hold the small JSON outputs that feed the figures; `figures/` holds the generated PDF and PNG figures used in the dissertation. See its own `README.md`. |
| `experiments/ia_maet/` | IA-MAET dual-protocol runner (`run_dual_protocol.py`), aggregation, and losses. |
| `experiments/w3_dams_gct/train_dams_gct.py` | DAMS-GCT evaluation wrapper (the W3 comparison). |
| `experiments/w4_inference_demo/` | Checkpoint export (`export_checkpoint.py`, and `export_full_checkpoints.py`, which regenerates all 80 fold models behind the headline honest and leaky numbers) and the MC-dropout calibration check (`check_calibration.py`), plus reliability figures. |
| `experiments/multiphysio_validation/` | External-validation leakage sweep on MultiPhysio-HRC (`run_leakage_sweep.py`, `load_multiphysio_for_maet.py`, significance, plotting). |

## `path_b_pretraining/`: self-supervised pretraining (a null result)

| Path | Description |
|---|---|
| `pretrain_maet.py` | Masked-feature SSL pretraining and finetune driver. |
| `configs/`, `scripts/` | SSL configs and SLURM launch scripts. |

## `tests/`: unit tests (pytest)

| Path | Description |
|---|---|
| `tests/ia_maet/` | Tests for the IA-MAET model, losses, dual-protocol runner, intensity loader, and aggregation. |
| `tests/maet_repro_ablation/` | Tests for the band-graph, band-SE, and temporal-delta MAET variants. |

## `scripts/`: SLURM job scripts and sync helpers (KCL CREATE HPC)

SLURM launchers for every experiment: `train_maet.slurm`, `maet_ablation_matrix.slurm`,
`maet_partial_leakage.slurm`, `maet_window_split.slurm`, `maet_hp_sweep.slurm`,
`maet_tuned_full20.slurm`, `w3_dams_gct.slurm`, `dams_gct_leaky.slurm`,
`band_graph_smoke.slurm`, `maet_temporal_smoke.slurm`, `maet_bandse_smoke.slurm`,
`ia_maet_dual.slurm`, `multiphysio_leakage.slurm`, `feature_importance.slurm`,
`export_full_checkpoints.slurm`, `w4_export_checkpoint.slurm`, and others. Also the
Mac-to-HPC rsync scripts (`sync_to_hpc.sh`, `sync_from_hpc.sh`) and `run_rosalind.sh`.

## `hpc_evidence/`: raw experimental outputs behind the dissertation

This is not source code. It is included so every reported number can be checked independently.

| Path | Result it backs |
|---|---|
| `runs/maet_tuned_full20_35337654/paper_equation_paper_like/` | The honest baseline, 53.40% ± 9.77% (n=20), with full per-subject and per-fold accuracies and predictions. |
| `runs/partial_leakage_35386494/` plus `runs/partial_leakage_*/leakage_summary.json` | The leakage curve: a block-size sweep, including block=44 at 71.45% (+0.17pp vs the paper's 71.28%). |
| `runs/window_level_split_35337047/` | 100% within-clip memorisation (the window-level split). |
| `runs/maet_ablation_matrix_35279292/` | The 2x2 ablation matrix (clean vs paper_like, official vs paper-equation) with summary. |
| `runs/w3_dams_gct_evaluation/` | DAMS-GCT at 42.34% under honest evaluation (seed 42 and seed 123). |
| `runs/ia_maet/` | IA-MAET dual-protocol inflation results (baseline, class-weighted, IW-loss, aux-head, matrix). |
| `runs/mp_leakage/` | MultiPhysio-HRC external validation, a leakage sweep confirming the effect generalises across datasets. |
| `path_b_pretraining/runs/ablate_35536218/` | The SSL null result: finetune 42.48% vs scratch 42.83% vs linear probe. |
| `logs/*.out`, `logs/maet_leakage_35422784.err` | HPC job stdout and stderr for the runs above. For example, `maet_leakage_35422784.err` ends with `BLOCK SIZE 44 DONE: 71.45% +/- 3.72%`. |

---

## What is left out of this archive, and why

- The datasets (SEED-VII, MultiPhysio-HRC). They are licensed separately and are not mine to redistribute.
- The well-known third-party libraries. See `requirements.txt`.
- The official MAET reference file (`MAET model.py`). That is third-party code (Jiang et al.). My re-implementation is in `src/models/maet/` and the dissertation credits it.
- `path_a_labram/`. An exploratory path cut early, because raw-EEG foundation models need raw EEG and we only have DE features. It is out of scope and not part of the results.
- Personal environment and credential files (SSH, GitHub token, VPN configs).
- The large broken-protocol checkpoint sets from superseded March-2026 runs.
