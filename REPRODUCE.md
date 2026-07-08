# Codebase Consolidation & Reproducibility Guide

This repository contains the code for the dissertation **"Leakage Artefacts in Multimodal Emotion Recognition"**.

Following W5 (Codebase Consolidation), all redundant instances of the evaluation loop across the experimentation branches have been deprecated in favor of a single unified pipeline.

## 1. Single Source of Truth

The canonical evaluation harnesses are:
- `train_maet.py` — The strict, standard baseline evaluator at the project root.
- `experiments/maet_repro_ablation/run_ablation.py` — The master ablation tool that produced the core thesis findings by running 2x2 protocols (`clean` vs `paper_like`).
- `experiments/w3_dams_gct/train_dams_gct.py` — The canonical wrapper used for the W3 DAMS-GCT comparison.

### Deprecated (Archived) Paths
- `path_a_labram/` — Archived due to modality mismatch (requires raw EEG, we possess DE features).
- `path_b_pretraining/` — Null finding (Scratch 42.83% vs Pretrained 42.48%). Kept for documentation/reference, but relies on `pretrain_maet.py` accessing the unified `src.models.maet` architecture.

## 2. Reproducing The Core Thesis Results

### Finding 1: The Honest Baseline (~53.40%)
The actual generalisable capacity of the MAET architecture under a rigorously un-leaked protocol.
```bash
python experiments/maet_repro_ablation/run_ablation.py --matrix
# Produces the 4-quadrant benchmark spanning clean and paper_like methodologies.
```

### Finding 2: The Leakage Curve Figure (W2)
Re-generate the cliff figure demonstrating the exact +0.17pp threshold that artificially reproduces the paper's 71.28% claim:
```bash
python experiments/maet_repro_ablation/run_partial_leakage.py  # Gen results
python experiments/maet_repro_ablation/plot_leakage_curve.py   # Draw figure
```

### Finding 3: Phase-2 Comparison Null Results (W3)
Verify the limitations of advanced architectures operating under strict un-leaked clip bounds:
```bash
# DAMS-GCT Full Evaluation (42.34%)
python experiments/w3_dams_gct/train_dams_gct.py --data-dir <path>
```

### Finding 4: CPU Uncertainty Inference Demo (W4)
Export a demo checkpoint and verify MC-Dropout Expected Calibration Error (ECE):
```bash
# HPC Context
sbatch scripts/w4_export_checkpoint.slurm
# Local Mac Context
bash sync_from_hpc.sh
python experiments/w4_inference_demo/check_calibration.py --artifacts demo_artifacts/maet/subject_1_fold_0 --model maet
streamlit run demo/app.py
```
