# Reproducibility guide

This repository holds the code for the dissertation **"Leakage Artefacts in Multimodal Emotion Recognition"**.

The evaluation loop used to be duplicated across several experiment branches. It now runs through a single unified pipeline, described below.

## 1. Where the canonical code lives

Three harnesses do the real evaluation work:

- `train_maet.py`: the strict standard baseline evaluator at the project root.
- `experiments/maet_repro_ablation/run_ablation.py`: the ablation tool behind the core findings. It runs the 2x2 protocol matrix (`clean` vs `paper_like`).
- `experiments/w3_dams_gct/train_dams_gct.py`: the wrapper for the W3 DAMS-GCT comparison.

### Archived paths

- `path_a_labram/`: set aside because of a modality mismatch. It needs raw EEG, and we only have DE features.
- `path_b_pretraining/`: a null finding (scratch 42.83% vs pretrained 42.48%). Kept for reference. It depends on `pretrain_maet.py` reaching the unified `src.models.maet` architecture.

## 2. Reproducing the core results

### Finding 1: the honest baseline (~53.40%)

What the MAET architecture actually generalises to under a protocol with no leakage.

```bash
python experiments/maet_repro_ablation/run_ablation.py --matrix
# Produces the 4-quadrant benchmark spanning clean and paper_like methodologies.
```

### Finding 2: the leakage curve figure (W2)

Regenerate the cliff figure. It shows the +0.17pp threshold that artificially reproduces the paper's 71.28% claim.

```bash
python experiments/maet_repro_ablation/run_partial_leakage.py  # Gen results
python experiments/maet_repro_ablation/plot_leakage_curve.py   # Draw figure
```

### Finding 3: Phase-2 comparison null results (W3)

Check how advanced architectures behave under strict, un-leaked clip boundaries.

```bash
# DAMS-GCT Full Evaluation (42.34%)
python experiments/w3_dams_gct/train_dams_gct.py --data-dir <path>
```

### Finding 4: uncertainty calibration (W4)

Export a checkpoint and check the MC-dropout Expected Calibration Error (ECE).

```bash
# HPC Context
sbatch scripts/w4_export_checkpoint.slurm
# Local Mac Context
bash sync_from_hpc.sh
python experiments/w4_inference_demo/check_calibration.py --artifacts <exported checkpoint dir> --model maet
```

The exported checkpoints are not bundled in this archive, so run the export step first
and point `--artifacts` at whatever directory it writes.
