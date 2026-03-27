#!/bin/bash
#============================================================
# SLURM Job Template for KCL Rosalind HPC
# DAMS-GCT Training
#============================================================

#SBATCH --job-name=dams_gct
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1                  # 1× A100 40GB
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err

# ── Setup ──
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Started: $(date)"

# Load modules
module load cuda/11.8 2>/dev/null || true

# Activate environment
source activate emotion_env 2>/dev/null || \
    source ~/envs/emotion_env/bin/activate 2>/dev/null || \
    echo "Warning: No conda/venv found"

# ── Train ──
# SEED-VII (62-ch EEG, 7-class)
python train.py \
    --config configs/seed_vii.yaml \
    --epochs 200 \
    --batch-size 128 \
    --device cuda

# To run MultiPhysio-HRC instead, use:
# python train.py \
#     --config configs/multiphysio_hrc.yaml \
#     --epochs 200 \
#     --batch-size 128 \
#     --device cuda

echo "Finished: $(date)"
