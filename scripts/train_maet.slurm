#!/bin/bash -l
#============================================================
# SLURM Job for MAET Replication (SEED-VII)
# Based on: Jiang et al., IEEE TAFFC 2025
#============================================================

#SBATCH --job-name=maet_seed7
#SBATCH --partition=nmes_gpu
#SBATCH --gres=gpu:1              # 1 GPU
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00                # 4rd fold CV takes time
#SBATCH --output=logs/maet_%j.out
#SBATCH --error=logs/maet_%j.err

# ── Environment Setup ──
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Started: $(date)"

# Load modules from KCL CREATE catalog
module load anaconda3/2022.10-gcc-13.2.0
module load cuda/11.8 2>/dev/null || true

# Activate environment
source activate emotion_env
export PYTHONNOUSERSITE=1

# ── Hyperparameters from paper ──
# d_e=64, lr=1e-4, batch=64, 4-fold subject-dependent CV
# Note: --data-dir should point to the SEED-VII folder on the HPC

DATA_DIR="${1:-/scratch/users/$USER/datasets/SEED-VII}"

python train_maet.py \
    --config configs/maet_seed_vii.yaml \
    --data-dir "$DATA_DIR" \
    --epochs 200 \
    --batch-size 64 \
    --device cuda \
    --output-dir "runs/maet_replication_$SLURM_JOB_ID"

echo "Finished: $(date)"
