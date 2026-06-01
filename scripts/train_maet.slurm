#!/bin/bash -l
#============================================================
# SLURM Job for MAET Replication (SEED-VII)
# Based on: Jiang et al., IEEE TAFFC 2025
#============================================================

#SBATCH --job-name=maet_seed7
#SBATCH --partition=nmes_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --chdir=/users/k25033735/Kings_Final_Year_Project_Sync
#SBATCH --output=/users/k25033735/Kings_Final_Year_Project_Sync/logs/maet_%j.out
#SBATCH --error=/users/k25033735/Kings_Final_Year_Project_Sync/logs/maet_%j.err

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Started: $(date)"

module load anaconda3/2022.10-gcc-13.2.0
module load cuda/11.8 2>/dev/null || true
source activate emotion_env
export PYTHONNOUSERSITE=1

DATA_DIR="${1:-/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII}"

python train_maet.py \
    --config configs/maet_seed_vii.yaml \
    --data-dir "$DATA_DIR" \
    --epochs 200 \
    --batch-size 64 \
    --device cuda \
    --output-dir "runs/maet_$SLURM_JOB_ID"

echo "Finished: $(date)"
