#!/bin/bash -l
#============================================================
# Smoke test — paper-faithful MAET, subject 1 only (~8 min)
#============================================================
#SBATCH --job-name=maet_tuned_smoke
#SBATCH --partition=nmes_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --chdir=/users/k25033735/Kings_Final_Year_Project_Sync
#SBATCH --output=/users/k25033735/Kings_Final_Year_Project_Sync/logs/maet_tuned_smoke_%j.out
#SBATCH --error=/users/k25033735/Kings_Final_Year_Project_Sync/logs/maet_tuned_smoke_%j.err

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Started: $(date)"

export PYTHONNOUSERSITE=1
PYTHON=~/.conda/envs/emotion_env/bin/python
DATA="${1:-/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII}"

cd tuned_training

$PYTHON train_maet.py \
    --config configs/maet_seed_vii.yaml \
    --data-dir "$DATA" \
    --subject 1 \
    --device cuda \
    --output-dir "runs/smoke_$SLURM_JOB_ID"

echo "Finished: $(date)"
echo "Results: tuned_training/runs/smoke_$SLURM_JOB_ID/results.json"
