#!/bin/bash -l
#============================================================
# SLURM Job for MAET Hyperparameter Tuning (SEED-VII)
# Grid search over the paper's HP ranges using a clip-level
# validation split carved from the TRAINING folds only.
# The test fold is never touched here.
#============================================================

#SBATCH --job-name=maet_tune
#SBATCH --partition=nmes_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --chdir=/users/k25033735/Kings_Final_Year_Project_Sync
#SBATCH --output=/users/k25033735/Kings_Final_Year_Project_Sync/logs/maet_tune_%j.out
#SBATCH --error=/users/k25033735/Kings_Final_Year_Project_Sync/logs/maet_tune_%j.err

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Started: $(date)"

export PYTHONNOUSERSITE=1
PYTHON=~/.conda/envs/emotion_env/bin/python

DATA_DIR="${1:-/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII}"
SUBJECTS="${2:-1,2,3}"

$PYTHON train_maet.py \
    --config configs/maet_seed_vii.yaml \
    --data-dir "$DATA_DIR" \
    --subject "$SUBJECTS" \
    --tune \
    --val-frac 0.25 \
    --epochs 200 \
    --batch-size 64 \
    --device cuda \
    --output-dir "runs/maet_tune_$SLURM_JOB_ID"

echo "Finished: $(date)"
echo ""
echo "Best HPs → runs/maet_tune_$SLURM_JOB_ID/tuning_results.json"
echo "Then run: sbatch scripts/train_maet.slurm $DATA_DIR"
