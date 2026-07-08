#!/bin/bash -l
#============================================================
# Path A — MAET fine-tuning on LaBraM features
# Usage:
#   sbatch scripts/train_maet_labram.slurm <DATA_DIR> <LABRAM_FEATURES_DIR> [SUBJECTS]
# Example (smoke — 3 subjects):
#   sbatch scripts/train_maet_labram.slurm $DATA $DATA/labram_features 1,2,3
# Example (full 20 subjects):
#   sbatch scripts/train_maet_labram.slurm $DATA $DATA/labram_features
#============================================================

#SBATCH --job-name=maet_labram
#SBATCH --partition=interruptible_gpu
#SBATCH --constraint=a100_80g
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --chdir=/users/k25033735/Kings_Final_Year_Project_Sync/path_a_labram
#SBATCH --output=/users/k25033735/Kings_Final_Year_Project_Sync/path_a_labram/logs/train_labram_%j.out
#SBATCH --error=/users/k25033735/Kings_Final_Year_Project_Sync/path_a_labram/logs/train_labram_%j.err

echo "Job ID: $SLURM_JOB_ID | Node: $SLURM_NODELIST | Started: $(date)"
nvidia-smi --query-gpu=name --format=csv,noheader

module load anaconda3/2022.10-gcc-13.2.0
module load cuda/11.8 2>/dev/null || true
source activate emotion_env
export PYTHONNOUSERSITE=1

mkdir -p logs

DATA_DIR="${1:-/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII}"
LABRAM_FEATURES="${2:-$DATA_DIR/labram_features}"
SUBJECTS="${3:-}"

SUBJ_FLAG=""
[ -n "$SUBJECTS" ] && SUBJ_FLAG="--subject $SUBJECTS"

python train_maet.py \
    --config configs/maet_seed_vii_labram.yaml \
    --data-dir "$DATA_DIR" \
    --labram-features-dir "$LABRAM_FEATURES" \
    --device cuda \
    --output-dir "runs/labram_$SLURM_JOB_ID" \
    $SUBJ_FLAG

echo "Finished: $(date)"
echo "Results at: runs/labram_$SLURM_JOB_ID/results.json"
