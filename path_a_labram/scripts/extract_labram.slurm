#!/bin/bash -l
#============================================================
# Path A — LaBraM offline feature extraction for SEED-VII
# Runs once; writes labram_features/N.mat for N=1..20.
# ~30 min on A100 for all 20 subjects.
#============================================================

#SBATCH --job-name=labram_extract
#SBATCH --partition=interruptible_gpu
#SBATCH --constraint=a100_80g
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --chdir=/users/k25033735/Kings_Final_Year_Project_Sync/path_a_labram
#SBATCH --output=/users/k25033735/Kings_Final_Year_Project_Sync/path_a_labram/logs/extract_%j.out
#SBATCH --error=/users/k25033735/Kings_Final_Year_Project_Sync/path_a_labram/logs/extract_%j.err

echo "Job ID: $SLURM_JOB_ID | Node: $SLURM_NODELIST | Started: $(date)"
nvidia-smi --query-gpu=name --format=csv,noheader

set -e   # propagate Python exit codes so SLURM marks job FAILED on error

module load anaconda3/2022.10-gcc-13.2.0
module load cuda/11.8 2>/dev/null || true
source activate emotion_env
export PYTHONNOUSERSITE=1

mkdir -p logs

DATA_DIR="${1:-/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII}"
LABRAM_DIR="${2:-/users/k25033735/Kings_Final_Year_Project_Sync/LaBraM}"
OUT_DIR="${3:-$DATA_DIR/labram_features}"

echo "Data:   $DATA_DIR"
echo "LaBraM: $LABRAM_DIR"
echo "Output: $OUT_DIR"

python extract_labram_features.py \
    --data-dir    "$DATA_DIR" \
    --labram-dir  "$LABRAM_DIR" \
    --output-dir  "$OUT_DIR" \
    --device cuda \
    --batch-size 512 \
    "${@:4}"

echo "Finished: $(date)"
echo "Features at: $OUT_DIR"
