#!/bin/bash -l
#============================================================
# W4 — Export deployable demo checkpoints (MAET + DAMS-GCT)
# Trains one showcase fold per model under the canonical
# `paper_like` protocol and persists model.pt + norm_stats.json
# + model_config.json + test_windows.npz for the CPU demo.
#
# Usage:
#   sbatch scripts/w4_export_checkpoint.slurm <DATA_DIR> [SUBJECT] [FOLD]
#   defaults: <DATA_DIR>=/scratch/.../SEED-VII  SUBJECT=1  FOLD=0
#============================================================

#SBATCH --job-name=w4_export
#SBATCH --partition=interruptible_gpu
#SBATCH --constraint=a100_80g
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --chdir=/users/k25033735/Kings_Final_Year_Project_Sync
#SBATCH --output=/users/k25033735/Kings_Final_Year_Project_Sync/logs/w4_export_%j.out
#SBATCH --error=/users/k25033735/Kings_Final_Year_Project_Sync/logs/w4_export_%j.err

echo "Job ID: $SLURM_JOB_ID | Node: $SLURM_NODELIST | Started: $(date)"
nvidia-smi --query-gpu=name --format=csv,noheader

module load anaconda3/2022.10-gcc-13.2.0
module load cuda/11.8 2>/dev/null || true
source activate emotion_env
export PYTHONNOUSERSITE=1

mkdir -p logs
DATA_DIR="${1:-/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII}"
SUBJECT="${2:-1}"
FOLD="${3:-0}"

# Honest-baseline HPs (W1 winner: lr=3e-4, wd=1e-4, embed_dim=64).
# DAMS-GCT reads its model block from configs/base.yaml; lr/wd overridden here.
echo "Data:     $DATA_DIR"
echo "Subject:  $SUBJECT"
echo "Fold:     $FOLD"

python experiments/w4_inference_demo/export_checkpoint.py \
    --model both \
    --subject "$SUBJECT" \
    --fold "$FOLD" \
    --data-dir "$DATA_DIR" \
    --device cuda \
    --seed 42 \
    --output-dir demo_artifacts \
    --lr 3e-4 --weight-decay 1e-4

echo "Finished: $(date)"
echo "Artifacts in: demo_artifacts/ (rsync back to Mac via sync_from_hpc.sh)"
