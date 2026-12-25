#!/bin/bash -l
#============================================================
# Persist all 20x4 fold checkpoints for a headline MAET run.
#   $1 = mode: "honest" (53.40%) or "leaky" (71.45%, block_size=44)
#   $2 = data dir (optional, defaults to scratch SEED-VII)
# Resumable: re-submitting continues from the last completed subject,
# so preemption on interruptible_gpu only loses the in-flight subject.
#============================================================

#SBATCH --job-name=full_ckpt
#SBATCH --partition=interruptible_gpu
#SBATCH --constraint=a100_80g
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --chdir=/users/k25033735/Kings_Final_Year_Project_Sync
#SBATCH --output=/users/k25033735/Kings_Final_Year_Project_Sync/logs/full_ckpt_%j.out
#SBATCH --error=/users/k25033735/Kings_Final_Year_Project_Sync/logs/full_ckpt_%j.err

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Started: $(date)"

module load anaconda3/2022.10-gcc-13.2.0
module load cuda/11.8 2>/dev/null || true
source activate emotion_env
export PYTHONNOUSERSITE=1

MODE="${1:?usage: sbatch export_full_checkpoints.slurm <honest|leaky> [data_dir]}"
DATA_DIR="${2:-/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII}"

EXTRA=""
if [ "$MODE" = "leaky" ]; then
    EXTRA="--block-size 44"
fi

echo "Mode: $MODE | Data: $DATA_DIR | Extra: $EXTRA"

python experiments/w4_inference_demo/export_full_checkpoints.py \
    --mode "$MODE" \
    --data-dir "$DATA_DIR" \
    --output-dir runs/full_checkpoints \
    --epochs 200 \
    --lr 3e-4 \
    --weight-decay 1e-4 \
    --embed-dim 64 \
    --device cuda \
    $EXTRA

echo "Finished: $(date)"
