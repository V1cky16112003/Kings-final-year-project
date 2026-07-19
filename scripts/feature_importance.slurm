#!/bin/bash -l
#============================================================
# Feature importance analysis — ablation over feature groups
# under honest protocol (block_size=64, paper_like).
# Default: 5 representative subjects (1,3,7,12,14).
# 8 conditions × 5 subjects × ~8 min/subject ≈ ~5h on A100.
#============================================================

#SBATCH --job-name=feat_importance
#SBATCH --partition=interruptible_gpu
#SBATCH --constraint=a100_80g
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --chdir=/users/k25033735/Kings_Final_Year_Project_Sync
#SBATCH --output=/users/k25033735/Kings_Final_Year_Project_Sync/logs/feat_importance_%j.out
#SBATCH --error=/users/k25033735/Kings_Final_Year_Project_Sync/logs/feat_importance_%j.err

echo "Job ID:  $SLURM_JOB_ID"
echo "Node:    $SLURM_NODELIST"
echo "GPU:     $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Started: $(date)"

module load anaconda3/2022.10-gcc-13.2.0
module load cuda/11.8 2>/dev/null || true
source activate emotion_env
export PYTHONNOUSERSITE=1

DATA_DIR="${1:-/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII}"
SUBJECTS="${2:-1,3,7,12,14}"
OUT_DIR="${3:-runs/feature_importance_$SLURM_JOB_ID}"

mkdir -p logs "$OUT_DIR"

echo "Data:     $DATA_DIR"
echo "Subjects: $SUBJECTS"
echo "Output:   $OUT_DIR"

python experiments/maet_repro_ablation/compute_feature_importance.py \
    --config configs/maet_seed_vii.yaml \
    --data-dir "$DATA_DIR" \
    --subject "$SUBJECTS" \
    --device cuda \
    --output-dir "$OUT_DIR" \
    --seed 42

echo "Finished: $(date)"
