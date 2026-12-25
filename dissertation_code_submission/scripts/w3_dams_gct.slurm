#!/bin/bash -l
#============================================================
# W3 Phase-2 Evaluation — DAMS-GCT
# Evaluates DAMS-GCT against SEED-VII using the canonical `paper_like` protocol.
#
# Usage:
#   sbatch scripts/w3_dams_gct.slurm <DATA_DIR> [SUBJECTS]
#============================================================

#SBATCH --job-name=w3_dams_gct
#SBATCH --partition=interruptible_gpu
#SBATCH --constraint=a100_80g
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --chdir=/users/k25033735/Kings_Final_Year_Project_Sync
#SBATCH --output=/users/k25033735/Kings_Final_Year_Project_Sync/logs/dams_gct_%j.out
#SBATCH --error=/users/k25033735/Kings_Final_Year_Project_Sync/logs/dams_gct_%j.err

echo "Job ID: $SLURM_JOB_ID | Node: $SLURM_NODELIST | Started: $(date)"
nvidia-smi --query-gpu=name --format=csv,noheader

module load anaconda3/2022.10-gcc-13.2.0
module load cuda/11.8 2>/dev/null || true
source activate emotion_env
export PYTHONNOUSERSITE=1

mkdir -p logs
DATA_DIR="${1:-/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII}"
SUBJECTS="${2:-}"
OUT="runs/w3_dams_gct_evaluation"

SUBJ_ARG=""
if [ -n "$SUBJECTS" ]; then
    SUBJ_ARG="--subject $SUBJECTS"
fi

echo "Data:     $DATA_DIR"
echo "Subjects: ${SUBJECTS:-ALL}"
echo "Output:   $OUT"

# 3-seed evaluation per the W3 plan. Use the tuned MAET HPs as a starting point.
for SEED in 42 123 999; do
    echo "=== SEED $SEED ==="
    python experiments/w3_dams_gct/train_dams_gct.py \
        --data-dir "$DATA_DIR" \
        --device cuda \
        --seed "$SEED" \
        --output-dir "$OUT/seed_$SEED" \
        --lr 3e-4 --weight-decay 1e-4 \
        $SUBJ_ARG
done

echo "Finished: $(date)"
