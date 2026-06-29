#!/bin/bash -l
#============================================================
# MAET reproducibility ablation — 2x2 matrix
#   {official, paper_equation} model x {clean, paper_like} protocol
# Writes four condition folders under:
#   runs/maet_ablation_matrix_<JOBID>/<condition_name>/
# and a cross-condition summary.json at the matrix root.
#============================================================

#SBATCH --job-name=maet_ablation
#SBATCH --partition=interruptible_gpu
#SBATCH --constraint=a100_80g
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --chdir=/users/k25033735/Kings_Final_Year_Project_Sync
#SBATCH --output=/users/k25033735/Kings_Final_Year_Project_Sync/logs/maet_ablation_%j.out
#SBATCH --error=/users/k25033735/Kings_Final_Year_Project_Sync/logs/maet_ablation_%j.err

echo "Job ID:  $SLURM_JOB_ID"
echo "Node:    $SLURM_NODELIST"
echo "GPU:     $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Started: $(date)"

module load anaconda3/2022.10-gcc-13.2.0
module load cuda/11.8 2>/dev/null || true
source activate emotion_env
export PYTHONNOUSERSITE=1

# Args:
#   $1 = SEED-VII data dir   (default: scratch path)
#   $2 = subjects            (default: all 20; pass "1" for a smoke test)
#   $3 = epochs override     (optional; e.g. 5 for a fast smoke test)
DATA_DIR="${1:-/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII}"
SUBJECTS="${2:-}"
EPOCHS="${3:-}"

OUT_DIR="runs/maet_ablation_matrix_$SLURM_JOB_ID"
mkdir -p logs "$OUT_DIR"

SUBJ_ARG=""
if [ -n "$SUBJECTS" ]; then
    SUBJ_ARG="--subject $SUBJECTS"
fi
EPOCH_ARG=""
if [ -n "$EPOCHS" ]; then
    EPOCH_ARG="--epochs $EPOCHS"
fi

echo "Data:     $DATA_DIR"
echo "Subjects: ${SUBJECTS:-ALL}"
echo "Output:   $OUT_DIR"

python experiments/maet_repro_ablation/run_ablation.py \
    --matrix \
    --config configs/maet_seed_vii.yaml \
    --data-dir "$DATA_DIR" \
    --device cuda \
    --output-dir "$OUT_DIR" \
    $SUBJ_ARG $EPOCH_ARG

# Re-print the summary (also written to $OUT_DIR/summary.json by the runner).
python experiments/maet_repro_ablation/aggregate_results.py "$OUT_DIR"

echo "Finished: $(date)"
