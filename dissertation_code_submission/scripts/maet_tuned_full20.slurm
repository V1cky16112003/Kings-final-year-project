#!/bin/bash -l
#============================================================
# MAET Plan A confirmation — best tuned config on all 20 subjects
#   paper_equation model + paper_like protocol
#   lr=3e-4, weight_decay=1e-4, embed_dim=64 (winner of the 18-config sweep)
# Writes runs/maet_tuned_full20_<JOBID>/{results.json,predictions.json}
#============================================================

#SBATCH --job-name=maet_tuned_full20
#SBATCH --partition=interruptible_gpu
#SBATCH --constraint=a100_80g
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --chdir=/users/k25033735/Kings_Final_Year_Project_Sync
#SBATCH --output=/users/k25033735/Kings_Final_Year_Project_Sync/logs/maet_tuned_full20_%j.out
#SBATCH --error=/users/k25033735/Kings_Final_Year_Project_Sync/logs/maet_tuned_full20_%j.err

echo "Job ID:  $SLURM_JOB_ID"
echo "Node:    $SLURM_NODELIST"
echo "GPU:     $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Started: $(date)"

module load anaconda3/2022.10-gcc-13.2.0
module load cuda/11.8 2>/dev/null || true
source activate emotion_env
export PYTHONNOUSERSITE=1

# Args:
#   $1 = SEED-VII data dir (default: scratch path)
#   $2 = subjects          (default: all 20; pass e.g. "1,2,3" for a subset)
DATA_DIR="${1:-/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII}"
SUBJECTS="${2:-}"

OUT_DIR="runs/maet_tuned_full20_$SLURM_JOB_ID"
mkdir -p logs "$OUT_DIR"

SUBJ_ARG=""
if [ -n "$SUBJECTS" ]; then
    SUBJ_ARG="--subject $SUBJECTS"
fi

echo "Data:     $DATA_DIR"
echo "Subjects: ${SUBJECTS:-ALL}"
echo "Output:   $OUT_DIR"

python experiments/maet_repro_ablation/run_ablation.py \
    --model-variant paper_equation --protocol paper_like \
    --lr 3e-4 --weight-decay 1e-4 --embed-dim 64 \
    --config configs/maet_seed_vii.yaml \
    --data-dir "$DATA_DIR" \
    --device cuda \
    --output-dir "$OUT_DIR" \
    $SUBJ_ARG

echo "Finished: $(date)"
