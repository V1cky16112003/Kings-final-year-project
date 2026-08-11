#!/bin/bash -l
#============================================================
# MAET partial-leakage sweep — where does 71.28% fall on the leakage curve?
#   Fixed: paper_equation model, paper_like protocol,
#          lr=3e-4/wd=1e-4/dim=64 (Plan A winning config)
#   Varies: split granularity (block_size windows per leakage unit),
#           from block_size=1 (max leakage, matches window-level split,
#           known ~100%) to block_size=clip (zero leakage, matches
#           clip-level split, known ~44%).
# Writes runs/partial_leakage_<JOBID>/configs/block_<N>.json (resumable,
# one file per block size) and leakage_summary.json at the root.
#============================================================

#SBATCH --job-name=maet_leakage
#SBATCH --partition=interruptible_gpu
#SBATCH --constraint=a100_80g
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --chdir=/users/k25033735/Kings_Final_Year_Project_Sync
#SBATCH --output=/users/k25033735/Kings_Final_Year_Project_Sync/logs/maet_leakage_%j.out
#SBATCH --error=/users/k25033735/Kings_Final_Year_Project_Sync/logs/maet_leakage_%j.err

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
#   $2 = subjects            (default: all 20; pass "1" for a smoke test,
#                              "1,2,3" to match prior experiments)
#   $3 = block sizes         (default: "1,2,4,8,16,clip")
#   $4 = epochs override     (optional; e.g. 3 for a fast smoke test)
DATA_DIR="${1:-/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII}"
SUBJECTS="${2:-}"
BLOCKS="${3:-1,2,4,8,16,clip}"
EPOCHS="${4:-}"

# Stable output dir so a requeued job resumes into the SAME folder
# (per-block-size resumability handles preemption cheaply).
OUT_DIR="${LEAKAGE_OUT:-runs/partial_leakage_$SLURM_JOB_ID}"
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
echo "Blocks:   $BLOCKS"
echo "Output:   $OUT_DIR"

python experiments/maet_repro_ablation/run_partial_leakage.py \
    --config configs/maet_seed_vii.yaml \
    --data-dir "$DATA_DIR" \
    --device cuda \
    --block-sizes "$BLOCKS" \
    --output-dir "$OUT_DIR" \
    $SUBJ_ARG $EPOCH_ARG

echo "Finished: $(date)"
