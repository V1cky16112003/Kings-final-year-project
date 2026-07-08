#!/bin/bash -l
#============================================================
# W1 — isolate the 34.34% vs 53.40% zero-leakage inconsistency.
#   Holds the canonical honest protocol fixed (official model, train-only
#   z-score, val-based early stopping — run_evaluation()'s exact logic) and
#   swaps ONLY the fold-assignment mechanism:
#     clip_to_fold      — the paper's deterministic mapping (train_maet.py)
#     stratified_clip   — StratifiedKFold over whole clips (block=clip)
#   Averaged over 3 seeds (W1 seed-averaging requirement).
# Writes runs/w1_split_comparison_<JOBID>/configs/<method>_seed<N>.json
# (resumable, one file per method x seed) and split_comparison_summary.json.
#============================================================

#SBATCH --job-name=maet_w1_split
#SBATCH --partition=interruptible_gpu
#SBATCH --constraint=a100_80g
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --chdir=/users/k25033735/w1_leakfree_baseline_worktree
#SBATCH --output=/users/k25033735/w1_leakfree_baseline_worktree/logs/maet_w1_split_%j.out
#SBATCH --error=/users/k25033735/w1_leakfree_baseline_worktree/logs/maet_w1_split_%j.err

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
#   $2 = subjects            (default: "1,2,3" fast diagnostic;
#                              pass "" for the full-20 reconfirmation)
#   $3 = seeds               (default: "42,43,44")
#   $4 = epochs override     (optional; e.g. 3 for a fast smoke test)
#   $5 = methods             (default: "clip_to_fold,stratified_clip";
#                              pass "clip_to_fold" alone for the full-20
#                              honest-baseline reconfirmation — the
#                              split-mechanism question is already settled)
#   $6 = lr override         (optional; pass 3e-4 to match the winning tuned
#                              config used by job 35337654's 53.40% baseline)
#   $7 = weight-decay override (optional; pass 1e-4 to match the same config)
DATA_DIR="${1:-/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII}"
SUBJECTS="${2-1,2,3}"
SEEDS="${3:-42,43,44}"
EPOCHS="${4:-}"
METHODS="${5:-clip_to_fold,stratified_clip}"
LR="${6:-}"
WD="${7:-}"

OUT_DIR="${W1_OUT:-runs/w1_split_comparison_$SLURM_JOB_ID}"
mkdir -p logs "$OUT_DIR"

SUBJ_ARG=""
if [ -n "$SUBJECTS" ]; then
    SUBJ_ARG="--subject $SUBJECTS"
fi
EPOCH_ARG=""
if [ -n "$EPOCHS" ]; then
    EPOCH_ARG="--epochs $EPOCHS"
fi
LR_ARG=""
if [ -n "$LR" ]; then
    LR_ARG="--lr $LR"
fi
WD_ARG=""
if [ -n "$WD" ]; then
    WD_ARG="--weight-decay $WD"
fi

echo "Data:     $DATA_DIR"
echo "Subjects: ${SUBJECTS:-ALL}"
echo "Seeds:    $SEEDS"
echo "Methods:  $METHODS"
echo "LR:       ${LR:-config default}"
echo "WD:       ${WD:-config default}"
echo "Output:   $OUT_DIR"

python experiments/maet_repro_ablation/run_split_method_comparison.py \
    --config configs/maet_seed_vii.yaml \
    --data-dir "$DATA_DIR" \
    --device cuda \
    --seeds "$SEEDS" \
    --methods "$METHODS" \
    --output-dir "$OUT_DIR" \
    $SUBJ_ARG $EPOCH_ARG $LR_ARG $WD_ARG

echo "Finished: $(date)"
