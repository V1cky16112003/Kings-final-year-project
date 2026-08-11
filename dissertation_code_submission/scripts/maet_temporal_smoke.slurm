#!/bin/bash -l
#============================================================
# Feature A kill-gate smoke test: temporal_delta vs paper_equation
#   3 subjects (1,2,3) x 3 seeds x 2 variants, block_size=44 (the
#   leaky-protocol config that reproduces 71.45% on the full 20-subject
#   paper_equation baseline).
#   Single job, sequential runs (one job at a time on interruptible_gpu
#   per project preference). Each run writes to its own subdir so all
#   6 results are directly comparable and resumable if preempted.
#
# Feature A augments EEG with within-block first-order temporal delta
# ([eeg_norm | delta_eeg], 620-dim) — the mechanism-matched "leakage-
# exploitation ceiling" control (council decision, Feature B null, 13 Jul).
#
# Kill-gate (council-mandated, see plan act-like-a-researcher-velvet-wind):
#   proceed to the full 20-subject dual-protocol run ONLY IF
#   mean(temporal_delta) - mean(paper_equation) > std-across-seeds AND the
#   direction is consistent across at least 2 of 3 subjects.
#============================================================

#SBATCH --job-name=temporal_smoke
#SBATCH --partition=interruptible_gpu
#SBATCH --constraint=a100_80g
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --chdir=/users/k25033735/Kings_Final_Year_Project_Sync
#SBATCH --output=/users/k25033735/Kings_Final_Year_Project_Sync/logs/temporal_smoke_%j.out
#SBATCH --error=/users/k25033735/Kings_Final_Year_Project_Sync/logs/temporal_smoke_%j.err

echo "Job ID:  $SLURM_JOB_ID"
echo "Node:    $SLURM_NODELIST"
echo "GPU:     $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Started: $(date)"

module load anaconda3/2022.10-gcc-13.2.0
module load cuda/11.8 2>/dev/null || true
source activate emotion_env
export PYTHONNOUSERSITE=1

DATA_DIR="${1:-/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII}"
SUBJECTS="${2:-1,2,3}"
SEEDS="${3:-0,1,2}"
BLOCK="${4:-44}"

OUT_ROOT="${LEAKAGE_OUT:-runs/temporal_smoke_$SLURM_JOB_ID}"
mkdir -p logs "$OUT_ROOT"

echo "Data:     $DATA_DIR"
echo "Subjects: $SUBJECTS"
echo "Seeds:    $SEEDS"
echo "Block:    $BLOCK"
echo "Output:   $OUT_ROOT"

IFS=',' read -ra SEED_ARR <<< "$SEEDS"

for VARIANT in paper_equation temporal_delta; do
    for SEED in "${SEED_ARR[@]}"; do
        RUN_DIR="$OUT_ROOT/${VARIANT}_seed${SEED}"
        mkdir -p "$RUN_DIR"
        echo "=== variant=$VARIANT seed=$SEED -> $RUN_DIR ==="
        python experiments/maet_repro_ablation/run_partial_leakage.py \
            --config configs/maet_seed_vii.yaml \
            --data-dir "$DATA_DIR" \
            --device cuda \
            --subject "$SUBJECTS" \
            --block-sizes "$BLOCK" \
            --model-variant "$VARIANT" \
            --seed "$SEED" \
            --output-dir "$RUN_DIR"
    done
done

echo "Finished: $(date)"
echo "All 6 runs written under $OUT_ROOT — compare block_${BLOCK}.json mean accuracy across variant/seed."
