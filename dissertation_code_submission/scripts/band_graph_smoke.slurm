#!/bin/bash -l
#============================================================
# Feature C kill-gate smoke test: band_graph vs paper_equation
#   3 subjects (1,2,3) x 3 seeds x 2 variants x 2 block sizes
#   (block=44 leaky, block=64 honest) — 12 runs total, sequential.
#
# Kill-gate rule (consistent with Features A/B):
#   Proceed to full 20-subject dual-protocol eval ONLY IF
#   mean(band_graph) - mean(paper_equation) > std-across-seeds AND
#   direction is consistent in >=2 of 3 subjects (at block=44).
#   A null is logged as the 6th null in the leakage-robustness study.
#============================================================

#SBATCH --job-name=band_graph_smoke
#SBATCH --partition=interruptible_gpu
#SBATCH --constraint=a100_80g
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --chdir=/users/k25033735/Kings_Final_Year_Project_Sync
#SBATCH --output=/users/k25033735/Kings_Final_Year_Project_Sync/logs/band_graph_smoke_%j.out
#SBATCH --error=/users/k25033735/Kings_Final_Year_Project_Sync/logs/band_graph_smoke_%j.err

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

OUT_ROOT="${LEAKAGE_OUT:-runs/band_graph_smoke_$SLURM_JOB_ID}"
mkdir -p logs "$OUT_ROOT"

echo "Data:     $DATA_DIR"
echo "Subjects: $SUBJECTS"
echo "Seeds:    $SEEDS"
echo "Output:   $OUT_ROOT"

IFS=',' read -ra SEED_ARR <<< "$SEEDS"

for BLOCK in 44 64; do
    for VARIANT in paper_equation band_graph; do
        for SEED in "${SEED_ARR[@]}"; do
            RUN_DIR="$OUT_ROOT/${VARIANT}_block${BLOCK}_seed${SEED}"
            mkdir -p "$RUN_DIR"
            echo "=== variant=$VARIANT block=$BLOCK seed=$SEED -> $RUN_DIR ==="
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
done

echo "Finished: $(date)"
echo "Compare block_44.json mean_accuracy across variant/seed under $OUT_ROOT."
