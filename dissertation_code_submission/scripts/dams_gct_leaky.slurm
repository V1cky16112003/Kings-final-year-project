#!/bin/bash -l
#============================================================
# WI-0: DAMS-GCT dual-protocol evaluation
#   Runs DAMSGCTAdapter under BOTH protocols in one job:
#     - block_size=44 (leaky, primary baseline 71.45%) — fills the
#       comparison gap (honest result: 42.34%, never run leaky)
#     - block_size=64 (honest) — replicates the known 42.34% as a
#       sanity check and gives a clean dual-protocol pair
#   All 20 subjects, seed 42, sequential (one job at a time).
#============================================================

#SBATCH --job-name=dams_gct_leaky
#SBATCH --partition=interruptible_gpu
#SBATCH --constraint=a100_80g
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --chdir=/users/k25033735/Kings_Final_Year_Project_Sync
#SBATCH --output=/users/k25033735/Kings_Final_Year_Project_Sync/logs/dams_gct_leaky_%j.out
#SBATCH --error=/users/k25033735/Kings_Final_Year_Project_Sync/logs/dams_gct_leaky_%j.err

echo "Job ID:  $SLURM_JOB_ID"
echo "Node:    $SLURM_NODELIST"
echo "GPU:     $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Started: $(date)"

module load anaconda3/2022.10-gcc-13.2.0
module load cuda/11.8 2>/dev/null || true
source activate emotion_env
export PYTHONNOUSERSITE=1

DATA_DIR="${1:-/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII}"
SUBJECTS="${2:-all}"
SEED="${3:-42}"

OUT_ROOT="${LEAKAGE_OUT:-runs/dams_gct_leaky_$SLURM_JOB_ID}"
mkdir -p logs "$OUT_ROOT"

echo "Data:     $DATA_DIR"
echo "Subjects: $SUBJECTS"
echo "Seed:     $SEED"
echo "Output:   $OUT_ROOT"

SUBJ_FLAG=""
if [ "$SUBJECTS" != "all" ]; then
    SUBJ_FLAG="--subject $SUBJECTS"
fi

# Run leaky (block=44) and honest (block=64) back-to-back in one job.
for BLOCK in 44 64; do
    RUN_DIR="$OUT_ROOT/dams_gct_block${BLOCK}_seed${SEED}"
    mkdir -p "$RUN_DIR"
    echo "=== DAMS-GCT block_size=$BLOCK seed=$SEED -> $RUN_DIR ==="
    python experiments/maet_repro_ablation/run_partial_leakage.py \
        --config configs/maet_seed_vii.yaml \
        --data-dir "$DATA_DIR" \
        --device cuda \
        $SUBJ_FLAG \
        --block-sizes "$BLOCK" \
        --model-variant dams_gct \
        --seed "$SEED" \
        --output-dir "$RUN_DIR"
done

echo "Finished: $(date)"
echo "Results under $OUT_ROOT — compare block_44.json vs block_64.json."
