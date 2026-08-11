#!/bin/bash
#SBATCH --job-name=dams_gct_seed7
#SBATCH --partition=nmes_gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/%j_seed7.out
#SBATCH --error=logs/%j_seed7.err

# ── Environment Setup ────────────────────────────────────────────────────────
export PYTHONNOUSERSITE=1
echo "======================================================"
echo "Job ID: $SLURM_JOB_ID"
echo "Node:   $SLURMD_NODENAME"
echo "Date:   $(date)"
echo "======================================================"

# Load required modules
CONDA_PATH="/software/spackages_v0_21_prod/apps/linux-ubuntu22.04-zen2/gcc-13.2.0/anaconda3-2022.10-5wy43yh5crcsmws4afls5thwoskzarhe"
source "${CONDA_PATH}/etc/profile.d/conda.sh" || source /etc/profile.d/conda.sh || true

# Activate your conda environment (isolated from local packages)
conda activate emotion_env || source activate emotion_env
export PYTHONNOUSERSITE=1

# ── Paths ────────────────────────────────────────────────────────────────────
PROJECT_DIR="$HOME/Kings_Final_Year_Project_Sync"
SCRATCH_DATA="/scratch/prj/inf_emotion_recognition/DataSet"
OUTPUT_DIR="/scratch/prj/inf_emotion_recognition/runs/seed_vii_${SLURM_JOB_ID}"
LOG_DIR="$PROJECT_DIR/logs"

mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

# ── Run Training ─────────────────────────────────────────────────────────────
cd "$PROJECT_DIR"

echo "Starting DAMS-GCT training on SEED-VII..."
echo "Dataset path: $SCRATCH_DATA/SEED-VII"
echo "Output path:  $OUTPUT_DIR"

/users/k25033735/.conda/envs/emotion_env/bin/python train.py \
    --config configs/hpc_seed_vii.yaml \
    --output-dir "$OUTPUT_DIR" \
    --device cuda

echo "======================================================"
echo "Training finished at $(date)"
echo "======================================================"

# ── Save results to RDS ──────────────────────────────────────────────────────
# Only attempt if the RDS mount is visible on this node
RDS_RUNS_DIR="/rds/prj/inf_emotion_recognition/runs"
if [ -d "/rds/prj/inf_emotion_recognition" ]; then
    echo "Syncing results to RDS for safekeeping..."
    mkdir -p "$RDS_RUNS_DIR"
    rsync -av "$OUTPUT_DIR/" "$RDS_RUNS_DIR/seed_vii_${SLURM_JOB_ID}/"
    echo "Results saved to RDS."
else
    echo "WARNING: RDS mount not found on this node. Results are saved locally in $OUTPUT_DIR"
fi
