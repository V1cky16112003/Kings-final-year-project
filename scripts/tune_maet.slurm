#!/bin/bash -l
#============================================================
# SLURM Job for MAET Hyperparameter Tuning (SEED-VII)
# Grid search over the paper's HP ranges using a clip-level
# validation split carved from the TRAINING folds only.
# The test fold is never touched here.
#============================================================

#SBATCH --job-name=maet_tune
#SBATCH --partition=nmes_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/maet_tune_%j.out
#SBATCH --error=logs/maet_tune_%j.err

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Started: $(date)"

module load anaconda3/2022.10-gcc-13.2.0
module load cuda/11.8 2>/dev/null || true
source activate emotion_env
export PYTHONNOUSERSITE=1

# Args: $1 = data dir, $2 = subjects to tune on (comma-separated, default "1,2,3")
DATA_DIR="${1:-/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII}"
SUBJECTS="${2:-1,2,3}"

# Tuning on a few subjects keeps cost reasonable; the winner is applied globally.
python train_maet.py \
    --config configs/maet_seed_vii.yaml \
    --data-dir "$DATA_DIR" \
    --subject "$SUBJECTS" \
    --tune \
    --val-frac 0.25 \
    --epochs 200 \
    --batch-size 64 \
    --device cuda \
    --output-dir "runs/maet_tune_$SLURM_JOB_ID"

echo "Finished: $(date)"
echo "Read the BEST line above (or runs/maet_tune_$SLURM_JOB_ID/tuning_results.json),"
echo "then launch the full eval: sbatch scripts/train_maet.slurm $DATA_DIR"
echo "  with --lr/--weight-decay/--embed-dim set to the winner."
