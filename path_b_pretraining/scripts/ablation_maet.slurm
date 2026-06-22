#!/bin/bash -l
#============================================================
# Path B — Stage 3 ablation (GO/NO-GO gate)
# Runs the SAME subjects/seed/folds three ways and compares:
#   (a) from scratch          -> runs/ablate_<jobid>/scratch
#   (b) pretrained finetune    -> runs/ablate_<jobid>/finetune
#   (c) pretrained linear-probe-> runs/ablate_<jobid>/probe
# Pass the pretrained encoder.pt as $2.
#
# Usage:
#   sbatch scripts/ablation_maet.slurm <DATA_DIR> <ENCODER_PT> [SUBJECTS]
#============================================================

#SBATCH --job-name=maet_ablate
#SBATCH --partition=interruptible_gpu
#SBATCH --constraint=a100_80g
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --chdir=/users/k25033735/Kings_Final_Year_Project_Sync/path_b_pretraining
#SBATCH --output=/users/k25033735/Kings_Final_Year_Project_Sync/path_b_pretraining/logs/ablate_%j.out
#SBATCH --error=/users/k25033735/Kings_Final_Year_Project_Sync/path_b_pretraining/logs/ablate_%j.err

echo "Job ID: $SLURM_JOB_ID | Node: $SLURM_NODELIST | Started: $(date)"
nvidia-smi --query-gpu=name --format=csv,noheader

module load anaconda3/2022.10-gcc-13.2.0
module load cuda/11.8 2>/dev/null || true
source activate emotion_env
export PYTHONNOUSERSITE=1

mkdir -p logs
DATA_DIR="${1:-/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII}"
ENCODER="${2:?Pass path to pretrained encoder.pt as the 2nd argument}"
SUBJECTS="${3:-1,2,3}"
OUT="runs/ablate_$SLURM_JOB_ID"

echo "=== (a) FROM SCRATCH ==="
python train_maet.py --config configs/maet_seed_vii.yaml --data-dir "$DATA_DIR" \
    --subject "$SUBJECTS" --device cuda --seed 42 --output-dir "$OUT/scratch"

echo "=== (b) PRETRAINED -> FULL FINE-TUNE ==="
python train_maet.py --config configs/maet_seed_vii.yaml --data-dir "$DATA_DIR" \
    --subject "$SUBJECTS" --device cuda --seed 42 --output-dir "$OUT/finetune" \
    --pretrained-encoder "$ENCODER"

echo "=== (c) PRETRAINED -> FROZEN LINEAR PROBE ==="
python train_maet.py --config configs/maet_seed_vii.yaml --data-dir "$DATA_DIR" \
    --subject "$SUBJECTS" --device cuda --seed 42 --output-dir "$OUT/probe" \
    --pretrained-encoder "$ENCODER" --freeze-encoder

echo "=== SUMMARY (mean_accuracy per variant) ==="
for v in scratch finetune probe; do
    acc=$(python -c "import json;print(json.load(open('$OUT/$v/results.json'))['mean_accuracy'])" 2>/dev/null || echo "n/a")
    echo "  $v: $acc"
done
echo "Finished: $(date)"
