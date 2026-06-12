#!/bin/bash -l
#============================================================
# Stage 2 — EEG-only prompt-tuning from Stage 1 checkpoint
# Paper §IV-A4: freeze backbone, tune prompts + head_eeg only.
# Usage: sbatch stage2_eeg.slurm [DATA_DIR] [STAGE1_OUTDIR]
#   e.g. sbatch stage2_eeg.slurm /scratch/.../SEED-VII runs/stage1_12345
#============================================================
#SBATCH --job-name=maet_stage2_eeg
#SBATCH --partition=nmes_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --chdir=/users/k25033735/Kings_Final_Year_Project_Sync
#SBATCH --output=/users/k25033735/Kings_Final_Year_Project_Sync/logs/maet_stage2_eeg_%j.out
#SBATCH --error=/users/k25033735/Kings_Final_Year_Project_Sync/logs/maet_stage2_eeg_%j.err

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Started: $(date)"

export PYTHONNOUSERSITE=1
PYTHON=~/.conda/envs/emotion_env/bin/python
DATA="${1:-/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII}"
STAGE1_DIR="${2:?ERROR: pass Stage 1 output dir as \$2, e.g. runs/stage1_12345}"

cd tuned_training

$PYTHON train_maet.py \
    --config configs/maet_seed_vii.yaml \
    --data-dir "$DATA" \
    --modality eeg \
    --no-val \
    --prompt-tune-from "$STAGE1_DIR" \
    --device cuda \
    --output-dir "runs/stage2_eeg_$SLURM_JOB_ID"

echo "Finished: $(date)"
echo "EEG Stage 2 results: tuned_training/runs/stage2_eeg_$SLURM_JOB_ID/results.json"
echo "Paper target (EEG-only subject-dependent): 58.11%"
