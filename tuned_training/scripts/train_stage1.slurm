#!/bin/bash -l
#============================================================
# Stage 1 — paper-faithful MAET, all 20 subjects (48h)
# Saves per-fold checkpoints for Stage 2 prompt-tuning.
# Run this before stage2_eeg.slurm / stage2_eye.slurm.
#============================================================
#SBATCH --job-name=maet_stage1
#SBATCH --partition=nmes_gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --chdir=/users/k25033735/Kings_Final_Year_Project_Sync
#SBATCH --output=/users/k25033735/Kings_Final_Year_Project_Sync/logs/maet_stage1_%j.out
#SBATCH --error=/users/k25033735/Kings_Final_Year_Project_Sync/logs/maet_stage1_%j.err

echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Started: $(date)"

export PYTHONNOUSERSITE=1
PYTHON=~/.conda/envs/emotion_env/bin/python
DATA="${1:-/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII}"
OUTDIR="runs/stage1_$SLURM_JOB_ID"

cd tuned_training

# --save-checkpoints writes subj{id}_fold{n}.pt for every subject/fold.
# --no-val trains on all train clips (paper §V-B protocol).
$PYTHON train_maet.py \
    --config configs/maet_seed_vii.yaml \
    --data-dir "$DATA" \
    --modality both \
    --no-val \
    --save-checkpoints \
    --device cuda \
    --output-dir "$OUTDIR"

echo "Finished: $(date)"
echo "Stage 1 results : tuned_training/$OUTDIR/results.json"
echo "Checkpoints saved: tuned_training/$OUTDIR/checkpoints/"
echo ""
echo "Next — submit Stage 2 jobs:"
echo "  sbatch tuned_training/scripts/stage2_eeg.slurm $DATA $OUTDIR"
echo "  sbatch tuned_training/scripts/stage2_eye.slurm $DATA $OUTDIR"
