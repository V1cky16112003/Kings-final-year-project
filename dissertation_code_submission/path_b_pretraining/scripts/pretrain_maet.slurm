#!/bin/bash -l
#============================================================
# Path B — Self-supervised MAET encoder pretraining (SEED-VII)
# Pools all subjects' UNLABELLED windows, masked-feature MAE.
# Output: runs/pretrain_<jobid>/encoder.pt
#============================================================

#SBATCH --job-name=maet_pretrain
#SBATCH --partition=interruptible_gpu
#SBATCH --constraint=a100_80g
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --chdir=/users/k25033735/Kings_Final_Year_Project_Sync/path_b_pretraining
#SBATCH --output=/users/k25033735/Kings_Final_Year_Project_Sync/path_b_pretraining/logs/pretrain_%j.out
#SBATCH --error=/users/k25033735/Kings_Final_Year_Project_Sync/path_b_pretraining/logs/pretrain_%j.err

echo "Job ID: $SLURM_JOB_ID | Node: $SLURM_NODELIST | Started: $(date)"
nvidia-smi --query-gpu=name --format=csv,noheader

module load anaconda3/2022.10-gcc-13.2.0
module load cuda/11.8 2>/dev/null || true
source activate emotion_env
export PYTHONNOUSERSITE=1

mkdir -p logs
DATA_DIR="${1:-/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII}"

# Any args after the data dir are passed straight to pretrain_maet.py
# (e.g. a smoke run: sbatch scripts/pretrain_maet.slurm $DATA --subject 1,2,3 --epochs 5)
python pretrain_maet.py \
    --config configs/pretrain_seed_vii.yaml \
    --data-dir "$DATA_DIR" \
    --device cuda \
    --output-dir "runs/pretrain_$SLURM_JOB_ID" \
    "${@:2}"

echo "Finished: $(date)"
echo "Encoder checkpoint -> runs/pretrain_$SLURM_JOB_ID/encoder.pt"
