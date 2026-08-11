#!/bin/bash -l
#SBATCH --job-name=ssl_ft_smoke
#SBATCH --partition=interruptible_gpu
#SBATCH --constraint=a100_80g
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --chdir=/users/k25033735/Kings_Final_Year_Project_Sync/path_b_pretraining
#SBATCH --output=/users/k25033735/Kings_Final_Year_Project_Sync/path_b_pretraining/logs/smoke_ft_%j.out
#SBATCH --error=/users/k25033735/Kings_Final_Year_Project_Sync/path_b_pretraining/logs/smoke_ft_%j.err

echo "Job ID: $SLURM_JOB_ID"
module load anaconda3/2022.10-gcc-13.2.0
module load cuda/11.8 2>/dev/null || true
source activate emotion_env
export PYTHONNOUSERSITE=1

python train_maet.py --config configs/maet_seed_vii.yaml --data-dir /scratch/prj/inf_emotion_recognition/DataSet/SEED-VII --subject 1 --device cuda --seed 42 --output-dir runs/smoke_ft --epochs 5 --protocol paper_like --pretrained-encoder runs/pretrain_35533234/encoder.pt
