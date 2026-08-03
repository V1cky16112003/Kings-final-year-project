#!/bin/bash -l
#SBATCH --job-name=ia_maet
#SBATCH --partition=interruptible_gpu
#SBATCH --constraint=a100_80g
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/ia_maet_%j.out
#SBATCH --error=logs/ia_maet_%j.err
#SBATCH --chdir=/users/k25033735/Kings_Final_Year_Project_Sync
set -e
module load anaconda3/2022.10-gcc-13.2.0
module load cuda/11.8 2>/dev/null || true
source activate emotion_env
export PYTHONNOUSERSITE=1
DATA=${1:?data dir}; VARIANT=${2:?variant}; SUBJ=${3-}
SEEDS=${4:-42,1,2}
ARGS="--config configs/ia_maet.yaml --data-dir $DATA --variant $VARIANT --seeds $SEEDS --device cuda --output-dir runs/ia_maet"
[ -n "$SUBJ" ] && ARGS="$ARGS --subject $SUBJ"
python experiments/ia_maet/run_dual_protocol.py $ARGS
