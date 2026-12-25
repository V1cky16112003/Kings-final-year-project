#!/bin/bash -l
# ============================================================================
#  MultiPhysio-HRC leakage sweep — external validation of the SEED-VII finding
#
#  Usage:
#    sbatch scripts/multiphysio_leakage.slurm [BLOCK_SIZES] [OUTPUT_DIR] [EXTRA]
#
#  Examples:
#    sbatch scripts/multiphysio_leakage.slurm                       # full sweep
#    sbatch scripts/multiphysio_leakage.slurm "1,clip" runs/mp_smoke "--epochs 3"
#
#  Note the deliberate use of ${1-default} rather than ${1:-default}: an
#  explicitly-passed empty string must not silently become the default.
# ============================================================================
#SBATCH --job-name=mp_leak
#SBATCH --partition=interruptible_gpu
#SBATCH --constraint=a100_80g
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/mp_leak_%j.out
#SBATCH --error=logs/mp_leak_%j.err

set -euo pipefail

BLOCK_SIZES="${1-1,2,4,8,16,32,clip}"
OUTPUT_DIR="${2-runs/mp_leakage}"
EXTRA="${3-}"

DATA="/scratch/prj/inf_emotion_recognition/DataSet/Multiphysio HRC"

module load anaconda3/2022.10-gcc-13.2.0
source activate emotion_env
export PYTHONNOUSERSITE=1

mkdir -p logs "${OUTPUT_DIR}"

echo "=========================================================="
echo "Job ID       : ${SLURM_JOB_ID:-none}"
echo "Node         : $(hostname)"
echo "Block sizes  : ${BLOCK_SIZES}"
echo "Output dir   : ${OUTPUT_DIR}"
echo "Extra args   : ${EXTRA}"
echo "Started      : $(date)"
echo "=========================================================="
nvidia-smi || true

# The sweep is resumable: per-participant intermediates are written after each
# participant, so a preemption only loses the participant in flight. Resubmit
# the identical command to continue.
python experiments/multiphysio_validation/run_leakage_sweep.py \
    --config configs/multiphysio_maet.yaml \
    --data-dir "${DATA}" \
    --block-sizes "${BLOCK_SIZES}" \
    --output-dir "${OUTPUT_DIR}" \
    --device cuda \
    ${EXTRA}

echo "=========================================================="
echo "Finished     : $(date)"
echo "=========================================================="
