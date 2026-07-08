#!/bin/bash -l
#============================================================
# MAET Plan A — hyper-parameter sweep (paper §V-A grid)
#   lr {3e-5,1e-4,3e-4} x wd {1e-4,1e-2,1e-1} x dim {32,64} = 18 configs
#   model = paper_equation ; protocols = paper_like + clean
# Writes per-(config,protocol) jsons under runs/maet_hp_sweep_<JOBID>/configs/
# and sweep_summary.json (best-of-grid + val-selected) at the root.
# Resumable: a requeue after preemption skips already-completed units.
#============================================================

#SBATCH --job-name=maet_hp_sweep
#SBATCH --partition=interruptible_gpu
#SBATCH --constraint=a100_80g
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --chdir=/users/k25033735/Kings_Final_Year_Project_Sync
#SBATCH --output=/users/k25033735/Kings_Final_Year_Project_Sync/logs/maet_hp_sweep_%j.out
#SBATCH --error=/users/k25033735/Kings_Final_Year_Project_Sync/logs/maet_hp_sweep_%j.err

echo "Job ID:  $SLURM_JOB_ID"
echo "Node:    $SLURM_NODELIST"
echo "GPU:     $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Started: $(date)"

module load anaconda3/2022.10-gcc-13.2.0
module load cuda/11.8 2>/dev/null || true
source activate emotion_env
export PYTHONNOUSERSITE=1

# Args:
#   $1 = SEED-VII data dir   (default: scratch path)
#   $2 = subjects            (default: all 20; pass "1,2,3" for the first look)
#   $3 = epochs override     (optional)
#   $4 = extra flags         (optional; e.g. "--max-configs 2" or "--protocols paper_like")
DATA_DIR="${1:-/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII}"
SUBJECTS="${2:-}"
EPOCHS="${3:-}"
EXTRA="${4:-}"

# Stable output dir so a requeued job resumes into the SAME folder.
# Override by exporting SWEEP_OUT before sbatch; else keyed to the job id.
OUT_DIR="${SWEEP_OUT:-runs/maet_hp_sweep_$SLURM_JOB_ID}"
mkdir -p logs "$OUT_DIR"

SUBJ_ARG=""
if [ -n "$SUBJECTS" ]; then
    SUBJ_ARG="--subject $SUBJECTS"
fi
EPOCH_ARG=""
if [ -n "$EPOCHS" ]; then
    EPOCH_ARG="--epochs $EPOCHS"
fi

echo "Data:     $DATA_DIR"
echo "Subjects: ${SUBJECTS:-ALL}"
echo "Output:   $OUT_DIR"
echo "Extra:    $EXTRA"

python experiments/maet_repro_ablation/run_hp_sweep.py \
    --config configs/maet_seed_vii.yaml \
    --data-dir "$DATA_DIR" \
    --device cuda \
    --output-dir "$OUT_DIR" \
    $SUBJ_ARG $EPOCH_ARG $EXTRA

echo "Finished: $(date)"
