# Path B — Self-supervised Pretraining for MAET

Isolated working copy. **Originals in the project root are untouched** — every file here is
either a verbatim copy or new. Work and experiment here without affecting the baseline.

## What this is

The MAET baseline overfits badly (train acc → 100%, subject-1 test ~41.7% vs paper 71.28%).
The bottleneck is the tiny per-subject data regime, not model capacity. Path B attacks that
by **pretraining the MAET encoder with masked-feature reconstruction** on the pooled,
**unlabelled** windows of all 20 subjects, then **fine-tuning per subject** with the existing
validated supervised protocol.

Off-the-shelf raw-EEG foundation models don't fit this data (DE features, not raw signal) —
that route is archived in [`pretrainedmodelapproach.md`](pretrainedmodelapproach.md) (Path A).

## What changed vs the baseline

| File | Status | Change |
|---|---|---|
| `src/models/maet/maet.py` | modified | **Behavior-preserving**: extracted `forward_encoder()` seam (token-assembly + blocks + norm); `forward_features()` now calls it. `forward()` output is identical (verified). |
| `src/models/maet/pretrain.py` | **new** | `MAETPretrainer` (masked-recon head over the encoder) + `is_encoder_key` / `ENCODER_PREFIXES`. |
| `pretrain_maet.py` | **new** | Pretraining driver. Pools all subjects, global z-score, masked-MSE, saves `encoder.pt`. Reuses `train_maet.py`'s loader/scheduler. |
| `train_maet.py` | modified | Added `--pretrained-encoder` and `--freeze-encoder`; `apply_pretrained_encoder()` loads encoder weights (`strict=False`) and optionally freezes for linear-probe. Supervised protocol otherwise unchanged. |
| `configs/pretrain_seed_vii.yaml` | **new** | Pretraining hyperparameters (model/dataset blocks mirror `maet_seed_vii.yaml`). |
| `scripts/pretrain_maet.slurm` | **new** | HPC pretraining job (interruptible_gpu + a100_80g + requeue). |
| `scripts/ablation_maet.slurm` | **new** | Stage-3 go/no-go: scratch vs finetune vs linear-probe on the same subjects/seed/folds. |

## Local verification already done (CPU, throwaway venv)

- `forward()` logits **identical** before/after the `maet.py` refactor, all 3 modality paths.
- `forward_encoder` seam shapes correct; encoder weights transfer into a fresh MAET via
  `strict=False`, head left fresh; `--freeze-encoder` freezes exactly the encoder.
- Masked-reconstruction objective is learnable (synthetic loss −93.8%).

The dataset isn't mounted locally, so the data-backed run happens on HPC.

## Run order (HPC)

```bash
# Sync from project root (this subfolder rides along):
bash sync_to_hpc.sh
ssh k25033735@hpc.create.kcl.ac.uk
cd ~/Kings_Final_Year_Project_Sync/path_b_pretraining
DATA=/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII

# Stage 2 — smoke pretrain on 3 subjects, few epochs (sanity that data + loop run):
sbatch --job-name=pre_smoke --partition=interruptible_gpu --constraint=a100_80g --requeue \
       --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=01:00:00 \
       --chdir=$HOME/Kings_Final_Year_Project_Sync/path_b_pretraining \
       --output=logs/pre_smoke_%j.out --error=logs/pre_smoke_%j.err \
       --wrap="source activate emotion_env && export PYTHONNOUSERSITE=1 && \
               python pretrain_maet.py --config configs/pretrain_seed_vii.yaml \
               --data-dir $DATA --subject 1,2,3 --epochs 5 --device cuda \
               --output-dir runs/pre_smoke"

# Stage 3 — full pretrain on all 20 subjects, then ablation gate:
sbatch scripts/pretrain_maet.slurm $DATA           # note the printed encoder.pt path
sbatch scripts/ablation_maet.slurm $DATA runs/pretrain_<JOBID>/encoder.pt 1,2,3
#   -> compare mean_accuracy of scratch / finetune / probe in the job summary.
#   GO if finetune or probe beats scratch beyond noise; else report negative result.

# Stage 4 — if GO, full 20-subject eval with the pretrained encoder:
sbatch --job-name=maet_ft --partition=interruptible_gpu --constraint=a100_80g --requeue \
       --gres=gpu:1 --cpus-per-task=4 --mem=64G --time=24:00:00 \
       --chdir=$HOME/Kings_Final_Year_Project_Sync/path_b_pretraining \
       --output=logs/ft_%j.out --error=logs/ft_%j.err \
       --wrap="source activate emotion_env && export PYTHONNOUSERSITE=1 && \
               python train_maet.py --config configs/maet_seed_vii.yaml \
               --data-dir $DATA --device cuda --output-dir runs/ft_full \
               --pretrained-encoder runs/pretrain_<JOBID>/encoder.pt"
```

## Notes
- `mixffn_start_layer_index`, `depth`, `num_views`, `embed_dim` must match between the
  pretraining config and `maet_seed_vii.yaml`, or encoder state-dict keys won't align.
- Global z-score (pretrain) vs per-fold z-score (fine-tune) is an intentional minor mismatch;
  the encoder's first Linear absorbs the affine shift.
