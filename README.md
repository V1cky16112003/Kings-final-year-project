# 🧠 Multimodal Emotion Recognition — King's Final Year Project

> **Author:** Vignesh Ram Sivakumar (K25033735)  
> **Institution:** King's College London  
> **Supervisor:** Helen Yannakoudakis  
> **Academic Year:** 2025–2026

---

## 📌 Project Overview

This project develops a **multimodal emotion recognition system** using EEG and eye movement signals. The work follows a two-phase approach:

1. **Phase 1 — Baseline Replication:** Exactly replicate the **MAET (Multimodal Adaptive Emotion Transformer)** from the SEED-VII paper (Jiang et al., IEEE TAFFC 2025) to achieve the reported **85.39% accuracy** on subject-dependent 4-fold cross-validation.

2. **Phase 2 — Novel Improvement:** Extend the baseline with **DAMS-GCT (Dynamic Adaptive Multi-Scale Graph Convolutional Transformer)**, a novel architecture incorporating:
   - Graph Convolutional Networks for EEG spatial channel relationships
   - Uncertainty quantification (Monte Carlo Dropout)
   - Cross-modal attention fusion with modality dropout

---

## 📂 Repository Structure

```
Kings-final-year-project/
│
├── src/
│   └── models/
│       ├── maet/                         ← MAET exact replication
│       │   ├── __init__.py
│       │   ├── maet.py                   ← Main model class
│       │   ├── transformer_blocks.py     ← Block, Attention, Mlp
│       │   └── multi_view_embedding.py   ← MultiViewEmbedding
│       ├── dams_gct.py                   ← Phase 2 novel architecture
│       ├── fusion.py                     ← Fusion modules
│       └── uncertainty.py               ← MC-Dropout uncertainty heads
│
├── configs/
│   ├── maet_seed_vii.yaml               ← MAET paper-exact hyperparameters
│   ├── hpc_seed_vii.yaml                ← HPC-specific config
│   └── hpc_multiphysio_hrc.yaml         ← Multiphysio HRC config
│
├── scripts/
│   ├── train_maet.slurm                 ← SLURM job for MAET (KCL Rosalind)
│   ├── train_seed_vii.slurm             ← SLURM job for SEED-VII
│   └── run_rosalind.sh                  ← General HPC run script
│
├── train_maet.py                        ← MAET training script (4-fold CV)
├── train.py                             ← General training script
├── evaluate.py                          ← Evaluation + confusion matrix
├── sync_to_hpc.sh                       ← Sync code to KCL HPC
├── setup_hpc_env.sh                     ← HPC environment setup
├── requirements.txt                     ← Python dependencies
├── MAET model.py                        ← Official MAET reference code (GitHub)
└── .gitignore
```

---

## 📦 Datasets

### 1. SEED-VII *(Primary — In Use)*

| Property | Details |
|---|---|
| **Paper** | "SEED-VII: A Multimodal Dataset of Six Basic Emotions with Continuous Labels" |
| **Subjects** | 20 subjects |
| **Sessions** | 4 sessions per subject |
| **Stimuli** | 80 video clips (20 per session) |
| **Emotions** | 7 classes: Happy, Sad, Fear, Disgust, Surprise, Anger, Neutral |
| **EEG** | 62 channels, 5 frequency bands → **310-dim DE features** per window |
| **Eye** | **33-dim** eye movement features per window |
| **Windows** | ~3,487 temporal windows per subject |
| **Local path** | `/Volumes/inf_emotion_recognition/DataSet/SEED-VII` |
| **HPC path** | `/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII` |

**Key files:**
```
SEED-VII/
├── EEG_features/         ← .mat files, keys: de_LDS_1 ... de_LDS_80, shape (T, 5, 62)
├── EYE_features/         ← .mat files, keys: '1' ... '80', shape (T, 33)
├── save_info/            ← *_save_info.csv: emotion label + intensity score per trial
├── emotion_label_and_stimuli_order.xlsx  ← Global video-to-emotion mapping
└── src/                  ← Feature extraction scripts
```

---

### 2. Multiphysio HRC *(Planned — Phase 2)*

| Property | Details |
|---|---|
| **Source** | Zenodo — https://zenodo.org/records/18668043 |
| **Context** | Human-Robot Collaboration physiological recordings |
| **Modalities** | EEG, ECG, EMG, GSR, and other physiological signals |
| **Labels** | Arousal/valence states during HRC tasks |
| **HPC path** | Available on HPC |

---

### 3. PhyMER *(Explored — Future)*

| Property | Details |
|---|---|
| **Full name** | Physiological Dataset for Multimodal Emotion Recognition with Personality as Context |
| **Modalities** | EEG (Emotiv Epoch X), EDA, BVP, HR, Skin Temperature (Empatica E4) |
| **Labels** | Arousal + Valence (1–9) + 7 basic emotions + Big-5 Personality Traits |
| **Local path** | `/Users/v1cky1611/Documents/project kings/Main datasets/PhyMER` |

---

## 🏗️ Model Architecture — MAET

**Reference:** Jiang et al., "SEED-VII: A Multimodal Dataset of Six Basic Emotions with Continuous Labels for Emotion Recognition", IEEE TAFFC 2025  
**Official code:** https://github.com/935963004/MAET

```
EEG (310-dim)  ──→ MultiViewEmbedding (v=5) ──→ [CLS_eeg | e_1 ... e_5]  ──┐
                                                                               ├──→ Adaptive Transformer × 2 (La=2)
Eye  (33-dim)  ──→ MultiViewEmbedding (v=5) ──→ [CLS_eye | e_1 ... e_5]  ──┘         │
                                                                               Mixture Transformer × 1 (Lm=1)
                                                                                        │
                                                                               Attention Fusion (CLS tokens)
                                                                                        │
                                                                         Linear Classifier → 7 classes
```

### Key Hyperparameters (from paper)

| Parameter | Value |
|---|---|
| Embedding dim (`d_e`) | 64 |
| Multi-view tokens (`v`) | 5 |
| Attention heads (`h`) | 4 |
| Adaptive blocks (`La`) | 2 |
| Mixture blocks (`Lm`) | 1 |
| Total depth | 3 |
| MLP ratio | 4.0 |
| Optimiser | AdamW |
| Learning rate | 1e-4 |
| Batch size | 64 |
| Epochs | 200 |
| Scheduler | Cosine with 10-epoch warmup |

### Architecture Details

- **MultiViewEmbedding:** Shared linear projection + view-specific sigmoid gates (output_dim × heads), followed by BatchNorm1d
- **Adaptive Block:** Separate EEG-FFN and Eye-FFN experts selected by modality; layer scale (γ=0.1); DropPath; BEiT-style separate q/v bias in attention
- **Mixture Block:** Shared Mix-FFN applied to all tokens jointly (cross-modal interaction)
- **Fusion:** Attention-weighted sum of EEG and Eye CLS tokens via a learned projection vector
- **Classifiers:** Three separate linear heads — EEG-only, Eye-only, and Multimodal

---

## 🏋️ Training Protocol

### Evaluation Strategy
**Subject-dependent 4-fold cross-validation** (leave-one-session-out):

```
Fold 1:  Train = [Session 1, 2, 3]  |  Test = [Session 0]
Fold 2:  Train = [Session 0, 2, 3]  |  Test = [Session 1]
Fold 3:  Train = [Session 0, 1, 3]  |  Test = [Session 2]
Fold 4:  Train = [Session 0, 1, 2]  |  Test = [Session 3]
```

Final accuracy = mean across 4 folds, repeated for all 20 subjects.

### Data Preprocessing
- Z-score normalisation per subject (mean and std computed on training sessions only)
- Labels extracted from `save_info/*_save_info.csv` — emotion parsed from video file path

---

## 🖥️ HPC Setup — KCL Rosalind

| Property | Details |
|---|---|
| **Cluster** | KCL CREATE (Rosalind) |
| **Login** | `ssh k25033735@hpc.create.kcl.ac.uk` |
| **GPU** | NVIDIA A100-SXM4-40GB |
| **Partition** | `nmes_gpu` |
| **Environment** | `emotion_env` (conda, at `~/.conda/envs/emotion_env`) |
| **Project dir** | `~/Kings_Final_Year_Project_Sync/` |
| **MFA** | Required weekly at https://portal.er.kcl.ac.uk/mfa/ |

### Useful Commands

```bash
# Sync code from Mac to HPC
bash sync_to_hpc.sh

# Submit MAET training job
sbatch scripts/train_maet.slurm /scratch/prj/inf_emotion_recognition/DataSet/SEED-VII

# Monitor job
squeue -u $USER
tail -f logs/maet_<JOB_ID>.err

# Cancel job
scancel <JOB_ID>

# Load conda on HPC
module load anaconda3/2022.10-gcc-13.2.0
source activate emotion_env
```

### Storage Paths on HPC

| Path | Purpose | Quota |
|---|---|---|
| `/users/k25033735/` | Home directory (backed up) | 50 GB |
| `/scratch/users/k25033735/` | Fast scratch storage | 200 GB |
| `/scratch/prj/inf_emotion_recognition/` | Project scratch (fast) | 1000 GB |
| `/rds/prj/inf_emotion_recognition/` | Project RDS (backed up) | 2199 GB |

---

## 📊 Current Results (Phase 1)

**Run:** Job 32924775 on A100-SXM4-40GB | **Date:** 27 March 2026

| Subject | Mean Acc | Subject | Mean Acc |
|---|---|---|---|
| 1 | 35.1% | 11 | 27.1% |
| 2 | 31.8% | 12 | 59.1% |
| 3 | 25.8% | 13 | 39.2% |
| 4 | 47.8% | 14 | **60.9%** |
| 5 | 47.2% | 15 | 42.6% |
| 6 | 38.6% | 16 | 38.6% |
| 7 | 51.6% | 17 | 30.2% |
| 8 | 37.1% | 18 | 34.2% |
| 9 | 37.2% | 19 | 40.4% |
| 10 | 41.3% | 20 | 31.7% |

### **Overall: 39.3% ± 9.4% (Target: 85.39%)**

---

## 🔍 Gap Analysis

The architecture is correctly implemented. The accuracy gap is due to **training protocol bugs**:

| Issue | Description | Fix |
|---|---|---|
| **Data Leakage** | Z-score computed across all 4 sessions before fold split | Compute per-fold on training sessions only |
| **Test as Validation** | Test session used for early stopping signal every epoch | Remove early stopping; train full 200 epochs |
| **Overfitting** | Train acc = 100% by epoch 10; val acc stagnates | Add `label_smoothing=0.1`, mild `drop_rate=0.1` |

### Evidence

```
Epoch  0 | Train: loss=1.91, acc=0.22 | Val: acc=0.09
Epoch 10 | Train: loss=0.52, acc=1.00 | Val: acc=0.09  ← memorised in 10 epochs
Epoch 30 | Train: loss=0.01, acc=1.00 | Val: acc=0.19
```

---

## 🔜 Next Steps

### Phase 1 — Fix Baseline
- [ ] Fix Z-score normalisation to be computed per-fold (train sessions only)
- [ ] Remove early stopping; train full 200 epochs as per paper
- [ ] Re-run and verify ~85% accuracy target

### Phase 2 — DAMS-GCT Novel Architecture
- [ ] Implement GCN spatial encoder for EEG channel relationships
- [ ] Add MC-Dropout uncertainty quantification
- [ ] Cross-modal attention fusion with modality dropout
- [ ] Comparative evaluation: MAET vs DAMS-GCT on SEED-VII
- [ ] Validate on Multiphysio HRC dataset

---

## 🔗 References

1. Jiang, W. et al. "SEED-VII: A Multimodal Dataset of Six Basic Emotions with Continuous Labels for Emotion Recognition." *IEEE Transactions on Affective Computing*, 2025.
2. Official MAET code: https://github.com/935963004/MAET
3. SEED-VII dataset: Available through KCL shared RDS storage
4. Multiphysio HRC dataset: https://zenodo.org/records/18668043

---

## 📁 Saved Models

| Location | Path | Description |
|---|---|---|
| HPC Scratch | `/scratch/prj/inf_emotion_recognition/models/SEED_VII_paper_replication/` | Fast access, not backed up |
| HPC RDS | `/rds/prj/inf_emotion_recognition/models/SEED_VII_paper_replication/` | Permanently backed up |

Structure: `subject_<N>/fold_<K>/best.pt` for each of the 20 subjects × 4 folds.

---

*Last updated: April 2026*
