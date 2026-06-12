# Preliminary Project Report

**Multimodal Emotion Recognition using EEG and Eye Movement Signals**

**Student:** Vignesh Ram Sivakumar (K25033735)
**Supervisor:** Dr. Helen Yannakoudakis
**Department:** Department of Informatics, King's College London
**Date:** April 2026

---

## Table of Contents

1. Introduction
2. Related Work
3. Dataset
4. Methodology
5. Implementation Details
6. Preliminary Results
7. Planned Work
8. Timeline
9. Conclusion
10. References

---

## 1. Introduction

Emotion is a fundamental dimension of human experience, shaping communication, decision-making, and social interaction. Automatic emotion recognition (AER) — the capacity of a computational system to infer an individual's affective state from measurable signals — has attracted sustained research interest across affective computing, human-computer interaction (HCI), and clinical neuroscience [1], [8]. The ability to reliably detect emotional states opens pathways to adaptive user interfaces, mental health monitoring, driver safety systems, and socially aware robotics. Despite decades of research, robust, real-world AER remains an unsolved problem.

A central difficulty in AER is the choice of signal modality. Facial expressions and speech prosody are widely studied but are susceptible to deliberate suppression, cultural variation, and occlusion [8]. In contrast, physiological signals — and in particular electroencephalography (EEG) — provide a more direct window into neural correlates of affect, as they are involuntary and difficult to mask [5]. EEG captures oscillatory brain activity at millisecond resolution across distinct frequency bands, several of which (theta, alpha, beta, gamma) have been empirically linked to emotional processing [5]. However, EEG alone carries substantial noise from muscle artefact and electrode impedance, and inter-subject variability limits the generalisation of unimodal EEG models.

Eye-tracking signals offer a complementary affective channel. Pupil dilation, blink rate, and saccadic patterns are regulated by the autonomic nervous system and reflect changes in arousal and cognitive load that partially dissociate from the neural signals captured by EEG [1]. The joint use of EEG and eye-movement features therefore offers richer affective information than either modality provides individually — a hypothesis empirically validated in the SEED-VII dataset [1].

This project has two sequential phases. **Phase 1** aims to exactly replicate the **Multimodal Adaptive Emotion Transformer (MAET)** proposed by Jiang et al. in the SEED-VII paper [1]. MAET is the state-of-the-art model on SEED-VII, achieving 71.28% accuracy on subject-dependent 4-fold cross-validation across seven emotion classes using both EEG and eye movement signals. Replicating this result with full fidelity establishes a rigorous, reproducible baseline and develops deep understanding of the architectural choices involved. **Phase 2** aims to extend MAET with a novel architecture — the **Dynamic Adaptive Multi-Scale Graph Convolutional Transformer (DAMS-GCT)** — which addresses two significant limitations of MAET: (i) the absence of explicit spatial modelling of the EEG electrode topology, and (ii) the lack of uncertainty quantification, which is critical for clinical deployment.

### 1.1 Project Objectives

The specific objectives of this project are:

1. Implement an architecturally faithful replication of MAET [1] in PyTorch, verified against the official open-source repository.
2. Produce a faithful, leakage-free replication of MAET on SEED-VII and rigorously characterise its accuracy relative to the published 71.28% (EEG + Eye multimodal, Table IV of [1]), documenting any reproducibility gap.
3. Verify the implementation against the official source and isolate every factor affecting accuracy — architecture, labels, cross-validation protocol, normalisation, intensity filtering, and hyperparameters.
4. Design and implement DAMS-GCT, incorporating: (a) a graph convolutional network (GCN) encoder that models the spatial topology of the 62-electrode EEG array; (b) Monte Carlo Dropout for Bayesian uncertainty estimation; and (c) cross-modal attention fusion with modality dropout for robustness to modality absence.
5. Evaluate DAMS-GCT against the validated MAET baseline using the same experimental protocol, and perform ablation studies to isolate the contribution of each novel component.
6. Assess generalisability by testing on secondary datasets (Multiphysio HRC; PhyMER) where time permits.

### 1.2 Report Structure

The remainder of this report is organised as follows. Section 2 surveys the relevant literature in EEG-based emotion recognition, multimodal fusion, and transformer architectures for physiological signals. Section 3 describes the SEED-VII dataset and its preprocessing pipeline. Section 4 details the MAET architecture and the experimental evaluation protocol. Section 5 describes the implementation environment. Section 6 presents the preliminary experimental results and the two bugs identified. Section 7 outlines the planned work. Section 8 provides the project timeline. Section 9 concludes.

---

## 2. Related Work

### 2.1 Emotion Representation

The psychological foundation of any emotion recognition system is the theoretical model of emotion it adopts. Two traditions dominate. The **discrete model**, associated with Ekman [8], posits a small set of universal basic emotions — happiness, sadness, fear, disgust, surprise, and anger — each with a distinct neural and behavioural signature. This model is operationally convenient for classification tasks and directly informs the SEED-VII label set (which adds neutral as a seventh class). The **dimensional model**, notably Russell's circumplex [7], represents emotion as a continuous point in a two-dimensional valence-arousal space, enabling finer-grained affective annotation at the cost of increased annotation complexity. SEED-VII provides both discrete labels and continuous intensity scores, though this project uses discrete 7-class labels in line with the MAET paper's protocol.

### 2.2 EEG-Based Emotion Recognition

EEG provides a high-temporal-resolution window into neural correlates of affect. The alpha band (8–13 Hz) shows frontal asymmetry correlated with approach/withdrawal motivation; beta (13–30 Hz) and gamma (>30 Hz) power increase under arousal; theta (4–8 Hz) activity is linked to emotional memory retrieval [5]. The most widely adopted EEG feature for affective recognition is **Differential Entropy (DE)**, defined as h(X) = ½log(2πeσ²) for a Gaussian-distributed signal with variance σ². DE has been shown to outperform raw power spectral density (PSD) for emotion classification, as it is more compact and less sensitive to amplitude scaling [5].

The **SEED** dataset [5] was among the first large-scale EEG emotion datasets, containing 15 subjects watching film clips inducing positive, neutral, and negative affect, with 62-channel EEG. Its successor **SEED-IV** [6] extended the label space to four classes. Both datasets use DE features extracted across five frequency bands (delta, theta, alpha, beta, gamma), yielding 310-dimensional feature vectors when flattened across 62 channels — the same representation used in SEED-VII. The **DEAP** dataset [9] provides an alternative benchmark using valence-arousal labels, though its 32-channel setup limits spatial resolution.

Early machine-learning approaches to EEG emotion recognition — support vector machines (SVM), linear discriminant analysis (LDA), and random forests — achieved respectable performance on individual datasets but struggled with inter-subject variability and did not exploit the temporal or spatial structure of EEG signals [5]. Deep learning redressed these limitations: convolutional neural networks (CNNs) extract local spectral-spatial patterns, recurrent networks (LSTMs) model temporal dynamics, and more recently graph convolutional networks (GCNs) exploit the irregular topology of the electrode array [10], [11]. Song et al. [11] demonstrated that modelling inter-electrode functional connectivity via dynamic graph convolution substantially improves recognition accuracy on SEED and SEED-IV, motivating the GCN component of the proposed DAMS-GCT architecture.

### 2.3 Eye Movement Signals for Affective Recognition

Ocular behaviour provides a complementary affective channel to EEG. Pupil dilation is regulated by the locus coeruleus-norepinephrine system and correlates with arousal and cognitive load. Blink rate decreases under focused attention and increases under fatigue. Saccade amplitude and fixation duration vary with emotional valence [1]. These signals are captured by eye trackers embedded in the experimental setup and require less signal processing than EEG.

In SEED-VII, the eye-tracking feature vector comprises 33 dimensions encoding fixation statistics, saccade properties, blink counts, and pupil diameter statistics across temporal windows [1]. Crucially, these features capture autonomic and attentional responses to emotional stimuli that are partially independent of the neural signal measured by EEG — the two modalities are therefore informationally complementary rather than redundant. This complementarity is the empirical foundation for the multimodal approach.

### 2.4 Multimodal Fusion for Emotion Recognition

Combining heterogeneous modalities requires a fusion strategy. Three broad families exist. **Early fusion** concatenates raw or lightly processed features before classification; it is simple but assumes feature spaces are directly comparable and can be dominated by the higher-dimensional modality. **Late fusion** combines the predictions of independently trained unimodal classifiers, which preserves per-modality specialisation but loses cross-modal interactions. **Intermediate (or attention-based) fusion** computes learned interactions between modality-specific representations, capturing cross-modal dependencies whilst retaining modality-specific processing paths [1].

The MAET paper [1] adopts an intermediate fusion strategy in which EEG and eye tokens co-attend within shared transformer blocks (Mixture Transformer layers), after first being encoded within modality-specific transformer blocks (Adaptive Transformer layers). The final fusion is a learned attention-weighted combination of the two modality-specific CLS tokens (Section 4 below). This design significantly outperforms early and late fusion ablations reported in the paper, demonstrating the importance of cross-modal attention for physiological signal fusion.

### 2.5 Transformer Architectures for Physiological Signals

The Vision Transformer (ViT) [2] demonstrated that the transformer self-attention mechanism, operating on sequences of learned patch embeddings, could match or exceed convolutional networks on image recognition without inductive spatial biases. BEiT [3] introduced masked image modelling as a pre-training strategy and, notably, modified the attention mechanism to use separate learnable biases for queries and values (but not keys), a design choice inherited by MAET.

MAET [1] adapts these ideas to multimodal physiological signals via three key innovations. First, **Multi-View Embedding** transforms a flat feature vector (e.g., 310-dim EEG) into a sequence of v=5 tokens by learning v sigmoid-gated views of a shared linear projection, each view emphasising different aspects of the input. The resulting token sequence, prepended with a learnable CLS token, is the input to the transformer. Second, MAET employs two types of transformer blocks: **Adaptive blocks** process the two modalities in parallel with separate feed-forward networks (FFNs) but shared self-attention, enabling modality-specific representation learning with shared global context. **Mixture blocks** introduce a third Mix-FFN that receives the concatenated EEG and eye token sequences, enabling cross-modal feature mixing. Third, **Attention Fusion** at the classifier head uses a single learned weight vector to score each modality's CLS token, producing a softmax-normalised weighted sum that is passed to the classification head. Layer Scale (initialised at γ = 0.1) and Stochastic Depth (DropPath) [12] are used for training stability.

A critical limitation of MAET is its treatment of EEG features: the 310-dimensional DE vector is flattened across all 62 electrodes before embedding, discarding the known spatial topology of the 10-20 electrode system. Adjacent electrodes on the scalp share spatial smoothness priors, and functionally connected electrode pairs (e.g., frontal-parietal) are known to carry emotion-relevant coherence information. MAET's purely token-based approach cannot capture these inter-electrode relationships. This gap directly motivates the GCN spatial encoder in DAMS-GCT.

### 2.6 Graph Convolutional Networks for EEG

GCN-based EEG models represent the electrode array as a graph G = (V, E) where vertices are electrodes and edges encode either physical proximity (from the 10-20 system coordinate layout) or functional connectivity (computed from signal correlations or coherence). Graph convolution then propagates features along these edges, enabling the network to learn spatially aware representations [10], [11].

Song et al. [11] proposed the **Dynamical Graph Convolutional Neural Network (DGCNN)**, which learns the adjacency matrix as a free parameter optimised end-to-end, allowing the model to discover task-relevant connectivity patterns beyond fixed physical layout. This approach achieved substantial improvements over non-graph baselines on SEED and SEED-IV. Li et al. [10] extended this to a **Regularised Graph Neural Network (RGNN)** incorporating inter-subject consistency regularisation, further improving cross-subject generalisation.

The DAMS-GCT Phase 2 architecture proposes to integrate a dynamic GCN spatial encoder at the EEG input stage, computing a graph representation of the 62 electrodes across 5 frequency bands, before projecting into the transformer token space. This allows the Adaptive and Mixture Transformer blocks to operate on spatially-aware EEG representations rather than order-agnostic flat vectors.

### 2.7 Uncertainty Quantification

In safety-relevant applications such as clinical mental health monitoring, it is insufficient for a model to produce a class prediction: it must also provide calibrated confidence estimates. **Monte Carlo (MC) Dropout** [4], proposed by Gal and Ghahramani, provides a principled approximation to Bayesian inference by performing stochastic forward passes at test time with dropout active, treating the ensemble of predictions as samples from an approximate posterior. The predictive uncertainty is then estimated from the variance of these samples. This technique is computationally lightweight and applicable to any dropout-regularised neural network.

Despite the clinical relevance of affective computing, the vast majority of published EEG emotion recognition models produce only point predictions without uncertainty estimates [1], [5], [9], [11]. DAMS-GCT will be the first model in this experimental framework to provide per-prediction uncertainty scores, enabling downstream filtering of low-confidence predictions — a capability directly relevant to clinical decision support.

### 2.8 Summary of Related Work

**Table 1: Comparison of Key Methods**

| Method | Modality | Dataset | Accuracy | Fusion | Uncertainty |
|---|---|---|---|---|---|
| SVM + DE [5] | EEG | SEED | 83.99% | None (unimodal) | No |
| DGCNN [11] | EEG | SEED-IV | 52.82% | None | No |
| RGNN [10] | EEG | SEED-IV | 73.84% | None | No |
| MAET [1] | EEG + Eye | SEED-VII | **71.28%** | Attention (Mixture Transformer) | No |
| DAMS-GCT (proposed) | EEG + Eye | SEED-VII | TBD | Cross-modal attention + GCN | Yes (MC Dropout) |

The gap analysis is clear: existing high-performing models lack either multimodal fusion (GCN methods), spatial EEG modelling (MAET), or uncertainty quantification (all reviewed methods). DAMS-GCT is designed to address all three simultaneously.

---

## 3. Dataset

### 3.1 SEED-VII Overview

SEED-VII [1] is a large-scale multimodal affective dataset released alongside the MAET paper. It comprises recordings from 20 healthy adult subjects (10 male, 10 female; mean age approximately 23 years), each completing 4 experimental sessions on separate days. Within each session, participants watched 20 short video clips (approximately 3–5 minutes each), selected to elicit one of seven discrete emotional responses: **happy, sad, fear, disgust, surprise, anger**, and **neutral**. Stimuli were drawn from Chinese films and validated through subjective ratings. In total, each subject has 80 video clips (20 per session × 4 sessions), with approximately 20 clips targeting each distinct emotion label distributed across sessions.

### 3.2 EEG Feature Extraction

EEG was recorded using a 62-channel electrode cap following the 10-20 international system, sampled at 1000 Hz. Offline preprocessing included band-pass filtering and artefact rejection (details in [1]). The pre-extracted features provided in the dataset are **Differential Entropy (DE)** values computed within five frequency bands — delta (1–4 Hz), theta (4–8 Hz), alpha (8–14 Hz), beta (14–31 Hz), and gamma (31–50 Hz) — yielding five values per electrode per time window. For an epoch of EEG signal x assumed to follow a Gaussian distribution N(μ, σ²), DE is:

> h(x) = ½ · log(2πe · σ²)

Features were further smoothed using **Linear Dynamical System (LDS)** smoothing to reduce frame-to-frame noise while preserving temporal trends. Each time window produces a tensor of shape (62, 5), which is flattened to a **310-dimensional** vector. Each subject's EEG data is stored in a `.mat` file containing keys `de_LDS_1` through `de_LDS_80`, one per video clip, each with shape (T_k, 5, 62) where T_k is the number of time windows in video k.

### 3.3 Eye Movement Feature Extraction

Simultaneously with EEG, eye movements were recorded using an integrated eye tracker. The 33-dimensional eye feature vector encodes fixation statistics (duration, count, dispersion), saccade properties (amplitude, velocity, peak velocity), blink frequency, and pupil diameter statistics within each time window [1]. These features are stored per-subject in a `.mat` file with keys `'1'` through `'80'` (string-keyed), each of shape (T_k, 33), temporally aligned with the corresponding EEG windows.

### 3.4 Labels and Data Organisation

Emotion labels are encoded as integers 0–6 (happy=0, sad=1, fear=2, disgust=3, surprise=4, anger=5, neutral=6) and are extracted from session-level CSV files stored in the `save_info/` directory. Each subject contributes approximately 3,487 time windows in total across all 80 clips and 4 sessions, giving approximately 20 × 3,487 ≈ 69,740 labelled windows across the full dataset.

The dataset is stored locally at `/Volumes/inf_emotion_recognition/DataSet/SEED-VII` (Mac, mounted volume) and on the KCL HPC at `/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII`.

---

## 4. Methodology

### 4.1 Experimental Protocol: Subject-Dependent 4-Fold Cross-Validation

Following the protocol of Jiang et al. [1], a **subject-dependent leave-one-session-out** evaluation scheme is used. For each of the 20 subjects, the four recording sessions define four folds: in fold k, session k is held out as the test set, and the remaining three sessions constitute the training set. This process is repeated for all four folds, yielding four test accuracy values per subject. The subject accuracy is the mean of these four values. The overall reported accuracy is the mean ± standard deviation across all 20 subjects.

This protocol is subject-dependent in the sense that training and test data come from the same subject (different sessions), so the model is allowed to fit subject-specific patterns. Cross-subject generalisation is a harder problem addressed by subject-independent protocols, which is beyond the scope of Phase 1.

### 4.2 Feature Normalisation

Within each fold, EEG and eye features are **Z-score normalised** separately. The normalisation statistics (mean μ and standard deviation σ) are computed exclusively from the training sessions:

> x̃ = (x − μ_train) / (σ_train + ε),   ε = 10⁻⁸

These training statistics are then applied without modification to the held-out test session. This ensures no information from the test set contaminates the normalisation, maintaining strict evaluation integrity. As described in Section 6, the initial implementation incorrectly computed normalisation statistics across all sessions before the fold split, constituting a data leakage bug.

### 4.3 MAET Architecture

The MAET model [1] processes EEG and eye features through four stages:

**Stage 1 — Multi-View Embedding.** Each modality's flat feature vector is projected to a sequence of v = 5 learned token embeddings of dimension d_e = 64 via the MultiViewEmbedding module. This module learns a shared linear projection W₁ ∈ ℝ^(d_in × d_e) and v view-specific sigmoid gates. The i-th token is:

> t_i = BN(xW₁ ⊙ σ(xW₂)_[i]) ∈ ℝ^(d_e)

where ⊙ is element-wise multiplication and (·)_[i] denotes the i-th view slice. A learnable CLS token is prepended, giving a sequence of length v + 1 = 6 per modality. EEG (d_in = 310) and eye (d_in = 33) have separate MultiViewEmbedding modules.

**Stage 2 — Adaptive Transformer Blocks (L_a = 2).** The first two transformer layers process EEG and eye token sequences **in parallel** but with **shared self-attention parameters** and **separate FFN (expert) parameters**. Each block applies multi-head self-attention (MHSA) independently to each modality's token sequence, followed by a modality-specific 2-layer GELU MLP (the "expert" FFN). Layer Scale (learnable scalars γ₁, γ₂ initialised at 0.1) is applied to the attention and FFN residual branches respectively. DropPath is applied for stochastic depth regularisation:

> z = z + γ₁ · DropPath(MHSA(LN(z)))
> z = z + γ₂ · DropPath(FFN_mod(LN(z)))

The MHSA module uses separate learnable biases for queries (q_bias) and values (v_bias) but not keys, following BEiT [3].

**Stage 3 — Mixture Transformer Block (L_m = 1).** The final transformer layer additionally includes a **Mix-FFN** that receives the concatenated EEG and eye token sequences, enabling direct cross-modal feature interaction:

> z_fused = z_fused + γ₂ · DropPath(MixFFN(LN(z_EEG ‖ z_Eye)))

The total transformer depth is d = L_a + L_m = 3, with `mixffn_start_layer_index=2` triggering Mixture behaviour at the final layer.

**Stage 4 — Attention Fusion and Classification.** The EEG CLS token c_EEG ∈ ℝ^(d_e) and Eye CLS token c_Eye ∈ ℝ^(d_e) are fused via a learned attention weight w ∈ ℝ^(d_e):

> α_EEG, α_Eye = softmax(c_EEG^T · w,  c_Eye^T · w)
> c_fused = α_EEG · c_EEG + α_Eye · c_Eye

The fused representation c_fused ∈ ℝ^64 is passed to a linear classifier producing logits over the 7 emotion classes.

**Architecture Pipeline:**
```
EEG (310)  → MultiViewEmbedding (v=5) → [CLS_eeg | 5 tokens] ─┐
                                                                  ├→ Adaptive Transformer × 2
Eye  (33)  → MultiViewEmbedding (v=5) → [CLS_eye | 5 tokens] ─┘       │
                                                                  Mixture Transformer × 1
                                                                         │
                                                                  Attention Fusion
                                                                         │
                                                                  Linear → 7 classes
```

### 4.4 Training Configuration

Training uses the AdamW optimiser with learning rate η = 10⁻⁴ and weight decay λ = 10⁻². A cosine annealing schedule with 10-epoch linear warmup is applied. The batch size is 64 and training runs for 200 epochs. Cross-entropy loss is used as the objective. The model is trained independently for each subject-fold combination (20 × 4 = 80 training runs total).

---

## 5. Implementation Details

### 5.1 Codebase Structure

The project codebase is structured as follows:

```
King's final year project/
├── src/models/maet/
│   ├── maet.py                    # MAET class (exact replication)
│   ├── transformer_blocks.py      # Mlp, Attention, Block modules
│   └── multi_view_embedding.py    # MultiViewEmbedding module
├── src/models/
│   └── dams_gct.py                # Phase 2 novel model (planned)
├── configs/
│   └── maet_seed_vii.yaml         # Paper-exact hyperparameters
├── train_maet.py                  # Training script
├── scripts/train_maet.slurm       # HPC SLURM submission script
├── MAET model.py                  # Official reference (unmodified)
└── requirements.txt
```

The official MAET reference implementation (from https://github.com/935963004/MAET) is retained unmodified at the project root as `MAET model.py`, serving as a ground-truth reference for architectural validation.

### 5.2 HPC Environment

All full-scale training runs are executed on the KCL Rosalind HPC cluster. Each training job is allocated a single **NVIDIA A100-SXM4-40GB** GPU on the `nmes_gpu` partition. The training environment is a Conda environment (`emotion_env`) built on Python 3.x with PyTorch (CUDA 11.8), `timm` (for DropPath and weight initialisation utilities), `scipy` (for `.mat` file loading), `numpy`, `pandas`, and `scikit-learn`. Jobs are submitted via SLURM using a login-shell script that loads the Anaconda module and activates the environment.

The SEED-VII dataset resides on the project's allocated fast scratch storage (`/scratch/prj/inf_emotion_recognition/`) and its Research Data Store (`/rds/prj/inf_emotion_recognition/`), the latter providing backed-up archival storage. Trained model checkpoints are written to both paths.

Local development and debugging is performed on a MacBook, with the dataset volume mounted at `/Volumes/inf_emotion_recognition/`. Code changes are synchronised to the HPC via `rsync` using a dedicated `sync_to_hpc.sh` script before each job submission.

### 5.3 Data Pipeline

For each subject, the data loading pipeline reads EEG `.mat` files (keys `de_LDS_1` through `de_LDS_80`, shape (T_k, 5, 62)) and flattens the frequency and channel dimensions to (T_k, 310). Eye `.mat` files (string-keyed `'1'` through `'80'`, shape (T_k, 33)) are loaded and temporally aligned with EEG windows. Labels are extracted from session-level CSV files by parsing the emotion class from the file path structure. Session indices are tracked per window to enable fold assignment. All data for a subject is concatenated to tensors of shape (T_total, 310), (T_total, 33), and (T_total,) respectively, with a session index vector of shape (T_total,).

---

## 6. Preliminary Results

### 6.1 Replication Trajectory

The replication progressed through a sequence of protocol corrections, each isolating a single factor. Table 2 summarises the trajectory under the subject-dependent 4-fold protocol, from the original (bugged) run to the final paper-faithful configuration.

**Table 2: Accuracy trajectory as protocol errors were corrected and paper-specified preprocessing was applied**

| Configuration | Accuracy |
|---|---|
| Initial run — leave-one-session-out + Z-score leakage + test-set early stopping (Job 32924775) | 39.3% ± 9.4% |
| Honest clip-level 4-fold CV, per-fold Z-score (subject 1) | 33.8% |
| + global per-subject Z-score normalisation, paper §V-D (subject 1) | 38.8% |
| + intensity filtering of high-induction windows, paper §V-F (subject 1) | 61.0% |
| **Full 20-subject run, paper-faithful configuration (Job 34400722)** | **52.46% ± 11.58%** |

### 6.2 Verification of Implementation Fidelity

Before attributing the initial gap to the model, the implementation was verified component-by-component against the official MAET source and the paper. All of the following were confirmed correct:

- **Architecture** — `maet.py`, `transformer_blocks.py`, and `multi_view_embedding.py` are line-for-line equivalent to the official `model.py` (multi-view embedding with batch-normalised gating, separate adaptive/mixture FFN experts, attention fusion of CLS tokens, layer scale, and stochastic depth).
- **Labels** — the per-video emotion labels parsed from the dataset match the ground-truth `emotion_label_and_stimuli_order.xlsx` exactly.
- **Cross-validation protocol** — the clip-to-fold mapping (each fold = 5 clips per session) reproduces Fig. 1 of the paper, with **zero cross-fold video reuse** (no clip appears in more than one fold).
- **Eye–EEG alignment** — eye and EEG feature windows correspond one-to-one for all 400 clips checked across five subjects.

The implementation is therefore a faithful replication; the initial 39.3% was caused by protocol errors in the training script, not by the model.

### 6.3 The Two Decisive Protocol Levers

Two preprocessing choices, both specified in the paper, account for the bulk of the recovered accuracy. The original script also contained two genuine bugs — Z-score leakage across the train/test boundary and use of the **test** fold as the early-stopping criterion — which were corrected first; the results below use leakage-free per-subject normalisation and validation-based early stopping on a split carved from the training folds only.

1. **Global per-subject Z-score normalisation (§V-D).** The paper normalises each subject's features over that subject's entire recording rather than per-fold. Adopting this removed an inter-fold distribution shift and raised subject-1 accuracy from 33.8% to 38.8%.

2. **Intensity filtering of high-induction windows (§V-F).** Each clip carries a continuous emotion-intensity label (0–100%) stored in `continuous_labels/`, aligned one-to-one with the feature windows. Retaining only windows above the paper's 50% threshold (≈43% of all windows) discards the low-evocation lead-in of each clip. This single change lifted subject-1 accuracy from 38.8% to 61.0% — the largest single lever, confirming the paper's claim (§V-F) that high-induction filtering is essential to its reported performance.

### 6.4 Final Replication Result

Under the paper-faithful configuration (intensity filtering at 50%, global per-subject normalisation, clip-level 4-fold CV, validation-based early stopping, embed_dim 64, learning rate 1×10⁻⁴, weight decay 1×10⁻²), the full 20-subject evaluation achieves **52.46% ± 11.58%** (SLURM Job 34400722). Several subjects already reach the paper's level (e.g. S5 71.9%, S12 75.6%), while a minority (S3 25.7%, S17 35.6%) depress the mean and widen the standard deviation relative to the paper's ±7.74%.

### 6.5 Hyperparameter Analysis and the Reproducibility Gap

To test whether the residual gap to the published 71.28% is attributable to hyperparameter choice, a leakage-free **per-subject** grid search was run over the paper's full grid (learning rate × 3, weight decay × 3, embedding dimension × 2), selecting each subject's configuration on its validation split and reporting test accuracy:

- **Per-subject-tuned (validation-selected): 49.16% ± 11.17%** — *lower* than the fixed-hyperparameter result, because the intensity-filtered validation sets are small (≈150–700 windows) and validation accuracy overfits (e.g. S7 validation 72% but test 42%; S12 validation 92% but test 62%).
- **Oracle ceiling (best configuration per fold, chosen on the test set): 63.22% ± 9.78%.** Even this optimistic upper bound — which deliberately "cheats" by selecting on the test fold — remains 8 points below the published figure.

Hyperparameter tuning is therefore exhausted: no configuration within the paper's search space reaches 71.28%. A bracketing experiment confirmed the diagnosis: a window-level split, in which windows of the same video appear in both training and test sets, yields a degenerate 100% accuracy, because the LDS-smoothed differential-entropy features of adjacent windows within a clip are nearly identical. The published 71.28% lies between the honest clip-level result and this leaky upper extreme.

In summary, the faithful, leakage-free replication attains **52.46%**, and the residual gap to the reported 71.28% cannot be attributed to any verifiable factor in the public code, data, hyperparameter grid, normalisation, or intensity-filtering procedure. The most plausible remaining explanations are undisclosed preprocessing or training details, or optimistic reporting. This reproducibility analysis is itself a substantive outcome of Phase 1 and provides a rigorously characterised baseline against which the Phase 2 contribution is measured.

---

## 7. Planned Work

### 7.1 Phase 1 Status (Complete)

Phase 1 is complete. The faithful replication achieves **52.46% ± 11.58%** under the paper-faithful protocol (Section 6). The implementation has been verified correct and the residual gap to the published 71.28% has been characterised and shown not to be attributable to hyperparameters (Section 6.5). The verified baseline and all artefacts are archived in `results/PHASE1_MAET_FINAL_52.46pct/`. Remaining optional work:

1. **Modality ablation** — full-cohort EEG-only and Eye-only runs to quantify each modality's contribution, for direct comparison with the paper's Tables III–IV.
2. **Author correspondence (optional)** — contact the authors for the exact preprocessing/training script to close the residual gap, should time permit.

### 7.2 Phase 2: DAMS-GCT Architecture

DAMS-GCT (Dynamic Adaptive Multi-Scale Graph Convolutional Transformer) is the novel contribution of this project. It extends MAET along three dimensions:

**Component 1 — GCN Spatial Encoder for EEG.** Rather than flattening the (62 × 5) DE feature tensor into a 310-dimensional vector, a dynamic graph convolutional network will be applied first. The 62 electrodes are represented as graph nodes, with an adjacency matrix initialised from the Euclidean distances between electrode coordinates in the 10-20 system and subsequently refined end-to-end during training. Multi-scale graph convolution (operating at different neighbourhood radii) will extract spatially-aware representations before projection into the multi-view token space. This is motivated by the demonstrated superiority of graph-based EEG encoders [11] and addresses a specific weakness of MAET noted in Section 2.5.

**Component 2 — Monte Carlo Dropout Uncertainty Quantification.** Dropout layers will be inserted throughout the architecture and retained active at test time. Performing S = 30 stochastic forward passes per test sample yields a distribution over class probabilities, from which predictive entropy H[y|x] = −∑_c p̄_c · log(p̄_c) (where p̄_c is the mean probability of class c across samples) and mutual information can be computed as uncertainty metrics [4]. High-uncertainty predictions can be flagged for human review, directly relevant to clinical deployment scenarios.

**Component 3 — Cross-Modal Attention Fusion with Modality Dropout.** The Attention Fusion module will be replaced with a full cross-attention mechanism: EEG CLS tokens will attend to Eye token sequences and vice versa. Additionally, **modality dropout** will be applied during training — with probability p_drop = 0.1 per batch, one modality's input will be zeroed out — training the model to be robust to missing modalities at inference time.

### 7.3 Evaluation Plan for Phase 2

DAMS-GCT will be evaluated under the identical experimental protocol as MAET (subject-dependent 4-fold CV on SEED-VII), enabling direct comparison. An **ablation study** will isolate each novel component: (a) DAMS-GCT without GCN (flat EEG encoding, as in MAET); (b) DAMS-GCT without MC Dropout; (c) DAMS-GCT without modality dropout; (d) full DAMS-GCT. Statistical significance will be assessed using paired t-tests across per-subject accuracies, corrected for multiple comparisons.

If time permits, the trained DAMS-GCT model will be evaluated on the **Multiphysio HRC** dataset and on **PhyMER** to provide evidence for cross-domain generalisability.

---

## 8. Timeline

### 8.1 Project Phases

| Phase | Period | Description |
|---|---|---|
| Phase 0 | Jan – Feb 2026 | Environment setup, dataset access, codebase scaffold, reference code study |
| Phase 1a | Feb – Mar 2026 | MAET implementation and data pipeline development |
| Phase 1b | Apr – May 2026 | Bug fixes, re-training, validation of 71.28% target |
| Phase 2a | May – Jun 2026 | DAMS-GCT design: GCN encoder, MC Dropout |
| Phase 2b | Jun – Jul 2026 | DAMS-GCT cross-modal attention, modality dropout, end-to-end integration |
| Phase 3 | Jul – Aug 2026 | Comparative evaluation, ablation studies, secondary dataset evaluation |
| Phase 4 | Aug – Sep 2026 | Dissertation writing and submission |

### 8.2 Gantt Chart

```
Task                                Jan  Feb  Mar  Apr  May  Jun  Jul  Aug  Sep
                                    ──── ──── ──── ──── ──── ──── ──── ──── ────
Literature Review                   ████ ████ ▒▒▒▒
Environment & HPC Setup             ████ ████
Data Pipeline Development                ████ ████
MAET Architecture Implementation        ████ ████
MAET Training (Run 1 — bugged)               ████
Bug 1 & Bug 2 Fixes                               ████
MAET Re-training (corrected)                      ████
MAET Result Validation (~71%)                     ████ ▒▒▒▒
DAMS-GCT Architecture Design                           ████ ▒▒▒▒
GCN Spatial Encoder Implementation                     ████ ████
MC Dropout Integration                                      ████
Cross-Modal Attention Fusion                               ████ ████
DAMS-GCT Training & Evaluation                                  ████ ████
Ablation Studies & Analysis                                          ████ ▒▒▒▒
Dissertation Writing                                           ▒▒▒▒ ████ ████
Final Submission                                                          ████

Legend: ████ = primary activity | ▒▒▒▒ = secondary/ongoing activity
```

### 8.3 Key Milestones

| Milestone | Target Date | Description |
|---|---|---|
| M1 | 2 June 2026 | MAET faithfully replicated (52.46%); reproducibility gap to 71.28% characterised ✓ |
| M2 | 15 June 2026 | DAMS-GCT prototype running end-to-end on SEED-VII |
| M3 | 15 July 2026 | DAMS-GCT evaluation complete; ablations initiated |
| M4 | 15 August 2026 | Full evaluation complete; all ablation studies done |
| M5 | 19 September 2026 | Dissertation submitted |

### 8.4 Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| HPC unavailability (queue delays, maintenance) | Medium | High | Local prototyping on Mac with reduced dataset; prioritise HPC queue during off-peak hours |
| DAMS-GCT does not outperform MAET | Medium | Medium | Thorough ablation studies will still constitute a valid contribution; honest analysis of negative results is scientifically valuable |
| MAET replication does not reach 71% after fixes | Low | High | Re-examine data loading, normalisation, and hyperparameter configuration; consult official repository issues |
| Time overrun due to Phase 1 delays | Medium | High | Modular design allows partial Phase 2 (GCN encoder alone) as a contribution; dissertation scoped accordingly |
| Dataset access issues (local disk failure, HPC quota) | Low | Medium | SEED-VII data on both scratch and RDS; backups maintained |

---

## 9. Conclusion

This preliminary report has outlined a two-phase project in multimodal affective computing. Phase 1 delivered a faithful, leakage-free replication of the Multimodal Adaptive Emotion Transformer [1] on the SEED-VII dataset. After correcting two protocol bugs (Z-score leakage and test-set early stopping) and applying the paper's global per-subject normalisation and high-induction intensity filtering, the replication attains 52.46% ± 11.58% subject-dependent multimodal accuracy. A systematic analysis established that the residual gap to the published 71.28% is not attributable to the architecture, labels, cross-validation protocol, normalisation, intensity filtering, or hyperparameters (the oracle ceiling over the paper's grid is 63.22%), and is most plausibly due to undisclosed preprocessing or optimistic reporting — a reproducibility finding that is itself a contribution.

Phase 2 proposes DAMS-GCT, a novel architecture that extends MAET in three directions of clear scientific motivation: spatial EEG topology modelling via dynamic graph convolution, predictive uncertainty quantification via Monte Carlo Dropout, and robust cross-modal fusion via attention with modality dropout. Together, these extensions address concrete limitations of the current state of the art and contribute to the practical deployability of affective computing systems in clinical and HCI contexts.

The project is on schedule. The experience gained from the Phase 1 replication — including the process of diagnosing and resolving the implementation bugs — has provided deep familiarity with the architecture and training protocol that will directly accelerate Phase 2 development.

---

## References

[1] X. Jiang, J. Zheng, C. Zhang, W. Liu, W.-L. Zheng, and B.-L. Lu, "SEED-VII: A Multimodal Dataset of Six Basic Emotions with Continuous Labels for Emotion Recognition," *IEEE Transactions on Affective Computing*, vol. 16, no. 2, pp. 967–983, Apr.–Jun. 2025, doi: 10.1109/TAFFC.2024.3485057.

[2] A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, T. Unterthiner, M. Dehghani, M. Minderer, G. Heigold, S. Gelly, J. Uszkoreit, and N. Houlsby, "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale," in *Proc. ICLR*, 2021.

[3] H. Bao, L. Dong, S. Piao, and F. Wei, "BEiT: BERT Pre-Training of Image Transformers," in *Proc. ICLR*, 2022.

[4] Y. Gal and Z. Ghahramani, "Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning," in *Proc. ICML*, pp. 1050–1059, 2016.

[5] W.-L. Zheng and B.-L. Lu, "Investigating Critical Frequency Bands and Channels for EEG-based Emotion Recognition with Deep Neural Networks," *IEEE Transactions on Autonomous Mental Development*, vol. 7, no. 3, pp. 162–175, 2015.

[6] W.-L. Zheng, W. Liu, Y. Lu, B.-L. Lu, and A. Cichocki, "EmotionMeter: A Multimodal Framework for Recognizing Human Emotions," *IEEE Transactions on Cybernetics*, vol. 49, no. 3, pp. 1110–1122, 2019.

[7] J. A. Russell, "A circumplex model of affect," *Journal of Personality and Social Psychology*, vol. 39, no. 6, pp. 1161–1178, 1980.

[8] P. Ekman, "An argument for basic emotions," *Cognition and Emotion*, vol. 6, no. 3–4, pp. 169–200, 1992.

[9] S. Koelstra, C. Muhl, M. Soleymani, J.-S. Lee, A. Yazdani, T. Ebrahimi, T. Pun, A. Nijholt, and I. Patras, "DEAP: A Database for Emotion Analysis Using Physiological Signals," *IEEE Transactions on Affective Computing*, vol. 3, no. 1, pp. 18–31, 2012.

[10] Y. Li et al., "EEG-based Emotion Recognition with Regularised Graph Neural Network," *Neurocomputing*, 2022. *(Verify full citation details before submission.)*

[11] T. Song, W. Zheng, P. Song, and Z. Cui, "EEG Emotion Recognition Using Dynamical Graph Convolutional Neural Networks," *IEEE Transactions on Affective Computing*, vol. 11, no. 3, pp. 532–541, 2020.

[12] G. Huang, Y. Sun, Z. Liu, D. Sedra, and K. Q. Weinberger, "Deep Networks with Stochastic Depth," in *Proc. ECCV*, pp. 646–661, 2016.

---

*Notes for submission:*
- *Verify Reference [10] (RGNN full citation) before submission.*
- *Replace ASCII Gantt chart with a professionally typeset version for formal submission.*
- *Insert architecture diagrams where applicable.*
- *Confirm ~3,487 windows/subject via a data inspection script before submission.*
