# Presentation Script — Uncertainty-Aware Multimodal Emotion Recognition

*Estimated total time: 12–15 minutes*

---

## Slide 1 — Title (30 seconds)

"Good morning/afternoon. My name is Vignesh Ram Sivakumar, and today I'll be presenting my final-year project: **Uncertainty-Aware Multimodal Emotion Recognition Using Physiological Signals with Evidential Deep Learning**.

The core idea is simple — we want to build an emotion recognition system that not only predicts how someone feels, but also tells us *how confident it is* in that prediction."

---

## Slide 2 — Agenda (15 seconds)

"I'll walk through four main areas today: first, the problem we're solving and how we frame it; second, the datasets we're working with; third, a summary of the key papers I've reviewed and the research gaps I've identified; and finally, my plan for building the system and submitting a baseline model."

---

## Slide 3 — Problem Statement and Task Framing (90 seconds)

"So what's the problem? Emotion recognition from physiological signals — things like brain activity, heart rate, skin conductance — is inherently **noisy and subjective**. Two people can have very different physiological responses to the same stimulus. Existing models tend to be **overconfident** — they'll give a wrong answer with high certainty, which is dangerous in real applications. And most approaches use only a single modality, missing patterns that emerge across signals.

Our approach addresses all of these. We use **multimodal fusion** — combining EEG, ECG, EDA, and BVP signals together. We employ **attention-based and cross-modal fusion** strategies so the model can learn which modalities are most informative. And crucially, we use **Evidential Deep Learning** to quantify uncertainty — so the model can say 'I don't know' instead of guessing.

In terms of task framing, we tackle both **classification** — predicting discrete states like baseline, stress, or amusement — and **regression** — predicting continuous valence and arousal on Russell's Circumplex Model. Uncertainty is modelled through **Dirichlet priors** for classification and **Normal-Inverse-Gamma distributions** for regression. Everything is evaluated using **Leave-One-Subject-Out cross-validation** to ensure our model generalises to unseen individuals."

---

## Slide 4 — System Architecture (90 seconds)

"Here's the system architecture. Starting from the left, raw physiological signals come in — EEG from 14 channels at 128 Hz, ECG and BVP from chest and wrist sensors, and EDA at 4 Hz.

These go through **preprocessing**: we apply 5-second sliding windows with 50% overlap, Z-score normalisation per subject, and feature extraction — things like SCR peaks for EDA, heart rate variability for ECG, and band power features for EEG.

Then each signal type goes to its own **modality-specific encoder** — 1D-CNNs for EEG and peripheral signals, and an LSTM for temporal physio patterns.

The encoded representations feed into the **Fusion Module**. This is where we benchmark four strategies: early concatenation, late aggregation, attention-based weighting, and cross-modal attention where modalities attend to each other.

The fused representation then passes to the **Uncertainty Head**. For classification, we output Dirichlet parameters that give us a distribution over class probabilities. For regression, we output Normal-Inverse-Gamma parameters that give us both a prediction and calibrated uncertainty.

Finally, we produce three outputs: the **emotion prediction**, an **uncertainty score**, and a **reject or accept decision** — if uncertainty exceeds our threshold, we flag the prediction rather than trusting it blindly."

---

## Slide 5 — Datasets Overview (60 seconds)

"We work with three physiological datasets that complement each other.

**WESAD** is our primary dataset — 15 subjects with chest and wrist sensors, measuring ECG, EDA, BVP, and temperature. It has three affect classes: baseline, stress, and amusement. It's the smallest and cleanest, so it's ideal for our baseline.

**PHYMER** is richer — 30 subjects with both EEG and peripheral signals. It has 7 discrete emotion classes plus continuous valence-arousal ratings, so it exercises both our classification and regression pipelines.

**ASCERTAIN** is the largest — 58 subjects with ECG, GSR, and EEG. It uses binary valence and arousal labels and includes Big Five personality data, which could serve as an auxiliary signal.

Together, these three datasets let us test generalisation across different sensor setups, label spaces, and population sizes."

---

## Slide 6 — Label Space, Input Format, and Evaluation (60 seconds)

"Quickly on the technical details. Our label spaces range from 3-class discrete in WESAD to 7-class plus continuous VA in PHYMER, and binary in ASCERTAIN. This diversity is deliberate — it tests whether our approach is robust across different emotion taxonomies.

For input format, we use 5-second sliding windows with 50% overlap, Z-score normalised per subject. We combine raw waveforms with handcrafted features.

Our primary evaluation is **LOSO cross-validation** — training on N minus 1 subjects and testing on the held-out one. This is critical because it ensures the model isn't memorising an individual's physiology. We report classification metrics like accuracy and weighted F1, regression metrics like CCC and RMSE, and uncertainty-specific metrics like AUPR for detecting uncertain samples, ECE for calibration, and reject-accuracy curves."

---

## Slide 7 — Key Papers 1/2 (60 seconds)

"I've reviewed six papers that inform this project. Let me highlight the key takeaways.

**Shi and Huang's MultiEMO** introduces attention-based cross-modal fusion with a soft HGR correlation loss. It achieves state-of-the-art results on IEMOCAP and MELD, and it's the closest architectural reference for our fusion module — though it only uses text, audio, and visual modalities.

**Wu, Zhang, and Woodland's DEER** is the first to apply evidential regression to emotion attributes. It uses Normal-Inverse-Gamma priors to decompose uncertainty into aleatoric and epistemic components. The reject option is directly relevant — RMSE drops significantly when the most uncertain predictions are discarded.

**Alswaidan and Menai** provide a comprehensive survey of textual emotion recognition, cataloguing the evolution from rule-based to deep learning approaches.

**Zhang et al.** give us the DL-MER Review — a systematic mapping of deep learning for multimodal emotion recognition with a detailed fusion taxonomy that frames our four strategies."

---

## Slide 8 — Key Papers 2/2 + Synthesis (60 seconds)

"The final two papers round out the literature.

**Deng and Ren** survey textual emotion recognition challenges, identifying fuzzy emotional boundaries as a central unsolved problem — which directly motivates our use of uncertainty modelling.

**Wu et al.** tackle label ambiguity using Dirichlet Prior Networks. They find that 25% of IEMOCAP utterances lack annotator consensus, and modelling the full label distribution rather than majority vote significantly improves both classification accuracy and ambiguity detection.

Looking across all six papers, a clear pattern emerges: uncertainty quantification and advanced fusion are recognised as the frontier of emotion recognition research. But — and this is the critical insight — **none of these papers apply these techniques to physiological signals**. That's exactly where our project sits."

---

## Slide 9 — Research Gaps (60 seconds)

"This table summarises the six research gaps I've identified.

The two most critical gaps are: first, **no physiological signals** are used in any of the reviewed literature — all six papers focus on text, audio, or visual modalities. Second, **nobody has applied uncertainty quantification to physiological data**, even though physiological signals are inherently noisier and more variable.

The moderate gaps include limited personalisation — most papers treat all subjects the same — no cross-dataset evaluation, and under-explored fusion for physiological sub-modalities that have very different sampling rates.

The 'Our Response' column shows how our project addresses each gap directly — from using three physiological datasets through to benchmarking four fusion strategies and applying Evidential Deep Learning."

---

## Slide 10 — Plan (60 seconds)

"The plan is in three phases. **Phase 1** is environment setup — virtual environment, dataset download, verifying data loaders, and configuring YAML files for each dataset.

**Phase 2** is the baseline model — training a PeripheralEncoder on WESAD with early fusion and standard CrossEntropy loss. The target is approximately 80% accuracy to match the published baselines.

**Phase 3** is the full system — adding attention and cross-modal fusion, the EEG encoder, evidential uncertainty heads, and running cross-dataset experiments.

Training uses AdamW with cosine annealing, Focal Loss for class imbalance, and gradient clipping. The deliverables include trained model checkpoints, LOSO results with standard deviations, confusion matrices, uncertainty calibration plots, and a fusion strategy comparison."

---

## Slide 11 — Summary (30 seconds)

"To summarise: we're building a multimodal emotion recognition system using physiological signals — EEG, ECG, EDA, and BVP. We apply Evidential Deep Learning so the model knows when it doesn't know. We benchmark four fusion strategies across three datasets, and we use LOSO cross-validation and reject options to ensure reliable, person-independent predictions.

Thank you. I'm happy to take any questions."

---

## Slide 12 — References (if asked)

*No verbal script needed — this slide is for reference only. Point to specific papers if a question arises about a citation.*

---

## General Tips

- **Pace**: Aim for ~1 minute per content slide. Don't rush.
- **Eye contact**: Look at the professor, not the slides.
- **Transitions**: Use phrases like "Moving on to..." or "This leads us to..."
- **Confidence**: You know your project. The research gaps analysis is strong — that's your differentiator.
- **If unsure about a question**: Say "That's a great question — I haven't fully explored that yet, but my initial thinking is..." Never bluff.

---

## Appendix A — Preprocessing Pipeline (Reference Notes)

### Step 1: Raw Signal Acquisition

Each dataset provides signals at different native sampling rates:

- ECG — Chest (RespiBAN): 700 Hz
- EDA (chest) — Chest (RespiBAN): 700 Hz
- BVP — Wrist (Empatica E4): 64 Hz
- EDA (wrist) — Wrist (Empatica E4): 4 Hz
- TEMP — Wrist (Empatica E4): 4 Hz
- EEG — Emotiv EpocX (PHYMER only): 128 Hz

The challenge is that these run at 4 Hz to 700 Hz — they cannot be naively concatenated.

### Step 2: Windowing (Segmentation)

- **Window size**: 5 seconds
- **Overlap**: 50% (2.5-second stride)

Why 5 seconds? Physiological responses to emotional stimuli take 3–10 seconds to manifest. A 5s window captures at least one full HRV cycle (ECG), several SCR events (EDA), and enough EEG data for meaningful spectral analysis.

Why 50% overlap? It doubles the number of training samples (important with small datasets) and avoids missing events that land on window boundaries.

For a 700 Hz ECG signal, one window = 3,500 samples. For 4 Hz wrist EDA, one window = 20 samples.

### Step 3: Z-Score Normalisation (Per-Subject)

Each signal is normalised per subject: x_normalised = (x - mu_subject) / sigma_subject

Why per-subject? Physiological baselines vary massively between people — one person's resting heart rate is 60 bpm, another's is 85 bpm. Global normalisation would let the model learn subject identity rather than emotion patterns. Per-subject normalisation centers each individual to zero mean and unit variance, forcing the model to focus on relative changes (which encode emotion) not absolute values (which encode identity).

This is critical for LOSO cross-validation — the test subject is never seen during training, so global stats would be meaningless for them anyway.

### Step 4: Feature Extraction

Each window goes through modality-specific feature extraction. The system uses both raw waveforms and handcrafted features:

**EDA Features (via NeuroKit2):**
- Tonic decomposition: baseline skin conductance level (slow drift)
- Phasic decomposition: event-related skin conductance responses (fast spikes)
- SCR metrics: peak count, amplitude, rise time, recovery time
- Tonic = general arousal; phasic = reactions to specific stimuli

**ECG Features:**
- R-peak detection: locate heartbeats in the waveform
- Time-domain HRV: RMSSD (beat-to-beat variability), SDNN (overall variability)
- Frequency-domain HRV: LF/HF power ratio (sympathetic vs parasympathetic balance)
- Low HRV = stress; high LF/HF ratio = fight-or-flight activation

**EEG Features:**
- Band power: energy in delta (1–4 Hz), theta (4–8 Hz), alpha (8–13 Hz), beta (13–30 Hz), gamma (30–45 Hz)
- Differential entropy: log-energy of each frequency band (more robust than raw power)
- Hemispheric asymmetry: left-right alpha asymmetry (linked to approach/withdrawal motivation)
- High beta = alertness/stress; high alpha = relaxation; frontal asymmetry = valence

**Raw Waveforms:** Also kept and fed to the 1D-CNN encoder — the network can learn patterns that handcrafted features might miss.

### Data Flow Summary

Raw continuous recording (e.g., 20 min of ECG at 700 Hz) --> Windowing (5s, 50% overlap, ~480 windows from 20 min) --> Z-score normalisation per subject --> Feature extraction (handcrafted + raw waveform) --> Each window becomes one training sample --> Fed to modality-specific encoders.

### Key Design Decisions

1. Per-subject, not global normalisation — prevents identity leakage in LOSO.
2. Both raw + handcrafted features — lets the CNN learn beyond what domain knowledge captures.
3. Modality-specific encoders process signals at different resolutions — fusion happens at representation level, not raw signal level, avoiding information loss from aggressive resampling.
4. 5s window is a hyperparameter — could experiment with 3s or 10s, but 5s is the standard in WESAD literature.

---

## Appendix B — Fusion Module (Reference Notes)

The fusion module sits between the modality-specific encoders and the uncertainty head. Each encoder outputs a 128-dimensional vector per modality. The fusion module combines these into one vector for the prediction head.

### Strategy 1: Early Fusion (Concatenation)

Take all modality vectors, concatenate into one long vector (4 x 128 = 512), then pass through a shared fully-connected layer that projects back down to 128 dimensions.

- Pros: Simple, captures all information.
- Cons: Treats all modalities equally — a noisy EDA reading has the same influence as a clean ECG. The model must learn on its own which parts to trust.
- Best when: All modalities are reliably available and similarly informative.

### Strategy 2: Late Fusion (Decision-Level)

Each modality has its own separate prediction head. Each head outputs a probability distribution over emotion classes. Final predictions are produced by averaging the probability distributions.

- Pros: Modular — if one modality is missing or corrupted, the others still contribute. Each modality is forced to be independently predictive.
- Cons: Completely ignores cross-modal interactions. EDA rising while heart rate drops simultaneously might be a strong stress signal, but late fusion cannot capture that.
- Best when: Modalities are independently strong predictors and sensor dropout is a concern.

### Strategy 3: Attention Fusion (Dynamic Weighting)

All modality vectors are stacked into a matrix M (shape 4 x 128). An attention mechanism computes a score for each modality: e_i = W_attn * h_i + b_attn, then alpha_i = softmax(e_1, ..., e_4)_i. The fused representation is the weighted sum: h_fused = alpha_EEG * h_EEG + alpha_ECG * h_ECG + alpha_EDA * h_EDA + alpha_BVP * h_BVP.

The weights alpha are computed per sample, not globally. For one input where EEG is informative, alpha_EEG might be 0.6. For another where EDA is cleaner, alpha_EDA might dominate. This is adaptive.

- Pros: Dynamic modality weighting, interpretable (can visualise which modalities are trusted).
- Cons: Still a linear combination — no interaction modelling between modalities.
- Best when: Modality informativeness varies across samples.

### Strategy 4: Cross-Modal Fusion (Multi-Head Cross-Attention)

For each modality, compute Query, Key, Value projections. Each modality's Query attends to all other modalities' Keys: Attention(Q_EEG, K_others, V_others) = softmax(Q_EEG * K_others^T / sqrt(d)) * V_others. This produces an enriched representation where each modality now contains information from the others. All enriched representations are concatenated and projected to 128-dim.

Config: 4 attention heads, 128-dim (32-dim per head).

Why this is powerful for physiological signals: Physiological signals are fundamentally correlated during emotional episodes. Stress triggers EDA spikes + heart rate increases + frontal beta increases simultaneously. Cross-modal attention can learn: "When EDA shows a phasic spike, look for corresponding changes in ECG and EEG."

- Pros: Captures cross-modal interactions, models correlations between modalities, most expressive.
- Cons: More parameters, slower training, needs more data to avoid overfitting.
- Best when: Modalities are physiologically correlated (which they are).

### Analogy

- Early fusion = one doctor gets all test results at once
- Late fusion = four specialists each give their opinion, then majority vote
- Attention fusion = four specialists each give their opinion, but a coordinator weighs them based on who has the clearest data today
- Cross-modal fusion = four specialists discuss findings with each other, cross-referencing anomalies, before reaching consensus

### Expected Result

Hypothesis: Cross-Modal > Attention > Late > Early for physiological signals, because the signals are naturally correlated. However, with only 15–58 subjects, the more complex models might overfit — which is why benchmarking all four is essential.
