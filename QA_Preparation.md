# Q&A Preparation — Technical Questions and Answers

*Anticipated questions from your professor, grouped by topic.*

---

## 1. Evidential Deep Learning & Uncertainty

### Q: Why use Evidential Deep Learning instead of simpler uncertainty methods like MC Dropout or ensemble models?

**A:** MC Dropout and ensembles require multiple forward passes at inference — 50–100 for MC Dropout, or training N separate models for ensembles. Evidential DL produces uncertainty estimates in a **single forward pass** by placing a prior distribution (Dirichlet for classification, Normal-Inverse-Gamma for regression) over the output space. This makes it significantly faster at inference, which matters for real-time physiological monitoring. Additionally, Evidential DL naturally decomposes uncertainty into **aleatoric** (data noise) and **epistemic** (model ignorance) components, which helps us understand *why* the model is uncertain.

---

### Q: How do Dirichlet priors work for classification uncertainty?

**A:** Instead of outputting class probabilities directly (like a softmax), the network outputs **evidence** parameters (α₁, α₂, ..., αₖ) that parameterise a Dirichlet distribution *over* the space of class probability distributions. High evidence concentrates the Dirichlet around a single class (confident prediction). Low total evidence results in a near-uniform Dirichlet (uncertain). The predicted class probabilities are simply α_k / S where S = Σα_k. Uncertainty is measured as K/S, where K is the number of classes — this is high when total evidence is low.

---

### Q: How does the Normal-Inverse-Gamma (NIG) prior work for regression?

**A:** For predicting continuous valence/arousal, the network outputs four parameters: γ (predicted mean), ν (confidence in the mean), α and β (shape/rate of the inverse-gamma on variance). The prediction is γ. Aleatoric uncertainty is β/(α−1), representing inherent data noise. Epistemic uncertainty is β/(ν(α−1)), representing model ignorance. As the model sees more training data, ν and α increase, and epistemic uncertainty decreases — but aleatoric uncertainty remains, reflecting irreducible noise.

---

### Q: What loss function do you use for evidential learning?

**A:** For classification, we use the **Bayes risk of cross-entropy** under the Dirichlet, plus a KL-divergence regularisation term (weighted by λ=0.1) that penalises evidence assigned to incorrect classes. For regression, we use the NIG negative log-likelihood. Both are from the original Sensoy et al. (2018) and Amini et al. (2020) papers. We also add **Focal Loss** (α=0.25, γ=2.0) to handle class imbalance — WESAD has far more baseline samples than stress or amusement.

---

### Q: How do you set the reject threshold?

**A:** The threshold is tuned on the validation set. We plot a **reject-accuracy curve**: as we increase the rejection rate (discarding the most uncertain predictions), classification accuracy on the remaining samples should increase monotonically. We select the threshold that maximises the trade-off between accuracy improvement and coverage (percentage of samples we actually classify). In our default config, the threshold is set at 0.5 on the normalised uncertainty score.

---

## 2. Physiological Signals & Preprocessing

### Q: Why physiological signals instead of text, audio, or visual?

**A:** Physiological signals like EEG, ECG, and EDA are **involuntary** — they can't be consciously suppressed or faked, unlike facial expressions or voice tone. This makes them more reliable for genuine emotion measurement, especially in clinical settings (e.g. stress monitoring, mental health assessment). Additionally, our literature review shows that all six reviewed papers focus on text/audio/visual modalities — **no existing work combines advanced fusion and uncertainty quantification on physiological signals**. This is the core research gap our project fills.

---

### Q: How do you handle different sampling rates across modalities?

**A:** The signals range from 4 Hz (EDA on wrist) to 700 Hz (chest ECG). We handle this through two mechanisms: (1) **resampling** — downsampling high-rate signals and upsampling low-rate signals to a common rate within each window, and (2) **modality-specific encoders** — each signal type has its own encoder that processes the raw signal at its native resolution, and fusion happens at the *representation level* after encoding, not at the raw signal level. This avoids information loss from aggressive resampling.

---

### Q: Why 5-second windows with 50% overlap?

**A:** Physiological responses to emotional stimuli typically manifest over 3–10 seconds. A 5-second window captures enough temporal context for meaningful features (e.g., at least one full heart rate variability cycle in ECG) while being short enough to capture transient emotions. The 50% overlap doubles our effective training samples and ensures we don't miss events that fall on window boundaries. This is consistent with the WESAD paper's approach.

---

### Q: What features do you extract from each signal type?

**A:**
- **EDA**: tonic (baseline conductance level) and phasic (event-related skin conductance responses) decomposition using NeuroKit2, plus SCR peak count, amplitude, and rise time.
- **ECG**: R-peak detection, inter-beat intervals, and heart rate variability metrics — RMSSD and SDNN in the time domain, LF/HF power ratio in the frequency domain.
- **EEG**: band power in δ (1–4 Hz), θ (4–8 Hz), α (8–13 Hz), β (13–30 Hz), γ (30–45 Hz) bands, plus differential entropy and hemispheric asymmetry indices.
- We use **both** raw waveforms and handcrafted features — the encoders can learn patterns from raw data that handcrafted features might miss.

---

## 3. Fusion Strategies

### Q: Can you explain each of the four fusion strategies?

**A:**
1. **Early Fusion**: Concatenate all modality features into one vector and pass it through a single shared encoder. Simple, but assumes all modalities are equally important and ignores modality-specific patterns.
2. **Late Fusion**: Each modality has its own encoder and classifier. Final predictions are aggregated (e.g., averaged or majority-voted). Preserves modality-specific patterns but misses cross-modal interactions.
3. **Attention Fusion**: Each modality is encoded separately, then an attention mechanism learns dynamic weights — assigning higher importance to more informative modalities for each input sample. This is adaptive.
4. **Cross-Modal Fusion**: The most sophisticated — each modality's representation attends to every other modality's representation. This captures interactions *between* modalities, like how EDA changes might correlate with specific EEG patterns during stress.

---

### Q: Which fusion strategy do you expect to perform best?

**A:** Based on the literature — specifically MultiEMO's success with cross-modal attention — I expect **Attention or Cross-Modal fusion** to outperform Early and Late fusion. Cross-Modal should be strongest because physiological signals are fundamentally *correlated* (stress triggers simultaneous changes in heart rate, skin conductance, and brain activity), and cross-modal attention can explicitly model these correlations. However, benchmarking all four is important because the optimal strategy may depend on the dataset and available modalities.

---

## 4. Datasets & Evaluation

### Q: Why three datasets instead of focusing on one?

**A:** Three reasons: (1) **Robustness testing** — if our model works on WESAD but fails on ASCERTAIN, we know it's overfitting to one sensor setup. (2) **Cross-dataset generalisation** — we can train on one dataset and test on another to truly test if the model learns universal emotion patterns. (3) **Different label spaces** — WESAD has 3 discrete classes, PHYMER has 7 classes plus continuous VA, and ASCERTAIN has binary labels. This tests whether our architecture handles different emotion taxonomies.

---

### Q: Why LOSO cross-validation instead of random train/test splits?

**A:** Random splits would leak subject-specific physiological patterns into the training set. Person A's resting heart rate might be 60 bpm while Person B's is 80 bpm — if the model sees both during training, it can learn subject identity rather than emotion patterns. **LOSO ensures the model has never seen the test subject's physiology during training**, which is the only valid way to evaluate whether the model generalises to new individuals. It's the gold standard in physiological computing research.

---

### Q: How do you handle class imbalance in WESAD?

**A:** WESAD has significantly more baseline samples than stress or amusement (roughly 3:1 ratio). We address this with **Focal Loss** (α=0.25, γ=2.0), which down-weights the loss contribution of well-classified (easy) samples and focuses training on hard, misclassified examples. This is more elegant than naive oversampling or undersampling because it doesn't discard data or create synthetic artifacts. We also report **weighted F1 and per-class F1** rather than just accuracy, to ensure minority classes are properly evaluated.

---

### Q: What are your target performance numbers?

**A:** For the WESAD baseline (Phase 2, Early Fusion, no uncertainty), we target approximately **80% accuracy** — consistent with Schmidt et al.'s published results using classical ML. For the full system (Phase 3), the goal is to exceed this baseline while additionally providing calibrated uncertainty estimates. Success is measured not just by accuracy improvement but by the quality of uncertainty: we want high **AUPR** for ambiguity detection (>0.8) and low **ECE** (<0.1) for calibration.

---

## 5. Model Architecture & Training

### Q: Why 1D-CNNs for encoding instead of Transformers?

**A:** 1D-CNNs are effective at capturing local temporal patterns in physiological signals (e.g., QRS complexes in ECG, SCR peaks in EDA) and are computationally efficient. Transformers excel at long-range dependencies but require significantly more data to train effectively — with only 15–58 subjects, we're in a relatively data-scarce regime where CNNs generalise better. That said, the architecture is modular — swapping in a Transformer encoder is straightforward if we find CNNs are a bottleneck.

---

### Q: What is the model size and expected training time?

**A:** Each modality encoder is 128-dimensional with 2 layers (GELU activation, 0.3 dropout). The full model including fusion and uncertainty heads is relatively compact — roughly 500K–1M parameters, depending on the fusion strategy. Training with LOSO on WESAD (15 folds × 100 epochs max with early stopping) takes approximately 2–4 hours on a single GPU. We use AdamW with cosine annealing and gradient clipping at 1.0.

---

### Q: How do you prevent overfitting with small datasets?

**A:** Multiple strategies: (1) **Dropout** (0.3) in all encoder layers. (2) **Weight decay** (1e-4) via AdamW. (3) **Early stopping** (patience=15, monitoring validation loss). (4) **Data augmentation** through 50% overlap sliding windows. (5) **LOSO CV itself** prevents inflated results from data leakage. (6) The evidential framework's **KL regularisation** (λ=0.1) penalises overconfident predictions, which is an implicit form of regularisation.

---

## 6. Research Gaps & Project Contribution

### Q: What is your main novel contribution?

**A:** The main contribution is threefold: (1) We are the **first to apply Evidential Deep Learning to physiological emotion recognition**, combining uncertainty quantification with multimodal physiological signals. (2) We provide the **first systematic benchmark of fusion strategies** (Early, Late, Attention, Cross-Modal) specifically for physiological sub-modalities. (3) We test **cross-dataset generalisation** across three datasets with different sensor setups and label spaces, which no existing work has done.

---

### Q: How does your work differ from the papers you reviewed?

**A:** All six reviewed papers work with **text, audio, and/or visual** modalities. DEER applies evidential regression but only to speech. MultiEMO uses cross-modal attention but only for text-audio-visual fusion. The DL-MER review catalogues fusion strategies but only for non-physiological modalities. My project brings these techniques — evidential uncertainty and advanced fusion — to **physiological signals** for the first time, filling the gap identified across all six papers.

---

### Q: What are the limitations of your approach?

**A:** Being honest about limitations: (1) **Dataset size** — 15-58 subjects is small; results may not generalise to larger populations. (2) **Lab setting** — all three datasets were collected in controlled environments; real-world physiological recordings are noisier. (3) **Sensor dependency** — our model assumes specific sensor configurations; different hardware may require re-training. (4) **Computational cost** of LOSO — training one fold per subject means 15–58 complete training runs per experiment. (5) **Lack of temporal modelling** across windows — we currently treat each 5-second window independently.

---

## 7. Practical & Future Work

### Q: What are the real-world applications?

**A:** (1) **Mental health monitoring** — detecting stress or anxiety episodes in real-time using wearable sensors, with the reject option flagging uncertain readings for clinician review. (2) **Driver fatigue detection** — the uncertainty score can trigger alerts only when the model is confident the driver is drowsy. (3) **Affective computing in HCI** — adaptive interfaces that respond to user emotional state, but only when the reading is reliable. (4) **Clinical trials** — objective, continuous emotion measurement during drug trials or therapy sessions.

---

### Q: What would you do differently if you had more time?

**A:** (1) Add **Transformer-based encoders** and compare against CNN/LSTM baselines. (2) Explore **personalisation** — fine-tuning a pre-trained model on a few samples from a new subject. (3) Implement **temporal modelling** across windows using sequence models. (4) Collect our own dataset in less controlled conditions. (5) Add **explainability** — using attention maps to show which time segments and which modalities drove each prediction.

---

### Q: How would you deploy this in production?

**A:** The model is lightweight enough to run on edge devices (a single forward pass, no ensemble needed). Deployment would involve: (1) A wearable sensor suite streaming data over Bluetooth. (2) A pre-processing pipeline on the edge device for windowing and normalisation. (3) The trained model producing predictions + uncertainty scores. (4) An application layer that displays confident predictions and flags uncertain ones for human review. The reject mechanism is critical for safe deployment — it prevents the system from acting on unreliable predictions.

---

## Quick-Reference Cheat Sheet

| Term | What it means |
|------|--------------|
| **Evidential DL** | Network outputs evidence parameters, not direct probabilities |
| **Dirichlet prior** | Distribution over distributions — captures classification uncertainty |
| **NIG prior** | Normal-Inverse-Gamma — captures regression uncertainty with 4 parameters |
| **Aleatoric uncertainty** | Irreducible noise in the data itself |
| **Epistemic uncertainty** | Model ignorance — reducible with more training data |
| **LOSO CV** | Leave-One-Subject-Out — train on N−1, test on 1 |
| **Focal Loss** | Down-weights easy examples, focuses on hard ones |
| **AUPR** | Area Under Precision-Recall — measures uncertainty quality |
| **ECE** | Expected Calibration Error — are predicted probabilities accurate? |
| **Russell's Circumplex** | 2D emotion space: valence (pleasant–unpleasant) × arousal (active–passive) |
| **HGR correlation** | Hirschfeld-Gebelein-Rényi — measures non-linear inter-modal correlation |
