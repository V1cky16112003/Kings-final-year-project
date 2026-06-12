# MAET Replication Spec — SEED-VII (Jiang et al., IEEE TAFFC 2025)

> Scope: literal extraction of the training pipeline. Architecture is from **Section IV (Method)**;
> hyperparameters and CV protocol are from **Section V-A (Implementation Details)** and **V-B**,
> because Section IV alone does not contain them. Every step is tagged with where it came from.
> Items marked **[UNDERSPECIFIED]** are not given in the paper — flagged, not invented.

---

## Part 0 — Inputs (what a sample is)

- **EEG feature per sample:** Differential Entropy (DE), 62 channels × 5 frequency bands = **310-dim**. [IV-B1]
- **Eye movement feature per sample:** **33-dim** (pupil DE in 4 bands + mean/std of pupil + 21 other features in Table II). [IV-B2]
- **Classes:** 7 emotions (happiness, sadness, fear, disgust, surprise, anger, neutral). [I, III]
- For the KNN multimodal baseline only, EEG+Eye are concatenated to **343-dim**. [V-B3]

---

## Part 1 — Preprocessing (Section IV-B)

### 1a. EEG preprocessing [IV-B1]
1. Visually inspect EEG; interpolate bad channels using **MNE-Python**.
2. Bandpass filter, cutoffs **0.1 Hz – 70 Hz**.
3. Notch filter at **50 Hz** (powerline).
4. Downsample **1000 Hz → 200 Hz**.
5. Compute DE features:
   - **256-point STFT**, non-overlapping **Hanning window of 4 s**.
   - Five bands: delta 1–4, theta 4–8, alpha 8–14, beta 14–31, gamma 31–49 Hz.
   - DE for a fixed-length Gaussian segment = `0.5 * log(2 * pi * e * sigma^2)` (Eq. 14).
   - Result: 62 ch × 5 bands = **310-dim** per window.
6. Apply **LDS (Linear Dynamic System)** smoothing to the DE features to remove
   non-emotion components. **[UNDERSPECIFIED]** — LDS parameters/implementation not given.
   - NOTE: LDS is applied everywhere EXCEPT the high/low-induced filtering experiment (V-F1).

### 1b. Eye movement preprocessing [IV-B2]
1. Linear interpolation to fill pupil-diameter samples missing due to blinks.
2. **PCA luminance removal:** build observation matrix of pupil diameters for the *same video clip*
   across *all subjects*; subtract the **first principal component** (the light reflex). Residual = emotion-related pupil response.
3. Pupil DE features: STFT, non-overlapping **Hanning window of 4 s**, four bands:
   0–0.2, 0.2–0.4, 0.4–0.6, 0.6–1 Hz.
4. Add **mean** and **std** of pupil diameters.
5. Add 21 other eye features (Table II). Total = **33-dim**.

### 1c. Normalization [V-B]
- **z-score normalization** applied to EEG and eye features before the model.
  (For the neural-signature topomaps in V-D, z-score is per-subject then averaged — that's analysis, not training.)

---

## Part 2 — Architecture (Section IV-A)

Pipeline: input feature `x ∈ R^d` → Multi-View Embedding → (+cls, +pos, +modality) → Adaptive Transformer ×La → Mixture Transformer ×Lm → Fusion → Classifier.

### 2a. Multi-View Embedding Module [IV-A1]
For input `x`:
1. `v` parallel linear layers: `e_i = Linear_i(x)`, `i=1..v`, each `e_i ∈ R^{d_e}`. (Eq. 1)
2. Gate: `ê = sigmoid(Linear(x))`, `ê ∈ R^{d_e}`. (Eq. 2)
3. Element-wise (Hadamard) multiply each `e_i` by `ê`, stack over `v`, then **BatchNorm**:
   `E = BN(stack(ê ⊙ e_i))`, giving `E ∈ R^{v × d_e}`. (Eq. 3)
- Module is **optional** for EEG (EEG is already a multi-channel/band sequence) but the paper
  **keeps it for EEG anyway** because it gave a performance boost.
- **[UNDERSPECIFIED]** activation after the gate beyond sigmoid; whether the `v` linear layers share weights (they don't — they're parallel/independent).

### 2b. Tokens + embeddings [IV-A2, Eq. 4]
1. Prepend learnable class token `E_cls ∈ R^{d_e}`.
2. Add learnable positional embedding `E_pos ∈ R^{(v+1) × d_e}`.
3. Add learnable modality embedding `E_mod ∈ R^{d_e}`.
4. `Ẽ = (E_cls, E_1, ..., E_v) + E_pos + E_mod`, `Ẽ ∈ R^{(v+1) × d_e}`.

### 2c. Adaptive Transformer (×La) [IV-A2]
- Core: **Multi-Head Self-Attention** (Eq. 5), `Attention(Q,K,V) = softmax(QK^T / sqrt(d_e)) V`.
- `h` heads; output = `Concat(H_1..H_h) W`.
- FFN replaced by **two modality experts**: **EEG-FFN** and **EYE-FFN**.
  - EEG-only input → EEG-FFN. Eye-only → EYE-FFN. Multimodal → both experts run in parallel on their modality.
- **[UNDERSPECIFIED]** FFN hidden dim, dropout, residual/LayerNorm placement (assume standard pre/post-LN transformer block — paper says "follows vanilla Transformer" for the mixture block).

### 2d. Mixture Transformer (×Lm) [IV-A2]
- Same MHSA core, **vanilla Transformer** structure, FFN = **Mix-FFN** (captures cross-modality interaction).

### 2e. Fusion + Classifier [IV-A3, Eq. 6–9]
1. Take class tokens `H_cls^{eeg}`, `H_cls^{eye}` from mixture transformer output.
2. Attention weights: `μ_eeg, μ_eye = softmax(⟨H_cls^{eeg}, W_A⟩, ⟨H_cls^{eye}, W_A⟩)`, `W_A ∈ R^{d_e}`. (Eq. 6)
3. Fused: `H = μ_eeg · H_cls^{eeg} + μ_eye · H_cls^{eye}`. (Eq. 7)
4. Linear classifier `C_f` on `H` → prediction `y_m = C_f(F(x_eeg, x_eye))`. (Eq. 8)
5. Loss: **cross-entropy** `L_m = -Σ ŷ_i log y_m_i`. (Eq. 9)

---

## Part 3 — Emotional Prompt Tuning (Section IV-A4) — only for single-modality from a multimodal-trained model

> Used ONLY in the V-B unimodal-from-multimodal setting. Skip if training a modality directly.

1. Train the full MAET on multimodal inputs first.
2. **Freeze the entire backbone.**
3. Prepend learnable prompts `P_i ∈ R^{p × d_e}` to feature embeddings at **each transformer layer**:
   `[Ẽ_{i+1}, _] = TL_i([Ẽ_i, P_i])`. (Eq. 10)
4. After all layers, **mean-pool** over EEG (or eye) embeddings, then classifier `C_eeg` (or `C_eye`).
5. Tune **only** the prompts + that classifier; backbone stays frozen.

---

## Part 4 — Domain-Adversarial Training (Section IV-A5) — only for cross-subject (LOSO)

> Used ONLY in cross-subject experiments (V-C). NOT used in subject-dependent runs.

1. Domain classifier `C_d`: two linear layers with **GELU** between them; predicts subject/domain (K domains).
2. **Environment Label Smoothing (ELS)** on domain label `d`: (Eq. 11)
   - `d̂(i) = γ` if `d(i)=1`, else `(1-γ)/(K-1)`.
   - Annealing: `γ = 1 - ((K-1)/K) · (t/T)`, `t` = current step, `T` = total steps.
3. Domain loss: `L_d = -Σ d̂_i log C_d(F(x_i))`. (Eq. 12)
4. **Gradient Reversal Layer (GRL)** between `F` and `C_d`: identity forward, reverses gradient backward.
5. Total loss: `L = L_eeg - λ L_d`. (Eq. 13)
   - `λ = 2/(1 + e^{-10 t/T}) - 1`, ramps 0→1 over training.
- Paper note: MAET-without-AT scored nearly as high (40.69% vs 40.90%), so AT helps only marginally.

---

## Part 5 — Hyperparameters (Section V-A)

| Item | Value |
|---|---|
| Adaptive transformer blocks `La` | **2** |
| Mixture transformer blocks `Lm` | **1** |
| Views `v` (multi-view embedding) | **5** |
| Attention heads `h` | **4** |
| Embedding dim `d_e` | tuned in **{32, 64}** |
| Batch size (subject-dependent) | **64** |
| Batch size (cross-subject) | **256** |
| Optimizer | **AdamW** |
| Learning rate | tuned in **{3e-5, 1e-4, 3e-4}** |
| Weight decay | tuned in **{1e-4, 1e-2, 1e-1}** |
| Prompt length `p` | **1 or 2** |
| Domain-adversarial training | cross-subject **only** |
| Emotional prompt tuning | V-B unimodal-from-multimodal **only** |

**[UNDERSPECIFIED] (not in paper, you must choose/search):** number of epochs, LR schedule shape, warmup, dropout rates, weight init, early-stopping criterion, FFN hidden width, gradient clipping, random seed handling.

---

## Part 6 — Evaluation protocol

### 6a. Subject-dependent (the 71.28% / 58.11% numbers) [V-B]
1. Build **one model per subject**.
2. Merge that subject's data across **all 4 sessions**.
3. **4-fold cross-validation**, folds defined as in Fig. 1 (each fold = 5 clips per session, emotions balanced).
   - This is **clip-level 4-fold CV, NOT LOSO**. (This is the crux of your reproducibility note.)
4. Report **average over the 4 folds**, then average over subjects.
5. Headline results to reproduce: EEG-only total-band **58.11%**; multimodal **71.28%** acc / **69.16%** F1.

### 6b. Cross-subject [V-C]
- **LOSO**: train on 19 subjects, test on the held-out one; repeat ×20; average. MAET = 40.90%.

### 6c. High/low-induced filtering experiment [V-F1]
- Threshold: keep clips with continuous-label intensity **> 50%**.
- **LDS is NOT applied** in this experiment specifically.

---

## Part 7 — Build/run order (suggested)

1. Implement preprocessing → cache 310-dim EEG DE + 33-dim eye features per (subject, window).
2. Implement LDS smoothing (flag-controlled, off for the filtering experiment).
3. Implement Multi-View Embedding → tokens → Adaptive(×2) → Mixture(×1) → attention fusion → classifier.
4. Subject-dependent 4-fold CV loop, AdamW, cross-entropy, z-scored inputs.
5. Sweep `d_e ∈ {32,64}`, lr ∈ {3e-5,1e-4,3e-4}, wd ∈ {1e-4,1e-2,1e-1}.
6. Add GRL + domain classifier + ELS only when you switch to LOSO.
7. Add emotional prompt tuning only for unimodal-from-multimodal.

---

## Known gaps that block exact reproduction (consolidated)
- LDS parameterization (Part 1a step 6).
- Epochs, LR schedule, dropout, init, early stopping (Part 5).
- FFN hidden dims and exact LayerNorm/residual placement (Part 2c/2d).
- Exact eye-feature list beyond pupil DE+mean+std (Table II referenced, 21 features not enumerated in body text).
These omissions are consistent with the ~13–18pp gap between the paper's 71.28% and an honest leak-free baseline.
