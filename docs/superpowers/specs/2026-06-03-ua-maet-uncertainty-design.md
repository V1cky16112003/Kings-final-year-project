# UA-MAET — Uncertainty-Aware Multimodal Emotion Recognition (Design Spec)

| | |
|---|---|
| **Project** | Final Year Project — Multimodal Emotion Recognition (EEG + Eye) |
| **Author** | Vignesh Ram Sivakumar (K25033735), King's College London |
| **Supervisor** | Helen Yannakoudakis |
| **Phase** | Phase 2 — novel contribution (builds on the completed Phase-1 MAET replication) |
| **Date** | 2026-06-03 |
| **Status** | Draft for review — accuracy-gated (Phase A probe → full build) |

---

## 1. Motivation & framing

Phase 1 produced a **faithful, leak-free replication of MAET on SEED-VII at 52.46% ± 11.58%** (subject-dependent, clip-level 4-fold CV). The investigation proved the gap to the paper's reported 71.28% is **structural / reproducibility-related**, not a hyperparameter problem: even an *oracle* that cheats by picking the best HP per fold on the test set caps at **63.22% < 71.28%**. Two empirical facts from Phase 1 drive this design:

1. **Intensity filtering was the dominant lever** (+~14 pts on subject 1). Keeping only windows with continuous emotion-intensity > 50% (a hard threshold discarding ~57% of data) is what separates a weak result from a strong one.
2. **Between-subject variance is enormous** (~25% on the worst subject to ~76% on the best). The mean accuracy hides a story about *which windows and which subjects the model can and cannot trust.*

These two facts are exactly what **uncertainty-aware modelling** exists to exploit. This project therefore makes **principled uncertainty (data-level *and* model-level) the headline contribution**, with cross-dataset transfer and a rigorous evaluation framework as supporting threads.

**Honest stance on accuracy (stated up front, by design):** raw top-1 accuracy on SEED-VII is capped by the structural ceiling above. We do **not** target 71.28%. We target (a) matching/beating the hard-filter baseline on raw accuracy, (b) the most credible raw-accuracy lever — a **GNN EEG encoder**, (c) large, legitimate gains in **accuracy-at-coverage** via selective prediction, and (d) **calibration** and **cross-dataset transfer** quality. When accuracy is provably capped, rigor and a portable novel method are what earn a distinction.

### Locked decisions (from brainstorming)
- **Spine:** uncertainty-aware MER (data + model level).
- **Datasets:** SEED-VII (primary) → transfer to **DEAP** (+1). A 3rd dataset / personality (PhyMER) is an optional later extension, out of scope here.
- **Uncertainty mechanism:** **Evidential (Dirichlet) head for aleatoric + MC-Dropout for epistemic** (Approach A). Deep Ensemble (Approach B) is implemented only as an uncertainty-quality upper-bound baseline.
- **Code isolation:** Phase-1 code (`src/models/maet/`, `train_maet.py`, its configs and results) is **never modified**. All new work lives in a new folder and imports MAET encoders read-only.

---

## 2. Architecture (Section 1, approved)

**Working name: UA-MAET.** It wraps the derisked MAET per-modality encoders with new uncertainty machinery.

```
EEG (B,310) ─► EEG encoder  ─► z_eeg, CLS_eeg ─► Reliability head_eeg ─► r_eeg ∈ [0,1]
               (MAET MultiView + Adaptive Tf)                              │
Eye (B,33)  ─► Eye encoder  ─► z_eye, CLS_eye ─► Reliability head_eye ─► r_eye ∈ [0,1]
               (MAET MultiView + Adaptive Tf)                              │
        [CLS_eeg, CLS_eye] + (r_eeg, r_eye) ─► Confidence-weighted Fusion ─► z_fused
                                                                            │
                                                       Evidential (Dirichlet) head
                                                                            │
        evidence e (B,7) → α = e+1 → probs = α/S,  S = Σα
        • logits  = log α              (keeps train loop / early-stopping loss-compatible)
        • u_data  = K / S              (aleatoric — Dirichlet vacuity, single pass)
        • u_model = Var over T MC-Dropout passes (epistemic, inference only)
```

**Components**
- **Encoders:** reuse MAET's `MultiViewEmbedding` + Adaptive Transformer per modality (exact-match, derisked). Dropout layers remain *active at inference* to enable MC-Dropout.
- **Reliability heads (new):** small per-modality MLP on the pooled/CLS embedding → sigmoid → `r ∈ [0,1]`.
- **Confidence-weighted fusion (new):** mirrors the logic of `CrossModalAttentionFusion` (modality-dropout retained), but each modality's attention contribution is scaled by its reliability `r`. Low `r_eeg` ⇒ fusion leans on eye.
- **Evidential head (new):** Dirichlet output on `z_fused`. EDL gives single-pass aleatoric; its vacuity is also a single-pass epistemic proxy (free EDL-vacuity vs MC-Dropout ablation).
- **GNN slot (config flag `eeg_encoder: {maet | gnn}`):** swap MAET's embedding for `DynamicGraphEncoder` over the 62-channel structure. **Promoted to a core experiment** (best raw-accuracy lever), but still a toggle so it never blocks the spine.

**Interface (keeps the training loop swappable)**
- Core refactored to `forward(modalities: dict[str, Tensor]) -> dict`, with a thin backward-compatible `forward(eeg=…, eye=…)` adapter so SEED-VII code is untouched. DEAP passes `{"eeg": …, "peripheral": …}`.
- Returned dict: `{logits, probs, evidence, alpha, u_data, u_model, r_eeg, r_eye}`.

---

## 3. Training objective (Section 2, approved)

Total loss: **`L = L_EDL(weighted) + λ_rel · L_rel`**

1. **Evidential classification loss `L_EDL`** — Bayes-risk loss on the Dirichlet `α` + a KL regulariser penalising misleading evidence, with **`λ_KL` annealed 0→1 over the first ~10–50 epochs** for stability. `probs/logits` derived from `α`, so val-accuracy early-stopping is unchanged.
2. **Reliability supervision `L_rel`** (novel data/aleatoric piece) — SEED-VII `continuous_labels/{sid}.mat` per-window intensity ∈ [0,100]% → normalise to target `t ∈ [0,1]`; `L_rel = BCE(r_eeg, t) + BCE(r_eye, t)`. Same modality-agnostic target for both heads.
3. **Soft-weighting of the classification loss** (accuracy lever, replaces the hard filter) — weight each window's classification term by `w_i = t_i` instead of dropping windows below a threshold. Keeps all windows, emphasises high-evocation ones. **Headline ablation:** hard filter (Phase-1) vs soft-weight (new).

**Epistemic at inference (no training change):** keep dropout active, run `T ≈ 20–50` stochastic passes, average `probs` (predictive mean), take variance/entropy as `u_model`. Powers selective prediction and the per-subject uncertainty-vs-accuracy figure.

---

## 4. Transfer protocol (Section 3a)

- **DEAP prep:** Differential-Entropy features per channel×band (32ch × 5 = 160-dim) + peripheral features (EDA/GSR, BVP). Labels = binary valence and binary arousal (median split — standard DEAP protocol). Protocols: subject-dependent k-fold + leave-one-subject-out (LOSO).
- **Transfer mechanism:** SEED-VII *has* intensity → train reliability heads + fusion gating there. DEAP has *no* intensity → (i) transfer the reliability/fusion modules and re-fit only the input projection + EDL head on DEAP. Compare against (ii) DEAP-from-scratch and (iii) DEAP without any reliability head.
- **Claim under test:** a reliability estimator learned where intensity ground-truth exists transfers to a dataset where it does not, improving accuracy and/or calibration. This turns the Phase-1 intensity-filtering discovery into a **portable method**.

---

## 5. Evaluation framework (Section 3b)

- **Accuracy & macro-F1** — per-fold, per-subject, reported as mean ± std (directly comparable to the Phase-1 52.46% ± 11.58%).
- **Calibration** — ECE, Brier score, reliability diagrams. Compared against the softmax baseline.
- **Selective prediction** — risk–coverage curve, AURC, accuracy@{70, 80, 90}% coverage (abstain on most-uncertain windows).
- **Subject-agnostic** — LOSO cross-subject results; **headline figure** = scatter of per-subject epistemic uncertainty vs per-subject accuracy (tests "the model knows which subjects it is bad at").
- **Cross-dataset** — SEED-VII→DEAP transfer metrics (accuracy + calibration deltas).

---

## 6. Experiment & ablation matrix (Section 3c)

**Baselines**
- MAET (Phase-1 replication, 52.46%).
- MAET + hard intensity filter.
- Softmax head + MC-Dropout (Approach C — uncertainty without EDL).
- Deep Ensemble + heteroscedastic head (Approach B — uncertainty-quality upper bound).

**Ablations**
- ± reliability supervision (`L_rel`).
- soft-weight vs hard filter.
- ± reliability-gated fusion.
- EDL head vs softmax head.
- MC-Dropout `T` sweep.
- **EEG encoder: MAET embedding vs GNN (`DynamicGraphEncoder`)** — core.
- ± transfer (SEED-VII→DEAP).

**Execution stages with accuracy gate (A100 / SLURM):**
- **Phase A — accuracy probe (go/no-go, ~1–2 days).** On ~4 SEED-VII subjects spanning the performance range (using the known per-subject baselines in `runs/maet_full_filtered/results.json`), test the two raw-accuracy levers against the matched 52.46%-config baseline: **(i)** soft-weighting (reuses the imported, unmodified MAET model with new loss weighting), **(ii)** GNN EEG encoder (minimal MAET + `DynamicGraphEncoder` variant), **(iii)** both combined. **Gate:** if (i)/(ii)/(iii) beats the matched per-subject baseline → proceed to Phase B. If none does → reassess before investing weeks (broaden to the acc@coverage/calibration gate, or revise the levers). The probe lives entirely in the new folder; Phase-1 code stays untouched.
- **Phase B — full build (only if Phase A clears the gate):** SEED-VII core (reliability head + EDL head + confidence-weighted fusion + MC-Dropout) → DEAP transfer → ensemble baseline + remaining ablations last.

---

## 7. Expected outcomes (honest)

| Lever | Expected effect on raw top-1 | Confidence |
|---|---|---|
| Soft-weighting vs hard filter | match → +a couple pts (uses ~2.3× more data) | uncertain |
| Reliability-gated fusion | 0 → +a few pts (only when a modality is noisy) | situational |
| MC-Dropout averaging | +0.5–1.5 pts | small, ~free |
| GNN EEG encoder | +several pts (per SEED GNN literature) | best raw bet |
| Selective prediction | large **acc@coverage** gains, not raw | reliable, coverage-conditioned |
| Calibration / transfer | 0 raw accuracy — rigor/novelty | n/a |

Raw top-1 is capped by the proven ~63% structural ceiling; we report it honestly and let the contribution rest on calibration, selective prediction, and transfer.

---

## 8. Code isolation & reuse map

**New (own folder — Phase 1 untouched):**
```
src/models/ua_maet/
├── __init__.py            # exports UAMAET, build_ua_maet
├── ua_maet.py             # wraps imported MAET encoders + new heads/fusion
├── reliability_head.py    # per-modality reliability MLP
├── confidence_fusion.py   # reliability-gated fusion
├── evidential_head.py     # Dirichlet head + EDL loss
└── mc_dropout.py          # epistemic inference wrapper
train_uamaet.py            # new training script (train_maet.py untouched)
configs/ua_maet_seed_vii.yaml
configs/ua_maet_deap.yaml
scripts/train_uamaet.slurm
data/deap_prep.py          # DEAP feature extraction (DE + peripheral)
```
**Reused read-only (imported, never edited):** `src/models/maet/` (encoders), and — as reference logic only, re-implemented in the new folder — the existing `fusion.py`, `uncertainty.py`, `graph_encoder.py`. The mismatched `dams_gct.py` scaffold is superseded.

---

## 9. Risks & mitigations

- **EDL miscalibration / unstable training** → KL annealing; cross-check against the ensemble baseline; fall back to softmax+MC-Dropout if EDL underperforms.
- **Reliability head overfits tiny filtered val sets** → train soft-weighting on the *full* dataset, never on the filtered subset.
- **DEAP montage/label mismatch breaks transfer** → transfer at the *module* level (reliability + fusion) and re-fit the input projection + head; do not attempt raw EEG-feature transfer.
- **Compute blow-up** (20 subjects × 4 folds × 2 datasets × ablations) → staged schedule; ensemble + GNN run last.
- **Scope creep** → personality/PhyMER and uncertainty-guided augmentation are explicitly out of scope for this spec.

---

## 10. Out of scope (possible later extensions)
- Personality-conditioned MER (requires PhyMER) — the rarest angle in the brief, deferred to keep the uncertainty spine focused.
- Uncertainty-guided data augmentation.
- A 3rd dataset for a full multi-dataset benchmark.

---

## 11. Success criteria
0. **Accuracy gate (Phase A, go/no-go):** the GNN encoder and/or soft-weighting beats the matched per-subject 52.46%-config baseline on the probe subjects, *before* the full system is built.
1. UA-MAET runs full SEED-VII 4-fold under the exact Phase-1 protocol and reports acc/F1 with mean ± std.
2. Soft-weighting matches or beats the hard-filter baseline on raw accuracy (or the negative result is cleanly characterised).
3. EDL/MC-Dropout is **better calibrated** (lower ECE) than the softmax baseline.
4. Selective prediction shows **acc@80% materially above full-coverage accuracy**.
5. Per-subject epistemic uncertainty **correlates** with per-subject accuracy (significant negative correlation).
6. Reliability transferred SEED-VII→DEAP **improves DEAP accuracy and/or calibration** vs no-reliability.
7. GNN-encoder variant quantified against the MAET-encoder variant on raw accuracy.
