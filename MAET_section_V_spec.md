# Section V (Experimental Results) — Replication & Validation Spec

> Section V is mostly **results**, not method. This doc splits it into:
> (A) procedures/setups you actually need to replicate, and
> (B) every reported number, as validation targets.
> Tags point to the subsection. Items marked **[FINDING]** are observations to confirm, not steps.
> **[UNDERSPECIFIED]** = not given in the paper.

---

# PART A — Replicable procedures in Section V

## A1. Implementation details (V-A)
Already covered in the Method spec; repeated here as the canonical list.

| Item | Value |
|---|---|
| Adaptive blocks `La` / Mixture blocks `Lm` | 2 / 1 |
| Views `v` | 5 |
| Heads `h` | 4 |
| Embedding dim `d_e` | tuned {32, 64} |
| Batch size (subject-dependent / cross-subject) | 64 / 256 |
| Optimizer | AdamW |
| LR | tuned {3e-5, 1e-4, 3e-4} |
| Weight decay | tuned {1e-4, 1e-2, 1e-1} |
| Prompt length `p` | 1 or 2 |
| Domain adversarial training | cross-subject ONLY |
| Emotional prompt tuning | used ONLY in V-B (single-modality) |
| Otherwise | MAET trained directly on EEG with cross-entropy |

## A2. Subject-dependent protocol (V-B)
1. One model **per subject**.
2. Merge that subject's data across **all 4 sessions**.
3. Partition into **4 folds** (folds as in Fig. 1), run **4-fold CV**.
4. Inputs **z-score normalized**.
5. Report average of 4-fold CV (then average across subjects).
- This is **clip-level 4-fold CV, NOT LOSO** — the source of the reproducibility gap.

## A3. EEG band experiment (V-B1)
- Train/eval separately on **each of the 5 bands** (delta, theta, alpha, beta, gamma) AND the **total band**.
- Baselines compared, all under identical conditions:
  **KNN (K=1), HCNN, RGNN, Transformer, GCNCA, MAET**.
- Note: RGNN's EmotionDL algorithm is **NOT** implemented here.

## A4. Eye-movement experiment (V-B2)
- Use the **33-dim** eye features.
- Only **KNN vs MAET** compared (other baselines can't handle eye features).

## A5. Multimodal experiment (V-B3)
- Baselines: **KNN, BDAE, ETF, VigilanceNet, MAET**.
- For **KNN only**: concatenate EEG + eye → **343-dim** vectors.
- MAET uses the attention fusion from IV-A3 (not concatenation).

## A6. Cross-subject protocol (V-C)
1. **LOSO**: train on 19 subjects, test on held-out subject.
2. Repeat for all 20, average.
3. Extra baseline beyond defaults: **CLISA** (subject-invariant contrastive method).
4. Uses domain-adversarial training (Part 4 of Method spec). Also run a **MAET-without-AT** ablation.

## A7. Continuous-label filtering experiment (V-F1)
1. Compute per-clip mean intensity (average over 20 subjects' continuous labels).
2. **Threshold = 50%**: keep clips with intensity > 50% ("high-induced"); drop the rest.
3. **LDS is NOT applied** in this experiment (turned off to compare data quality directly).
4. Compare each method's accuracy/F1 **filtered vs unfiltered**.

## A8. High/low-induced binary classification (V-F2)
- Reframe as **binary**: is a sample high-induced or low-induced?
- Run **per subject, per emotion** (6 emotions, neutral excluded).
- MAET only.

## A9. Emotional-intensity regression (V-F3)
- **Regression** head instead of classification.
- Loss: **MSE**. Metrics: **RMSE** and **Pearson Correlation Coefficient (PCC)**.
- **Important change:** for EEG inputs in *this* experiment, replace the multi-view embedding
  module with a **linear transform = a linear layer + ReLU** (it worked better for regression).
- Methods compared: SVR, HCNN, RGNN, Transformer, GCNCA, MAET.

---

# PART B — Validation targets (every reported number)

## B1. EEG-only, MAET, subject-dependent (V-B1)
- Best single-setting accuracy: **58.11%** (total band).
- [FINDING] gamma > beta > alpha > theta > delta; band frequency positively correlated with accuracy.
- [FINDING] gamma best isolated band; total band best overall.
- [FINDING] GCNCA wins on low-frequency bands; MAET wins on high-frequency bands.

### EEG confusion matrix, MAET (Fig. 4a) — per-emotion diagonal accuracies
- Surprise 73.57%, Fear 66.78%, Anger 53.95%, Neutral 59.91%, Sad 51.90%, Disgust 45.85%, Happy 52.68%.
- [FINDING] happy→often misclassified as surprise; neutral→confused with sad; sad↔anger mutually confused.

## B2. Eye-only (V-B2)
- MAET accuracy **50.31%**, F1 **47.10%**. KNN accuracy **36.01%**.
- [FINDING] eye strong on neutral & fear; weak (<40%) on happy & disgust; 27.53% of happy→anger.

## B3. Multimodal (V-B3)
- **MAET: 71.28% acc / 69.16% F1** (best).
- ETF second: **65.30%**. VigilanceNet third: **62.93%**.
- Multimodal confusion (Fig. 4c) highlights: **Fear 82.41%** (highest of all).
- [FINDING] vs EEG-only: happy 52.68→59.77 (+7%); sad +21.70; fear +15.63; anger +14.87.

## B4. Cross-subject LOSO (V-C, Table V)
- **MAET: 40.90% acc / 38.85% F1** (best).
- **MAET without AT: 40.69%** (second) — AT helps only marginally.
- GCNCA lowest std (acc std 3.94%, F1 std 3.65%).
- [FINDING] all methods ~20% worse than subject-dependent; deep > KNN.

## B5. Filtering high-induced data (V-F1, Table VI + Fig. 8)
- [FINDING] big accuracy/F1 jump for all methods when using filtered (high-induced) data.
- Per-emotion gains from filtering: **anger +7.52%, disgust +8.42%, fear +4.7%**.
- Slight DROPS for happy, surprise, sad (they take longer to evoke → less data after filtering).

## B6. High/low-induced binary classification (V-F2, Fig. 9)
- Mean accuracy **75.33%**, mean F1 **74.47%** across the 6 emotions (no big per-emotion differences).

## B7. Intensity regression (V-F3, Table VII)
- RMSE clustered around **~0.24** across methods; MAET RMSE **0.2358** (best/lowest).
- Best PCC **slightly over 0.3**; MAET PCC **0.3015**; Transformer PCC **0.3167** (highest).

## B8. Neural signatures & eye stats (V-D, V-E) — [FINDING] only, no training
- EEG: happy→high temporal beta/gamma; surprise→very low DE all bands; sad/anger→low gamma temporal;
  disgust→lowest occipital; fear→high frontal (esp. delta/theta); neutral→strong alpha parietal/occipital.
- Eye: pupil diameter most discriminative; fear largest pupil, neutral smallest; neutral longest fixation;
  fear largest dispersion-of-X, neutral smallest.

---

## Cross-check notes
- 71.28% (multimodal) and 58.11% (EEG total band) are the two headline numbers to target.
- If your honest leak-free baseline sits ~53%, the gap concentrates in: the undisclosed LDS step,
  the 4-fold (clip-level, not LOSO) protocol, and unstated training schedule — none of which V resolves.
- Nothing in Section V adds a *new* training procedure beyond V-A except: the regression head swap
  (A9: linear+ReLU replaces multi-view embedding) and the LDS-off rule for filtering (A7).
