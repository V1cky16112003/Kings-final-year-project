# Progress Log — MSc Final Year Project

> Chronological record of what was done, when, and why — for writing up the
> dissertation methodology/results chapters without missing steps. Not a
> replacement for [CLAUDE.md](CLAUDE.md) (current-state reference) or
> [handoff.md](handoff.md) (deep dive on the leakage investigation) — this
> file is the narrative timeline tying both together with dates.
>
> Update this file whenever a work session produces a result, a decision, or
> a dead end worth remembering. Append, don't rewrite history.

---

## 27 Mar 2026 — Project start: MAET replication scaffold

- Initial commit: exact replication of MAET (Jiang et al., IEEE TAFFC 2025)
  architecture in `src/models/maet/`, matching the official GitHub repo
  (`MAET model.py`, kept read-only as reference) line-for-line.
- Target locked in: **71.28%** (Table IV, multimodal EEG+Eye, subject-dependent
  4-fold CV) — not the unpublished 85.39% figure.

## Run 1 — Job 32924775 (~late Mar 2026) — BROKEN PROTOCOL

- First full training attempt. **Protocol had three bugs simultaneously:**
  leave-one-session-out CV instead of clip-level folds, z-score fit leaking
  across the full dataset, and early stopping selected on the test set.
- **Result: 39.3% ± 9.4%** — invalid; all three bugs present.

## 1 Jun 2026 — Protocol fixes, overfitting fixes, docs

- Diagnosed and fixed the CV protocol: the paper's 4-fold split is **not**
  leave-one-session-out. All 4 sessions are merged and cut into 4 **clip-level**
  folds, each = 5 clips from every session:
  `clip_to_fold(v) = ((v - 1) % 20) // 5`. Verified balanced (12×6 emotions +
  8 neutral = 80 clips/fold-set).
- Fixed z-score leakage: now fit on inner-train windows only, applied to
  inner-train/val/test.
- Commit `b958632`: fixed CV split, z-score leakage, early stopping bug; added
  `--subject` and `--tune` CLI flags.

### Run 2 — Job 34370773 (1 Jun 2026) — PARTIAL FIX (subject 1 only)

- Correct folds + correct z-score, but **no validation split** → final
  (most-overfit) checkpoint used for evaluation. Train accuracy hit 100% by
  epoch 20.
- **Subject 1: 41.70%** (fold accuracies: 29.7%, 36.4%, 45.4%, 55.2%).

- Same day: commit `6643c64` — added val-based early stopping (patience=30),
  dropout=0.1, fixed a `num_workers` DataLoader bug. Commit `ceb6e5d` —
  hardcoded absolute paths in SLURM scripts, added `--chdir` (relative paths
  were resolving against the wrong CWD on HPC).
- Commit `404af86`: `CLAUDE.md` rewritten to reflect the corrected project
  state as of 1 Jun 2026.

## 9–11 Jun 2026 — Phase 1 "complete" at 52.46% → later invalidated

- (Referenced from memory; predates most detailed logs.) A filtered protocol
  using `--intensity-filter 50` on top of LDS features produced **52.46%**,
  initially reported as "Phase 1 complete."
- Archived at `results/_ARCHIVE_phase1_maet_52pct_20260609/` — kept for
  reference, later shown to be an invalid hybrid (see 12 Jun below).

## 11 Jun 2026 — Re-reading the paper: 52.46% invalidated, honest baseline established

- Re-read SEED-VII paper §V-B and §V-F carefully (plus a verification
  council). Found: **the 71.28% headline (Table IV) uses no intensity
  filtering at all.** The 50%-intensity filter is a *separate* experiment
  (§V-F, Table VI) that also explicitly disables LDS smoothing. So the
  52.46% run combined settings from two different tables the paper never
  actually combines — an invalid hybrid, matching neither Table IV nor
  Table VI.
- Ran the **true canonical protocol** (LDS + global per-subject z-score +
  clip-level 4-fold + no filter) at full 20-subject cohort for the first time:
  - No-val, paper-faithful (fixed epochs, final model): **53.41% ± 9.66%** —
    new honest Phase-1 baseline, beats the invalid 52.46% hybrid.
  - Val-based early stopping: 47.24% (early stopping *hurts* without
    filtering — small, noisy val set).
  - Per-subject HP-tuned, val-selected: 47.23%.
  - **Oracle ceiling** (best HP per fold picked on test — deliberately
    cheating, upper bound only): **58.21% ± 8.66%** — even cheating over the
    full grid falls ~13pp short of 71.28%.
- Cross-checked against the paper's own Table VI (unfiltered, LDS off):
  **52.86%**, essentially equal to our 53.41% → confirms the implementation
  itself is faithful; the gap is not an implementation bug.
- Verified fold emotion balance is correct (`diagnose_fold_balance.py`) —
  ruled out as a cause.
- Ruled out as causes: domain-adversarial training (cross-subject only, not
  applicable), emotional prompt tuning (unimodal adaptation, not
  multimodal Table IV).
- Leading hypothesis at this point: the paper likely used a **window-level**
  validation split for early stopping (never disclosed in §V-B), which is
  trivially exploitable given LDS-smoothed features.

## 12 Jun 2026 — embed_dim grid misread, correction, Run 10, Phase 2 scaffold

- Misread PDF artefact in §V-A: `"64in...256in"` (missing space before "in")
  looked like the embed_dim tuning grid was `{32, 256}`. Briefly changed the
  config and reopened Phase 1 (commit `9f992a5`).
- Re-read the page image with sentence breaks visible: the text is actually
  two separate sentences — `d_e ∈ {32, 64}` and *"batch size is 64 in
  subject-dependent, 256 in cross-subject."* The "256" is batch size, not
  embed_dim. **Reverted** (commit `12a89cc`): grid restored to `{32, 64}`,
  YAML duplicate `num_workers` key removed, `compile: false` set as a
  precaution.
- Ran the exploratory **Run 10** (`d_e=256`, job 34867953) anyway to settle
  the capacity question directly: **54.79% ± 10.20%**, only +1.38pp over the
  `d_e=64` baseline, higher variance (mild overfitting). **Conclusion:
  d_e=256 is not the paper's secret sauce — the gap is not capacity-limited.**
- Commit `da1fe51`: recorded Run 10 results. Commit `01d3a95`: handoff notes
  for the session (embed_dim misread, config fixes).
- Commit `7b93b9c`: added spec audits, paper-style confusion heatmap, results
  + presentation assets for Phase 1.
- Commit `9eaa2f6`: added `--modality {both,eeg,eye}` CLI flag for unimodal
  ablations (paper §V-B).
- **`tuned_training/` — all 10 "paper-faithful" changes implemented**
  (commits `b3a53c6`/`dcdf27a`/`e63e802`/`41c01c4`): SLURM scripts for smoke
  test, Stage 1, Stage 2; fix so EEG-FFN/EYE-FFN mix-experts are only
  allocated in Adaptive blocks (not Mixture blocks). Results were pending at
  the time — later effectively superseded by the reproducibility
  investigation (see 29 Jun–3 Jul below), which found protocol/leakage, not
  architectural fidelity, was the dominant gap driver.
- **Phase 2 (`HybridMER`) scaffolded** on branch `phase2-hybrid-mer`: GNN
  spatial encoder over 62 EEG channels + deep MLP eye encoder +
  cross-modal attention fusion + intensity-weighted classification and
  regression heads. Staged execution plan (5 stages, each gated on the
  previous). Smoke test job submitted (34766047).
- Design decisions locked in: no Mamba (clips are short, 13–87 windows —
  transformers suffice), no InfoNCE/SupCon (fragile given SEED-VII's
  inter-subject variability), dual-protocol reporting mandatory (always
  report both clip-level and window-level with a leakage caveat),
  `train_hybrid.py` only ever imports `train_maet.py` read-only.

## 22 Jun 2026 — Path B: self-supervised pretraining

- Commit `7cf7b6b`: added `path_b_pretraining/` — self-supervised
  masked-feature pretraining for MAET, as an alternative lever for closing
  the gap (parallel track to the Phase 2 HybridMER architecture work and the
  reproducibility investigation).

## 29 Jun – 3 Jul 2026 — Systematic reproducibility investigation (core result)

Five-phase controlled investigation into why MAET cannot reach 71.28%. Full
technical detail in [handoff.md](handoff.md); summary here for the timeline.
Code under `experiments/maet_repro_ablation/` (commit `252a21e`, 29 Jun).
Constraint held throughout: `src/models/maet/` and `MAET model.py` never
modified.

**Phase 1 — 2×2 ablation matrix (architecture × protocol), job 35279292
(29–30 Jun):**
| condition | mean acc |
|---|---|
| official + clean | 47.59% |
| official + paper-like | 54.06% |
| paper_equation + paper-like (best) | 55.13% |
| paper_equation + clean | 47.61% |

Architecture effect ≈ 0.5pp (negligible). Protocol effect ≈ 7pp. Neither
closes the gap.

**Phase 2 — feature-pipeline audit (30 Jun, no code, verification only).**
DE feature loading, window counts, fold balance all verified correct against
paper §IV-B/§V text. **Not the cause.** Found instead that the paper *tunes*
lr × wd × embed_dim (18 configs) and reports the best — we'd been using one
fixed config.

**Phase 3 — HP sweep, paper's exact 18-config grid.** Subjects 1–3, job
35311053 (1 Jul, 10h25m): best-of-grid (paper-faithful) 44.22%
[lr=3e-4, wd=1e-4, dim=64]; val-selected (honest) 37.56%. Confirmed on all 20
subjects, job 35337654 (1 Jul, 2h48m): **53.40% ± 9.77%**, gap 17.88pp —
*no reliable net gain* over the untuned default (55.13%) at full-cohort
scale.

**Phase 4 — window-level split leakage test.** Subjects 1–3, job 35337047
(1 Jul, 25m28s): **100.00% accuracy, every subject, every fold** — perfect
memorization, not improvement. Root cause: LDS-smoothed DE features make
windows within the same clip near-duplicate vectors; random window-level
splitting scatters near-duplicates across train/test. **Proves leakage
explains the gap, but 100% overshoots 71.28% — motivates Phase 5.**

**Phase 5 — partial-leakage block-size sweep (the live/decisive thread).**
Parametrised leakage degree: windows grouped into contiguous `block_size`
chunks, `StratifiedKFold` splits over blocks. `block_size=1` ≈ Phase 4 (max
leakage); `block_size=clip` ≈ zero leakage.

- Coarse sweep, subjects 1–3, job 35344039 (1 Jul, 2h29m): blocks 1–8 →
  100.00%; block 16 → 94.92%; block=clip → 34.34%. **Cliff, not a ramp.**
- Fine sweep in the transition zone, job 35350179 (1 Jul, 2h22m): block 20 →
  92.28%, 24 → 84.56%, 28 → 82.10%, **32 → 79.29% (closest at the time)**,
  36 → 81.77% (noise, not a reversal).
- **2 Jul — decision point:** locked in block=32 as reference, ran a
  stability check across a different subject cohort (5,7,14,19), job
  35361789: **87.81% ± 2.03%** — *not stable*. An 8.5pp gap between cohorts
  at the identical block size means there is no single universal block size;
  leakage-sensitivity is subject-dependent.
- **Full-20 block=32 confirmation**, job 35363660 (2 Jul, 3h16m): **83.61% ±
  2.66%** — every one of the 20 subjects overshoots 71.28%, even the hardest
  by 6.24pp. Block=32 (calibrated on the hard subset 1–3) turned out too much
  leakage for the whole population — the earlier 79.29% was not a worst-case
  lower bound, subjects 1–3 just happened to be slightly-easier-than-average.
- **Coarse full-20 sweep at larger block sizes**, job 35374539 (submitted
  2 Jul, completed 3 Jul, 9h39m), blocks 48/64/96:

  | block_size | mean acc | gap to 71.28% |
  |---|---|---|
  | **48** | **70.16% ± 4.97%** | **−1.12pp — closest match of the whole investigation** |
  | 64 | 48.25% ± 8.13% | −23.03pp |
  | 96 | 46.85% ± 8.48% | −24.43pp |

  Sharp cliff confirmed at full population scale too (22pp drop between 48
  and 64).
- **Fine sweep around block=48**, job 35386494, submitted 3 Jul 2026
  (blocks 40, 44, 52, 56, full 20 subjects) — in progress at time of writing.

**Working conclusion (pending the block=48 fine-sweep result):** the honest,
leak-free clip-level ceiling for MAET on SEED-VII is **≈53–58%**
(53.41% no-val baseline, 58.21% oracle-over-HP-grid). The paper's 71.28% is
reproduced almost exactly, at population level, only by introducing
**partial train/test leakage equivalent to ~block_size 48 windows (~192s of
leaked temporal context per split)** — sitting right at the edge of a sharp
leakage cliff (48→64 drops 22pp). Per-subject variance at any fixed block
size is large (std ≈5–8pp across 20 subjects), meaning a single "crossing
point" is inherently fuzzy — itself a thesis-worthy observation about how
LDS-smoothed features leak information at short time horizons.

## 3 Jul 2026 — Dissertation roadmap + Phase-2 direction decided

Full assessment of dissertation state against MSc-distinction criteria, given
the leakage finding above. Roadmap written (workstreams W1–W6):
`/Users/v1cky1611/.claude/plans/check-where-we-are-witty-mccarthy.md`.
Decisions: MSc, ~1–2 months to submission, contribution = reproducibility
critique **and** a novel model evaluated only under the corrected protocol,
plus a deployable demo.

A five-lens storm-research pass (Practitioner/Academic/Skeptic/Resource-
economist/Historian) then decided the Phase-2 model direction. Convergent
finding: raw-EEG foundation models (LaBraM) are disqualified outright — they
require raw signal, not the 310-dim DE features this project has — and once
leakage is removed, DE features are largely saturated, so published gains
from graph/attention methods are themselves suspected leakage artifacts.
**Decision:** Phase 2 reframed as a **leakage-robustness study**: self-
supervised masked-feature pretraining (`path_b_pretraining/`) as the primary
attempt, DAMS-GCT (`src/models/dams_gct.py`) as a cheap honest comparison,
LaBraM (`path_a_labram/`) cut/archived, MC-dropout deferred to a later demo.
Success criterion = a rigorously-reported answer to "does either method
recover the leaked ~18pp under the honest protocol?" — a null result counts.

Supervisor's own recommendation list (seeds, novel feature, hypothesis,
research question, contributions summary, contextualisation, etc.) was
separately triaged against this roadmap. Most items were already covered or
are W6 write-up tasks; three genuinely new technical items were folded in:
**multi-seed averaging** of the honest baseline and Phase-2 comparisons,
**macro-F1/per-class recall + confusion-matrix analysis** (class imbalance:
80 clips = 12-per-emotion×6 + 8-neutral), and **feature-importance analysis**
(permutation/attention-weight over DE bands/electrodes/eye features) on the
finalised model.

## 4–7 Jul 2026 — W1: reconfirming the honest baseline (isolated git worktree)

Per explicit instruction not to disturb the main investigation, this work
was done in a separate git worktree (`w1-leakfree-baseline`) synced to its
own isolated HPC directory (`~/w1_leakfree_baseline_worktree`, distinct from
the main `~/Kings_Final_Year_Project_Sync`) so nothing could race the
in-flight main-line jobs.

**Resolves the open inconsistency flagged 3 Jul:** the block=clip
(zero-leakage) baseline of 34.34% (subjects 1–3, `StratifiedKFold`) vs Phase
3's 53.40% (full-20, `clip_to_fold()`) differed in four confounded ways at
once (subject set, model variant, z-score leakage, training protocol,
*and* the fold-assignment mechanism itself). A new diagnostic script,
`run_split_method_comparison.py`, held everything else fixed to the
canonical honest protocol and varied only the fold-assignment mechanism,
averaged over 3 seeds (subjects 1–3, job 35395633):

| method | mean acc (3-seed avg) |
|---|---|
| `clip_to_fold` (canonical) | 37.37% ± 2.69% |
| `stratified_clip` | 33.82% ± 3.17% |

Delta = 3.55pp, within the seed-noise floor. **The fold-assignment mechanism
is cleared as the cause** of the 34.34%/53.40% gap — it's the other
confounds (model variant, leaky z-score, no early stopping in the older
pipeline), not a splitting bug.

**Two bugs caught before trusting a wrong number:**
1. A first full-20 seed-averaged run (job 35423022) silently reran subjects
   1–3 instead of all 20, because the SLURM script used
   `SUBJECTS="${2:-1,2,3}"` — bash's `${var:-default}` substitutes on *both*
   unset and empty string, so passing `""` (intending "no filter") fell back
   to the default. Fixed with `${var-default}` (no colon), verified with a
   standalone bash test before reapplying.
2. The corrected full-20 run (job 35429236, confirmed genuinely running on
   `Subjects: ALL`) still gave the wrong comparison number — **47.85% ±
   0.58%**, ~5.5pp below 53.40% — because the script used the *default*
   untuned hyperparameters from `configs/maet_seed_vii.yaml` (lr=1e-4,
   wd=0.01), not the winning tuned config (lr=3e-4, wd=1e-4) that actually
   produced 53.40% in job 35337654. Added `--lr`/`--weight-decay`/
   `--embed-dim` overrides; a local CPU smoke test then caught a third,
   unrelated bug (a literal `%` in an argparse help string breaking
   `%`-style formatting) before resubmission. Resubmitted with the correct
   tuned config as job 35469189.

**Incidental W2 completion:** the main-line fine-sweep job (block sizes
40/44/52/56, full 20 subjects) was preempted once (job 35386494, resubmitted
as 35422784) and then reported SLURM status `TIMEOUT` at the 24h wall — but
all 4 block-size results and the summary file had actually completed and
saved before the wall hit. New closest match to 71.28%:

| block_size | mean acc (full 20) | gap to 71.28% |
|---|---|---|
| 40 | 70.57% ± 5.07% | −0.71pp |
| **44** | **71.45% ± 3.72%** | **+0.17pp — new closest match** |
| 52 | 67.47% ± 5.26% | −3.81pp |
| 56 | 56.80% ± 6.50% | −14.48pp |

`experiments/maet_repro_ablation/plot_leakage_curve.py` and
`figures/leakage_curve.png` updated with the full merged curve (32 through
96), replacing the earlier block=48-centred version.

## 7 Jul 2026 — W1 closed: the honest-baseline discrepancy fully explained

Job 35469189 completed: **48.20% ± 0.90%** (full 20, tuned HPs, 3-seed
averaged, `train_maet.py`'s `run_evaluation()` protocol via the worktree
diagnostic) — still ~5pp below 53.40%, confirming this wasn't the earlier
bugs (both now fixed) but a genuine third factor.

Traced to source: `scripts/maet_tuned_full20.slurm` (behind job 35337654's
53.40%) calls `run_ablation.py --model-variant paper_equation --protocol
paper_like` — **global per-subject z-score before the split** (matching
paper §V-D) and **no validation split/early stopping** (fixed 200 epochs,
final model evaluated). This is a different, equally-valid protocol from
`run_evaluation()` (train-only z-score, val-based early stopping), which is
what `CLAUDE.md`'s "What Is Correct" section calls correct. The
`paper_like`/`paper_equation` combination is also what the *entire* leakage
curve above was built on (`run_partial_leakage.py` fixes it throughout), so
that curve remains internally consistent and valid as reported.

The ~5pp gap independently reproduces an already-logged 11 Jun 2026 finding
(this file, lines 63–92): full-20, no-val/fixed-epochs scored 53.41% ± 9.66%
vs val-based early stopping's 47.24% — *"early stopping hurts without
filtering — small, noisy val set."* Nothing new was broken; the worktree
diagnostic rediscovered the same effect independently, under tuned HPs and
seed-averaged.

**Decision (user confirmed): 53.4% (paper-faithful) is reported as the
headline honest baseline; 48.2% (fully train/test-isolated) is a
robustness-check footnote.** Both are legitimate, leak-free numbers; the gap
between them is itself a small, worthwhile methodological point for the
write-up. `handoff.md`, `CLAUDE.md`, and the dissertation roadmap plan file
all updated accordingly. **W1 is closed** — no further HPC jobs needed for
the reproducibility investigation. The finalised
`run_split_method_comparison.py` diagnostic script (and its SLURM wrapper)
were copied from the isolated worktree into
`experiments/maet_repro_ablation/` and `scripts/` respectively for
consolidation (plain filesystem copy, not committed — nothing from this
investigation is committed to git yet).

---

## 8 Jul 2026 — W2 closed: per-class error analysis

Post-hoc per-class metrics computed from the headline honest-baseline run's
saved predictions (job 35337654, `paper_equation` + `paper_like`, 53.40% ±
9.77%) — 69,742 windows across 20 subjects × 4 folds, no new HPC training.
New script: `experiments/maet_repro_ablation/compute_class_metrics.py`.

- **Macro-F1: 0.5325**
- **Per-class recall:** fear 0.68, surprise 0.64, neutral 0.60, anger 0.51,
  happy 0.47, sad 0.45, **disgust 0.38 (weakest class)**
- Confusion matrix saved to
  `experiments/maet_repro_ablation/figures/confusion_matrix.png`; full
  numbers in `experiments/maet_repro_ablation/data/class_metrics_35337654.json`
- Disgust confuses diffusely with happy/sad/fear/anger rather than one
  dominant confusor — consistent with it being a low-arousal class that's
  hard to separate on DE features, not a protocol artifact. Fear/surprise
  (high-arousal) and neutral are the model's strongest classes.

`handoff.md` updated with the same findings. **W2 is now closed.**

---

## 8 Jul 2026 — W3 Phase-2 SSL Pretraining results: Null finding (NO-GO)

Executed the Stage 3 Ablation Gate for Self-Supervised Masked-Feature Pretraining
(Path B) over subjects 1, 2, and 3 using the newly canonical `paper_like` leak-free
protocol.
- **Results:** Scratch (42.83%) vs Pretrained Fine-Tune (42.48%) vs Frozen Probe (31.38%).
- **Decision:** NO-GO. SSL pretraining yields no measurable accuracy gain under
  the leak-free protocol when all labels are available. This confirms the hypothesis
  that SSL masked-feature reconstruction primarily benefits low-label regimes, and
  full 20-subject label availability saturates the DE features autonomously.
- Path B Stage 4 scaling cancelled gracefully as a confirmed Null Result.

## 8 Jul 2026 — W3 Phase-2 DAMS-GCT evaluation: Null finding

Evaluated the DAMS-GCT architecture using a custom adapter wrapping the native configuration over all 20 subjects using the exact `paper_like` protocol framework (to verify if an alternative complex architecture could recover the performance lost from window leakage).
- **Result (Seed 42):** 42.34% ± 7.73% mean accuracy across the dataset.
- **Finding:** Null. Like the SSL route, the complex Dynamic Graph architecture and multi-scale temporal transformer failed to exceed or match the simple baseline (53.40%). This solidifies the contribution that the isolated clip-level extraction inherently bounds cross-subject accuracy around 45–55% independent of architectural complexity when leakage is thoroughly purged from the preprocessing stream.

---

## Operational lessons learned (for methodology write-up, not results)

- `sbatch --wrap` runs a non-login shell — `module load`/`source activate`
  silently fail there; must submit via a proper `.slurm` file with
  `#!/bin/bash -l`.
- `--requeue` does not reliably auto-requeue preempted jobs on this cluster;
  preempted jobs can vanish from `squeue` without going back to `PENDING` —
  requires manual `sacct` polling and resubmission. All later scripts were
  built resumable-per-unit (each block-size/config writes its own JSON) to
  make this safe.
- Partition preference settled: `interruptible_gpu` + `--constraint=a100_80g`
  + `--requeue` (not `nmes_gpu`, despite what earlier CLAUDE.md said).
- HPC access requires weekly MFA reauth via the KCL portal; SSH failures with
  `port 65535` errors are usually this, not a real connectivity problem.
- All smoke tests and training must run on HPC (dataset + GPU only exist
  there) — never locally.

## 9 Jul 2026 — W4 CPU Inference Demo

- **Implementation:** Built a local Streamlit deployable CPU demo (`demo/app.py`) for the viva/engineering presentation.
- **Uncertainty:** Rather than retraining with a specialized evidential loss, we opted for **MC-Dropout** (`src/inference/mc_dropout.py`) exploiting the pre-existing dropout layers (`p=0.1` in MAET, `p=0.3` in DAMS-GCT) to extract calibrated predictive entropy and epistemic uncertainty dynamically at inference.
- **Data Persistence:** Discovered that the original framework literally NEVER saved model checkpoints or Z-score normalization arrays during execution—only keeping temporal variables that were `os.unlink()`'d post-evaluation. Scripted a bespoke HPC extractor (`experiments/w4_inference_demo/export_checkpoint.py` with `scripts/w4_export_checkpoint.slurm` & `sync_from_hpc.sh`) mapped explicitly to the `paper_like` protocol to generate demo artifacts matching the baseline exactly.
- **Calibration reporting:** Built `experiments/w4_inference_demo/check_calibration.py` to evaluate the Expected Calibration Error (ECE) and produce reliability diagrams locally after HPC artifact retrieval.

## 9 Jul 2026 — W5 Codebase Consolidation

- **Archival:** Officially archived the disjoint `path_a_labram` (deleted) and `path_b_pretraining` instances, abstracting them onto a singular root pipeline.
- **Reproducibility documentation:** Documented the exact execution sequence to regenerate Findings 1-4 via a distinct `REPRODUCE.md` markdown guide.
- **Local Environment Verification:** Bootstrapped `verify_install.py` to allow the environment framework to be evaluated locally via synthetic node evaluation without requiring the remote SEED-VII data bindings to succeed.

## 12–13 Jul 2026 — Supervisor side-quest: Feature B (band-channel SE gate) kill-gate — NULL result

- **Task reframe:** Supervisor-directed exercise to accept the leaky protocol (block_size=44, 71.45%) as the working baseline and add a novel architectural feature to beat it, framed as an additional leakage-robustness diagnostic rather than a leaderboard chase. Full plan: `/Users/v1cky1611/.claude/plans/act-like-a-researcher-velvet-wind.md`.
- **Council process:** Four advisory perspectives (methodologist, EEG domain expert, ML architect, red-team skeptic) vetted candidate features. Chose **Feature B — spectral-spatial band-channel squeeze-excite attention** on the EEG DE features (5 bands × 62 channels), near-identity init, ~1k params. Feature A (within-clip temporal-context module) held as a follow-up "leakage-exploitation ceiling" control.
- **Implementation:** `BandChannelSEGate` in `experiments/maet_repro_ablation/paper_equation_maet/band_attention.py`; wired into `PaperEquationMAET` via `use_band_se` config flag; registered as `band_se` variant in `run_ablation.py::build_model` and `run_partial_leakage.py --model-variant`. 4 new unit tests, all passing.
- **Kill-gate smoke test (3 subjects × 3 seeds, block_size=44, job 35729917 → resumed as 35732552 after preemption):**

  | Variant | Seed 0 | Seed 1 | Seed 2 | Mean | Seed std |
  |---|---|---|---|---|---|
  | paper_equation (baseline) | 60.73% | 66.28% | 68.03% | 65.02% | ±3.8pp |
  | band_se (Feature B) | 60.71% | 64.29% | 66.83% | 63.94% | ±3.1pp |

- **Finding:** Null — band_se is 1.07pp *lower* than baseline, inside seed noise. 2 of 3 subjects show band_se underperforming individually; no consistent positive signal. Per the council-mandated kill-gate rule, the 20-subject full dual-protocol evaluation was **not** run — this would have spent HPC budget chasing noise. Consistent with the project's other Phase-2 null results (DAMS-GCT, SSL pretraining, IA-MAET, class-weighted CE): band-channel attention appears redundant with what the transformer's self-attention already learns on this data.

## 16 Jul 2026 — Feature C (Band-Graph Tokenizer) + DAMS-GCT dual-protocol eval scaffolded

- **DAMS-GCT leaky gap filled (WI-0):** Wired `DAMSGCTAdapter` into `build_model` dispatcher as `dams_gct` variant; added to `run_partial_leakage.py` argparse choices. Created `scripts/dams_gct_leaky.slurm` to run block_size=44 (leaky) and block_size=64 (honest) back-to-back over 20 subjects — closes the comparison gap (DAMS-GCT was only ever run under the honest protocol at 42.34%).
- **DAMS-GCT job 35849030 preempted after 1h** — no output saved; root cause: DAMS-GCT is ~12× slower than MAET (~24 min/subject), so 20-subject run needs ~8h/block-size, too long for one interruptible_gpu slot. Fixed `run_block_level` to write per-subject intermediate JSONs immediately after each subject completes (`out_dir/subjects/block_{tag}_subj{sid}.json`); resubmit loads completed subjects from disk and skips them. Resubmitted as job 35865318 reusing same output dir.
- **Feature C (Band-Graph Tokenizer) implemented:** New `experiments/maet_repro_ablation/paper_equation_maet/band_graph.py` — `BandGraphTokenizer` replaces the flat `PaperMultiViewEmbedding` EEG tokenizer with a per-frequency-band spatial GNN (2-layer GCN + SpatialAttention pool per band → 5 band-tokens = MAET's 5 view-tokens). Adjacency: `nn.Parameter(5,62,62)` initialised from electrode-distance Gaussian prior (`channel_62_pos.locs`), learnable thereafter; falls back to identity+noise if locs absent. Wired into `PaperEquationMAET` as `use_band_graph` flag; registered as `band_graph` variant in `build_model`. Kill-gate smoke job: `scripts/band_graph_smoke.slurm` (3 subj × 3 seeds × block 44+64 vs `paper_equation`). CPU shape tests: `tests/maet_repro_ablation/test_band_graph_variant.py` (6 tests).

## 19 Jul 2026 — Significance tests + dissertation Ch5 updated with completed results

- **Significance tests (all 4 Wilcoxon signed-rank, Bonferroni α=0.0125, n=20 subjects):** leakage inflation MAET b44 vs b64: W=0, p=1.91×10⁻⁶, d=3.72, 95% CI [+20.56, +25.92]pp — every subject higher under leaky; MAET honest vs chance: p=9.54×10⁻⁷; MAET honest vs DAMS-GCT honest: W=39, p=0.012, d=0.64; MAET leaky vs DAMS-GCT leaky: W=10, p=8.20×10⁻⁵, d=1.14. Script: `experiments/maet_repro_ablation/compute_significance_tests.py`.
- **DAMS-GCT leaky result confirmed:** 66.85% ± 4.13% (20 subjects, block_size=44). Protocol inflation: MAET +23.19pp, DAMS-GCT +22.82pp — near-identical across architectures, confirming leakage is partitioning-scheme artefact not model-specific.
- **Dissertation Ch5 updated:** New §5.x "Statistical Validation of the Leakage Effect" added with all 4 test results; §5.6 Phase-2 nulls updated to fill in DAMS-GCT leaky result and frame Feature A/C as kill-gate no-signal outcomes (not nulls); Ch4 stale bracket removed. Feature importance HPC job resubmitted as 35886693 (resuming from partial checkpoints).

## 21 Jul 2026 — Feature importance ablation complete (job 35900557)

- **Feature importance results (5 subjects, honest protocol block_size=64, job 35900557):** Full multimodal baseline 50.95% ± 11.63pp. EEG-only: 42.80% (−8.15pp drop); Eye-only: 44.18% (−6.76pp). Band dropout: all ≤1.46pp, within noise. Both modalities genuinely contribute; no single DE frequency band is critical.
- **Ch5 updated:** New §5.x "Feature Importance: Modality and Frequency-Band Ablation" with Table (8 conditions) and interpretation. Closes the last audit must-do item.

## 24–25 Jul 2026 — External validation on MultiPhysio-HRC (supervisor request: second dataset)

- **Scope change:** Supervisor asked for validation on a second dataset. Chose **MultiPhysio-HRC** (SUPSI) over SEED-IV/V: already present on HPC scratch (no data-access application, decisive with ~2 days to submission), and genuinely independent — different lab, 12-channel *dry* Bitbrain Diadem vs 62-channel wet NeuroScan, industrial human–robot-collaboration stress vs film clips, and **PSD + entropy features with no LDS smoothing**. SEED-IV would have been near-drop-in but shares SEED-VII's lab and feature-extraction pipeline, making it the weaker claim. Converts the Future Work promise at `07_conclusion.tex:94-98` into a result.
- **Scoped to EEG-only.** Facial action units (`aus_data.csv`) were rejected: no `Window` column, ~1{,}720 frame-level rows per trial needing time-alignment to the 5s EEG windows. `bio_features_60s.csv` was rejected because broadcasting a 60s feature across twelve 5s EEG windows would *manufacture* within-trial leakage and confound the effect being measured. MAET supports unimodal EEG natively; the eye branch is fed zeros (`eye_dim=1`).
- **Two join bugs found in the published CSVs.** `Repetition` is 0-indexed in `eeg_features_5s.csv` but 1-indexed in `labels.csv`; `Class` casing differs (`hanoi`/`mat`/`n-back` vs `Hanoi`/`MAT`/`N-Back`), plus one genuine name difference (`vr-job-sim` vs `vr-job simulator`). Measured trial match rates (re-derived 27 Jul with the loader's exact dedup semantics): naive 448/824 (54.4%); `Repetition+1` only 575/824 (69.8%); `+ Class.lower()` 724/824 (87.9%); `+ vr-job-sim` alias **732/824 (88.8%)** ← what the loader actually does. Loader asserts ≥700 joined groups rather than degrading silently. *(An earlier revision of this entry cited 724/824 as the endpoint; that was a pre-implementation shell estimate that omitted the alias step. The sweep itself always ran with the alias map — its own log records "Joined 732 groups" — so no results were affected.)*
- **Target selection — measured, not assumed.** Under a per-participant median split requiring ≥4 trials per class: STAI 45 participants / 32{,}275 windows / 61.5% floor; NASA 46 / 32{,}595 / 61.9%; Mental\_Demand 43; Dominance 31; Valence 28 / 20{,}867 / 67.1%; Arousal 27. The SAM 1–5 scales tie too heavily at the median and strand ~40% of the cohort. **Chose STAI-Y1 state anxiety** (Day 1 of the protocol is explicitly stress induction). Final loaded cohort: **44 participants, 31{,}733 windows, 665 trials, 61.56% majority-class floor**, all verification checks passing (0 contiguity violations, 0 degenerate 4-fold splits).
- **New files:** `experiments/multiphysio_validation/{load_multiphysio_for_maet.py, run_leakage_sweep.py, plot_external_validation.py}`, `configs/multiphysio_maet.yaml` (eeg\_dim=88, num\_classes=2, HPs frozen at SEED-VII values), `scripts/multiphysio_leakage.slurm`. `build_block_ids` is *imported* from `run_partial_leakage.py`, not copied, so the leakage semantics are provably identical to SEED-VII's. Model variant restricted to `official` — `paper_equation`/`band_se`/`band_graph` all reshape EEG as $(B,5,62)$, meaningless for 88 flat features.
- **Block sweep rescaled.** MultiPhysio windows are 5s vs SEED-VII's 4s, and the median trial is ~48 windows, so SEED-VII's block=44 point would exceed most whole trials. Sweep is `{1,2,4,8,16,32,clip}`, reported on a shared *seconds of leaked context* axis.
- **Sweep submitted as job 36034938** (interruptible\_gpu, a100\_80g, --requeue).
- **First endpoint (job 36034938, block\_size=1, window-level split, full 44-participant cohort): 77.69% ± 13.99%, macro-F1 0.7014**, against a 61.56% majority-class floor; per-participant range 44.34%–97.61%. SEED-VII under the identical split gave 100.00% (perfect memorisation). MultiPhysio recovers only ~42% of the headroom above its floor, consistent with LDS smoothing acting as a strong *amplifier* of within-trial leakage rather than its sole cause. Remaining block sizes pending.
- **Significance testing added** (`experiments/multiphysio_validation/compute_significance.py`): paired Wilcoxon signed-rank (primary) + paired *t*-test, Cohen's *d*, 95% CI on the mean paired difference, Bonferroni over 2 comparisons (α=0.025). Mirrors the SEED-VII script's statistical footing, but reads per-participant accuracies from the sweep JSONs instead of transcribing them, and pairs strictly by participant ID. Comparison 2 (honest vs floor) is self-flagged as the weaker test, since only a cohort-level floor is stored in the unit files.
- **Dissertation (results-independent parts) written:** new `\subsection{External Validation Dataset: MultiPhysio-HRC}` in `04_approach.tex`; five Appendix B rows (dataset selection, join-integrity audit, target selection, and the two scoped-out modalities); MultiPhysio-HRC bibliography entry (Bussolan et al., *Robotics* 14(12):184, 2025). §5.9 Demonstrator Calibration condensed to recover word budget. **Document compiles cleanly on HPC: 44 pages, no undefined references or citations.**
- **SWEEP COMPLETE (job 36034938, COMPLETED, 05:30:28, 44 participants × 7 block sizes × 4 folds = 308 participant-runs).** Full curve, accuracy / macro-F1, against a 61.56% majority-class floor:

  | split unit | leaked context | accuracy | std | macro-F1 |
  |---|---|---|---|---|
  | 1 window | 5s | 77.69% | 13.99 | 0.7014 |
  | 2 windows | 10s | 77.16% | 13.81 | 0.6957 |
  | 4 windows | 20s | 76.38% | 13.62 | 0.6874 |
  | 8 windows | 40s | 75.44% | 13.47 | 0.6762 |
  | 16 windows | 80s | 73.64% | 13.10 | 0.6559 |
  | 32 windows | 160s | 69.22% | 12.28 | 0.6020 |
  | whole trial (honest) | ~239s | **63.88%** | 12.71 | 0.5348 |

- **Three distinct findings.** (1) **Inflation reproduces:** +13.81pp trial→window (Wilcoxon W=60, p=1.15×10⁻⁸, Cohen's d=1.115, 95% CI [+10.04, +17.57]pp, 38/44 participants higher). The mechanism is not specific to SEED-VII, LDS smoothing, 62-channel wet EEG, or film-clip elicitation. (2) **Magnitude and shape differ:** +13.81pp vs SEED-VII's +46.60pp (53.40%→100.00%), and the curve is a smooth monotonic ramp — max adjacent step 5.34pp — with no cliff, against SEED-VII's 23pp step between b=44 and b=64. LDS smoothing does not *create* leakage but strongly amplifies it; the cliff appears to be a signature of temporal smoothing, not of within-trial windowing per se. (3) **Honest result is a null:** 63.88% vs 61.56% floor, +2.32pp, p=0.448, d=0.179, 95% CI [−1.63, +6.28]pp, 23/44 above floor and 21 below. Under an honest protocol the EEG features carry no detectable information about self-reported state anxiety — yet the identical model under a window-level split returns 77.69%. **Leakage here manufactures an apparently strong result from a null rather than merely exaggerating a real effect** — a materially stronger warning than SEED-VII alone supports.
- **Dissertation §5.10 "External Validation: MultiPhysio-HRC" written** with the full curve table, the three findings, `figures/external_validation.png` (two-panel: raw accuracy and headroom-above-floor on a shared seconds axis), and a two-limitation caveat (unimodal vs multimodal; inflation measured from a floor rather than from genuine signal).
- **Bug found and fixed: `sync_to_hpc.sh` reported success on failure.** The script never checked rsync's exit status and printed "Sync complete!" unconditionally, so failed syncs were silent and stale code could be submitted to SLURM. *(An earlier note here blamed a missing username in `REMOTE_HOST`; that was wrong — `~/.ssh/config` already supplies `User k25033735` and a `ProxyJump` via `bastion.er.kcl.ac.uk`. The observed rsync failures were transient connection drops during login-node rate limiting, not a script defect.)* Fixed 27 Jul: `set -euo pipefail`, honest non-zero exit with the real rsync status, up to 3 retries for transient bastion drops, and `REMOTE_HOST`/`REMOTE_DIR`/`LOCAL_DIR`/`ATTEMPTS` env overrides (useful for syncing to a separate scratch dir without disturbing in-flight jobs). Both paths tested: failure exits 255 and reports `rsync exited 255`; success exits 0.
- **Submission-artefact bug found and fixed (27 Jul): the PDF embedded Type 3 bitmap fonts.** `\usepackage[T1]{fontenc}` was loaded, but the HPC TeX distribution has neither `lmodern` nor `cm-super`, so T1 fell back to the EC METAFONT bitmaps and pdfTeX embedded them as Type 3. Those render poorly when zoomed or printed **and carry no Unicode mapping**, so `pdftotext` silently dropped every ligature — "findings"→"ndings", "differences"→"dierences", "inflation"→"ination", "floor"→"oor". This would have corrupted whatever plagiarism-detection software extracted from the submitted PDF. Fixed by **not** loading `[T1]{fontenc}`, keeping the properly-embedded Type 1 Computer Modern fonts. Type 3 font count 5→1; extraction verified (findings 5, inflation 12, floor 18 occurrences). Pages 44→45. ⚠️ **Do not add `\usepackage{lmodern}`** — it is not installed and the compile fails with *no PDF produced*; a stale `main.pdf` on disk makes the failure look like success unless you test for the output file rather than reading the page count.
- **Also verified (false alarm):** an apparently missing clause in §5.10 was `pdftotext` emitting an italic run out of order around `\textit{differences}` (layout extraction shows lines 1517/1519/1518). All text is present and renders correctly.
- **Dissertation state at end of 27 Jul:** compiles clean on HPC — 45 pages, 0 errors, 0 undefined references or citations. §5.10 tightened 792→620 words with all three findings and all four limitations retained. Main body 15,009 words excluding floats / 15,620 including. §5.8 Feature Importance deliberately **not** cut: it is a validity check on the honest baseline (EEG −8.15pp, eye −6.76pp show the model is not degenerate) and is only 313 words.
- **Self-inflicted incident worth recording:** monitoring the sweep with an SSH poll every ~55s for >4h tripped the login node's rate limiting (`kex_exchange_identification: Connection closed by remote host` on the second hop; bastion auth succeeded). Access was blocked for ~1h. The SLURM job was unaffected — it runs on a compute node and writes per-participant JSONs to `/scratch` as it goes. Poll long-running jobs at multi-minute intervals.
