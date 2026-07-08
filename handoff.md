# Handoff — MAET reproducibility investigation (SEED-VII, 71.28% gap)

> Read this fully before doing anything. It captures a multi-day investigation
> across several HPC jobs. Also read [CLAUDE.md](CLAUDE.md) and
> [AGENTS.md](AGENTS.md) for full project context — this file only covers the
> reproducibility-gap investigation, not the whole project.

## The question

Our MAET replication on SEED-VII cannot reach the paper's **71.28%** (Jiang et
al., IEEE TAFFC 2025, Table IV, multimodal EEG+Eye, subject-dependent 4-fold
CV). This investigation systematically tested every plausible cause. All code
lives under `experiments/maet_repro_ablation/`. **`src/models/maet/` and
`MAET model.py` were never modified** — this constraint must continue to hold.

## Answer found so far

Architecture, protocol, and hyperparameter tuning together explain at most
~13pp of the ~18-30pp gap. The dominant, near-total explanation is
**train/test leakage from within-clip window splitting** — but the *degree*
of leakage needed to land exactly on 71.28% is still being pinned down (this
is the live thread — see "Immediate next step" below).

## Investigation phases (all completed, in order)

### Phase 1 — 2×2 ablation matrix (architecture × protocol)
`run_ablation.py` + `scripts/maet_ablation_matrix.slurm`. Four conditions:
`{official, paper_equation}` model × `{clean, paper_like}` protocol, full
20 subjects, job **35279292** (completed).

| condition | mean acc |
|---|---|
| official + clean | 47.59% |
| official + paper-like | 54.06% |
| **paper_equation + paper-like** | **55.13%** (best) |
| paper_equation + clean | 47.61% |

**Architecture effect ≈ 0.5pp (negligible). Protocol effect ≈ 7pp.** Neither
closes the gap; paper_equation + paper_like is the winning condition used as
the fixed baseline for all later phases.

### Phase 2 — Feature-pipeline audit (no code, just verification)
Checked our loader against paper §IV-B/§V text: DE = 4s non-overlapping
Hanning-window STFT, 5 bands, 310-dim, LDS-smoothed (matches our `de_LDS_*`
loading exactly). Window counts (3,487 for subject 1), fold sizes, clip-label
distribution (12×6 emotions + 8 neutral = 80 clips) all verified correct.
**Feature pipeline is faithful — not the cause.**

Found instead: paper §V-A **tunes** lr×wd×embed_dim (18 configs) and reports
the *best*; we'd been using one fixed config. → motivated Phase 3.

### Phase 3 — HP sweep (paper's exact 18-config grid)
`run_hp_sweep.py` + `scripts/maet_hp_sweep.slurm`. Grid: lr∈{3e-5,1e-4,3e-4} ×
wd∈{1e-4,1e-2,1e-1} × embed_dim∈{32,64}, both protocols. Subjects 1–3, job
**35311053** (completed, 10h25m):

- best-of-grid (paper_like, paper-faithful): **44.22%** [lr=3e-4, wd=1e-4, dim=64]
- val-selected (clean, honest): 37.56% [lr=3e-5, wd=1e-4, dim=32]

Confirmed on **all 20 subjects** with the winning config
(`scripts/maet_tuned_full20.slurm`), job **35337654** (completed, 2h48m):
**53.40% ± 9.77%**, gap 17.88pp — *slightly lower* than Phase 1's default-config
result (55.13%). **HP tuning gives no reliable net gain at full-cohort scale.**

### Phase 4 — Window-level split leakage test
`run_window_level_split.py` + `scripts/maet_window_split.slurm`. Same winning
config (paper_equation, paper_like, lr=3e-4/wd=1e-4/dim=64), but 4-fold CV
splits at **individual window** level (`StratifiedKFold`, ignoring clip
identity) instead of clip level. Subjects 1–3, full 200 epochs, job
**35337047** (completed, 25m28s):

**100.00% accuracy — every subject, every fold.** Not "improved," perfect
memorization. Root cause: DE features are LDS-smoothed, so windows within the
same clip are near-duplicate vectors; random window-level splitting scatters
near-duplicates across train/test.

**This proves leakage explains the gap — but 100% overshoots 71.28% badly.**
→ motivated Phase 5: find how much (partial) leakage reproduces the paper's
*exact* number, not just "some" leakage.

### Phase 5 — Partial-leakage block-size sweep (LIVE THREAD)
`run_partial_leakage.py` + `scripts/maet_partial_leakage.slurm`. Parametrises
leakage degree: windows within each clip are grouped into contiguous
`block_size`-window blocks, and `StratifiedKFold` splits over **blocks**
instead of single windows or whole clips.

- `block_size=1` → identical to Phase 4 (max leakage)
- `block_size=None` (CLI: `clip`) → identical to clip-level (zero leakage)
- `1 < block_size < clip_length` → partial leakage

Same fixed config as Phases 3–4 throughout (paper_equation, paper_like,
lr=3e-4/wd=1e-4/dim=64), subjects 1–3, full 200 epochs.

**Coarse sweep**, job **35344039** (completed, 2h29m), block sizes
`1,2,4,8,16,clip`:

| block_size | mean acc |
|---|---|
| 1, 2, 4, 8 | 100.00% |
| 16 | 94.92% |
| clip (≈43.6 windows mean) | 34.34% |

Curve is a **cliff**, not a smooth ramp — saturated near 100% through
block=8, small drop at 16, then a steep fall toward the clip-level baseline.
71.28% sits unmapped between block=16 and block=clip.

**Fine sweep** zooming into that gap, job **35350179** (completed, 2h22m after
~3.5h queue wait), block sizes `20,24,28,32,36`:

| block_size | mean acc | gap to 71.28% |
|---|---|---|
| 20 | 92.28% | +21.00pp |
| 24 | 84.56% | +13.28pp |
| 28 | 82.10% | +10.82pp |
| **32** | **79.29%** | **+8.01pp (closest so far)** |
| 36 | 81.77% | +10.49pp (noisy uptick, not a real reversal) |

**Full merged curve so far:**
```
block=1–8:   100.00%
block=16:     94.92%
block=20:     92.28%
block=24:     84.56%
block=28:     82.10%
block=32:     79.29%   <- closest to 71.28%
block=36:     81.77%
block=clip:   34.34%
```

Getting closer but **not yet at 71.28%**. The noise at block=36 is expected:
clip lengths range 13–87 windows (mean 43.6), so at block sizes in the
mid-30s, short clips are already "whole clip = no leakage" while long clips
are still genuinely split — two regimes mixing together, adding variance.

## Immediate next step (where to resume)

**Decision (2 Jul 2026): user chose to stop narrowing the sweep and lock in
block_size=32 (79.29% on subjects 1–3, closest point found) as the reference
leakage-calibration point.** Do not resume the `38,40,42,44` extension unless
asked again.

**Stability check result (job 35361789, completed 2 Jul 2026, 39m30s):**
block_size=32 on subjects 5,7,14,19 (easier cohort) → **87.81% ± 2.03%**
(per-subject: 5→86.77%, 7→85.01%, 14→89.43%, 19→90.03%), vs **79.29%** on
subjects 1–3 (hard cohort). **Not stable — 8.5pp gap between cohorts at the
identical block size, and the easy cohort now overshoots 71.28% by 16.53pp
instead of undershooting.** Conclusion: there is no single universal block
size that reproduces 71.28% — the amount of leakage needed depends on
subject-specific baseline difficulty. Easier subjects need less leakage to
blow past the target; harder subjects need close to block=32 to even reach
it.

**Full-20 block=32 result (job 35363660, completed 2 Jul 2026, 3h16m):**
**83.61% ± 2.66%**, range 77.52% (subject 17, lowest) to 88.83% (subject 19).
**Every single one of the 20 subjects overshoots 71.28% at block=32** — even
the hardest subject clears it by 6.24pp. This means the earlier n=3
(subjects 1-3 only) sweep result of 79.29% was NOT a worst-case lower bound
as assumed — it just happened to sample slightly-easier-than-average members
of the full 20. **Block=32 is too much leakage for the entire population.**
The true population-level crossing point for 71.28% must lie at a *larger*
block size (less leakage) than 32. Full per-subject numbers in
`runs/partial_leakage_35363660/configs/block_32.json`.

**Coarse full-20 sweep result (job 35374539, completed 3 Jul 2026, 9h39m),
block sizes 48/64/96:**

| block_size | mean acc | gap to 71.28% |
|---|---|---|
| 48 | 70.16% ± 4.97% | -1.12pp |
| 64 | 48.25% ± 8.13% | -23.03pp |
| 96 | 46.85% ± 8.48% | -24.43pp |

Sharp cliff confirmed at full scale too: 22pp drop between 48 and 64.

**Fine sweep result (job 35386494, resubmitted after one preemption as job
35422784, completed 7 Jul 2026 — SLURM reported `TIMEOUT` at the 24h wall,
but all 4 block results + the summary file had already been written before
the wall hit, confirmed via the per-block JSON files), block sizes
40/44/52/56:**

| block_size | mean acc | gap to 71.28% |
|---|---|---|
| 40 | 70.57% ± 5.07% | -0.71pp |
| **44** | **71.45% ± 3.72%** | **+0.17pp — closest match of the whole investigation** |
| 52 | 67.47% ± 5.26% | -3.81pp |
| 56 | 56.80% ± 6.50% | -14.48pp |

**Final merged full-20 curve:**
```
block=32:  83.61%
block=40:  70.57%
block=44:  71.45%   <- closest to 71.28%
block=48:  70.16%
block=52:  67.47%
block=56:  56.80%
block=64:  48.25%
block=96:  46.85%
```
Figure: `experiments/maet_repro_ablation/figures/leakage_curve.png` (and
`.pdf`), generated by `plot_leakage_curve.py`, already updated with all of
the above.

### The 34.34% vs 53.40% inconsistency — RESOLVED (7 Jul 2026)

Two things needed separating: (1) whether the **fold-assignment mechanism**
(`clip_to_fold()` vs `StratifiedKFold` over clips) explained the gap, and
(2) whether the **training protocol** did.

**(1) Fold-assignment mechanism — cleared.** A controlled diagnostic (isolated
git worktree `w1-leakfree-baseline`, script
`experiments/maet_repro_ablation/run_split_method_comparison.py`, not yet
merged to main) held the rest of the protocol fixed and swapped only the
fold-assignment mechanism, 3-seed-averaged, subjects 1-3 (job 35395633):
`clip_to_fold` 37.37% ± 2.69% vs `stratified_clip` 33.82% ± 3.17% — delta
3.55pp, inside the seed-noise floor. **Not the cause.**

**(2) Training protocol — this is the real explanation, and it resolves into
a genuine methodological fork rather than a bug.** `scripts/
maet_tuned_full20.slurm` (the script behind job 35337654's 53.40%) calls
`run_ablation.py --model-variant paper_equation --protocol paper_like` — the
SAME protocol used throughout the entire leakage sweep above. `paper_like`
means: **global per-subject z-score fit before the train/test split**
(matching the paper's own §V-D description) and **no validation split / no
early stopping** (fixed 200 epochs, evaluate the final model). This is
DIFFERENT from `train_maet.py`'s `run_evaluation()` (official model variant,
train-only z-score, val-based early stopping) — the protocol described as
"correct" in `CLAUDE.md`'s "What Is Correct" section.

A full-20, 3-seed-averaged, tuned-HP (lr=3e-4/wd=1e-4) reconfirmation of
the fully-isolated `run_evaluation()`-style protocol (worktree job 35469189,
7 Jul 2026) gave **48.20% ± 0.90%** — not 53.40%. This independently
reproduces a finding already logged on **11 Jun 2026** (see `PROGRESS_LOG.md`
lines 63-92): on the full 20 subjects, no-val/fixed-epochs scored
**53.41% ± 9.66%** vs val-based early stopping's **47.24%** — *"early
stopping hurts without filtering — small, noisy per-subject val set."* The
gap is real and already known; my worktree diagnostic simply rediscovered it
independently under the tuned HPs, seed-averaged.

**Decision (7 Jul 2026, user confirmed): the dissertation reports 53.4%
(paper-faithful protocol: global z-score matching §V-D, no early stopping)
as THE honest baseline** — it is what the entire leakage curve above is
measured against, so keeping it as the headline number keeps that curve
internally consistent and the figure valid as-is. **48.2% (fully
train/test-isolated: train-only z-score + early stopping) is reported as a
robustness-check footnote**, not a competing baseline: it shows the honest
number moves by ~5pp depending on how strictly "leak-free preprocessing" is
defined, which is itself a small, worthwhile methodological point for the
write-up — neither number leaks test labels, and both sit far below 71.28%.

**Final numbers for the write-up:**
- **Headline honest baseline: 53.40% ± 9.77%** (job 35337654, paper-faithful protocol).
- **Robustness-check footnote: 48.20% ± 0.90%** (job 35469189, fully-isolated protocol, 3-seed averaged).
- **Paper's 71.28% is reproduced almost exactly by block_size≈44 windows
  (~176s of leaked context per split)**, sitting right at the edge of a sharp
  leakage cliff (44→64 drops 23pp).
- Per-subject variance at any fixed block size is large (std ~5-8pp on 20
  subjects) — a single "crossing point" is inherently fuzzy, and the cliff is
  a real qualitative feature (not a smooth ramp) of how LDS-smoothed DE
  features leak information at short time horizons.

**W1 is now closed.** No further HPC jobs needed for the reproducibility
investigation itself.

### W2 — per-class error analysis (closed 8 Jul 2026)

Post-hoc analysis of the headline honest-baseline run (job 35337654,
`paper_equation` model + `paper_like` protocol, 53.40% ± 9.77%), computed
from its saved `predictions.json` (69,742 windows across 20 subjects × 4
folds) — no new HPC training. Script:
`experiments/maet_repro_ablation/compute_class_metrics.py`.

- **Macro-F1: 0.5325**
- **Per-class recall:** fear 0.68, surprise 0.64, neutral 0.60, anger 0.51,
  happy 0.47, sad 0.45, **disgust 0.38 (weakest)**
- Confusion matrix: `experiments/maet_repro_ablation/figures/confusion_matrix.png`;
  full numbers in `experiments/maet_repro_ablation/data/class_metrics_35337654.json`
- Disgust confuses most with happy/sad/fear/anger (0.11-0.14 each) rather
  than any single dominant confusor — a diffuse, low-arousal class that's
  hard to separate on DE features. Fear/surprise (high-arousal) and neutral
  are the model's strongest classes — consistent with typical EEG-emotion
  difficulty patterns, not a protocol artifact.

**W2 is now closed.** Remaining work is W3 (Phase-2 leakage-robustness
study). See
`/Users/v1cky1611/.claude/plans/check-where-we-are-witty-mccarthy.md`.

### W3 — Phase-2 Leakage-Robustness Study

W3 evaluates two Phase-2 methods to see if they can recover the ~18pp of accuracy
lost to the correct, leak-free protocol (the W1 headline baseline of 53.40%). Both
use the exact `paper_like` protocol (global z-score, no early stopping, 200 epochs).

**1. Primary: SSL Masked-Feature Pretraining (`path_b_pretraining/`) - CLOSED 8 Jul 2026**
- *Stage 3 Ablation Gate:* Trained `paper_like` over subjects 1, 2, 3 as a go/no-go.
- **Results:** Scratch (42.83%) vs Pretrained Fine-Tune (42.48%) vs Frozen Probe (31.38%).
- **Verdict:** NO-GO. SSL pretraining yields no measurable accuracy gain under the leak-free protocol and full-label regime. This matches the hypothesized risk that SSL masked-feature reconstruction primarily benefits low-label regimes, and full 20-subject label availability saturates the DE features autonomously. This null result is the formal finding for this stream.

**2. Comparison: DAMS-GCT**
- Architecturally verified the graph engine processes `(B, 62, 5)` DE bands cleanly.
- Implemented `EyeFeatureEncoder` (33->256) to resolve the time-series incompatibility of the base DAMS model.
- *Status:* Full 20-subject 3-seed evaluation is currently queuing/cycling heavily on HPC `interruptible_gpu`.

## Files created this investigation (not yet committed to git)

```
experiments/maet_repro_ablation/
├── run_hp_sweep.py               # Phase 3
├── run_window_level_split.py     # Phase 4
├── run_partial_leakage.py        # Phase 5 (live)
scripts/
├── maet_hp_sweep.slurm
├── maet_tuned_full20.slurm
├── maet_window_split.slurm
└── maet_partial_leakage.slurm
```

Pre-existing from earlier sessions (already committed):
`experiments/maet_repro_ablation/run_ablation.py`,
`aggregate_results.py`, `paper_equation_maet/`,
`scripts/maet_ablation_matrix.slurm`.

**Git status: nothing from this investigation has been committed yet** — the
user has not been asked/agreed to commit. Ask before committing.

## Critical operational constraints (learned the hard way this session)

- **Never modify `src/models/maet/` or `MAET model.py`.**
- Clip-fold mapping: `fold = ((video_idx_1based - 1) % 20) // 5`.
- **Always run smoke tests/training on HPC, never locally** — dataset + GPU
  only exist there. Local runs are fine only for synthetic-data
  code-correctness smoke tests (see e.g. the CPU checks embedded in each
  phase's build process).
- Partition: **`interruptible_gpu` + `--constraint=a100_80g` + `--requeue`** —
  never `nmes_gpu` (per user preference, differs from what's in CLAUDE.md).
- **`sbatch --wrap` uses a non-login shell** — `module load` / `source
  activate` silently fail there (`127: module: not found`). Always submit
  via a proper `.slurm` file with `#!/bin/bash -l` shebang instead. (This bit
  us twice this session — cost ~5 min each time to diagnose via
  `cat logs/*.err`.)
- **`--requeue` does not reliably auto-requeue on this cluster.** Preempted
  jobs (`sacct` shows `State=PREEMPTED`) sometimes just vanish from `squeue`
  instead of going back to `PENDING`. You must poll `sacct`, detect
  `PREEMPTED`, and manually `sbatch` again. All Phase 3–5 SLURM scripts
  accept a `LEAKAGE_OUT` / equivalent stable-output-dir override so a
  resubmit resumes into the *same* results folder instead of starting a
  fresh one (per-unit resumability: each block-size/config writes its own
  JSON, so completed units are skipped on resume).
- **HPC access needs weekly MFA reauth.** If `ssh` fails with
  `Permission denied (publickey)` / `Connection closed by UNKNOWN port
  65535`, ask the user to visit https://portal.er.kcl.ac.uk/mfa/ and retry
  after they confirm.
- Watch for background bash task notifications with
  `status: "stopped"` and "no completion record found" — this usually means
  the watcher process died from a transient SSH hiccup or session boundary,
  **not** that the job finished. Always re-check `sacct`/`squeue` directly
  before trusting a stopped-watcher summary.

## HPC quick reference

```
ssh k25033735@hpc.create.kcl.ac.uk
cd ~/Kings_Final_Year_Project_Sync
DATA=/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII

# sync a single new/changed file (targeted, faster than full sync_to_hpc.sh):
rsync -az <local_path> k25033735@hpc.create.kcl.ac.uk:Kings_Final_Year_Project_Sync/<matching_subdir>/

# extend the fine leakage sweep (next step):
sbatch scripts/maet_partial_leakage.slurm $DATA 1,2,3 38,40,42,44

# check status:
squeue -u k25033735
sacct -j <JOBID> --format=JobID,State,Elapsed,ExitCode --noheader
cat logs/maet_leakage_<JOBID>.out   # or maet_hp_sweep_/maet_window_split_/maet_tuned_full20_ per phase
```

## Output Serialization Design Flaw

A critical detail realized during W4 (CPU inference demo formulation) was that the original implementation possessed absolutely no disk serialization aside from simple runtime loggers.

- **Checkpoints**: Temporary generation during fold evaluation `tempfile.NamedTemporaryFile`, loaded to state_dict, and explicitly `os.unlink()`'d right before return.
- **Normalization**: Z-score mean and std arrays computed dynamically per fold via `zscore_fit()` on inner-train only, applied in-memory, and immediately discarded.

To facilitate any further deployability (demo, manual verification), we had to reconstruct explicit export pipelines (`experiments/w4_inference_demo/export_checkpoint.py`) explicitly referencing the *same* static configurations that W1 & W3 depended on.

## Memory files (persist across chats, already up to date)

All findings from this investigation are also logged in
`~/.claude/projects/-Users-v1cky1611-Documents-King-s-final-year-project/memory/maet-ablation-matrix.md`
(the master log for this thread) plus related files listed in that project's
`MEMORY.md` index (`maet-cv-protocol-and-target.md`,
`maet-replication-gap-correction.md`, `feedback_hpc_partition.md`,
`feedback_smoke_test_on_hpc.md`). A new session should already have this
context loaded automatically — this handoff file is the belt-and-braces
backup in case memory isn't picked up.
