# Multimodal Emotion Recognition on SEED-VII: A Reproducibility Critique of Reported EEG-Eye Benchmarks and an Honest Leak-Free Baseline

Source code archive for the dissertation of the same name.

Vignesh Ram Sivakumar (K25033735), MSc Data Science, King's College London.
Supervisor: Helen Yannakoudakis. 1 August 2026.

This archive holds the code I wrote for the project together with the raw output of the cluster
jobs behind every number in the report. Both halves matter here. The dissertation argues that a
published 71.28% multimodal accuracy on SEED-VII is an artefact of how the windows were assigned
to folds rather than a property of the model, and an argument of that shape only carries weight
if someone else can go and check it, so the result JSONs and the HPC logs are shipped alongside
the scripts that produced them.

One piece of this is not mine. The MAET architecture under `src/models/maet/` is my
re-implementation of the code Jiang et al. released with the SEED-VII paper
(https://github.com/935963004/MAET), and the dissertation credits it in those terms.
`AUTHORSHIP.txt` states the exception formally. The ordinary libraries the project depends on,
PyTorch, timm, NumPy, SciPy, scikit-learn, pandas, matplotlib and MNE, are not bundled; they are
pinned in `requirements.txt` and come from pip.

Neither dataset is included. SEED-VII and MultiPhysio-HRC are licensed separately and are not
mine to redistribute, and SEED-VII alone runs past 100 GB, so it lives on King's CREATE storage
rather than in a submission archive. `DATASET_ACCESS.txt` covers how to apply for SEED-VII under
its EULA, the directory layout the loaders expect, and what can still be verified with no data
at all. The paths themselves sit in the YAML files under `configs/`.

## Getting started

Install the dependencies with `pip install -r requirements.txt`, then run `python
verify_install.py`. That second step is the one worth doing first. It runs offline on a CPU in a
few seconds, needs no dataset and no GPU, and it confirms that every import resolves and that
both architectures build and complete a forward pass, which is a much cheaper way to find a
broken environment than discovering it forty minutes into a cluster job.

After that, work from `REPRODUCE.md`. It is the single ordered guide to regenerating the headline
results: the honest baseline near 53.40%, the block-size leakage curve, the block_size=44 run
that lands within 0.17pp of the paper's 71.28%, and the Phase-2 comparisons (DAMS-GCT,
self-supervised pretraining, and the four IA-MAET variants).

## What is in each directory

At the top level, `train_maet.py` is the canonical training and evaluation harness and the
single source of truth for the honest baseline: four-fold clip-level subject-dependent
cross-validation, z-score statistics fit on training windows only, early stopping on a
validation split carved out at clip granularity. `evaluate.py` is a standalone evaluation
helper. `verify_install.py` and `check_deps.py` are the offline self-test and a minimal
dependency check. `train.py`, `test_forward.py` and `test_loader.py` are early scaffolding from
the first weeks of the project, kept because they are part of the record rather than because
anything still calls them. `AUTHORSHIP.txt`, `DATASET_ACCESS.txt`, `REPRODUCE.md` and
`requirements.txt` are described above.

`src/` is the core library. Under `src/models/`, the `maet/` package holds the re-implemented
architecture, split across `maet.py` for the model itself, `transformer_blocks.py` for the
attention, MLP and block definitions with DropPath and LayerScale, `multi_view_embedding.py` for
the embedding, and `pretrain.py` for the masked-feature pretraining head. Alongside it sit the
Phase-2 models: `dams_gct.py` (graph spatial encoder, cross-modal attention, MC-dropout),
`ia_maet.py` (the intensity-aware variants used in the dual-protocol experiment),
`graph_encoder.py`, `temporal_transformer.py`, `fusion.py`, `uncertainty.py`, and `unimodal.py`
for the EEG-only and eye-only heads. `src/data/` has the two loaders, `seed_vii_loader.py`
(differential entropy features to a 310-dimensional EEG vector and a 33-dimensional eye vector,
plus the clip-to-fold mapping) and `multiphysio_loader.py`, with `dataset.py` and
`preprocessing.py` wrapping them. The rest is small: `src/features/` for feature-extraction
helpers, `src/inference/mc_dropout.py` for Monte Carlo dropout inference, `src/training/` for
the loop and losses, `src/evaluation/` for metrics and plotting.

`configs/` holds the YAML. `maet_seed_vii.yaml` carries the MAET hyperparameters and the tuning
grid; `seed_vii.yaml` and `hpc_seed_vii.yaml` are the local and cluster dataset configs;
`ia_maet.yaml` configures the dual-protocol run; `multiphysio_hrc.yaml`,
`hpc_multiphysio_hrc.yaml` and `multiphysio_maet.yaml` cover the external validation dataset;
`base.yaml` holds the shared defaults.

`experiments/` is where the study-specific code lives, and `maet_repro_ablation/` is the heart of
it. `run_ablation.py` runs the two-by-two clean-versus-paper_like matrix that produces the honest
baseline. `run_partial_leakage.py` runs the block-size sweep that finds the cliff at 44.
`run_window_level_split.py` is the window-level split that memorises the test fold outright. The
analysis scripts sitting next to them (`run_hp_sweep.py`, `run_split_method_comparison.py`,
`compute_class_metrics.py`, `compute_significance_tests.py`, `compute_feature_importance.py`,
`compute_window_similarity.py`) each back a specific section of Chapter 5, and the `plot_*.py`
files draw the figures from the JSONs in `data/` and `results_feature_importance/`.
`paper_equation_maet/` contains the paper-equation MAET variant along with the band-graph,
temporal and band-SE modules from the kill-gate feature study. That directory has its own
`README.md` with more detail than this paragraph can carry.

The other four experiment directories are smaller. `ia_maet/` runs the dual-protocol experiment
(`run_dual_protocol.py`, plus aggregation and losses). `w3_dams_gct/train_dams_gct.py` is the
DAMS-GCT evaluation wrapper. `w4_inference_demo/` handles checkpoint export, where
`export_checkpoint.py` writes a single fold and `export_full_checkpoints.py` regenerates all
eighty fold models behind each headline run, each with the exact standardisation statistics that
result depends on; `check_calibration.py` and the reliability figures beside it belong to the
uncertainty work that was later cut from the write-up, and are kept for completeness rather than
because the report cites them. `multiphysio_validation/` holds the external-validation leakage
sweep: the loader, the sweep runner, `compute_significance.py`, and the plotting script.

`path_b_pretraining/` is the self-supervised pretraining path, driven by `pretrain_maet.py` with
its own configs and SLURM scripts. It produced a null result and is included on those terms.

`tests/` holds the pytest suites, covering the IA-MAET model, its losses, the dual-protocol
runner, the intensity loader and aggregation, plus shape tests for the band-graph, band-SE and
temporal-delta MAET variants.

`scripts/` is the cluster side of the project: a SLURM launcher for essentially every experiment
named above (`train_maet.slurm`, `maet_ablation_matrix.slurm`, `maet_partial_leakage.slurm`,
`maet_window_split.slurm`, `maet_hp_sweep.slurm`, `maet_tuned_full20.slurm`, `w3_dams_gct.slurm`,
`dams_gct_leaky.slurm`, `band_graph_smoke.slurm`, `maet_temporal_smoke.slurm`,
`maet_bandse_smoke.slurm`, `ia_maet_dual.slurm`, `multiphysio_leakage.slurm`,
`feature_importance.slurm`, `export_full_checkpoints.slurm`, `w4_export_checkpoint.slurm` and
others), together with the rsync helpers `sync_to_hpc.sh` and `sync_from_hpc.sh` and the older
`run_rosalind.sh`.

## The evidence directory

`hpc_evidence/` is not source code. It is the raw output of the cluster runs, included so that
every reported number can be checked without re-running anything.

The honest baseline of 53.40% over twenty subjects comes from
`runs/maet_tuned_full20_35337654/paper_equation_paper_like/`, which carries the per-subject and
per-fold accuracies and the raw predictions.

**The 53.40% proof on its own: `hpc_evidence/runs/maet_tuned_full20_35337654/paper_equation_paper_like/results.json`.**
`mean_accuracy` is 0.5340, `std_accuracy` 0.0977, `n_subjects` 20; `predictions.json` next to it
holds the raw per-window outputs that number was computed from.

The leakage curve is spread across the
`runs/partial_leakage_*/leakage_summary.json` files, with block sizes 40 through 96 in
`partial_leakage_35386494` and `partial_leakage_35374539` and block size 32 in
`partial_leakage_35363660`; block_size=44 reads 71.45%, which is 0.17pp above the published
71.28%.

**If you only want the block_size=44 proof: it is
`hpc_evidence/runs/partial_leakage_35386494/leakage_summary.json`.** That one file's `curve` array
has the block_size=44 entry (mean_accuracy 0.7145, std 0.0372) and a `closest_to_target` field that
names it as the closest match to 71.28%; `configs/block_44.json` alongside it has the same number
broken out per subject.

Each of those jobs also carries a `configs/block_NN.json` holding `n_subjects` and the
per-subject accuracies behind the cell, which is where to look to confirm that every block size in
the reported curve was run on all twenty subjects. Two further block-32 entries exist,
`partial_leakage_35350179` on the three-subject screen and `partial_leakage_35361789` preempted
after four; they are kept for the record and are not the reported value. `runs/window_level_split_35337047/` is the window-level split
that returns 100%.

**The 100% window-level proof: `hpc_evidence/runs/window_level_split_35337047/results.json`.** It
runs on three subjects, not all twenty, since the point of the check was only ever to show that
windows within a clip are near-duplicates, and `mean_accuracy` is exactly 1.0 with `std_accuracy`
0.0 across all three.

`runs/maet_ablation_matrix_35279292/` holds the two-by-two matrix of clean
against paper_like and official against paper-equation.

**The architecture-versus-protocol split: `hpc_evidence/runs/maet_ablation_matrix_35279292/summary.json`.**
The `diagnosis` block is the part that matters: the architecture effect (official against
paper-equation, holding protocol fixed) averages to roughly 0.5pp across the two protocols, while
the protocol effect (clean against paper-like, holding architecture fixed) runs 6.5 to 7.5pp. That
gap, a fraction of a point from the architecture against several points from the protocol, is the
whole argument for why the inflation is a leakage story and not a modelling one.

DAMS-GCT under honest evaluation, 42.34%
on a single seed, sits in `runs/w3_dams_gct_evaluation/seed_42/`. A second seed was started and
its `seed_123/predictions.json` is kept alongside, but that job never reached the summary step, so
there is no `results.json` for it and no second-seed accuracy is claimed anywhere.

**The 42.34% DAMS-GCT proof: `hpc_evidence/runs/w3_dams_gct_evaluation/seed_42/results.json`.**
`mean_accuracy` is 0.4234, `std_accuracy` 0.0773, against the same 0.534 honest MAET baseline
recorded in its own `honest_baseline` field.

The other honest
DAMS-GCT number, 44.03% at block 64 through the same leakage harness that scores MAET, is the one
the paired Wilcoxon test actually uses, and it sits in
`runs/dams_gct_leaky_35849030/dams_gct_block64_seed42/leakage_summary.json`.

**The 44.03% DAMS-GCT proof, the one the significance test uses: the same
`hpc_evidence/runs/dams_gct_leaky_35849030/dams_gct_block64_seed42/leakage_summary.json`.** Its
`curve` array has one entry, block_size 64, mean_accuracy 0.4403, and the `closest_to_target` field
records a 27.25pp gap to the leaky 71.28% target, which is the number that goes into the paired
comparison against MAET at the same block size.

The four
IA-MAET variants are in
`runs/ia_maet/`, one JSON each,

**and each one has its own proof file: `hpc_evidence/runs/ia_maet/baseline.json`, `iw_loss.json`,
`aux_head.json` and `class_weighted.json`.** Every file carries `honest_mean_over_seeds`,
`leaky_mean_over_seeds` and `inflation_pp` averaged across three seeds: baseline sits at 48.06%
honest against 72.59% leaky (24.54pp), iw_loss at 47.12% against 72.47% (25.35pp), aux_head at
47.80% against 72.35% (24.56pp), and class_weighted at 48.37% against 72.81% (24.45pp). There's
also `runs/ia_maet/matrix.json`, which lines up baseline, iw_loss and aux_head side by side for a
quick comparison, but it does not include class_weighted, so that fourth variant's numbers only
live in its own file.

and `runs/mp_leakage/` holds the MultiPhysio-HRC sweep whose
significance tests `experiments/multiphysio_validation/compute_significance.py` will recompute
directly from those files.

**The MultiPhysio-HRC proof: `hpc_evidence/runs/mp_leakage/leakage_summary.json`.** `honest_accuracy`
reads 0.6388 and `leaky_accuracy` 0.7769, an inflation of 13.81pp recorded directly in
`inflation_pp`, smaller than SEED-VII's own gap but the same direction; `majority_class_floor` in
the same file (0.6156) is what makes the honest number look barely better than guessing the biggest
class.

The SSL null result is in
`path_b_pretraining/runs/ablate_35536218/`, where finetuning reaches 42.48% against 42.83% from
scratch and 31.38% for the linear probe.

**The SSL proof is three files, not one: `hpc_evidence/path_b_pretraining/runs/ablate_35536218/scratch/results.json`,
`finetune/results.json` and `probe/results.json`.** Scratch gives `mean_accuracy` 0.4283 with no
pretrained encoder; finetune gives 0.4248 with `pretrained_encoder` pointing at the saved SSL
weights; probe gives 0.3138 with `freeze_encoder` set to true. Scratch beating finetune is the
null result: pretraining bought nothing once the encoder was allowed to keep updating, and freezing
it entirely made things worse.

`logs/` holds the stdout and stderr of those jobs. If you want a single line to look at, line
1993 of `maet_leakage_35422784.err` reads `BLOCK SIZE 44 DONE: 71.45% +/- 3.72% (n=20)`. That
job was later killed at its wall-clock limit partway through a longer block size, which is why
the sweep is split across several job IDs rather than sitting in one directory.

Everything above is curated: I picked the files that back a specific number in the report and
wrote a paragraph for each one. `hpc_evidence/full_hpc_archive/` is the opposite. It's close to the
complete, unedited contents of `logs/`, `runs/` and `path_b_pretraining/runs/` as they sit on the
cluster today: 329 log files and 1,159 files across the same 95 run directories, almost nothing
re-explained. The one thing pulled back out is described just below. Job IDs match the curated set
above, so `runs/maet_ablation_matrix_35279292/` here
and `full_hpc_archive/runs/maet_ablation_matrix_35279292/` there are the same job. The archive just
keeps its neighbours too. Most of what only exists in the archive predates the current protocol.
`canon_tune_b1` through `b5`, `probeA`, `probeB`, `hybrid_s1v2`/`s1v3` and the
`biograph_*`/`damsgct_s1_*` variants are June smoke tests from before Phase 2 settled into its
final form, and the March 2026 logs starting at `maet_32918786` are the original broken
leave-one-session-out protocol, before the clip-level fold fix that the rest of this README
describes. None of it is cited in the dissertation. It's here so a failed job, a cancelled sweep or
a modelling dead-end can be checked against real stdout/stderr instead of taken on my word.

`full_hpc_archive/runs/full_checkpoints/` also carries the model weights the curated evidence above
deliberately left out for size. That's 263 MB split across `honest/` and `leaky/`, eighty
fold-models each, re-trained by `export_full_checkpoints.py` under the identical seed and config
rather than the original training run's own weights, because the original per-fold checkpoints
were read for their accuracy and deleted before I thought to keep them. The other checkpoint set,
`full_hpc_archive/runs/maet_replication_32920596/`, `32921379/`, `32924358/`, `32924447/` and
`32924775/`, is different: those are the actual weights from the superseded March runs under the
broken protocol. `32924358` only got through subject 1, folds 0 to 3, before that sweep was
cancelled, so it would have been the smallest of the five at four checkpoints. Two more replication
job IDs, `32920384` and `32924746`, are also in `full_hpc_archive/runs/` but produced no checkpoints
at all, just an empty `subject_1/` folder from a job that was killed before it wrote anything. All
five sets score badly and none are cited anywhere in the dissertation.

The 271 `.pt` files those five directories held, 392 MB, are the one thing pulled back out of this
archive. KCL's source code submission has a 500 MB limit, and this was by far the heaviest and
least useful thing in it: weights from a protocol the dissertation argues is broken, that nothing
in the report depends on. Their `results.json` files are still in place, so the numbers those runs
produced are still here even though the weight files aren't. `runs/REMOVED_CHECKPOINTS_MANIFEST.txt`
lists the sha256 hash and original path of every file that was removed, in case anyone wants to
pull them again from the HPC and check they match.

## What I left out

The datasets, for the licensing reasons given above, and the third-party libraries, which are in
`requirements.txt`. The official MAET reference file (`MAET model.py`) is third-party code by
Jiang et al. and is not mine to include; my re-implementation is in `src/models/maet/` and the
dissertation credits it there.

`path_a_labram/` is gone too. Raw-EEG foundation models need raw EEG, this dataset ships
differential entropy features, and I cut the path early once that mismatch was clear. None of the
reported results depend on it.

Also absent: my SSH keys, GitHub token and VPN configuration. The eighty-by-two fold export used to
sit in this paragraph too, but it's no longer left out, it's in `hpc_evidence/full_hpc_archive/runs/full_checkpoints/`,
described above. The March 2026 replication weights are back to being absent, though for a
different reason now: not because the protocol is broken, but because of the 500 MB submission
limit. The full explanation and a checksum manifest are above, next to where those weights used to
be.
