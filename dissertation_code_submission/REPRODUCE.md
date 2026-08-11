# Reproducing the results

This is the ordered guide to regenerating every number the dissertation reports. Work through it
top to bottom. Each step names the script that produced the result and the file in
`hpc_evidence/` that holds what I got, so you can compare against my run rather than trusting the
number in the report.

Almost everything below needs SEED-VII, which is not in this archive. `DATASET_ACCESS.txt`
explains how to apply for it. The one exception is the first step, which is the point of putting
it first.

## Before anything else

Run `python verify_install.py`. It works offline on a CPU in a few seconds, needs no dataset and
no GPU, and it checks that every dependency imports and that both MAET and DAMS-GCT build and
complete a forward pass. If something is wrong with the environment, this is where you want to
find out, not forty minutes into a cluster job.

## Where the evaluation actually lives

Three harnesses produced everything reported. `train_maet.py` at the archive root is the strict
baseline evaluator: four-fold clip-level cross-validation, z-score statistics fit on training
windows only, early stopping on a validation split carved out at clip granularity.
`experiments/maet_repro_ablation/run_ablation.py` is the ablation tool behind the core findings,
and it is the one that matters most here. `experiments/w3_dams_gct/train_dams_gct.py` wraps the
DAMS-GCT comparison.

Earlier in the project there were several near-duplicate copies of the evaluation loop scattered
across experiment directories. I consolidated them into those three, which is worth knowing if
you go looking for a fourth.

Two paths are here for the record rather than for reuse. `path_a_labram/` was cut early because
raw-EEG foundation models need raw EEG and SEED-VII ships differential entropy features, so it is
not in this archive at all. `path_b_pretraining/` stayed, because a null result is still a
result; it now imports the shared architecture from `src.models.maet` rather than carrying its
own copy.

## Finding 1: the honest baseline, near 53.40%

This is what MAET actually achieves on SEED-VII once the folds are cut at clip boundaries.

Run `python experiments/maet_repro_ablation/run_ablation.py --matrix --data-dir <path to
SEED-VII>`, or submit `scripts/maet_ablation_matrix.slurm` on a cluster. The `--matrix` flag runs
all four quadrants, crossing the clean and paper_like preprocessing protocols with the official
and paper-equation model variants, which is how the report separates the effect of preprocessing
from the effect of the architecture.

Compare against `hpc_evidence/runs/maet_ablation_matrix_35279292/summary.json` for the matrix,
and against `hpc_evidence/runs/maet_tuned_full20_35337654/paper_equation_paper_like/results.json`
for the twenty-subject headline run, which reads 53.40% with a standard deviation of 9.77.

That `results.json` is the authoritative source for the headline number. Its `mean_accuracy` and
`std_accuracy` fields hold 0.53398 and 0.09774, which are the 53.40% and 9.77% quoted throughout
the report. Wherever a helper script prints its own summary of the same run, the JSON is what the
report follows.

## Finding 2: the leakage curve and the cliff at 44

The lead finding. Accuracy depends on how long a contiguous block of windows is allowed to
straddle the train and test folds, and the dependence is not smooth.

Run `python experiments/maet_repro_ablation/run_partial_leakage.py --data-dir <path>
--block-sizes 40,44,48,52,56,64,96`. Pass the block sizes explicitly. The script defaults to
`1,2,4,8,16,clip`, which is the short-block end of the sweep and will not show you the cliff.
`scripts/maet_partial_leakage.slurm` is the cluster launcher. Then draw the figure with `python
experiments/maet_repro_ablation/plot_leakage_curve.py`, which takes no arguments.

My numbers are spread across the `hpc_evidence/runs/partial_leakage_*/leakage_summary.json`
files, because the sweep hit a wall-clock limit and had to be restarted, so it does not sit in one
directory. Block 44 gives 71.45%, which is 0.17pp above the 71.28% the paper reports. Block 64
gives 48.25%. That 23-point drop across a factor of less than one and a half in block size is the
whole argument.

Which job holds which block size, and on how many subjects, matters when reading those files.
Block 32 is in `partial_leakage_35363660`; blocks 40, 44, 52 and 56 are in
`partial_leakage_35386494`; blocks 48, 64 and 96 are in `partial_leakage_35374539`. Every one of
those was run on the full twenty subjects.

Two earlier jobs also touched block 32 and are kept for the record, but neither is the reported
value and neither is a contradiction. `partial_leakage_35350179` ran the short-block end on the
three-subject screen only, where block 32 reads 79.29% on n=3, and `partial_leakage_35361789` was
preempted after four subjects, where it reads 87.81% on n=4. The 83.61% in the report is the
twenty-subject measurement from `35363660`. If you want to confirm the cohort behind any cell,
read the per-block `configs/block_NN.json` file rather than the roll-up: the config carries
`n_subjects` and the full `per_subject_accuracy` map, whereas `leakage_summary.json` records only
`n_units`, the number of block sizes that job swept, and never repeats the subject count.

`python experiments/maet_repro_ablation/run_window_level_split.py --data-dir <path>` takes the
same idea to its limit by splitting at individual windows. It returns exactly 100%, recorded in
`hpc_evidence/runs/window_level_split_35337047/`.

For the paired statistics quoted in Chapter 5, run `python
experiments/maet_repro_ablation/compute_significance_tests.py`, which needs no arguments. It
carries the per-subject accuracies inline, transcribed from the run JSONs named in the comment
above each block, so that the tests can be re-run without the dataset or the cluster. Its
`MAET_53` column means 53.40%, agreeing with `results.json` above; the standard deviation it
prints is the sample form (ddof=1), so it reads 10.03pp where the report quotes the population
form, 9.77pp, taken from the JSON. Its output is checked in at
`experiments/maet_repro_ablation/data/significance_results.json`.

## Finding 3: the Phase-2 comparisons, all null

Three separate attempts to recover the lost accuracy with a better model, none of which worked.
That is the point of reporting them.

DAMS-GCT: `python experiments/w3_dams_gct/train_dams_gct.py --data-dir <path>`, or
`scripts/w3_dams_gct.slurm`. It reaches 42.34% under honest evaluation, in
`hpc_evidence/runs/w3_dams_gct_evaluation/`.

Two honest DAMS-GCT numbers appear in the report and they are not the same measurement. 42.34% is
the native run above, using DAMS-GCT's own clip-level evaluator. 44.03% is DAMS-GCT put through
the block-size sweep harness at block 64, so that it is scored by exactly the same code path as
MAET's 48.25%, and it is that paired version the Wilcoxon test in Chapter 5 uses; it lives in
`hpc_evidence/runs/dams_gct_leaky_35849030/dams_gct_block64_seed42/`. The 1.69pp between them is
the harness, not the model. Quote 42.34% for DAMS-GCT on its own and 44.03% only when comparing
against MAET at block 64.

IA-MAET: run `python experiments/ia_maet/run_dual_protocol.py --data-dir <path> --variant
<name> --seeds 42,1,2` once per variant, where the name is one of `baseline`, `iw_loss`,
`aux_head` or `class_weighted`. `scripts/ia_maet_dual.slurm` takes the data directory and the
variant as its two arguments. Each run evaluates the same model under both protocols and reports
the gap between them, which is the number Chapter 5 uses. All four land between 47.1% and 48.4%
honest, between 72.4% and 72.8% leaky, and within one percentage point of each other on
inflation. The JSONs are in `hpc_evidence/runs/ia_maet/`.

Self-supervised pretraining: `path_b_pretraining/pretrain_maet.py` handles both the masked-feature
pretraining and the finetune, driven by the scripts in `path_b_pretraining/scripts/`. Finetuning
from the pretrained encoder gives 42.48%, training the same model from scratch gives 42.83%, and
a linear probe on the frozen encoder gives 31.38%. Pretraining bought nothing. See
`hpc_evidence/path_b_pretraining/runs/ablate_35536218/`.

## Finding 4: external validation on MultiPhysio-HRC

The leakage effect is not specific to SEED-VII. `python
experiments/multiphysio_validation/run_leakage_sweep.py --data-dir <path to MultiPhysio-HRC>`
runs the same sweep against a different lab, different hardware, different task and features with
no temporal smoothing, over the block sizes `1,2,4,8,16,32,clip` that its shorter trials allow.
`scripts/multiphysio_leakage.slurm` is the launcher.

Then `python experiments/multiphysio_validation/compute_significance.py --run-dir
hpc_evidence/runs/mp_leakage` will recompute every statistic in section 5.9 straight from my
stored sweep, without touching the dataset. It reproduces the +13.81pp inflation, the Wilcoxon
result, and the finding that the honest number sits statistically on top of the majority-class
floor. That last part is the uncomfortable one: under an honest protocol these features say
nothing about self-reported anxiety, yet the window-level split returns 77.69%.

## Supporting analyses

Per-class metrics and the confusion matrix come from `python
experiments/maet_repro_ablation/compute_class_metrics.py`, which reads the stored predictions of
the headline run and writes `data/class_metrics_35337654.json`. Macro-F1 is 0.5325 and disgust is
the weakest class.

The modality and frequency-band ablation is `python
experiments/maet_repro_ablation/compute_feature_importance.py --data-dir <path>`, with
`scripts/feature_importance.slurm` for the cluster. Dropping eye costs 8.15pp and dropping EEG
costs 6.76pp, so both modalities carry real signal; dropping any single frequency band changes
almost nothing. Read the conditions carefully, because the naming inverts: the "EEG only" row is
the run with eye removed, so its 8.15pp drop is the cost of losing eye, and the "eye only" row's
6.76pp is the cost of losing EEG. Results are under
`experiments/maet_repro_ablation/results_feature_importance/feature_importance_35875193/`.

Window similarity, which is the direct measurement of why short blocks leak, is `python
experiments/maet_repro_ablation/compute_window_similarity.py`, with the plot in
`plot_window_similarity.py`.

## Checkpoints

`scripts/w4_export_checkpoint.slurm` exports a single fold. `scripts/export_full_checkpoints.slurm`
regenerates all eighty fold models for each protocol, each one paired with the exact
standardisation statistics that fold depends on. `bash sync_from_hpc.sh` pulls them back from the
cluster.

The weights are in `hpc_evidence/full_hpc_archive/runs/full_checkpoints/`, split into `honest/` and
`leaky/`, eighty fold models each. They are not the original training run's own weights: the
per-fold checkpoints were read for their accuracy and deleted before I thought to keep them, so
what is here is a re-trained set from the identical seed and config. When I ran that re-export it
landed 0.02pp from the reported honest number and 0.29pp from the leaky one.
