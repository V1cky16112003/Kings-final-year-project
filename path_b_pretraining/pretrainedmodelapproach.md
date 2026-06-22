# Path A — Raw-signal EEG Foundation-Model Approach (ARCHIVED / DEFERRED)

> Saved so this route isn't lost. **Not** the route currently being implemented —
> that is Path B (self-supervised pretraining on the existing DE/eye features;
> see `README.md` in this folder). Revisit Path A only if Path B shows a positive,
> significant accuracy delta and there is time budget.

## Why this is a separate path

Off-the-shelf EEG "foundation models" (LaBraM, BENDR, EEGPT, Brant, BrainBERT) are
pretrained on **raw EEG time-series**, not on the **310-dim differential-entropy (DE)
features** this project currently loads. You cannot feed a 310-dim DE vector into LaBraM —
it expects raw signal patches (channels × time). There is likewise **no** pretrained
foundation model for the 33-dim handcrafted eye features.

So using a pretrained model is **not a drop-in** with the current data representation. It
requires going back to the raw SEED-VII EEG recordings and re-building the input pipeline.

## Premise

SEED-VII ships **raw EEG** (not only the precomputed DE features). The natural choice is
**LaBraM** (Large Brain Model, ICLR 2024) — conveniently from the *same lab* as MAET
(Wei-Bang Jiang), so the electrode conventions align.

## Steps (high level)

1. **Obtain raw SEED-VII EEG** on the HPC (separate from `EEG_features/`).
2. **Build LaBraM-compatible preprocessing**: resample to the model's expected rate,
   band-filter, segment into the patch/window layout LaBraM expects, map the 62-channel
   montage to LaBraM's channel vocabulary.
3. **Load pretrained LaBraM weights** (public checkpoint).
4. **Replace MAET's `eeg_transform`** (the `MultiViewEmbedding` front-end) with the LaBraM
   encoder, projecting its output to `embed_dim=64` so the rest of MAET is unchanged.
5. **Keep the eye branch** as-is (or add a small learned eye encoder), and keep MAET's
   fusion + classifier head.
6. **Fine-tune** end-to-end (or with a frozen LaBraM backbone first) on SEED-VII labels,
   using the existing subject-dependent 4-fold protocol in `train_maet.py`.

## Cost / risk

- **Large.** New raw-signal preprocessing pipeline, GPU-heavy pretraining/inference,
  weeks of work. Replaces the input representation entirely, so the validated DE-feature
  results no longer transfer directly.
- **Integration risk:** channel-montage mismatch, sampling-rate assumptions, and the size
  jump from a 310-dim front-end to a full transformer encoder (overfitting risk on the
  small per-subject data is *higher*, not lower).

## When to revisit

Only after Path B is evaluated. If Path B's masked-pretraining gives a real, significant
gain, Path A is the natural follow-on for a stronger EEG representation. If Path B is flat,
Path A is a bigger bet with the same per-subject-data ceiling — weigh carefully against the
project timeline.
