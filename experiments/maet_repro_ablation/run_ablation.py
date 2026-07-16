#!/usr/bin/env python3
"""
run_ablation.py — Controlled MAET reproducibility ablation
==========================================================
Diagnoses the SEED-VII Table IV gap (we cannot reach the paper's 71.28%) by
running a clean 2x2 matrix:  {official, paper_equation} model
                           x {clean, paper_like} protocol.

All four conditions use the SAME subject-dependent 4-fold clip-level CV
(fold = ((video_idx_1based - 1) % 20) // 5), the same data loading, and the
same training loop (reused from train_maet.py). The ONLY things that change
are the model variant and the protocol knobs.

The four canonical conditions
-----------------------------
  cond1_official_clean      official model      + clean protocol
                            (inner train/val split, z-score fit on inner-train
                             only, early stopping on val accuracy)
  cond2_official_paperlike  official model      + paper-like protocol
                            (no val split, train on all 3 folds, global
                             per-subject z-score before fold split, fixed
                             epochs, no early stopping, final checkpoint)
  cond3_papereq_paperlike   paper-equation model + paper-like protocol
  cond4_papereq_clean       paper-equation model + clean protocol

Diagnosis (computed by aggregate_results.py):
  cond1 vs cond2  -> protocol effect      (architecture held = official)
  cond1 vs cond4  -> architecture effect  (protocol held = clean)
  cond3           -> fully paper-faithful reproduction
=> reveals whether the gap is architecture / protocol / both / neither.

NOTE: This is a Table IV replication. Intensity filtering (paper Section V-F /
Table VI) is deliberately NOT applied here.

Usage
-----
  # Full 2x2 matrix on all 20 subjects (writes 4 condition folders):
  python experiments/maet_repro_ablation/run_ablation.py --matrix \
      --data-dir <SEED-VII> --output-dir runs/maet_ablation_matrix_local

  # Smoke test — full matrix on subject 1 only, few epochs:
  python experiments/maet_repro_ablation/run_ablation.py --matrix \
      --subject 1 --epochs 5 --data-dir <SEED-VII> --output-dir runs/smoke

  # A single condition via explicit flags:
  python experiments/maet_repro_ablation/run_ablation.py \
      --model-variant paper_equation --protocol paper_like \
      --subject 1 --data-dir <SEED-VII> --output-dir runs/single
"""

import argparse
import copy
import json
import logging
import os
import sys

import numpy as np
import torch
import yaml

# Make the repo root importable when run as a script.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from train_maet import (  # noqa: E402  (path set above)
    NUM_FOLDS,
    clip_level_val_split,
    load_seed_vii_for_maet,
    select_subjects,
    train_one_fold,
    zscore_fit,
)
from src.models.maet import build_maet  # noqa: E402
from src.models.dams_gct import build_dams_gct_adapter  # noqa: E402
from experiments.maet_repro_ablation.paper_equation_maet import (  # noqa: E402
    build_paper_equation_maet,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ablation")

TARGET_ACCURACY = 0.7128  # paper Table IV, multimodal EEG+Eye, subject-dependent


# ── The four canonical conditions ───────────────────────────────────────────
CONDITIONS = [
    {
        "name": "cond1_official_clean",
        "model_variant": "official",
        "protocol": "clean",
        "norm": "inner_train",
        "no_val": False,
    },
    {
        "name": "cond2_official_paperlike",
        "model_variant": "official",
        "protocol": "paper_like",
        "norm": "global_subject",
        "no_val": True,
    },
    {
        "name": "cond3_papereq_paperlike",
        "model_variant": "paper_equation",
        "protocol": "paper_like",
        "norm": "global_subject",
        "no_val": True,
    },
    {
        "name": "cond4_papereq_clean",
        "model_variant": "paper_equation",
        "protocol": "clean",
        "norm": "inner_train",
        "no_val": False,
    },
]
CONDITIONS_BY_NAME = {c["name"]: c for c in CONDITIONS}


def build_model(config, variant):
    """Dispatch to the official, paper-equation, or band-SE model factory."""
    if variant == "official":
        return build_maet(config)
    if variant == "paper_equation":
        return build_paper_equation_maet(config)
    if variant == "band_se":
        # Feature B (council decision, 12 Jul 2026): paper-equation model with
        # the spectral-spatial band-channel SE gate enabled. Near-identity
        # init, so this is a strict superset of the paper_equation baseline
        # at step 0 — see paper_equation_maet/band_attention.py.
        cfg = copy.deepcopy(config)
        cfg.setdefault("model", {}).setdefault("paper_equation", {})["use_band_se"] = True
        return build_paper_equation_maet(cfg)
    if variant == "temporal_delta":
        # Feature A (13 Jul 2026): paper-equation model with doubled EEG input
        # dim to accept [eeg_norm, delta_eeg] features computed by
        # temporal_context.compute_temporal_delta in run_block_level.
        # eeg_transform goes from 310→620; all other layers unchanged.
        cfg = copy.deepcopy(config)
        base_dim = cfg.get("model", {}).get("eeg_dim", 310)
        cfg.setdefault("model", {})["eeg_dim"] = base_dim * 2
        return build_paper_equation_maet(cfg)
    if variant == "dams_gct":
        # WI-0 (16 Jul 2026): evaluate DAMSGCTAdapter under the leaky protocol
        # to fill the dual-protocol comparison gap (honest result: 42.34%).
        return build_dams_gct_adapter(config)
    if variant == "band_graph":
        # Feature C (16 Jul 2026): per-band spatial GNN tokenizer replacing
        # the flat MultiViewEmbedding on the EEG branch. Adjacency initialised
        # from electrode-distance spatial prior (channel_62_pos.locs).
        cfg = copy.deepcopy(config)
        pe = cfg.setdefault("model", {}).setdefault("paper_equation", {})
        pe["use_band_graph"] = True
        # Auto-resolve locs file: committed alongside band_graph.py in the repo.
        _locs = os.path.join(
            os.path.dirname(__file__),
            "paper_equation_maet",
            "channel_62_pos.locs",
        )
        if os.path.isfile(_locs):
            pe.setdefault("bg_locs_path", _locs)
        return build_paper_equation_maet(cfg)
    raise ValueError(f"Unknown model variant: {variant!r}")


def _protocol_defaults(protocol):
    """Default (norm, no_val) implied by a protocol; explicit flags override."""
    if protocol == "clean":
        return "inner_train", False
    if protocol == "paper_like":
        return "global_subject", True
    raise ValueError(f"Unknown protocol: {protocol!r}")


# ── One condition = 4-fold CV over the selected subjects ─────────────────────

def run_condition(subjects, config, device, condition, out_dir, seed=42, val_frac=0.2):
    """Run a single condition end-to-end and persist results + predictions.

    Returns the in-memory results dict.
    """
    os.makedirs(out_dir, exist_ok=True)
    variant = condition["model_variant"]
    norm = condition["norm"]
    no_val = condition["no_val"]

    logger.info("=" * 72)
    logger.info(
        "CONDITION %s | model=%s | protocol=%s | norm=%s | val=%s",
        condition["name"], variant, condition["protocol"], norm,
        "OFF (fixed epochs, final ckpt)" if no_val else "ON (early stop on val)",
    )
    logger.info("=" * 72)

    per_subject_acc = {}
    per_subject_folds = {}
    predictions = {}
    all_subject_accs = []

    for subj in subjects:
        sid = subj["subject_id"]
        eeg_raw, eye_raw = subj["eeg"], subj["eye"]
        labels, folds, videos = subj["labels"], subj["fold_ids"], subj["video_ids"]

        # Paper-like normalisation: fit z-score on ALL of the subject's windows
        # ONCE, before the fold split (paper §V-D global per-subject z-score).
        if norm == "global_subject":
            em, es = zscore_fit(eeg_raw)
            ym, ys = zscore_fit(eye_raw)
            eeg_norm = (eeg_raw - em) / es
            eye_norm = (eye_raw - ym) / ys

        fold_accs = []
        fold_preds = []
        for fold_idx in range(NUM_FOLDS):
            test_mask = folds == fold_idx
            train_mask = ~test_mask
            if test_mask.sum() == 0 or train_mask.sum() == 0:
                logger.warning("  Subject %s fold %d: empty split, skipping", sid, fold_idx)
                continue

            # ── Train/val split ─────────────────────────────────────────────
            inner_train = train_mask.copy()
            val_mask = np.zeros(len(folds), dtype=bool)
            if not no_val:
                # Clean protocol: clip-level, emotion-stratified val carve-out.
                val_within = clip_level_val_split(
                    videos[train_mask], labels[train_mask], val_frac, seed + fold_idx
                )
                idx = np.where(train_mask)[0]
                inner_train[idx[val_within]] = False
                val_mask[idx[val_within]] = True

            # ── Normalisation ───────────────────────────────────────────────
            if norm == "global_subject":
                tr_eeg, tr_eye = eeg_norm[inner_train], eye_norm[inner_train]
                te_eeg, te_eye = eeg_norm[test_mask], eye_norm[test_mask]
                va_eeg = None if no_val else eeg_norm[val_mask]
                va_eye = None if no_val else eye_norm[val_mask]
            elif norm == "inner_train":
                # Clean protocol: fit z-score on inner-train ONLY (no leakage).
                em, es = zscore_fit(eeg_raw[inner_train])
                ym, ys = zscore_fit(eye_raw[inner_train])
                tr_eeg = (eeg_raw[inner_train] - em) / es
                tr_eye = (eye_raw[inner_train] - ym) / ys
                te_eeg = (eeg_raw[test_mask] - em) / es
                te_eye = (eye_raw[test_mask] - ym) / ys
                va_eeg = None if no_val else (eeg_raw[val_mask] - em) / es
                va_eye = None if no_val else (eye_raw[val_mask] - ym) / ys
            else:
                raise ValueError(f"Unknown norm: {norm!r}")

            logger.info(
                "  Subject %s fold %d/%d — inner_train=%d val=%d test=%d",
                sid, fold_idx + 1, NUM_FOLDS,
                int(inner_train.sum()), int(val_mask.sum()), int(test_mask.sum()),
            )

            model = build_model(config, variant)
            result = train_one_fold(
                model,
                tr_eeg, tr_eye, labels[inner_train],
                te_eeg, te_eye, labels[test_mask],
                config, device,
                val_eeg=va_eeg, val_eye=va_eye,
                val_labels=None if no_val else labels[val_mask],
            )

            fold_accs.append(result["accuracy"])
            fold_preds.append({
                "fold": fold_idx,
                "accuracy": result["accuracy"],
                "video_ids": videos[test_mask].tolist(),  # test-window order
                "preds": result["preds"],
                "labels": result["labels"],
            })
            logger.info("    -> fold %d test accuracy: %.4f", fold_idx + 1, result["accuracy"])

        if fold_accs:
            subj_acc = float(np.mean(fold_accs))
            per_subject_acc[sid] = subj_acc
            per_subject_folds[sid] = [float(a) for a in fold_accs]
            predictions[sid] = {"folds": fold_preds}
            all_subject_accs.append(subj_acc)
            logger.info("  Subject %s — 4-fold mean: %.4f", sid, subj_acc)

    mean_acc = float(np.mean(all_subject_accs)) if all_subject_accs else 0.0
    std_acc = float(np.std(all_subject_accs)) if all_subject_accs else 0.0

    results = {
        "condition": condition,
        "mean_accuracy": mean_acc,
        "std_accuracy": std_acc,
        "n_subjects": len(all_subject_accs),
        "per_subject_accuracy": per_subject_acc,
        "per_subject_fold_accuracy": per_subject_folds,
        "target_accuracy": TARGET_ACCURACY,
        "config": config,
    }

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(out_dir, "predictions.json"), "w") as f:
        json.dump({"condition": condition, "subjects": predictions}, f, indent=2)

    logger.info(
        "CONDITION %s DONE: %.2f%% ± %.2f%% (n=%d) -> %s",
        condition["name"], mean_acc * 100, std_acc * 100, len(all_subject_accs), out_dir,
    )
    return results


def resolve_device(arg):
    if arg != "auto":
        return torch.device(arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def apply_overrides(config, args):
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    if args.lr is not None:
        config["training"]["learning_rate"] = args.lr
    if args.weight_decay is not None:
        config["training"]["weight_decay"] = args.weight_decay
    if args.embed_dim is not None:
        config["model"]["embed_dim"] = args.embed_dim
    if args.data_dir:
        config["dataset"]["data_dir"] = args.data_dir
    return config


def main():
    p = argparse.ArgumentParser(description="MAET reproducibility ablation (2x2 matrix)")
    p.add_argument("--config", default="configs/maet_seed_vii.yaml")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--output-dir", default="runs/maet_ablation_matrix_local")
    p.add_argument("--subject", default=None,
                   help="Comma-separated subject IDs, e.g. '1' or '1,2,3'")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--embed-dim", type=int, default=None)

    # Matrix vs single-condition mode
    p.add_argument("--matrix", action="store_true",
                   help="Run all four canonical conditions into <output-dir>/<condition>/")
    p.add_argument("--conditions", default=None,
                   help="Comma-separated subset of condition names to run in --matrix mode")

    # Single-condition flags (ignored in --matrix mode)
    p.add_argument("--model-variant", choices=["official", "paper_equation"], default="official")
    p.add_argument("--protocol", choices=["clean", "paper_like"], default="clean")
    p.add_argument("--norm", choices=["global_subject", "inner_train"], default=None,
                   help="Override the norm implied by --protocol")
    p.add_argument("--no-val", dest="no_val", action="store_true", default=None,
                   help="Override: disable the inner validation split / early stopping")
    args = p.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    config["_config_path"] = args.config
    config = apply_overrides(config, args)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = resolve_device(args.device)

    logger.info("Loading SEED-VII from %s", config["dataset"]["data_dir"])
    subjects = load_seed_vii_for_maet(config["dataset"]["data_dir"])
    if not subjects:
        logger.error("No subjects loaded!")
        sys.exit(1)
    subjects = select_subjects(subjects, args.subject)
    logger.info("Device: %s | subjects: %s | epochs=%s",
                device, [s["subject_id"] for s in subjects], config["training"]["epochs"])

    os.makedirs(args.output_dir, exist_ok=True)

    if args.matrix:
        wanted = CONDITIONS
        if args.conditions:
            names = {n.strip() for n in args.conditions.split(",") if n.strip()}
            wanted = [c for c in CONDITIONS if c["name"] in names]
            if not wanted:
                logger.error("No matching conditions in --conditions %s", args.conditions)
                sys.exit(1)
        for cond in wanted:
            run_condition(
                subjects, config, device, cond,
                os.path.join(args.output_dir, cond["name"]),
                seed=args.seed, val_frac=args.val_frac,
            )
        # Print + persist the cross-condition summary.
        try:
            from experiments.maet_repro_ablation.aggregate_results import aggregate
            aggregate(args.output_dir)
        except Exception as e:  # aggregation must never crash a completed run
            logger.warning("Aggregation step failed: %s", e)
    else:
        # Single condition from explicit flags; --protocol fills norm/no-val.
        norm, no_val = _protocol_defaults(args.protocol)
        if args.norm is not None:
            norm = args.norm
        if args.no_val is not None:
            no_val = args.no_val
        cond = {
            "name": f"{args.model_variant}_{args.protocol}",
            "model_variant": args.model_variant,
            "protocol": args.protocol,
            "norm": norm,
            "no_val": no_val,
        }
        run_condition(
            subjects, config, device, cond,
            os.path.join(args.output_dir, cond["name"]),
            seed=args.seed, val_frac=args.val_frac,
        )


if __name__ == "__main__":
    main()
