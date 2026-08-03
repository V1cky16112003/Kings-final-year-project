#!/usr/bin/env python3
# Plan A: sweep the paper's hyper-parameter grid (§V-A).
#
# The 2x2 ablation in run_ablation.py showed the SEED-VII Table IV gap is not
# an architecture problem (about 0.5 pp) and only partly a protocol one (about
# 7 pp). That leaves tuning as the remaining suspect: paper §V-A tunes the
# hyper-parameters and reports the BEST result it finds ("best prediction
# accuracy of 71.28%"), whereas the ablation ran a single fixed config. This
# script runs the paper's exact grid to see whether tuning accounts for the
# rest of the gap.
#
# The grid, from paper §V-A, subject-dependent:
#     learning rate  in {3e-5, 1e-4, 3e-4}
#     weight decay   in {1e-4, 1e-2, 1e-1}
#     embed dim      in {32, 64}
# which is 18 configurations.
#
# The default model variant is paper_equation, the best of the ablation
# conditions. Everything else, the CV folds, the loaders, the training loop, is
# reused from train_maet.py and run_ablation.py. src/models/maet/ is never
# modified.
#
# Two headline numbers come out of this, and they answer different questions:
#
#   best-of-grid, the paper-faithful one: the highest mean test CV accuracy
#   across the 18 configs under the PAPER-LIKE protocol (global per-subject
#   z-score, no val split, fixed epochs). This mirrors what the paper means by
#   "best prediction accuracy". It is optimistic, because the config is chosen
#   on the test fold, which is what reporting a best result amounts to.
#
#   val-selected, the honest leakage-free one: the same grid under the CLEAN
#   protocol (inner-train z-score, clip-level val split, early stopping). Pick
#   whichever config has the best mean inner-VALIDATION accuracy, then report
#   that config's mean test CV accuracy. Selection never touches the test fold.
#
# The sweep is resumable. Each (config, protocol) unit writes its own json into
# configs/, and re-running skips whatever already finished, so a preemption on
# interruptible_gpu only costs the unit that was in flight. sweep_summary.json
# gets rebuilt from whichever units exist, so even a partial sweep is readable.
#
# Usage
# -----
#   # Full grid, both protocols, on subjects 1-3:
#   python experiments/maet_repro_ablation/run_hp_sweep.py \
#       --data-dir <SEED-VII> --subject 1,2,3 \
#       --output-dir runs/maet_hp_sweep
#
#   # Smoke: 2 configs, subject 1, 3 epochs:
#   python experiments/maet_repro_ablation/run_hp_sweep.py \
#       --data-dir <SEED-VII> --subject 1 --epochs 3 --max-configs 2 \
#       --output-dir runs/hp_smoke
#
#   # Only the paper-faithful half:
#   python experiments/maet_repro_ablation/run_hp_sweep.py \
#       --data-dir <SEED-VII> --protocols paper_like ...

import argparse
import itertools
import json
import logging
import os
import sys

import numpy as np
import torch
import yaml
from torch.utils.data import TensorDataset, DataLoader

# Make the repo root importable when run as a script.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from train_maet import (  # noqa: E402
    NUM_FOLDS,
    clip_level_val_split,
    evaluate_loader,
    load_seed_vii_for_maet,
    select_subjects,
    train_one_fold,
    zscore_fit,
)
from experiments.maet_repro_ablation.run_ablation import (  # noqa: E402
    build_model,
    resolve_device,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("hp_sweep")

TARGET_ACCURACY = 0.7128  # paper Table IV, multimodal EEG+Eye, subject-dependent

# Paper §V-A grid (subject-dependent experiments).
LR_GRID = [3e-5, 1e-4, 3e-4]
WD_GRID = [1e-4, 1e-2, 1e-1]
DIM_GRID = [32, 64]


def grid_configs(max_configs=None):
    # Yield (lr, wd, embed_dim) across the paper grid, lr-major, then wd,
    # then dim.
    combos = list(itertools.product(LR_GRID, WD_GRID, DIM_GRID))
    if max_configs is not None:
        combos = combos[:max_configs]
    return combos


def unit_tag(lr, wd, dim, protocol):
    # A stable, filename-safe id for one (config, protocol) unit. Stability
    # matters here: it is what lets a re-run recognise finished work.
    return f"lr{lr:g}_wd{wd:g}_dim{dim}__{protocol}"


def eval_config(subjects, config, device, protocol, seed, val_frac, variant):
    # Run one config under one protocol across all subjects, 4-fold CV each.
    #
    # Returns a dict of mean and per-subject TEST accuracy. Under the clean
    # protocol it also carries the mean and per-subject inner-VAL accuracy,
    # recovered by evaluating the best-val-restored model that train_one_fold
    # hands back.
    no_val = protocol == "paper_like"
    norm = "global_subject" if protocol == "paper_like" else "inner_train"
    use_amp = device.type == "cuda" and config.get("training", {}).get("use_amp", True)
    batch_size = config.get("training", {}).get("batch_size", 64)

    per_subject_test, per_subject_val = {}, {}

    for subj in subjects:
        sid = subj["subject_id"]
        eeg_raw, eye_raw = subj["eeg"], subj["eye"]
        labels, folds, videos = subj["labels"], subj["fold_ids"], subj["video_ids"]

        # Paper-like normalisation: fit z-score on ALL windows once, pre-split.
        if norm == "global_subject":
            em, es = zscore_fit(eeg_raw)
            ym, ys = zscore_fit(eye_raw)
            eeg_g = (eeg_raw - em) / es
            eye_g = (eye_raw - ym) / ys

        fold_test, fold_val = [], []
        for fold_idx in range(NUM_FOLDS):
            test_mask = folds == fold_idx
            train_mask = ~test_mask
            if test_mask.sum() == 0 or train_mask.sum() == 0:
                continue

            inner_train = train_mask.copy()
            val_mask = np.zeros(len(folds), dtype=bool)
            if not no_val:
                val_within = clip_level_val_split(
                    videos[train_mask], labels[train_mask], val_frac, seed + fold_idx
                )
                idx = np.where(train_mask)[0]
                inner_train[idx[val_within]] = False
                val_mask[idx[val_within]] = True

            if norm == "global_subject":
                tr_eeg, tr_eye = eeg_g[inner_train], eye_g[inner_train]
                te_eeg, te_eye = eeg_g[test_mask], eye_g[test_mask]
                va_eeg = None if no_val else eeg_g[val_mask]
                va_eye = None if no_val else eye_g[val_mask]
            else:  # inner_train: fit z-score on inner-train ONLY (no leakage)
                em, es = zscore_fit(eeg_raw[inner_train])
                ym, ys = zscore_fit(eye_raw[inner_train])
                tr_eeg = (eeg_raw[inner_train] - em) / es
                tr_eye = (eye_raw[inner_train] - ym) / ys
                te_eeg = (eeg_raw[test_mask] - em) / es
                te_eye = (eye_raw[test_mask] - ym) / ys
                va_eeg = None if no_val else (eeg_raw[val_mask] - em) / es
                va_eye = None if no_val else (eye_raw[val_mask] - ym) / ys

            model = build_model(config, variant)
            result = train_one_fold(
                model,
                tr_eeg, tr_eye, labels[inner_train],
                te_eeg, te_eye, labels[test_mask],
                config, device,
                val_eeg=va_eeg, val_eye=va_eye,
                val_labels=None if no_val else labels[val_mask],
            )
            fold_test.append(result["accuracy"])

            # Recover inner-val accuracy: train_one_fold restored the best-val
            # checkpoint into `model` before scoring test, so evaluating it on
            # the val split gives the selection signal with no train_maet edits.
            if not no_val:
                vds = TensorDataset(
                    torch.tensor(va_eeg, dtype=torch.float32),
                    torch.tensor(va_eye, dtype=torch.float32),
                    torch.tensor(labels[val_mask], dtype=torch.long),
                )
                vloader = DataLoader(vds, batch_size=batch_size, shuffle=False)
                vacc, _, _ = evaluate_loader(model, vloader, device, use_amp)
                fold_val.append(float(vacc))

        if fold_test:
            per_subject_test[sid] = float(np.mean(fold_test))
            if fold_val:
                per_subject_val[sid] = float(np.mean(fold_val))

    mean_test = float(np.mean(list(per_subject_test.values()))) if per_subject_test else 0.0
    mean_val = float(np.mean(list(per_subject_val.values()))) if per_subject_val else None
    return {
        "mean_test_acc": mean_test,
        "mean_val_acc": mean_val,
        "per_subject_test": per_subject_test,
        "per_subject_val": per_subject_val,
    }


def summarise(out_dir):
    # Roll every completed unit json up into sweep_summary.json, and print the
    # same thing to the console.
    cfg_dir = os.path.join(out_dir, "configs")
    units = []
    if os.path.isdir(cfg_dir):
        for fn in sorted(os.listdir(cfg_dir)):
            if fn.endswith(".json"):
                with open(os.path.join(cfg_dir, fn)) as f:
                    units.append(json.load(f))

    paper_like = [u for u in units if u["protocol"] == "paper_like"]
    clean = [u for u in units if u["protocol"] == "clean"]

    summary = {
        "target_accuracy": TARGET_ACCURACY,
        "n_units": len(units),
        "grid": {"lr": LR_GRID, "weight_decay": WD_GRID, "embed_dim": DIM_GRID},
    }

    # best-of-grid (paper-faithful): max mean test acc under paper_like.
    best_grid = None
    if paper_like:
        best_grid = max(paper_like, key=lambda u: u["mean_test_acc"])
        summary["best_of_grid"] = {
            "config": best_grid["config"],
            "mean_test_acc": best_grid["mean_test_acc"],
            "gap_to_target": TARGET_ACCURACY - best_grid["mean_test_acc"],
            "selection": "max test CV acc under paper_like (optimistic, paper-faithful)",
        }

    # val-selected (honest): pick best mean val acc under clean -> report its test.
    val_sel = None
    clean_with_val = [u for u in clean if u.get("mean_val_acc") is not None]
    if clean_with_val:
        val_sel = max(clean_with_val, key=lambda u: u["mean_val_acc"])
        summary["val_selected"] = {
            "config": val_sel["config"],
            "selected_by_val_acc": val_sel["mean_val_acc"],
            "mean_test_acc": val_sel["mean_test_acc"],
            "gap_to_target": TARGET_ACCURACY - val_sel["mean_test_acc"],
            "selection": "best inner-val acc under clean (leakage-free)",
        }

    summary["all_units"] = sorted(
        ({"config": u["config"], "protocol": u["protocol"],
          "mean_test_acc": u["mean_test_acc"], "mean_val_acc": u.get("mean_val_acc")}
         for u in units),
        key=lambda u: (u["protocol"], -u["mean_test_acc"]),
    )

    with open(os.path.join(out_dir, "sweep_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Console report.
    print("\n" + "=" * 72)
    print("HP SWEEP SUMMARY  (paper §V-A grid, model = paper_equation)")
    print("=" * 72)
    print(f"Target (paper Table IV, multimodal EEG+Eye): {TARGET_ACCURACY*100:.2f}%")
    print(f"Completed units: {len(units)}  "
          f"(paper_like={len(paper_like)}, clean={len(clean)})\n")

    if paper_like:
        print("--- PAPER-LIKE protocol (test CV acc per config) ---")
        for u in sorted(paper_like, key=lambda u: -u["mean_test_acc"]):
            c = u["config"]
            print(f"  lr={c['lr']:<7g} wd={c['wd']:<6g} dim={c['embed_dim']:<3} "
                  f"-> {u['mean_test_acc']*100:6.2f}%")
    if clean_with_val:
        print("\n--- CLEAN protocol (val acc -> test acc per config) ---")
        for u in sorted(clean_with_val, key=lambda u: -u["mean_val_acc"]):
            c = u["config"]
            print(f"  lr={c['lr']:<7g} wd={c['wd']:<6g} dim={c['embed_dim']:<3} "
                  f"-> val {u['mean_val_acc']*100:6.2f}%  test {u['mean_test_acc']*100:6.2f}%")

    print("\n" + "=" * 72)
    print("HEADLINE NUMBERS")
    print("=" * 72)
    if best_grid:
        c = best_grid["config"]
        print(f"best-of-grid (paper-faithful): {best_grid['mean_test_acc']*100:.2f}%  "
              f"[lr={c['lr']:g} wd={c['wd']:g} dim={c['embed_dim']}]  "
              f"gap {-(TARGET_ACCURACY-best_grid['mean_test_acc'])*100:+.2f}pp")
    if val_sel:
        c = val_sel["config"]
        print(f"val-selected (honest):         {val_sel['mean_test_acc']*100:.2f}%  "
              f"[lr={c['lr']:g} wd={c['wd']:g} dim={c['embed_dim']}]  "
              f"gap {-(TARGET_ACCURACY-val_sel['mean_test_acc'])*100:+.2f}pp")
    print("=" * 72 + "\n")
    print(f"Wrote {os.path.join(out_dir, 'sweep_summary.json')}")
    return summary


def main():
    p = argparse.ArgumentParser(description="MAET HP sweep (paper §V-A grid)")
    p.add_argument("--config", default="configs/maet_seed_vii.yaml")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--output-dir", default="runs/maet_hp_sweep")
    p.add_argument("--subject", default=None,
                   help="Comma-separated subject ids (default: all).")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=None,
                   help="Override training epochs (default: config value).")
    p.add_argument("--model-variant", choices=["official", "paper_equation"],
                   default="paper_equation")
    p.add_argument("--protocols", nargs="+", choices=["paper_like", "clean"],
                   default=["paper_like", "clean"])
    p.add_argument("--max-configs", type=int, default=None,
                   help="Limit number of grid configs (for smoke tests).")
    p.add_argument("--summary-only", action="store_true",
                   help="Skip running; just (re)write sweep_summary.json.")
    args = p.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    if args.epochs is not None:
        config.setdefault("training", {})["epochs"] = args.epochs
    if args.data_dir:
        config.setdefault("dataset", {})["data_dir"] = args.data_dir

    out_dir = args.output_dir
    cfg_dir = os.path.join(out_dir, "configs")
    os.makedirs(cfg_dir, exist_ok=True)

    if args.summary_only:
        summarise(out_dir)
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = resolve_device(args.device)
    logger.info("Device: %s | model=%s | protocols=%s",
                device, args.model_variant, args.protocols)

    data_dir = config.get("dataset", {}).get("data_dir")
    subjects = load_seed_vii_for_maet(data_dir)
    subjects = select_subjects(subjects, args.subject)
    logger.info("Loaded %d subjects: %s",
                len(subjects), [s["subject_id"] for s in subjects])

    combos = grid_configs(args.max_configs)
    # Protocol-major order: finish ALL of protocols[0] before protocols[1] so the
    # paper-faithful best-of-grid (paper_like) lands first and can be reported
    # even before the clean/val-selected half completes.
    units = [(lr, wd, dim, proto)
             for proto in args.protocols
             for (lr, wd, dim) in combos]
    logger.info("Total units to run: %d (%d configs x %d protocols)",
                len(units), len(combos), len(args.protocols))

    for i, (lr, wd, dim, proto) in enumerate(units, 1):
        tag = unit_tag(lr, wd, dim, proto)
        unit_path = os.path.join(cfg_dir, tag + ".json")
        if os.path.exists(unit_path):
            logger.info("[%d/%d] SKIP %s (already done)", i, len(units), tag)
            continue

        logger.info("=" * 72)
        logger.info("[%d/%d] %s | lr=%g wd=%g dim=%d | protocol=%s",
                    i, len(units), tag, lr, wd, dim, proto)
        logger.info("=" * 72)

        run_cfg = {k: (dict(v) if isinstance(v, dict) else v)
                   for k, v in config.items()}
        run_cfg["training"]["learning_rate"] = lr
        run_cfg["training"]["weight_decay"] = wd
        run_cfg["model"]["embed_dim"] = dim

        res = eval_config(subjects, run_cfg, device, proto,
                          args.seed, args.val_frac, args.model_variant)

        unit = {
            "config": {"lr": lr, "wd": wd, "embed_dim": dim},
            "protocol": proto,
            "model_variant": args.model_variant,
            "n_subjects": len(res["per_subject_test"]),
            **res,
        }
        with open(unit_path, "w") as f:
            json.dump(unit, f, indent=2)
        tail = (f"test {res['mean_test_acc']*100:.2f}%"
                + (f" | val {res['mean_val_acc']*100:.2f}%"
                   if res["mean_val_acc"] is not None else ""))
        logger.info("[%d/%d] DONE %s -> %s", i, len(units), tag, tail)

    summarise(out_dir)


if __name__ == "__main__":
    main()
