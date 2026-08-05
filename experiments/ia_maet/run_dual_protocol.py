# Run one IA-MAET variant under both protocols and report the inflation delta
# between them.
#
# honest = clip-level folds, train-only z-score, early stopping on val
# leaky   = block_size=44 folds over blocks, global per-subject z-score,
#           fixed epochs
import argparse, json, logging, os, sys
import numpy as np, torch, yaml
from sklearn.model_selection import StratifiedKFold

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _ROOT not in sys.path: sys.path.insert(0, _ROOT)

from train_maet import (NUM_FOLDS, load_seed_vii_for_maet, select_subjects,
                        zscore_fit, clip_level_val_split, train_one_fold)
from src.models.maet import build_maet
from src.models.ia_maet import build_ia_maet
from experiments.maet_repro_ablation.run_partial_leakage import build_block_ids
from experiments.maet_repro_ablation.run_ablation import resolve_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("ia_dual")

def _make_model(config, variant):
    if variant in ("aux_head", "iw_aux"):
        return build_ia_maet(config, aux_intensity=True)
    return build_maet(config)

def _loss_cfg(variant):
    if variant == "baseline": return {"mode": "plain"}
    if variant == "iw_loss":  return {"mode": "iw"}
    if variant == "class_weighted": return {"mode": "weighted"}
    return {"mode": "multitask", "lambda_intensity": 0.3}

def _honest(subj, config, device, variant, seed, val_frac=0.2):
    eeg, eye, labels = subj["eeg"], subj["eye"], subj["labels"]
    folds, videos, inten = subj["fold_ids"], subj["video_ids"], subj["intensity"]
    accs = []
    for f in range(NUM_FOLDS):
        test_mask = folds == f
        train_mask = ~test_mask
        if test_mask.sum()==0 or train_mask.sum()==0: continue
        val_within = clip_level_val_split(videos[train_mask], labels[train_mask], val_frac, seed+f)
        inner = train_mask.copy()
        inner[np.where(train_mask)[0][val_within]] = False
        val_glob = np.zeros(len(folds), bool)
        val_glob[np.where(train_mask)[0][val_within]] = True
        em, es = zscore_fit(eeg[inner])
        ym, ys = zscore_fit(eye[inner])
        zse = lambda x: (x - em) / es
        zsy = lambda x: (x - ym) / ys
        r = train_one_fold(_make_model(config,variant),
            zse(eeg[inner]), zsy(eye[inner]), labels[inner],
            zse(eeg[test_mask]), zsy(eye[test_mask]), labels[test_mask],
            config, device,
            val_eeg=zse(eeg[val_glob]), val_eye=zsy(eye[val_glob]), val_labels=labels[val_glob],
            train_intensity=inten[inner], loss_cfg=_loss_cfg(variant))
        accs.append(r["accuracy"])
    return float(np.mean(accs)) if accs else 0.0

def _leaky(subj, config, device, variant, seed, block_size=44):
    eeg, eye, labels = subj["eeg"], subj["eye"], subj["labels"]
    videos, inten = subj["video_ids"], subj["intensity"]
    em, es = zscore_fit(eeg)
    ym, ys = zscore_fit(eye)
    eegn = (eeg - em) / es
    eyen = (eye - ym) / ys
    block_ids = build_block_ids(videos, block_size)
    ublocks = np.unique(block_ids)
    blabels = np.array([labels[block_ids==b][0] for b in ublocks])
    skf = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=seed)
    accs = []
    for tr, te in skf.split(ublocks, blabels):
        trm = np.isin(block_ids, ublocks[tr])
        tem = np.isin(block_ids, ublocks[te])
        r = train_one_fold(_make_model(config,variant),
            eegn[trm], eyen[trm], labels[trm], eegn[tem], eyen[tem], labels[tem],
            config, device,
            train_intensity=inten[trm], loss_cfg=_loss_cfg(variant))
        accs.append(r["accuracy"])
    return float(np.mean(accs)) if accs else 0.0

def run_variant_one_subject(subj, config, device, variant, block_size, seed):
    h = _honest(subj, config, device, variant, seed)
    l = _leaky(subj, config, device, variant, seed, block_size)
    return {"honest": h, "leaky": l, "inflation_pp": (l-h)*100}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/ia_maet.yaml")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--subject", default=None)
    p.add_argument("--variant", required=True, choices=["baseline","iw_loss","aux_head","iw_aux","class_weighted"])
    p.add_argument("--block-size", type=int, default=44)
    p.add_argument("--seeds", default="42")
    p.add_argument("--device", default="auto")
    p.add_argument("--output-dir", default="runs/ia_maet")
    a = p.parse_args()
    with open(a.config) as f: config = yaml.safe_load(f)
    device = resolve_device(a.device)
    subjects = select_subjects(load_seed_vii_for_maet(a.data_dir), a.subject)
    os.makedirs(a.output_dir, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(",")]
    per_seed = []
    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        hs, ls = [], []
        for subj in subjects:
            r = run_variant_one_subject(subj, config, device, a.variant, a.block_size, seed)
            hs.append(r["honest"]); ls.append(r["leaky"])
            logger.info("seed=%d subj=%s honest=%.4f leaky=%.4f", seed, subj["subject_id"], r["honest"], r["leaky"])
        per_seed.append({"seed":seed,"honest_mean":float(np.mean(hs)),"honest_std":float(np.std(hs)),
                         "leaky_mean":float(np.mean(ls)),"leaky_std":float(np.std(ls))})
    hm = float(np.mean([s["honest_mean"] for s in per_seed]))
    lm = float(np.mean([s["leaky_mean"] for s in per_seed]))
    out = {"variant":a.variant,"block_size":a.block_size,"seeds":seeds,
           "per_seed":per_seed,"honest_mean_over_seeds":hm,"leaky_mean_over_seeds":lm,
           "inflation_pp":(lm-hm)*100,"config":config}
    with open(os.path.join(a.output_dir, f"{a.variant}.json"),"w") as f: json.dump(out,f,indent=2)
    logger.info("VARIANT %s: honest=%.2f%% leaky=%.2f%% inflation=%.2fpp", a.variant, hm*100, lm*100, (lm-hm)*100)

if __name__ == "__main__": main()
