# Paired significance tests across the per-subject accuracies.
#
# Four comparisons:
#   1. MAET leaky (block=44) against MAET honest (block=64), which quantifies
#      the leakage inflation
#   2. MAET honest (block=64) against DAMS-GCT honest (block=64): is DAMS-GCT
#      significantly worse?
#   3. MAET leaky (block=44) against DAMS-GCT leaky (block=44), the same
#      comparison on the leaky side
#   4. Chance (14.3%) against MAET honest (block=64), i.e. the above-chance test
#
# Wilcoxon signed-rank is the primary test, non-parametric and n=20, with a
# paired t-test as secondary. Bonferroni correction across the 4 comparisons.

import json
import numpy as np
from pathlib import Path
from scipy import stats

BASE = Path(__file__).parent.parent.parent  # repo root

# ---------------------------------------------------------------------------
# Hardcoded per-subject accuracies from HPC result JSONs
# (pulled 2026-07-18; seed=42 in all cases)
# ---------------------------------------------------------------------------

MAET_LEAKY_B44 = {          # partial_leakage_35386494/configs/block_44.json
    1: 0.6715, 2: 0.6969, 3: 0.6683, 4: 0.6940, 5: 0.7444,
    6: 0.7225, 7: 0.7210, 8: 0.7533, 9: 0.7371, 10: 0.6872,
    11: 0.7080, 12: 0.7916, 13: 0.6836, 14: 0.7971, 15: 0.6626,
    16: 0.7395, 17: 0.6846, 18: 0.7241, 19: 0.7209, 20: 0.6812,
}

MAET_HONEST_B64 = {          # partial_leakage_35374539/configs/block_64.json
    1: 0.4276, 2: 0.3580, 3: 0.3368, 4: 0.5173, 5: 0.5865,
    6: 0.4800, 7: 0.5741, 8: 0.4615, 9: 0.4848, 10: 0.4523,
    11: 0.4929, 12: 0.6065, 13: 0.4626, 14: 0.6086, 15: 0.4213,
    16: 0.4738, 17: 0.3512, 18: 0.4724, 19: 0.6145, 20: 0.4677,
}

MAET_HONEST_53 = {           # maet_tuned_full20_35337654/paper_equation_paper_like/results.json
    1: 0.3872, 2: 0.4495, 3: 0.3945, 4: 0.5876, 5: 0.6865,
    6: 0.5478, 7: 0.6649, 8: 0.5404, 9: 0.5405, 10: 0.4341,
    11: 0.4966, 12: 0.6063, 13: 0.5189, 14: 0.7527, 15: 0.4656,
    16: 0.5566, 17: 0.3994, 18: 0.4940, 19: 0.6328, 20: 0.5237,
}                            # mean 53.40%, std 9.77% — matches results.json

DAMS_GCT_LEAKY_B44 = {      # dams_gct_leaky_35849030/dams_gct_block44_seed42/configs/block_44.json
    1: 0.6364, 2: 0.6539, 3: 0.6672, 4: 0.6971, 5: 0.7350,
    6: 0.6701, 7: 0.7246, 8: 0.6342, 9: 0.6080, 10: 0.6973,
    11: 0.6622, 12: 0.7382, 13: 0.6719, 14: 0.7194, 15: 0.6453,
    16: 0.6815, 17: 0.6089, 18: 0.6268, 19: 0.6815, 20: 0.6105,
}

DAMS_GCT_HONEST_B64 = {     # dams_gct_leaky_35849030/dams_gct_block64_seed42/configs/block_64.json
    1: 0.3895, 2: 0.3114, 3: 0.3394, 4: 0.4660, 5: 0.4801,
    6: 0.4933, 7: 0.5371, 8: 0.4069, 9: 0.3072, 10: 0.4507,
    11: 0.4973, 12: 0.5244, 13: 0.5246, 14: 0.4773, 15: 0.3851,
    16: 0.4687, 17: 0.4411, 18: 0.4475, 19: 0.4663, 20: 0.3926,
}

CHANCE = 1 / 7  # 7-class uniform


def _arr(d):
    return np.array([d[k] for k in sorted(d)])


def bootstrap_ci(a, b, n_boot=10000, seed=0):
    # 95% bootstrap CI on mean(a - b), percentile method.
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = a - b
    boot_means = np.array([
        np.mean(rng.choice(diffs, size=n, replace=True))
        for _ in range(n_boot)
    ])
    return float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def wilcoxon_paired(a, b, name):
    diff = a - b
    stat, p = stats.wilcoxon(diff, alternative="two-sided")
    mean_diff = np.mean(diff)
    ci_lo, ci_hi = bootstrap_ci(a, b)
    return {
        "comparison": name,
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "mean_diff": float(mean_diff),
        "ci_95_bootstrap": (float(ci_lo), float(ci_hi)),
        "wilcoxon_stat": float(stat),
        "p_value": float(p),
    }


def one_sample_vs_chance(a, chance, name):
    stat, p = stats.wilcoxon(a - chance, alternative="greater")
    return {
        "comparison": name,
        "mean_a": float(np.mean(a)),
        "chance": float(chance),
        "mean_diff_above_chance": float(np.mean(a) - chance),
        "wilcoxon_stat": float(stat),
        "p_value": float(p),
    }


def run():
    n_comparisons = 4  # Bonferroni
    alpha = 0.05
    alpha_corrected = alpha / n_comparisons

    maet_leaky   = _arr(MAET_LEAKY_B44)
    maet_honest  = _arr(MAET_HONEST_B64)
    maet_honest2 = _arr(MAET_HONEST_53)
    dams_leaky   = _arr(DAMS_GCT_LEAKY_B44)
    dams_honest  = _arr(DAMS_GCT_HONEST_B64)

    tests = [
        wilcoxon_paired(maet_leaky,  maet_honest,  "MAET leaky(b44) vs MAET honest(b64)"),
        wilcoxon_paired(maet_honest, dams_honest,  "MAET honest(b64) vs DAMS-GCT honest(b64)"),
        wilcoxon_paired(maet_leaky,  dams_leaky,   "MAET leaky(b44) vs DAMS-GCT leaky(b44)"),
        one_sample_vs_chance(maet_honest, CHANCE,  "MAET honest(b64) vs chance (14.3%)"),
    ]

    print("=" * 72)
    print("PAIRED SIGNIFICANCE TESTS  (Wilcoxon signed-rank, n=20 subjects)")
    print(f"Bonferroni-corrected α = {alpha_corrected:.4f}  (4 comparisons)")
    print("=" * 72)

    for t in tests:
        sig = t["p_value"] < alpha_corrected
        sig_raw = t["p_value"] < alpha
        print(f"\n{t['comparison']}")
        if "mean_b" in t:
            print(f"  A mean={t['mean_a']*100:.2f}%  B mean={t['mean_b']*100:.2f}%"
                  f"  diff={t['mean_diff']*100:+.2f}pp"
                  f"  95% CI=[{t['ci_95_bootstrap'][0]*100:+.2f}, {t['ci_95_bootstrap'][1]*100:+.2f}]pp")
        else:
            print(f"  Model mean={t['mean_a']*100:.2f}%  chance={t['chance']*100:.2f}%"
                  f"  diff above chance={t['mean_diff_above_chance']*100:+.2f}pp")
        print(f"  W={t['wilcoxon_stat']:.1f}  p={t['p_value']:.4e}"
              f"  {'*** SIGNIFICANT (Bonferroni)' if sig else ('* significant (uncorrected)' if sig_raw else 'not significant')}")

    print("\n" + "=" * 72)
    print("EFFECT SIZES (paired Cohen's d)")
    pairs = [
        ("MAET leaky vs honest", maet_leaky, maet_honest),
        ("MAET honest vs DAMS-GCT honest", maet_honest, dams_honest),
        ("MAET leaky vs DAMS-GCT leaky", maet_leaky, dams_leaky),
    ]
    for label, a, b in pairs:
        diff = a - b
        d = np.mean(diff) / np.std(diff, ddof=1)
        print(f"  {label}: d={d:.3f}")

    print("\n" + "=" * 72)
    print("PER-SUBJECT TABLE (sorted by subject ID)")
    print(f"{'Subj':>4}  {'MAET_leaky':>10}  {'MAET_hon':>10}  {'DAMSGCT_hon':>11}  {'DAMSGCT_lk':>10}  {'MAET_53':>8}")
    for i in range(1, 21):
        print(f"  {i:2d}   {MAET_LEAKY_B44[i]*100:9.2f}%  {MAET_HONEST_B64[i]*100:9.2f}%"
              f"  {DAMS_GCT_HONEST_B64[i]*100:10.2f}%  {DAMS_GCT_LEAKY_B44[i]*100:9.2f}%"
              f"  {MAET_HONEST_53[i]*100:7.2f}%")
    print(f"  {'mean':>2}   {np.mean(maet_leaky)*100:9.2f}%  {np.mean(maet_honest)*100:9.2f}%"
          f"  {np.mean(dams_honest)*100:10.2f}%  {np.mean(dams_leaky)*100:9.2f}%"
          f"  {np.mean(maet_honest2)*100:7.2f}%")
    print(f"  {'std':>2}   {np.std(maet_leaky, ddof=1)*100:9.2f}pp {np.std(maet_honest, ddof=1)*100:9.2f}pp"
          f"  {np.std(dams_honest, ddof=1)*100:10.2f}pp {np.std(dams_leaky, ddof=1)*100:9.2f}pp"
          f"  {np.std(maet_honest2, ddof=1)*100:7.2f}pp")


if __name__ == "__main__":
    run()
