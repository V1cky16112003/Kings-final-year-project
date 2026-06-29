#!/usr/bin/env python3
"""
aggregate_results.py — summarise the MAET reproducibility ablation
==================================================================
Reads the four `results.json` files written by run_ablation.py and prints:
  - mean accuracy and std accuracy per condition
  - per-subject accuracy table (rows = subjects, cols = conditions)
  - a 2x2 model x protocol comparison table
  - a diagnosis: is the 71.28% gap due to architecture, protocol, both, or
    neither?

Standalone:
  python experiments/maet_repro_ablation/aggregate_results.py runs/maet_ablation_matrix_<JOBID>
"""

import argparse
import json
import os

TARGET = 0.7128
TOL = 0.03  # how close to target counts as "reached"

# Canonical names (must match run_ablation.CONDITIONS).
C1 = "cond1_official_clean"        # official + clean
C2 = "cond2_official_paperlike"    # official + paper-like
C3 = "cond3_papereq_paperlike"     # paper-equation + paper-like  (full repro)
C4 = "cond4_papereq_clean"         # paper-equation + clean

ORDER = [C1, C2, C3, C4]
PRETTY = {
    C1: "official + clean",
    C2: "official + paper-like",
    C3: "paper-eq + paper-like",
    C4: "paper-eq + clean",
}


def load_condition_results(base_dir):
    """Return {condition_name: results_dict} for every results.json found."""
    found = {}
    for name in os.listdir(base_dir):
        path = os.path.join(base_dir, name, "results.json")
        if os.path.isfile(path):
            with open(path) as f:
                found[name] = json.load(f)
    return found


def _fmt_pct(x):
    return f"{x * 100:6.2f}%" if x is not None else "   ---"


def _print_per_condition(results):
    print("\n" + "=" * 72)
    print("PER-CONDITION SUMMARY")
    print("=" * 72)
    print(f"{'condition':<28}{'mean':>10}{'std':>10}{'n':>5}{'vs target':>12}")
    print("-" * 72)
    for name in ORDER:
        if name not in results:
            continue
        r = results[name]
        gap = TARGET - r["mean_accuracy"]
        print(f"{PRETTY.get(name, name):<28}"
              f"{_fmt_pct(r['mean_accuracy']):>10}"
              f"{_fmt_pct(r['std_accuracy']):>10}"
              f"{r['n_subjects']:>5}"
              f"{gap * 100:>+11.2f}")
    # Any non-canonical conditions present.
    for name in sorted(results):
        if name not in ORDER:
            r = results[name]
            print(f"{name:<28}{_fmt_pct(r['mean_accuracy']):>10}"
                  f"{_fmt_pct(r['std_accuracy']):>10}{r['n_subjects']:>5}")
    print(f"\nTarget (paper Table IV, multimodal EEG+Eye): {_fmt_pct(TARGET)}")


def _print_per_subject(results):
    present = [n for n in ORDER if n in results]
    if not present:
        return
    subjects = set()
    for n in present:
        subjects.update(results[n]["per_subject_accuracy"].keys())
    subjects = sorted(subjects, key=lambda s: (len(s), s))

    print("\n" + "=" * 72)
    print("PER-SUBJECT ACCURACY")
    print("=" * 72)
    header = f"{'subj':<6}" + "".join(f"{PRETTY[n].split(' + ')[0]+'/'+PRETTY[n].split(' + ')[1]:>22}" for n in present)
    # Shorter column labels.
    short = {C1: "off/clean", C2: "off/paper", C3: "peq/paper", C4: "peq/clean"}
    header = f"{'subj':<6}" + "".join(f"{short.get(n, n):>12}" for n in present)
    print(header)
    print("-" * len(header))
    for s in subjects:
        row = f"{s:<6}"
        for n in present:
            acc = results[n]["per_subject_accuracy"].get(s)
            row += f"{_fmt_pct(acc):>12}"
        print(row)


def _means(results):
    return {n: (results[n]["mean_accuracy"] if n in results else None) for n in ORDER}


def _print_matrix(results):
    m = _means(results)
    print("\n" + "=" * 72)
    print("2x2 COMPARISON  (model variant x protocol)")
    print("=" * 72)
    print(f"{'':<18}{'clean protocol':>20}{'paper-like protocol':>22}")
    print("-" * 60)
    print(f"{'official model':<18}{_fmt_pct(m[C1]):>20}{_fmt_pct(m[C2]):>22}")
    print(f"{'paper-equation':<18}{_fmt_pct(m[C4]):>20}{_fmt_pct(m[C3]):>22}")
    return m


def _print_diagnosis(m):
    print("\n" + "=" * 72)
    print("DIAGNOSIS")
    print("=" * 72)

    have_all = all(m[n] is not None for n in ORDER)
    if not have_all:
        missing = [PRETTY[n] for n in ORDER if m[n] is None]
        print(f"Incomplete matrix — missing: {', '.join(missing)}.")
        print("Run the full --matrix to get a verdict.")
        return None

    # Effects (positive = moving toward the paper number).
    protocol_official = m[C2] - m[C1]   # protocol effect, official architecture
    protocol_papereq = m[C3] - m[C4]    # protocol effect, paper-eq architecture
    arch_clean = m[C4] - m[C1]          # architecture effect, clean protocol
    arch_paperlike = m[C3] - m[C2]      # architecture effect, paper-like protocol
    combined = m[C3] - m[C1]            # both changes together
    repro = m[C3]                       # fully paper-faithful condition
    remaining = TARGET - repro

    def line(label, val):
        print(f"  {label:<46}{val * 100:>+8.2f} pp")

    print("Isolated effects (percentage points of accuracy):")
    line("Protocol effect  (official:  cond2 - cond1)", protocol_official)
    line("Protocol effect  (paper-eq:  cond3 - cond4)", protocol_papereq)
    line("Architecture eff (clean:     cond4 - cond1)", arch_clean)
    line("Architecture eff (paper-like:cond3 - cond2)", arch_paperlike)
    line("Combined         (cond3 - cond1)", combined)
    print(f"\nFully paper-faithful condition (cond3): {repro * 100:.2f}%")
    print(f"Remaining gap to 71.28% target:        {remaining * 100:+.2f} pp")

    # Average each factor's contribution across the two slices.
    prot = (protocol_official + protocol_papereq) / 2.0
    arch = (arch_clean + arch_paperlike) / 2.0
    reached = remaining <= TOL
    meaningful = 0.02  # >2pp counts as a real contribution

    print("\nVerdict:")
    if reached:
        prot_big = prot > meaningful
        arch_big = arch > meaningful
        if prot_big and arch_big:
            verdict = ("BOTH — target is reached only when protocol AND "
                       "architecture are made paper-faithful.")
        elif prot_big:
            verdict = ("PROTOCOL mismatch — the protocol change alone closes "
                       "most of the gap; architecture barely matters.")
        elif arch_big:
            verdict = ("ARCHITECTURE mismatch — the paper-equation model alone "
                       "closes most of the gap; protocol barely matters.")
        else:
            verdict = ("NEITHER (individually) — target reached but neither "
                       "factor dominates; they interact.")
        print(f"  Target REACHED (cond3 within {TOL*100:.0f}pp). {verdict}")
    else:
        dominant = "protocol" if prot >= arch else "architecture"
        print(f"  Target NOT reached — {remaining*100:.2f}pp still unexplained.")
        print(f"  NEITHER architecture nor protocol fully closes the gap.")
        print(f"  Larger single contributor: {dominant} "
              f"(protocol={prot*100:+.2f}pp, architecture={arch*100:+.2f}pp).")
        print("  Likely remaining factors: HP grid, feature pipeline (LDS, "
              "windowing), label mapping, or train/test split details.")

    return {
        "protocol_effect_official": protocol_official,
        "protocol_effect_papereq": protocol_papereq,
        "architecture_effect_clean": arch_clean,
        "architecture_effect_paperlike": arch_paperlike,
        "combined_effect": combined,
        "repro_accuracy": repro,
        "remaining_gap": remaining,
        "target_reached": bool(reached),
    }


def aggregate(base_dir):
    """Print the full summary, write summary.json, and return the summary dict."""
    results = load_condition_results(base_dir)
    if not results:
        print(f"No results.json found under {base_dir}")
        return None

    _print_per_condition(results)
    _print_per_subject(results)
    m = _print_matrix(results)
    diagnosis = _print_diagnosis(m)

    summary = {
        "base_dir": base_dir,
        "target_accuracy": TARGET,
        "conditions": {
            n: {
                "mean_accuracy": results[n]["mean_accuracy"],
                "std_accuracy": results[n]["std_accuracy"],
                "n_subjects": results[n]["n_subjects"],
            }
            for n in results
        },
        "diagnosis": diagnosis,
    }
    out = os.path.join(base_dir, "summary.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {out}")
    return summary


def main():
    p = argparse.ArgumentParser(description="Aggregate MAET ablation results")
    p.add_argument("base_dir", help="runs/maet_ablation_matrix_<JOBID>")
    args = p.parse_args()
    aggregate(args.base_dir)


if __name__ == "__main__":
    main()
