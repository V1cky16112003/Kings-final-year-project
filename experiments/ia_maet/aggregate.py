# Collate the per-variant dual-protocol JSONs into a single matrix, plus a figure.
import json
import os
import glob
import argparse

ORDER = ["baseline","iw_loss","aux_head","iw_aux","unc_fusion"]

def build_matrix(run_dir):
    units=[]
    for fn in glob.glob(os.path.join(run_dir,"*.json")):
        if os.path.basename(fn) in ("matrix.json", "leakage_summary.json"):
            continue
        units.append(json.load(open(fn)))
    units.sort(key=lambda u: ORDER.index(u["variant"]) if u["variant"] in ORDER else 99)
    base = next((u for u in units if u["variant"]=="baseline"), None)
    bh = base["honest_mean_over_seeds"] if base else None
    rows=[]
    for u in units:
        h = u["honest_mean_over_seeds"]
        l = u["leaky_mean_over_seeds"]
        rows.append({"variant":u["variant"],"honest":h,"leaky":l,
                     "inflation_pp":u["inflation_pp"],
                     "honest_delta_vs_baseline_pp":((h-bh)*100 if bh is not None else 0.0)})
    return {"rows":rows}

def plot_matrix(matrix, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    rows = matrix["rows"]
    labels = [r["variant"] for r in rows]
    x = np.arange(len(rows))
    w = 0.38

    fig, ax = plt.subplots(figsize=(8,4.5))
    ax.bar(x - w / 2, [r["honest"] * 100 for r in rows], w, label="Honest", color="#2563eb")
    ax.bar(x + w / 2, [r["leaky"] * 100 for r in rows], w, label="Leaky (block=44)", color="#b45309")
    ax.axhline(53.4, ls="--", c="#15803d", lw=1, label="Honest MAET 53.4%")
    ax.axhline(71.28, ls="--", c="#b91c1c", lw=1, label="Paper 71.28%")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("IA-MAET: honest vs leaky by variant")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    a = p.parse_args()
    m = build_matrix(a.run_dir)
    json.dump(m, open(os.path.join(a.run_dir, "matrix.json"), "w"), indent=2)
    os.makedirs(os.path.join(a.run_dir, "figures"), exist_ok=True)
    plot_matrix(m, os.path.join(a.run_dir, "figures", "inflation_matrix.png"))
    for r in m["rows"]:
        print(f"{r['variant']:10s} honest={r['honest']*100:5.2f}% leaky={r['leaky']*100:5.2f}% "
              f"infl={r['inflation_pp']:+5.2f}pp  Δhonest_vs_base={r['honest_delta_vs_baseline_pp']:+.2f}pp")

if __name__ == "__main__":
    main()