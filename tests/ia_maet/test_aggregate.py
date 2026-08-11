import json, os
from experiments.ia_maet.aggregate import build_matrix

def test_build_matrix(tmp_path):
    for v,h,l in [("baseline",0.534,0.713),("iw_loss",0.55,0.70)]:
        json.dump({"variant":v,"honest_mean_over_seeds":h,"leaky_mean_over_seeds":l,
                   "inflation_pp":(l-h)*100}, open(tmp_path/f"{v}.json","w"))
    m = build_matrix(str(tmp_path))
    assert m["rows"][0]["variant"] == "baseline"
    assert abs(m["rows"][1]["honest"] - 0.55) < 1e-9
    assert abs(m["rows"][1]["honest_delta_vs_baseline_pp"] - 1.6) < 1e-6
