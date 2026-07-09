import csv, os, numpy as np
from scipy.io import savemat
from train_maet import load_seed_vii_for_maet

def _make_subject(root):
    for d in ("EEG_features", "EYE_features", "save_info"):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    eeg = {f"de_LDS_{v}": np.zeros((3, 5, 62), dtype=np.float32) for v in range(1, 81)}
    eye = {str(v): np.zeros((3, 33), dtype=np.float32) for v in range(1, 81)}
    savemat(os.path.join(root, "EEG_features", "1.mat"), eeg)
    savemat(os.path.join(root, "EYE_features", "1.mat"), eye)
    for s in range(1, 5):  # 4 sessions x 20 trials
        # Real SEED-VII filenames use a date segment (e.g. 20131127); fixture mirrors this.
        with open(os.path.join(root, "save_info", f"1_20131127_{s}_save_info.csv"),
                  "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            for t in range(20):
                w.writerow([t, f"stim/happy/clip{t}.mp4", (t % 10) + 1])  # col0 idx, col1 path, col2 intensity(1-10)

def test_intensity_present_and_normalised(tmp_path):
    _make_subject(str(tmp_path))
    subs = load_seed_vii_for_maet(str(tmp_path))
    s = subs[0]
    assert "intensity" in s
    assert s["intensity"].shape == s["labels"].shape
    assert s["intensity"].dtype == np.float32
    assert s["intensity"].min() >= 0.0 and s["intensity"].max() <= 1.0
    v1 = s["video_ids"] == 1
    assert len(np.unique(s["intensity"][v1])) == 1
    v2 = s["video_ids"] == 2
    assert s["intensity"][v1][0] != s["intensity"][v2][0]
