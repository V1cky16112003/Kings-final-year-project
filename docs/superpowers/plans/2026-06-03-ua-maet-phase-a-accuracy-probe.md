# UA-MAET Phase-A Accuracy Probe — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a cheap, leak-free probe that tests whether the two raw-accuracy levers — **soft intensity-weighting** and a **GNN EEG encoder** — beat the verified 52.46% MAET baseline on a handful of SEED-VII subjects, producing a clear go/no-go before any of the full uncertainty system is built.

**Architecture:** A new, self-contained package `src/models/ua_maet/` plus a `train_probe.py` CLI. It **imports the Phase-1 code read-only** (`train_maet.py` helpers, `src/models/maet/`, `src/models/graph_encoder.py`) and never modifies it. The probe reuses the exact Phase-1 CV protocol (clip-level 4-fold, global-subject z-score, val early-stopping) and varies only two things: the EEG encoder (MAET vs GNN) and the loss weighting (uniform vs intensity-soft-weighted). Four conditions are compared per subject against the stored baseline in `runs/maet_full_filtered/results.json`.

**Tech Stack:** Python, PyTorch (CUDA on HPC A100 / CPU for unit tests), NumPy, SciPy (`.mat` loading), pytest, YAML, SLURM.

**Git policy (from CLAUDE.md):** this project commits only when Vignesh asks. Each "Commit" step below is a checkpoint — stage the changes and keep a clean tree; perform the actual `git commit` only when he approves a batch. All work happens on a feature branch `phase2-uamaet-probe` (never on the default branch).

## Execution Environment — HPC only (no local compute)

The Mac runs **editing, git, and rsync only — never Python/pytest/training.** All execution happens on King's CREATE HPC. Confirmed working (2026-06-03): non-interactive SSH to `erc-hpc-login1`, `sbatch` at `/usr/bin/sbatch`, dataset present at `/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII`, sync dir `~/Kings_Final_Year_Project_Sync`. The conda Python is `~/.conda/envs/emotion_env/bin/python` (plain `python` is not on the login-node PATH).

**One-time setup — `pytest` is NOT yet in `emotion_env`:**
```bash
ssh k25033735@hpc.create.kcl.ac.uk \
  '~/.conda/envs/emotion_env/bin/python -m pip install pytest'
```

**Every "Run:" step in this plan executes on HPC, not on the Mac.** Translate them as:

- **Sync after any local edit** (rsync runs locally — file transfer only, no compute):
  ```bash
  bash sync_to_hpc.sh
  ```
- **Any `python` / `pytest` step → HPC login node** (the unit/smoke tests are CPU and seconds-long, so no SLURM is needed). For a step that reads `Run: python -m pytest <args>`, do:
  ```bash
  bash sync_to_hpc.sh && ssh k25033735@hpc.create.kcl.ac.uk \
    'cd ~/Kings_Final_Year_Project_Sync && export PYTHONNOUSERSITE=1 && \
     ~/.conda/envs/emotion_env/bin/python -m pytest <args>'
  ```
  (Substitute `python -m pytest <args>` with whatever the step's command is — e.g. `python -c "..."`.)
- **The GPU probe → SLURM batch** (Task 9), submitted with `sbatch` over SSH.

Per-task loop: edit locally → `bash sync_to_hpc.sh` → run that task's command on the login node over SSH → fix & re-sync if red. **Never run python/pytest on the Mac.**

---

**The four probe conditions:**

| Condition | EEG encoder | Loss weighting | Windows used |
|---|---|---|---|
| `baseline` | MAET (`build_maet`) | uniform CE | hard filter (intensity > 50, neutral kept) |
| `softweight` | MAET (`build_maet`) | intensity-weighted CE | **all** windows |
| `gnn` | `GnnEyeModel` | uniform CE | hard filter (intensity > 50, neutral kept) |
| `both` | `GnnEyeModel` | intensity-weighted CE | **all** windows |

**Gate:** if `softweight`, `gnn`, or `both` beats the matched per-subject baseline mean → proceed to Phase B. If none does → reassess before investing weeks.

---

## File Structure

**New files only — Phase-1 files are never edited.**

- `src/models/ua_maet/__init__.py` — package exports.
- `src/models/ua_maet/gnn_eeg_model.py` — `eeg_vector_to_nodes()`, `GnnEyeModel`, `build_gnn_eye_model()`. The probe-grade GNN+Eye model (matches MAET's `forward(eeg=, eye=) → {logits, probs}` interface).
- `src/models/ua_maet/losses.py` — `weighted_cross_entropy()`.
- `src/models/ua_maet/probe_data.py` — `load_seed_vii_with_intensity()`, `apply_hard_filter()`, `intensity_to_weights()`.
- `src/models/ua_maet/probe_train.py` — `train_one_fold_weighted()`, `run_probe_evaluation()`.
- `src/models/ua_maet/baseline_compare.py` — `compare_to_baseline()`.
- `train_probe.py` — CLI runner (root, alongside `train_maet.py`; does not import-time touch it beyond read-only).
- `configs/ua_maet_probe.yaml` — probe config (MAET HPs + GNN HPs).
- `scripts/probe_uamaet.slurm` — HPC job.
- `tests/test_ua_maet_probe.py` — unit + smoke tests.
- `tests/conftest.py` — adds repo root to `sys.path` so `src` and `train_maet` import under pytest.

Each file has one responsibility; nothing here exceeds ~150 lines.

---

## Task 0: Branch + package scaffold

**Files:**
- Create: `src/models/ua_maet/__init__.py`
- Create: `tests/conftest.py`
- Test: `tests/test_ua_maet_probe.py`

- [ ] **Step 1: Create the feature branch**

Run:
```bash
cd "/Users/v1cky1611/Documents/King's final year project"
git checkout -b phase2-uamaet-probe
```
Expected: `Switched to a new branch 'phase2-uamaet-probe'`

- [ ] **Step 2: Write the failing test**

Create `tests/conftest.py`:
```python
import os
import sys

# Ensure the repo root is importable so `src.*` and `train_maet` resolve under pytest.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
```

Create `tests/test_ua_maet_probe.py`:
```python
import numpy as np
import torch


def test_package_imports():
    import src.models.ua_maet as ua
    assert hasattr(ua, "GnnEyeModel")
    assert hasattr(ua, "build_gnn_eye_model")
    assert hasattr(ua, "weighted_cross_entropy")
```

- [ ] **Step 3: Run test to verify it fails**

Run: `python -m pytest tests/test_ua_maet_probe.py::test_package_imports -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.models.ua_maet'`

- [ ] **Step 4: Create the package `__init__.py`**

Create `src/models/ua_maet/__init__.py`:
```python
"""UA-MAET — uncertainty-aware MER (Phase 2). Phase-A accuracy probe components."""
from src.models.ua_maet.gnn_eeg_model import (
    GnnEyeModel,
    build_gnn_eye_model,
    eeg_vector_to_nodes,
)
from src.models.ua_maet.losses import weighted_cross_entropy

__all__ = [
    "GnnEyeModel",
    "build_gnn_eye_model",
    "eeg_vector_to_nodes",
    "weighted_cross_entropy",
]
```

(The imports will fail until Tasks 1–2 create those modules; that is expected. Implement Task 1 and Task 2 before re-running this import test, or temporarily comment the imports. To keep tasks independently runnable, create the two referenced modules as empty stubs now:)

Create `src/models/ua_maet/losses.py` (stub, completed in Task 3):
```python
def weighted_cross_entropy(*args, **kwargs):
    raise NotImplementedError
```

Create `src/models/ua_maet/gnn_eeg_model.py` (stub, completed in Tasks 1–2):
```python
def eeg_vector_to_nodes(*args, **kwargs):
    raise NotImplementedError


class GnnEyeModel:
    pass


def build_gnn_eye_model(*args, **kwargs):
    raise NotImplementedError
```

- [ ] **Step 5: Run test to verify it passes**

Run: `python -m pytest tests/test_ua_maet_probe.py::test_package_imports -v`
Expected: PASS

- [ ] **Step 6: Commit (checkpoint)**

```bash
git add src/models/ua_maet/__init__.py src/models/ua_maet/losses.py src/models/ua_maet/gnn_eeg_model.py tests/conftest.py tests/test_ua_maet_probe.py
git commit -m "feat(ua_maet): scaffold Phase-A probe package"
```

---

## Task 1: EEG vector → graph nodes reshape

**Files:**
- Modify: `src/models/ua_maet/gnn_eeg_model.py`
- Test: `tests/test_ua_maet_probe.py`

The SEED-VII 310-vector is band-major: `eeg[:, band*62 + channel]` (from `arr.reshape(T, -1)` on a `(T, 5, 62)` array). `DynamicGraphEncoder` wants `(B, num_channels, node_feature_dim) = (B, 62, 5)`.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_ua_maet_probe.py`:
```python
def test_eeg_vector_to_nodes_ordering():
    from src.models.ua_maet.gnn_eeg_model import eeg_vector_to_nodes
    # Build (1, 310) where value at band-major index encodes (band, channel).
    eeg = torch.zeros(1, 310)
    for band in range(5):
        for ch in range(62):
            eeg[0, band * 62 + ch] = band * 1000 + ch
    nodes = eeg_vector_to_nodes(eeg, num_bands=5, num_channels=62)
    assert nodes.shape == (1, 62, 5)
    # nodes[0, channel, band] must equal band*1000 + channel
    assert nodes[0, 2, 3].item() == 3 * 1000 + 2
    assert nodes[0, 61, 0].item() == 0 * 1000 + 61
    assert nodes[0, 0, 4].item() == 4 * 1000 + 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_ua_maet_probe.py::test_eeg_vector_to_nodes_ordering -v`
Expected: FAIL — `NotImplementedError`

- [ ] **Step 3: Implement the reshape**

In `src/models/ua_maet/gnn_eeg_model.py`, replace the `eeg_vector_to_nodes` stub:
```python
import torch


def eeg_vector_to_nodes(eeg: torch.Tensor, num_bands: int = 5, num_channels: int = 62) -> torch.Tensor:
    """Map a band-major EEG DE vector (B, num_bands*num_channels) to graph nodes.

    SEED-VII features are flattened from (T, 5, 62) as band*62 + channel, so we
    reshape to (B, num_bands, num_channels) then transpose to put channels first:
    (B, num_channels, num_bands) — one node per electrode, num_bands features each.
    """
    b = eeg.shape[0]
    x = eeg.view(b, num_bands, num_channels)          # (B, 5, 62)
    x = x.permute(0, 2, 1).contiguous()               # (B, 62, 5)
    return x
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_ua_maet_probe.py::test_eeg_vector_to_nodes_ordering -v`
Expected: PASS

- [ ] **Step 5: Commit (checkpoint)**

```bash
git add src/models/ua_maet/gnn_eeg_model.py tests/test_ua_maet_probe.py
git commit -m "feat(ua_maet): band-major EEG-vector to graph-node reshape"
```

---

## Task 2: GNN+Eye probe model

**Files:**
- Modify: `src/models/ua_maet/gnn_eeg_model.py`
- Test: `tests/test_ua_maet_probe.py`

Reuses `DynamicGraphEncoder` (EEG) and MAET's `Fusion` (read-only imports). Eye path is a small MLP. Output matches MAET: `{"logits": (B,7), "probs": (B,7)}`.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_ua_maet_probe.py`:
```python
def test_gnn_eye_model_forward_shapes():
    from src.models.ua_maet.gnn_eeg_model import GnnEyeModel
    model = GnnEyeModel(eeg_dim=310, eye_dim=33, num_classes=7,
                        embed_dim=64, gnn_hidden=32, gnn_layers=2, dropout=0.1)
    model.eval()
    eeg = torch.randn(4, 310)
    eye = torch.randn(4, 33)
    out = model(eeg=eeg, eye=eye)
    assert set(out.keys()) >= {"logits", "probs"}
    assert out["logits"].shape == (4, 7)
    assert out["probs"].shape == (4, 7)
    assert torch.allclose(out["probs"].sum(-1), torch.ones(4), atol=1e-5)


def test_gnn_eye_model_backward_runs():
    from src.models.ua_maet.gnn_eeg_model import GnnEyeModel
    import torch.nn.functional as F
    model = GnnEyeModel(embed_dim=32, gnn_hidden=32, gnn_layers=2, dropout=0.0)
    eeg = torch.randn(8, 310, requires_grad=False)
    eye = torch.randn(8, 33)
    labels = torch.randint(0, 7, (8,))
    out = model(eeg=eeg, eye=eye)
    loss = F.cross_entropy(out["logits"], labels)
    loss.backward()
    grads = [p.grad is not None for p in model.parameters() if p.requires_grad]
    assert any(grads)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_ua_maet_probe.py::test_gnn_eye_model_forward_shapes -v`
Expected: FAIL — `GnnEyeModel()` takes no args / is the empty stub.

- [ ] **Step 3: Implement the model**

In `src/models/ua_maet/gnn_eeg_model.py`, add imports at the top (below the existing `import torch`) and replace the `GnnEyeModel` / `build_gnn_eye_model` stubs:
```python
import torch.nn as nn

from src.models.graph_encoder import DynamicGraphEncoder
from src.models.maet.maet import Fusion


class GnnEyeModel(nn.Module):
    """Probe-grade GNN(EEG) + MLP(Eye) model with MAET-compatible interface.

    NOTE: this is a probe to test whether a GNN EEG encoder beats MAET's flat
    encoder on raw accuracy. It is NOT the final Phase-B architecture.
    """

    def __init__(self, eeg_dim: int = 310, eye_dim: int = 33, num_classes: int = 7,
                 embed_dim: int = 64, num_channels: int = 62, num_bands: int = 5,
                 gnn_hidden: int = 128, gnn_layers: int = 3, dropout: float = 0.3):
        super().__init__()
        assert eeg_dim == num_channels * num_bands, \
            f"eeg_dim {eeg_dim} != num_channels*num_bands {num_channels*num_bands}"
        self.num_channels = num_channels
        self.num_bands = num_bands

        self.eeg_encoder = DynamicGraphEncoder(
            num_channels=num_channels,
            node_feature_dim=num_bands,
            hidden_dim=gnn_hidden,
            num_gcn_layers=gnn_layers,
            dropout=dropout,
            learnable_adjacency=True,
            use_dual_attention=True,
            num_frequency_bands=num_bands,
        )
        self.eeg_proj = nn.Linear(gnn_hidden, embed_dim)

        self.eye_encoder = nn.Sequential(
            nn.Linear(eye_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )

        self.fusion = Fusion(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, eeg=None, eye=None, **kwargs):
        nodes = eeg_vector_to_nodes(eeg, self.num_bands, self.num_channels)  # (B,62,5)
        eeg_embed = self.eeg_proj(self.eeg_encoder(nodes)["embedding"])      # (B, embed_dim)
        eye_embed = self.eye_encoder(eye)                                    # (B, embed_dim)
        fused = self.fusion(eeg_embed, eye_embed)                            # (B, embed_dim)
        logits = self.head(fused)                                           # (B, num_classes)
        probs = torch.softmax(logits, dim=-1)
        return {"logits": logits, "probs": probs}


def build_gnn_eye_model(config: dict) -> GnnEyeModel:
    """Factory mirroring build_maet(config) so it slots into the probe runner."""
    m = config.get("model", {})
    d = config.get("dataset", {})
    return GnnEyeModel(
        eeg_dim=m.get("eeg_dim", 310),
        eye_dim=m.get("eye_dim", 33),
        num_classes=d.get("num_classes", 7),
        embed_dim=m.get("embed_dim", 64),
        num_channels=m.get("num_channels", 62),
        num_bands=m.get("num_bands", 5),
        gnn_hidden=m.get("gnn_hidden", 128),
        gnn_layers=m.get("gnn_layers", 3),
        dropout=m.get("dropout", 0.3),
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_ua_maet_probe.py::test_gnn_eye_model_forward_shapes tests/test_ua_maet_probe.py::test_gnn_eye_model_backward_runs -v`
Expected: PASS (both)

- [ ] **Step 5: Commit (checkpoint)**

```bash
git add src/models/ua_maet/gnn_eeg_model.py tests/test_ua_maet_probe.py
git commit -m "feat(ua_maet): GNN+Eye probe model with MAET-compatible forward"
```

---

## Task 3: Weighted cross-entropy

**Files:**
- Modify: `src/models/ua_maet/losses.py`
- Test: `tests/test_ua_maet_probe.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_ua_maet_probe.py`:
```python
def test_weighted_cross_entropy_uniform_matches_mean():
    from src.models.ua_maet.losses import weighted_cross_entropy
    import torch.nn.functional as F
    logits = torch.randn(16, 7)
    labels = torch.randint(0, 7, (16,))
    w = torch.ones(16)
    got = weighted_cross_entropy(logits, labels, w)
    ref = F.cross_entropy(logits, labels)  # mean reduction
    assert torch.allclose(got, ref, atol=1e-5)


def test_weighted_cross_entropy_zero_weight_excludes_sample():
    from src.models.ua_maet.losses import weighted_cross_entropy
    import torch.nn.functional as F
    logits = torch.randn(4, 7)
    labels = torch.randint(0, 7, (4,))
    w = torch.tensor([1.0, 1.0, 0.0, 0.0])
    got = weighted_cross_entropy(logits, labels, w)
    # Should equal the mean CE over only the first two samples.
    ref = F.cross_entropy(logits[:2], labels[:2])
    assert torch.allclose(got, ref, atol=1e-5)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_ua_maet_probe.py::test_weighted_cross_entropy_uniform_matches_mean -v`
Expected: FAIL — `NotImplementedError`

- [ ] **Step 3: Implement the loss**

Replace the body of `src/models/ua_maet/losses.py`:
```python
import torch
import torch.nn.functional as F


def weighted_cross_entropy(logits: torch.Tensor, labels: torch.Tensor,
                           weights: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-sample-weighted cross-entropy, normalised by the weight sum.

    weights all == 1 reduces to torch's mean-reduction cross_entropy.
    """
    losses = F.cross_entropy(logits, labels, reduction="none")  # (B,)
    return (losses * weights).sum() / (weights.sum() + eps)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_ua_maet_probe.py -k weighted_cross_entropy -v`
Expected: PASS (both)

- [ ] **Step 5: Commit (checkpoint)**

```bash
git add src/models/ua_maet/losses.py tests/test_ua_maet_probe.py
git commit -m "feat(ua_maet): intensity-weighted cross-entropy"
```

---

## Task 4: Intensity-returning data loader + filters

**Files:**
- Create: `src/models/ua_maet/probe_data.py`
- Test: `tests/test_ua_maet_probe.py`

Mirrors `load_seed_vii_for_maet` but (a) always loads `continuous_labels`, (b) returns a per-window `intensity` array aligned to windows, (c) provides `apply_hard_filter()` and `intensity_to_weights()` so one load serves all four conditions.

- [ ] **Step 1: Write the failing test (with synthetic .mat fixture)**

Add to `tests/test_ua_maet_probe.py`:
```python
def _make_fake_seed_vii(tmp_path, sid="99", T=10):
    """Create a minimal SEED-VII-shaped dataset: 2 clips (happy, sad), session 1."""
    import os
    from scipy.io import savemat
    eeg_dir = tmp_path / "EEG_features"
    eye_dir = tmp_path / "EYE_features"
    save_dir = tmp_path / "save_info"
    cont_dir = tmp_path / "continuous_labels"
    for d in (eeg_dir, eye_dir, save_dir, cont_dir):
        os.makedirs(d, exist_ok=True)
    # EEG: keys de_LDS_1, de_LDS_2, each (T, 5, 62)
    eeg = {f"de_LDS_{v}": np.random.randn(T, 5, 62).astype(np.float32) for v in (1, 2)}
    savemat(str(eeg_dir / f"{sid}.mat"), eeg)
    # Eye: keys '1', '2', each (T, 33)
    eye = {str(v): np.random.randn(T, 33).astype(np.float32) for v in (1, 2)}
    savemat(str(eye_dir / f"{sid}.mat"), eye)
    # Continuous intensity: clip1 ramps 0..90, clip2 flat 75
    cont = {"1": (np.arange(T) * 10.0).astype(np.float32),
            "2": np.full(T, 75.0, dtype=np.float32)}
    savemat(str(cont_dir / f"{sid}.mat"), cont)
    # save_info session 1: row0 -> happy(0), row1 -> sad(1) (label parsed from path)
    with open(save_dir / f"{sid}_2020_1_save_info.csv", "w", encoding="utf-8") as f:
        f.write("x,data/happy/clip1.avi\n")
        f.write("x,data/sad/clip2.avi\n")
    return str(tmp_path)


def test_loader_returns_aligned_intensity(tmp_path):
    from src.models.ua_maet.probe_data import load_seed_vii_with_intensity
    data_dir = _make_fake_seed_vii(tmp_path, sid="99", T=10)
    subjects = load_seed_vii_with_intensity(data_dir, intensity_thresh=None, keep_neutral=True)
    assert len(subjects) == 1
    s = subjects[0]
    assert s["eeg"].shape == (20, 310)
    assert s["eye"].shape == (20, 33)
    assert s["intensity"].shape == (20,)
    assert list(s["labels"]) == [0] * 10 + [1] * 10
    # intensity must align: first 10 = 0..90, next 10 = 75
    assert np.allclose(s["intensity"][:10], np.arange(10) * 10.0)
    assert np.allclose(s["intensity"][10:], 75.0)


def test_apply_hard_filter_keeps_neutral_and_high_intensity(tmp_path):
    from src.models.ua_maet.probe_data import load_seed_vii_with_intensity, apply_hard_filter
    data_dir = _make_fake_seed_vii(tmp_path, sid="99", T=10)
    subjects = load_seed_vii_with_intensity(data_dir, intensity_thresh=None, keep_neutral=True)
    filt = apply_hard_filter(subjects[0], thresh=50.0, keep_neutral=True)
    # clip1 (happy): keep windows with intensity > 50 -> values 60,70,80,90 => 4 windows
    # clip2 (sad): all 75 > 50 -> 10 windows
    assert filt["eeg"].shape[0] == 4 + 10
    assert filt["intensity"].min() > 50.0


def test_intensity_to_weights_neutral_full_and_floor():
    from src.models.ua_maet.probe_data import intensity_to_weights
    intensity = np.array([0.0, 50.0, 100.0, 10.0])
    labels = np.array([0, 1, 2, 6])  # last is neutral
    w = intensity_to_weights(intensity, labels, w_min=0.1, neutral_label=6)
    assert np.isclose(w[2], 1.0)      # 100% -> 1.0
    assert np.isclose(w[1], 0.5)      # 50% -> 0.5
    assert np.isclose(w[0], 0.1)      # 0% -> floored to w_min
    assert np.isclose(w[3], 1.0)      # neutral -> full weight regardless
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_ua_maet_probe.py::test_loader_returns_aligned_intensity -v`
Expected: FAIL — `ModuleNotFoundError: src.models.ua_maet.probe_data`

- [ ] **Step 3: Implement the loader and helpers**

Create `src/models/ua_maet/probe_data.py`:
```python
"""Probe data loading: mirrors train_maet.load_seed_vii_for_maet but also returns
a per-window continuous-intensity array, plus filter/weight helpers. Phase-1 code
is imported read-only; nothing here modifies it."""
import csv
import logging
import os
import sys
from typing import Dict, List

import numpy as np
from scipy.io import loadmat

logger = logging.getLogger(__name__)

NUM_TRIALS_PER_SESSION = 20
NUM_FOLDS = 4
CLIPS_PER_FOLD_PER_SESSION = NUM_TRIALS_PER_SESSION // NUM_FOLDS  # 5
NEUTRAL_LABEL = 6
EMOTION_MAP = {"happy": 0, "sad": 1, "fear": 2, "disgust": 3,
               "surprise": 4, "anger": 5, "neutral": 6}


def clip_to_fold(video_idx_1based: int) -> int:
    trial = (video_idx_1based - 1) % NUM_TRIALS_PER_SESSION
    return trial // CLIPS_PER_FOLD_PER_SESSION


def _parse_labels(save_dir: str, subject_id: str) -> Dict[int, int]:
    save_files = sorted(
        f for f in os.listdir(save_dir)
        if f.startswith(f"{subject_id}_") and f.endswith("_save_info.csv")
    )
    labels_per_video: Dict[int, int] = {}
    for sf in save_files:
        session_idx = int(sf.replace("_save_info.csv", "").split("_")[-1]) - 1
        with open(os.path.join(save_dir, sf), encoding="utf-8-sig") as fh:
            for row_idx, row in enumerate(csv.reader(fh)):
                video_global = session_idx * NUM_TRIALS_PER_SESSION + row_idx + 1
                label = NEUTRAL_LABEL
                if len(row) >= 2:
                    path = row[1].replace("\\", "/").lower()
                    for emo_name, emo_id in EMOTION_MAP.items():
                        if f"/{emo_name}/" in path:
                            label = emo_id
                            break
                labels_per_video[video_global] = label
    return labels_per_video


def load_seed_vii_with_intensity(data_dir: str, intensity_thresh=None,
                                 keep_neutral: bool = True) -> List[Dict]:
    """Like train_maet.load_seed_vii_for_maet but also returns per-window
    'intensity' (continuous emotion-intensity 0..100; missing -> 100.0)."""
    eeg_dir = os.path.join(data_dir, "EEG_features")
    eye_dir = os.path.join(data_dir, "EYE_features")
    save_dir = os.path.join(data_dir, "save_info")
    cont_dir = os.path.join(data_dir, "continuous_labels")
    if not os.path.isdir(eeg_dir):
        logger.error(f"EEG_features not found at {eeg_dir}")
        sys.exit(1)

    subjects = []
    mat_files = sorted((f for f in os.listdir(eeg_dir) if f.endswith(".mat")),
                       key=lambda x: int(os.path.splitext(x)[0]))
    for mat_file in mat_files:
        sid = os.path.splitext(mat_file)[0]
        try:
            eeg_mat = loadmat(os.path.join(eeg_dir, mat_file), squeeze_me=True)
        except Exception as e:
            logger.warning(f"Skipping subject {sid}: {e}")
            continue
        labels_per_video = _parse_labels(save_dir, sid)

        cont_mat = None
        cont_path = os.path.join(cont_dir, mat_file)
        if os.path.exists(cont_path):
            try:
                cont_mat = loadmat(cont_path, squeeze_me=True)
            except Exception:
                logger.warning(f"Could not load continuous_labels for {sid}")

        eye_mat = None
        eye_path = os.path.join(eye_dir, mat_file)
        if os.path.exists(eye_path):
            try:
                eye_mat = loadmat(eye_path, squeeze_me=True)
            except Exception:
                pass

        all_eeg, all_eye, all_lab, all_fold, all_vid, all_int = [], [], [], [], [], []
        for v in range(1, 81):
            arr = None
            for key in (f"de_LDS_{v}", f"de_{v}"):
                if key in eeg_mat:
                    arr = np.array(eeg_mat[key], dtype=np.float32)
                    break
            if arr is None:
                continue
            T = arr.shape[0]
            eeg_clip = arr.reshape(T, -1)  # (T, 310)

            if eye_mat is not None and str(v) in eye_mat:
                earr = np.array(eye_mat[str(v)], dtype=np.float32)
                if earr.ndim == 1:
                    earr = earr[np.newaxis, :]
                if earr.shape[0] > T:
                    earr = earr[:T]
                elif earr.shape[0] < T:
                    earr = np.concatenate(
                        [earr, np.zeros((T - earr.shape[0], earr.shape[1]), np.float32)], 0)
                eye_clip = earr
            else:
                eye_clip = np.zeros((T, 33), dtype=np.float32)

            vid_label = labels_per_video.get(v, NEUTRAL_LABEL)

            # Per-window intensity (default 100.0 when absent).
            cont = np.full(T, 100.0, dtype=np.float32)
            if cont_mat is not None and str(v) in cont_mat:
                c = np.atleast_1d(np.array(cont_mat[str(v)], dtype=np.float32))
                if c.shape[0] >= T:
                    cont = c[:T]
                else:
                    cont = np.concatenate([c, np.full(T - c.shape[0], 0.0, np.float32)])

            keep = np.ones(T, dtype=bool)
            if intensity_thresh is not None:
                if keep_neutral and vid_label == NEUTRAL_LABEL:
                    keep = np.ones(T, dtype=bool)
                else:
                    keep = cont > intensity_thresh
            if keep.sum() == 0:
                continue

            all_eeg.append(eeg_clip[keep])
            all_eye.append(eye_clip[keep])
            n = int(keep.sum())
            all_lab.extend([vid_label] * n)
            all_fold.extend([clip_to_fold(v)] * n)
            all_vid.extend([v] * n)
            all_int.append(cont[keep])

        if not all_eeg:
            continue
        subjects.append({
            "subject_id": sid,
            "eeg": np.concatenate(all_eeg, 0).astype(np.float32),
            "eye": np.concatenate(all_eye, 0).astype(np.float32),
            "labels": np.array(all_lab, dtype=np.int64),
            "fold_ids": np.array(all_fold, dtype=np.int64),
            "video_ids": np.array(all_vid, dtype=np.int64),
            "intensity": np.concatenate(all_int, 0).astype(np.float32),
        })
        logger.info(f"  Subject {sid}: {subjects[-1]['eeg'].shape[0]} windows")
    logger.info(f"Loaded {len(subjects)} subjects (with intensity)")
    return subjects


def apply_hard_filter(subj: Dict, thresh: float, keep_neutral: bool = True) -> Dict:
    """Return a copy of subj keeping windows with intensity > thresh (neutral kept
    whole when keep_neutral). Equivalent to the load-time filter in train_maet."""
    labels = subj["labels"]
    intensity = subj["intensity"]
    keep = intensity > thresh
    if keep_neutral:
        keep = keep | (labels == NEUTRAL_LABEL)
    out = dict(subj)
    for k in ("eeg", "eye", "labels", "fold_ids", "video_ids", "intensity"):
        out[k] = subj[k][keep]
    return out


def intensity_to_weights(intensity: np.ndarray, labels: np.ndarray,
                         w_min: float = 0.1, neutral_label: int = NEUTRAL_LABEL) -> np.ndarray:
    """Map intensity (0..100) to a soft loss weight in [w_min, 1]. Neutral windows
    get full weight (no meaningful induction to down-weight)."""
    w = np.clip(intensity / 100.0, w_min, 1.0).astype(np.float32)
    w[labels == neutral_label] = 1.0
    return w
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_ua_maet_probe.py -k "loader or hard_filter or intensity_to_weights" -v`
Expected: PASS (all 3). (Requires `scipy`; already in `emotion_env` / local env.)

- [ ] **Step 5: Commit (checkpoint)**

```bash
git add src/models/ua_maet/probe_data.py tests/test_ua_maet_probe.py
git commit -m "feat(ua_maet): intensity-returning loader + hard-filter/weight helpers"
```

---

## Task 5: Weighted training fold + probe evaluation runner

**Files:**
- Create: `src/models/ua_maet/probe_train.py`
- Test: `tests/test_ua_maet_probe.py`

Imports `CosineWarmupScheduler`, `evaluate_loader`, `clip_level_val_split`, `zscore_fit`, `NUM_FOLDS` from `train_maet` (read-only). `train_one_fold_weighted` mirrors `train_one_fold` but carries per-window weights and uses `weighted_cross_entropy`. `run_probe_evaluation` mirrors `run_evaluation` but takes a `model_factory` and a `weights` array.

- [ ] **Step 1: Write the failing smoke test**

Add to `tests/test_ua_maet_probe.py`:
```python
def _tiny_subject(n_per_fold=8):
    """Synthetic subject dict with learnable structure (label leaks into features)."""
    rng = np.random.RandomState(0)
    eeg, eye, lab, fold, vid, inten = [], [], [], [], [], []
    clip = 1
    for f in range(4):
        for _ in range(2):  # 2 clips per fold
            label = rng.randint(0, 7)
            T = n_per_fold // 2
            base = np.zeros(310, dtype=np.float32)
            base[label * 40:(label + 1) * 40] = 5.0  # class-specific signal
            e = base[None, :] + rng.randn(T, 310).astype(np.float32) * 0.1
            eeg.append(e)
            eye.append(rng.randn(T, 33).astype(np.float32))
            lab.extend([label] * T)
            fold.extend([f] * T)
            vid.extend([clip] * T)
            inten.extend([80.0] * T)
            clip += 1
    return {
        "subject_id": "T", "eeg": np.concatenate(eeg, 0),
        "eye": np.concatenate(eye, 0), "labels": np.array(lab, np.int64),
        "fold_ids": np.array(fold, np.int64), "video_ids": np.array(vid, np.int64),
        "intensity": np.array(inten, np.float32),
    }


def test_run_probe_evaluation_smoke(tmp_path):
    from src.models.ua_maet.probe_train import run_probe_evaluation
    from src.models.maet import build_maet
    import torch
    config = {
        "model": {"eeg_dim": 310, "eye_dim": 33, "embed_dim": 32, "depth": 3,
                  "num_views": 5, "num_heads": 4, "mlp_ratio": 4.0, "qkv_bias": True,
                  "dropout": 0.1, "attn_drop": 0.1, "drop_path_rate": 0.1,
                  "layer_scale_init_values": 0.1, "mixffn_start_layer_index": 2},
        "dataset": {"num_classes": 7},
        "training": {"epochs": 3, "batch_size": 16, "learning_rate": 1e-3,
                     "weight_decay": 0.01, "patience": 5, "warmup_epochs": 1,
                     "use_amp": False, "gradient_clip": 1.0, "num_workers": 0},
    }
    subj = _tiny_subject()
    accs = run_probe_evaluation([subj], config, torch.device("cpu"),
                                model_factory=build_maet, weights=False,
                                output_dir=str(tmp_path), norm_mode="global_subject",
                                use_val=True)
    assert "T" in accs
    assert 0.0 <= accs["T"] <= 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_ua_maet_probe.py::test_run_probe_evaluation_smoke -v`
Expected: FAIL — `ModuleNotFoundError: src.models.ua_maet.probe_train`

- [ ] **Step 3: Implement the training + runner**

Create `src/models/ua_maet/probe_train.py`:
```python
"""Probe training loop + 4-fold runner. Reuses Phase-1 protocol helpers via
read-only imports from train_maet; never modifies them."""
import json
import logging
import os
import tempfile
from typing import Callable, Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from train_maet import (CosineWarmupScheduler, evaluate_loader,
                        clip_level_val_split, zscore_fit, NUM_FOLDS)
from src.models.ua_maet.losses import weighted_cross_entropy
from src.models.ua_maet.probe_data import intensity_to_weights

logger = logging.getLogger(__name__)


def train_one_fold_weighted(model, train_eeg, train_eye, train_labels, train_w,
                            test_eeg, test_eye, test_labels, config, device,
                            val_eeg=None, val_eye=None, val_labels=None) -> Dict:
    """Mirror of train_maet.train_one_fold with per-window loss weights.
    train_w all == 1.0 reproduces uniform cross-entropy training."""
    tc = config.get("training", {})
    epochs = tc.get("epochs", 200)
    bs = tc.get("batch_size", 64)
    lr = tc.get("learning_rate", 1e-4)
    wd = tc.get("weight_decay", 0.01)
    patience = tc.get("patience", 30)
    use_amp = device.type == "cuda" and tc.get("use_amp", True)
    grad_clip = tc.get("gradient_clip", 1.0)
    nw = tc.get("num_workers", 2)
    pin = device.type == "cuda"
    has_val = val_eeg is not None

    train_ds = TensorDataset(
        torch.tensor(train_eeg, dtype=torch.float32),
        torch.tensor(train_eye, dtype=torch.float32),
        torch.tensor(train_labels, dtype=torch.long),
        torch.tensor(train_w, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, drop_last=True,
                              num_workers=nw, pin_memory=pin)

    def eval_loader(eeg, eye, labels):
        ds = TensorDataset(torch.tensor(eeg, dtype=torch.float32),
                           torch.tensor(eye, dtype=torch.float32),
                           torch.tensor(labels, dtype=torch.long))
        return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=nw, pin_memory=pin)

    test_loader = eval_loader(test_eeg, test_eye, test_labels)
    val_loader = eval_loader(val_eeg, val_eye, val_labels) if has_val else None

    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = CosineWarmupScheduler(opt, tc.get("warmup_epochs", 10), epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val, patience_ctr = -1.0, 0
    ckpt = tempfile.NamedTemporaryFile(suffix=".pt", delete=False)
    ckpt.close()

    for epoch in range(epochs):
        model.train()
        for eeg_b, eye_b, lbl_b, w_b in train_loader:
            eeg_b = eeg_b.to(device, non_blocking=True)
            eye_b = eye_b.to(device, non_blocking=True)
            lbl_b = lbl_b.to(device, non_blocking=True)
            w_b = w_b.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(eeg=eeg_b, eye=eye_b)
                loss = weighted_cross_entropy(out["logits"], lbl_b, w_b)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
        sched.step()

        if has_val:
            val_acc, _, _ = evaluate_loader(model, val_loader, device, use_amp)
            if val_acc > best_val:
                best_val, patience_ctr = val_acc, 0
                torch.save(model.state_dict(), ckpt.name)
            else:
                patience_ctr += 1
            if patience_ctr >= patience:
                break

    if has_val and os.path.exists(ckpt.name):
        model.load_state_dict(torch.load(ckpt.name, map_location=device, weights_only=True))
        os.unlink(ckpt.name)

    acc, _, _ = evaluate_loader(model, test_loader, device, use_amp)
    return {"accuracy": acc, "best_val_acc": (best_val if has_val else None)}


def run_probe_evaluation(subjects, config, device, model_factory: Callable,
                         weights: bool, output_dir: str, val_frac: float = 0.2,
                         seed: int = 42, norm_mode: str = "global_subject",
                         use_val: bool = True, w_min: float = 0.1) -> Dict[str, float]:
    """Subject-dependent 4-fold CV mirroring train_maet.run_evaluation, but with a
    swappable model_factory and optional intensity-soft-weighting."""
    os.makedirs(output_dir, exist_ok=True)
    per_subject = {}
    for subj in subjects:
        sid = subj["subject_id"]
        eeg, eye, labels = subj["eeg"], subj["eye"], subj["labels"]
        folds, videos, intensity = subj["fold_ids"], subj["video_ids"], subj["intensity"]
        w_all = (intensity_to_weights(intensity, labels, w_min=w_min)
                 if weights else np.ones(len(labels), dtype=np.float32))

        if norm_mode == "global_subject":
            m_e, s_e = zscore_fit(eeg)
            m_y, s_y = zscore_fit(eye)
            eeg = (eeg - m_e) / s_e
            eye = (eye - m_y) / s_y

        fold_accs = []
        for fi in range(NUM_FOLDS):
            test_mask = folds == fi
            train_mask = ~test_mask
            if test_mask.sum() == 0 or train_mask.sum() == 0:
                continue
            if use_val:
                val_within = clip_level_val_split(videos[train_mask], labels[train_mask],
                                                  val_frac, seed + fi)
                inner = train_mask.copy()
                inner[np.where(train_mask)[0][val_within]] = False
                vmask = np.zeros(len(folds), dtype=bool)
                vmask[np.where(train_mask)[0][val_within]] = True
            else:
                inner = train_mask.copy()
                vmask = np.zeros(len(folds), dtype=bool)

            if norm_mode == "global_subject":
                zse = zsy = (lambda x: x)
            else:
                m_e, s_e = zscore_fit(eeg[inner]); m_y, s_y = zscore_fit(eye[inner])
                zse = lambda x: (x - m_e) / s_e
                zsy = lambda x: (x - m_y) / s_y

            model = model_factory(config)
            val_kwargs = {}
            if use_val:
                val_kwargs = dict(val_eeg=zse(eeg[vmask]), val_eye=zsy(eye[vmask]),
                                  val_labels=labels[vmask])
            res = train_one_fold_weighted(
                model, zse(eeg[inner]), zsy(eye[inner]), labels[inner], w_all[inner],
                zse(eeg[test_mask]), zsy(eye[test_mask]), labels[test_mask],
                config, device, **val_kwargs)
            fold_accs.append(res["accuracy"])
            logger.info(f"  Subject {sid} fold {fi+1}: acc={res['accuracy']:.4f}")
        if fold_accs:
            per_subject[sid] = float(np.mean(fold_accs))
            logger.info(f"  Subject {sid} 4-fold mean: {per_subject[sid]:.4f}")
    return per_subject
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_ua_maet_probe.py::test_run_probe_evaluation_smoke -v`
Expected: PASS (runs 3 epochs on CPU, returns an accuracy in [0,1]).

- [ ] **Step 5: Commit (checkpoint)**

```bash
git add src/models/ua_maet/probe_train.py tests/test_ua_maet_probe.py
git commit -m "feat(ua_maet): weighted training fold + swappable 4-fold probe runner"
```

---

## Task 6: Baseline comparison + gate verdict

**Files:**
- Create: `src/models/ua_maet/baseline_compare.py`
- Test: `tests/test_ua_maet_probe.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_ua_maet_probe.py`:
```python
def test_compare_to_baseline_pass_and_fail(tmp_path):
    import json
    from src.models.ua_maet.baseline_compare import compare_to_baseline
    baseline = {"per_subject_accuracy": {"1": 0.50, "5": 0.70, "3": 0.30}}
    bpath = tmp_path / "results.json"
    bpath.write_text(json.dumps(baseline))
    # probe beats baseline on the 3 shared subjects
    probe = {"1": 0.55, "5": 0.72, "3": 0.35}
    rep = compare_to_baseline(probe, str(bpath))
    assert rep["probe_mean"] > rep["baseline_mean"]
    assert rep["passed"] is True
    assert set(rep["per_subject"].keys()) == {"1", "5", "3"}
    assert np.isclose(rep["per_subject"]["1"]["delta"], 0.05)
    # probe loses
    probe2 = {"1": 0.45, "5": 0.60, "3": 0.25}
    rep2 = compare_to_baseline(probe2, str(bpath))
    assert rep2["passed"] is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_ua_maet_probe.py::test_compare_to_baseline_pass_and_fail -v`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement the comparison**

Create `src/models/ua_maet/baseline_compare.py`:
```python
"""Compare probe per-subject accuracy to the stored 52.46% MAET baseline."""
import json
from typing import Dict

import numpy as np


def compare_to_baseline(probe_per_subject: Dict[str, float],
                        baseline_json_path: str, margin: float = 0.0) -> Dict:
    """Compare probe accuracy to runs/maet_full_filtered/results.json on the
    SHARED subjects only. Gate passes if mean probe acc exceeds mean baseline
    acc by > margin."""
    with open(baseline_json_path) as f:
        base = json.load(f)
    base_acc = base["per_subject_accuracy"]
    shared = [s for s in probe_per_subject if s in base_acc]
    if not shared:
        raise ValueError("No overlapping subjects between probe and baseline.")
    per = {}
    for s in shared:
        per[s] = {"probe": probe_per_subject[s], "baseline": base_acc[s],
                  "delta": probe_per_subject[s] - base_acc[s]}
    probe_mean = float(np.mean([probe_per_subject[s] for s in shared]))
    baseline_mean = float(np.mean([base_acc[s] for s in shared]))
    return {
        "subjects": shared,
        "per_subject": per,
        "probe_mean": probe_mean,
        "baseline_mean": baseline_mean,
        "mean_delta": probe_mean - baseline_mean,
        "passed": bool(probe_mean - baseline_mean > margin),
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_ua_maet_probe.py::test_compare_to_baseline_pass_and_fail -v`
Expected: PASS

- [ ] **Step 5: Commit (checkpoint)**

```bash
git add src/models/ua_maet/baseline_compare.py tests/test_ua_maet_probe.py
git commit -m "feat(ua_maet): baseline comparison + go/no-go gate verdict"
```

---

## Task 7: Probe config

**Files:**
- Create: `configs/ua_maet_probe.yaml`

- [ ] **Step 1: Create the config**

Create `configs/ua_maet_probe.yaml`:
```yaml
# UA-MAET Phase-A accuracy probe config.
# MAET HPs match the 52.46% baseline run; GNN HPs are new.
dataset:
  name: "seed_vii"
  data_dir: "/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII"
  num_classes: 7
  eeg_dim: 310
  eye_dim: 33

model:
  eeg_dim: 310
  eye_dim: 33
  embed_dim: 64
  depth: 3
  num_views: 5
  num_heads: 4
  mlp_ratio: 4.0
  qkv_bias: true
  dropout: 0.1
  attn_drop: 0.1
  drop_path_rate: 0.1
  layer_scale_init_values: 0.1
  mixffn_start_layer_index: 2
  # GNN-specific (GnnEyeModel)
  num_channels: 62
  num_bands: 5
  gnn_hidden: 128
  gnn_layers: 3

training:
  evaluation_mode: "subject_dependent"
  num_folds: 4
  optimizer: "adamw"
  learning_rate: 0.0001
  weight_decay: 0.01
  batch_size: 64
  epochs: 200
  patience: 30
  val_frac: 0.2
  warmup_epochs: 10
  gradient_clip: 1.0
  use_amp: true
  num_workers: 4

probe:
  subjects: "1,5,3,17"        # strong (5), mid (1), weak (3,17) — confirm from results.json
  intensity_thresh: 50.0      # hard filter for baseline/gnn conditions
  w_min: 0.1                  # soft-weight floor for softweight/both conditions
  baseline_results: "results/PHASE1_MAET_FINAL_52.46pct/best_result_52.46pct.json"
```

- [ ] **Step 2: Validate it parses**

Run: `python -c "import yaml; print(yaml.safe_load(open('configs/ua_maet_probe.yaml'))['probe']['subjects'])"`
Expected: `1,5,3,17`

- [ ] **Step 3: Commit (checkpoint)**

```bash
git add configs/ua_maet_probe.yaml
git commit -m "feat(ua_maet): Phase-A probe config"
```

---

## Task 8: Probe CLI runner

**Files:**
- Create: `train_probe.py`
- Test: `tests/test_ua_maet_probe.py`

Runs one or more conditions, writes `probe_results.json`, prints the gate verdict. Imports `select_subjects` and `build_maet` read-only.

- [ ] **Step 1: Write the failing test (synthetic end-to-end)**

Add to `tests/test_ua_maet_probe.py`:
```python
def test_train_probe_run_condition_smoke(tmp_path):
    import torch
    import train_probe
    config = {
        "model": {"eeg_dim": 310, "eye_dim": 33, "embed_dim": 32, "depth": 3,
                  "num_views": 5, "num_heads": 4, "mlp_ratio": 4.0, "qkv_bias": True,
                  "dropout": 0.1, "attn_drop": 0.1, "drop_path_rate": 0.1,
                  "layer_scale_init_values": 0.1, "mixffn_start_layer_index": 2,
                  "num_channels": 62, "num_bands": 5, "gnn_hidden": 32, "gnn_layers": 2},
        "dataset": {"num_classes": 7},
        "training": {"epochs": 2, "batch_size": 16, "learning_rate": 1e-3,
                     "weight_decay": 0.01, "patience": 5, "warmup_epochs": 1,
                     "use_amp": False, "gradient_clip": 1.0, "num_workers": 0},
        "probe": {"intensity_thresh": 50.0, "w_min": 0.1},
    }
    subj = _tiny_subject()
    for cond in ("baseline", "softweight", "gnn", "both"):
        accs = train_probe.run_condition([subj], cond, config, torch.device("cpu"),
                                         str(tmp_path), use_val=True)
        assert "T" in accs and 0.0 <= accs["T"] <= 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_ua_maet_probe.py::test_train_probe_run_condition_smoke -v`
Expected: FAIL — `ModuleNotFoundError: train_probe`

- [ ] **Step 3: Implement the CLI**

Create `train_probe.py`:
```python
#!/usr/bin/env python3
"""train_probe.py — UA-MAET Phase-A accuracy probe.

Tests whether soft intensity-weighting and/or a GNN EEG encoder beats the
verified 52.46% MAET baseline on a few SEED-VII subjects. Leak-free: clip-level
4-fold, global-subject z-score, val early-stopping — identical protocol to the
baseline. Phase-1 code is imported read-only.

Usage:
  python train_probe.py --config configs/ua_maet_probe.yaml \
      --data-dir /scratch/.../SEED-VII --conditions baseline,softweight,gnn,both \
      --device cuda --output-dir runs/uamaet_probe
"""
import argparse
import json
import logging
import os
import sys

import numpy as np
import torch
import yaml

from train_maet import select_subjects
from src.models.maet import build_maet
from src.models.ua_maet.gnn_eeg_model import build_gnn_eye_model
from src.models.ua_maet.probe_data import load_seed_vii_with_intensity, apply_hard_filter
from src.models.ua_maet.probe_train import run_probe_evaluation
from src.models.ua_maet.baseline_compare import compare_to_baseline

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

# condition -> (model_factory, weighting, hard_filter)
CONDITIONS = {
    "baseline":   (build_maet,           False, True),
    "softweight": (build_maet,           True,  False),
    "gnn":        (build_gnn_eye_model,  False, True),
    "both":       (build_gnn_eye_model,  True,  False),
}


def run_condition(subjects, condition, config, device, output_dir, use_val=True):
    factory, weighting, hard_filter = CONDITIONS[condition]
    thresh = config.get("probe", {}).get("intensity_thresh", 50.0)
    w_min = config.get("probe", {}).get("w_min", 0.1)
    if hard_filter:
        subjects = [apply_hard_filter(s, thresh) for s in subjects]
    logger.info(f"=== Condition '{condition}' "
                f"(model={factory.__name__}, weights={weighting}, hard_filter={hard_filter}) ===")
    return run_probe_evaluation(subjects, config, device, model_factory=factory,
                                weights=weighting, output_dir=output_dir,
                                use_val=use_val, w_min=w_min)


def main():
    ap = argparse.ArgumentParser(description="UA-MAET Phase-A accuracy probe")
    ap.add_argument("--config", default="configs/ua_maet_probe.yaml")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--subjects", default=None, help="override probe.subjects")
    ap.add_argument("--conditions", default="baseline,softweight,gnn,both")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--output-dir", default="runs/uamaet_probe")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    if args.data_dir:
        config["dataset"]["data_dir"] = args.data_dir
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    subject_arg = args.subjects or config.get("probe", {}).get("subjects")
    all_subjects = load_seed_vii_with_intensity(
        config["dataset"]["data_dir"], intensity_thresh=None, keep_neutral=True)
    subjects = select_subjects(all_subjects, subject_arg)
    logger.info(f"Probe subjects: {[s['subject_id'] for s in subjects]}")

    os.makedirs(args.output_dir, exist_ok=True)
    results = {}
    for cond in [c.strip() for c in args.conditions.split(",") if c.strip()]:
        # fresh copies per condition (apply_hard_filter mutates a copy already)
        results[cond] = run_condition([dict(s) for s in subjects], cond, config,
                                      device, args.output_dir, use_val=True)

    # Gate: compare each non-baseline condition to the stored baseline.
    baseline_json = config.get("probe", {}).get("baseline_results",
                                                "results/PHASE1_MAET_FINAL_52.46pct/best_result_52.46pct.json")
    verdicts = {}
    for cond, accs in results.items():
        if cond == "baseline":
            continue
        try:
            verdicts[cond] = compare_to_baseline(accs, baseline_json)
        except (FileNotFoundError, ValueError) as e:
            logger.warning(f"Could not compare '{cond}' to baseline: {e}")

    any_pass = any(v.get("passed") for v in verdicts.values())
    out = {"results": results, "verdicts": verdicts, "gate_passed": any_pass}
    with open(os.path.join(args.output_dir, "probe_results.json"), "w") as f:
        json.dump(out, f, indent=2)

    logger.info("=" * 64)
    for cond, v in verdicts.items():
        logger.info(f"  {cond:11s}: probe={v['probe_mean']*100:.2f}% "
                    f"baseline={v['baseline_mean']*100:.2f}% "
                    f"delta={v['mean_delta']*100:+.2f}% "
                    f"{'PASS' if v['passed'] else 'reassess'}")
    logger.info(f"GATE: {'PASSED -> proceed to Phase B' if any_pass else 'NOT PASSED -> reassess'}")
    logger.info("=" * 64)
    sys.exit(0)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_ua_maet_probe.py::test_train_probe_run_condition_smoke -v`
Expected: PASS (runs all 4 conditions for 2 epochs each on CPU).

- [ ] **Step 5: Run the full test file**

Run: `python -m pytest tests/test_ua_maet_probe.py -v`
Expected: all tests PASS.

- [ ] **Step 6: Commit (checkpoint)**

```bash
git add train_probe.py tests/test_ua_maet_probe.py
git commit -m "feat(ua_maet): Phase-A probe CLI with 4 conditions + gate verdict"
```

---

## Task 9: SLURM job + HPC run

**Files:**
- Create: `scripts/probe_uamaet.slurm`

- [ ] **Step 1: Create the SLURM script**

Create `scripts/probe_uamaet.slurm`:
```bash
#!/bin/bash -l
#SBATCH --job-name=uamaet_probe
#SBATCH --partition=nmes_gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/uamaet_probe_%j.out
#SBATCH --error=logs/uamaet_probe_%j.err

# Usage: sbatch scripts/probe_uamaet.slurm <DATA_DIR> [SUBJECTS] [CONDITIONS]
DATA=${1:-/scratch/prj/inf_emotion_recognition/DataSet/SEED-VII}
SUBJECTS=${2:-1,5,3,17}
CONDS=${3:-baseline,softweight,gnn,both}

export PYTHONNOUSERSITE=1
~/.conda/envs/emotion_env/bin/python train_probe.py \
    --config configs/ua_maet_probe.yaml \
    --data-dir "$DATA" \
    --subjects "$SUBJECTS" \
    --conditions "$CONDS" \
    --device cuda \
    --output-dir runs/uamaet_probe
```

- [ ] **Step 2: Confirm the matched baseline subjects exist**

Run (local): `python -c "import json; d=json.load(open('results/PHASE1_MAET_FINAL_52.46pct/best_result_52.46pct.json'))['per_subject_accuracy']; print({k:round(d[k],3) for k in ['1','5','3','17'] if k in d})"`
Expected: `{'1': 0.61, '5': 0.719, '3': 0.257, '17': 0.356}` (confirmed present; spread 25.7%→71.9%, probe-set mean ≈ 48.6%). If you change the subject list, re-run this to confirm presence.

- [ ] **Step 3: Sync to HPC and submit**

Run (local):
```bash
git push -u origin phase2-uamaet-probe   # only after Vignesh approves committing
bash sync_to_hpc.sh
```
Then on HPC:
```bash
ssh k25033735@hpc.create.kcl.ac.uk
cd ~/Kings_Final_Year_Project_Sync
sbatch scripts/probe_uamaet.slurm /scratch/prj/inf_emotion_recognition/DataSet/SEED-VII 1,5,3,17 baseline,softweight,gnn,both
squeue -u k25033735
```

- [ ] **Step 4: Read the gate verdict**

Run (HPC): `cat runs/uamaet_probe/probe_results.json | python -m json.tool | tail -40`
Expected: a `gate_passed` boolean and per-condition `mean_delta`. Decision:
- `gate_passed: true` → at least one lever beats baseline → **proceed to Phase B** (write the Phase-B plan).
- `gate_passed: false` → none beats baseline → **reassess** (broaden the gate to acc@coverage/calibration, or revise the levers) before building the full system.

- [ ] **Step 5: Commit (checkpoint)**

```bash
git add scripts/probe_uamaet.slurm
git commit -m "feat(ua_maet): SLURM job for Phase-A probe"
```

---

## Self-Review

**1. Spec coverage** (against `2026-06-03-ua-maet-uncertainty-design.md`):
- Spec §6 "Phase A — accuracy probe (go/no-go)" → Tasks 1–9 implement exactly the four conditions and the gate. ✓
- Spec success criterion #0 (accuracy gate) → Task 6 (`compare_to_baseline`) + Task 8 (gate verdict) + Task 9 step 4. ✓
- Code-isolation constraint (Phase-1 untouched) → all new files; only read-only imports of `train_maet`, `src/models/maet`, `src/models/graph_encoder`. ✓
- GNN encoder as a lever → Tasks 1–2. Soft-weighting as a lever → Tasks 3–5. ✓
- NOT in this plan (correctly deferred to Phase B): evidential head, reliability head, MC-Dropout, confidence-weighted fusion, DEAP transfer, calibration/selective-prediction eval. These are gated behind the probe by design.

**2. Placeholder scan:** No TBD/TODO. Every code step has complete, runnable code. The only runtime-confirmed value is the probe subject list (Task 9 step 2 verifies it against `results.json` and tells you how to fix it) — this is a real verification step, not a placeholder.

**3. Type/name consistency:** `eeg_vector_to_nodes(eeg, num_bands, num_channels)`, `GnnEyeModel`, `build_gnn_eye_model`, `weighted_cross_entropy(logits, labels, weights)`, `load_seed_vii_with_intensity`, `apply_hard_filter`, `intensity_to_weights`, `train_one_fold_weighted`, `run_probe_evaluation(..., model_factory=, weights=)`, `compare_to_baseline`, `run_condition` — names and signatures are used consistently across tasks and tests. `run_probe_evaluation` is called with `model_factory=` and `weights=` in both the Task-5 test and Task-8 CLI. ✓

**Note on `train_maet` import side effects:** importing `train_maet` triggers its module-level `logging.basicConfig` and `from src.models.maet import ...`, but NOT `main()` (guarded by `__main__`). Safe and non-mutating.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-06-03-ua-maet-phase-a-accuracy-probe.md`. Two execution options:

1. **Subagent-Driven (recommended)** — dispatch a fresh subagent per task, review between tasks, fast iteration.
2. **Inline Execution** — execute tasks in this session with checkpoints for review.
