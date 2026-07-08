"""
demo/app.py — W4 CPU Inference Demo with Calibrated Confidence
==============================================================
Run:
    streamlit run demo/app.py

Requires demo_artifacts/ produced by experiment/w4_inference_demo/export_checkpoint.py
(run on the HPC and synced back with sync_from_hpc.sh).

The demo loads a trained MAET or DAMS-GCT checkpoint, a held-out test fold's
feature windows (all genuinely unseen by that checkpoint), and a window picked
by the user; it then runs 30 MC-Dropout forward passes to produce a calibrated
confidence estimate alongside the class prediction and uncertainty decomposition.

This is the engineering artefact / viva showpiece described in the dissertation
roadmap (W4). It is intentionally simple: no auth, no cloud, CPU-only.
"""

import json
import os
import sys

import numpy as np
import streamlit as st
import torch

# ── path setup ───────────────────────────────────────────────────────────────
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.models.maet import build_maet
from src.models.dams_gct import build_dams_gct_adapter
from src.inference.mc_dropout import predict_with_uncertainty

# ── constants ─────────────────────────────────────────────────────────────────
EMOTION_LABELS = ["😊 Happy", "😢 Sad", "😨 Fear", "🤢 Disgust",
                  "😲 Surprise", "😠 Anger", "😐 Neutral"]
EMOTION_KEYS = ["happy", "sad", "fear", "disgust", "surprise", "anger", "neutral"]

MODEL_FACTORIES = {
    "maet": build_maet,
    "dams_gct": build_dams_gct_adapter,
}

DEMO_RESULTS = {
    "maet":     {"acc": 53.40, "std": 9.77, "note": "honest baseline (paper-faithful)"},
    "dams_gct": {"acc": 42.34, "std": None,  "note": "Phase-2 comparison (null result)"},
}

DEFAULT_ARTIFACTS = os.path.join(_REPO_ROOT, "demo_artifacts")
N_MC_SAMPLES = 30
UNCERTAINTY_THRESHOLD = 0.30   # predictive entropy above this → "low confidence" warning


# ── helpers ──────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading demo artifacts …")
def load_artifacts(art_dir):
    with open(os.path.join(art_dir, "model_config.json")) as f:
        config = json.load(f)
    with open(os.path.join(art_dir, "norm_stats.json")) as f:
        stats = {k: np.array(v, dtype=np.float32) for k, v in json.load(f).items()}
    tw = np.load(os.path.join(art_dir, "test_windows.npz"))
    return config, stats, tw


@st.cache_resource(show_spinner="Rebuilding model from checkpoint …")
def load_model(model_name, art_dir):
    config, _, _ = load_artifacts(art_dir)
    factory = MODEL_FACTORIES[model_name]
    model = factory(config)
    state = torch.load(
        os.path.join(art_dir, "model.pt"),
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state)
    model.eval()
    return model


def normalize_window(eeg, eye, stats):
    eeg_n = (eeg - stats["eeg_mean"]) / stats["eeg_std"]
    eye_n = (eye - stats["eye_mean"]) / stats["eye_std"]
    return eeg_n, eye_n


# ── page ──────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Multimodal Emotion Demo",
    page_icon="🧠",
    layout="wide",
)

st.title("🧠 Multimodal Emotion Recognition — Live CPU Demo")
st.caption(
    "EEG + Eye-tracking → emotion prediction with MC-Dropout calibrated confidence.  "
    "All weights trained under the leak-free protocol (clip-level CV, paper §V-B).  "
    "[K25033735 — King's College London FYP, 2026]"
)

# ── sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Settings")

    artifacts_root = st.text_input(
        "Artifacts directory",
        value=DEFAULT_ARTIFACTS,
        help="demo_artifacts/ produced by export_checkpoint.py",
    )

    # discover available model × subject × fold combos
    available = {}
    if os.path.isdir(artifacts_root):
        for m in MODEL_FACTORIES:
            m_dir = os.path.join(artifacts_root, m)
            if os.path.isdir(m_dir):
                for sub in sorted(os.listdir(m_dir)):
                    path = os.path.join(m_dir, sub)
                    if os.path.isfile(os.path.join(path, "model.pt")):
                        label = f"{m} / {sub}"
                        available[label] = (m, path)

    if not available:
        st.error(
            "No artifacts found. Run `export_checkpoint.py` on the HPC and "
            "`sync_from_hpc.sh` to pull them back."
        )
        st.stop()

    combo = st.selectbox("Model × subject × fold", list(available))
    model_name, art_dir = available[combo]

    # summary badge
    if os.path.isfile(os.path.join(art_dir, "summary.json")):
        with open(os.path.join(art_dir, "summary.json")) as f:
            summary = json.load(f)
        fold_acc = summary.get("test_accuracy", float("nan"))
        st.metric("Showcase fold accuracy", f"{fold_acc*100:.1f}%")

    st.markdown("---")
    st.subheader("Model context")
    res = DEMO_RESULTS.get(model_name, {})
    pop_acc = res.get("acc")
    pop_std  = res.get("std")
    if pop_acc is not None:
        badge = f"{pop_acc:.2f}%"
        if pop_std:
            badge += f" ± {pop_std:.2f}%"
        st.metric("Population-level accuracy (20 subjects)", badge)
        st.caption(res.get("note", ""))

    n_samples = st.slider("MC-Dropout samples", 10, 50, N_MC_SAMPLES, step=5)
    unc_thresh = st.slider(
        "Uncertainty warning threshold (predictive entropy)",
        0.0, 2.5, UNCERTAINTY_THRESHOLD, step=0.05,
    )

# ── main panel ────────────────────────────────────────────────────────────────

try:
    config, stats, tw = load_artifacts(art_dir)
    model = load_model(model_name, art_dir)
except Exception as e:
    st.error(f"Failed to load artifacts: {e}")
    st.stop()

eeg_raw = tw["eeg"].astype(np.float32)
eye_raw = tw["eye"].astype(np.float32)
labels = tw["labels"].astype(np.int64)
video_ids = tw["video_ids"].astype(np.int64)

N = len(labels)
idx = st.slider(f"Test window (0 – {N-1})", 0, N - 1, 0)

eeg_w = eeg_raw[idx]
eye_w = eye_raw[idx]
true_label = int(labels[idx])
vid_id = int(video_ids[idx])

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Window info")
    st.write(f"**Window index:** {idx} / {N - 1}")
    st.write(f"**Video (clip) id:** {vid_id}")
    st.write(f"**Ground truth:** {EMOTION_LABELS[true_label]}")

with col2:
    with st.spinner(f"Running {n_samples} MC-Dropout forward passes …"):
        eeg_n, eye_n = normalize_window(eeg_w, eye_w, stats)
        eeg_t = torch.from_numpy(eeg_n).unsqueeze(0)
        eye_t = torch.from_numpy(eye_n).unsqueeze(0)
        out = predict_with_uncertainty(model, eeg_t, eye_t, n_samples=n_samples)

    pred_cls = int(out["predicted_class"].item())
    confidence = float(out["confidence"].item())
    p_entropy = float(out["predictive_entropy"].item())
    ep_unc = float(out["epistemic_uncertainty"].item())
    mean_probs = out["mean_probs"].squeeze(0).numpy()

    correct = (pred_cls == true_label)
    st.subheader("Prediction")
    result_col, conf_col = st.columns(2)
    with result_col:
        if correct:
            st.success(f"✅ {EMOTION_LABELS[pred_cls]}")
        else:
            st.error(
                f"❌ {EMOTION_LABELS[pred_cls]}  "
                f"(true: {EMOTION_LABELS[true_label]})"
            )
    with conf_col:
        st.metric("Confidence", f"{confidence*100:.1f}%")

    if p_entropy >= unc_thresh:
        st.warning(
            f"⚠️ **Low confidence** — predictive entropy {p_entropy:.3f} ≥ "
            f"threshold {unc_thresh:.2f}.  The model is uncertain about this window."
        )

# per-class probability bar chart
st.subheader("Per-class posterior (MC-Dropout mean probabilities)")
import pandas as pd

df = pd.DataFrame({
    "Emotion": [e.split(" ", 1)[-1] for e in EMOTION_LABELS],
    "Probability": mean_probs.tolist(),
})
st.bar_chart(df.set_index("Emotion"))

# uncertainty breakdown
st.subheader("Uncertainty decomposition")
uc1, uc2, uc3 = st.columns(3)
uc1.metric("Predictive entropy (total uncertainty)", f"{p_entropy:.4f}")
uc2.metric("Epistemic uncertainty (model uncertainty)", f"{ep_unc:.4f}")
uc3.metric("Aleatoric (≈ total − epistemic)", f"{max(p_entropy - ep_unc, 0):.4f}")

with st.expander("What do these numbers mean?"):
    st.markdown(
        """
**Predictive entropy** — total uncertainty in the class probability distribution
(high ≈ the model assigns similar probability to several emotions; low ≈ confident).

**Epistemic uncertainty** — the model-uncertainty component, estimated as the mutual
information between the prediction and the model weights via MC-Dropout.  High values
indicate the model *itself* is unsure, e.g. because this window is unlike the training
distribution.

**Aleatoric** — irreducible data uncertainty (sensor noise, ambiguous expression).
Approximated as predictive entropy minus epistemic.

**MC-Dropout** — at inference time `model.train()` is set so dropout remains active;
{n} stochastic forward passes are run and the results are aggregated.  No fine-tuning
or additional learned components are needed — the same dropout layers from training
produce calibrated uncertainty estimates.
""".format(n=n_samples)
    )

st.markdown("---")
st.caption(
    "🔬 Leakage study: paper-reported 71.28% (MAET, multimodal) reproduces a "
    "within-clip window-level train/test leakage artefact.  The honest clip-level "
    "baseline (this model) is **53.40% ± 9.77%**.  See `handoff.md` for the full "
    "reproducibility investigation."
)
