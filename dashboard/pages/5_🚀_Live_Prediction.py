from __future__ import annotations

from pathlib import Path
import random
import sys

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils import callout, format_pct, inject_css, load_demo_predictions, load_models, load_sample_rows, metric_card, render_section_header


st.set_page_config(page_title="Live Prediction", page_icon="Live", layout="wide")
inject_css()

render_section_header(
    "Live CTR Prediction",
    "Reliable demo mode using precomputed XGBoost predictions and runtime calibration artifacts.",
)

try:
    sample_rows = load_sample_rows()
    demo_predictions = load_demo_predictions()
    booster, calibrators = load_models()
except Exception as exc:
    st.error("Dashboard cache is missing or incomplete. Run `python dashboard/precompute.py` first.")
    st.exception(exc)
    st.stop()

max_index = min(len(sample_rows), len(demo_predictions)) - 1
if "demo_index" not in st.session_state:
    st.session_state.demo_index = 0

top_cols = st.columns([1, 1, 2])
with top_cols[0]:
    if st.button("Load Random Sample", use_container_width=True):
        st.session_state.demo_index = random.randint(0, max_index)
        st.rerun()
with top_cols[1]:
    if st.button("Reset", use_container_width=True):
        st.session_state.demo_index = 0
        st.rerun()
with top_cols[2]:
    st.session_state.demo_index = st.slider(
        "Sample row",
        min_value=0,
        max_value=max_index,
        value=int(st.session_state.demo_index),
        step=1,
    )

row = sample_rows.iloc[int(st.session_state.demo_index)]
pred = demo_predictions.iloc[int(st.session_state.demo_index)]

with st.expander("Input Features", expanded=True):
    st.caption(
        "For demo reliability, this page uses cached sample rows and precomputed XGBoost prediction outputs. No Spark starts during the dashboard."
    )
    st.subheader("Integer Features")
    int_cols = [f"I{i}" for i in range(1, 14)]
    for start in range(0, len(int_cols), 4):
        cols = st.columns(4)
        for col_name, col in zip(int_cols[start : start + 4], cols):
            with col:
                st.number_input(
                    col_name,
                    value=float(row[col_name]),
                    step=1.0,
                    help="Sample value from cleaned Criteo data",
                    key=f"{col_name}_{st.session_state.demo_index}",
                )

    st.subheader("Categorical Features")
    cat_cols = [f"C{i}" for i in range(1, 27)]
    for start in range(0, len(cat_cols), 4):
        cols = st.columns(4)
        for col_name, col in zip(cat_cols[start : start + 4], cols):
            with col:
                st.text_input(
                    col_name,
                    value=str(row[col_name]),
                    help="Hashed categorical value from sample data",
                    key=f"{col_name}_{st.session_state.demo_index}",
                )

st.write("")
render_section_header("Prediction Results")

if st.button("PREDICT", type="primary", use_container_width=True):
    try:
        raw_probability = float(pred["raw_probability"])
        calibrated_probability = float(pred["calibrated_probability"])
        production_probability = float(pred["production_adjusted_probability"])

        cols = st.columns(3)
        with cols[0]:
            metric_card("Raw Probability", format_pct(raw_probability, 2), "Kaggle-prior XGBoost")
        with cols[1]:
            metric_card(
                "Calibrated Probability",
                format_pct(calibrated_probability, 2),
                "Isotonic-calibrated",
            )
        with cols[2]:
            metric_card(
                "Production-Adjusted",
                format_pct(production_probability, 2),
                "5% real-world CTR prior",
            )

        st.write("")
        st.progress(min(production_probability / 0.10, 1.0))
        st.caption(
            "Gauge scale: 0% to 10% production-adjusted CTR. Baseline target prior is 5%."
        )
        callout(
            "Raw probability reflects the Kaggle subsampled dataset. Isotonic calibration improves probability reliability on the Kaggle prior. Production adjustment shifts the probability to a realistic CTR scale."
        )
        st.write(
            f"Ground-truth label for this sampled prediction row: **{int(pred['label'])}** "
            f"(day_bucket={int(pred['day_bucket'])})."
        )
    except Exception as exc:
        st.error("Prediction display failed. Try loading a random sample and press PREDICT again.")
        st.exception(exc)
else:
    st.info("Press PREDICT to display raw, calibrated, and production-adjusted probabilities.")

st.write("")
st.caption(
    f"Runtime model assets loaded: XGBoost JSON {'available' if booster is not None else 'not loaded'}, "
    f"{len(calibrators)} calibrators cached."
)
