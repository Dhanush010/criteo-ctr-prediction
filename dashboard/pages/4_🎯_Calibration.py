from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils import callout, figure_path, inject_css, load_evaluation, render_section_header, soft_card, test_metric_rows


st.set_page_config(page_title="Calibration", page_icon="Calibration", layout="wide")
inject_css()
evaluation = load_evaluation()

render_section_header("Why Calibration Matters")
cards = st.columns(3)
with cards[0]:
    soft_card("Calibration", "A calibrated model's predicted probabilities match observed event frequencies.")
with cards[1]:
    soft_card("CTR Systems", "Ad ranking and bidding systems need probability magnitudes, not only ordering.")
with cards[2]:
    soft_card("ECE", "Expected Calibration Error bins predictions and measures the weighted gap to actual click rates.")

st.write("")
render_section_header("Reliability Diagrams")
st.image(str(figure_path("11_reliability_diagrams.png")), use_container_width=True)
st.caption("Curves closer to the dashed diagonal are better calibrated.")

st.write("")
render_section_header("Calibration Methods Compared")
table = test_metric_rows(evaluation, ["raw", "platt", "isotonic"])
best_idx = table["ECE"].idxmin()

def highlight_best(row: pd.Series) -> list[str]:
    return ["background-color: #DCFCE7" if row.name == best_idx else "" for _ in row]

st.dataframe(
    table.style.format(
        {
            "AUC": "{:.4f}",
            "Log Loss": "{:.4f}",
            "Brier": "{:.4f}",
            "ECE": "{:.4f}",
            "Mean Pred": "{:.4f}",
            "Actual CTR": "{:.4f}",
        }
    ).apply(highlight_best, axis=1),
    use_container_width=True,
    height=255,
)
callout(
    "Best pure ECE is LR + isotonic. Best model-quality tradeoff is XGBoost + isotonic because it keeps much higher AUC with still-low calibration error."
)

st.write("")
render_section_header("Subsampling Correction")
st.image(str(figure_path("12_subsampling_correction.png")), use_container_width=True)

observed = float(evaluation["dataset_ctr"])
target = st.slider("Target Production CTR", min_value=0.01, max_value=0.10, value=0.05, step=0.005)
weight = (target * (1.0 - observed)) / (observed * (1.0 - target))
cols = st.columns(3)
with cols[0]:
    st.metric("Observed Kaggle CTR", f"{observed * 100:.2f}%")
with cols[1]:
    st.metric("Target Production CTR", f"{target * 100:.2f}%")
with cols[2]:
    st.metric("Negative Retention Weight", f"{weight:.4f}")

st.code("w = (target * (1 - observed)) / (observed * (1 - target))", language="text")
st.caption("This adjustment shifts biased Kaggle-prior probabilities to a selected production traffic prior.")

st.write("")
render_section_header("Calibration Metrics")
st.image(str(figure_path("13_calibration_metrics.png")), use_container_width=True)
