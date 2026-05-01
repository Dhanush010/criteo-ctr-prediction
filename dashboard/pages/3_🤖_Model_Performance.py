from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils import callout, inject_css, load_evaluation, metric_card, render_section_header


st.set_page_config(page_title="Model Performance", page_icon="Models", layout="wide")
inject_css()
evaluation = load_evaluation()

render_section_header("Model Comparison", "Chronological validation with day 7 held out for final testing")

lr = evaluation["models"]["lr"]["variants"]["raw"]["test"]
xgb = evaluation["models"]["xgb"]["variants"]["raw"]["test"]

left, right = st.columns(2)
with left:
    st.markdown('<div class="soft-card">', unsafe_allow_html=True)
    st.subheader("Logistic Regression")
    st.caption("Spark MLlib distributed baseline")
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Trained On", "32.7M")
    with c2:
        metric_card("Test AUC", f"{lr['auc']:.4f}")
    with c3:
        metric_card("Log Loss", f"{lr['logloss']:.4f}")
    st.markdown("**Training time:** 32.0 min  \n**Strength:** scalable linear baseline over the full dataset")
    st.markdown("</div>", unsafe_allow_html=True)

with right:
    st.markdown('<div class="soft-card">', unsafe_allow_html=True)
    st.subheader("XGBoost")
    st.caption("Gradient boosted trees on stratified sample")
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Trained On", "1.0M")
    with c2:
        metric_card("Test AUC", f"{xgb['auc']:.4f}")
    with c3:
        metric_card("Log Loss", f"{xgb['logloss']:.4f}")
    st.markdown("**Training time:** 1.5 min  \n**Strength:** captures non-linear feature interactions")
    st.markdown("</div>", unsafe_allow_html=True)

st.write("")
render_section_header("Performance Metrics Comparison")
rows = []
for model_key in ["lr", "xgb"]:
    test = evaluation["models"][model_key]["variants"]["raw"]["test"]
    for metric in ["auc", "logloss", "brier"]:
        rows.append(
            {
                "Model": model_key.upper(),
                "Metric": metric.upper() if metric == "auc" else metric.title(),
                "Value": test[metric],
            }
        )
plot_df = pd.DataFrame(rows)
fig = px.bar(plot_df, x="Model", y="Value", color="Model", facet_col="Metric", text="Value")
fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
fig.update_layout(height=380, showlegend=False, margin=dict(l=10, r=20, t=40, b=20))
st.plotly_chart(fig, use_container_width=True)

st.write("")
render_section_header("Time-Based Validation Strategy")
split_df = pd.DataFrame(
    [
        {"Split": "Train", "Days": "1-5", "Rows": 32_743_299, "Timeline": "Day buckets"},
        {"Split": "Validation", "Days": "6", "Rows": 6_548_659, "Timeline": "Day buckets"},
        {"Split": "Test", "Days": "7", "Rows": 6_548_659, "Timeline": "Day buckets"},
    ]
)
fig = px.bar(
    split_df,
    x="Rows",
    y="Timeline",
    color="Split",
    orientation="h",
    text="Days",
    color_discrete_map={"Train": "#1E3A8A", "Validation": "#F97316", "Test": "#10B981"},
)
fig.update_layout(height=180, margin=dict(l=10, r=20, t=20, b=20), yaxis_title="")
st.plotly_chart(fig, use_container_width=True)
st.caption("Time-based splits reduce leakage because CTR data is chronological and user/ad behavior drifts over time.")

st.write("")
callout(
    "XGBoost beat LR by about 3.4 AUC points despite training on roughly 3% of the rows, showing that boosted trees capture feature interactions that a linear model cannot."
)
