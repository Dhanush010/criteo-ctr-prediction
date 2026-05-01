from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils import callout, inject_css, load_json_file, metric_card, render_section_header, soft_card


st.set_page_config(page_title="Feature Engineering", page_icon="Features", layout="wide")
inject_css()

render_section_header(
    "From 39 Raw Features to 278,589 Dimensions",
    "The pipeline expands compact raw fields into sparse, model-ready signals.",
)

cols = st.columns(5)
with cols[0]:
    metric_card("Raw Integer", "13")
with cols[1]:
    metric_card("Raw Categorical", "26")
with cols[2]:
    metric_card("Engineered Numeric", "61")
with cols[3]:
    metric_card("Hash Buckets", "278,528")
with cols[4]:
    metric_card("Final Vector", "278,589")

st.write("")
render_section_header("Cardinality Strategy")
cardinality = load_json_file("cardinality_table.json")
strategy_df = pd.DataFrame(cardinality)
groups = {
    "HIGH": {
        "strategy": "HIGH_CARD",
        "threshold": ">= 100K values",
        "method": "Feature hashing, 2^18 buckets",
        "color": "#FEE2E2",
    },
    "MEDIUM": {
        "strategy": "MED_CARD",
        "threshold": "1K to 100K values",
        "method": "Rare bucket + feature hashing, 2^14 buckets",
        "color": "#FFEDD5",
    },
    "LOW": {
        "strategy": "LOW_CARD",
        "threshold": "< 1K values",
        "method": "Rare bucket + index + frequency encoding",
        "color": "#DCFCE7",
    },
}

columns = st.columns(3)
for col, (title, cfg) in zip(columns, groups.items()):
    subset = strategy_df[strategy_df["strategy"] == cfg["strategy"]]
    with col:
        st.markdown(
            f"""
            <div class="soft-card" style="background: {cfg['color']};">
                <h3 style="margin:0 0 .35rem 0;">{title}</h3>
                <b>{cfg['threshold']}</b><br>
                <span>{len(subset)} columns</span><br><br>
                <b>Columns:</b> {", ".join(subset["column"].tolist())}<br><br>
                <b>Strategy:</b> {cfg['method']}
            </div>
            """,
            unsafe_allow_html=True,
        )

st.write("")
render_section_header("Feature Vector Composition")
breakdown = pd.DataFrame(
    [
        {"Feature Group": "Integer log", "Dimensions": 13},
        {"Feature Group": "Integer buckets", "Dimensions": 13},
        {"Feature Group": "Integer null indicators", "Dimensions": 13},
        {"Feature Group": "Low-card index", "Dimensions": 11},
        {"Feature Group": "Low-card frequency", "Dimensions": 11},
        {"Feature Group": "Medium-card hash", "Dimensions": 16_384},
        {"Feature Group": "High-card hash", "Dimensions": 262_144},
    ]
)
fig = px.bar(
    breakdown,
    x="Dimensions",
    y="Feature Group",
    orientation="h",
    color="Feature Group",
    text="Dimensions",
    title="Final Sparse Vector Breakdown",
)
fig.update_layout(showlegend=False, height=430, margin=dict(l=10, r=20, t=55, b=20))
fig.update_traces(texttemplate="%{text:,}", textposition="outside")
st.plotly_chart(fig, use_container_width=True)

st.write("")
render_section_header("Engineering Decisions")
cards = st.columns(4)
with cards[0]:
    soft_card(
        "Log Transform Integers",
        "Count-like integer features are strongly skewed. Log clipping reduces outlier dominance while preserving ordering.",
    )
with cards[1]:
    soft_card(
        "Quantile Buckets",
        "Bucket features let linear models capture non-linear thresholds without manually choosing breakpoints.",
    )
with cards[2]:
    soft_card(
        "Feature Hashing",
        "High-cardinality categorical values are mapped into bounded sparse vectors, keeping memory predictable.",
    )
with cards[3]:
    soft_card(
        "Null Indicators",
        "Missingness is retained as a signal because absent feature values can reflect meaningful logging or ad-context patterns.",
    )

st.write("")
callout("Feature hashing was the key scalability choice: it made millions of categorical values trainable on a 16 GB laptop.")
