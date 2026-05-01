from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils import callout, figure_path, inject_css, load_sample_rows, metric_card, render_section_header


st.set_page_config(page_title="Dataset and EDA", page_icon="Data", layout="wide")
inject_css()

render_section_header("Dataset Overview", "Criteo Display Advertising Challenge, cleaned and partitioned with PySpark")

cols = st.columns(3)
with cols[0]:
    metric_card("Total Rows", "45,840,617")
with cols[1]:
    metric_card("Total Columns", "54")
with cols[2]:
    metric_card("Click Rate", "25.62%", "Subsampled Kaggle prior")

schema_rows = [{"Column": "label", "Type": "Integer", "Meaning": "0/1 click target"}]
schema_rows += [
    {"Column": f"I{i}", "Type": "Integer", "Meaning": "Anonymized numerical feature"}
    for i in range(1, 14)
]
schema_rows += [
    {"Column": f"C{i}", "Type": "String", "Meaning": "Hashed categorical feature"}
    for i in range(1, 27)
]
schema_rows += [
    {"Column": f"I{i}_was_null", "Type": "Integer", "Meaning": "Original missingness flag"}
    for i in range(1, 14)
]
schema_rows.append({"Column": "day_bucket", "Type": "Integer", "Meaning": "Chronological split bucket"})

schema_tab, sample_tab, source_tab = st.tabs(["Schema", "Sample Rows", "Source Info"])
with schema_tab:
    st.dataframe(pd.DataFrame(schema_rows), use_container_width=True, height=310)
with sample_tab:
    st.dataframe(load_sample_rows().head(10), use_container_width=True, height=310)
with source_tab:
    st.markdown(
        """
        **Dataset:** Criteo Display Advertising Challenge  
        **Source:** Kaggle Criteo dataset mirror and Criteo Labs release  
        **Raw format:** tab-separated text, no header, 40 raw columns  
        **Important note:** the released dataset is subsampled and has an artificial positive rate around 25.6%.
        """
    )

st.write("")
render_section_header("Click-Through Rate Analysis")
st.image(str(figure_path("02_class_imbalance.png")), use_container_width=True)
callout(
    "The observed 25.6% CTR is not real-world ad traffic. Criteo retained clicked examples at a higher rate than non-clicked examples, so Phase 5 applies production-prior correction."
)

st.write("")
render_section_header("Temporal Patterns")
st.image(str(figure_path("03_ctr_by_day.png")), use_container_width=True)
st.caption("Day buckets preserve chronological evaluation: train on days 1-5, validate on day 6, test on day 7.")

st.write("")
render_section_header("Missing Value Analysis")
left, right = st.columns(2)
with left:
    st.image(str(figure_path("04_missing_integer.png")), use_container_width=True)
with right:
    st.image(str(figure_path("05_missing_categorical.png")), use_container_width=True)

st.write("")
render_section_header("Feature Distributions")
st.image(str(figure_path("06_integer_distributions.png")), use_container_width=True)
st.caption("Integer features are heavily skewed, motivating log transforms and quantile buckets.")

st.write("")
render_section_header("Categorical Cardinality")
st.image(str(figure_path("07_cardinality.png")), use_container_width=True)
callout(
    "Several categorical fields have millions of distinct values. Feature hashing keeps the model vector bounded without driver-heavy one-hot encoding."
)
