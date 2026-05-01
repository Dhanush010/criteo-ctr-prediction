from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils import badges, inject_css, load_markdown, render_section_header, soft_card


st.set_page_config(page_title="Project Info", page_icon="Info", layout="wide")
inject_css()

render_section_header("Team")
cols = st.columns(3)
members = [
    ("Viral Dalal", "vd2477", "Pipeline, modeling, dashboard integration"),
    ("Vedant Pradhan", "vsp7234", "EDA, reporting, validation strategy"),
    ("Dhanushkumar Jayakumar Vasuki", "dj2680", "Feature engineering, calibration, presentation"),
]
for col, (name, netid, role) in zip(cols, members):
    with col:
        soft_card(name, f"<b>NetID:</b> {netid}<br><b>Role:</b> {role}")

st.write("")
render_section_header("Project Documents")
docs = [
    ("EDA Summary", "eda_summary.md"),
    ("Feature Engineering Report", "feature_engineering_report.md"),
    ("Training Report", "training_report.md"),
    ("Calibration Report", "calibration_report.md"),
]
for title, filename in docs:
    with st.expander(title):
        st.markdown(load_markdown(filename))

st.write("")
render_section_header("Tech Stack Details")
left, middle, right = st.columns(3)
with left:
    st.subheader("Big Data")
    badges(["Apache Spark", "PySpark", "Parquet", "Snappy"])
with middle:
    st.subheader("Machine Learning")
    badges(["Spark MLlib", "XGBoost", "scikit-learn", "Isotonic Regression"])
with right:
    st.subheader("Visualization")
    badges(["Streamlit", "Plotly", "matplotlib", "seaborn"])

st.write("")
render_section_header("References & Data Sources")
st.markdown(
    """
    - Criteo Display Advertising Challenge dataset
    - Kaggle Criteo dataset mirror: `https://www.kaggle.com/datasets/mrkmakr/criteo-dataset`
    - Apache Spark MLlib documentation
    - XGBoost documentation
    - Probability calibration methods: Platt scaling and isotonic regression
    """
)

st.write("")
render_section_header("Course Info")
soft_card("CS GY 6513 Big Data", "Prof. Amit Patel, NYU Tandon School of Engineering")
