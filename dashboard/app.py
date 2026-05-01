from __future__ import annotations

import streamlit as st

from utils import badges, inject_css, load_evaluation, metric_card, render_section_header


st.set_page_config(
    page_title="Criteo CTR Dashboard",
    page_icon="CTR",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()

evaluation = load_evaluation()
xgb_auc = evaluation["models"]["xgb"]["variants"]["raw"]["test"]["auc"]
best_ece = evaluation["models"]["lr"]["variants"]["isotonic"]["test"]["ece"]

st.markdown(
    """
    <div class="hero">
        <h1>Scalable CTR Prediction on Criteo Ad Click Logs</h1>
        <p>NYU Tandon Big Data project by Viral Dalal, Vedant Pradhan, and Dhanushkumar Jayakumar Vasuki</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.write("")
cols = st.columns(4)
with cols[0]:
    metric_card("Total Records Processed", "45.8M", "Criteo train split")
with cols[1]:
    metric_card("Feature Vector Dimension", "278K", "Sparse hashed features")
with cols[2]:
    metric_card("Best Model AUC", f"{xgb_auc:.3f}", "XGBoost test set")
with cols[3]:
    metric_card("Best Calibration ECE", f"{best_ece:.4f}", "LR isotonic")

st.write("")
left, right = st.columns([1.05, 1])

with left:
    render_section_header("About This Project")
    st.markdown(
        """
        <div class="soft-card">
        This project builds an end-to-end Big Data pipeline for click-through rate prediction on the Criteo Display Advertising Challenge dataset. 
        The workflow ingests an 11 GB raw TSV file with PySpark, converts it to optimized Parquet, engineers a 278,589-dimensional sparse feature vector, trains distributed and boosted-tree models, and calibrates click probabilities with explicit subsampling-bias correction.
        <br><br>
        The dashboard is intentionally Spark-free at runtime: every expensive computation was precomputed so the live demo opens instantly and stays reliable on a 16 GB laptop.
        </div>
        """,
        unsafe_allow_html=True,
    )

with right:
    render_section_header("Pipeline Architecture")
    st.graphviz_chart(
        """
        digraph {
            rankdir=LR;
            node [shape=box, style="rounded,filled", color="#CBD5E1", fillcolor="#F8FAFC", fontname="Helvetica"];
            edge [color="#64748B"];
            A [label="Raw TSV\\n11 GB"];
            B [label="PySpark\\nIngestion"];
            C [label="Parquet\\n3 GB"];
            D [label="Feature\\nEngineering"];
            E [label="278K-dim\\nVectors"];
            F [label="Spark MLlib\\nLogistic Regression"];
            G [label="XGBoost\\nBoosted Trees"];
            H [label="Calibration\\n+ Correction"];
            I [label="Production\\nPredictions"];
            A -> B -> C -> D -> E;
            E -> F -> H;
            E -> G -> H -> I;
        }
        """
    )

st.write("")
render_section_header("Tech Stack")
badges(["PySpark", "Spark MLlib", "XGBoost", "Parquet", "scikit-learn", "Streamlit", "Plotly"])

st.write("")
st.caption("CS GY 6513 Big Data, Prof. Amit Patel, NYU Tandon School of Engineering")
