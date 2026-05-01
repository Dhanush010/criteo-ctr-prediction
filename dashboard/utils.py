from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import streamlit as st


DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = DASHBOARD_DIR.parent
CACHE_DIR = DASHBOARD_DIR / "cache"
FIGURE_DIR = CACHE_DIR / "figures"

PRIMARY_BLUE = "#1E3A8A"
ACCENT_PURPLE = "#7C3AED"
NYU_PURPLE = "#57068C"
SUCCESS_GREEN = "#10B981"


def inject_css() -> None:
    """Apply shared dashboard styling."""
    st.markdown(
        f"""
        <style>
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        header {{visibility: hidden;}}
        .block-container {{
            padding-top: 1.4rem;
            padding-bottom: 1.6rem;
            max-width: 1380px;
        }}
        html, body, [class*="css"] {{
            font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }}
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #111827 0%, #1F2937 62%, {NYU_PURPLE} 100%);
        }}
        section[data-testid="stSidebar"] * {{
            color: #F9FAFB;
        }}
        .hero {{
            padding: 1.25rem 1.35rem;
            border-radius: 8px;
            background: linear-gradient(135deg, {PRIMARY_BLUE}, {NYU_PURPLE});
            color: white;
            box-shadow: 0 10px 28px rgba(17, 24, 39, 0.18);
        }}
        .hero h1 {{
            margin: 0;
            font-size: 2.05rem;
            line-height: 1.1;
            letter-spacing: 0;
        }}
        .hero p {{
            margin: 0.55rem 0 0 0;
            color: #E5E7EB;
            font-size: 0.96rem;
        }}
        .metric-card {{
            padding: 1rem 1.05rem;
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 8px;
            box-shadow: 0 8px 18px rgba(17, 24, 39, 0.06);
            min-height: 104px;
        }}
        .metric-label {{
            color: #6B7280;
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0;
            font-weight: 700;
        }}
        .metric-value {{
            margin-top: 0.35rem;
            color: #111827;
            font-size: 1.75rem;
            line-height: 1.1;
            font-weight: 800;
        }}
        .metric-delta {{
            margin-top: 0.35rem;
            color: {SUCCESS_GREEN};
            font-size: 0.82rem;
            font-weight: 650;
        }}
        .soft-card {{
            padding: 1rem 1.05rem;
            background: #FFFFFF;
            border: 1px solid #E5E7EB;
            border-radius: 8px;
            box-shadow: 0 8px 18px rgba(17, 24, 39, 0.05);
            height: 100%;
        }}
        .callout {{
            padding: 0.8rem 0.95rem;
            border-left: 4px solid {ACCENT_PURPLE};
            background: #F5F3FF;
            border-radius: 6px;
            color: #312E81;
            font-size: 0.93rem;
        }}
        .badge {{
            display: inline-block;
            padding: 0.32rem 0.55rem;
            margin: 0.15rem 0.25rem 0.15rem 0;
            background: #EEF2FF;
            color: {PRIMARY_BLUE};
            border: 1px solid #C7D2FE;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
        }}
        .section-title {{
            margin-top: 0.25rem;
            margin-bottom: 0.15rem;
            font-size: 1.35rem;
            font-weight: 850;
            color: #111827;
            letter-spacing: 0;
        }}
        .section-subtitle {{
            color: #6B7280;
            font-size: 0.95rem;
            margin-bottom: 0.65rem;
        }}
        hr {{
            margin: 0.55rem 0 1rem 0;
            border: 0;
            border-top: 1px solid #E5E7EB;
        }}
        div[data-testid="stDataFrame"] {{
            border: 1px solid #E5E7EB;
            border-radius: 8px;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_evaluation() -> dict[str, Any]:
    return json.loads((CACHE_DIR / "final_evaluation.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_sample_rows() -> pd.DataFrame:
    return pd.read_parquet(CACHE_DIR / "sample_rows.parquet")


@st.cache_data(show_spinner=False)
def load_demo_predictions() -> pd.DataFrame:
    return pd.read_parquet(CACHE_DIR / "demo_predictions.parquet")


@st.cache_data(show_spinner=False)
def load_feature_distributions() -> dict[str, Any]:
    return json.loads((CACHE_DIR / "feature_distributions.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_json_file(name: str) -> dict[str, Any]:
    return json.loads((CACHE_DIR / name).read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_markdown(name: str) -> str:
    return (PROJECT_ROOT / "outputs" / name).read_text(encoding="utf-8")


@st.cache_resource(show_spinner=False)
def load_models() -> tuple[Any, dict[str, Any]]:
    """Load lightweight runtime models. The Spark LR model is intentionally skipped."""
    calibrators = {}
    calibrator_dir = PROJECT_ROOT / "outputs" / "models" / "calibrators"
    for path in calibrator_dir.glob("*.joblib"):
        calibrators[path.stem] = joblib.load(path)

    booster = None
    model_path = PROJECT_ROOT / "outputs" / "models" / "xgb_model.json"
    if model_path.exists():
        try:
            import xgboost as xgb

            booster = xgb.Booster()
            booster.load_model(str(model_path))
        except Exception:
            booster = None
    return booster, calibrators


def figure_path(filename: str) -> Path:
    return FIGURE_DIR / filename


def format_number(n: float | int, compact: bool = False) -> str:
    n_float = float(n)
    if compact:
        if abs(n_float) >= 1_000_000:
            return f"{n_float / 1_000_000:.1f}M"
        if abs(n_float) >= 1_000:
            return f"{n_float / 1_000:.1f}K"
    return f"{int(round(n_float)):,}"


def format_pct(p: float, decimals: int = 2) -> str:
    return f"{p * 100:.{decimals}f}%"


def metric_card(label: str, value: str, delta: str | None = None) -> None:
    delta_html = f'<div class="metric-delta">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, subtitle: str | None = None) -> None:
    subtitle_html = f'<div class="section-subtitle">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="section-title">{title}</div>
        {subtitle_html}
        <hr />
        """,
        unsafe_allow_html=True,
    )


def soft_card(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="soft-card">
            <h4 style="margin: 0 0 .45rem 0; color: #111827;">{title}</h4>
            <div style="color: #4B5563; font-size: .94rem; line-height: 1.45;">{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def callout(text: str) -> None:
    st.markdown(f'<div class="callout">{text}</div>', unsafe_allow_html=True)


def badges(items: list[str]) -> None:
    html = "".join(f'<span class="badge">{item}</span>' for item in items)
    st.markdown(html, unsafe_allow_html=True)


def test_metric_rows(evaluation: dict[str, Any], variants: list[str] | None = None) -> pd.DataFrame:
    variants = variants or ["raw", "platt", "isotonic"]
    rows = []
    for model_key in ["lr", "xgb"]:
        for variant in variants:
            metrics = evaluation["models"][model_key]["variants"][variant]["test"]
            rows.append(
                {
                    "Model": model_key.upper(),
                    "Variant": variant,
                    "AUC": metrics["auc"],
                    "Log Loss": metrics["logloss"],
                    "Brier": metrics["brier"],
                    "ECE": metrics["ece"],
                    "Mean Pred": metrics["mean_pred"],
                    "Actual CTR": metrics["actual_rate"],
                }
            )
    return pd.DataFrame(rows)
