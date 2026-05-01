# Criteo CTR Streamlit Dashboard

This dashboard is the live demo interface for the Criteo CTR Big Data project. It loads only precomputed cache artifacts at runtime, so no Spark session starts during the demo.

## Run Precompute

From the project root:

```bash
source venv/bin/activate
python dashboard/precompute.py
```

This creates `dashboard/cache/` with sample rows, summary JSON files, copied figures, final metrics, and demo prediction rows.

## Launch Dashboard

```bash
source venv/bin/activate
streamlit run dashboard/app.py
```

## Pages

- Home: project overview, headline metrics, architecture diagram.
- Dataset and EDA: dataset schema, sample rows, CTR, missingness, distributions, cardinality.
- Feature Engineering: cardinality strategy and final feature-vector composition.
- Model Performance: LR vs. XGBoost metrics and time-based validation split.
- Calibration: reliability diagrams, calibration comparison, subsampling correction.
- Live Prediction: reliable sample-row prediction demo with raw, calibrated, and production-adjusted probabilities.
- Project Info: team, reports, tech stack, and references.

## Architecture

The dashboard runtime is intentionally lightweight:

- No PySpark at runtime.
- No full model retraining.
- No raw 11 GB TSV reads.
- All figures, metrics, and demo predictions come from `dashboard/cache/`.
- `@st.cache_data` and `@st.cache_resource` are used for repeated loads.

## Troubleshooting

- If a page says cache files are missing, run `python dashboard/precompute.py`.
- If figures do not display, confirm `dashboard/cache/figures/` contains PNG files.
- If Live Prediction cannot display results, reload a random sample and press `PREDICT` again.
- If Streamlit uses the wrong Python environment, activate `venv` before launching.
