# Scalable CTR Prediction on Criteo Ad Click Logs

## Abstract

This project builds an end-to-end Big Data pipeline for click-through rate (CTR) prediction using the Criteo Display Advertising Challenge dataset. The pipeline uses PySpark to ingest a large tab-separated dataset, apply an explicit schema, handle missing values, perform scalable exploratory analysis, engineer numerical and high-cardinality categorical features, and train CTR prediction models under local hardware constraints.

The local dataset contains tens of millions of ad impressions with one binary click label, 13 integer features, and 26 anonymized hashed categorical features. The project is designed for an M4 MacBook Pro with 16 GB RAM, so Spark jobs use explicit schemas, bounded driver memory, and careful shuffle settings.

## Team Members

- Viral Dalal
- Vedant Pradhan
- Dhanushkumar Jayakumar Vasuki

## Tech Stack

- Python 3
- Java 17
- Apache Spark / PySpark
- Spark SQL
- Parquet / PyArrow
- pandas, NumPy
- matplotlib, seaborn, Plotly
- scikit-learn
- XGBoost, LightGBM
- Streamlit
- Jupyter

## Setup

From the project root:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Java 17 should be available before running Spark:

```bash
export PATH="/opt/homebrew/opt/openjdk@17/bin:$PATH"
export JAVA_HOME="/opt/homebrew/opt/openjdk@17"
java -version
```

**Note:** The Java exports above should be added to `~/.zshrc` permanently so they persist across terminal sessions. Run `source ~/.zshrc` after adding them.

Place `train.txt` in `data/raw/`, then run the smoke test:

```bash
source venv/bin/activate
python test_setup.py
```

Expected dataset shape:

- `train.txt`: 40 columns total
- `label`: binary integer target
- `I1`-`I13`: integer features
- `C1`-`C26`: hashed categorical string features
