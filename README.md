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

## Data Source

The dataset used for this project is the Kaggle mirror of the Criteo Display Advertising Challenge dataset:

```text
https://www.kaggle.com/datasets/mrkmakr/criteo-dataset/data
```

The raw files are intentionally **not committed to GitHub** because they are large. To reproduce the project, download the dataset from Kaggle and place the extracted files in:

```text
data/raw/train.txt
data/raw/test.txt
```

Expected raw schema:

- Column 1: `label`, binary click target (`0` or `1`)
- Columns 2-14: `I1`-`I13`, integer features
- Columns 15-40: `C1`-`C26`, hashed categorical string features
- Format: tab-separated text, no header
- Missing values: empty fields

Expected training file size and shape:

```text
train.txt: ~11 GB
rows: 45,840,617
columns: 40
```

## Repository Contents

```text
src/                         PySpark and ML pipeline scripts
notebooks/                   Executed EDA notebook
dashboard/                   Streamlit dashboard and cache
Info/                        Phase-by-phase project progress notes
outputs/*.md                 Generated project reports
outputs/*.json               Final metrics used by dashboard
outputs/figures/             EDA and calibration figures
requirements.txt             Python dependencies
test_setup.py                Spark/data smoke test
```

Not committed:

```text
data/                        Raw and processed dataset files
venv/                        Local Python virtual environment
outputs/models/              Trained model artifacts and prediction Parquets
```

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

Create the raw data directory and place the downloaded Kaggle files there:

```bash
mkdir -p data/raw
# Put train.txt and test.txt inside data/raw/
```

Then run the smoke test:

```bash
source venv/bin/activate
python test_setup.py
```

Expected dataset shape:

- `train.txt`: 40 columns total
- `label`: binary integer target
- `I1`-`I13`: integer features
- `C1`-`C26`: hashed categorical string features

## Reproducing the Full Pipeline

Run commands from the project root with the virtual environment activated:

```bash
cd /path/to/criteo-ctr-project
source venv/bin/activate
```

### Phase 1: Ingestion

Converts raw TSV data to cleaned, partitioned Parquet:

```bash
python src/ingest.py
```

Output:

```text
data/processed/train_parquet/
```

### Phase 2: EDA

The executed notebook is already included:

```text
notebooks/01_eda.ipynb
```

To rebuild it from the notebook source:

```bash
jupyter nbconvert --to notebook --execute notebooks/01_eda.ipynb --output 01_eda.ipynb --ExecutePreprocessor.timeout=1800
```

Outputs:

```text
outputs/figures/
outputs/eda_summary.md
```

### Phase 3: Feature Engineering

Builds the 278,589-dimensional sparse feature vectors:

```bash
python src/features.py
```

Output:

```text
data/processed/train_features/
outputs/feature_engineering_report.md
```

### Phase 4: Model Training

Train the Spark Logistic Regression baseline first:

```bash
python src/train_baseline.py
```

Then train the sampled XGBoost model:

```bash
python src/train_xgboost.py
```

Outputs:

```text
outputs/models/
outputs/training_report.md
```

### Phase 5: Calibration

Fits Platt and isotonic calibrators, computes final metrics, and generates calibration figures:

```bash
python src/calibrate.py
```

Outputs:

```text
outputs/calibration_report.md
outputs/final_evaluation.json
outputs/figures/11_reliability_diagrams.png
outputs/figures/12_subsampling_correction.png
outputs/figures/13_calibration_metrics.png
```

## Running the Streamlit Dashboard

The dashboard uses precomputed cache files and does **not** start Spark at runtime.

To run the dashboard:

```bash
source venv/bin/activate
streamlit run dashboard/app.py
```

Open:

```text
http://localhost:8501
```

If you regenerate outputs or want to rebuild the dashboard cache:

```bash
python dashboard/precompute.py
streamlit run dashboard/app.py
```

Dashboard pages:

- Home: project overview and architecture
- Dataset and EDA: schema, sample rows, EDA findings
- Feature Engineering: cardinality strategy and vector composition
- Model Performance: LR vs. XGBoost results
- Calibration: reliability diagrams and subsampling correction
- Live Prediction: cached sample prediction demo
- Project Info: team, reports, tech stack, references

## Important Dataset Note

The Kaggle Criteo dataset has an observed click rate of about `25.6%`, which is much higher than real-world CTR. This is expected because the released dataset was subsampled before publication. The project explicitly documents this sampling bias and includes Phase 5 probability calibration plus production-prior correction scenarios for `5%` and `3%` target CTR.

## Current Best Results

Test-set model performance:

```text
Logistic Regression AUC: 0.7253
XGBoost AUC:             0.7590
```

Calibration:

```text
Best pure ECE:             LR + isotonic, ECE 0.0028
Best model tradeoff:       XGBoost + isotonic, AUC 0.7589 and ECE 0.0047
```
