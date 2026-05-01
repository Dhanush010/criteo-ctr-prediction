# Project Phase Progress

This file tracks the completed phases for the Criteo CTR Big Data project. Each phase records what was built, what was verified, and any important notes for the final report or presentation.

## Phase 0: Environment And Project Setup

### Completed Work

- Created the project folder `criteo-ctr-project/`.
- Created the standard project structure:
  - `data/raw/`
  - `data/processed/`
  - `src/`
  - `notebooks/`
  - `outputs/figures/`
  - `outputs/models/`
  - `dashboard/`
  - `Info/`
- Created `requirements.txt`.
- Created `.gitignore`.
- Created `README.md`.
- Created `test_setup.py`.
- Installed Homebrew OpenJDK 17.
- Added Java 17 configuration to `~/.zshrc`:

```bash
export PATH="/opt/homebrew/opt/openjdk@17/bin:$PATH"
export JAVA_HOME="/opt/homebrew/opt/openjdk@17"
```

- Created a Python virtual environment at `venv/`.
- Installed the project Python stack:
  - `pyspark==3.5.1`
  - `pandas`
  - `numpy`
  - `matplotlib`
  - `seaborn`
  - `plotly`
  - `scikit-learn`
  - `xgboost`
  - `lightgbm`
  - `streamlit`
  - `jupyter`
  - `ipykernel`
  - `pyarrow`
- Linked the existing extracted Kaggle files into `data/raw/`:
  - `train.txt`
  - `test.txt`

### Verification

- Java version after sourcing `.zshrc`:

```text
openjdk version "17.0.19"
JAVA_HOME=/opt/homebrew/opt/openjdk@17
```

- PySpark version in the virtual environment:

```text
pyspark 3.5.1
```

- Dataset file sizes:

```text
data/raw/train.txt: 11147184845 bytes
data/raw/test.txt: 1460246311 bytes
```

- `test_setup.py` successfully initialized Spark, loaded the raw TSV with an explicit schema, printed the schema, showed sample rows, and counted the full training dataset.

### Smoke Test Result

```text
Spark version: 3.5.1
Column count: 40
Total rows: 45840617
Count time seconds: 5.67
```

### Notes

- The project uses the Kaggle Criteo Display Advertising Challenge dataset instead of the full 1 TB Criteo Click Logs dataset because the full dataset is too large for local development.
- The Kaggle dataset is still large enough for a Big Data course project: about 45.8 million training rows and an 11.15 GB raw training file.
- The training schema is:
  - `label`: binary click target
  - `I1`-`I13`: integer features
  - `C1`-`C26`: hashed categorical string features

## Phase 1: Data Ingestion Pipeline

### Completed Work

- Created `src/ingest.py`.
- Built a production-style PySpark ETL pipeline that:
  - Initializes a SparkSession configured for a 16 GB RAM MacBook.
  - Uses an explicit 40-column schema.
  - Reads `data/raw/train.txt` as tab-separated data with `mode="FAILFAST"`.
  - Converts empty fields into `NULL`.
  - Adds missing-value indicator columns for all integer features before imputation.
  - Fills missing integer values with `-1`.
  - Fills missing categorical values with `__MISSING__`.
  - Adds a simulated `day_bucket` column with 7 buckets.
  - Writes optimized Snappy-compressed Parquet files to `data/processed/train_parquet/`.
  - Partitions output by `day_bucket`.
  - Repartitions to 14 partitions before writing.
  - Reads the Parquet output back for verification.
  - Prints a benchmark report.

### Output

- Parquet output path:

```text
data/processed/train_parquet/
```

- Final Parquet schema has 54 columns:
  - 1 label column
  - 13 integer feature columns
  - 26 categorical feature columns
  - 13 integer missing-indicator columns
  - 1 `day_bucket` partition column

### Benchmark Report

```text
========================================================================
Criteo Ingestion Benchmark
========================================================================
Input file size                          10.38 GB
Parquet output size                       3.02 GB
Compression ratio                           3.44x
Read-back row count                    45,840,617
Load+transform plan time                  0.74 s
Write time                              482.79 s
Total wall-clock time                   483.92 s
========================================================================
```

### Verification

```text
Row count verification: PASSED
Column count verification: PASSED
Column count: 54
```

### Day Bucket Distribution

```text
+----------+-------+
|day_bucket|  count|
+----------+-------+
|         1|6548660|
|         2|6548660|
|         3|6548660|
|         4|6548660|
|         5|6548659|
|         6|6548659|
|         7|6548659|
+----------+-------+
```

### Notes

- The global `ntile(7)` window produced the expected Spark warning:

```text
WindowExec: No Partition Defined for Window operation! Moving all data to a single partition, this can cause serious performance degradation.
```

- This warning was expected because the pipeline intentionally creates global chronological-style day buckets from one continuous chronologically ordered file.
- No malformed-row errors occurred.
- No memory errors occurred.
- No unusual GC warnings were observed.
- The final compression ratio was `3.44x`, reducing the raw 10.38 GB TSV to 3.02 GB of Snappy Parquet.

## Phase 2: Exploratory Data Analysis

### Completed Work

- Created and executed `notebooks/01_eda.ipynb`.
- Registered the project virtual environment as a Jupyter kernel:

```text
Criteo CTR (venv)
```

- Loaded the Phase 1 Parquet dataset from:

```text
data/processed/train_parquet/
```

- Built a report-style EDA notebook with markdown explanations, PySpark aggregations, pandas summaries, and matplotlib visualizations.
- Saved report-quality figures to `outputs/figures/`.
- Wrote key findings to `outputs/eda_summary.md`.

### Execution Notes

- The notebook was executed end-to-end with `jupyter nbconvert`.
- The full 54-column dataset was too wide to cache safely as the original 25 Parquet partitions on an 8 GB Spark driver, so the notebook repartitions to 100 smaller partitions before the single cache call.
- Repeated `df.stat.corr()` calls caused Java heap pressure, so Pearson correlations were computed with a single-pass aggregation formula instead.
- Spark emitted many memory-spill warnings while caching and reusing the large DataFrame. These warnings were expected under the 16 GB RAM hardware constraint and did not prevent final completion.

### Key Findings

```text
Rows: 45,840,617
Columns: 54
Overall CTR: 25.6223%
Non-click/click ratio: 2.90:1
```

Important interpretation:

- The observed 25.6% click rate is not representative of real-world production CTR, which is usually closer to 1-5%.
- The Kaggle Criteo dataset was subsampled before release, with clicked and non-clicked examples retained at different rates.
- This means raw model probabilities trained on this dataset will be biased high unless calibration/subsampling correction is applied later.
- AUC-ROC remains useful because it is insensitive to class proportions, but log loss should be interpreted as dataset-specific.

CTR by day bucket:

```text
day_bucket=1: 24.8536%
day_bucket=2: 25.6662%
day_bucket=3: 25.5076%
day_bucket=4: 25.3466%
day_bucket=5: 26.3187%
day_bucket=6: 25.6946%
day_bucket=7: 25.9690%
```

Top integer features by missing rate:

```text
I12: 76.5%
I1 : 45.4%
I10: 45.4%
```

Top categorical features by missing rate:

```text
C22: 76.3%
C26: 44.0%
C25: 44.0%
```

Highest-cardinality categorical feature:

```text
C3: approximately 10,109,504 unique values
```

Strongest integer-feature Pearson correlation with label:

```text
I10: 0.174570
```

Null indicator lift:

```text
No integer null-indicator had greater than 2x click-rate lift.
```

### Generated Figures

```text
02_class_imbalance.png
03_ctr_by_day.png
04_missing_integer.png
05_missing_categorical.png
06_integer_distributions.png
07_cardinality.png
09_correlations.png
10_null_indicator_lift.png
```

### Phase 3 Direction

- Use a chronological train/validation split based on `day_bucket`.
- Keep integer missing indicators because missingness has measurable click-rate differences.
- Apply log transforms or bucketization to skewed integer features.
- Use feature hashing or frequency-based encoding for high-cardinality categorical features.
- Evaluate models with log loss, AUC, and calibration rather than accuracy.

## Phase 3: Feature Engineering Pipeline

### Completed Work

- Created `src/features.py`.
- Built a production-style PySpark feature engineering pipeline that:
  - Loads the cleaned Phase 1 Parquet dataset.
  - Computes categorical cardinalities in one Spark aggregation.
  - Splits categorical features into high-, medium-, and low-cardinality strategies.
  - Applies rare-category bucketing to low- and medium-cardinality categorical columns.
  - Adds log-clipped integer features.
  - Adds quantile bucket features for all integer columns.
  - Keeps all integer missing-indicator columns.
  - Adds frequency encoding and string indexing for low-cardinality categorical columns.
  - Adds `FeatureHasher` vectors for medium- and high-cardinality categorical columns.
  - Assembles one final sparse ML feature vector.
  - Writes the model-ready dataset to `data/processed/train_features/`.
  - Writes a feature engineering report to `outputs/feature_engineering_report.md`.

### Local-Machine Adjustment

- The first implementation attempted to materialize the rare-bucketed DataFrame in memory and hit Java heap pressure.
- The final implementation writes a disk-backed intermediate Parquet dataset at:

```text
data/processed/_tmp_feature_rare_bucketed/
```

- This intermediate is about `2.9G` and exists only to keep the 16 GB local machine stable by cutting long Spark lineage before integer bucketization and hashing.

### Cardinality Strategy

```text
HIGH_CARD (7): C3, C4, C12, C16, C21, C24, C26
MED_CARD  (8): C1, C7, C10, C11, C13, C15, C18, C19
LOW_CARD (11): C2, C5, C6, C8, C9, C14, C17, C20, C22, C23, C25
```

### Feature Vector

```text
Integer log features:                    13
Integer quantile bucket features:         13
Integer missing-indicator features:       13
Low-card categorical index features:      11
Low-card categorical frequency features:  11
Medium-card hash vector dimensions:   16,384
High-card hash vector dimensions:    262,144
Final feature vector dimension:      278,589
```

### Benchmark Report

```text
============================================================================
Criteo Feature Engineering Benchmark
============================================================================
Input rows                                         45,840,617
Output rows                                        45,840,617
Feature vector dimension                              278,589
HIGH_CARD columns                                           7
MED_CARD columns                                            8
LOW_CARD columns                                           11
Input Parquet size                                    3.02 GB
Feature Parquet size                                  5.41 GB
Size ratio input/output                                 0.56x
Total wall-clock time                              1360.60 s
============================================================================
```

### Verification

```text
Row count verification: PASSED
Output schema verification: PASSED
Output column count: 3
Feature vector dimension: 278,589
```

Output schema:

```text
label: integer
features: vector
day_bucket: integer
```

Day bucket distribution:

```text
+----------+-------+
|day_bucket|  count|
+----------+-------+
|         1|6548660|
|         2|6548660|
|         3|6548660|
|         4|6548660|
|         5|6548659|
|         6|6548659|
|         7|6548659|
+----------+-------+
```

### Warnings And Notes

- Spark emitted expected memory pressure warnings on the 16 GB laptop, including page-allocation and GC-locker retries.
- `QuantileDiscretizer` emitted expected warnings that some integer columns had identical quantiles, so Spark used fewer than 10 effective buckets for those columns.
- Spark emitted large-task-binary warnings during final feature assembly; this is expected because the pipeline combines many generated feature expressions and hashing stages.
- No row loss occurred.
- The final feature Parquet is larger than the cleaned input Parquet because sparse vectors store model-ready feature metadata and hashed feature indices.

## Phase 4: Model Training

### Completed Work

- Created `src/train_baseline.py`.
- Created `src/train_xgboost.py`.
- Trained a full-data Spark MLlib Logistic Regression baseline on the chronological training split.
- Trained a sampled Spark XGBoost model on a laptop-safe stratified subset.
- Saved model artifacts and metrics under `outputs/models/`.
- Saved validation/test prediction Parquet outputs for Phase 5 calibration.
- Generated `outputs/training_report.md`.

### Time-Based Split

```text
Train:      day_bucket IN (1, 2, 3, 4, 5)
Validation: day_bucket = 6
Test:       day_bucket = 7
```

### Logistic Regression Benchmark

```text
Train rows:              32,743,299
Validation rows:          6,548,659
Test rows:                6,548,659
Training time:          1921.97 s
Validation AUC:            0.728806
Validation log loss:       0.539231
Test AUC:                  0.725262
Test log loss:             0.543062
Avg pred prob val:         0.259415
Actual CTR val:            0.256946
Avg pred prob test:        0.259506
Actual CTR test:           0.259690
```

### XGBoost Benchmark

```text
Train sample rows:        999,771
Validation sample rows:   200,003
Test sample rows:         200,029
Training rounds:              120
Best iteration:               119
Training time:             90.85 s
Validation AUC:            0.764812
Validation log loss:       0.481355
Test AUC:                  0.759009
Test log loss:             0.488598
Avg pred prob val:         0.259573
Actual CTR val:            0.257786
Avg pred prob test:        0.260455
Actual CTR test:           0.262442
```

### Saved Artifacts

```text
outputs/models/lr_model/
outputs/models/lr_metrics.json
outputs/models/predictions/lr_predictions/
outputs/models/xgb_model.json
outputs/models/xgb_spark_model/
outputs/models/xgb_metrics.json
outputs/models/predictions/xgb_predictions/
outputs/training_report.md
```

### Notes

- Full-data Logistic Regression originally hit Java heap pressure, so the final script uses smaller LR training blocks and a higher repartition count.
- Spark XGBoost's built-in validation-indicator early-stopping path failed on local sparse-vector partitions with `ValueError: need at least one array to concatenate`.
- This appears to be a limitation of the XGBoost-Spark integration on certain local Spark/Python combinations, particularly when sparse vector partitions do not line up cleanly with the validation indicator path.
- The final XGBoost run replaced automatic early stopping with fixed-round training for 120 boosting rounds, then performed post-training evaluation on separate validation and test samples.
- This fixed-round approach trades automatic early stopping for reliability, which is the right engineering tradeoff for a memory-constrained local machine.
- XGBoost outperformed Logistic Regression on both validation and test AUC despite using a much smaller stratified training sample.
- Average predicted probabilities remain close to the Kaggle dataset CTR, not real-world production CTR. Phase 5 should focus on calibration and Criteo subsampling correction.
- Final model artifacts are storage-light: `outputs/models/` is about 111 MB.

## Phase 5: Probability Calibration And Final Evaluation

### Completed Work

- Created `src/calibrate.py`.
- Loaded Phase 4 validation/test predictions:
  - `outputs/models/predictions/lr_predictions/`
  - `outputs/models/predictions/xgb_predictions/`
- Fitted Platt scaling and isotonic regression calibrators using validation day `day_bucket=6`.
- Evaluated raw, calibrated, and subsampling-corrected variants on held-out test day `day_bucket=7`.
- Saved calibration artifacts, figures, report, and final evaluation JSON.

### Subsampling Correction

The Kaggle Criteo dataset has an inflated click rate because positive and negative examples were retained at different rates before release. Phase 5 computes production-prior correction weights from the observed dataset CTR and target real-world CTR scenarios.

```text
Observed dataset CTR used: 0.2569
5% target CTR weight:      0.152240
3% target CTR weight:      0.089461
```

Correction formula:

```text
p_corrected = (p_pred * w) / (p_pred * w + (1 - p_pred))
w = (p_true * (1 - p_observed)) / (p_observed * (1 - p_true))
```

### Test Set Calibration Summary

```text
Model    Variant                   AUC   LogLoss    Brier      ECE
----------------------------------------------------------------------------
LR       raw                    0.7253    0.5431   0.1806   0.0678
LR       platt                  0.7253    0.5097   0.1679   0.0116
LR       isotonic               0.7253    0.5086   0.1676   0.0028
LR       raw_corrected_5pct     0.7253    0.7823   0.2323   0.2085
LR       raw_corrected_3pct     0.7253    0.8990   0.2425   0.2289
XGB      raw                    0.7590    0.4886   0.1598   0.0139
XGB      platt                  0.7590    0.4907   0.1603   0.0210
XGB      isotonic               0.7589    0.4878   0.1595   0.0047
XGB      raw_corrected_5pct     0.7590    0.7125   0.2154   0.2004
XGB      raw_corrected_3pct     0.7590    0.8257   0.2307   0.2238
```

### Key Findings

- Best pure calibration by test ECE: `lr_isotonic` with ECE `0.002836`.
- Best ranking/calibration tradeoff: `xgb_isotonic`, with much higher AUC (`0.758927`) and still-low ECE (`0.004743`).
- LR isotonic reduced ECE from `0.067772` to `0.002836`.
- XGBoost isotonic reduced ECE from `0.013880` to `0.004743`.
- Calibration preserved ranking performance: AUC stayed essentially unchanged across raw, Platt, and isotonic variants.
- 5% subsampling correction shifted mean test predictions close to production-prior scale:
  - LR: `0.051186`
  - XGB: `0.062064`
- 3% subsampling correction shifted mean test predictions close to conservative production-prior scale:
  - LR: `0.030761`
  - XGB: `0.038659`
- Corrected variants have high log loss/ECE when evaluated against Kaggle labels because the Kaggle test labels still follow the inflated released-dataset class prior. The corrected probabilities are production-prior scenarios, not Kaggle-prior calibration outputs.

### Saved Artifacts

```text
outputs/models/calibrators/lr_platt.joblib
outputs/models/calibrators/lr_isotonic.joblib
outputs/models/calibrators/xgb_platt.joblib
outputs/models/calibrators/xgb_isotonic.joblib
outputs/figures/11_reliability_diagrams.png
outputs/figures/12_subsampling_correction.png
outputs/figures/13_calibration_metrics.png
outputs/calibration_report.md
outputs/final_evaluation.json
```

### Storage Notes

- Calibration artifacts are small: `outputs/models/calibrators/` is about 28 KB.
- Phase 5 figures are about 1.9 MB total.
- `outputs/models/` remains about 111 MB total after Phase 5.

## Phase 6: Streamlit Dashboard

### Completed Work

- Created the Streamlit dashboard under `dashboard/`.
- Added a Spark-only precompute script at `dashboard/precompute.py`.
- Added shared dashboard utilities at `dashboard/utils.py`.
- Added Streamlit theme configuration at `dashboard/.streamlit/config.toml`.
- Added dashboard run instructions at `dashboard/README.md`.
- Built the home page and six demo pages:
  - Home: project overview, metrics, and architecture diagram.
  - Dataset and EDA: schema, sample rows, EDA figures, and interpretation callouts.
  - Feature Engineering: cardinality strategy and feature-vector composition.
  - Model Performance: LR vs. XGBoost comparison and time-based split visualization.
  - Calibration: reliability diagrams, metrics table, and interactive subsampling correction.
  - Live Prediction: cached sample-row demo with raw, calibrated, and production-adjusted probabilities.
  - Project Info: team, reports, tech stack, references, and course details.

### Dashboard Runtime Design

- No PySpark is used at dashboard runtime.
- All heavy computation is precomputed into `dashboard/cache/`.
- Streamlit uses cached pandas/JSON/image loads via `@st.cache_data`.
- Lightweight model assets and calibrators load through `@st.cache_resource`.
- The LR Spark model is intentionally not loaded because it would slow down or break a live demo.
- The live prediction page uses precomputed XGBoost sample predictions for reliability rather than recreating the full 278,589-dimensional Spark feature pipeline inside Streamlit.

### Precompute Cache

`dashboard/precompute.py` completed successfully and generated:

```text
dashboard/cache/sample_rows.parquet
dashboard/cache/demo_predictions.parquet
dashboard/cache/feature_distributions.json
dashboard/cache/cardinality_table.json
dashboard/cache/ctr_by_day.json
dashboard/cache/missing_rates.json
dashboard/cache/top_categories.json
dashboard/cache/final_evaluation.json
dashboard/cache/figures/*.png
```

Cache verification:

```text
sample_rows: 1000 rows
demo_predictions: 1000 rows
figures: 11 PNG files
cardinality rows: 26
```

### Verification

- `python -m py_compile` passed for all dashboard Python files.
- `dashboard/precompute.py` ran successfully.
- Streamlit launched successfully at:

```text
http://localhost:8501
```

- The local app endpoint returned `HTTP/1.1 200 OK`.
- All page files executed/import-checked without errors.

### Storage Notes

```text
dashboard/:       2.3 MB
dashboard/cache/: 2.1 MB
cached figures:   1.9 MB
```

The dashboard adds very little disk usage because it reuses compact summary artifacts instead of duplicating large datasets.
