from pathlib import Path

import nbformat as nbf


def md_cell(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code_cell(text: str):
    return nbf.v4.new_code_cell(text.strip())


def main() -> None:
    nb_path = Path("notebooks/01_eda.ipynb")
    nb_path.parent.mkdir(parents=True, exist_ok=True)

    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {
            "display_name": "Criteo CTR (venv)",
            "language": "python",
            "name": "criteo-ctr",
        },
        "language_info": {
            "name": "python",
            "pygments_lexer": "ipython3",
        },
    }

    cells = []

    cells.append(md_cell("""
# Scalable CTR Prediction on Criteo Ad Click Logs: EDA

This notebook explores the cleaned Criteo Display Advertising Challenge training data produced in Phase 1. The goal is to understand class imbalance, temporal click behavior, missingness, integer feature distributions, categorical cardinality, top categories, simple correlations, and whether missingness itself has predictive signal.

## Table of Contents

1. Spark Session & Data Load
2. Class Imbalance Analysis
3. Click-Through Rate by Day Bucket
4. Missing Value Analysis: Integer Features
5. Missing Value Analysis: Categorical Features
6. Integer Feature Distributions
7. Categorical Feature Cardinality
8. Top Categories per High-Cardinality Feature
9. Correlation of Integer Features with Click Label
10. Null Indicator Predictive Power
11. Summary of Key Findings
12. Clean Shutdown
"""))

    cells.append(md_cell("""
# Section 0: Setup & Imports

We import Spark, plotting, and utility libraries, configure plotting defaults, create the figures directory, and define helper constants/functions used throughout the notebook.
"""))

    cells.append(code_cell("""
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
from IPython.display import Markdown, display
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import IntegerType

DATA_PATH = Path("../data/processed/train_parquet")
FIGURES_PATH = Path("../outputs/figures")
SUMMARY_PATH = Path("../outputs/eda_summary.md")
INTEGER_COLS = [f"I{i}" for i in range(1, 14)]
CATEGORICAL_COLS = [f"C{i}" for i in range(1, 27)]
NULL_INDICATOR_COLS = [f"I{i}_was_null" for i in range(1, 14)]
EXPECTED_ROW_COUNT = 45_840_617

FIGURES_PATH.mkdir(parents=True, exist_ok=True)
SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams["figure.dpi"] = 100
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 100)
pd.set_option("display.float_format", lambda x: f"{x:,.6f}")

NOTEBOOK_START = time.perf_counter()


def save_fig(fig, name: str, dpi: int = 300) -> Path:
    path = FIGURES_PATH / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", dpi=dpi)
    return path


def wilson_interval(clicks: pd.Series, impressions: pd.Series, z: float = 1.96) -> tuple[pd.Series, pd.Series]:
    phat = clicks / impressions
    denom = 1 + z**2 / impressions
    center = (phat + z**2 / (2 * impressions)) / denom
    spread = (z * np.sqrt((phat * (1 - phat) + z**2 / (4 * impressions)) / impressions)) / denom
    return center - spread, center + spread


def pct_color(value: float) -> str:
    if value > 50:
        return "#d73027"
    if value >= 20:
        return "#fdae61"
    return "#1a9850"


print(f"Figures will be saved to: {FIGURES_PATH.resolve()}")
"""))

    cells.append(md_cell("""
# Section 1: Spark Session & Data Load

We start a local Spark session using the same memory-conscious configuration as Phase 1, load the cleaned Parquet dataset, cache it once for reuse, and verify the row/column counts and schema.
"""))

    cells.append(code_cell("""
spark = (
    SparkSession.builder.appName("CriteoEDA")
    .master("local[*]")
    .config("spark.driver.memory", "8g")
    .config("spark.driver.maxResultSize", "2g")
    .config("spark.sql.shuffle.partitions", "100")
    .config("spark.sql.execution.arrow.pyspark.enabled", "true")
    .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
    .config("spark.sql.inMemoryColumnarStorage.batchSize", "5000")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

load_start = time.perf_counter()
# Repartition before the single cache call so cached batches are smaller on a
# 16 GB laptop. Caching the original 25 wide Parquet partitions can OOM locally.
df = spark.read.parquet(str(DATA_PATH)).repartition(100).cache()
row_count = df.count()
load_seconds = time.perf_counter() - load_start
column_count = len(df.columns)

print(f"Loaded rows: {row_count:,}")
print(f"Loaded columns: {column_count}")
print(f"Load + cache count time: {load_seconds:.2f} seconds")
df.printSchema()
df.limit(5).show(truncate=True)
"""))

    cells.append(md_cell("""
**Takeaway:** The cleaned Parquet dataset loaded successfully. Because Parquet is columnar and partition-aware, repeated analysis is much faster and cleaner than scanning the raw TSV every time.
"""))

    cells.append(md_cell("""
# Section 2: Class Imbalance Analysis

CTR datasets are usually extremely imbalanced. Here we compute total clicks, non-clicks, and the overall click-through rate, then visualize the imbalance with a pie chart and bar chart.
"""))

    cells.append(code_cell("""
class_start = time.perf_counter()
class_counts_pdf = df.groupBy("label").count().orderBy("label").toPandas()
clicks = int(class_counts_pdf.loc[class_counts_pdf["label"] == 1, "count"].iloc[0])
non_clicks = int(class_counts_pdf.loc[class_counts_pdf["label"] == 0, "count"].iloc[0])
overall_ctr = clicks / row_count
imbalance_ratio = non_clicks / clicks

print(f"Clicks: {clicks:,}")
print(f"Non-clicks: {non_clicks:,}")
print(f"Overall CTR: {overall_ctr:.4%}")
print(f"Non-click / click ratio: {imbalance_ratio:.2f}:1")
print(f"Computed in {time.perf_counter() - class_start:.2f} seconds")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
labels = ["No Click", "Click"]
counts = [non_clicks, clicks]
colors = ["#4C78A8", "#F58518"]

axes[0].pie(counts, labels=labels, autopct="%1.2f%%", startangle=90, colors=colors)
axes[0].set_title("Class Share")

axes[1].bar(labels, counts, color=colors)
axes[1].set_title("Class Counts")
axes[1].set_ylabel("Rows")
axes[1].bar_label(axes[1].containers[0], labels=[f"{c:,}" for c in counts], padding=3)

fig.suptitle("Criteo Click Label Imbalance")
fig.tight_layout()
save_fig(fig, "02_class_imbalance")
plt.show()
"""))

    cells.append(md_cell("""
**Takeaway:** Clicks are a minority class, so raw accuracy would be misleading. Model evaluation should emphasize log loss, AUC, calibration, and possibly class weighting or sampling strategies.
"""))

    cells.append(md_cell("""
# Section 3: Click-Through Rate by Day Bucket

The Kaggle file is chronologically ordered, and Phase 1 assigned each row to one of seven synthetic day buckets. We inspect CTR over these buckets to look for temporal drift and verify that each bucket has comparable volume.
"""))

    cells.append(code_cell("""
day_pdf = (
    df.groupBy("day_bucket")
    .agg(
        F.count("*").alias("impressions"),
        F.sum("label").alias("clicks"),
        F.avg("label").alias("ctr"),
    )
    .orderBy("day_bucket")
    .toPandas()
)
day_pdf["ctr_low"], day_pdf["ctr_high"] = wilson_interval(day_pdf["clicks"], day_pdf["impressions"])
day_pdf["ctr_pct"] = day_pdf["ctr"] * 100

print(day_pdf)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(day_pdf["day_bucket"], day_pdf["ctr_pct"], marker="o", color="#2F5597")
axes[0].fill_between(
    day_pdf["day_bucket"],
    day_pdf["ctr_low"] * 100,
    day_pdf["ctr_high"] * 100,
    color="#2F5597",
    alpha=0.18,
    label="Wilson 95% CI",
)
axes[0].set_title("CTR by Day Bucket")
axes[0].set_xlabel("Day Bucket")
axes[0].set_ylabel("CTR (%)")
axes[0].legend()

axes[1].bar(day_pdf["day_bucket"].astype(str), day_pdf["impressions"], color="#59A14F")
axes[1].set_title("Impressions by Day Bucket")
axes[1].set_xlabel("Day Bucket")
axes[1].set_ylabel("Impressions")
axes[1].bar_label(axes[1].containers[0], labels=[f"{v/1e6:.2f}M" for v in day_pdf["impressions"]], padding=3)

fig.tight_layout()
save_fig(fig, "03_ctr_by_day")
plt.show()
"""))

    cells.append(md_cell("""
**Takeaway:** CTR changes across the chronological buckets, which supports using time-aware validation rather than a purely random split.
"""))

    cells.append(md_cell("""
# Section 4: Missing Value Analysis: Integer Features

Phase 1 preserved missingness through `I*_was_null` columns before filling integer nulls with `-1`. We use a single Spark aggregation to compute the missing percentage for all integer features.
"""))

    cells.append(code_cell("""
missing_int_exprs = [
    (F.sum(F.col(null_col)) / F.lit(row_count) * F.lit(100)).alias(null_col.replace("_was_null", ""))
    for null_col in NULL_INDICATOR_COLS
]
missing_int_wide = df.agg(*missing_int_exprs).toPandas()
missing_int_pdf = missing_int_wide.melt(var_name="feature", value_name="missing_pct").sort_values("missing_pct", ascending=False)
print(missing_int_pdf)

top3_integer_missing = missing_int_pdf.head(3).copy()

fig, ax = plt.subplots(figsize=(10, 6))
colors = [pct_color(v) for v in missing_int_pdf["missing_pct"]]
ax.barh(missing_int_pdf["feature"], missing_int_pdf["missing_pct"], color=colors)
ax.invert_yaxis()
ax.set_title("Integer Feature Missingness")
ax.set_xlabel("Missing Rows (%)")
for i, v in enumerate(missing_int_pdf["missing_pct"]):
    ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9)
fig.tight_layout()
save_fig(fig, "04_missing_integer")
plt.show()
"""))

    cells.append(md_cell("""
**Takeaway:** Integer features have very different missingness patterns. Highly missing features may still be useful if the missingness indicator itself carries click signal.
"""))

    cells.append(md_cell("""
# Section 5: Missing Value Analysis: Categorical Features

Categorical nulls were filled with `__MISSING__`. We compute the percentage of missing sentinel values for all 26 categorical columns in one aggregation pass.
"""))

    cells.append(code_cell("""
missing_cat_exprs = [
    (F.sum(F.when(F.col(col_name) == "__MISSING__", F.lit(1)).otherwise(F.lit(0))) / F.lit(row_count) * F.lit(100)).alias(col_name)
    for col_name in CATEGORICAL_COLS
]
missing_cat_wide = df.agg(*missing_cat_exprs).toPandas()
missing_cat_pdf = missing_cat_wide.melt(var_name="feature", value_name="missing_pct").sort_values("missing_pct", ascending=False)
print(missing_cat_pdf)

top3_categorical_missing = missing_cat_pdf.head(3).copy()

fig, ax = plt.subplots(figsize=(10, 9))
colors = [pct_color(v) for v in missing_cat_pdf["missing_pct"]]
ax.barh(missing_cat_pdf["feature"], missing_cat_pdf["missing_pct"], color=colors)
ax.invert_yaxis()
ax.set_title("Categorical Feature Missingness")
ax.set_xlabel("Missing Rows (%)")
for i, v in enumerate(missing_cat_pdf["missing_pct"]):
    ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=8)
fig.tight_layout()
save_fig(fig, "05_missing_categorical")
plt.show()
"""))

    cells.append(md_cell("""
**Takeaway:** Missingness among categorical features is concentrated in a subset of columns. Sparse categorical features need robust handling in Phase 3, such as feature hashing and explicit missing buckets.
"""))

    cells.append(md_cell("""
# Section 6: Integer Feature Distributions

Integer count features in ad data are usually heavy-tailed. To avoid collecting too much data to the driver, we sample at most 500K non-missing rows per integer feature and plot log-scaled histograms. Summary statistics are computed on the full Spark dataset.
"""))

    cells.append(code_cell("""
summary_pdf = df.select(INTEGER_COLS).describe().toPandas().set_index("summary")
display(summary_pdf)

null_counts = df.agg(*[F.sum(F.col(col_name)).alias(col_name) for col_name in NULL_INDICATOR_COLS]).first().asDict()
hist_samples = {}
for col_name, null_col in zip(INTEGER_COLS, NULL_INDICATOR_COLS):
    non_null_count = row_count - int(null_counts[null_col])
    fraction = min(1.0, 500_000 / non_null_count) if non_null_count else 0.0
    sample_pdf = (
        df.where(F.col(null_col) == 0)
        .select(col_name)
        .sample(withReplacement=False, fraction=fraction, seed=42)
        .limit(500_000)
        .toPandas()
    )
    hist_samples[col_name] = sample_pdf[col_name]
    print(f"{col_name}: sampled {len(sample_pdf):,} rows from {non_null_count:,} non-missing rows")

fig, axes = plt.subplots(4, 4, figsize=(16, 12))
axes = axes.flatten()
for idx, col_name in enumerate(INTEGER_COLS):
    values = hist_samples[col_name]
    axes[idx].hist(values, bins=60, color="#4C78A8", alpha=0.85)
    axes[idx].set_title(col_name)
    axes[idx].set_yscale("log")
    axes[idx].set_xlabel("Value")
    axes[idx].set_ylabel("Frequency (log)")

for idx in range(len(INTEGER_COLS), len(axes)):
    axes[idx].axis("off")

fig.suptitle("Integer Feature Distributions: Sampled Non-Missing Values", y=1.02)
fig.tight_layout()
save_fig(fig, "06_integer_distributions", dpi=200)
plt.show()
"""))

    cells.append(md_cell("""
**Takeaway:** The integer features are strongly skewed, with large ranges and outliers. Log transforms, bucketization, or quantile binning should be considered in feature engineering.
"""))

    cells.append(md_cell("""
# Section 7: Categorical Feature Cardinality

High-cardinality categorical features are central to CTR modeling. We estimate unique values using `approx_count_distinct` for all 26 categorical columns in a single Spark aggregation.
"""))

    cells.append(code_cell("""
cardinality_exprs = [F.approx_count_distinct(F.col(col_name), rsd=0.05).alias(col_name) for col_name in CATEGORICAL_COLS]
cardinality_wide = df.agg(*cardinality_exprs).toPandas()
cardinality_pdf = cardinality_wide.melt(var_name="feature", value_name="approx_cardinality").sort_values(
    "approx_cardinality", ascending=False
)
cardinality_pdf["approx_cardinality"] = cardinality_pdf["approx_cardinality"].astype(int)
print(cardinality_pdf)

top3_cardinality_features = cardinality_pdf.head(3)["feature"].tolist()
highest_cardinality_feature = cardinality_pdf.iloc[0]["feature"]
highest_cardinality_value = int(cardinality_pdf.iloc[0]["approx_cardinality"])

fig, ax = plt.subplots(figsize=(11, 9))
ax.barh(cardinality_pdf["feature"], cardinality_pdf["approx_cardinality"], color="#B07AA1")
ax.invert_yaxis()
ax.set_xscale("log")
ax.set_title("Approximate Categorical Cardinality")
ax.set_xlabel("Approximate Unique Values (log scale)")
for i, v in enumerate(cardinality_pdf["approx_cardinality"]):
    ax.text(v * 1.05, i, f"{v:,}", va="center", fontsize=8)
fig.tight_layout()
save_fig(fig, "07_cardinality")
plt.show()
"""))

    cells.append(md_cell("""
**Takeaway:** Cardinality varies widely across categorical features. Low-cardinality columns may be one-hot encoded, but high-cardinality columns are better suited to feature hashing or frequency-based encodings.
"""))

    cells.append(md_cell("""
# Section 8: Top Categories per High-Cardinality Feature

For the three highest-cardinality categorical columns, we inspect the most frequent categories and their click rates. We also compute lift over the baseline CTR to see whether common categories carry strong signal.
"""))

    cells.append(code_cell("""
top_category_tables = {}
for col_name in top3_cardinality_features:
    top_pdf = (
        df.groupBy(col_name)
        .agg(F.count("*").alias("count"), F.avg("label").alias("click_rate"))
        .orderBy(F.desc("count"))
        .limit(20)
        .toPandas()
    )
    top_pdf["lift_over_baseline"] = top_pdf["click_rate"] / overall_ctr
    top_category_tables[col_name] = top_pdf
    display(Markdown(f"## Top 20 Categories for `{col_name}`"))
    display(
        top_pdf.style.format(
            {"count": "{:,}", "click_rate": "{:.4%}", "lift_over_baseline": "{:.2f}x"}
        )
    )
"""))

    cells.append(md_cell("""
**Takeaway:** The top categories capture large volumes, but their click rates are not identical. Category-level click-rate lift suggests categorical features contain important predictive signal.
"""))

    cells.append(md_cell("""
# Section 9: Correlation of Integer Features with Click Label

We compute Pearson correlation between each integer feature and the click label, excluding the `-1` sentinel values by setting them to NULL before correlation. These correlations are expected to be weak but can still reveal directional signal.
"""))

    cells.append(code_cell("""
# Compute full-dataset Pearson correlations in one aggregation pass.
# For each feature, -1 sentinels are excluded by only accumulating rows where x != -1.
correlation_exprs = []
for col_name in INTEGER_COLS:
    valid = F.col(col_name) != -1
    x = F.col(col_name).cast("double")
    y = F.col("label").cast("double")
    correlation_exprs.extend(
        [
            F.sum(F.when(valid, F.lit(1.0)).otherwise(F.lit(0.0))).alias(f"{col_name}_n"),
            F.sum(F.when(valid, x).otherwise(F.lit(0.0))).alias(f"{col_name}_sum_x"),
            F.sum(F.when(valid, y).otherwise(F.lit(0.0))).alias(f"{col_name}_sum_y"),
            F.sum(F.when(valid, x * y).otherwise(F.lit(0.0))).alias(f"{col_name}_sum_xy"),
            F.sum(F.when(valid, x * x).otherwise(F.lit(0.0))).alias(f"{col_name}_sum_x2"),
            F.sum(F.when(valid, y * y).otherwise(F.lit(0.0))).alias(f"{col_name}_sum_y2"),
        ]
    )

correlation_values = df.agg(*correlation_exprs).first().asDict()
correlation_rows = []
for col_name in INTEGER_COLS:
    n = correlation_values[f"{col_name}_n"]
    sum_x = correlation_values[f"{col_name}_sum_x"]
    sum_y = correlation_values[f"{col_name}_sum_y"]
    sum_xy = correlation_values[f"{col_name}_sum_xy"]
    sum_x2 = correlation_values[f"{col_name}_sum_x2"]
    sum_y2 = correlation_values[f"{col_name}_sum_y2"]
    numerator = n * sum_xy - sum_x * sum_y
    denominator = np.sqrt((n * sum_x2 - sum_x**2) * (n * sum_y2 - sum_y**2))
    corr_value = numerator / denominator if denominator else np.nan
    correlation_rows.append({"feature": col_name, "correlation": corr_value})

corr_pdf = pd.DataFrame(correlation_rows)
corr_pdf["abs_correlation"] = corr_pdf["correlation"].abs()
corr_pdf = corr_pdf.sort_values("abs_correlation", ascending=False)
print(corr_pdf)

strongest_corr_feature = corr_pdf.iloc[0]["feature"]
strongest_corr_value = float(corr_pdf.iloc[0]["correlation"])

fig, ax = plt.subplots(figsize=(10, 6))
colors = ["#E15759" if v < 0 else "#59A14F" for v in corr_pdf["correlation"]]
ax.bar(corr_pdf["feature"], corr_pdf["correlation"], color=colors)
ax.axhline(0, color="black", linewidth=1)
ax.set_title("Pearson Correlation with Click Label")
ax.set_xlabel("Integer Feature")
ax.set_ylabel("Correlation")
ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
save_fig(fig, "09_correlations")
plt.show()
"""))

    cells.append(md_cell("""
**Takeaway:** Simple linear correlations are weak, which is typical for CTR data. Nonlinear transformations and categorical interactions will likely matter more than raw linear effects.
"""))

    cells.append(md_cell("""
# Section 10: Null Indicator Predictive Power

Missingness itself may predict clicks. We compare click rate when each integer feature was originally missing versus present, then compute lift and percentage-point difference.
"""))

    cells.append(code_cell("""
# Compute all present/missing counts and click sums in a single Spark pass.
# Some indicators may never be 1, so rates are guarded against zero denominators.
null_lift_exprs = []
for null_col in NULL_INDICATOR_COLS:
    null_lift_exprs.extend(
        [
            F.sum(F.when(F.col(null_col) == 0, F.lit(1)).otherwise(F.lit(0))).alias(f"{null_col}_present_count"),
            F.sum(F.when(F.col(null_col) == 0, F.col("label")).otherwise(F.lit(0))).alias(f"{null_col}_present_clicks"),
            F.sum(F.when(F.col(null_col) == 1, F.lit(1)).otherwise(F.lit(0))).alias(f"{null_col}_missing_count"),
            F.sum(F.when(F.col(null_col) == 1, F.col("label")).otherwise(F.lit(0))).alias(f"{null_col}_missing_clicks"),
        ]
    )

null_lift_values = df.agg(*null_lift_exprs).first().asDict()
null_lift_rows = []
for feature, null_col in zip(INTEGER_COLS, NULL_INDICATOR_COLS):
    present_count = int(null_lift_values[f"{null_col}_present_count"])
    present_clicks = int(null_lift_values[f"{null_col}_present_clicks"])
    missing_count = int(null_lift_values[f"{null_col}_missing_count"])
    missing_clicks = int(null_lift_values[f"{null_col}_missing_clicks"])
    present_rate = present_clicks / present_count if present_count else np.nan
    missing_rate = missing_clicks / missing_count if missing_count else np.nan
    lift = missing_rate / present_rate if present_rate and not np.isnan(missing_rate) else np.nan
    null_lift_rows.append(
        {
            "feature": feature,
            "present_count": present_count,
            "missing_count": missing_count,
            "present_click_rate": present_rate,
            "missing_click_rate": missing_rate,
            "lift": lift,
            "difference_pp": (missing_rate - present_rate) * 100 if not np.isnan(missing_rate) else np.nan,
        }
    )

null_lift_pdf = pd.DataFrame(null_lift_rows).sort_values("lift", ascending=False)
print(null_lift_pdf)

high_lift_nulls = null_lift_pdf[null_lift_pdf["lift"] > 2].copy()

plot_pdf = null_lift_pdf.sort_values("feature")
x = np.arange(len(plot_pdf))
width = 0.38
fig, ax = plt.subplots(figsize=(13, 6))
ax.bar(x - width / 2, plot_pdf["present_click_rate"] * 100, width, label="Present", color="#4C78A8")
ax.bar(x + width / 2, plot_pdf["missing_click_rate"] * 100, width, label="Missing", color="#F58518")
ax.set_xticks(x)
ax.set_xticklabels(plot_pdf["feature"], rotation=45)
ax.set_ylabel("Click Rate (%)")
ax.set_title("Click Rate by Integer Missingness Indicator")
ax.legend()
fig.tight_layout()
save_fig(fig, "10_null_indicator_lift")
plt.show()
"""))

    cells.append(md_cell("""
**Takeaway:** Missingness is not just a data quality issue; for some integer features, whether a value was missing changes the observed click rate. These indicators should be retained for modeling.
"""))

    cells.append(md_cell("""
# Section 11: Summary of Key Findings

We collect the main findings from the EDA and write them to `outputs/eda_summary.md` for convenient reuse in the project report.
"""))

    cells.append(code_cell("""
ctr_min_row = day_pdf.loc[day_pdf["ctr"].idxmin()]
ctr_max_row = day_pdf.loc[day_pdf["ctr"].idxmax()]

summary_lines = [
    "# EDA Summary: Criteo CTR Dataset",
    "",
    f"- The cleaned Parquet dataset contains {row_count:,} rows and {column_count} columns.",
    f"- Overall click-through rate is {overall_ctr:.4%}, with a non-click/click imbalance ratio of {imbalance_ratio:.2f}:1.",
    f"- CTR varies across day buckets from {ctr_min_row['ctr']:.4%} on day_bucket={int(ctr_min_row['day_bucket'])} to {ctr_max_row['ctr']:.4%} on day_bucket={int(ctr_max_row['day_bucket'])}, supporting time-aware validation.",
    "- Top 3 integer features by missing rate: " + ", ".join(f"{r.feature} ({r.missing_pct:.1f}%)" for r in top3_integer_missing.itertuples(index=False)) + ".",
    "- Top 3 categorical features by missing rate: " + ", ".join(f"{r.feature} ({r.missing_pct:.1f}%)" for r in top3_categorical_missing.itertuples(index=False)) + ".",
    f"- Highest-cardinality categorical feature is {highest_cardinality_feature} with approximately {highest_cardinality_value:,} unique values.",
    f"- Strongest integer-feature Pearson correlation with label is {strongest_corr_feature} at {strongest_corr_value:.6f}; raw linear effects are weak overall.",
    f"- Null indicators with greater than 2x click-rate lift: {', '.join(high_lift_nulls['feature'].tolist()) if len(high_lift_nulls) else 'none'}.",
    "- Integer features are heavily skewed, so Phase 3 should use log transforms, bucketization, or robust scaling rather than raw values only.",
    "- Categorical features have wide cardinality ranges, so Phase 3 should combine missing buckets, rare-category handling, feature hashing, and possibly frequency encoding.",
    "",
    "## Next Steps for Phase 3",
    "",
    "- Build feature engineering pipelines for integer transformations, missing indicators, and hashed categorical features.",
    "- Use a chronological train/validation split based on day_bucket.",
    "- Evaluate models with log loss, AUC, and calibration rather than accuracy.",
]
summary_text = "\\n".join(summary_lines)
SUMMARY_PATH.write_text(summary_text)
display(Markdown(summary_text))
"""))

    cells.append(md_cell("""
# Section 12: Clean Shutdown

We unpersist the cached Spark DataFrame and stop the Spark session cleanly.
"""))

    cells.append(code_cell("""
df.unpersist()
spark.stop()
notebook_seconds = time.perf_counter() - NOTEBOOK_START
print(f"EDA complete in {notebook_seconds:.2f} seconds.")
print("EDA complete. See outputs/figures/ for saved charts and outputs/eda_summary.md for findings.")
"""))

    nb.cells = cells
    nbf.write(nb, nb_path)
    print(f"Wrote {nb_path}")


if __name__ == "__main__":
    main()
