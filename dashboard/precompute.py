from __future__ import annotations

import json
import logging
import re
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / "dashboard" / "cache"
FIGURE_CACHE_DIR = CACHE_DIR / "figures"
TRAIN_PARQUET_PATH = PROJECT_ROOT / "data" / "processed" / "train_parquet"
XGB_PRED_PATH = PROJECT_ROOT / "outputs" / "models" / "predictions" / "xgb_predictions"
FINAL_EVAL_PATH = PROJECT_ROOT / "outputs" / "final_evaluation.json"
FEATURE_REPORT_PATH = PROJECT_ROOT / "outputs" / "feature_engineering_report.md"

INTEGER_COLS = [f"I{i}" for i in range(1, 14)]
CATEGORICAL_COLS = [f"C{i}" for i in range(1, 27)]
NULL_INDICATOR_COLS = [f"I{i}_was_null" for i in range(1, 14)]
TOP_CATEGORY_COLS = ["C3", "C12", "C21"]
SAMPLE_ROW_COUNT = 1_000
HIST_SAMPLE_ROWS = 120_000
TOP_CATEGORY_SAMPLE_FRACTION = 0.02
SEED = 42


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def create_spark_session() -> SparkSession:
    return (
        SparkSession.builder.appName("CriteoDashboardPrecompute")
        .master("local[*]")
        .config("spark.driver.memory", "8g")
        .config("spark.driver.maxResultSize", "2g")
        .config("spark.sql.shuffle.partitions", "100")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .getOrCreate()
    )


def clean_cache_dirs() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if FIGURE_CACHE_DIR.exists():
        shutil.rmtree(FIGURE_CACHE_DIR)
    FIGURE_CACHE_DIR.mkdir(parents=True, exist_ok=True)


def parse_cardinality_report() -> list[dict[str, int | str]]:
    text = FEATURE_REPORT_PATH.read_text(encoding="utf-8")
    rows = []
    pattern = re.compile(r"^\| (C\d+) \| ([\d,]+) \| ([A-Z_]+) \|$", re.MULTILINE)
    for col, card, strategy in pattern.findall(text):
        rows.append(
            {
                "column": col,
                "approx_cardinality": int(card.replace(",", "")),
                "strategy": strategy,
            }
        )
    return rows


def correction_weight(observed_ctr: float, target_ctr: float) -> float:
    return (target_ctr * (1.0 - observed_ctr)) / (observed_ctr * (1.0 - target_ctr))


def correct_probability(probs: np.ndarray, weight: float) -> np.ndarray:
    probs = np.clip(probs.astype(float), 1e-15, 1.0 - 1e-15)
    return (probs * weight) / (probs * weight + (1.0 - probs))


def save_sample_rows(df) -> None:
    logger.info("Saving %s sample rows", SAMPLE_ROW_COUNT)
    fraction = min(1.0, (SAMPLE_ROW_COUNT * 20) / 45_840_617)
    sample_pdf = (
        df.sample(False, fraction, seed=SEED)
        .limit(SAMPLE_ROW_COUNT)
        .select("label", "day_bucket", *INTEGER_COLS, *CATEGORICAL_COLS)
        .toPandas()
    )
    sample_pdf.to_parquet(CACHE_DIR / "sample_rows.parquet", index=False)


def save_feature_distributions(df) -> None:
    logger.info("Saving integer feature distribution histograms")
    total_rows = 45_840_617
    fraction = min(1.0, HIST_SAMPLE_ROWS / total_rows)
    sample_pdf = df.select(*INTEGER_COLS).sample(False, fraction, seed=SEED).limit(
        HIST_SAMPLE_ROWS
    ).toPandas()
    distributions = {}
    for col in INTEGER_COLS:
        values = sample_pdf[col].dropna().to_numpy(dtype=float)
        hist, edges = np.histogram(values, bins=50)
        distributions[col] = {
            "counts": hist.astype(int).tolist(),
            "bin_edges": edges.astype(float).tolist(),
            "sample_size": int(len(values)),
        }
    (CACHE_DIR / "feature_distributions.json").write_text(
        json.dumps(distributions, indent=2), encoding="utf-8"
    )


def save_ctr_by_day(df) -> None:
    logger.info("Saving CTR by day")
    pdf = (
        df.groupBy("day_bucket")
        .agg(F.count("*").alias("impressions"), F.avg("label").alias("ctr"))
        .orderBy("day_bucket")
        .toPandas()
    )
    (CACHE_DIR / "ctr_by_day.json").write_text(
        pdf.to_json(orient="records", indent=2), encoding="utf-8"
    )


def save_missing_rates(df) -> None:
    logger.info("Saving missing-rate summaries")
    total_rows = 45_840_617
    expressions = []
    for col in NULL_INDICATOR_COLS:
        expressions.append(F.sum(F.col(col)).alias(col))
    for col in CATEGORICAL_COLS:
        expressions.append(
            F.sum(F.when(F.col(col) == "__MISSING__", F.lit(1)).otherwise(F.lit(0))).alias(col)
        )
    row = df.agg(*expressions).first()
    if row is None:
        raise RuntimeError("Missing-rate aggregation returned no rows.")
    output = {
        "integer": [
            {
                "column": f"I{i}",
                "missing_rate": float(row[f"I{i}_was_null"]) / total_rows,
            }
            for i in range(1, 14)
        ],
        "categorical": [
            {"column": col, "missing_rate": float(row[col]) / total_rows}
            for col in CATEGORICAL_COLS
        ],
    }
    (CACHE_DIR / "missing_rates.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )


def save_top_categories(df) -> None:
    logger.info("Saving approximate top categories for %s", ", ".join(TOP_CATEGORY_COLS))
    sample_df = df.sample(False, TOP_CATEGORY_SAMPLE_FRACTION, seed=SEED).select(
        "label", *TOP_CATEGORY_COLS
    )
    output = {}
    for col in TOP_CATEGORY_COLS:
        pdf = (
            sample_df.groupBy(col)
            .agg(F.count("*").alias("count"), F.avg("label").alias("click_rate"))
            .orderBy(F.desc("count"))
            .limit(20)
            .toPandas()
        )
        output[col] = pdf.rename(columns={col: "category"}).to_dict(orient="records")
    (CACHE_DIR / "top_categories.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )


def save_cardinality_table() -> None:
    logger.info("Saving cardinality table")
    rows = parse_cardinality_report()
    (CACHE_DIR / "cardinality_table.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )


def save_demo_predictions(spark: SparkSession) -> None:
    logger.info("Saving precomputed live-demo prediction rows")
    eval_json = json.loads(FINAL_EVAL_PATH.read_text(encoding="utf-8"))
    observed_ctr = float(eval_json["dataset_ctr"])
    w_5pct = correction_weight(observed_ctr, 0.05)

    xgb_pdf = (
        spark.read.parquet(str(XGB_PRED_PATH))
        .orderBy(F.rand(seed=SEED))
        .limit(SAMPLE_ROW_COUNT)
        .toPandas()
    )
    calibrator = joblib.load(PROJECT_ROOT / "outputs" / "models" / "calibrators" / "xgb_isotonic.joblib")
    raw = xgb_pdf["xgb_prob"].to_numpy(dtype=float)
    calibrated = calibrator.predict(raw)
    production = correct_probability(calibrated, w_5pct)

    demo = pd.DataFrame(
        {
            "label": xgb_pdf["label"].astype(int),
            "day_bucket": xgb_pdf["day_bucket"].astype(int),
            "raw_probability": raw,
            "calibrated_probability": calibrated,
            "production_adjusted_probability": production,
        }
    )
    demo.to_parquet(CACHE_DIR / "demo_predictions.parquet", index=False)


def copy_static_outputs() -> None:
    logger.info("Copying figures and final evaluation JSON")
    for src in (PROJECT_ROOT / "outputs" / "figures").glob("*.png"):
        shutil.copy2(src, FIGURE_CACHE_DIR / src.name)
    shutil.copy2(FINAL_EVAL_PATH, CACHE_DIR / "final_evaluation.json")


def main() -> None:
    clean_cache_dirs()
    save_cardinality_table()
    copy_static_outputs()

    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")
    try:
        logger.info("Loading cleaned training Parquet from %s", TRAIN_PARQUET_PATH)
        df = spark.read.parquet(str(TRAIN_PARQUET_PATH))
        save_sample_rows(df)
        save_feature_distributions(df)
        save_ctr_by_day(df)
        save_missing_rates(df)
        save_top_categories(df)
        save_demo_predictions(spark)
    finally:
        logger.info("Stopping Spark session")
        spark.stop()

    logger.info("Dashboard precompute complete. Cache written to %s", CACHE_DIR)


if __name__ == "__main__":
    main()
