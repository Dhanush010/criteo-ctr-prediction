import json
import logging
from pathlib import Path
from time import perf_counter

from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from sklearn.metrics import log_loss, roc_auc_score
from xgboost.spark import SparkXGBClassifier


INPUT_PATH = Path("data/processed/train_features")
MODEL_PATH = Path("outputs/models/xgb_model.json")
SPARK_MODEL_PATH = Path("outputs/models/xgb_spark_model")
METRICS_PATH = Path("outputs/models/xgb_metrics.json")
LR_METRICS_PATH = Path("outputs/models/lr_metrics.json")
PREDICTIONS_PATH = Path("outputs/models/predictions/xgb_predictions")
TRAINING_REPORT_PATH = Path("outputs/training_report.md")

TRAIN_SAMPLE_SIZE = 1_000_000
VAL_SAMPLE_SIZE = 200_000
TEST_SAMPLE_SIZE = 200_000
NUM_XGB_WORKERS = 2
NUM_BOOST_ROUND = 120
TRAIN_DAYS = [1, 2, 3, 4, 5]
VAL_DAY = 6
TEST_DAY = 7
SEED = 42
EPS = 1e-15


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def create_spark_session() -> SparkSession:
    return (
        SparkSession.builder.appName("CriteoXGBoost")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.driver.maxResultSize", "2g")
        .config("spark.sql.shuffle.partitions", "100")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.memory.fraction", "0.7")
        .config("spark.sql.inMemoryColumnarStorage.batchSize", "5000")
        .getOrCreate()
    )


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def stratified_sample(df: DataFrame, target_size: int, label_col: str = "label") -> DataFrame:
    total_rows = df.count()
    if total_rows == 0:
        raise ValueError("Cannot sample from an empty DataFrame.")

    fraction = min(1.0, target_size / total_rows)
    fractions = {0: fraction, 1: fraction}
    logger.info(
        "Sampling target=%s from total=%s with per-class fraction %.6f",
        f"{target_size:,}",
        f"{total_rows:,}",
        fraction,
    )
    return df.sampleBy(label_col, fractions=fractions, seed=SEED)


def add_xgb_probability(df: DataFrame) -> DataFrame:
    return df.withColumn("xgb_prob", vector_to_array(F.col("probability"))[1].cast("double"))


def compute_spark_metrics(predictions: DataFrame, split_name: str) -> dict[str, float]:
    evaluator = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC",
    )
    auc = float(evaluator.evaluate(predictions))
    clipped = predictions.withColumn(
        "p",
        F.least(F.lit(1.0 - EPS), F.greatest(F.lit(EPS), F.col("xgb_prob"))),
    )
    row = clipped.agg(
        F.avg(
            -(
                F.col("label") * F.log(F.col("p"))
                + (F.lit(1.0) - F.col("label")) * F.log(F.lit(1.0) - F.col("p"))
            )
        ).alias("logloss"),
        F.avg("xgb_prob").alias("avg_pred_prob"),
        F.avg(F.col("label").cast("double")).alias("actual_ctr"),
    ).first()

    if row is None:
        raise RuntimeError(f"No metrics returned for {split_name}.")

    return {
        f"{split_name}_auc": auc,
        f"{split_name}_logloss": float(row["logloss"]),
        f"avg_pred_prob_{split_name}": float(row["avg_pred_prob"]),
        f"actual_ctr_{split_name}": float(row["actual_ctr"]),
    }


def compute_sklearn_check(predictions: DataFrame, sample_size: int = 200_000) -> dict[str, float]:
    sample_pdf = (
        predictions.select("label", "xgb_prob")
        .sample(False, min(1.0, sample_size / max(predictions.count(), 1)), seed=SEED)
        .toPandas()
    )
    if sample_pdf.empty:
        return {}
    return {
        "sklearn_auc_check": float(roc_auc_score(sample_pdf["label"], sample_pdf["xgb_prob"])),
        "sklearn_logloss_check": float(log_loss(sample_pdf["label"], sample_pdf["xgb_prob"])),
        "sklearn_check_rows": float(len(sample_pdf)),
    }


def print_report(metrics: dict[str, float]) -> None:
    print("\n" + "=" * 76)
    print("Criteo XGBoost Training Benchmark")
    print("=" * 76)
    print(f"{'Train sample rows':<36} {int(metrics['train_sample_size']):>24,}")
    print(f"{'Validation sample rows':<36} {int(metrics['val_sample_size']):>24,}")
    print(f"{'Test sample rows':<36} {int(metrics['test_sample_size']):>24,}")
    print(f"{'Training rounds requested':<36} {int(metrics['num_boost_round']):>24,}")
    print(f"{'Best iteration':<36} {int(metrics.get('best_iteration', -1)):>24,}")
    print(f"{'Training time':<36} {metrics['training_time_seconds']:>21.2f} s")
    print(f"{'Validation AUC':<36} {metrics['val_auc']:>24.6f}")
    print(f"{'Validation log loss':<36} {metrics['val_logloss']:>24.6f}")
    print(f"{'Test AUC':<36} {metrics['test_auc']:>24.6f}")
    print(f"{'Test log loss':<36} {metrics['test_logloss']:>24.6f}")
    print(f"{'Avg pred prob val':<36} {metrics['avg_pred_prob_val']:>24.6f}")
    print(f"{'Actual CTR val':<36} {metrics['actual_ctr_val']:>24.6f}")
    print(f"{'Avg pred prob test':<36} {metrics['avg_pred_prob_test']:>24.6f}")
    print(f"{'Actual CTR test':<36} {metrics['actual_ctr_test']:>24.6f}")
    print("=" * 76 + "\n")


def load_json(path: Path) -> dict[str, float] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_training_report(xgb_metrics: dict[str, float]) -> None:
    lr_metrics = load_json(LR_METRICS_PATH)
    TRAINING_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Phase 4 Training Report",
        "",
        "## Dataset",
        "",
        "- Feature input: `data/processed/train_features/`",
        "- Feature vector dimension: 278,589",
        "- Time split: train days 1-5, validation day 6, test day 7",
        "",
        "## Metrics",
        "",
        "| Model | Train Rows | Val AUC | Val Log Loss | Test AUC | Test Log Loss | Avg Pred Val | Actual CTR Val |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    if lr_metrics is not None:
        lines.append(
            "| Spark Logistic Regression | "
            f"{int(lr_metrics['train_size']):,} | "
            f"{lr_metrics['val_auc']:.6f} | "
            f"{lr_metrics['val_logloss']:.6f} | "
            f"{lr_metrics['test_auc']:.6f} | "
            f"{lr_metrics['test_logloss']:.6f} | "
            f"{lr_metrics['avg_pred_prob_val']:.6f} | "
            f"{lr_metrics['actual_ctr_val']:.6f} |"
        )

    lines.append(
        "| Spark XGBoost sampled | "
        f"{int(xgb_metrics['train_sample_size']):,} | "
        f"{xgb_metrics['val_auc']:.6f} | "
        f"{xgb_metrics['val_logloss']:.6f} | "
        f"{xgb_metrics['test_auc']:.6f} | "
        f"{xgb_metrics['test_logloss']:.6f} | "
        f"{xgb_metrics['avg_pred_prob_val']:.6f} | "
        f"{xgb_metrics['actual_ctr_val']:.6f} |"
    )

    lines.extend(
        [
            "",
            "## Training Times",
            "",
        ]
    )
    if lr_metrics is not None:
        lines.append(
            f"- Spark Logistic Regression: {lr_metrics['training_time_seconds']:.2f} seconds"
        )
    lines.append(f"- Spark XGBoost sampled: {xgb_metrics['training_time_seconds']:.2f} seconds")

    lines.extend(
        [
            "",
            "## Observations",
            "",
            "- Logistic Regression trains on the full chronological training split and is the distributed baseline.",
            "- XGBoost trains on stratified samples because the 278,589-dimensional sparse feature vector is too large for single-node full-data boosting.",
            "- Average predicted probabilities should be interpreted against the sampled Kaggle CTR, not real production CTR.",
            "- Phase 5 should calibrate probabilities and explicitly address Criteo's positive/negative subsampling bias.",
        ]
    )

    TRAINING_REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    try:
        if not INPUT_PATH.exists():
            raise FileNotFoundError(f"Feature dataset not found: {INPUT_PATH}")

        logger.info("Loading feature dataset from %s", INPUT_PATH)
        raw_df = spark.read.parquet(str(INPUT_PATH)).select("label", "day_bucket", "features")
        df = raw_df

        train_base = df.filter(F.col("day_bucket").isin(TRAIN_DAYS)).select(
            "label", "features"
        )
        val_base = df.filter(F.col("day_bucket") == VAL_DAY).select(
            "label", "day_bucket", "features"
        )
        test_base = df.filter(F.col("day_bucket") == TEST_DAY).select(
            "label", "day_bucket", "features"
        )

        train_sample = stratified_sample(train_base, TRAIN_SAMPLE_SIZE)
        val_sample = stratified_sample(val_base, VAL_SAMPLE_SIZE)
        test_sample = stratified_sample(test_base, TEST_SAMPLE_SIZE)

        train_sample_size = train_sample.count()
        val_sample_size = val_sample.count()
        test_sample_size = test_sample.count()
        logger.info(
            "Sample counts: train=%s val=%s test=%s",
            f"{train_sample_size:,}",
            f"{val_sample_size:,}",
            f"{test_sample_size:,}",
        )

        # Spark XGBoost's validation-indicator path can be fragile with sparse
        # vectors on local runs, so we train fixed rounds and evaluate validation
        # and test splits explicitly after fitting.
        training_df = (
            train_sample.select("label", "features")
            .repartition(NUM_XGB_WORKERS * 4, F.rand(seed=SEED))
        )

        xgb = SparkXGBClassifier(
            features_col="features",
            label_col="label",
            prediction_col="prediction",
            probability_col="probability",
            raw_prediction_col="rawPrediction",
            num_workers=NUM_XGB_WORKERS,
            eval_metric=["logloss", "auc"],
            learning_rate=0.1,
            max_depth=8,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.5,
            tree_method="hist",
            n_estimators=NUM_BOOST_ROUND,
            missing=0.0,
            verbosity=1,
            enable_sparse_data_optim=True,
            force_repartition=True,
            repartition_random_shuffle=True,
        )

        logger.info("Training Spark XGBoost on sampled data")
        fit_start = perf_counter()
        model = xgb.fit(training_df)
        training_time = perf_counter() - fit_start
        logger.info("Spark XGBoost fit completed in %.2f seconds", training_time)

        booster = model.get_booster()
        best_iteration = getattr(booster, "best_iteration", None)
        if best_iteration is None:
            best_iteration = NUM_BOOST_ROUND - 1

        logger.info("Generating XGBoost validation and test predictions")
        val_pred = add_xgb_probability(model.transform(val_sample))
        test_pred = add_xgb_probability(model.transform(test_sample))

        logger.info("Computing XGBoost metrics")
        metrics: dict[str, float] = {
            "train_sample_size": float(train_sample_size),
            "val_sample_size": float(val_sample_size),
            "test_sample_size": float(test_sample_size),
            "training_time_seconds": training_time,
            "num_boost_round": float(NUM_BOOST_ROUND),
            "best_iteration": float(best_iteration),
        }
        metrics.update(compute_spark_metrics(val_pred, "val"))
        metrics.update(compute_spark_metrics(test_pred, "test"))

        logger.info("Saving XGBoost model artifacts")
        ensure_parent(MODEL_PATH)
        booster.save_model(str(MODEL_PATH))
        model.write().overwrite().save(str(SPARK_MODEL_PATH))
        METRICS_PATH.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")

        logger.info("Saving XGBoost sampled predictions to %s", PREDICTIONS_PATH)
        xgb_predictions = (
            val_pred.select("label", "day_bucket", "xgb_prob")
            .unionByName(test_pred.select("label", "day_bucket", "xgb_prob"))
        )
        (
            xgb_predictions.repartition(2, "day_bucket")
            .write.mode("overwrite")
            .option("compression", "snappy")
            .partitionBy("day_bucket")
            .parquet(str(PREDICTIONS_PATH))
        )

        write_training_report(metrics)
        print_report(metrics)

    finally:
        logger.info("Stopping Spark session")
        spark.stop()


if __name__ == "__main__":
    main()
