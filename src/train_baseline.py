import json
import logging
from pathlib import Path
from time import perf_counter

from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


INPUT_PATH = Path("data/processed/train_features")
MODEL_PATH = Path("outputs/models/lr_model")
METRICS_PATH = Path("outputs/models/lr_metrics.json")
PREDICTIONS_PATH = Path("outputs/models/predictions/lr_predictions")

TRAIN_DAYS = [1, 2, 3, 4, 5]
VAL_DAY = 6
TEST_DAY = 7
EPS = 1e-15
LR_MAX_BLOCK_SIZE_MB = 16.0
TRAIN_REPARTITIONS = 512


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def create_spark_session() -> SparkSession:
    return (
        SparkSession.builder.appName("CriteoLogisticRegression")
        # LR materializes sparse InstanceBlocks internally. local[2] keeps
        # concurrent block construction within the 8 GB driver heap on this Mac.
        .master("local[2]")
        .config("spark.driver.memory", "8g")
        .config("spark.driver.maxResultSize", "2g")
        .config("spark.sql.shuffle.partitions", str(TRAIN_REPARTITIONS))
        .config("spark.default.parallelism", str(TRAIN_REPARTITIONS))
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.memory.fraction", "0.7")
        .config("spark.sql.inMemoryColumnarStorage.batchSize", "5000")
        .getOrCreate()
    )


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def add_lr_probability(df: DataFrame) -> DataFrame:
    return df.withColumn("lr_prob", vector_to_array(F.col("probability"))[1].cast("double"))


def compute_metrics(predictions: DataFrame, split_name: str) -> dict[str, float]:
    evaluator = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC",
    )
    auc = float(evaluator.evaluate(predictions))

    clipped = predictions.withColumn(
        "p",
        F.least(F.lit(1.0 - EPS), F.greatest(F.lit(EPS), F.col("lr_prob"))),
    )
    row = clipped.agg(
        F.avg(
            -(
                F.col("label") * F.log(F.col("p"))
                + (F.lit(1.0) - F.col("label")) * F.log(F.lit(1.0) - F.col("p"))
            )
        ).alias("logloss"),
        F.avg("lr_prob").alias("avg_pred_prob"),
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


def print_report(metrics: dict[str, float]) -> None:
    print("\n" + "=" * 76)
    print("Criteo Logistic Regression Training Benchmark")
    print("=" * 76)
    print(f"{'Train rows':<36} {int(metrics['train_size']):>24,}")
    print(f"{'Validation rows':<36} {int(metrics['val_size']):>24,}")
    print(f"{'Test rows':<36} {int(metrics['test_size']):>24,}")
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


def main() -> None:
    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    try:
        if not INPUT_PATH.exists():
            raise FileNotFoundError(f"Feature dataset not found: {INPUT_PATH}")

        logger.info("Loading feature dataset from %s", INPUT_PATH)
        raw_df = spark.read.parquet(str(INPUT_PATH)).select("label", "day_bucket", "features")

        train_size = raw_df.filter(F.col("day_bucket").isin(TRAIN_DAYS)).count()
        val_size = raw_df.filter(F.col("day_bucket") == VAL_DAY).count()
        test_size = raw_df.filter(F.col("day_bucket") == TEST_DAY).count()
        logger.info(
            "Split counts: train=%s val=%s test=%s",
            f"{train_size:,}",
            f"{val_size:,}",
            f"{test_size:,}",
        )

        df = raw_df
        train_df = (
            df.filter(F.col("day_bucket").isin(TRAIN_DAYS))
            .select("label", "features")
            # The feature Parquet has only a few dozen files. Repartitioning
            # keeps LR's sparse InstanceBlocks small enough for an 8 GB heap.
            .repartition(TRAIN_REPARTITIONS)
        )
        val_df = (
            df.filter(F.col("day_bucket") == VAL_DAY)
            .select("label", "day_bucket", "features")
        )
        test_df = (
            df.filter(F.col("day_bucket") == TEST_DAY)
            .select("label", "day_bucket", "features")
        )

        lr = LogisticRegression(
            featuresCol="features",
            labelCol="label",
            regParam=0.01,
            elasticNetParam=0.0,
            maxIter=20,
            standardization=False,
            tol=1e-4,
            maxBlockSizeInMB=LR_MAX_BLOCK_SIZE_MB,
        )

        logger.info("Training LogisticRegression on full training split")
        fit_start = perf_counter()
        model = lr.fit(train_df)
        training_time = perf_counter() - fit_start
        logger.info("LogisticRegression fit completed in %.2f seconds", training_time)

        logger.info("Generating validation and test predictions")
        val_pred = add_lr_probability(model.transform(val_df))
        test_pred = add_lr_probability(model.transform(test_df))

        logger.info("Computing metrics")
        metrics: dict[str, float] = {
            "train_size": float(train_size),
            "val_size": float(val_size),
            "test_size": float(test_size),
            "training_time_seconds": training_time,
        }
        metrics.update(compute_metrics(val_pred, "val"))
        metrics.update(compute_metrics(test_pred, "test"))

        logger.info("Saving LogisticRegression model to %s", MODEL_PATH)
        model.write().overwrite().save(str(MODEL_PATH))

        ensure_parent(METRICS_PATH)
        METRICS_PATH.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")

        logger.info("Saving LR validation/test predictions to %s", PREDICTIONS_PATH)
        lr_predictions = (
            val_pred.select("label", "day_bucket", "lr_prob")
            .unionByName(test_pred.select("label", "day_bucket", "lr_prob"))
        )
        (
            lr_predictions.repartition(2, "day_bucket")
            .write.mode("overwrite")
            .option("compression", "snappy")
            .partitionBy("day_bucket")
            .parquet(str(PREDICTIONS_PATH))
        )

        print_report(metrics)

    finally:
        logger.info("Stopping Spark session")
        spark.stop()


if __name__ == "__main__":
    main()
