import logging
import os
import shutil
from pathlib import Path
from time import perf_counter

from pyspark import StorageLevel
from pyspark.ml.feature import FeatureHasher, QuantileDiscretizer, StringIndexer, VectorAssembler
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType


INPUT_PATH = Path("data/processed/train_parquet")
OUTPUT_PATH = Path("data/processed/train_features")
REPORT_PATH = Path("outputs/feature_engineering_report.md")
CHECKPOINT_PATH = Path("data/processed/checkpoints/features")
TEMP_RARE_PATH = Path("data/processed/_tmp_feature_rare_bucketed")

INTEGER_COLS = [f"I{i}" for i in range(1, 14)]
CATEGORICAL_COLS = [f"C{i}" for i in range(1, 27)]
NULL_INDICATOR_COLS = [f"I{i}_was_null" for i in range(1, 14)]

HASH_DIM_HIGH = 2**18
HASH_DIM_MED = 2**14
HIGH_CARD_THRESHOLD = 100_000
MED_CARD_THRESHOLD = 1_000
LOW_CARD_THRESHOLD = 100
RARE_CATEGORY_MIN_COUNT = 100
NUM_BUCKETS_INT = 10

EXPECTED_ROW_COUNT = 45_840_617


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def create_spark_session() -> SparkSession:
    return (
        SparkSession.builder.appName("CriteoFeatureEngineering")
        .master("local[*]")
        .config("spark.driver.memory", "8g")
        .config("spark.driver.maxResultSize", "2g")
        .config("spark.sql.shuffle.partitions", "100")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.memory.fraction", "0.7")
        .config("spark.sql.inMemoryColumnarStorage.batchSize", "5000")
        .getOrCreate()
    )


def directory_size(path: Path, suffix: str | None = None) -> int:
    total_size = 0
    if not path.exists():
        return total_size
    for root, _, files in os.walk(path):
        for file_name in files:
            if suffix is None or file_name.endswith(suffix):
                total_size += (Path(root) / file_name).stat().st_size
    return total_size


def format_bytes(size_bytes: int) -> str:
    size = float(size_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1024 or unit == "TB":
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size_bytes} B"


def compute_cardinality_map(df: DataFrame) -> dict[str, int]:
    expressions = [
        F.approx_count_distinct(F.col(col_name), rsd=0.05).alias(col_name)
        for col_name in CATEGORICAL_COLS
    ]
    row = df.agg(*expressions).first()
    if row is None:
        raise RuntimeError("Cardinality aggregation returned no rows.")
    return {col_name: int(row[col_name]) for col_name in CATEGORICAL_COLS}


def categorize_columns(cardinality_map: dict[str, int]) -> dict[str, list[str]]:
    high_cols = [
        col_name
        for col_name, cardinality in cardinality_map.items()
        if cardinality >= HIGH_CARD_THRESHOLD
    ]
    med_cols = [
        col_name
        for col_name, cardinality in cardinality_map.items()
        if MED_CARD_THRESHOLD <= cardinality < HIGH_CARD_THRESHOLD
    ]
    low_cols = [
        col_name
        for col_name, cardinality in cardinality_map.items()
        if cardinality < MED_CARD_THRESHOLD
    ]
    return {"HIGH_CARD": high_cols, "MED_CARD": med_cols, "LOW_CARD": low_cols}


def print_cardinality_table(cardinality_map: dict[str, int]) -> None:
    print("\nCategorical Cardinality")
    print("-" * 40)
    print(f"{'Column':<8} {'Approx Distinct':>18}")
    print("-" * 40)
    for col_name, cardinality in sorted(
        cardinality_map.items(), key=lambda item: item[1], reverse=True
    ):
        print(f"{col_name:<8} {cardinality:>18,}")
    print("-" * 40 + "\n")


def rare_bucket_columns(
    df: DataFrame,
    columns_to_bucket: list[str],
) -> tuple[DataFrame, dict[str, int]]:
    rare_summary: dict[str, int] = {}
    base_df = df
    transformed_df = df

    for col_name in columns_to_bucket:
        logger.info("Rare-bucketing %s", col_name)
        counts_df = base_df.groupBy(col_name).count().persist(StorageLevel.MEMORY_AND_DISK)

        rare_count = counts_df.filter(F.col("count") < RARE_CATEGORY_MIN_COUNT).count()
        rare_summary[col_name] = int(rare_count)

        keep_col = f"{col_name}_keep_value"
        keep_values_df = (
            counts_df.filter(F.col("count") >= RARE_CATEGORY_MIN_COUNT)
            .select(F.col(col_name).alias(keep_col))
            .localCheckpoint(eager=True)
        )

        # Joining against kept values avoids collecting large medium-cardinality rare lists
        # into the Python driver while producing the same "__RARE__" bucket.
        transformed_df = (
            transformed_df.join(
                F.broadcast(keep_values_df),
                transformed_df[col_name] == F.col(keep_col),
                "left",
            )
            .withColumn(
                col_name,
                F.when(F.col(keep_col).isNull(), F.lit("__RARE__")).otherwise(F.col(col_name)),
            )
            .drop(keep_col)
        )

        counts_df.unpersist()

    return transformed_df, rare_summary


def add_integer_transformations(df: DataFrame) -> DataFrame:
    transformed_df = df

    for col_name in INTEGER_COLS:
        log_col = f"{col_name}_log"
        bucket_input_col = f"{col_name}_bucket_input"
        bucket_col = f"{col_name}_bucket"
        null_col = f"{col_name}_was_null"

        transformed_df = transformed_df.withColumn(
            log_col,
            F.log1p(F.greatest(F.lit(0), F.col(col_name))).cast(DoubleType()),
        ).withColumn(
            bucket_input_col,
            F.when(F.col(null_col) == 1, F.lit(None).cast(DoubleType())).otherwise(F.col(log_col)),
        )

        discretizer = QuantileDiscretizer(
            numBuckets=NUM_BUCKETS_INT,
            inputCol=bucket_input_col,
            outputCol=bucket_col,
            handleInvalid="keep",
            relativeError=0.01,
        )
        model = discretizer.fit(transformed_df.filter(F.col(null_col) == 0))
        transformed_df = (
            model.transform(transformed_df)
            .withColumn(
                bucket_col,
                F.when(
                    F.col(bucket_col).isNull() | F.isnan(F.col(bucket_col)),
                    F.lit(NUM_BUCKETS_INT),
                )
                .otherwise(F.col(bucket_col))
                .cast(IntegerType()),
            )
            .drop(bucket_input_col)
        )

    return transformed_df


def add_frequency_encoding(df: DataFrame, low_card_cols: list[str], total_rows: int) -> DataFrame:
    transformed_df = df

    for col_name in low_card_cols:
        logger.info("Frequency-encoding %s", col_name)
        freq_col = f"{col_name}_freq"
        lookup_df = (
            transformed_df.groupBy(col_name)
            .count()
            .withColumn(freq_col, (F.col("count") / F.lit(total_rows)).cast(DoubleType()))
            .select(F.col(col_name).alias(f"{col_name}_freq_key"), freq_col)
        )

        transformed_df = (
            transformed_df.join(
                F.broadcast(lookup_df),
                transformed_df[col_name] == F.col(f"{col_name}_freq_key"),
                "left",
            )
            .drop(f"{col_name}_freq_key")
            .fillna({freq_col: 0.0})
        )

    return transformed_df


def add_string_indexes(df: DataFrame, low_card_cols: list[str]) -> DataFrame:
    if not low_card_cols:
        return df

    index_cols = [f"{col_name}_idx" for col_name in low_card_cols]
    indexer = StringIndexer(
        inputCols=low_card_cols,
        outputCols=index_cols,
        handleInvalid="keep",
        stringOrderType="frequencyDesc",
    )
    indexed_df = indexer.fit(df).transform(df)
    for index_col in index_cols:
        indexed_df = indexed_df.withColumn(index_col, F.col(index_col).cast(IntegerType()))
    return indexed_df


def add_feature_hashes(
    df: DataFrame,
    med_card_cols: list[str],
    high_card_cols: list[str],
) -> DataFrame:
    transformed_df = df

    if med_card_cols:
        med_hasher = FeatureHasher(
            inputCols=med_card_cols,
            outputCol="cat_hash_med",
            numFeatures=HASH_DIM_MED,
        )
        transformed_df = med_hasher.transform(transformed_df)
    else:
        transformed_df = transformed_df.withColumn("cat_hash_med", F.array().cast("array<double>"))

    if high_card_cols:
        high_hasher = FeatureHasher(
            inputCols=high_card_cols,
            outputCol="cat_hash_high",
            numFeatures=HASH_DIM_HIGH,
        )
        transformed_df = high_hasher.transform(transformed_df)
    else:
        transformed_df = transformed_df.withColumn("cat_hash_high", F.array().cast("array<double>"))

    return transformed_df


def assemble_features(df: DataFrame, low_card_cols: list[str]) -> DataFrame:
    log_cols = [f"{col_name}_log" for col_name in INTEGER_COLS]
    bucket_cols = [f"{col_name}_bucket" for col_name in INTEGER_COLS]
    low_idx_cols = [f"{col_name}_idx" for col_name in low_card_cols]
    low_freq_cols = [f"{col_name}_freq" for col_name in low_card_cols]
    feature_inputs = (
        log_cols
        + bucket_cols
        + NULL_INDICATOR_COLS
        + low_idx_cols
        + low_freq_cols
        + ["cat_hash_med", "cat_hash_high"]
    )

    assembler = VectorAssembler(
        inputCols=feature_inputs,
        outputCol="features",
        handleInvalid="keep",
    )
    return assembler.transform(df).select("label", "day_bucket", "features")


def get_feature_dimension(df: DataFrame) -> int:
    first_row = df.select("features").first()
    if first_row is None:
        raise RuntimeError("Feature output is empty.")
    return int(first_row["features"].size)


def write_report(
    cardinality_map: dict[str, int],
    categories: dict[str, list[str]],
    rare_summary: dict[str, int],
    feature_dimension: int,
    output_rows: int,
    output_size: int,
    total_seconds: float,
) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    strategy_by_col: dict[str, str] = {}
    for strategy, cols in categories.items():
        for col_name in cols:
            strategy_by_col[col_name] = strategy

    low_card_cols = categories["LOW_CARD"]
    med_card_cols = categories["MED_CARD"]
    high_card_cols = categories["HIGH_CARD"]
    numeric_dims = 13 + 13 + 13
    low_dims = len(low_card_cols) * 2
    med_dims = HASH_DIM_MED if med_card_cols else 0
    high_dims = HASH_DIM_HIGH if high_card_cols else 0

    lines = [
        "# Feature Engineering Report",
        "",
        "## Overview",
        "",
        f"- Input source: `{INPUT_PATH}`",
        f"- Output path: `{OUTPUT_PATH}`",
        f"- Output rows: {output_rows:,}",
        f"- Output size: {format_bytes(output_size)}",
        f"- Total runtime: {total_seconds:.2f} seconds",
        f"- Final feature vector dimension: {feature_dimension:,}",
        "",
        "## Cardinality Categorization",
        "",
        "| Column | Approx Cardinality | Strategy |",
        "|---|---:|---|",
    ]

    for col_name, cardinality in sorted(
        cardinality_map.items(), key=lambda item: item[1], reverse=True
    ):
        lines.append(f"| {col_name} | {cardinality:,} | {strategy_by_col[col_name]} |")

    lines.extend(
        [
            "",
            "## Feature Vector Breakdown",
            "",
            f"- Integer log features: 13",
            f"- Integer quantile bucket features: 13",
            f"- Integer missing-indicator features: 13",
            f"- Low-cardinality categorical index features: {len(low_card_cols)}",
            f"- Low-cardinality categorical frequency features: {len(low_card_cols)}",
            f"- Medium-cardinality hash vector: {med_dims:,} dimensions",
            f"- High-cardinality hash vector: {high_dims:,} dimensions",
            f"- Total dimensions: {numeric_dims + low_dims + med_dims + high_dims:,}",
            "",
            "## Rare Bucket Summary",
            "",
            "| Column | Rare Distinct Values Collapsed |",
            "|---|---:|",
        ]
    )

    for col_name, rare_count in sorted(rare_summary.items()):
        lines.append(f"| {col_name} | {rare_count:,} |")

    lines.extend(
        [
            "",
            "## Design Decisions",
            "",
            "- Integer features are heavily skewed, so the pipeline keeps the original imputed values but adds log-clipped versions and quantile buckets.",
            "- Integer missing indicators are retained because Phase 2 showed missingness carries measurable signal even when no indicator exceeded 2x lift by itself.",
            "- Low-cardinality categorical columns are rare-bucketed, frequency encoded, and string-indexed so models can use compact dense signals.",
            "- Medium- and high-cardinality categorical columns are hashed to bounded sparse vectors to avoid driver-heavy one-hot encoding.",
            "- The `day_bucket` column is preserved so Phase 4 can use chronological train, validation, and test splits.",
            "- The 25.6% click rate reflects Criteo's released, subsampled dataset; probability calibration should correct this in a later phase.",
        ]
    )

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def print_benchmark_report(
    input_rows: int,
    output_rows: int,
    feature_dimension: int,
    categories: dict[str, list[str]],
    input_size: int,
    output_size: int,
    total_seconds: float,
) -> None:
    size_ratio = input_size / output_size if output_size else 0.0
    print("\n" + "=" * 76)
    print("Criteo Feature Engineering Benchmark")
    print("=" * 76)
    print(f"{'Input rows':<36} {input_rows:>24,}")
    print(f"{'Output rows':<36} {output_rows:>24,}")
    print(f"{'Feature vector dimension':<36} {feature_dimension:>24,}")
    print(f"{'HIGH_CARD columns':<36} {len(categories['HIGH_CARD']):>24,}")
    print(f"{'MED_CARD columns':<36} {len(categories['MED_CARD']):>24,}")
    print(f"{'LOW_CARD columns':<36} {len(categories['LOW_CARD']):>24,}")
    print(f"{'Input Parquet size':<36} {format_bytes(input_size):>24}")
    print(f"{'Feature Parquet size':<36} {format_bytes(output_size):>24}")
    print(f"{'Size ratio input/output':<36} {size_ratio:>23.2f}x")
    print(f"{'Total wall-clock time':<36} {total_seconds:>21.2f} s")
    print("=" * 76 + "\n")


def print_column_groups(categories: dict[str, list[str]]) -> None:
    print("Cardinality strategy groups:")
    for strategy in ["HIGH_CARD", "MED_CARD", "LOW_CARD"]:
        cols = categories[strategy]
        print(f"- {strategy} ({len(cols)}): {', '.join(cols) if cols else 'none'}")
    print()


def main() -> None:
    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")
    spark.sparkContext.setCheckpointDir(str(CHECKPOINT_PATH))

    cached_df: DataFrame | None = None
    rare_df: DataFrame | None = None
    feature_df: DataFrame | None = None

    try:
        if not INPUT_PATH.exists():
            raise FileNotFoundError(f"Cleaned Parquet input not found: {INPUT_PATH}")

        total_start = perf_counter()
        input_size = directory_size(INPUT_PATH, ".parquet")

        logger.info("Loading cleaned Parquet from %s", INPUT_PATH)
        df = spark.read.parquet(str(INPUT_PATH))
        df.printSchema()

        cached_df = df.repartition(100).persist(StorageLevel.DISK_ONLY)
        input_rows = cached_df.count()
        logger.info("Loaded and cached %s rows", f"{input_rows:,}")

        logger.info("Computing categorical cardinalities in one Spark action")
        cardinality_map = compute_cardinality_map(cached_df)
        categories = categorize_columns(cardinality_map)
        print_cardinality_table(cardinality_map)
        print_column_groups(categories)

        low_card_cols = categories["LOW_CARD"]
        med_card_cols = categories["MED_CARD"]
        high_card_cols = categories["HIGH_CARD"]
        rare_bucket_cols = low_card_cols + med_card_cols

        logger.info("Applying rare-category bucketing")
        rare_df, rare_summary = rare_bucket_columns(cached_df, rare_bucket_cols)
        cached_df.unpersist()
        cached_df = None

        logger.info("Writing rare-bucketed intermediate to %s", TEMP_RARE_PATH)
        (
            rare_df.repartition(100)
            .write.mode("overwrite")
            .option("compression", "snappy")
            .parquet(str(TEMP_RARE_PATH))
        )

        rare_df = spark.read.parquet(str(TEMP_RARE_PATH)).persist(StorageLevel.DISK_ONLY)
        rare_df.count()

        logger.info("Adding integer log transforms and quantile buckets")
        integer_df = add_integer_transformations(rare_df)
        integer_df = integer_df.checkpoint(eager=True)
        rare_df.unpersist()
        rare_df = None

        logger.info("Adding low-cardinality frequency encodings")
        encoded_df = add_frequency_encoding(integer_df, low_card_cols, input_rows)

        logger.info("Adding low-cardinality string indexes")
        indexed_df = add_string_indexes(encoded_df, low_card_cols)

        logger.info("Adding medium/high-cardinality feature hashes")
        hashed_df = add_feature_hashes(indexed_df, med_card_cols, high_card_cols)

        logger.info("Assembling final feature vector")
        feature_df = assemble_features(hashed_df, low_card_cols)

        logger.info("Writing model-ready features to %s", OUTPUT_PATH)
        (
            feature_df.repartition(14, "day_bucket")
            .write.mode("overwrite")
            .option("compression", "snappy")
            .partitionBy("day_bucket")
            .parquet(str(OUTPUT_PATH))
        )

        logger.info("Reading feature output back for verification")
        output_df = spark.read.parquet(str(OUTPUT_PATH))
        output_rows = output_df.count()
        column_count = len(output_df.columns)
        feature_dimension = get_feature_dimension(output_df)
        output_size = directory_size(OUTPUT_PATH, ".parquet")
        total_seconds = perf_counter() - total_start

        print_benchmark_report(
            input_rows=input_rows,
            output_rows=output_rows,
            feature_dimension=feature_dimension,
            categories=categories,
            input_size=input_size,
            output_size=output_size,
            total_seconds=total_seconds,
        )

        print("Rare-bucketing summary:")
        for col_name, rare_count in sorted(rare_summary.items()):
            print(f"- {col_name}: {rare_count:,} distinct values collapsed")
        print()

        row_count_passed = output_rows == EXPECTED_ROW_COUNT
        schema_passed = column_count == 3
        print(f"Row count verification: {'PASSED' if row_count_passed else 'FAILED'}")
        print(f"Output schema verification: {'PASSED' if schema_passed else 'FAILED'}")
        print(f"Output column count: {column_count}")
        print(f"Feature vector dimension: {feature_dimension:,}")

        if not row_count_passed:
            raise AssertionError(f"Expected {EXPECTED_ROW_COUNT:,} rows, found {output_rows:,}")
        if not schema_passed:
            raise AssertionError(f"Expected 3 output columns, found {column_count}")

        print("\nOutput schema:")
        output_df.printSchema()

        print("\nSample feature rows:")
        output_df.show(5, truncate=True)

        print("\nDay bucket distribution:")
        output_df.groupBy("day_bucket").count().orderBy("day_bucket").show()

        write_report(
            cardinality_map=cardinality_map,
            categories=categories,
            rare_summary=rare_summary,
            feature_dimension=feature_dimension,
            output_rows=output_rows,
            output_size=output_size,
            total_seconds=total_seconds,
        )
        logger.info("Wrote feature engineering report to %s", REPORT_PATH)

    finally:
        if feature_df is not None:
            feature_df.unpersist()
        if rare_df is not None:
            rare_df.unpersist()
        if cached_df is not None:
            cached_df.unpersist()
        for cleanup_path in [CHECKPOINT_PATH, TEMP_RARE_PATH]:
            if cleanup_path.exists():
                logger.info("Removing temporary Spark path %s", cleanup_path)
                shutil.rmtree(cleanup_path, ignore_errors=True)
        logger.info("Stopping Spark session")
        spark.stop()


if __name__ == "__main__":
    main()
