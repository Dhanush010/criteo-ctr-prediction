import logging
import os
from pathlib import Path
from time import perf_counter

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, StringType, StructField, StructType


RAW_DATA_PATH = Path("data/raw/train.txt")
OUTPUT_PATH = Path("data/processed/train_parquet")
INTEGER_COLS = [f"I{i}" for i in range(1, 14)]
CATEGORICAL_COLS = [f"C{i}" for i in range(1, 27)]
EXPECTED_ROW_COUNT = 45_840_617
EXPECTED_COLUMN_COUNT = 54


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def create_spark_session() -> SparkSession:
    return (
        SparkSession.builder.appName("CriteoIngestion")
        .master("local[*]")
        .config("spark.driver.memory", "8g")
        .config("spark.driver.maxResultSize", "2g")
        .config("spark.sql.shuffle.partitions", "100")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .getOrCreate()
    )


def build_schema() -> StructType:
    fields = [StructField("label", IntegerType(), True)]
    fields.extend(StructField(col_name, IntegerType(), True) for col_name in INTEGER_COLS)
    fields.extend(StructField(col_name, StringType(), True) for col_name in CATEGORICAL_COLS)
    return StructType(fields)


def load_raw_data(spark: SparkSession, schema: StructType) -> DataFrame:
    return (
        spark.read.option("sep", "\t")
        .option("header", "false")
        .option("nullValue", "")
        .option("mode", "FAILFAST")
        .schema(schema)
        .csv(str(RAW_DATA_PATH))
    )


def transform_data(df: DataFrame) -> DataFrame:
    for col_name in INTEGER_COLS:
        df = df.withColumn(
            f"{col_name}_was_null",
            F.when(F.col(col_name).isNull(), F.lit(1)).otherwise(F.lit(0)).cast(IntegerType()),
        )

    integer_fill_values = {col_name: -1 for col_name in INTEGER_COLS}
    categorical_fill_values = {col_name: "__MISSING__" for col_name in CATEGORICAL_COLS}
    df = df.fillna(integer_fill_values).fillna(categorical_fill_values)

    df = df.withColumn("row_id", F.monotonically_increasing_id())

    # This intentionally uses a global window. The Kaggle file is chronologically ordered,
    # so we accept Spark's no-partition warning to produce seven global day-like buckets.
    # monotonically_increasing_id is not consecutive, but it is unique and sortable.
    day_window = Window.orderBy("row_id")
    df = df.withColumn("day_bucket", F.ntile(7).over(day_window)).drop("row_id")

    return df


def parquet_output_size(path: Path) -> int:
    total_size = 0
    for root, _, files in os.walk(path):
        for file_name in files:
            if file_name.endswith(".parquet"):
                total_size += (Path(root) / file_name).stat().st_size
    return total_size


def format_bytes(size_bytes: int) -> str:
    size = float(size_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1024 or unit == "TB":
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size_bytes} B"


def print_report(
    input_size: int,
    output_size: int,
    total_rows: int,
    total_seconds: float,
    load_transform_seconds: float,
    write_seconds: float,
) -> None:
    compression_ratio = input_size / output_size if output_size else 0.0
    print("\n" + "=" * 72)
    print("Criteo Ingestion Benchmark")
    print("=" * 72)
    print(f"{'Input file size':<28} {format_bytes(input_size):>20}")
    print(f"{'Parquet output size':<28} {format_bytes(output_size):>20}")
    print(f"{'Compression ratio':<28} {compression_ratio:>19.2f}x")
    print(f"{'Read-back row count':<28} {total_rows:>20,}")
    print(f"{'Load+transform plan time':<28} {load_transform_seconds:>17.2f} s")
    print(f"{'Write time':<28} {write_seconds:>17.2f} s")
    print(f"{'Total wall-clock time':<28} {total_seconds:>17.2f} s")
    print("=" * 72 + "\n")


def main() -> None:
    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    try:
        if not RAW_DATA_PATH.exists():
            raise FileNotFoundError(f"Raw data not found: {RAW_DATA_PATH}")

        input_size = RAW_DATA_PATH.stat().st_size
        total_start = perf_counter()

        logger.info("Starting ingestion from %s", RAW_DATA_PATH)
        phase_start = perf_counter()
        schema = build_schema()
        raw_df = load_raw_data(spark, schema)
        transformed_df = transform_data(raw_df)
        load_transform_seconds = perf_counter() - phase_start
        logger.info("Load and transform plan built in %.2f seconds", load_transform_seconds)

        logger.info("Writing partitioned Snappy Parquet to %s", OUTPUT_PATH)
        write_start = perf_counter()
        (
            transformed_df.repartition(14, "day_bucket")
            .write.mode("overwrite")
            .option("compression", "snappy")
            .partitionBy("day_bucket")
            .parquet(str(OUTPUT_PATH))
        )
        write_seconds = perf_counter() - write_start
        logger.info("Write completed in %.2f seconds", write_seconds)

        output_size = parquet_output_size(OUTPUT_PATH)

        logger.info("Reading Parquet output back for verification")
        parquet_df = spark.read.parquet(str(OUTPUT_PATH))
        total_rows = parquet_df.count()
        column_count = len(parquet_df.columns)
        total_seconds = perf_counter() - total_start

        print_report(
            input_size=input_size,
            output_size=output_size,
            total_rows=total_rows,
            total_seconds=total_seconds,
            load_transform_seconds=load_transform_seconds,
            write_seconds=write_seconds,
        )

        row_count_passed = total_rows == EXPECTED_ROW_COUNT
        column_count_passed = column_count == EXPECTED_COLUMN_COUNT
        print(f"Row count verification: {'PASSED' if row_count_passed else 'FAILED'}")
        print(f"Column count verification: {'PASSED' if column_count_passed else 'FAILED'}")
        print(f"Column count: {column_count}")

        if not row_count_passed:
            raise AssertionError(f"Expected {EXPECTED_ROW_COUNT:,} rows, found {total_rows:,}")
        if not column_count_passed:
            raise AssertionError(f"Expected {EXPECTED_COLUMN_COUNT} columns, found {column_count}")

        print("\nRead-back schema:")
        parquet_df.printSchema()

        print("\nDay bucket distribution:")
        parquet_df.groupBy("day_bucket").count().orderBy("day_bucket").show()

        print("\nFirst 3 Parquet rows:")
        parquet_df.show(3, truncate=True)
    finally:
        logger.info("Stopping Spark session")
        spark.stop()


if __name__ == "__main__":
    main()
