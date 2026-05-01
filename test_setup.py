from pathlib import Path
from time import perf_counter

from pyspark.sql import SparkSession
from pyspark.sql.types import IntegerType, StringType, StructField, StructType


def build_schema() -> StructType:
    fields = [StructField("label", IntegerType(), True)]
    fields.extend(StructField(f"I{i}", IntegerType(), True) for i in range(1, 14))
    fields.extend(StructField(f"C{i}", StringType(), True) for i in range(1, 27))
    return StructType(fields)


def main() -> None:
    project_root = Path(__file__).resolve().parent
    train_path = project_root / "data" / "raw" / "train.txt"

    if not train_path.exists():
        raise FileNotFoundError("Expected data/raw/train.txt relative to the project root.")

    spark = (
        SparkSession.builder.appName("criteo-ctr-setup-test")
        .master("local[*]")
        .config("spark.driver.memory", "8g")
        .config("spark.driver.maxResultSize", "2g")
        .config("spark.sql.shuffle.partitions", "100")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .getOrCreate()
    )

    try:
        spark.sparkContext.setLogLevel("WARN")

        schema = build_schema()
        df = (
            spark.read.option("sep", "\t")
            .option("header", "false")
            .option("nullValue", "")
            .schema(schema)
            .csv(str(train_path))
        )

        print(f"Spark version: {spark.version}")
        print(f"Column count: {len(df.columns)}")
        print("Schema:")
        df.printSchema()

        print("First 5 rows:")
        df.show(5, truncate=False)

        start = perf_counter()
        total_rows = df.count()
        elapsed = perf_counter() - start

        print(f"Total rows: {total_rows}")
        print(f"Count time seconds: {elapsed:.2f}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
