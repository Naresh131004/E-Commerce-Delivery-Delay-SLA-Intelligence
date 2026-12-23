import os
from pyspark.sql import SparkSession


def get_spark(app_name: str = "OlistSLAPlatform") -> SparkSession:
    """Create a lightweight, CPU-only PySpark session safe for 8 GB RAM."""
    os.environ.setdefault("PYSPARK_PYTHON", "python3")
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", "python3")

    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[2]")                          # Use 2 CPU cores only
        .config("spark.driver.memory", "1g")         # Cap RAM at 1 GB
        .config("spark.sql.shuffle.partitions", "4") # Fewer partitions = lower overhead
        .config("spark.ui.enabled", "false")         # Disable web UI to save RAM
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")          # Keep terminal output clean
    return spark
