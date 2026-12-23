import sys
from pathlib import Path
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, IntegerType

# Allow importing spark_session from the same folder
sys.path.append(str(Path(__file__).resolve().parent))
from spark_session import get_spark

RAW_DIR = Path("data/raw")
SILVER_DIR = Path("data/silver")
SILVER_DIR.mkdir(parents=True, exist_ok=True)


def clean_table(spark, filename: str, table_name: str, cast_rules: dict = None, pk_cols: list = None):
    raw_path = str(RAW_DIR / filename)
    df = spark.read.option("header", "true").option("inferSchema", "false").option("multiLine", "true").option("escape", '""').csv(raw_path)
    raw_count = df.count()

    # Trim whitespace on all string columns
    for col_name in df.columns:
        df = df.withColumn(col_name, F.trim(F.col(col_name)))

    # Apply explicit type casting (timestamps, ints, doubles)
    if cast_rules:
        for col_name, dtype in cast_rules.items():
            if col_name in df.columns:
                if dtype == "timestamp":
                    df = df.withColumn(col_name, F.to_timestamp(F.col(col_name)))
                elif dtype == "double":
                    df = df.withColumn(col_name, F.col(col_name).cast(DoubleType()))
                elif dtype == "int":
                    df = df.withColumn(col_name, F.col(col_name).cast(IntegerType()))

    # Drop exact duplicate rows (or duplicates on primary key)
    if pk_cols:
        df = df.dropDuplicates(pk_cols)
    else:
        df = df.dropDuplicates()

    clean_count = df.count()
    dropped = raw_count - clean_count

    out_path = str(SILVER_DIR / table_name)
    df.write.mode("overwrite").parquet(out_path)
    print(f"[SILVER] {table_name:<20} | raw: {raw_count:>9,} | clean: {clean_count:>9,} | dropped: {dropped:>7,}")


def main():
    spark = get_spark("Olist-Bronze-To-Silver")
    print("Starting PySpark Bronze -> Silver ETL (local[2], 1g RAM cap)...\n")

    clean_table(
        spark, "olist_orders_dataset.csv", "orders",
        cast_rules={
            "order_purchase_timestamp": "timestamp",
            "order_approved_at": "timestamp",
            "order_delivered_carrier_date": "timestamp",
            "order_delivered_customer_date": "timestamp",
            "order_estimated_delivery_date": "timestamp",
        },
        pk_cols=["order_id"],
    )
    clean_table(
        spark, "olist_order_items_dataset.csv", "order_items",
        cast_rules={
            "order_item_id": "int",
            "shipping_limit_date": "timestamp",
            "price": "double",
            "freight_value": "double",
        },
        pk_cols=["order_id", "order_item_id"],
    )
    clean_table(
        spark, "olist_customers_dataset.csv", "customers",
        pk_cols=["customer_id"],
    )
    clean_table(
        spark, "olist_sellers_dataset.csv", "sellers",
        pk_cols=["seller_id"],
    )
    clean_table(
        spark, "olist_products_dataset.csv", "products",
        cast_rules={
            "product_name_lenght": "int",
            "product_description_lenght": "int",
            "product_photos_qty": "int",
            "product_weight_g": "double",
            "product_length_cm": "double",
            "product_height_cm": "double",
            "product_width_cm": "double",
        },
        pk_cols=["product_id"],
    )
    clean_table(
        spark, "olist_order_payments_dataset.csv", "payments",
        cast_rules={
            "payment_sequential": "int",
            "payment_installments": "int",
            "payment_value": "double",
        },
    )
    clean_table(
        spark, "olist_order_reviews_dataset.csv", "reviews",
        cast_rules={
            "review_score": "int",
            "review_creation_date": "timestamp",
            "review_answer_timestamp": "timestamp",
        },
    )
    clean_table(
        spark, "product_category_name_translation.csv", "category_translation",
        pk_cols=["product_category_name"],
    )

    spark.stop()
    print("\nBronze -> Silver complete! Spark session stopped and RAM freed.")


if __name__ == "__main__":
    main()
