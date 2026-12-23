import sys
import sqlite3
from pathlib import Path
from pyspark.sql import functions as F

sys.path.append(str(Path(__file__).resolve().parent))
from spark_session import get_spark

SILVER_DIR = Path("data/silver")
GOLD_DIR = Path("data/gold")
GOLD_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = Path("data/warehouse.db")


def main():
    spark = get_spark("Olist-Silver-To-Gold")
    print("Starting PySpark Silver -> Gold ETL (local[2], 1g RAM cap)...\n")

    orders = spark.read.parquet(str(SILVER_DIR / "orders"))
    items = spark.read.parquet(str(SILVER_DIR / "order_items"))
    customers = spark.read.parquet(str(SILVER_DIR / "customers"))
    sellers = spark.read.parquet(str(SILVER_DIR / "sellers"))
    products = spark.read.parquet(str(SILVER_DIR / "products"))
    payments = spark.read.parquet(str(SILVER_DIR / "payments"))
    cat_trans = spark.read.parquet(str(SILVER_DIR / "category_translation"))

    # 1. Enrich items with product dimensions + English category name + seller state
    items_enriched = (
        items
        .join(products, on="product_id", how="left")
        .join(cat_trans, on="product_category_name", how="left")
        .join(sellers.select("seller_id", "seller_state", "seller_zip_code_prefix"), on="seller_id", how="left")
    )

    # 2. Aggregate items to 1 row per order_id (prevents join explosion!)
    items_agg = items_enriched.groupBy("order_id").agg(
        F.count("order_item_id").alias("item_count"),
        F.sum("price").alias("total_price"),
        F.sum("freight_value").alias("total_freight"),
        F.sum("product_weight_g").alias("total_weight_g"),
        F.avg("product_length_cm").alias("avg_length_cm"),
        F.avg("product_height_cm").alias("avg_height_cm"),
        F.avg("product_width_cm").alias("avg_width_cm"),
        F.first("product_category_name_english", ignorenulls=True).alias("primary_category"),
        F.first("seller_state", ignorenulls=True).alias("seller_state"),
        F.countDistinct("seller_id").alias("distinct_sellers"),
    )

    # 3. Aggregate payments to 1 row per order_id
    payments_agg = payments.groupBy("order_id").agg(
        F.sum("payment_value").alias("total_payment"),
        F.max("payment_installments").alias("max_installments"),
        F.first("payment_type", ignorenulls=True).alias("primary_payment_type"),
    )

    # 4. Keep delivered orders with valid dates & compute leak-free target `is_late`
    delivered = orders.filter(
        (F.col("order_status") == "delivered")
        & F.col("order_delivered_customer_date").isNotNull()
        & F.col("order_estimated_delivery_date").isNotNull()
        & F.col("order_purchase_timestamp").isNotNull()
    )

    gold = (
        delivered
        .join(items_agg, on="order_id", how="inner")
        .join(customers.select("customer_id", "customer_state", "customer_city"), on="customer_id", how="left")
        .join(payments_agg, on="order_id", how="left")
        # Target variable: 1 if delivered after estimated date, else 0
        .withColumn(
            "is_late",
            F.when(
                F.col("order_delivered_customer_date") > F.col("order_estimated_delivery_date"),
                1,
            ).otherwise(0),
        )
        # Pre-shipping / purchase-time features only (NO delivery dates as features!)
        .withColumn("estimated_delivery_days", F.datediff("order_estimated_delivery_date", "order_purchase_timestamp"))
        .withColumn("purchase_month", F.month("order_purchase_timestamp"))
        .withColumn("purchase_dayofweek", F.dayofweek("order_purchase_timestamp"))
        .withColumn("purchase_hour", F.hour("order_purchase_timestamp"))
        .withColumn("is_weekend_order", F.when(F.col("purchase_dayofweek").isin(1, 7), 1).otherwise(0))
        .withColumn("same_state", F.when(F.col("customer_state") == F.col("seller_state"), 1).otherwise(0))
        .withColumn(
            "freight_to_price_ratio",
            F.when(F.col("total_price") > 0, F.round(F.col("total_freight") / F.col("total_price"), 4)).otherwise(0.0),
        )
    )

    # Select final clean columns (keep timestamp only for time-based train/test split)
    final_cols = [
        "order_id",
        "order_purchase_timestamp",
        "is_late",
        "estimated_delivery_days",
        "purchase_month",
        "purchase_dayofweek",
        "purchase_hour",
        "is_weekend_order",
        "same_state",
        "customer_state",
        "seller_state",
        "primary_category",
        "primary_payment_type",
        "item_count",
        "distinct_sellers",
        "total_price",
        "total_freight",
        "freight_to_price_ratio",
        "total_weight_g",
        "avg_length_cm",
        "avg_height_cm",
        "avg_width_cm",
        "total_payment",
        "max_installments",
    ]
    gold = gold.select(*final_cols)

    total_rows = gold.count()
    late_rows = gold.filter(F.col("is_late") == 1).count()
    late_pct = (late_rows / total_rows) * 100 if total_rows else 0

    out_path = str(GOLD_DIR / "orders_sla_gold")
    gold.write.mode("overwrite").parquet(out_path)
    print(f"[GOLD] Saved Parquet -> {out_path}")
    print(f"[GOLD] Total delivered orders : {total_rows:,}")
    print(f"[GOLD] Late orders (is_late=1): {late_rows:,} ({late_pct:.2f}%)")
    print(f"[GOLD] On-time orders (=0)    : {total_rows - late_rows:,} ({100 - late_pct:.2f}%)")

    spark.stop()
    print("\nSpark stopped. Loading Gold snapshot into SQLite warehouse...")

    import pandas as pd
    pdf = pd.read_parquet(out_path)
    conn = sqlite3.connect(DB_PATH)
    pdf.to_sql("gold_orders_sla", conn, if_exists="replace", index=False)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_gold_order_id ON gold_orders_sla(order_id)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_gold_is_late ON gold_orders_sla(is_late)")
    conn.commit()
    conn.close()
    print(f"[SQLITE] Loaded {len(pdf):,} rows into {DB_PATH} -> table 'gold_orders_sla'")


if __name__ == "__main__":
    main()
