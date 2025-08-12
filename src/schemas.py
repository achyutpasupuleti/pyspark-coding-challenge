from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, LongType, BooleanType, ArrayType, TimestampType, DateType
)

# Impressions: impressions is an array of struct(item_id, is_order)
impression_item_schema = StructType([
    StructField("item_id", LongType(), nullable=False),
    StructField("is_order", BooleanType(), nullable=False),
])

impressions_schema = StructType([
    StructField("dt", StringType(), nullable=False),
    StructField("ranking_id", StringType(), nullable=False),
    StructField("customer_id", LongType(), nullable=False),
    StructField("impressions", ArrayType(impression_item_schema), nullable=False),
])

# Clicks
clicks_schema = StructType([
    StructField("dt", StringType(), nullable=False),
    StructField("customer_id", LongType(), nullable=False),
    StructField("item_id", LongType(), nullable=False),
    StructField("click_time", TimestampType(), nullable=False),
])

# Add to carts
add_to_carts_schema = StructType([
    StructField("dt", StringType(), nullable=False),
    StructField("customer_id", LongType(), nullable=False),
    StructField("config_id", LongType(), nullable=False),
    StructField("simple_id", LongType(), nullable=True),  # not used in model inputs, kept for completeness
    StructField("occurred_at", TimestampType(), nullable=False),
])

# Previous orders
previous_orders_schema = StructType([
    StructField("order_date", DateType(), nullable=False),
    StructField("customer_id", LongType(), nullable=False),
    StructField("config_id", LongType(), nullable=False),
])
