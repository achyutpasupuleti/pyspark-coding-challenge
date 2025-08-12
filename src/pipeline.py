from typing import Optional
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from .utils import normalize_dt_str, pad_array

ACTION_CLICK = 1
ACTION_ADD_TO_CART = 2
ACTION_PREV_ORDER = 3

def _normalize_clicks(clicks: DataFrame) -> DataFrame:
    return (
        clicks.select(
            F.col("customer_id").cast("long"),
            F.col("item_id").cast("long").alias("item_id"),
            F.col("click_time").alias("event_time"),
        )
        .withColumn("action_type", F.lit(ACTION_CLICK))
    )

def _normalize_adds(adds: DataFrame) -> DataFrame:
    return (
        adds.select(
            F.col("customer_id").cast("long"),
            F.col("config_id").cast("long").alias("item_id"),
            F.col("occurred_at").alias("event_time"),
        )
        .withColumn("action_type", F.lit(ACTION_ADD_TO_CART))
    )

def _normalize_orders(orders: DataFrame) -> DataFrame:
    return (
        orders.select(
            F.col("customer_id").cast("long"),
            F.col("config_id").cast("long").alias("item_id"),
            F.to_timestamp(F.col("order_date")).alias("event_time"),
        )
        .withColumn("action_type", F.lit(ACTION_PREV_ORDER))
    )

def _customer_impression_days(impressions: DataFrame) -> DataFrame:
    return (
        impressions
        .select(
            F.col("customer_id").cast("long").alias("customer_id"),
            normalize_dt_str(F.col("dt")).alias("impression_dt"),
        )
        .dropDuplicates(["customer_id", "impression_dt"])
    )

def _build_action_sequences(
    impressions: DataFrame,
    clicks: DataFrame,
    adds: DataFrame,
    orders: DataFrame,
    n_actions: int = 1000,
) -> DataFrame:
    # Normalize actions and union
    actions = _normalize_clicks(clicks).unionByName(_normalize_adds(adds)).unionByName(_normalize_orders(orders))

    cust_days = _customer_impression_days(impressions)

    # Range-join by customer and filter event_time < impression_dt (strictly before)
    joined = (
        actions.alias("a")
        .join(cust_days.alias("d"), on=["customer_id"], how="inner")
        .where(F.to_date(F.col("a.event_time")) < F.col("d.impression_dt"))
    )

    # Window: most-recent-first by event_time
    w = Window.partitionBy("customer_id", "impression_dt").orderBy(F.col("event_time").desc())

    ranked = joined.withColumn("rn", F.row_number().over(w)).where(F.col("rn") <= n_actions)

    # Aggregate to arrays, sorted by rn ascending → most recent first at index 0
    arr_struct = F.struct(
        F.col("rn").alias("rn"),
        F.col("item_id").alias("item_id"),
        F.col("action_type").alias("action_type"),
    )

    grouped = (
        ranked
        .groupBy("customer_id", "impression_dt")
        .agg(F.sort_array(F.collect_list(arr_struct), asc=True).alias("arr"))
        .withColumn("actions_raw", F.transform(F.col("arr"), lambda x: x["item_id"]))
        .withColumn("types_raw", F.transform(F.col("arr"), lambda x: x["action_type"]))
        .drop("arr")
    )

    # Pad to fixed length
    seqs = (
        grouped
        .withColumn("actions", pad_array(F.col("actions_raw"), n_actions, 0))
        .withColumn("action_types", pad_array(F.col("types_raw"), n_actions, 0))
        .drop("actions_raw", "types_raw")
    )

    return seqs

def build_training_inputs(
    impressions: DataFrame,
    clicks: DataFrame,
    adds: DataFrame,
    orders: DataFrame,
    n_actions: int = 1000,
) -> DataFrame:
    """Return a DataFrame with one row per *impression item* and aligned action sequences.

    Output columns:
      - dt: date
      - ranking_id: string
      - customer_id: long
      - position: int
      - impression_item_id: long
      - is_order: boolean
      - actions: array<long> (len n_actions)
      - action_types: array<int> (len n_actions)
    """
    # Sequences per (customer, impression_dt)
    seqs = _build_action_sequences(impressions, clicks, adds, orders, n_actions)

    # Explode impressions to item rows
    imp = (
        impressions
        .select(
            normalize_dt_str(F.col("dt")).alias("dt"),
            F.col("ranking_id").cast("string"),
            F.col("customer_id").cast("long").alias("customer_id"),
            F.col("impressions"),
        )
    )

    exploded = (
        imp
        .withColumn("pos_item", F.posexplode_outer("impressions"))
        .select(
            F.col("dt"),
            F.col("ranking_id"),
            F.col("customer_id"),
            F.col("pos_item.pos").alias("position"),
            F.col("pos_item.col.item_id").cast("long").alias("impression_item_id"),
            F.col("pos_item.col.is_order").cast("boolean").alias("is_order"),
        )
    )

    # Join sequences
    out = (
        exploded.alias("e")
        .join(
            seqs.alias("s"),
            on=[
                F.col("e.customer_id") == F.col("s.customer_id"),
                F.col("e.dt") == F.col("s.impression_dt"),
            ],
            how="left",
        )
        .drop("impression_dt")
        .select("e.dt", "e.ranking_id", "e.customer_id", "e.position", "e.impression_item_id", "e.is_order", "s.actions", "s.action_types")
    )

    # Ensure arrays exist even when no history → fill with zeros
    out = (
        out
        .withColumn("actions", F.coalesce(F.col("actions"), F.array_repeat(F.lit(0), n_actions)))
        .withColumn("action_types", F.coalesce(F.col("action_types"), F.array_repeat(F.lit(0), n_actions)))
    )

    return out
