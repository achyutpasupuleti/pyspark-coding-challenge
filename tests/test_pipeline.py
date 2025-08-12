from datetime import date, datetime, timedelta
from pyspark.sql import Row
from pyspark.sql import functions as F

from src.pipeline import build_training_inputs, ACTION_CLICK, ACTION_ADD_TO_CART, ACTION_PREV_ORDER

def _mk(spark):
    def df(rows, schema=None):
        return spark.createDataFrame(rows, schema=schema)
    return df

def test_end_to_end_small(spark):
    mk = _mk(spark)

    # Impressions for customer 1 on 2025-08-10 with two items
    impressions = mk([
        Row(dt="2025-08-10", ranking_id="r1", customer_id=1,
            impressions=[Row(item_id=101, is_order=False), Row(item_id=102, is_order=True)])
    ])

    # Actions for customer 1: two clicks and one add-to-cart BEFORE 2025-08-10, plus one after (should be filtered)
    clicks = mk([
        Row(dt="2025-08-08", customer_id=1, item_id=201, click_time=datetime(2025, 8, 8, 9, 0, 0)),
        Row(dt="2025-08-11", customer_id=1, item_id=999, click_time=datetime(2025, 8, 11, 9, 0, 0)),  # shouldn't count
    ])

    adds = mk([
        Row(dt="2025-08-09", customer_id=1, config_id=202, simple_id=1, occurred_at=datetime(2025, 8, 9, 12, 0, 0)),
    ])

    orders = mk([
        Row(order_date=date(2025, 8, 1), customer_id=1, config_id=203),
    ])

    out = build_training_inputs(impressions, clicks, adds, orders, n_actions=5)

    rows = out.collect()
    assert len(rows) == 2  # two impression items

    # Check arrays length and ordering (most recent first)
    r0 = rows[0]
    assert len(r0.actions) == 5
    assert len(r0.action_types) == 5

    # Expected order of real actions by recency before 2025-08-10:
    # 2025-08-09 add(202) → type 2
    # 2025-08-08 click(201) → type 1
    # 2025-08-01 order(203) → type 3
    # then pads (0,0)
    real_actions = [202, 201, 203]
    real_types = [ACTION_ADD_TO_CART, ACTION_CLICK, ACTION_PREV_ORDER]
    assert r0.actions[:3] == real_actions
    assert r0.action_types[:3] == real_types
    assert r0.actions[3:] == [0, 0]
    assert r0.action_types[3:] == [0, 0]

    # No leakage of 2025-08-11 click
    assert 999 not in r0.actions

def test_padding_when_no_history(spark):
    mk = _mk(spark)

    impressions = mk([
        Row(dt="2025-08-10", ranking_id="r10", customer_id=42, impressions=[Row(item_id=500, is_order=False)])
    ])
    clicks = mk([])
    adds = mk([])
    orders = mk([])

    out = build_training_inputs(impressions, clicks, adds, orders, n_actions=4)
    row = out.collect()[0]

    assert row.actions == [0, 0, 0, 0]
    assert row.action_types == [0, 0, 0, 0]

def test_duplicates_are_kept_and_ordered(spark):
    mk = _mk(spark)

    impressions = mk([
        Row(dt="2025-08-10", ranking_id="rdup", customer_id=7, impressions=[Row(item_id=700, is_order=False)])
    ])

    t1 = datetime(2025, 8, 5, 10, 0)
    t2 = datetime(2025, 8, 5, 11, 0)

    clicks = mk([
        Row(dt="2025-08-05", customer_id=7, item_id=1, click_time=t1),
        Row(dt="2025-08-05", customer_id=7, item_id=1, click_time=t2),
    ])
    adds = mk([])
    orders = mk([])

    out = build_training_inputs(impressions, clicks, adds, orders, n_actions=3)
    row = out.collect()[0]

    # Most recent duplicate first
    assert row.actions[:2] == [1, 1]
    assert row.action_types[:2] == [1, 1]
