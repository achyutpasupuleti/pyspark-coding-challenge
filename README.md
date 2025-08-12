# PySpark – Transformer Training Inputs

This project builds high-quality, GPU‑friendly training inputs from impression logs and user actions (clicks, add‑to‑carts, previous orders). It outputs, **per individual impression**, a fixed‑length action history and aligned action‑type sequence ready to be turned into tensors by downstream training code.

---

## High-level design

### Objective
For each impression (an item shown to a customer on day `dt`), produce:

- `impression_item_id`: integer – the item shown (one row per item within the impressions list).
- `is_order`: boolean – the label/target for that item.
- `actions`: array<int>[1000] – the **most recent** 1000 historical actions for that customer **strictly before** `dt` (most‑recent‑first; 0‑padded when fewer than 1000 actions exist).
- `action_types`: array<int>[1000] – aligned types for each action id (1=click, 2=add‑to‑cart, 3=previous order, 0=padding).

The downstream training will:
- explode/iterate a day at a time, random‑sample across that day’s impressions, map item/config ids → embedding indices, and feed three tensors into `forward(impressions, actions, action_types)`.

### Input normalization
We standardize action sources into a single unioned table with schema:
```
(customer_id: long, item_id: long, event_time: timestamp, action_type: int)
```
- Clicks → `action_type = 1`, `item_id = item_id`, `event_time = click_time`.
- Add‑to‑carts → `action_type = 2`, `item_id = config_id`, `event_time = occurred_at`.
- Previous orders → `action_type = 3`, `item_id = config_id`, `event_time = to_timestamp(order_date)`.

`dt` strings like `"2025-08-01"` or `"dt=2025-08-01"` are normalized to `impression_dt: date`.

### History construction (N=1000)
1. Build a distinct set of `(customer_id, impression_dt)` from impressions.
2. **Range‑join** with normalized actions by `customer_id` and `event_time < impression_dt` to prevent leakage.
3. Window over `(customer_id, impression_dt)` ordered by `event_time DESC`, assign `rn`.
4. Keep `rn ≤ N`, aggregate sorted structs to arrays, then pad with zeros to reach length N. Arrays are **most‑recent‑first**.
5. Explode `impressions` to one row per item; join the per‑(customer, day) arrays onto each item row.

### Output format
Partitioned parquet for fast training IO:
```
base_path/
  dt=YYYY-MM-DD/
    part-*.snappy.parquet
```
Columns:
```
- dt: date
- ranking_id: string
- customer_id: long
- position: int              # index inside the carousel list
- impression_item_id: long
- is_order: boolean
- actions: array<long>       # length 1000, most recent first, 0 padded
- action_types: array<int>   # length 1000, aligned, 0 padded
```

### Performance notes
- **Partitioning**: Repartition by `(customer_id, impression_dt)` before the range‑join/window to reduce shuffles. Persist the joined dataset when memory allows.
- **Wide → narrow**: Normalize & union actions early; avoid UDFs; rely on Catalyst‑friendly built‑ins (window + `collect_list` of structs + `sort_array` + `transform`).
- **Skew**: If very heavy users cause skew, enable adaptive execution and consider salting by bucketing on `hash(customer_id) % B` during the range‑join.
- **Storage**: Parquet + snappy; small row schema with two large arrays minimizes per‑row overhead and maximizes GPU input throughput.

---

## How to run locally

```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q

python -c "from src.pipeline import build_training_inputs; print('OK')"
```

Example integration (pseudo‑paths):
```python
from pyspark.sql import SparkSession
from src.pipeline import build_training_inputs

spark = (
    SparkSession.builder
      .appName("pyspark-coding-challenge")
      .master("local[*]")
      .config("spark.sql.adaptive.enabled", "true")
      .getOrCreate()
)

impr = spark.read.parquet("/path/impressions/")
clicks = spark.read.parquet("/path/clicks/")
adds = spark.read.parquet("/path/add_to_carts/")
orders = spark.read.parquet("/path/previous_orders/")

out = build_training_inputs(impr, clicks, adds, orders, n_actions=1000)

out.write.mode("overwrite").partitionBy("dt").parquet("/path/out/training_inputs/")
```

---

## Testing
- `pytest` unit tests create tiny DataFrames, run the pipeline, and assert:
  - ordering (most‑recent‑first),
  - strict "happened before dt" filter,
  - padding length/values,
  - correct action type mapping and alignment with `actions`.

---

## Notes / Assumptions
- Duplicates are kept (they carry signal).
- `dt` strings may arrive as `YYYY-MM-DD` **or** `dt=YYYY-MM-DD` and are normalized.
- Orders’ `order_date` is date‑only; we convert to timestamp at midnight to compare with `impression_dt`.
- If no actions exist, both arrays are 100% zeros of length N.
