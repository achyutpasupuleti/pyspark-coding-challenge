from pyspark.sql import functions as F
from pyspark.sql import Column

def normalize_dt_str(dt_col: Column) -> Column:
    """Accepts 'YYYY-MM-DD' or 'dt=YYYY-MM-DD' and returns a DateType column.
    """
    cleaned = F.regexp_replace(dt_col, r"^dt=", "")
    return F.to_date(cleaned)

def pad_array(col_arr: Column, n: int, pad_value: int) -> Column:
    """Right-pad an array to length n with pad_value. If longer than n, slice to n.
    """
    size = F.size(col_arr)
    padded = F.concat(col_arr, F.array_repeat(F.lit(pad_value), F.greatest(F.lit(0), F.lit(n) - size)))
    return F.slice(padded, 1, n)
