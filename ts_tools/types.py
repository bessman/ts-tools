from datetime import datetime
from enum import Enum
from typing import Literal

# ---- Public type aliases ----

Timestamp = datetime

CalendarPeriod = Literal["Y", "M", "W", "D"]  # Year, Month, Week, Day
DuplicateMode = Literal["sum", "first", "last", "error"]

# ---- Enums / configuration ----


class AggFunc(str, Enum):
    """Aggregation function to apply when resampling into buckets."""

    SUM = "sum"
    MEAN = "mean"
    MIN = "min"
    MAX = "max"
    MEDIAN = "median"
    COUNT = "count"
    FIRST = "first"
    LAST = "last"
    STREAK = "streak"
    GAP = "gap"
    CUMSUM = "cumsum"
    DIFF = "diff"
