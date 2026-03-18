from __future__ import annotations

__version__ = "0.1.0"

from collections import defaultdict
from datetime import datetime, timedelta
import json
from typing import (
    Iterable,
    Optional,
    TextIO,
)
from statistics import median
from warnings import warn
import zoneinfo
from zoneinfo import ZoneInfo

from .types import AggFunc, CalendarPeriod, DuplicateMode, Timestamp
from typing import Mapping

try:
    ZoneInfo("UTC")
except zoneinfo.ZoneInfoNotFoundError:
    IANA_TIMEZONE_SUPPORT = False
else:
    IANA_TIMEZONE_SUPPORT = True


# ---- Helper functions for bucket calculations ----


def _get_bucket_key(ts: Timestamp, period: CalendarPeriod) -> Timestamp:
    """Compute bucket start timestamp for a given timestamp and period."""
    tz_info = ts.tzinfo

    if period == "Y":
        # Year: Jan 1 00:00 of that year
        return datetime(ts.year, 1, 1, tzinfo=tz_info)
    elif period == "M":
        # Month: first day 00:00 of that month
        return datetime(ts.year, ts.month, 1, tzinfo=tz_info)
    elif period == "W":
        # Get ISO calendar (year, week, day_of_week)
        iso_year, iso_week, _ = ts.isocalendar()
        # Find the Monday of that ISO week
        # Create a date for Jan 4 of the ISO year (guaranteed to be in week 1)
        jan_4 = datetime(iso_year, 1, 4, tzinfo=tz_info)
        # Find the Monday of week 1
        jan_4_iso = jan_4.isocalendar()
        days_to_monday = jan_4_iso[2] - 1  # day_of_week is 1-7 (Mon-Sun)
        week_1_monday = jan_4 - timedelta(days=days_to_monday)
        # Add weeks to get to the target week
        target_monday = week_1_monday + timedelta(weeks=iso_week - 1)
        return target_monday
    elif period == "D":
        # Day: 00:00 of that day
        return datetime(ts.year, ts.month, ts.day, tzinfo=tz_info)
    else:
        raise ValueError(f"Unsupported period: {period}")


def _prev_bucket(bucket: Timestamp, period: CalendarPeriod) -> Timestamp:
    """Calculate the previous bucket timestamp given a current bucket and period."""
    if period == "Y":
        # Previous year
        return datetime(bucket.year - 1, 1, 1, tzinfo=bucket.tzinfo)
    elif period == "M":
        # Previous month
        if bucket.month == 1:
            return datetime(bucket.year - 1, 12, 1, tzinfo=bucket.tzinfo)
        else:
            return datetime(bucket.year, bucket.month - 1, 1, tzinfo=bucket.tzinfo)
    elif period == "W":
        # Previous week (7 days earlier)
        return bucket - timedelta(days=7)
    elif period == "D":
        # Previous day
        return bucket - timedelta(days=1)
    else:
        raise ValueError(f"Unsupported period: {period}")


def _next_bucket(bucket: Timestamp, period: CalendarPeriod) -> Timestamp:
    """Calculate the next bucket timestamp given a current bucket and period."""
    if period == "Y":
        # Next year
        return datetime(bucket.year + 1, 1, 1, tzinfo=bucket.tzinfo)
    elif period == "M":
        # Next month
        if bucket.month == 12:
            return datetime(bucket.year + 1, 1, 1, tzinfo=bucket.tzinfo)
        else:
            return datetime(bucket.year, bucket.month + 1, 1, tzinfo=bucket.tzinfo)
    elif period == "W":
        # Next week (7 days later)
        return bucket + timedelta(days=7)
    elif period == "D":
        # Next day
        return bucket + timedelta(days=1)
    else:
        raise ValueError(f"Unsupported period: {period}")


# ---- TimeSeries ----


class TimeSeries:
    """
    A container for raw (unaggregated) time series data: mapping datetime -> float.

    This class represents raw time series data before aggregation into buckets.
    Use the `aggregate()` method to create an aggregated Series object.

    Notes on time handling
    - If tz is provided, timestamps are normalized to that timezone.
      - If timestamps are naive: they are interpreted as being in tz (no conversion).
      - If timestamps are aware: they are converted to tz.
    - If tz is None, timestamps are used as-is (mixing naive and aware is discouraged).
    - Internal ordering is chronological by timestamp (stable sort).

    Immutability
    - This object should be treated as immutable. Methods return new TimeSeries objects.
    - The `data` property returns a copy (implementation detail) to prevent mutation.
    """

    def __init__(
        self, data: Mapping[Timestamp, float], *, tz: Optional[str] = None
    ) -> None:
        """
        Parameters
        ----------
        data:
            Mapping of datetime -> float.
        tz:
            IANA timezone name (e.g. "Europe/Stockholm") or None.
            If provided, timestamps are normalized as described in the class docstring.
        """
        if tz is not None and not IANA_TIMEZONE_SUPPORT:
            warn(
                "IANA timezone support is not available in this Python environment. "
                "Timezone normalization will be skipped.",
                RuntimeWarning,
            )

        self._tz = tz if IANA_TIMEZONE_SUPPORT else None
        self._data: dict[Timestamp, float] = {}

        # Normalize timestamps and populate internal data
        for ts, value in data.items():
            if self._tz is not None:
                zone = ZoneInfo(self._tz)
                if ts.tzinfo is None:
                    # Naive timestamp: interpret as being in tz (localize)
                    normalized_ts = ts.replace(tzinfo=zone)
                else:
                    # Aware timestamp: convert to tz
                    normalized_ts = ts.astimezone(zone)
            else:
                # No timezone normalization
                normalized_ts = ts
            self._data[normalized_ts] = float(value)

        # Check that timestamps are not mixed (all naive or all aware)
        if self._data:
            timestamps = list(self._data.keys())
            first_is_aware = timestamps[0].tzinfo is not None
            for ts in timestamps[1:]:
                ts_is_aware = ts.tzinfo is not None
                if ts_is_aware != first_is_aware:
                    raise ValueError(
                        "Cannot mix naive and aware datetimes. "
                        "All timestamps must be either timezone-naive or timezone-aware. "
                        "Consider passing a 'tz' parameter to normalize all timestamps."
                    )

        # Precompute sorted items for efficient access in chronological order
        self._sorted_items = sorted(self._data.items())

    # ---- basic accessors ----

    @property
    def tz(self) -> Optional[str]:
        """Timezone configured for this series (IANA name) or None."""
        return self._tz

    @property
    def data(self) -> dict[Timestamp, float]:
        """A (shallow) copy of the underlying mapping.

        Keys are timestamps. Values are floats.
        """
        return self._data.copy()

    @property
    def index(self) -> list[Timestamp]:
        """Sorted timestamps."""
        return [ts for ts, _ in self._sorted_items]

    @property
    def values(self) -> list[float]:
        """Values corresponding to `index` order."""
        return [val for _, val in self._sorted_items]

    def items(self) -> Iterable[tuple[Timestamp, float]]:
        """Iterate over (timestamp, value) pairs in chronological order."""
        return iter(self._sorted_items)

    def __len__(self) -> int:
        return len(self._data)

    @classmethod
    def from_json(
        cls,
        data: str | TextIO,
        *,
        tz: Optional[str] = None,
        on_duplicate: DuplicateMode = "sum",
    ) -> TimeSeries:
        """Load time series from JSON data.

        Expects JSON to be an array of objects with "timestamp" and "value" fields:
        [
            {"timestamp": "2025-12-19T06:07:11Z", "value": 5},
            {"timestamp": "2026-01-13T14:01:10Z", "value": 10}
        ]

        Parameters
        ----------
        data:
            JSON string or file-like object containing the time series data.
        tz:
            IANA timezone name (e.g. "Europe/Stockholm") or None.
            Applied to timestamps as described in TimeSeries.__init__.
        on_duplicate:
            How to handle duplicate timestamps:
            - "sum": Add values together (default, useful for additive metrics).
            - "first": Keep the first occurrence.
            - "last": Keep the last occurrence.
            - "error": Raise ValueError if duplicates are found.

        Returns
        -------
        TimeSeries:
            A new TimeSeries object with the loaded data.

        Raises
        ------
        ValueError:
            If JSON structure is invalid, required fields are missing,
            or duplicates are found when on_duplicate="error".
        TypeError:
            If value types are invalid.

        Examples
        --------
        From JSON string:
        >>> json_str = '[{"timestamp": "2025-12-19T06:07:11Z", "value": 5}]'
        >>> tsd = TimeSeries.from_json(json_str, tz="UTC")

        From file:
        >>> with open("data.json") as f:
        ...     tsd = TimeSeries.from_json(f, tz="UTC")

        Handle duplicates by summing:
        >>> json_str = '''[
        ...     {"timestamp": "2025-12-19T06:07:11Z", "value": 5},
        ...     {"timestamp": "2025-12-19T06:07:11Z", "value": 3}
        ... ]'''
        >>> tsd = TimeSeries.from_json(json_str, on_duplicate="sum")
        >>> # Timestamp will have value 8
        """
        # Parse JSON based on input type
        if isinstance(data, str):
            parsed = json.loads(data)
        else:
            # Assume file-like object (TextIO)
            parsed = json.load(data)

        # Validate structure
        if not isinstance(parsed, list):
            raise ValueError(f"Expected JSON array, got {type(parsed).__name__}")

        # Parse entries and handle duplicates
        ts_dict: dict[Timestamp, float] = {}

        for i, entry in enumerate(parsed):
            # Validate entry structure
            if not isinstance(entry, dict):
                raise ValueError(
                    f"Entry {i}: expected object, got {type(entry).__name__}"
                )

            # Extract required fields
            if "timestamp" not in entry:
                raise ValueError(f"Entry {i}: missing required field 'timestamp'")
            if "value" not in entry:
                raise ValueError(f"Entry {i}: missing required field 'value'")

            timestamp_str = entry["timestamp"]
            value_raw = entry["value"]

            # Parse timestamp
            if not isinstance(timestamp_str, str):
                raise ValueError(
                    f"Entry {i}: 'timestamp' must be a string, got {type(timestamp_str).__name__}"
                )

            try:
                # Handle "Z" suffix for UTC (not supported by fromisoformat in some Python versions)
                if timestamp_str.endswith("Z"):
                    timestamp_str = timestamp_str[:-1] + "+00:00"
                ts = datetime.fromisoformat(timestamp_str)
            except ValueError as e:
                raise ValueError(
                    f"Entry {i}: invalid timestamp format '{entry['timestamp']}': {e}"
                ) from e

            # Parse value
            try:
                value = float(value_raw)
            except (ValueError, TypeError) as e:
                raise TypeError(
                    f"Entry {i}: 'value' must be numeric, got {type(value_raw).__name__}"
                ) from e

            # Handle duplicates
            if ts in ts_dict:
                if on_duplicate == "sum":
                    ts_dict[ts] += value
                elif on_duplicate == "first":
                    # Keep existing value (do nothing)
                    pass
                elif on_duplicate == "last":
                    ts_dict[ts] = value
                elif on_duplicate == "error":
                    raise ValueError(
                        f"Entry {i}: duplicate timestamp '{entry['timestamp']}' found. "
                        f"Use on_duplicate='sum', 'first', or 'last' to handle duplicates."
                    )
                else:
                    raise ValueError(f"Invalid on_duplicate mode: {on_duplicate}")
            else:
                ts_dict[ts] = value

        return cls(ts_dict, tz=tz)

    # ---- selection / cleaning ----

    def filter(
        self, *, start: Optional[Timestamp] = None, end: Optional[Timestamp] = None
    ) -> TimeSeries:
        """Filter by inclusive time range.

        Parameters
        ----------
        start:
            Keep timestamps >= start.
        end:
            Keep timestamps <= end.
        """
        filtered_data: dict[Timestamp, float] = {}

        for ts, value in self._sorted_items:
            # Check start bound
            if start is not None and ts < start:
                continue
            # Check end bound
            if end is not None and ts > end:
                continue
            filtered_data[ts] = value

        return TimeSeries(filtered_data, tz=self._tz)

    def clip(
        self, *, min: Optional[float] = None, max: Optional[float] = None
    ) -> TimeSeries:
        """Clip values to [min, max], where either bound can be None."""
        clipped_data: dict[Timestamp, float] = {}

        for ts, value in self._sorted_items:
            clipped_value = value

            # Apply min bound
            if min is not None and clipped_value < min:
                clipped_value = min

            # Apply max bound
            if max is not None and clipped_value > max:
                clipped_value = max

            clipped_data[ts] = clipped_value

        return TimeSeries(clipped_data, tz=self._tz)

    # ---- repr ----

    def __repr__(self) -> str:
        # Metadata line
        if self._tz is not None:
            header = f"TimeSeries(tz='{self._tz}', length={len(self)})"
        else:
            header = f"TimeSeries(length={len(self)})"

        # Empty series
        if len(self) == 0:
            return header

        # Determine items to display
        if len(self) <= 6:
            items_to_show = self._sorted_items
            truncated = False
        else:
            items_to_show = self._sorted_items[:3] + self._sorted_items[-3:]
            truncated = True

        # Format data lines
        lines = [header]
        for i, (ts, value) in enumerate(items_to_show):
            # Insert ellipsis after first 3 items if truncated
            if truncated and i == 3:
                lines.append("...")

            ts_str = ts.isoformat()
            value_str = f"{value:.4f}"
            lines.append(f"{ts_str}    {value_str}")

        return "\n".join(lines)


# ---- Aggregate ----


class Aggregate:
    """
    An aggregated time series with associated aggregation period.

    This class represents time series data that has been aggregated into buckets
    (e.g., daily, weekly, monthly, or yearly). It always has an associated
    aggregation period.

    Create an Aggregate by passing a TimeSeries and aggregation parameters.

    Immutability
    - This object should be treated as immutable. Methods return new Aggregate objects.
    - The `data` property returns a copy (implementation detail) to prevent mutation.

    Re-aggregation
    - Aggregates can be re-aggregated to the same period with different aggregation functions.
    - Aggregates can be downsampled (e.g., daily → weekly, weekly → monthly).
    - Aggregates cannot be upsampled (information loss); create a new Aggregate from TimeSeries instead.
    """

    def __init__(
        self,
        data: "TimeSeries",
        period: CalendarPeriod,
        *,
        func: AggFunc = AggFunc.SUM,
    ) -> None:
        """
        Parameters
        ----------
        data:
            TimeSeries containing raw time series data to aggregate.
        period:
            The aggregation period ("Y", "M", "W", "D").
        func:
            Aggregation method to apply:
            - "sum":    Sum of values in the bucket.
            - "mean":   Average of values in the bucket.
            - "min":    Minimum value in the bucket.
            - "max":    Maximum value in the bucket.
            - "median": Median value in the bucket.
            - "count":  Number of values in the bucket.
            - "first":  First value in the bucket (chronologically).
            - "last":   Last value in the bucket (chronologically).
            - "streak": Count of consecutive non-empty buckets immediately
                        before this one.
            - "gap":    Count of consecutive empty buckets immediately before
                        this one.
            - "cumsum": Cumulative sum up to and including this bucket
                        (requires exactly one value per bucket).
            - "diff":   Difference from the previous bucket (requires exactly
                        one value per bucket).
        """
        self._period = period

        # Group values by bucket
        buckets: dict[Timestamp, list[float]] = defaultdict(list)

        for ts, value in data.items():
            bucket_key = _get_bucket_key(ts, period)
            buckets[bucket_key].append(value)

        self._data: dict[Timestamp, float] = {}

        # Handle STREAK and GAP aggregations
        if func == AggFunc.STREAK or func == AggFunc.GAP:
            sorted_buckets = sorted(buckets.keys())

            for i, bucket_key in enumerate(sorted_buckets):
                if func == AggFunc.STREAK:
                    # Count consecutive buckets before this one
                    streak_count = 0
                    current = bucket_key

                    # Walk backwards
                    for j in range(i - 1, -1, -1):
                        prev_bucket = sorted_buckets[j]
                        # Calculate what the previous bucket should be
                        expected_prev = _prev_bucket(current, period)

                        if prev_bucket == expected_prev:
                            streak_count += 1
                            current = prev_bucket
                        else:
                            # Gap found, stop counting
                            break

                    self._data[bucket_key] = float(streak_count)
                else:  # Agg.GAP
                    # Count missing buckets immediately before this one
                    gap_count = 0
                    if i > 0:
                        prev_bucket = sorted_buckets[i - 1]
                        current_bucket = bucket_key
                        # Count how many buckets should exist between prev and current
                        temp = prev_bucket
                        while True:
                            temp = _next_bucket(temp, period)
                            if temp == current_bucket:
                                break
                            gap_count += 1

                    self._data[bucket_key] = float(gap_count)

        # Handle CUMSUM and DIFF aggregation
        elif func == AggFunc.CUMSUM or func == AggFunc.DIFF:
            previous = 0.0 if func == AggFunc.CUMSUM else None
            for bucket_key in sorted(buckets.keys()):
                values = buckets[bucket_key]
                if len(values) != 1:
                    # Refuse the temptation to guess
                    raise ValueError(
                        f"{func} aggregation requires exactly one value per "
                        f"bucket, but bucket {bucket_key} has {len(values)} "
                        "values. Use another aggregation method first."
                    )

                if func == AggFunc.CUMSUM:
                    assert previous is not None  # type narrowing
                    previous += values[0]
                    self._data[bucket_key] = previous
                else:  # agg == Agg.DIFF
                    self._data[bucket_key] = (
                        values[0] - previous if previous is not None else float("nan")
                    )
                    previous = values[0]

        # Apply standard aggregations
        else:
            for bucket_key, values in buckets.items():
                if func == AggFunc.SUM:
                    self._data[bucket_key] = sum(values)
                elif func == AggFunc.MEAN:
                    self._data[bucket_key] = sum(values) / len(values)
                elif func == AggFunc.MIN:
                    self._data[bucket_key] = min(values)
                elif func == AggFunc.MAX:
                    self._data[bucket_key] = max(values)
                elif func == AggFunc.MEDIAN:
                    self._data[bucket_key] = median(values)
                elif func == AggFunc.COUNT:
                    self._data[bucket_key] = float(len(values))
                elif func == AggFunc.FIRST:
                    self._data[bucket_key] = values[0]
                elif func == AggFunc.LAST:
                    self._data[bucket_key] = values[-1]

        # Precompute sorted items for efficient access in chronological order
        self._sorted_items = sorted(self._data.items())

    # ---- basic accessors ----

    @property
    def agg_period(self) -> CalendarPeriod:
        """Aggregation period for this aggregate ("Y", "M", "W", or "D")."""
        return self._period

    @property
    def data(self) -> dict[Timestamp, float]:
        """A (shallow) copy of the underlying mapping.

        Keys are timestamps. Values are floats.
        """
        return self._data.copy()

    @property
    def index(self) -> list[Timestamp]:
        """Sorted timestamps."""
        return [ts for ts, _ in self._sorted_items]

    @property
    def values(self) -> list[float]:
        """Values corresponding to `index` order."""
        return [val for _, val in self._sorted_items]

    def items(self) -> Iterable[tuple[Timestamp, float]]:
        """Iterate over (timestamp, value) pairs in chronological order."""
        return iter(self._sorted_items)

    def __len__(self) -> int:
        return len(self._data)

    # ---- aggregation / resampling ----

    def aggregate(
        self,
        period: Optional[CalendarPeriod] = None,
        *,
        func: AggFunc = AggFunc.SUM,
    ) -> Aggregate:
        """Aggregate or re-aggregate values into time buckets.

        This method supports:
        - Same-period re-aggregation: Apply a different aggregation function
          to the same bucket size (e.g., daily SUM → daily CUMSUM).
        - Downsampling: Aggregate to a coarser period (e.g., daily → weekly).
        - Upsampling is NOT supported and will raise ValueError.

        Parameters
        ----------
        period:
            Target resampling period: "Y" year, "M" month, "W" week, "D" day.
            If not provided, reuses the current aggregation period.
        func:
            Aggregation method to apply:
            - "sum":    Sum of values in the bucket.
            - "mean":   Average of values in the bucket.
            - "min":    Minimum value in the bucket.
            - "max":    Maximum value in the bucket.
            - "median": Median value in the bucket.
            - "count":  Number of values in the bucket.
            - "first":  First value in the bucket (chronologically).
            - "last":   Last value in the bucket (chronologically).
            - "streak": Count of consecutive non-empty buckets immediately
                        before this one.
            - "gap":    Count of consecutive empty buckets immediately before
                        this one.
            - "cumsum": Cumulative sum up to and including this bucket
                        (requires exactly one value per bucket).
            - "diff":   Difference from the previous bucket (requires exactly
                        one value per bucket).

        Returns
        -------
        Aggregate:
            A new Aggregate keyed by bucket start timestamps:
            - Y: Jan 1 00:00 of that year
            - M: first day 00:00 of that month
            - W (ISO): Monday 00:00 of that ISO week (week-year aware)
            - D: 00:00 of that day

        Raises
        ------
        ValueError:
            If attempting to upsample (e.g., weekly → daily), which would
            require raw data. Create a new Aggregate from TimeSeries instead.
        """
        # Use current period if not specified
        if period is None:
            period = self._period

        # Define period hierarchy (finer to coarser)
        period_order = {"D": 0, "W": 1, "M": 2, "Y": 3}

        current_level = period_order.get(self._period, -1)
        target_level = period_order.get(period, -1)

        # Check if this is valid downsampling or same-period re-aggregation
        if target_level < current_level:
            # Attempting to upsample (e.g., monthly → weekly)
            raise ValueError(
                f"Cannot upsample from '{self._period}' to '{period}'. "
                f"Upsampling requires raw data. Create a new Aggregate from TimeSeries instead."
            )

        # Convert current data to TimeSeries and create new Aggregate
        ts_dict = TimeSeries(self._data)
        return Aggregate(ts_dict, period, func=func)

    def to_yearly(self, agg: AggFunc = AggFunc.SUM) -> Aggregate:
        """Convenience alias for aggregate("Y", agg=...)."""
        return self.aggregate("Y", func=agg)

    def to_monthly(self, agg: AggFunc = AggFunc.SUM) -> Aggregate:
        """Convenience alias for aggregate("M", agg=...)."""
        return self.aggregate("M", func=agg)

    def to_weekly(self, agg: AggFunc = AggFunc.SUM) -> Aggregate:
        """Convenience alias for aggregate("W", agg=...)."""
        return self.aggregate("W", func=agg)

    # ---- repr ----

    def __repr__(self) -> str:
        # Metadata line
        header = f"Aggregate(agg_period='{self._period}', length={len(self)})"

        # Empty aggregate
        if len(self) == 0:
            return header

        # Determine items to display
        if len(self) <= 6:
            items_to_show = self._sorted_items
            truncated = False
        else:
            items_to_show = self._sorted_items[:3] + self._sorted_items[-3:]
            truncated = True

        # Format data lines
        lines = [header]
        for i, (ts, value) in enumerate(items_to_show):
            # Insert ellipsis after first 3 items if truncated
            if truncated and i == 3:
                lines.append("...")

            ts_str = ts.isoformat()
            value_str = f"{value:.4f}"
            lines.append(f"{ts_str}    {value_str}")

        return "\n".join(lines)
