"""
ts_tools: Convenience utilities for time series data.

Assumptions
- Input data is a mapping of datetime.datetime -> float.
- Primary operations: bucket aggregation (Y/M/ISO-W), cumulative sums, diffs, plotting.

Design goals
- Small, explicit API.
- Immutable-ish transformations: operations return new Series objects.
- Deterministic time handling: sorting, timezone normalization options.
"""

from __future__ import annotations

__version__ = "0.1.0"

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
import json
from typing import (
    Any,
    Iterable,
    Literal,
    Mapping,
    Optional,
    Sequence,
    TextIO,
)
from statistics import median
from warnings import warn
import zoneinfo
from zoneinfo import ZoneInfo

try:
    from matplotlib.axes import Axes
except ImportError:
    PLOTTING_AVAILABLE = False
else:
    PLOTTING_AVAILABLE = True

try:
    ZoneInfo("UTC")
except zoneinfo.ZoneInfoNotFoundError:
    IANA_TIMEZONE_SUPPORT = False
else:
    IANA_TIMEZONE_SUPPORT = True

# ---- Public type aliases ----

Timestamp = datetime
TimeSeriesDict = Mapping[Timestamp, float]

CalendarPeriod = Literal["Y", "M", "W", "D"]  # Year, Month, Week, Day
FillMode = Literal["none", "ffill"] | float | int
DuplicateMode = Literal["sum", "first", "last", "error"]

# ---- Enums / configuration ----


class Agg(str, Enum):
    """Aggregation function to apply when resampling into buckets."""

    SUM = "sum"
    MEAN = "mean"
    MIN = "min"
    MAX = "max"
    MEDIAN = "median"
    COUNT = "count"
    FIRST = "first"
    LAST = "last"


@dataclass(frozen=True, slots=True)
class PlotOptions:
    """
    Options controlling plotting behavior.

    This is intentionally minimal; callers can also pass arbitrary kwargs that are
    forwarded to the underlying matplotlib call.
    """

    title: Optional[str] = None
    ylabel: Optional[str] = None
    xlabel: Optional[str] = None
    kind: Literal["line", "bar"] = "line"
    marker: Optional[str] = "o"


# ---- Series ----


class Series:
    """
    A low-frequency time series: mapping datetime -> float.

    Notes on time handling
    - If tz is provided, timestamps are normalized to that timezone.
      - If timestamps are naive: they are interpreted as being in tz (no conversion).
      - If timestamps are aware: they are converted to tz.
    - If tz is None, timestamps are used as-is (mixing naive and aware is discouraged).
    - Internal ordering is chronological by timestamp (stable sort).

    Immutability
    - This object should be treated as immutable. Methods return new Series objects.
    - The `data` property returns a copy (implementation detail) to prevent mutation.
    """

    def __init__(self, data: TimeSeriesDict, *, tz: Optional[str] = None) -> None:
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

    @classmethod
    def from_json(
        cls,
        data: str | TextIO,
        *,
        tz: Optional[str] = None,
        on_duplicate: DuplicateMode = "sum",
    ) -> Series:
        """
        Load time series from JSON data.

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
            Applied to timestamps as described in Series.__init__.
        on_duplicate:
            How to handle duplicate timestamps:
            - "sum": Add values together (default, useful for additive metrics).
            - "first": Keep the first occurrence.
            - "last": Keep the last occurrence.
            - "error": Raise ValueError if duplicates are found.

        Returns
        -------
        Series:
            A new Series object with the loaded data.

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
        >>> series = Series.from_json(json_str, tz="UTC")

        From file:
        >>> with open("data.json") as f:
        ...     series = Series.from_json(f, tz="UTC")

        Handle duplicates by summing:
        >>> json_str = '''[
        ...     {"timestamp": "2025-12-19T06:07:11Z", "value": 5},
        ...     {"timestamp": "2025-12-19T06:07:11Z", "value": 3}
        ... ]'''
        >>> series = Series.from_json(json_str, on_duplicate="sum")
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

    # ---- basic accessors ----

    @property
    def tz(self) -> Optional[str]:
        """Timezone configured for this series (IANA name) or None."""
        return self._tz

    @property
    def data(self) -> dict[Timestamp, float]:
        """
        A (shallow) copy of the underlying mapping.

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

    # ---- selection / cleaning ----

    def filter(
        self, *, start: Optional[Timestamp] = None, end: Optional[Timestamp] = None
    ) -> Series:
        """
        Filter by inclusive time range.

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

        return Series(filtered_data, tz=self._tz)

    def clip(
        self, *, min: Optional[float] = None, max: Optional[float] = None
    ) -> Series:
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

        return Series(clipped_data, tz=self._tz)

    # ---- resampling / bucketing ----

    def resample(
        self,
        period: CalendarPeriod,
        *,
        agg: Agg = Agg.SUM,
    ) -> Series:
        """
        Aggregate values into calendar buckets.

        Parameters
        ----------
        period:
            "Y" year, "M" month, "W" week, "D" day.
        agg:
            Aggregation to apply to values that fall within the same bucket.

        Returns
        -------
        Series:
            A new series keyed by bucket start timestamps:
            - Y: Jan 1 00:00 of that year in the series timezone
            - M: first day 00:00 of that month
            - W (ISO): Monday 00:00 of that ISO week (week-year aware)
            - D: day 00:00 of that day
        """
        # Group values by bucket
        buckets: dict[Timestamp, list[float]] = defaultdict(list)

        for ts, value in self._sorted_items:
            bucket_key = self._get_bucket_key(ts, period)
            buckets[bucket_key].append(value)

        # Apply aggregation
        result: dict[Timestamp, float] = {}
        for bucket_key, values in buckets.items():
            if agg == Agg.SUM:
                result[bucket_key] = sum(values)
            elif agg == Agg.MEAN:
                result[bucket_key] = sum(values) / len(values)
            elif agg == Agg.MIN:
                result[bucket_key] = min(values)
            elif agg == Agg.MAX:
                result[bucket_key] = max(values)
            elif agg == Agg.MEDIAN:
                result[bucket_key] = median(values)
            elif agg == Agg.COUNT:
                result[bucket_key] = float(len(values))
            elif agg == Agg.FIRST:
                result[bucket_key] = values[0]
            elif agg == Agg.LAST:
                result[bucket_key] = values[-1]

        return Series(result, tz=self._tz)

    def _get_bucket_key(self, ts: Timestamp, period: CalendarPeriod) -> Timestamp:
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

    def _apply_fill(
        self, data: dict[Timestamp, float], fill: FillMode, period: CalendarPeriod
    ) -> dict[Timestamp, float]:
        """Apply fill strategy to bucket data."""
        if not data:
            return data

        # Sort buckets chronologically
        sorted_buckets = sorted(data.items())
        min_bucket = sorted_buckets[0][0]
        max_bucket = sorted_buckets[-1][0]

        # Generate all buckets in the range
        all_buckets = []
        current = min_bucket
        while current <= max_bucket:
            all_buckets.append(current)
            # Move to next bucket
            if period == "Y":
                # Next year
                current = datetime(current.year + 1, 1, 1, tzinfo=current.tzinfo)
            elif period == "M":
                # Next month
                if current.month == 12:
                    current = datetime(current.year + 1, 1, 1, tzinfo=current.tzinfo)
                else:
                    current = datetime(
                        current.year, current.month + 1, 1, tzinfo=current.tzinfo
                    )
            elif period == "W":
                # Next week
                current = current + timedelta(days=7)
            elif period == "D":
                # Next day
                current = current + timedelta(days=1)

        # Fill missing buckets
        result: dict[Timestamp, float] = {}
        if isinstance(fill, (int, float)):
            # Numeric fill: use the constant value for missing buckets
            for bucket in all_buckets:
                result[bucket] = data.get(bucket, float(fill))
        elif fill == "ffill":
            # Forward fill: propagate last seen value
            last_value = None
            for bucket in all_buckets:
                if bucket in data:
                    last_value = data[bucket]
                    result[bucket] = last_value
                elif last_value is not None:
                    result[bucket] = last_value
                # If no previous value exists, skip this bucket
        else:
            # Should not reach here, but return data as-is
            result = data

        return result

    def fill(
        self,
        mode: FillMode,
        *,
        period: CalendarPeriod,
    ) -> Series:
        """
        Add missing dates in a time series.

        Parameters
        ----------
        mode:
            How to add missing dates:
            - "none": no filling, return series as-is.
            - numeric (int or float): add missing dates with this constant value.
            - "ffill": forward-fill from the last seen value.
        period:
            Period ("Y"/"M"/"W"/"D") used to determine spacing.

        Returns
        -------
        Series:
            A new series with added dates.
        """
        if mode == "none":
            return Series(self._data, tz=self._tz)

        result = self._apply_fill(self._data, mode, period)
        return Series(result, tz=self._tz)

    def to_yearly(self, agg: Agg = Agg.SUM) -> Series:
        """Convenience alias for resample("Y", agg=...)."""
        return self.resample("Y", agg=agg)

    def to_monthly(self, agg: Agg = Agg.SUM) -> Series:
        """Convenience alias for resample("M", agg=...)."""
        return self.resample("M", agg=agg)

    def to_weekly(self, agg: Agg = Agg.SUM) -> Series:
        """Convenience alias for resample("W", agg=...)."""
        return self.resample("W", agg=agg)

    # ---- transforms: cumsum / diff ----

    def cumsum(
        self, *, start: float = 0.0, by: Optional[CalendarPeriod] = None
    ) -> Series:
        """
        Cumulative sum over time.

        Parameters
        ----------
        start:
            Initial offset added before the first element.
        by:
            If provided ("Y"/"M"/"W"/"D"), reset the cumulative sum at each bucket boundary.

        Returns
        -------
        Series:
            Same timestamps as input, values replaced by cumulative sums.
        """
        if len(self) == 0:
            return Series({}, tz=self._tz)

        items = list(self._data.items())
        result: dict[Timestamp, float] = {}

        if by is None:
            # Simple cumulative sum across entire series
            cumulative = start
            for ts, value in items:
                cumulative += value
                result[ts] = cumulative
        else:
            # Cumulative sum with bucket-based resets
            cumulative = start
            current_bucket = None

            for ts, value in items:
                bucket_key = self._get_bucket_key(ts, by)

                # Reset cumulative sum if we've moved to a new bucket
                if current_bucket is None:
                    current_bucket = bucket_key
                elif bucket_key != current_bucket:
                    cumulative = start
                    current_bucket = bucket_key

                cumulative += value
                result[ts] = cumulative

        return Series(result, tz=self._tz)

    def diff(self, *, periods: int = 1) -> Series:
        """
        Compute differences over time.

        Parameters
        ----------
        periods:
            Number of periods to shift for calculating difference.
            Default is 1 (difference from previous value).

        Returns
        -------
        Series:
            A new series with the same timestamps. The first `periods` values
            will be NaN (represented as None and excluded from the result).
            Each subsequent value is the difference: value[i] - value[i-periods].
        """
        if periods < 1:
            raise ValueError("periods must be >= 1")

        if len(self) == 0:
            return Series({}, tz=self._tz)

        if periods >= len(self):
            # Not enough data points to compute any differences
            return Series({}, tz=self._tz)

        result: dict[Timestamp, float] = {}

        # Compute differences starting from index `periods`
        for i in range(periods, len(self._sorted_items)):
            ts_current, val_current = self._sorted_items[i]
            _, val_previous = self._sorted_items[i - periods]
            result[ts_current] = val_current - val_previous

        return Series(result, tz=self._tz)

    # ---- Data frequency statistics ----

    def streaks(self, period: CalendarPeriod) -> tuple[timedelta, ...]:
        """
        Calculate periods of consecutive data presence for the given period.

        Timedeltas are computed from actual timestamps in the original data,
        not from resampled bucket boundaries.

        Parameters
        ----------
        period:
            Resampling period ("Y", "M", "W", "D") to determine bucket granularity.

        Returns
        -------
        tuple[timedelta, ...]:
            A tuple of timedeltas, each representing the duration from the first
            to the last actual timestamp in an uninterrupted sequence of buckets.
            A streak of one bucket has a timedelta of 0.
            Empty tuple if the series is empty.

        Examples
        --------
        >>> # Series with Monday data in weeks 1, 2, 3, then Sunday in week 5, Tuesday in week 6
        >>> series.streaks("W")
        (timedelta(days=14), timedelta(days=2))  # Mon->Mon 2 weeks, Sun->Tue next week
        """
        if len(self) == 0:
            return tuple()

        # Build a map from bucket to original timestamps in that bucket
        bucket_to_timestamps: dict[Timestamp, list[Timestamp]] = defaultdict(list)
        for ts in self.index:
            bucket_key = self._get_bucket_key(ts, period)
            bucket_to_timestamps[bucket_key].append(ts)

        # Sort buckets
        sorted_buckets = sorted(bucket_to_timestamps.keys())
        if len(sorted_buckets) == 0:
            return tuple()

        # Find consecutive runs of buckets and calculate streaks from actual data
        streaks_list: list[timedelta] = []
        streak_buckets = [sorted_buckets[0]]

        for i in range(1, len(sorted_buckets)):
            current_bucket = sorted_buckets[i]
            prev_bucket = sorted_buckets[i - 1]
            expected_next = self._next_bucket(prev_bucket, period)

            if current_bucket == expected_next:
                # Continue the streak
                streak_buckets.append(current_bucket)
            else:
                # Streak ended, calculate duration from actual timestamps
                first_bucket = streak_buckets[0]
                last_bucket = streak_buckets[-1]
                first_timestamp = min(bucket_to_timestamps[first_bucket])
                last_timestamp = max(bucket_to_timestamps[last_bucket])
                duration = last_timestamp - first_timestamp
                streaks_list.append(duration)

                # Start new streak
                streak_buckets = [current_bucket]

        # Record the final streak
        first_bucket = streak_buckets[0]
        last_bucket = streak_buckets[-1]
        first_timestamp = min(bucket_to_timestamps[first_bucket])
        last_timestamp = max(bucket_to_timestamps[last_bucket])
        duration = last_timestamp - first_timestamp
        streaks_list.append(duration)

        return tuple(streaks_list)

    def gaps(self, period: CalendarPeriod) -> tuple[timedelta, ...]:
        """
        Calculate periods of missing data for the given period.

        Timedeltas are computed from actual timestamps in the original data,
        not from resampled bucket boundaries.

        Parameters
        ----------
        period:
            Resampling period ("Y", "M", "W", "D") to determine bucket granularity.

        Returns
        -------
        tuple[timedelta, ...]:
            A tuple of timedeltas, each representing the duration from the last
            actual timestamp before a gap to the first actual timestamp after it.
            Only gaps between the first and last data points are considered.
            Empty tuple if there are no gaps or the series is empty.

        Examples
        --------
        >>> # Monday data in weeks 1, 2, 3, gap in week 4, then Sunday in week 5
        >>> series.gaps("W")
        (timedelta(days=20),)  # Monday in week 3 to Sunday in week 5
        """
        if len(self) == 0:
            return tuple()

        # Build a map from bucket to original timestamps in that bucket
        bucket_to_timestamps: dict[Timestamp, list[Timestamp]] = defaultdict(list)
        for ts in self.index:
            bucket_key = self._get_bucket_key(ts, period)
            bucket_to_timestamps[bucket_key].append(ts)

        # Sort buckets
        sorted_buckets = sorted(bucket_to_timestamps.keys())
        if len(sorted_buckets) <= 1:
            # Need at least 2 data points to have gaps
            return tuple()

        # Find gaps between consecutive data points
        gaps_list: list[timedelta] = []

        for i in range(len(sorted_buckets) - 1):
            current_bucket = sorted_buckets[i]
            next_bucket = sorted_buckets[i + 1]
            expected_next = self._next_bucket(current_bucket, period)

            # If next data bucket is not consecutive, there's a gap
            if next_bucket != expected_next:
                # Find last timestamp in current bucket and first in next bucket
                last_timestamp_before_gap = max(bucket_to_timestamps[current_bucket])
                first_timestamp_after_gap = min(bucket_to_timestamps[next_bucket])
                duration = first_timestamp_after_gap - last_timestamp_before_gap
                gaps_list.append(duration)

        return tuple(gaps_list)

    def _next_bucket(self, bucket: Timestamp, period: CalendarPeriod) -> Timestamp:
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

    # ---- plotting ----

    def plot(
        self,
        *,
        ax: Axes | None = None,
        options: Optional[PlotOptions] = None,
        **kwargs: Any,
    ) -> Axes:
        """
        Plot the series using matplotlib.

        Parameters
        ----------
        ax:
            Existing matplotlib Axes to draw into. If None, create a new figure/axes.
        options:
            High-level plot options (title, labels, kind).
        **kwargs:
            Forwarded to matplotlib plotting call (e.g., linewidth).

        Returns
        -------
        matplotlib.axes.Axes
        """
        if not PLOTTING_AVAILABLE:
            raise ImportError(
                "Plotting requires matplotlib. Install it with: pip install matplotlib"
            )

        import matplotlib.pyplot as plt

        # Create axes if not provided
        if ax is None:
            _, ax = plt.subplots()

        # Use default options if not provided
        if options is None:
            options = PlotOptions()

        # Get data
        x = self.index
        y = self.values

        # Plot based on kind
        if options.kind == "line":
            ax.plot(x, y, marker=options.marker, **kwargs)
        elif options.kind == "bar":
            ax.bar(x, y, **kwargs)
        else:
            raise ValueError(f"Unsupported plot kind: {options.kind}")

        # Apply options
        if options.title is not None:
            ax.set_title(options.title)
        if options.ylabel is not None:
            ax.set_ylabel(options.ylabel)
        if options.xlabel is not None:
            ax.set_xlabel(options.xlabel)

        return ax

    def plot_buckets(
        self,
        periods: Sequence[CalendarPeriod],
        *,
        agg: Agg = Agg.SUM,
        ax: Axes | None = None,
        options: Optional[PlotOptions] = None,
        labels: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> Axes:
        """
        Plot the series resampled at multiple time granularities as overlapping bars.

        Each period produces a separate resampled series displayed as bars with widths
        matching the actual time period (1 day, 7 days, variable months/years).
        Bars overlap with transparency and z-ordering for visual clarity.

        Parameters
        ----------
        periods:
            Sequence of resampling periods ("Y", "M", "W", "D").
        agg:
            Aggregation function to apply when resampling.
        ax:
            Existing matplotlib Axes to draw into. If None, create a new figure/axes.
        options:
            High-level plot options (title, labels). The 'kind' field is ignored
            (always creates bar charts).
        labels:
            Optional labels for each resampled series (same length as `periods`).
            If None, automatic labels like "Daily (D)" are generated.
        **kwargs:
            Forwarded to matplotlib bar() calls. Useful for controlling appearance
            (e.g., alpha, edgecolor). Note: automatic alpha and zorder are applied
            per period unless overridden.

        Returns
        -------
        matplotlib.axes.Axes
        """
        if not PLOTTING_AVAILABLE:
            raise ImportError(
                "Plotting requires matplotlib. Install it with: pip install matplotlib"
            )

        import matplotlib.pyplot as plt
        from matplotlib.dates import date2num

        # Validate inputs
        if not periods:
            raise ValueError("At least one period is required")

        if labels is not None and len(labels) != len(periods):
            raise ValueError(
                f"Number of labels ({len(labels)}) must match number of periods ({len(periods)})"
            )

        # Create axes if not provided
        if ax is None:
            _, ax = plt.subplots()

        # Use default options if not provided
        if options is None:
            options = PlotOptions()

        # Generate automatic labels if not provided
        if labels is None:
            period_names = {
                "Y": "Yearly",
                "M": "Monthly",
                "W": "Weekly",
                "D": "Daily",
            }
            labels = [
                f"{period_names.get(period, period)} ({period})" for period in periods
            ]

        # Define period ordering (coarsest to finest) and default styling
        period_order = {"Y": 0, "M": 1, "W": 2, "D": 3}
        period_alpha = {"Y": 0.4, "M": 0.5, "W": 0.7, "D": 0.8}

        # Sort periods by coarseness (widest bars first) with original indices
        periods_with_indices = sorted(
            enumerate(periods), key=lambda x: period_order.get(x[1], 999)
        )

        # Resample and plot each period
        for plot_index, (original_index, period) in enumerate(periods_with_indices):
            # Resample series for this period
            resampled = self.resample(period, agg=agg)

            # Skip if no data
            if len(resampled) == 0:
                continue

            # Get timestamps and values
            timestamps = resampled.index
            values = resampled.values

            # Convert timestamps to matplotlib date numbers
            x_positions = date2num(timestamps)

            # Calculate bar widths for this period
            if period == "D":
                # Fixed width: 1 day
                widths = [1.0] * len(timestamps)
            elif period == "W":
                # Fixed width: 7 days
                widths = [7.0] * len(timestamps)
            elif period in ("M", "Y"):
                # Variable width: calculate actual duration of each bucket
                widths = []
                for i, ts in enumerate(timestamps):
                    # Calculate next bucket boundary
                    if period == "M":
                        # Next month
                        if ts.month == 12:
                            next_ts = datetime(ts.year + 1, 1, 1, tzinfo=ts.tzinfo)
                        else:
                            next_ts = datetime(
                                ts.year, ts.month + 1, 1, tzinfo=ts.tzinfo
                            )
                    else:  # period == "Y"
                        # Next year
                        next_ts = datetime(ts.year + 1, 1, 1, tzinfo=ts.tzinfo)

                    # Width is the duration in days
                    duration = (next_ts - ts).days
                    widths.append(float(duration))
            else:
                # Fallback for unknown periods
                widths = [1.0] * len(timestamps)

            # Prepare kwargs for this series
            bar_kwargs = kwargs.copy()

            # Apply automatic alpha if not specified
            if "alpha" not in bar_kwargs:
                bar_kwargs["alpha"] = period_alpha.get(period, 0.6)

            # Apply automatic zorder (finer granularity on top)
            if "zorder" not in bar_kwargs:
                bar_kwargs["zorder"] = plot_index + 1

            # Add edge colors for clarity if not specified
            if "edgecolor" not in bar_kwargs:
                bar_kwargs["edgecolor"] = "black"
            if "linewidth" not in bar_kwargs:
                bar_kwargs["linewidth"] = 0.5

            # Plot bars with appropriate label
            # Use align='edge' so bars start at x_positions instead of being centered
            ax.bar(
                x_positions,
                values,
                width=widths,
                align="edge",
                label=labels[original_index],
                **bar_kwargs,
            )

        # Apply options
        if options.title is not None:
            ax.set_title(options.title)
        if options.ylabel is not None:
            ax.set_ylabel(options.ylabel)
        if options.xlabel is not None:
            ax.set_xlabel(options.xlabel)

        # Add legend
        ax.legend()

        # Format x-axis as dates
        ax.xaxis_date()

        return ax

    # ---- repr ----

    def __repr__(self) -> str:
        # Metadata line
        if self._tz is not None:
            header = f"Series(tz='{self._tz}', length={len(self)})"
        else:
            header = f"Series(length={len(self)})"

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


# ---- Free functions ----


def plot_many(
    series: Sequence[Series],
    *,
    labels: Optional[Sequence[str]] = None,
    ax: Axes | None = None,
    options: Optional[PlotOptions] = None,
    **kwargs: Any,
) -> Axes:
    """
    Plot multiple Series onto a single matplotlib Axes.

    Parameters
    ----------
    series:
        Sequence of Series to plot.
    labels:
        Optional labels (same length as `series`) used for legend entries.
    ax:
        Existing Axes or None to create a new one.
    options:
        Shared plot options (title/labels/kind). For kind="bar", creates grouped
        bar charts with series displayed side-by-side. Missing timestamps are
        filled with 0.
    **kwargs:
        Forwarded to underlying plot calls.

    Returns
    -------
    matplotlib.axes.Axes
    """
    if not PLOTTING_AVAILABLE:
        raise ImportError(
            "Plotting requires matplotlib. Install it with: pip install matplotlib"
        )

    import matplotlib.pyplot as plt

    # Validate inputs
    if not series:
        raise ValueError("At least one series is required")

    if labels is not None and len(labels) != len(series):
        raise ValueError(
            f"Number of labels ({len(labels)}) must match number of series ({len(series)})"
        )

    # Create axes if not provided
    if ax is None:
        _, ax = plt.subplots()

    # Use default options if not provided
    if options is None:
        options = PlotOptions()

    # Plot each series
    if options.kind == "line":
        # Line plots: straightforward, just plot each series
        for i, s in enumerate(series):
            x = s.index
            y = s.values
            label = labels[i] if labels is not None else None
            ax.plot(x, y, marker=options.marker, label=label, **kwargs)

    elif options.kind == "bar":
        # Bar plots: create grouped bars
        import numpy as np
        from matplotlib.dates import date2num

        # Collect all unique timestamps across all series
        all_timestamps = sorted(set(ts for s in series for ts in s.index))
        n_series = len(series)

        # Convert timestamps to matplotlib date numbers for positioning
        x_base = date2num(all_timestamps)

        # Calculate bar width in date units
        if len(all_timestamps) > 1:
            # Use the minimum gap between timestamps as reference
            gaps = [x_base[i + 1] - x_base[i] for i in range(len(x_base) - 1)]
            min_gap = min(gaps)
            bar_width = min_gap * 0.8 / n_series
        else:
            # Single timestamp - use arbitrary width
            bar_width = 0.8 / n_series

        for i, s in enumerate(series):
            # Map series data to all timestamps (missing values become 0)
            data_dict = s.data
            y = [data_dict.get(ts, 0.0) for ts in all_timestamps]

            # Calculate x positions for this series (offset from base position)
            x_offset = (i - n_series / 2 + 0.5) * bar_width
            x_positions = x_base + x_offset

            label = labels[i] if labels is not None else None
            ax.bar(x_positions, y, bar_width, label=label, **kwargs)

    else:
        raise ValueError(f"Unsupported plot kind: {options.kind}")

    # Apply shared options
    if options.title is not None:
        ax.set_title(options.title)
    if options.ylabel is not None:
        ax.set_ylabel(options.ylabel)
    if options.xlabel is not None:
        ax.set_xlabel(options.xlabel)

    # Add legend if labels were provided
    if labels is not None:
        ax.legend()

    return ax
