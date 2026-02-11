"""ts_tools: Convenience utilities for low frequency time series data."""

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
    STREAK = "streak"
    GAP = "gap"
    CUMSUM = "cumsum"
    DIFF = "diff"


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

    # ---- selection / cleaning ----

    def filter(
        self, *, start: Optional[Timestamp] = None, end: Optional[Timestamp] = None
    ) -> Series:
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

    # ---- aggregation / resampling ----

    def aggregate(
        self,
        period: CalendarPeriod,
        *,
        agg: Agg = Agg.SUM,
    ) -> Series:
        """Aggregate values into resampled buckets.

        Parameters
        ----------
        period:
            Resampling period: "Y" year, "M" month, "W" week, "D" day.
        agg:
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
        Series:
            A new series keyed by bucket start timestamps:
            - Y: Jan 1 00:00 of that year in the series timezone
            - M: first day 00:00 of that month
            - W (ISO): Monday 00:00 of that ISO week (week-year aware)
            - D: 00:00 of that day
        """
        # Group values by bucket
        buckets: dict[Timestamp, list[float]] = defaultdict(list)

        for ts, value in self._sorted_items:
            bucket_key = self._get_bucket_key(ts, period)
            buckets[bucket_key].append(value)

        result: dict[Timestamp, float] = {}

        # Handle STREAK and GAP aggregations
        if agg == Agg.STREAK or agg == Agg.GAP:
            sorted_buckets = sorted(buckets.keys())

            for i, bucket_key in enumerate(sorted_buckets):
                if agg == Agg.STREAK:
                    # Count consecutive buckets before this one
                    streak_count = 0
                    current = bucket_key

                    # Walk backwards
                    for j in range(i - 1, -1, -1):
                        prev_bucket = sorted_buckets[j]
                        # Calculate what the previous bucket should be
                        expected_prev = self._prev_bucket(current, period)

                        if prev_bucket == expected_prev:
                            streak_count += 1
                            current = prev_bucket
                        else:
                            # Gap found, stop counting
                            break

                    result[bucket_key] = float(streak_count)
                else:  # Agg.GAP
                    # Count missing buckets immediately before this one
                    gap_count = 0
                    if i > 0:
                        prev_bucket = sorted_buckets[i - 1]
                        current_bucket = bucket_key
                        # Count how many buckets should exist between prev and current
                        temp = prev_bucket
                        while True:
                            temp = self._next_bucket(temp, period)
                            if temp == current_bucket:
                                break
                            gap_count += 1

                    result[bucket_key] = float(gap_count)

            return Series(result, tz=self._tz)

        # Handle CUMSUM and DIFF aggregation
        if agg == Agg.CUMSUM or agg == Agg.DIFF:
            result: dict[Timestamp, float] = {}
            previous = 0.0 if agg == Agg.CUMSUM else None
            for bucket_key, value in buckets.items():
                if len(value) != 1:
                    # Refuse the temptation to guess
                    raise ValueError(
                        f"{agg} aggregation requires exactly one value per "
                        f"bucket, but bucket {bucket_key} has {len(value)} "
                        "values. Use another aggregation method first."
                    )

                if agg == Agg.CUMSUM:
                    previous += value[0]
                    result[bucket_key] = previous
                else:  # agg == Agg.DIFF
                    result[bucket_key] = (
                        value[0] - previous if previous is not None else float("nan")
                    )
                    previous = value[0]
            return Series(result, tz=self._tz)

        # Apply standard aggregations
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

    def _prev_bucket(self, bucket: Timestamp, period: CalendarPeriod) -> Timestamp:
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

    def to_yearly(self, agg: Agg = Agg.SUM) -> Series:
        """Convenience alias for aggregate("Y", agg=...)."""
        return self.aggregate("Y", agg=agg)

    def to_monthly(self, agg: Agg = Agg.SUM) -> Series:
        """Convenience alias for aggregate("M", agg=...)."""
        return self.aggregate("M", agg=agg)

    def to_weekly(self, agg: Agg = Agg.SUM) -> Series:
        """Convenience alias for aggregate("W", agg=...)."""
        return self.aggregate("W", agg=agg)

    # ---- plotting ----

    def _prepare_multiperiod_plot(
        self,
        periods: Sequence[CalendarPeriod],
        agg: Agg,
        ax: Axes | None,
        labels: Optional[Sequence[str]],
    ) -> tuple[Axes, list[tuple[int, CalendarPeriod, Series, str]]]:
        """Helper method to prepare data for multi-period plots.

        Returns
        -------
        tuple:
            - Axes: The matplotlib axes to plot into
            - list: Prepared plot data as tuples of (plot_index, period, resampled_series, label)
                   sorted by period coarseness (coarsest first)
        """
        if not PLOTTING_AVAILABLE:
            raise ImportError(
                "Plotting requires matplotlib. Install it with: pip install matplotlib"
            )

        import matplotlib.pyplot as plt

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

        # Define period ordering (coarsest to finest)
        period_order = {"Y": 0, "M": 1, "W": 2, "D": 3}

        # Sort periods by coarseness with original indices, then resample
        periods_with_indices = sorted(
            enumerate(periods), key=lambda x: period_order.get(x[1], 999)
        )

        prepared_data = []
        for plot_index, (original_index, period) in enumerate(periods_with_indices):
            # Resample series for this period
            resampled = self.aggregate(period, agg=agg)

            # Skip if no data
            if len(resampled) == 0:
                continue

            prepared_data.append(
                (plot_index, period, resampled, labels[original_index])
            )

        return ax, prepared_data

    def plot_bar(
        self,
        periods: Sequence[CalendarPeriod],
        *,
        agg: Agg = Agg.SUM,
        ax: Axes | None = None,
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
        from matplotlib.dates import date2num

        # Prepare plot data using helper
        ax, prepared_data = self._prepare_multiperiod_plot(periods, agg, ax, labels)

        # Default styling for bars
        period_alpha = {"Y": 0.4, "M": 0.5, "W": 0.7, "D": 0.8}

        # Plot each period as bars
        for plot_index, period, resampled, label in prepared_data:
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
                label=label,
                **bar_kwargs,
            )

        # Add legend
        ax.legend()

        # Format x-axis as dates
        ax.xaxis_date()

        return ax

    def plot_line(
        self,
        periods: Sequence[CalendarPeriod],
        *,
        agg: Agg = Agg.SUM,
        ax: Axes | None = None,
        labels: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> Axes:
        """
        Plot the series resampled at multiple time granularities as line plots.

        Each period produces a separate resampled series displayed as a line.
        Lines are layered with automatic styling for visual clarity.

        Parameters
        ----------
        periods:
            Sequence of resampling periods ("Y", "M", "W", "D").
        agg:
            Aggregation function to apply when resampling.
        ax:
            Existing matplotlib Axes to draw into. If None, create a new figure/axes.
        labels:
            Optional labels for each resampled series (same length as `periods`).
            If None, automatic labels like "Daily (D)" are generated.
        **kwargs:
            Forwarded to matplotlib plot() calls. Useful for controlling appearance
            (e.g., linewidth, linestyle, marker). Note: automatic alpha and zorder
            are applied per period unless overridden.

        Returns
        -------
        matplotlib.axes.Axes
        """
        # Prepare plot data using helper
        ax, prepared_data = self._prepare_multiperiod_plot(periods, agg, ax, labels)

        # Default styling for lines
        period_alpha = {"Y": 0.6, "M": 0.7, "W": 0.85, "D": 1.0}
        period_linewidth = {"Y": 3.0, "M": 2.5, "W": 2.0, "D": 1.5}

        # Plot each period as a line
        for plot_index, period, resampled, label in prepared_data:
            # Get timestamps and values
            timestamps = resampled.index
            values = resampled.values

            # Prepare kwargs for this series
            line_kwargs = kwargs.copy()

            # Apply automatic alpha if not specified
            if "alpha" not in line_kwargs:
                line_kwargs["alpha"] = period_alpha.get(period, 0.8)

            # Apply automatic linewidth if not specified
            if "linewidth" not in line_kwargs and "lw" not in line_kwargs:
                line_kwargs["linewidth"] = period_linewidth.get(period, 2.0)

            # Apply automatic zorder (finer granularity on top)
            if "zorder" not in line_kwargs:
                line_kwargs["zorder"] = plot_index + 1

            # Plot line with appropriate label
            ax.plot(timestamps, values, label=label, **line_kwargs)

        # Add legend
        ax.legend()

        # Format x-axis as dates
        ax.xaxis_date()

        return ax

    def plot_scatter(
        self,
        periods: Sequence[CalendarPeriod],
        *,
        agg: Agg = Agg.SUM,
        ax: Axes | None = None,
        labels: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> Axes:
        """
        Plot the series resampled at multiple time granularities as scatter plots.

        Each period produces a separate resampled series displayed as scatter points.
        Points are layered with automatic styling for visual clarity.

        Parameters
        ----------
        periods:
            Sequence of resampling periods ("Y", "M", "W", "D").
        agg:
            Aggregation function to apply when resampling.
        ax:
            Existing matplotlib Axes to draw into. If None, create a new figure/axes.
        labels:
            Optional labels for each resampled series (same length as `periods`).
            If None, automatic labels like "Daily (D)" are generated.
        **kwargs:
            Forwarded to matplotlib scatter() calls. Useful for controlling appearance
            (e.g., s (size), marker, edgecolors). Note: automatic alpha and zorder
            are applied per period unless overridden.

        Returns
        -------
        matplotlib.axes.Axes
        """
        # Prepare plot data using helper
        ax, prepared_data = self._prepare_multiperiod_plot(periods, agg, ax, labels)

        # Default styling for scatter
        period_alpha = {"Y": 0.6, "M": 0.7, "W": 0.85, "D": 1.0}
        period_size = {"Y": 200, "M": 150, "W": 100, "D": 50}

        # Plot each period as scatter points
        for plot_index, period, resampled, label in prepared_data:
            # Get timestamps and values
            timestamps = resampled.index
            values = resampled.values

            # Prepare kwargs for this series
            scatter_kwargs = kwargs.copy()

            # Apply automatic alpha if not specified
            if "alpha" not in scatter_kwargs:
                scatter_kwargs["alpha"] = period_alpha.get(period, 0.8)

            # Apply automatic size if not specified
            if "s" not in scatter_kwargs:
                scatter_kwargs["s"] = period_size.get(period, 100)

            # Apply automatic zorder (finer granularity on top)
            if "zorder" not in scatter_kwargs:
                scatter_kwargs["zorder"] = plot_index + 1

            # Add edge colors for clarity if not specified
            if "edgecolors" not in scatter_kwargs:
                scatter_kwargs["edgecolors"] = "black"
            if "linewidths" not in scatter_kwargs:
                scatter_kwargs["linewidths"] = 0.5

            # Plot scatter with appropriate label
            ax.scatter(timestamps, values, label=label, **scatter_kwargs)

        # Add legend
        ax.legend()

        # Format x-axis as dates
        ax.xaxis_date()

        return ax

    def plot_step(
        self,
        periods: Sequence[CalendarPeriod],
        *,
        agg: Agg = Agg.SUM,
        ax: Axes | None = None,
        labels: Optional[Sequence[str]] = None,
        **kwargs: Any,
    ) -> Axes:
        """
        Plot the series resampled at multiple time granularities as step plots.

        Each period produces a separate resampled series displayed as a step plot.
        Step plots are useful for showing constant values between timestamps.
        Steps are layered with automatic styling for visual clarity.

        Parameters
        ----------
        periods:
            Sequence of resampling periods ("Y", "M", "W", "D").
        agg:
            Aggregation function to apply when resampling.
        ax:
            Existing matplotlib Axes to draw into. If None, create a new figure/axes.
        labels:
            Optional labels for each resampled series (same length as `periods`).
            If None, automatic labels like "Daily (D)" are generated.
        **kwargs:
            Forwarded to matplotlib step() calls. Useful for controlling appearance
            (e.g., linewidth, linestyle, where). Note: automatic alpha and zorder
            are applied per period unless overridden. Default where="post".

        Returns
        -------
        matplotlib.axes.Axes
        """
        # Prepare plot data using helper
        ax, prepared_data = self._prepare_multiperiod_plot(periods, agg, ax, labels)

        # Default styling for step plots
        period_alpha = {"Y": 0.6, "M": 0.7, "W": 0.85, "D": 1.0}
        period_linewidth = {"Y": 3.0, "M": 2.5, "W": 2.0, "D": 1.5}

        # Plot each period as a step plot
        for plot_index, period, resampled, label in prepared_data:
            # Get timestamps and values
            timestamps = resampled.index
            values = resampled.values

            # Prepare kwargs for this series
            step_kwargs = kwargs.copy()

            # Apply automatic alpha if not specified
            if "alpha" not in step_kwargs:
                step_kwargs["alpha"] = period_alpha.get(period, 0.8)

            # Apply automatic linewidth if not specified
            if "linewidth" not in step_kwargs and "lw" not in step_kwargs:
                step_kwargs["linewidth"] = period_linewidth.get(period, 2.0)

            # Apply automatic zorder (finer granularity on top)
            if "zorder" not in step_kwargs:
                step_kwargs["zorder"] = plot_index + 1

            # Default where="post" if not specified
            if "where" not in step_kwargs:
                step_kwargs["where"] = "post"

            # Plot step with appropriate label
            ax.step(timestamps, values, label=label, **step_kwargs)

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
