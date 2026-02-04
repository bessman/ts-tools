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

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import (
    Any,
    Iterable,
    Literal,
    Mapping,
    MutableMapping,
    Optional,
    Sequence,
)
from warnings import warn
import zoneinfo
from zoneinfo import ZoneInfo

try:
    import matplotlib.pyplot as plt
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
MutableTimeSeriesDict = MutableMapping[Timestamp, float]

Rule = Literal["Y", "M", "W"]  # Year, Month, ISO Week
FillMode = Literal["none", "ffill"] | float | int

AlignMode = Literal["exact", "nearest", "backfill", "ffill"]
LagSpec = int | str  # int = periods; str = calendar/relative e.g. "7D", "1M", "1Y"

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


class WeekAnchor(str, Enum):
    """
    Week definition to use for weekly bucketing.

    ISO: Weeks start Monday and are numbered according to ISO-8601; the "week-year"
    can differ from the calendar year around New Year.
    """

    ISO = "iso"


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

        # Sort by timestamp
        self._sorted_items = sorted(self._data.items(), key=lambda x: x[0])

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

    def sort(self) -> Series:
        """Return a new series with timestamps sorted chronologically."""
        raise NotImplementedError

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
        raise NotImplementedError

    def clip(
        self, *, min: Optional[float] = None, max: Optional[float] = None
    ) -> Series:
        """Clip values to [min, max], where either bound can be None."""
        raise NotImplementedError

    # ---- resampling / bucketing ----

    def resample(
        self,
        rule: Rule,
        *,
        agg: Agg = Agg.SUM,
        week: WeekAnchor = WeekAnchor.ISO,
        fill: FillMode = "none",
    ) -> Series:
        """
        Aggregate values into calendar buckets.

        Parameters
        ----------
        rule:
            "Y" year, "M" month, "W" week, "D" day.
        agg:
            Aggregation to apply to values that fall within the same bucket.
        week:
            Week definition. Currently only ISO is supported.
        fill:
            How to handle missing buckets after aggregation.
            - "none" (default): only output buckets that exist in the input.
            - numeric: output missing buckets as that constant.
            - "ffill": forward-fill aggregated bucket values (requires bucket ordering).

        Returns
        -------
        Series:
            A new series keyed by bucket start timestamps:
            - Y: Jan 1 00:00 of that year in the series timezone
            - M: first day 00:00 of that month
            - W (ISO): Monday 00:00 of that ISO week (week-year aware)
            - D: day 00:00 of that day
        """
        from collections import defaultdict
        from statistics import median

        # Group values by bucket
        buckets: dict[Timestamp, list[float]] = defaultdict(list)

        for ts, value in self._sorted_items:
            bucket_key = self._get_bucket_key(ts, rule, week)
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

        # Handle fill
        if fill != "none":
            result = self._apply_fill(result, fill, rule)

        return Series(result, tz=self._tz)

    def _get_bucket_key(self, ts: Timestamp, rule: Rule, week: WeekAnchor) -> Timestamp:
        """Compute bucket start timestamp for a given timestamp and rule."""
        tz_info = ts.tzinfo

        if rule == "Y":
            # Year: Jan 1 00:00 of that year
            return datetime(ts.year, 1, 1, tzinfo=tz_info)
        elif rule == "M":
            # Month: first day 00:00 of that month
            return datetime(ts.year, ts.month, 1, tzinfo=tz_info)
        elif rule == "W":
            # ISO Week: Monday 00:00 of that ISO week
            if week != WeekAnchor.ISO:
                raise ValueError(f"Unsupported week anchor: {week}")
            # Get ISO calendar (year, week, day_of_week)
            iso_year, iso_week, _ = ts.isocalendar()
            # Find the Monday of that ISO week
            # Create a date for Jan 4 of the ISO year (guaranteed to be in week 1)
            jan_4 = datetime(iso_year, 1, 4, tzinfo=tz_info)
            # Find the Monday of week 1
            jan_4_iso = jan_4.isocalendar()
            days_to_monday = jan_4_iso[2] - 1  # day_of_week is 1-7 (Mon-Sun)
            week_1_monday = jan_4 - __import__("datetime").timedelta(
                days=days_to_monday
            )
            # Add weeks to get to the target week
            target_monday = week_1_monday + __import__("datetime").timedelta(
                weeks=iso_week - 1
            )
            return target_monday
        elif rule == "D":
            # Day: 00:00 of that day
            return datetime(ts.year, ts.month, ts.day, tzinfo=tz_info)
        else:
            raise ValueError(f"Unsupported rule: {rule}")

    def _apply_fill(
        self, data: dict[Timestamp, float], fill: FillMode, rule: Rule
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
            if rule == "Y":
                # Next year
                current = datetime(current.year + 1, 1, 1, tzinfo=current.tzinfo)
            elif rule == "M":
                # Next month
                if current.month == 12:
                    current = datetime(current.year + 1, 1, 1, tzinfo=current.tzinfo)
                else:
                    current = datetime(
                        current.year, current.month + 1, 1, tzinfo=current.tzinfo
                    )
            elif rule == "W":
                # Next ISO week (7 days)
                current = current + __import__("datetime").timedelta(days=7)
            elif rule == "D":
                # Next day
                current = current + __import__("datetime").timedelta(days=1)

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

    def to_yearly(self, agg: Agg = Agg.SUM, *, fill: FillMode = "none") -> Series:
        """Convenience alias for resample("Y", ...)."""
        return self.resample("Y", agg=agg, fill=fill)

    def to_monthly(self, agg: Agg = Agg.SUM, *, fill: FillMode = "none") -> Series:
        """Convenience alias for resample("M", ...)."""
        return self.resample("M", agg=agg, fill=fill)

    def to_weekly(
        self,
        agg: Agg = Agg.SUM,
        *,
        week: WeekAnchor = WeekAnchor.ISO,
        fill: FillMode = "none",
    ) -> Series:
        """Convenience alias for resample("W", ...)."""
        return self.resample("W", agg=agg, week=week, fill=fill)

    # ---- transforms: cumsum / diff ----

    def cumsum(
        self, *, start: float = 0.0, sort: bool = True, by: Optional[Rule] = None
    ) -> Series:
        """
        Cumulative sum over time.

        Parameters
        ----------
        start:
            Initial offset added before the first element.
        sort:
            If True, operate in chronological order (recommended).
        by:
            If provided ("Y"/"M"/"W"/"D"), reset the cumulative sum at each bucket boundary.

        Returns
        -------
        Series:
            Same timestamps as input, values replaced by cumulative sums.
        """
        raise NotImplementedError

    def diff(
        self,
        *,
        periods: int = 1,
        lag: Optional[LagSpec] = None,
        align: AlignMode = "exact",
        tolerance: Optional[str] = None,
        sort: bool = True,
    ) -> Series:
        """
        Differences over time: value[t] - value[t-lag].

        Two modes
        ---------
        1) periods-based (default):
           - Provide `periods=N` and leave `lag=None`.
           - Computes difference to the Nth previous observation in chronological order.

        2) time-based:
           - Provide `lag` as a string (e.g. "7D", "1M", "1Y") and ignore `periods`.
           - For each timestamp t, finds a matching/eligible timestamp near (t - lag)
             according to `align`.

        Parameters
        ----------
        periods:
            Observation lag when `lag is None`.
        lag:
            Time lag spec. Supported forms (implementation-defined):
            - "ND" days, "NW" weeks, "NM" months, "NY" years.
        align:
            Matching strategy for time-based diffs:
            - "exact": require exact timestamp match.
            - "nearest": match nearest timestamp within `tolerance`.
            - "backfill": choose the next timestamp >= target.
            - "ffill": choose the previous timestamp <= target.
        tolerance:
            Only used for align="nearest". String like "1D".
        sort:
            If True, operate in chronological order.

        Returns
        -------
        Series:
            Same timestamps as input, values replaced by diffs. Missing diffs (no match)
            should be omitted or represented as NaN depending on design choice.
        """
        raise NotImplementedError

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
        raise NotImplementedError

    def plot_cumsum(
        self, *, ax: Axes | None = None, start: float = 0.0, **kwargs: Any
    ) -> Axes:
        """Plot cumulative sum of the series."""
        raise NotImplementedError

    def plot_diff(
        self, *, ax: Axes | None = None, periods: int = 1, **kwargs: Any
    ) -> Axes:
        """Plot first differences of the series (periods-based)."""
        raise NotImplementedError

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
        Shared plot options (title/labels/kind). For kind="bar", implementation should
        define layout (grouped bars, stacked, etc.) or reject unsupported combinations.
    **kwargs:
        Forwarded to underlying plot calls.

    Returns
    -------
    matplotlib.axes.Axes
    """
    raise NotImplementedError
