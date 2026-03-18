from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional, Sequence

from .types import AggFunc, CalendarPeriod
from .series import Aggregate

try:
    from matplotlib.axes import Axes
except ImportError:
    PLOTTING_AVAILABLE = False
else:
    PLOTTING_AVAILABLE = True


@dataclass
class PlotConfig:
    """Configuration for a specific plot type."""

    period_alpha: dict[str, float]
    plot_func_name: (
        str  # Name of the matplotlib plotting method ('bar', 'plot', 'scatter', 'step')
    )
    default_kwargs: dict[str, Any]  # Default kwargs to apply
    period_metric: dict[str, float] | None = (
        None  # Optional period-specific metric (linewidth, size, etc.)
    )
    metric_kwarg_names: tuple[
        str, ...
    ] = ()  # Names of kwargs for the metric (e.g., ('linewidth', 'lw'))
    calculate_widths: bool = False  # Whether to calculate bar widths


def _calculate_bar_widths(
    period: CalendarPeriod, timestamps: Sequence[datetime]
) -> list[float]:
    """Calculate bar widths for a given period and timestamps.

    Parameters
    ----------
    period:
        The resampling period ("Y", "M", "W", "D").
    timestamps:
        The timestamps for which to calculate widths.

    Returns
    -------
    list[float]:
        List of widths in days for each timestamp.
    """
    if period == "D":
        # Fixed width: 1 day
        return [1.0] * len(timestamps)
    elif period == "W":
        # Fixed width: 7 days
        return [7.0] * len(timestamps)
    elif period in ("M", "Y"):
        # Variable width: calculate actual duration of each bucket
        widths = []
        for ts in timestamps:
            # Calculate next bucket boundary
            if period == "M":
                # Next month
                if ts.month == 12:
                    next_ts = datetime(ts.year + 1, 1, 1, tzinfo=ts.tzinfo)
                else:
                    next_ts = datetime(ts.year, ts.month + 1, 1, tzinfo=ts.tzinfo)
            else:  # period == "Y"
                # Next year
                next_ts = datetime(ts.year + 1, 1, 1, tzinfo=ts.tzinfo)

            # Width is the duration in days
            duration = (next_ts - ts).days
            widths.append(float(duration))
        return widths
    else:
        # Fallback for unknown periods
        return [1.0] * len(timestamps)


def _prepare_multiperiod_plot(
    aggregate: "Aggregate",
    periods: Optional[Sequence[CalendarPeriod]],
    func: AggFunc,
    ax: Axes | None,
    labels: Optional[Sequence[str]],
) -> tuple[Axes, list[tuple[int, CalendarPeriod, "Aggregate", str]]]:
    """Helper function to prepare data for multi-period plots.

    Parameters
    ----------
    aggregate:
        The Aggregate instance to prepare for plotting.
    periods:
        Sequence of resampling periods ("Y", "M", "W", "D"), or None to use
        the aggregate's existing aggregation period.
    func:
        Aggregation function to apply when resampling.
    ax:
        Existing matplotlib Axes to draw into. If None, create a new figure/axes.
    labels:
        Optional labels for each resampled aggregate (same length as `periods`).

    Returns
    -------
    tuple:
        - Axes: The matplotlib axes to plot into
        - list: Prepared plot data as tuples of (plot_index, period, resampled_aggregate, label)
               sorted by period coarseness (coarsest first)
    """
    if not PLOTTING_AVAILABLE:
        raise ImportError(
            "Plotting requires matplotlib. Install it with: pip install matplotlib"
        )

    import matplotlib.pyplot as plt

    # If periods is None, use the aggregation's period
    if periods is None:
        periods = [aggregate.agg_period]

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
        labels = [f"{period_names.get(period, period)}" for period in periods]

    # Define period ordering (coarsest to finest)
    period_order = {"Y": 0, "M": 1, "W": 2, "D": 3}

    # Sort periods by coarseness with original indices, then resample
    periods_with_indices = sorted(
        enumerate(periods), key=lambda x: period_order.get(x[1], 999)
    )

    prepared_data = []
    for plot_index, (original_index, period) in enumerate(periods_with_indices):
        # Resample aggregate for this period
        resampled = aggregate.aggregate(period, func=func)

        # Skip if no data
        if len(resampled) == 0:
            continue

        prepared_data.append((plot_index, period, resampled, labels[original_index]))

    return ax, prepared_data


def _execute_multiperiod_plot(
    aggregate: "Aggregate",
    periods: Optional[Sequence[CalendarPeriod]],
    func: AggFunc,
    ax: Axes | None,
    labels: Optional[Sequence[str]],
    reuse_y: bool,
    plot_config: PlotConfig,
    **kwargs: Any,
) -> list[Axes]:
    """Generic function to execute multi-period plots with configurable plot type.

    Parameters
    ----------
    aggregate:
        The Aggregate instance to plot.
    periods:
        Sequence of resampling periods ("Y", "M", "W", "D"), or None to use
        the aggregate's existing aggregation period.
    func:
        Aggregation function to apply when resampling.
    ax:
        Existing matplotlib Axes to draw into. If None, create a new figure/axes.
    labels:
        Optional labels for each resampled aggregate (same length as `periods`).
    reuse_y:
        If True, plot on the primary y-axis. If False, create a secondary y-axis.
    plot_config:
        Configuration object specifying plot type and styling.
    **kwargs:
        Forwarded to matplotlib plotting calls.

    Returns
    -------
    list[Axes]:
        List of axes used (either [ax] or [ax, ax_secondary]).
    """
    # Prepare plot data using helper
    ax, prepared_data = _prepare_multiperiod_plot(aggregate, periods, func, ax, labels)

    from matplotlib.dates import date2num

    # Create secondary axis if requested
    if not reuse_y:
        ax_secondary = ax.twinx()
        target_ax = ax_secondary
    else:
        ax_secondary = None
        target_ax = ax

    # Plot each period
    for plot_index, period, resampled, label in prepared_data:
        # Get timestamps and values
        timestamps = resampled.index
        values = resampled.values

        # Convert timestamps to matplotlib date numbers
        x_positions = date2num(timestamps)  # type: ignore[no-untyped-call]

        # Prepare kwargs for this aggregate
        plot_kwargs = kwargs.copy()

        # Apply automatic alpha if not specified
        if "alpha" not in plot_kwargs:
            plot_kwargs["alpha"] = plot_config.period_alpha.get(period, 0.8)

        # Apply period-specific metric if available (linewidth, size, etc.)
        if plot_config.period_metric is not None and plot_config.metric_kwarg_names:
            # Check if none of the metric kwarg names are already specified
            if not any(name in plot_kwargs for name in plot_config.metric_kwarg_names):
                # Use the first kwarg name as the canonical one
                plot_kwargs[plot_config.metric_kwarg_names[0]] = (
                    plot_config.period_metric.get(
                        period, list(plot_config.period_metric.values())[0]
                    )
                )

        # Apply automatic zorder (finer granularity on top)
        if "zorder" not in plot_kwargs:
            plot_kwargs["zorder"] = plot_index + 1

        # Apply default kwargs for this plot type
        for key, value in plot_config.default_kwargs.items():
            if key not in plot_kwargs:
                plot_kwargs[key] = value

        # Get the plotting function from target_ax
        plot_func = getattr(target_ax, plot_config.plot_func_name)

        # Call the appropriate plotting function
        if plot_config.calculate_widths:
            # Bar plots need width calculation
            widths = _calculate_bar_widths(period, timestamps)
            plot_func(
                x_positions,
                values,
                width=widths,
                align="edge",
                label=label,
                **plot_kwargs,
            )
        else:
            # Line, scatter, and step plots
            plot_func(x_positions, values, label=label, **plot_kwargs)

    # Add legend (merge if using secondary axis)
    if not reuse_y:
        # Combine legends from both axes
        assert ax_secondary is not None  # Type narrowing for mypy
        lines_primary, labels_primary = ax.get_legend_handles_labels()
        lines_secondary, labels_secondary = ax_secondary.get_legend_handles_labels()
        ax.legend(lines_primary + lines_secondary, labels_primary + labels_secondary)
    else:
        target_ax.legend()

    # Format x-axis as dates (only on primary axis, since x-axis is shared)
    ax.xaxis_date()

    # Return list of axes
    if not reuse_y:
        assert ax_secondary is not None  # Type narrowing for mypy
        return [ax, ax_secondary]
    else:
        return [ax]


# Plot type configurations
BAR_CONFIG = PlotConfig(
    period_alpha={"Y": 0.4, "M": 0.5, "W": 0.7, "D": 0.8},
    plot_func_name="bar",
    default_kwargs={"edgecolor": "black", "linewidth": 0.5},
    calculate_widths=True,
)

LINE_CONFIG = PlotConfig(
    period_alpha={"Y": 0.6, "M": 0.7, "W": 0.85, "D": 1.0},
    plot_func_name="plot",
    default_kwargs={},
    period_metric={"Y": 3.0, "M": 2.5, "W": 2.0, "D": 1.5},
    metric_kwarg_names=("linewidth", "lw"),
)

SCATTER_CONFIG = PlotConfig(
    period_alpha={"Y": 0.6, "M": 0.7, "W": 0.85, "D": 1.0},
    plot_func_name="scatter",
    default_kwargs={"edgecolors": "black", "linewidths": 0.5},
    period_metric={"Y": 200, "M": 150, "W": 100, "D": 50},
    metric_kwarg_names=("s",),
)

STEP_CONFIG = PlotConfig(
    period_alpha={"Y": 0.6, "M": 0.7, "W": 0.85, "D": 1.0},
    plot_func_name="step",
    default_kwargs={"where": "post"},
    period_metric={"Y": 3.0, "M": 2.5, "W": 2.0, "D": 1.5},
    metric_kwarg_names=("linewidth", "lw"),
)


def plot_bar(
    aggregate: "Aggregate",
    periods: Optional[Sequence[CalendarPeriod]] = None,
    *,
    func: AggFunc = AggFunc.SUM,
    ax: Axes | None = None,
    labels: Optional[Sequence[str]] = None,
    reuse_y: bool = True,
    **kwargs: Any,
) -> list[Axes]:
    """
    Plot the aggregate resampled at multiple time granularities as overlapping bars.

    Each period produces a separate resampled aggregate displayed as bars with widths
    matching the actual time period (1 day, 7 days, variable months/years).
    Bars overlap with transparency and z-ordering for visual clarity.

    Parameters
    ----------
    aggregate:
        The Aggregate instance to plot.
    periods:
        Sequence of resampling periods ("Y", "M", "W", "D").
        If None, uses the aggregate's existing aggregation period.
    func:
        Aggregation function to apply when resampling.
    ax:
        Existing matplotlib Axes to draw into. If None, create a new figure/axes.
    labels:
        Optional labels for each resampled aggregate (same length as `periods`).
        If None, automatic labels like "Daily (D)" are generated.
    reuse_y:
        If True (default), plot on the primary y-axis. If False, create a secondary
        y-axis via twinx() and plot there. Useful for displaying data with different
        scales. Note: If ax=None, a primary axis is created but data goes on secondary.
    **kwargs:
        Forwarded to matplotlib bar() calls. Useful for controlling appearance
        (e.g., alpha, edgecolor). Note: automatic alpha and zorder are applied
        per period unless overridden.

    Returns
    -------
    list[matplotlib.axes.Axes]
        List of axes used:
        - [ax] if reuse_y=True (default): data plotted on primary axis
        - [ax, ax_secondary] if reuse_y=False: data plotted on secondary axis
        Note: If ax=None and reuse_y=False, returns newly created primary axis
        (empty) and secondary axis (with data).
    """
    return _execute_multiperiod_plot(
        aggregate, periods, func, ax, labels, reuse_y, BAR_CONFIG, **kwargs
    )


def plot_line(
    aggregate: "Aggregate",
    periods: Optional[Sequence[CalendarPeriod]] = None,
    *,
    func: AggFunc = AggFunc.SUM,
    ax: Axes | None = None,
    labels: Optional[Sequence[str]] = None,
    reuse_y: bool = True,
    **kwargs: Any,
) -> list[Axes]:
    """
    Plot the aggregate resampled at multiple time granularities as line plots.

    Each period produces a separate resampled aggregate displayed as a line.
    Lines are layered with automatic styling for visual clarity.

    Parameters
    ----------
    aggregate:
        The Aggregate instance to plot.
    periods:
        Sequence of resampling periods ("Y", "M", "W", "D").
        If None, uses the aggregate's existing aggregation period.
    func:
        Aggregation function to apply when resampling.
    ax:
        Existing matplotlib Axes to draw into. If None, create a new figure/axes.
    labels:
        Optional labels for each resampled aggregate (same length as `periods`).
        If None, automatic labels like "Daily (D)" are generated.
    reuse_y:
        If True (default), plot on the primary y-axis. If False, create a secondary
        y-axis via twinx() and plot there. Useful for displaying data with different
        scales. Note: If ax=None, a primary axis is created but data goes on secondary.
    **kwargs:
        Forwarded to matplotlib plot() calls. Useful for controlling appearance
        (e.g., linewidth, linestyle, marker). Note: automatic alpha and zorder
        are applied per period unless overridden.

    Returns
    -------
    list[matplotlib.axes.Axes]
        List of axes used:
        - [ax] if reuse_y=True (default): data plotted on primary axis
        - [ax, ax_secondary] if reuse_y=False: data plotted on secondary axis
        Note: If ax=None and reuse_y=False, returns newly created primary axis
        (empty) and secondary axis (with data).
    """
    return _execute_multiperiod_plot(
        aggregate, periods, func, ax, labels, reuse_y, LINE_CONFIG, **kwargs
    )


def plot_scatter(
    aggregate: "Aggregate",
    periods: Optional[Sequence[CalendarPeriod]] = None,
    *,
    func: AggFunc = AggFunc.SUM,
    ax: Axes | None = None,
    labels: Optional[Sequence[str]] = None,
    reuse_y: bool = True,
    **kwargs: Any,
) -> list[Axes]:
    """
    Plot the aggregate resampled at multiple time granularities as scatter plots.

    Each period produces a separate resampled aggregate displayed as scatter points.
    Points are layered with automatic styling for visual clarity.

    Parameters
    ----------
    aggregate:
        The Aggregate instance to plot.
    periods:
        Sequence of resampling periods ("Y", "M", "W", "D").
        If None, uses the aggregate's existing aggregation period.
    func:
        Aggregation function to apply when resampling.
    ax:
        Existing matplotlib Axes to draw into. If None, create a new figure/axes.
    labels:
        Optional labels for each resampled aggregate (same length as `periods`).
        If None, automatic labels like "Daily (D)" are generated.
    reuse_y:
        If True (default), plot on the primary y-axis. If False, create a secondary
        y-axis via twinx() and plot there. Useful for displaying data with different
        scales. Note: If ax=None, a primary axis is created but data goes on secondary.
    **kwargs:
        Forwarded to matplotlib scatter() calls. Useful for controlling appearance
        (e.g., s (size), marker, edgecolors). Note: automatic alpha and zorder
        are applied per period unless overridden.

    Returns
    -------
    list[matplotlib.axes.Axes]
        List of axes used:
        - [ax] if reuse_y=True (default): data plotted on primary axis
        - [ax, ax_secondary] if reuse_y=False: data plotted on secondary axis
        Note: If ax=None and reuse_y=False, returns newly created primary axis
        (empty) and secondary axis (with data).
    """
    return _execute_multiperiod_plot(
        aggregate, periods, func, ax, labels, reuse_y, SCATTER_CONFIG, **kwargs
    )


def plot_step(
    aggregate: "Aggregate",
    periods: Optional[Sequence[CalendarPeriod]] = None,
    *,
    func: AggFunc = AggFunc.SUM,
    ax: Axes | None = None,
    labels: Optional[Sequence[str]] = None,
    reuse_y: bool = True,
    **kwargs: Any,
) -> list[Axes]:
    """
    Plot the aggregate resampled at multiple time granularities as step plots.

    Each period produces a separate resampled aggregate displayed as a step plot.
    Step plots are useful for showing constant values between timestamps.
    Steps are layered with automatic styling for visual clarity.

    Parameters
    ----------
    aggregate:
        The Aggregate instance to plot.
    periods:
        Sequence of resampling periods ("Y", "M", "W", "D").
        If None, uses the aggregate's existing aggregation period.
    func:
        Aggregation function to apply when resampling.
    ax:
        Existing matplotlib Axes to draw into. If None, create a new figure/axes.
    labels:
        Optional labels for each resampled aggregate (same length as `periods`).
        If None, automatic labels like "Daily (D)" are generated.
    reuse_y:
        If True (default), plot on the primary y-axis. If False, create a secondary
        y-axis via twinx() and plot there. Useful for displaying data with different
        scales. Note: If ax=None, a primary axis is created but data goes on secondary.
    **kwargs:
        Forwarded to matplotlib step() calls. Useful for controlling appearance
        (e.g., linewidth, linestyle, where). Note: automatic alpha and zorder
        are applied per period unless overridden. Default where="post".

    Returns
    -------
    list[matplotlib.axes.Axes]
        List of axes used:
        - [ax] if reuse_y=True (default): data plotted on primary axis
        - [ax, ax_secondary] if reuse_y=False: data plotted on secondary axis
        Note: If ax=None and reuse_y=False, returns newly created primary axis
        (empty) and secondary axis (with data).
    """
    return _execute_multiperiod_plot(
        aggregate, periods, func, ax, labels, reuse_y, STEP_CONFIG, **kwargs
    )
