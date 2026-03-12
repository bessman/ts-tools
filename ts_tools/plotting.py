from __future__ import annotations

from datetime import datetime
from typing import Any, Optional, Sequence, TYPE_CHECKING

from .types import Agg, CalendarPeriod

if TYPE_CHECKING:
    from .series import Series

try:
    from matplotlib.axes import Axes
except ImportError:
    PLOTTING_AVAILABLE = False
else:
    PLOTTING_AVAILABLE = True


class SeriesPlottingMixin:
    """Mixin class providing plotting methods for ts_tools.Series."""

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
            labels = [f"{period_names.get(period, period)}" for period in periods]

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
        reuse_y: bool = True,
        **kwargs: Any,
    ) -> list[Axes]:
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
        reuse_y:
            If True (default), reuse the existing y-axis. If False, create a secondary
            y-axis via twinx(). Useful for displaying data with different scales.
        **kwargs:
            Forwarded to matplotlib bar() calls. Useful for controlling appearance
            (e.g., alpha, edgecolor). Note: automatic alpha and zorder are applied
            per period unless overridden.

        Returns
        -------
        list[matplotlib.axes.Axes]
            List of axes used. [ax] if reuse_y=True, [ax, ax_secondary] if False.
        """
        from matplotlib.dates import date2num

        # Prepare plot data using helper
        ax, prepared_data = self._prepare_multiperiod_plot(periods, agg, ax, labels)

        # Create secondary axis if requested
        if not reuse_y:
            ax_secondary = ax.twinx()
            target_ax = ax_secondary
        else:
            ax_secondary = None
            target_ax = ax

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
            target_ax.bar(
                x_positions,
                values,
                width=widths,
                align="edge",
                label=label,
                **bar_kwargs,
            )

        # Add legend (merge if using secondary axis)
        if not reuse_y:
            # Combine legends from both axes
            lines_primary, labels_primary = ax.get_legend_handles_labels()
            lines_secondary, labels_secondary = ax_secondary.get_legend_handles_labels()
            ax.legend(
                lines_primary + lines_secondary, labels_primary + labels_secondary
            )
        else:
            target_ax.legend()

        # Format x-axis as dates (only on primary axis, since x-axis is shared)
        ax.xaxis_date()

        # Return list of axes
        if not reuse_y:
            return [ax, ax_secondary]
        else:
            return [ax]

    def plot_line(
        self,
        periods: Sequence[CalendarPeriod],
        *,
        agg: Agg = Agg.SUM,
        ax: Axes | None = None,
        labels: Optional[Sequence[str]] = None,
        reuse_y: bool = True,
        **kwargs: Any,
    ) -> list[Axes]:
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
        reuse_y:
            If True (default), reuse the existing y-axis. If False, create a secondary
            y-axis via twinx(). Useful for displaying data with different scales.
        **kwargs:
            Forwarded to matplotlib plot() calls. Useful for controlling appearance
            (e.g., linewidth, linestyle, marker). Note: automatic alpha and zorder
            are applied per period unless overridden.

        Returns
        -------
        list[matplotlib.axes.Axes]
            List of axes used. [ax] if reuse_y=True, [ax, ax_secondary] if False.
        """
        # Prepare plot data using helper
        ax, prepared_data = self._prepare_multiperiod_plot(periods, agg, ax, labels)

        # Create secondary axis if requested
        if not reuse_y:
            ax_secondary = ax.twinx()
            target_ax = ax_secondary
        else:
            ax_secondary = None
            target_ax = ax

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
            target_ax.plot(timestamps, values, label=label, **line_kwargs)

        # Add legend (merge if using secondary axis)
        if not reuse_y:
            # Combine legends from both axes
            lines_primary, labels_primary = ax.get_legend_handles_labels()
            lines_secondary, labels_secondary = ax_secondary.get_legend_handles_labels()
            ax.legend(
                lines_primary + lines_secondary, labels_primary + labels_secondary
            )
        else:
            target_ax.legend()

        # Format x-axis as dates (only on primary axis, since x-axis is shared)
        ax.xaxis_date()

        # Return list of axes
        if not reuse_y:
            return [ax, ax_secondary]
        else:
            return [ax]

    def plot_scatter(
        self,
        periods: Sequence[CalendarPeriod],
        *,
        agg: Agg = Agg.SUM,
        ax: Axes | None = None,
        labels: Optional[Sequence[str]] = None,
        reuse_y: bool = True,
        **kwargs: Any,
    ) -> list[Axes]:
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
        reuse_y:
            If True (default), reuse the existing y-axis. If False, create a secondary
            y-axis via twinx(). Useful for displaying data with different scales.
        **kwargs:
            Forwarded to matplotlib scatter() calls. Useful for controlling appearance
            (e.g., s (size), marker, edgecolors). Note: automatic alpha and zorder
            are applied per period unless overridden.

        Returns
        -------
        list[matplotlib.axes.Axes]
            List of axes used. [ax] if reuse_y=True, [ax, ax_secondary] if False.
        """
        # Prepare plot data using helper
        ax, prepared_data = self._prepare_multiperiod_plot(periods, agg, ax, labels)

        # Create secondary axis if requested
        if not reuse_y:
            ax_secondary = ax.twinx()
            target_ax = ax_secondary
        else:
            ax_secondary = None
            target_ax = ax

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
            target_ax.scatter(timestamps, values, label=label, **scatter_kwargs)

        # Add legend (merge if using secondary axis)
        if not reuse_y:
            # Combine legends from both axes
            lines_primary, labels_primary = ax.get_legend_handles_labels()
            lines_secondary, labels_secondary = ax_secondary.get_legend_handles_labels()
            ax.legend(
                lines_primary + lines_secondary, labels_primary + labels_secondary
            )
        else:
            target_ax.legend()

        # Format x-axis as dates (only on primary axis, since x-axis is shared)
        ax.xaxis_date()

        # Return list of axes
        if not reuse_y:
            return [ax, ax_secondary]
        else:
            return [ax]

    def plot_step(
        self,
        periods: Sequence[CalendarPeriod],
        *,
        agg: Agg = Agg.SUM,
        ax: Axes | None = None,
        labels: Optional[Sequence[str]] = None,
        reuse_y: bool = True,
        **kwargs: Any,
    ) -> list[Axes]:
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
        reuse_y:
            If True (default), reuse the existing y-axis. If False, create a secondary
            y-axis via twinx(). Useful for displaying data with different scales.
        **kwargs:
            Forwarded to matplotlib step() calls. Useful for controlling appearance
            (e.g., linewidth, linestyle, where). Note: automatic alpha and zorder
            are applied per period unless overridden. Default where="post".

        Returns
        -------
        list[matplotlib.axes.Axes]
            List of axes used. [ax] if reuse_y=True, [ax, ax_secondary] if False.
        """
        # Prepare plot data using helper
        ax, prepared_data = self._prepare_multiperiod_plot(periods, agg, ax, labels)

        # Create secondary axis if requested
        if not reuse_y:
            ax_secondary = ax.twinx()
            target_ax = ax_secondary
        else:
            ax_secondary = None
            target_ax = ax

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
            target_ax.step(timestamps, values, label=label, **step_kwargs)

        # Add legend (merge if using secondary axis)
        if not reuse_y:
            # Combine legends from both axes
            lines_primary, labels_primary = ax.get_legend_handles_labels()
            lines_secondary, labels_secondary = ax_secondary.get_legend_handles_labels()
            ax.legend(
                lines_primary + lines_secondary, labels_primary + labels_secondary
            )
        else:
            target_ax.legend()

        # Format x-axis as dates (only on primary axis, since x-axis is shared)
        ax.xaxis_date()

        # Return list of axes
        if not reuse_y:
            return [ax, ax_secondary]
        else:
            return [ax]
