"""
Visual regression tests for ts_tools plotting module.

These tests use pytest-mpl to compare generated plots against baseline images.
To generate/update baseline images:
    pytest tests/test_plotting.py --mpl-generate-path=tests/baseline

To run visual regression tests:
    pytest tests/test_plotting.py --mpl

To generate an HTML summary of results:
    pytest tests/test_plotting.py --mpl --mpl-generate-summary=html
"""

import pytest
from datetime import datetime

from ts_tools import Series, Agg, plot_bar, plot_line, plot_scatter, plot_step

# Check if matplotlib is available
try:
    import matplotlib

    matplotlib.use("agg")  # Use non-interactive backend
    import matplotlib.pyplot as plt

    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

# Skip all tests if matplotlib is not available
pytestmark = pytest.mark.skipif(
    not MATPLOTLIB_AVAILABLE, reason="matplotlib not installed"
)


# ---- Fixtures ----


@pytest.fixture
def sample_data():
    """Sample data spanning 3 months for plotting tests."""
    return {
        datetime(2024, 1, 3): 13.0,
        datetime(2024, 1, 5): 10.0,
        datetime(2024, 1, 6): 2.0,
        datetime(2024, 1, 12): 15.0,
        datetime(2024, 1, 19): 8.0,
        datetime(2024, 1, 26): 20.0,
        datetime(2024, 2, 2): 12.0,
        datetime(2024, 2, 9): 18.0,
        datetime(2024, 2, 16): 14.0,
        datetime(2024, 2, 23): 22.0,
        datetime(2024, 3, 1): 16.0,
        datetime(2024, 3, 8): 19.0,
        datetime(2024, 3, 15): 11.0,
        datetime(2024, 3, 22): 25.0,
        datetime(2024, 3, 29): 13.0,
    }


@pytest.fixture
def weekly_data():
    """Data spanning multiple weeks for weekly bucketing tests."""
    return {
        datetime(2024, 1, 1, 10, 0): 5.0,  # Monday, Week 1
        datetime(2024, 1, 3, 14, 0): 10.0,  # Wednesday, Week 1
        datetime(2024, 1, 8, 9, 0): 15.0,  # Monday, Week 2
        datetime(2024, 1, 10, 11, 0): 20.0,  # Wednesday, Week 2
        datetime(2024, 1, 15, 8, 0): 25.0,  # Monday, Week 3
        datetime(2024, 1, 22, 12, 0): 30.0,  # Monday, Week 4
    }


# ---- Basic Tests for Each Plot Type ----


@pytest.mark.mpl_image_compare
def test_plot_bar_simple(sample_data):
    """Test simple bar plot with monthly aggregation."""
    series = Series(sample_data)
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_bar(series, periods=["M"], agg=Agg.SUM, ax=ax)
    return fig


@pytest.mark.mpl_image_compare
def test_plot_line_simple(weekly_data):
    """Test simple line plot with weekly aggregation."""
    series = Series(weekly_data)
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_line(series, periods=["W"], agg=Agg.SUM, ax=ax)
    return fig


@pytest.mark.mpl_image_compare
def test_plot_scatter_simple(sample_data):
    """Test simple scatter plot with daily aggregation."""
    series = Series(sample_data)
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_scatter(series, periods=["D"], agg=Agg.SUM, ax=ax)
    return fig


@pytest.mark.mpl_image_compare
def test_plot_step_simple(weekly_data):
    """Test simple step plot with weekly aggregation."""
    series = Series(weekly_data)
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_step(series, periods=["W"], agg=Agg.SUM, ax=ax)
    return fig


# ---- Multi-Period Overlay Tests ----


@pytest.mark.mpl_image_compare
def test_plot_bar_multiperiod(sample_data):
    """Test bar plot with multiple periods overlaid (D, W, M)."""
    series = Series(sample_data)
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_bar(series, periods=["D", "W", "M"], agg=Agg.SUM, ax=ax)
    return fig


@pytest.mark.mpl_image_compare
def test_plot_line_multiperiod(sample_data):
    """Test line plot with multiple periods overlaid (W, M)."""
    series = Series(sample_data)
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_line(series, periods=["W", "M"], agg=Agg.SUM, ax=ax)
    return fig


@pytest.mark.mpl_image_compare
def test_plot_scatter_multiperiod(sample_data):
    """Test scatter plot with multiple periods (D, W)."""
    series = Series(sample_data)
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_scatter(series, periods=["D", "W"], agg=Agg.SUM, ax=ax)
    return fig


@pytest.mark.mpl_image_compare
def test_plot_step_multiperiod(weekly_data):
    """Test step plot with multiple periods (W, M)."""
    series = Series(weekly_data)
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_step(series, periods=["W", "M"], agg=Agg.SUM, ax=ax)
    return fig


# ---- Secondary Axis Tests ----


@pytest.mark.mpl_image_compare
def test_plot_bar_secondary_axis(sample_data):
    """Test bar plot on secondary y-axis."""
    series = Series(sample_data)
    fig, ax_primary = plt.subplots(figsize=(10, 6))

    # Plot on secondary axis
    axes = plot_bar(series, periods=["W"], agg=Agg.SUM, ax=ax_primary, reuse_y=False)

    # Add some context to primary axis to show dual-axis functionality
    ax_primary.set_ylabel("Primary Axis")
    axes[1].set_ylabel("Secondary Axis (Weekly Sum)")

    return fig


@pytest.mark.mpl_image_compare
def test_plot_line_secondary_axis(sample_data):
    """Test line plot on secondary y-axis with primary axis content."""
    series = Series(sample_data)
    fig, ax_primary = plt.subplots(figsize=(10, 6))

    # Plot bars on primary axis
    plot_bar(series, periods=["D"], agg=Agg.SUM, ax=ax_primary, labels=["Daily"])

    # Plot line on secondary axis
    axes = plot_line(
        series,
        periods=["M"],
        agg=Agg.SUM,
        ax=ax_primary,
        reuse_y=False,
        labels=["Monthly"],
    )

    ax_primary.set_ylabel("Daily (bars)")
    axes[1].set_ylabel("Monthly (line)")

    return fig


# ---- Parameter Variation Tests ----


@pytest.mark.mpl_image_compare
def test_plot_bar_custom_labels(sample_data):
    """Test bar plot with custom labels."""
    series = Series(sample_data)
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_bar(
        series,
        periods=["D", "W", "M"],
        agg=Agg.SUM,
        ax=ax,
        labels=["Daily Total", "Weekly Total", "Monthly Total"],
    )
    return fig


@pytest.mark.mpl_image_compare
def test_plot_line_custom_kwargs(sample_data):
    """Test line plot with custom styling kwargs."""
    series = Series(sample_data)
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_line(
        series,
        periods=["W"],
        agg=Agg.SUM,
        ax=ax,
        linewidth=3,
        linestyle="--",
        color="red",
        marker="o",
    )
    return fig


@pytest.mark.mpl_image_compare
def test_plot_scatter_marker_size(sample_data):
    """Test scatter plot with custom marker size and style."""
    series = Series(sample_data)
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_scatter(
        series,
        periods=["D"],
        agg=Agg.SUM,
        ax=ax,
        s=150,  # Size
        marker="D",  # Diamond marker
        color="purple",
    )
    return fig


@pytest.mark.mpl_image_compare
def test_plot_step_where_param(weekly_data):
    """Test step plot with where='pre' parameter."""
    series = Series(weekly_data)
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_step(
        series,
        periods=["W"],
        agg=Agg.SUM,
        ax=ax,
        where="pre",  # Override default 'post'
    )
    return fig


# ---- Aggregation Function Tests ----


@pytest.mark.mpl_image_compare
def test_plot_bar_mean_aggregation(sample_data):
    """Test bar plot with MEAN aggregation."""
    series = Series(sample_data)
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_bar(series, periods=["M"], agg=Agg.MEAN, ax=ax, labels=["Monthly Average"])
    ax.set_ylabel("Average Value")
    return fig


@pytest.mark.mpl_image_compare
def test_plot_line_max_aggregation(weekly_data):
    """Test line plot with MAX aggregation."""
    series = Series(weekly_data)
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_line(series, periods=["W"], agg=Agg.MAX, ax=ax, labels=["Weekly Maximum"])
    ax.set_ylabel("Maximum Value")
    return fig


@pytest.mark.mpl_image_compare
def test_plot_scatter_min_aggregation(sample_data):
    """Test scatter plot with MIN aggregation."""
    series = Series(sample_data)
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_scatter(series, periods=["M"], agg=Agg.MIN, ax=ax, labels=["Monthly Minimum"])
    ax.set_ylabel("Minimum Value")
    return fig


# ---- Combined Real-World Example ----


@pytest.mark.mpl_image_compare
def test_plot_combined_realistic_example(sample_data):
    """Test realistic combined plot: bars + cumulative line on secondary axis."""
    series = Series(sample_data)

    # Create cumulative series
    cumulative_data = {}
    cumulative_sum = 0.0
    for ts in sorted(series.index):
        cumulative_sum += series.data[ts]
        cumulative_data[ts] = cumulative_sum
    cumulative_series = Series(cumulative_data)

    # Create figure with primary axis
    fig, ax_primary = plt.subplots(figsize=(12, 6))

    # Plot weekly bars on primary axis
    plot_bar(
        series,
        periods=["W"],
        agg=Agg.SUM,
        ax=ax_primary,
        labels=["Weekly Total"],
    )

    # Plot cumulative line on secondary axis
    axes = plot_line(
        cumulative_series,
        periods=["D"],
        agg=Agg.SUM,
        ax=ax_primary,
        reuse_y=False,
        labels=["Cumulative Total"],
        color="red",
        linewidth=2,
    )

    # Labels
    ax_primary.set_ylabel("Weekly Total")
    axes[1].set_ylabel("Cumulative Total")
    ax_primary.set_title("Weekly Bars with Cumulative Line")

    return fig
