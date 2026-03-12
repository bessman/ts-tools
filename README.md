# ts-tools

Convenience utilities for low frequency time series data.

## Features

- Time series data handling with timezone support
- Bucket aggregation by calendar period (yearly, monthly, weekly, daily)
- Cumulative sums and differences
- Frequency statistics
- Optional plotting with matplotlib

## Installation

```bash
pip install ts-tools
```

For plotting support:

```bash
pip install ts-tools[plot]
```

## Usage

```python
from datetime import datetime
from ts_tools import Series

# Create a time series
data = {
    datetime(2024, 1, 1): 10.0,
    datetime(2024, 1, 2): 20.0,
    datetime(2024, 1, 3): 15.0,
}

series = Series(data)

# Resample to monthly
monthly = series.aggregate("M", agg="sum")

# Access data
print(series.index)   # timestamps
print(series.values)  # values
```

### Plotting

Plot time series data at multiple time granularities:

```python
import matplotlib.pyplot as plt
from ts_tools import Series, Agg, plot_bar

# Plot bars at multiple granularities
fig, ax = plt.subplots()
axes = plot_bar(
    series,
    periods=["D", "W", "M"],
    agg=Agg.SUM,
    ax=ax,
)
plt.show()
```

**Note:** All plotting functions return a list of axes: `[ax]` for single-axis plots, `[ax_primary, ax_secondary]` when using `reuse_y=False`.

#### Secondary Y-Axis

Display data with different scales using a secondary y-axis:

```python
from ts_tools import plot_bar, plot_line

# Plot bars on primary axis
axes = plot_bar(
    series,
    periods=["W"],
    agg=Agg.SUM,
    ax=ax,
    labels=["Weekly Total"],
)

# Plot cumulative line on secondary axis
axes_secondary = plot_line(
    cumulative_series,
    periods=["D"],
    agg=Agg.MEAN,
    ax=ax,
    reuse_y=False,
    labels=["Cumulative Total"],
    color="red",
)

# Customize axes
ax.set_ylabel("Weekly Total")
axes_secondary[1].set_ylabel("Cumulative Total", color="red")
axes_secondary[1].tick_params(axis="y", labelcolor="red")
```

See `examples/demo_secondary_axis.py` for a complete example.

#### Available Plot Functions

- `plot_bar(series, ...)` - Bar charts with period-accurate widths
- `plot_line(series, ...)` - Line plots
- `plot_scatter(series, ...)` - Scatter plots
- `plot_step(series, ...)` - Step plots

All functions support:
- Multiple time periods in a single call
- Automatic styling (alpha, linewidth, zorder)
- Secondary y-axis via `reuse_y=False`
- Custom styling via `**kwargs`

```

## Requirements

- Python 3.11+
- matplotlib (optional, for plotting)

## Development

### Running Tests

Install development dependencies:

```bash
pip install -e ".[plot]"  # Install with plotting support
pip install pytest pytest-mpl black isort mypy
```

Run all tests:

```bash
pytest
```

Run only unit tests (excluding visual regression tests):

```bash
pytest tests/test_ts_tools.py
```

### Visual Regression Tests

The plotting module includes automated visual regression tests that compare generated plots against baseline images.

Run visual regression tests:

```bash
pytest tests/test_plotting.py --mpl
```

Generate HTML summary report:

```bash
pytest tests/test_plotting.py --mpl --mpl-generate-summary=html
```

#### Updating Baseline Images

When you intentionally change plot appearance, update the baseline images:

```bash
# Generate new baseline images
pytest tests/test_plotting.py --mpl-generate-path=tests/baseline

# Review the changes visually in tests/baseline/

# Run tests to verify all pass
pytest tests/test_plotting.py --mpl
```

**Important**: Visual regression tests require consistent matplotlib versions for reproducibility. The tests use:
- AGG backend (non-interactive) for reproducibility
- Tolerance of 5 pixels RMS to handle minor rendering variations
- Deterministic mode to remove timestamps from metadata

If tests fail unexpectedly after dependency updates, it may be due to matplotlib version changes affecting rendering. Verify the changes are visual-only and regenerate baselines if appropriate.

## License

MIT
