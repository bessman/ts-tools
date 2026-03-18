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
from ts_tools import TimeSeriesDict, Agg

# Create a time series from raw data
data = {
    datetime(2024, 1, 1): 10.0,
    datetime(2024, 1, 2): 20.0,
    datetime(2024, 1, 3): 15.0,
}

ts_dict = TimeSeriesDict(data)

# Aggregate to monthly buckets
monthly = ts_dict.aggregate("M", agg=Agg.SUM)

# Access data
print(ts_dict.index)   # timestamps (raw data)
print(ts_dict.values)  # values (raw data)
print(monthly.index)   # bucket start timestamps
print(monthly.values)  # aggregated values
```

### Plotting

Plot time series data at multiple time granularities:

```python
import matplotlib.pyplot as plt
from ts_tools import TimeSeriesDict, Agg, plot_bar

# Create time series from raw data
data = {
    datetime(2024, 1, 1): 10.0,
    datetime(2024, 1, 2): 20.0,
    datetime(2024, 1, 3): 15.0,
}
ts_dict = TimeSeriesDict(data)

# Plot bars at multiple granularities
fig, ax = plt.subplots()
axes = plot_bar(
    ts_dict,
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
from ts_tools import TimeSeriesDict, plot_bar, plot_line

# Create raw data and cumulative data
ts_dict = TimeSeriesDict(data)

# Calculate cumulative values
cumulative_data = {}
cumulative_sum = 0
for ts in sorted(ts_dict.index):
    cumulative_sum += ts_dict.data[ts]
    cumulative_data[ts] = cumulative_sum
cumulative_ts_dict = TimeSeriesDict(cumulative_data)

# Plot bars on primary axis
axes = plot_bar(
    ts_dict,
    periods=["W"],
    agg=Agg.SUM,
    ax=ax,
    labels=["Weekly Total"],
)

# Plot cumulative line on secondary axis
axes_secondary = plot_line(
    cumulative_ts_dict,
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

- `plot_bar(ts_dict, ...)` - Bar charts with period-accurate widths
- `plot_line(ts_dict, ...)` - Line plots
- `plot_scatter(ts_dict, ...)` - Scatter plots
- `plot_step(ts_dict, ...)` - Step plots

All functions accept either `TimeSeriesDict` (raw data) or `Series` (pre-aggregated data) and support:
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
