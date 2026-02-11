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
monthly = series.resample("M", agg="sum")

# Access data
print(series.index)   # timestamps
print(series.values)  # values
```

## Requirements

- Python 3.11+
- matplotlib (optional, for plotting)

## License

MIT
