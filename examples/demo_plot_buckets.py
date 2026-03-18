"""Plotting demo: overlapping bar charts at multiple time granularities."""

from datetime import datetime
from ts_tools import TimeSeries, AggFunc, plot_bar
import matplotlib.pyplot as plt

# Create sample data: daily measurements over 3 months
data = {
    datetime(2024, 1, 3): 13,
    datetime(2024, 1, 5): 10,
    datetime(2024, 1, 6): 2,
    datetime(2024, 1, 12): 15,
    datetime(2024, 1, 19): 8,
    datetime(2024, 1, 26): 20,
    datetime(2024, 2, 2): 12,
    datetime(2024, 2, 9): 18,
    datetime(2024, 2, 16): 14,
    datetime(2024, 2, 23): 22,
    datetime(2024, 3, 1): 16,
    datetime(2024, 3, 8): 19,
    datetime(2024, 3, 15): 11,
    datetime(2024, 3, 22): 25,
    datetime(2024, 3, 29): 13,
}

ts_dict = TimeSeries(data)

# Create daily series (finest granularity)
from ts_tools import Aggregate

daily_series = Aggregate(ts_dict, "D", func=AggFunc.SUM)

# Plot with multiple bucket sizes overlapping
fig, ax = plt.subplots(figsize=(12, 6))

axes = plot_bar(
    daily_series,
    periods=["D", "W", "M"],
    func=AggFunc.SUM,
    ax=ax,
)

plt.title("Overlapping Bar Charts: Daily, Weekly, and Monthly Aggregations")
plt.ylabel("Value")
plt.xlabel("Date")
plt.tight_layout()
plt.show()

print("Demo complete. Check the plot window.")
