"""Plotting demo: bars on primary axis, cumulative line on secondary axis."""

from datetime import datetime
from ts_tools import TimeSeries, AggFunc, plot_bar, plot_line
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

# Create daily series for weekly aggregation
from ts_tools import Aggregate

daily_series = Aggregate(ts_dict, "D", func=AggFunc.SUM)

# Create cumulative series
cumulative_data = {}
cumulative_sum = 0
for ts in sorted(ts_dict.index):
    cumulative_sum += ts_dict.data[ts]
    cumulative_data[ts] = cumulative_sum

cumulative_ts_dict = TimeSeries(cumulative_data)
cumulative_series = Aggregate(cumulative_ts_dict, "D", func=AggFunc.SUM)

# Create figure with primary axis
fig, ax_primary = plt.subplots(figsize=(12, 6))

# Plot weekly bars on primary axis
axes = plot_bar(
    daily_series,
    periods=["W"],
    func=AggFunc.SUM,
    ax=ax_primary,
    labels=["Weekly Total"],
)

# Plot cumulative line on secondary axis
axes_secondary = plot_line(
    cumulative_series,
    periods=["D"],
    func=AggFunc.SUM,
    ax=ax_primary,
    reuse_y=False,
    labels=["Cumulative Total"],
    color="red",
    linewidth=2,
)

# Set labels
ax_primary.set_ylabel("Weekly Total", fontsize=12)
axes_secondary[1].set_ylabel("Cumulative Total", fontsize=12, color="red")
axes_secondary[1].tick_params(axis="y", labelcolor="red")

plt.title("Bars on Primary Axis, Cumulative Line on Secondary Axis")
plt.xlabel("Date")
plt.tight_layout()
plt.show()

print("Demo complete. Check the plot window.")
print(f"Primary axis used: {axes[0]}")
print(f"Secondary axis used: {axes_secondary[1]}")
