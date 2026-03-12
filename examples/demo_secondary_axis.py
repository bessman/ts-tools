"""Plotting demo: bars on primary axis, cumulative line on secondary axis."""

from datetime import datetime
from ts_tools import Series, Agg, plot_bar, plot_line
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

series = Series(data)

# Create cumulative series
cumulative_data = {}
cumulative_sum = 0
for ts in sorted(series.index):
    cumulative_sum += series.data[ts]
    cumulative_data[ts] = cumulative_sum

cumulative_series = Series(cumulative_data)

# Create figure with primary axis
fig, ax_primary = plt.subplots(figsize=(12, 6))

# Plot weekly bars on primary axis
axes = plot_bar(
    series,
    periods=["W"],
    agg=Agg.SUM,
    ax=ax_primary,
    labels=["Weekly Total"],
)

# Plot cumulative line on secondary axis
axes_secondary = plot_line(
    cumulative_series,
    periods=["D"],
    agg=Agg.MEAN,  # MEAN keeps original values since daily data is already one point per day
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
