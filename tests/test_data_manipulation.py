"""
Tests for data manipulation methods (filter and clip).
"""

import pytest
from datetime import datetime

from ts_tools.series import TimeSeries, Aggregate, AggFunc

from conftest import HAS_TIMEZONE_DB, ZoneInfo


class TestFilter:
    """Tests for ts_dict.filter() method."""

    def test_filter_by_start(self):
        """Test filtering with only start parameter."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 15): 20.0,
            datetime(2024, 2, 1): 30.0,
            datetime(2024, 2, 15): 40.0,
            datetime(2024, 3, 1): 50.0,
        }
        ts_dict = TimeSeries(data)
        filtered = ts_dict.filter(start=datetime(2024, 2, 1))

        # Should include 2024-02-01 and later
        expected_index = [
            datetime(2024, 2, 1),
            datetime(2024, 2, 15),
            datetime(2024, 3, 1),
        ]
        assert filtered.index == expected_index
        assert filtered.values == [30.0, 40.0, 50.0]

    def test_filter_by_end(self):
        """Test filtering with only end parameter."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 15): 20.0,
            datetime(2024, 2, 1): 30.0,
            datetime(2024, 2, 15): 40.0,
            datetime(2024, 3, 1): 50.0,
        }
        ts_dict = TimeSeries(data)
        filtered = ts_dict.filter(end=datetime(2024, 2, 1))

        # Should include 2024-02-01 and earlier
        expected_index = [
            datetime(2024, 1, 1),
            datetime(2024, 1, 15),
            datetime(2024, 2, 1),
        ]
        assert filtered.index == expected_index
        assert filtered.values == [10.0, 20.0, 30.0]

    def test_filter_by_range(self):
        """Test filtering with both start and end parameters."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 15): 20.0,
            datetime(2024, 2, 1): 30.0,
            datetime(2024, 2, 15): 40.0,
            datetime(2024, 3, 1): 50.0,
        }
        ts_dict = TimeSeries(data)
        filtered = ts_dict.filter(
            start=datetime(2024, 1, 15), end=datetime(2024, 2, 15)
        )

        # Should include only dates in range [2024-01-15, 2024-02-15]
        expected_index = [
            datetime(2024, 1, 15),
            datetime(2024, 2, 1),
            datetime(2024, 2, 15),
        ]
        assert filtered.index == expected_index
        assert filtered.values == [20.0, 30.0, 40.0]

    def test_filter_inclusive_boundaries(self):
        """Test that filter boundaries are inclusive."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 15): 20.0,
            datetime(2024, 2, 1): 30.0,
        }
        ts_dict = TimeSeries(data)

        # Exact match on both boundaries
        filtered = ts_dict.filter(
            start=datetime(2024, 1, 15), end=datetime(2024, 1, 15)
        )

        # Should include exactly the 2024-01-15 point
        assert len(filtered) == 1
        assert filtered.index == [datetime(2024, 1, 15)]
        assert filtered.values == [20.0]

    def test_filter_no_parameters(self):
        """Test filter with no parameters returns all data."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 2, 1): 20.0,
            datetime(2024, 3, 1): 30.0,
        }
        ts_dict = TimeSeries(data)
        filtered = ts_dict.filter()

        # Should return all data
        assert filtered.index == ts_dict.index
        assert filtered.values == ts_dict.values

    def test_filter_empty_result(self):
        """Test filter that results in empty series."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 2, 1): 20.0,
        }
        ts_dict = TimeSeries(data)

        # Filter range with no matching data
        filtered = ts_dict.filter(start=datetime(2024, 3, 1), end=datetime(2024, 4, 1))

        assert len(filtered) == 0
        assert filtered.index == []
        assert filtered.values == []

    def test_filter_empty_series(self):
        """Test filter on empty series."""
        ts_dict = TimeSeries({})
        filtered = ts_dict.filter(
            start=datetime(2024, 1, 1), end=datetime(2024, 12, 31)
        )

        assert len(filtered) == 0

    def test_filter_preserves_timezone(self):
        """Test that filter preserves timezone."""
        if not HAS_TIMEZONE_DB:
            # Without timezone DB, test with naive timestamps
            data = {
                datetime(2024, 1, 1): 10.0,
                datetime(2024, 2, 1): 20.0,
                datetime(2024, 3, 1): 30.0,
            }
            ts_dict = TimeSeries(data)
            filtered = ts_dict.filter(start=datetime(2024, 2, 1))
            assert filtered.tz is None
        else:
            # With timezone DB, use timezone-aware timestamps for filtering
            stockholm = ZoneInfo("Europe/Stockholm")
            data = {
                datetime(2024, 1, 1): 10.0,
                datetime(2024, 2, 1): 20.0,
                datetime(2024, 3, 1): 30.0,
            }
            ts_dict = TimeSeries(data, tz="Europe/Stockholm")
            # Use timezone-aware datetime for filtering
            filtered = ts_dict.filter(start=datetime(2024, 2, 1, tzinfo=stockholm))
            assert filtered.tz == "Europe/Stockholm"

    @pytest.mark.skipif(not HAS_TIMEZONE_DB, reason="Requires timezone database")
    def test_filter_with_aware_timestamps(self):
        """Test filtering with timezone-aware timestamps."""
        utc = ZoneInfo("UTC")
        stockholm = ZoneInfo("Europe/Stockholm")

        data = {
            datetime(2024, 1, 1, 12, 0, tzinfo=utc): 10.0,
            datetime(2024, 1, 15, 12, 0, tzinfo=utc): 20.0,
            datetime(2024, 2, 1, 12, 0, tzinfo=utc): 30.0,
        }
        ts_dict = TimeSeries(data, tz="UTC")

        # Filter using UTC timestamp
        filtered = ts_dict.filter(start=datetime(2024, 1, 15, 12, 0, tzinfo=utc))

        assert len(filtered) == 2
        assert filtered.values == [20.0, 30.0]

    def test_filter_single_value(self):
        """Test filter on single value series."""
        data = {datetime(2024, 1, 15): 42.0}
        ts_dict = TimeSeries(data)

        # Filter includes the value
        filtered_in = ts_dict.filter(
            start=datetime(2024, 1, 1), end=datetime(2024, 2, 1)
        )
        assert len(filtered_in) == 1
        assert filtered_in.values == [42.0]

        # Filter excludes the value
        filtered_out = ts_dict.filter(
            start=datetime(2024, 2, 1), end=datetime(2024, 3, 1)
        )
        assert len(filtered_out) == 0

    def test_filter_returns_new_series(self):
        """Test that filter returns a new Series object."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 2, 1): 20.0,
        }
        ts_dict = TimeSeries(data)
        filtered = ts_dict.filter(start=datetime(2024, 1, 1))

        # Should be different objects
        assert filtered is not ts_dict

    def test_filter_with_time_component(self):
        """Test filter with datetime including time component."""
        data = {
            datetime(2024, 1, 1, 10, 0): 10.0,
            datetime(2024, 1, 1, 14, 0): 20.0,
            datetime(2024, 1, 1, 18, 0): 30.0,
        }
        ts_dict = TimeSeries(data)

        # Filter to afternoon only
        filtered = ts_dict.filter(
            start=datetime(2024, 1, 1, 12, 0), end=datetime(2024, 1, 1, 20, 0)
        )

        assert len(filtered) == 2
        assert filtered.values == [20.0, 30.0]


class TestClip:
    """Tests for ts_dict.clip() method."""

    def test_clip_with_max(self):
        """Test clipping with max value."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 50.0,
            datetime(2024, 1, 3): 30.0,
            datetime(2024, 1, 4): 70.0,
        }
        ts_dict = TimeSeries(data)
        clipped = ts_dict.clip(max=40.0)

        # Values > 40 should be clipped to 40
        expected_values = [10.0, 40.0, 30.0, 40.0]
        assert clipped.values == expected_values

    def test_clip_with_min(self):
        """Test clipping with min value."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 50.0,
            datetime(2024, 1, 3): 5.0,
            datetime(2024, 1, 4): 30.0,
        }
        ts_dict = TimeSeries(data)
        clipped = ts_dict.clip(min=15.0)

        # Values < 15 should be clipped to 15
        expected_values = [15.0, 50.0, 15.0, 30.0]
        assert clipped.values == expected_values

    def test_clip_with_both_bounds(self):
        """Test clipping with both min and max values."""
        data = {
            datetime(2024, 1, 1): 5.0,
            datetime(2024, 1, 2): 25.0,
            datetime(2024, 1, 3): 50.0,
            datetime(2024, 1, 4): 15.0,
        }
        ts_dict = TimeSeries(data)
        clipped = ts_dict.clip(min=10.0, max=40.0)

        # Values should be in range [10, 40]
        expected_values = [10.0, 25.0, 40.0, 15.0]
        assert clipped.values == expected_values

    def test_clip_no_parameters(self):
        """Test clip with no parameters returns unchanged data."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 50.0,
            datetime(2024, 1, 3): -5.0,
        }
        ts_dict = TimeSeries(data)
        clipped = ts_dict.clip()

        # Should return all original values
        assert clipped.values == ts_dict.values

    def test_clip_negative_values(self):
        """Test clipping with negative values."""
        data = {
            datetime(2024, 1, 1): -10.0,
            datetime(2024, 1, 2): 5.0,
            datetime(2024, 1, 3): -20.0,
            datetime(2024, 1, 4): 15.0,
        }
        ts_dict = TimeSeries(data)
        clipped = ts_dict.clip(min=-15.0, max=10.0)

        # Should clip to [-15, 10]
        expected_values = [-10.0, 5.0, -15.0, 10.0]
        assert clipped.values == expected_values

    def test_clip_all_negative_bounds(self):
        """Test clipping with all negative bounds."""
        data = {
            datetime(2024, 1, 1): -5.0,
            datetime(2024, 1, 2): -15.0,
            datetime(2024, 1, 3): -25.0,
        }
        ts_dict = TimeSeries(data)
        clipped = ts_dict.clip(min=-20.0, max=-10.0)

        # Should clip to [-20, -10]
        expected_values = [-10.0, -15.0, -20.0]
        assert clipped.values == expected_values

    def test_clip_no_change_needed(self):
        """Test clip when all values are within bounds."""
        data = {
            datetime(2024, 1, 1): 20.0,
            datetime(2024, 1, 2): 30.0,
            datetime(2024, 1, 3): 25.0,
        }
        ts_dict = TimeSeries(data)
        clipped = ts_dict.clip(min=10.0, max=40.0)

        # All values already in range, should be unchanged
        assert clipped.values == ts_dict.values

    def test_clip_empty_series(self):
        """Test clip on empty series."""
        ts_dict = TimeSeries({})
        clipped = ts_dict.clip(min=0.0, max=100.0)

        assert len(clipped) == 0
        assert clipped.values == []

    def test_clip_single_value(self):
        """Test clip on single value series."""
        data = {datetime(2024, 1, 1): 42.0}
        ts_dict = TimeSeries(data)

        # Clip below
        clipped_low = ts_dict.clip(max=30.0)
        assert clipped_low.values == [30.0]

        # Clip above
        clipped_high = ts_dict.clip(min=50.0)
        assert clipped_high.values == [50.0]

        # Within range
        clipped_ok = ts_dict.clip(min=40.0, max=50.0)
        assert clipped_ok.values == [42.0]

    def test_clip_preserves_timestamps(self):
        """Test that clip preserves original timestamps."""
        data = {
            datetime(2024, 1, 1, 10, 30): 5.0,
            datetime(2024, 1, 2, 14, 15): 50.0,
        }
        ts_dict = TimeSeries(data)
        clipped = ts_dict.clip(min=10.0, max=40.0)

        # Timestamps should be unchanged
        assert clipped.index == ts_dict.index

    def test_clip_preserves_timezone(self):
        """Test that clip preserves timezone."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 50.0,
        }
        ts_dict = (
            TimeSeries(data, tz="Europe/Stockholm")
            if HAS_TIMEZONE_DB
            else TimeSeries(data)
        )
        clipped = ts_dict.clip(min=0.0, max=100.0)

        assert clipped.tz == ts_dict.tz

    def test_clip_returns_new_series(self):
        """Test that clip returns a new Series object."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 50.0,
        }
        ts_dict = TimeSeries(data)
        clipped = ts_dict.clip(max=40.0)

        # Should be different objects
        assert clipped is not ts_dict

    def test_clip_zero_bounds(self):
        """Test clipping with zero as a bound."""
        data = {
            datetime(2024, 1, 1): -5.0,
            datetime(2024, 1, 2): 0.0,
            datetime(2024, 1, 3): 5.0,
        }
        ts_dict = TimeSeries(data)

        # Clip to non-negative
        clipped = ts_dict.clip(min=0.0)
        assert clipped.values == [0.0, 0.0, 5.0]

    def test_clip_equal_min_max(self):
        """Test clipping when min equals max (all values become constant)."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 50.0,
            datetime(2024, 1, 3): 30.0,
        }
        ts_dict = TimeSeries(data)
        clipped = ts_dict.clip(min=25.0, max=25.0)

        # All values should become 25.0
        assert clipped.values == [25.0, 25.0, 25.0]

    def test_clip_float_precision(self):
        """Test clip with floating point values."""
        data = {
            datetime(2024, 1, 1): 1.123456,
            datetime(2024, 1, 2): 5.987654,
        }
        ts_dict = TimeSeries(data)
        clipped = ts_dict.clip(min=2.0, max=5.0)

        expected_values = [2.0, 5.0]
        assert clipped.values == expected_values

    def test_clip_then_other_operations(self):
        """Test that clipped series can be used in other operations."""
        data = {
            datetime(2024, 1, 1): 5.0,
            datetime(2024, 1, 2): 50.0,
            datetime(2024, 1, 3): 30.0,
        }
        ts_dict = TimeSeries(data)
        clipped = ts_dict.clip(min=10.0, max=40.0)

        # Should be able to resample clipped data
        monthly = Aggregate(clipped, "M", func=AggFunc.SUM)
        # Sum of clipped values: 10 + 40 + 30 = 80
        assert monthly.data[datetime(2024, 1, 1)] == 80.0
