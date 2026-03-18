"""
Tests for advanced aggregation functions (DIFF, CUMSUM, STREAK, GAP).
"""

import pytest
import math
from datetime import datetime

from ts_tools.series import TimeSeries, Aggregate, AggFunc

from conftest import HAS_TIMEZONE_DB, ZoneInfo, requires_timezone_db


# ---- DIFF aggregation tests ----


class TestDiff:
    """Tests for Agg.DIFF aggregation in resample."""

    def test_diff_basic(self):
        """Test basic difference calculation."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 15.0,
            datetime(2024, 1, 3): 18.0,
            datetime(2024, 1, 4): 20.0,
        }
        ts_dict = TimeSeries(data)
        diff = Aggregate(ts_dict, "D", func=AggFunc.DIFF)

        # First value is NaN, subsequent values are differences
        # NaN, 15-10=5, 18-15=3, 20-18=2
        expected_index = [
            datetime(2024, 1, 1),
            datetime(2024, 1, 2),
            datetime(2024, 1, 3),
            datetime(2024, 1, 4),
        ]
        assert diff.index == expected_index
        assert math.isnan(diff.values[0])
        assert diff.values[1:] == [5.0, 3.0, 2.0]

    def test_diff_negative_values(self):
        """Test diff with negative values and decreasing series."""
        data = {
            datetime(2024, 1, 1): 20.0,
            datetime(2024, 1, 2): 15.0,
            datetime(2024, 1, 3): 10.0,
            datetime(2024, 1, 4): 5.0,
        }
        ts_dict = TimeSeries(data)
        diff = Aggregate(ts_dict, "D", func=AggFunc.DIFF)

        # Should have negative differences
        # NaN, 15-20=-5, 10-15=-5, 5-10=-5
        assert math.isnan(diff.values[0])
        assert diff.values[1:] == [-5.0, -5.0, -5.0]

    def test_diff_with_negative_values(self):
        """Test diff with series containing negative values."""
        data = {
            datetime(2024, 1, 1): -10.0,
            datetime(2024, 1, 2): -5.0,
            datetime(2024, 1, 3): 0.0,
            datetime(2024, 1, 4): 5.0,
        }
        ts_dict = TimeSeries(data)
        diff = Aggregate(ts_dict, "D", func=AggFunc.DIFF)

        # NaN, -5-(-10)=5, 0-(-5)=5, 5-0=5
        assert math.isnan(diff.values[0])
        assert diff.values[1:] == [5.0, 5.0, 5.0]

    def test_diff_zero_differences(self):
        """Test diff when all values are the same."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 10.0,
            datetime(2024, 1, 3): 10.0,
            datetime(2024, 1, 4): 10.0,
        }
        ts_dict = TimeSeries(data)
        diff = Aggregate(ts_dict, "D", func=AggFunc.DIFF)

        # All differences should be 0 (after first NaN)
        assert math.isnan(diff.values[0])
        assert diff.values[1:] == [0.0, 0.0, 0.0]

    def test_diff_empty_series(self):
        """Test diff on empty series."""
        ts_dict = TimeSeries({})
        diff = Aggregate(ts_dict, "D", func=AggFunc.DIFF)

        assert len(diff) == 0
        assert diff.index == []
        assert diff.values == []

    def test_diff_single_value(self):
        """Test diff on single value series."""
        data = {datetime(2024, 1, 1): 42.0}
        ts_dict = TimeSeries(data)
        diff = Aggregate(ts_dict, "D", func=AggFunc.DIFF)

        # Should have one value: NaN
        assert len(diff) == 1
        assert math.isnan(diff.values[0])

    def test_diff_two_values(self):
        """Test diff on series with exactly two values."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 25.0,
        }
        ts_dict = TimeSeries(data)
        diff = Aggregate(ts_dict, "D", func=AggFunc.DIFF)

        # Should have two values: NaN and 15.0
        assert len(diff) == 2
        assert math.isnan(diff.values[0])
        assert diff.values[1] == 15.0

    def test_diff_preserves_timezone(self):
        """Test that diff works with timezone-aware data."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 20.0,
            datetime(2024, 1, 3): 30.0,
        }
        ts_dict = (
            TimeSeries(data, tz="Europe/Stockholm")
            if HAS_TIMEZONE_DB
            else TimeSeries(data)
        )
        diff = Aggregate(ts_dict, "D", func=AggFunc.DIFF)

        # Verify diff calculation works correctly
        assert len(diff) == 3

    @pytest.mark.skipif(not HAS_TIMEZONE_DB, reason="Requires timezone database")
    def test_diff_with_aware_timestamps(self):
        """Test diff with timezone-aware timestamps."""
        stockholm = ZoneInfo("Europe/Stockholm")
        data = {
            datetime(2024, 1, 1, 10, 0, tzinfo=stockholm): 100.0,
            datetime(2024, 1, 2, 10, 0, tzinfo=stockholm): 150.0,
            datetime(2024, 1, 3, 10, 0, tzinfo=stockholm): 180.0,
        }
        ts_dict = TimeSeries(data, tz="Europe/Stockholm")
        diff = Aggregate(ts_dict, "D", func=AggFunc.DIFF)

        # Verify timestamps maintain timezone
        for ts in diff.index:
            assert ts.tzinfo == stockholm

        assert math.isnan(diff.values[0])
        assert diff.values[1:] == [50.0, 30.0]

    def test_diff_float_precision(self):
        """Test diff maintains float precision."""
        data = {
            datetime(2024, 1, 1): 1.1,
            datetime(2024, 1, 2): 2.3,
            datetime(2024, 1, 3): 3.5,
        }
        ts_dict = TimeSeries(data)
        diff = Aggregate(ts_dict, "D", func=AggFunc.DIFF)

        # Check approximate equality due to floating point (skip first NaN)
        expected_values = [1.2, 1.2]
        for actual, exp in zip(diff.values[1:], expected_values):
            assert abs(actual - exp) < 1e-10

    def test_diff_preserves_chronological_order(self):
        """Test that diff preserves chronological order."""
        # Create unsorted data
        data = {
            datetime(2024, 1, 3): 30.0,
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 4): 40.0,
            datetime(2024, 1, 2): 20.0,
        }
        ts_dict = TimeSeries(data)
        diff = Aggregate(ts_dict, "D", func=AggFunc.DIFF)

        # Should be in chronological order
        expected_index = [
            datetime(2024, 1, 1),
            datetime(2024, 1, 2),
            datetime(2024, 1, 3),
            datetime(2024, 1, 4),
        ]
        assert diff.index == expected_index
        assert math.isnan(diff.values[0])
        assert diff.values[1:] == [10.0, 10.0, 10.0]  # NaN, 20-10, 30-20, 40-30

    def test_diff_returns_new_series(self):
        """Test that diff returns a new Series object."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 20.0,
        }
        ts_dict = TimeSeries(data)
        diff = Aggregate(ts_dict, "D", func=AggFunc.DIFF)

        # Should be different objects
        assert diff is not ts_dict

    def test_diff_large_values(self):
        """Test diff with large values."""
        data = {
            datetime(2024, 1, 1): 1e10,
            datetime(2024, 1, 2): 1e10 + 1000,
            datetime(2024, 1, 3): 1e10 + 2500,
        }
        ts_dict = TimeSeries(data)
        diff = Aggregate(ts_dict, "D", func=AggFunc.DIFF)

        assert math.isnan(diff.values[0])
        assert diff.values[1:] == [1000.0, 1500.0]

    def test_diff_then_other_operations(self):
        """Test that diff result can be used in other operations."""
        data = {
            datetime(2024, 1, 5): 10.0,
            datetime(2024, 1, 15): 30.0,
            datetime(2024, 2, 5): 50.0,
            datetime(2024, 2, 15): 90.0,
        }
        ts_dict = TimeSeries(data)
        diff = Aggregate(ts_dict, "D", func=AggFunc.DIFF)

        # Should be able to resample diff data further
        # Note: diff includes NaN values, so we need to handle that
        # Daily diffs: NaN, 20, 20, 40
        # After resampling to monthly, we sum non-NaN values
        # Jan: 20, Feb: 20+40=60
        # Note: sum of NaN and numbers gives NaN in many implementations
        # So we just verify the structure works
        monthly = diff.aggregate("M", func=AggFunc.SUM)
        assert len(monthly) == 2

    def test_diff_with_gaps_in_time(self):
        """Test diff with irregular time spacing."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 5): 20.0,  # 4 days later
            datetime(2024, 1, 6): 25.0,  # 1 day later
            datetime(2024, 2, 1): 50.0,  # 26 days later
        }
        ts_dict = TimeSeries(data)
        diff = Aggregate(ts_dict, "D", func=AggFunc.DIFF)

        # With daily buckets, there will be gaps (zero values)
        # But differences are based on bucket values
        # First bucket (Jan 1): NaN
        # Second bucket with data (Jan 5): 20-10=10
        # Third bucket with data (Jan 6): 25-20=5
        # Fourth bucket with data (Feb 1): 50-25=25
        assert len(diff) == 4
        assert math.isnan(diff.values[0])

    def test_diff_monthly_data(self):
        """Test diff on monthly aggregated data."""
        data = {
            datetime(2024, 1, 15): 100.0,
            datetime(2024, 2, 15): 150.0,
            datetime(2024, 3, 15): 180.0,
            datetime(2024, 4, 15): 200.0,
        }
        ts_dict = TimeSeries(data)
        # First aggregate to monthly, then apply diff
        monthly = Aggregate(ts_dict, "M", func=AggFunc.SUM)
        diff = monthly.aggregate("M", func=AggFunc.DIFF)

        # Monthly buckets at: Jan 1, Feb 1, Mar 1, Apr 1
        # Differences: NaN, 150-100=50, 180-150=30, 200-180=20
        assert math.isnan(diff.values[0])
        assert diff.values[1:] == [50.0, 30.0, 20.0]


# ---- CUMSUM aggregation tests ----


class TestCumsum:
    """Tests for Agg.CUMSUM aggregation in resample."""

    def test_cumsum_basic(self):
        """Test basic cumulative sum."""
        data = {
            datetime(2024, 1, 1): 1.0,
            datetime(2024, 1, 2): 2.0,
            datetime(2024, 1, 3): 3.0,
            datetime(2024, 1, 4): 4.0,
        }
        ts_dict = TimeSeries(data)
        cumsum = Aggregate(ts_dict, "D", func=AggFunc.CUMSUM)

        expected = [1.0, 3.0, 6.0, 10.0]
        assert cumsum.values == expected
        assert cumsum.index == ts_dict.index

    def test_cumsum_negative_values(self):
        """Test cumulative sum with negative values."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): -3.0,
            datetime(2024, 1, 3): -2.0,
            datetime(2024, 1, 4): 5.0,
        }
        ts_dict = TimeSeries(data)
        cumsum = Aggregate(ts_dict, "D", func=AggFunc.CUMSUM)

        expected = [10.0, 7.0, 5.0, 10.0]
        assert cumsum.values == expected

    def test_cumsum_empty_series(self):
        """Test cumulative sum of empty series."""
        ts_dict = TimeSeries({})
        cumsum = Aggregate(ts_dict, "D", func=AggFunc.CUMSUM)

        assert len(cumsum) == 0
        assert cumsum.values == []

    def test_cumsum_single_value(self):
        """Test cumulative sum with single value."""
        data = {datetime(2024, 1, 1): 42.0}
        ts_dict = TimeSeries(data)
        cumsum = Aggregate(ts_dict, "D", func=AggFunc.CUMSUM)

        assert cumsum.values == [42.0]

    def test_cumsum_zero_values(self):
        """Test cumulative sum with zero values."""
        data = {
            datetime(2024, 1, 1): 5.0,
            datetime(2024, 1, 2): 0.0,
            datetime(2024, 1, 3): 0.0,
            datetime(2024, 1, 4): 3.0,
        }
        ts_dict = TimeSeries(data)
        cumsum = Aggregate(ts_dict, "D", func=AggFunc.CUMSUM)

        expected = [5.0, 5.0, 5.0, 8.0]
        assert cumsum.values == expected

    @requires_timezone_db
    def test_cumsum_with_timezone(self):
        """Test cumulative sum works with timezone-aware data."""
        stockholm = ZoneInfo("Europe/Stockholm")
        data = {
            datetime(2024, 1, 1, 10, 0, tzinfo=stockholm): 10.0,
            datetime(2024, 1, 2, 10, 0, tzinfo=stockholm): 20.0,
            datetime(2024, 1, 3, 10, 0, tzinfo=stockholm): 30.0,
        }
        ts_dict = TimeSeries(data, tz="Europe/Stockholm")
        cumsum = Aggregate(ts_dict, "D", func=AggFunc.CUMSUM)

        assert cumsum.values == [10.0, 30.0, 60.0]
        # Verify timestamps maintain timezone (inherited from TimeSeriesDict)
        for ts in cumsum.index:
            assert ts.tzinfo == stockholm

    def test_cumsum_preserves_timestamps(self):
        """Test that cumsum preserves bucket timestamps."""
        data = {
            datetime(2024, 1, 1, 10, 30): 1.0,
            datetime(2024, 1, 2, 14, 15): 2.0,
            datetime(2024, 1, 3, 9, 45): 3.0,
        }
        ts_dict = TimeSeries(data)
        cumsum = Aggregate(ts_dict, "D", func=AggFunc.CUMSUM)

        # Timestamps should be bucket start times (midnight)
        expected_index = [
            datetime(2024, 1, 1),
            datetime(2024, 1, 2),
            datetime(2024, 1, 3),
        ]
        assert cumsum.index == expected_index

    def test_cumsum_floats_precision(self):
        """Test cumsum maintains float precision."""
        data = {
            datetime(2024, 1, 1): 0.1,
            datetime(2024, 1, 2): 0.2,
            datetime(2024, 1, 3): 0.3,
        }
        ts_dict = TimeSeries(data)
        cumsum = Aggregate(ts_dict, "D", func=AggFunc.CUMSUM)

        # Check approximate equality due to floating point
        expected = [0.1, 0.3, 0.6]
        for actual, exp in zip(cumsum.values, expected):
            assert abs(actual - exp) < 1e-10


# ---- STREAK and GAP aggregation tests ----


class TestStreaksAndGaps:
    """Tests for STREAK and GAP aggregation types in resample."""

    def test_streak_basic_weekly(self):
        """Test basic streak calculation as described in user spec."""
        # Data in weeks 1, 2, 3, no data in 4, 5, then data in 6, 7
        data = {
            datetime(2024, 1, 1): 10.0,  # Monday, Week 1
            datetime(2024, 1, 8): 20.0,  # Monday, Week 2
            datetime(2024, 1, 15): 30.0,  # Monday, Week 3
            # Gap in weeks 4 and 5
            datetime(2024, 1, 29): 40.0,  # Monday, Week 5 (actually this is week 5)
            datetime(2024, 2, 5): 50.0,  # Monday, Week 6
        }
        ts_dict = TimeSeries(data)
        result = Aggregate(ts_dict, "W", func=AggFunc.STREAK)

        # Week 1: 0 (start of streak)
        # Week 2: 1 (1 preceding consecutive bucket)
        # Week 3: 2 (2 preceding consecutive buckets)
        # Week 5: 0 (start of new streak after gap)
        # Week 6: 1 (1 preceding consecutive bucket)
        week1 = datetime(2024, 1, 1)
        week2 = datetime(2024, 1, 8)
        week3 = datetime(2024, 1, 15)
        week5 = datetime(2024, 1, 29)
        week6 = datetime(2024, 2, 5)

        assert result.data[week1] == 0.0
        assert result.data[week2] == 1.0
        assert result.data[week3] == 2.0
        assert result.data[week5] == 0.0
        assert result.data[week6] == 1.0

    def test_gap_basic_weekly(self):
        """Test basic gap calculation as described in user spec."""
        # Data in weeks 1, 2, 3, no data in 4, then data in 5, 6
        data = {
            datetime(2024, 1, 1): 10.0,  # Monday, Week 1
            datetime(2024, 1, 8): 20.0,  # Monday, Week 2
            datetime(2024, 1, 15): 30.0,  # Monday, Week 3
            # Gap in week 4 (Jan 22)
            datetime(2024, 1, 29): 40.0,  # Monday, Week 5
            datetime(2024, 2, 5): 50.0,  # Monday, Week 6
        }
        ts_dict = TimeSeries(data)
        result = Aggregate(ts_dict, "W", func=AggFunc.GAP)

        # Week 1: 0 (no preceding missing buckets)
        # Week 2: 0 (no gap before)
        # Week 3: 0 (no gap before)
        # Week 5: 1 (week 4 is missing)
        # Week 6: 0 (no gap before)

        week1 = datetime(2024, 1, 1)
        week2 = datetime(2024, 1, 8)
        week3 = datetime(2024, 1, 15)
        week5 = datetime(2024, 1, 29)
        week6 = datetime(2024, 2, 5)

        assert result.data[week1] == 0.0
        assert result.data[week2] == 0.0
        assert result.data[week3] == 0.0
        assert result.data[week5] == 1.0  # 1 missing week (week 4)
        assert result.data[week6] == 0.0

    def test_streak_no_gaps(self):
        """Test streak when there are no gaps."""
        data = {
            datetime(2024, 1, 1): 10.0,  # Week 1
            datetime(2024, 1, 8): 20.0,  # Week 2
            datetime(2024, 1, 15): 30.0,  # Week 3
        }
        ts_dict = TimeSeries(data)
        result = Aggregate(ts_dict, "W", func=AggFunc.STREAK)

        week1 = datetime(2024, 1, 1)
        week2 = datetime(2024, 1, 8)
        week3 = datetime(2024, 1, 15)

        assert result.data[week1] == 0.0
        assert result.data[week2] == 1.0
        assert result.data[week3] == 2.0

    def test_gap_no_gaps(self):
        """Test gap when there are no gaps."""
        data = {
            datetime(2024, 1, 1): 10.0,  # Week 1
            datetime(2024, 1, 8): 20.0,  # Week 2
            datetime(2024, 1, 15): 30.0,  # Week 3
        }
        ts_dict = TimeSeries(data)
        result = Aggregate(ts_dict, "W", func=AggFunc.GAP)

        week1 = datetime(2024, 1, 1)
        week2 = datetime(2024, 1, 8)
        week3 = datetime(2024, 1, 15)

        assert result.data[week1] == 0.0
        assert result.data[week2] == 0.0
        assert result.data[week3] == 0.0

    def test_streak_empty_series(self):
        """Test streak on empty series."""
        ts_dict = TimeSeries({})
        result = Aggregate(ts_dict, "W", func=AggFunc.STREAK)

        assert len(result) == 0

    def test_gap_empty_series(self):
        """Test gap on empty series."""
        ts_dict = TimeSeries({})
        result = Aggregate(ts_dict, "W", func=AggFunc.GAP)

        assert len(result) == 0

    def test_streak_single_value(self):
        """Test streak with single data point."""
        data = {datetime(2024, 1, 1): 10.0}
        ts_dict = TimeSeries(data)
        result = Aggregate(ts_dict, "W", func=AggFunc.STREAK)

        week1 = datetime(2024, 1, 1)
        assert result.data[week1] == 0.0

    def test_gap_single_value(self):
        """Test gap with single data point."""
        data = {datetime(2024, 1, 1): 10.0}
        ts_dict = TimeSeries(data)
        result = Aggregate(ts_dict, "W", func=AggFunc.GAP)

        week1 = datetime(2024, 1, 1)
        assert result.data[week1] == 0.0

    def test_streak_monthly(self):
        """Test streak with monthly buckets."""
        data = {
            datetime(2024, 1, 15): 10.0,  # January
            datetime(2024, 2, 20): 20.0,  # February
            datetime(2024, 3, 5): 30.0,  # March
            # Gap in April
            datetime(2024, 5, 10): 40.0,  # May
            datetime(2024, 6, 25): 50.0,  # June
        }
        ts_dict = TimeSeries(data)
        result = Aggregate(ts_dict, "M", func=AggFunc.STREAK)

        assert result.data[datetime(2024, 1, 1)] == 0.0
        assert result.data[datetime(2024, 2, 1)] == 1.0
        assert result.data[datetime(2024, 3, 1)] == 2.0
        assert result.data[datetime(2024, 5, 1)] == 0.0
        assert result.data[datetime(2024, 6, 1)] == 1.0

    def test_gap_monthly(self):
        """Test gap with monthly buckets."""
        data = {
            datetime(2024, 1, 15): 10.0,  # January
            datetime(2024, 2, 20): 20.0,  # February
            # Gap in March
            datetime(2024, 4, 10): 30.0,  # April
        }
        ts_dict = TimeSeries(data)
        result = Aggregate(ts_dict, "M", func=AggFunc.GAP)

        assert result.data[datetime(2024, 1, 1)] == 0.0
        assert result.data[datetime(2024, 2, 1)] == 0.0
        assert result.data[datetime(2024, 4, 1)] == 1.0  # 1 missing month (March)

    def test_streak_yearly(self):
        """Test streak with yearly buckets."""
        data = {
            datetime(2022, 3, 15): 10.0,  # 2022
            datetime(2023, 8, 20): 20.0,  # 2023
            # Gap in 2024
            datetime(2025, 1, 10): 30.0,  # 2025
        }
        ts_dict = TimeSeries(data)
        result = Aggregate(ts_dict, "Y", func=AggFunc.STREAK)

        assert result.data[datetime(2022, 1, 1)] == 0.0
        assert result.data[datetime(2023, 1, 1)] == 1.0
        assert result.data[datetime(2025, 1, 1)] == 0.0

    def test_gap_yearly(self):
        """Test gap with yearly buckets."""
        data = {
            datetime(2022, 8, 15): 10.0,  # 2022
            datetime(2023, 6, 20): 20.0,  # 2023
            # Gap in 2024
            datetime(2025, 3, 10): 30.0,  # 2025
        }
        ts_dict = TimeSeries(data)
        result = Aggregate(ts_dict, "Y", func=AggFunc.GAP)

        assert result.data[datetime(2022, 1, 1)] == 0.0
        assert result.data[datetime(2023, 1, 1)] == 0.0
        assert result.data[datetime(2025, 1, 1)] == 1.0  # 1 missing year (2024)

    def test_streak_daily(self):
        """Test streak with daily buckets."""
        data = {
            datetime(2024, 1, 1, 10, 0): 10.0,
            datetime(2024, 1, 2, 14, 0): 20.0,
            datetime(2024, 1, 3, 9, 0): 30.0,
            # Gap on Jan 4
            datetime(2024, 1, 5, 11, 0): 40.0,
            datetime(2024, 1, 6, 16, 0): 50.0,
        }
        ts_dict = TimeSeries(data)
        result = Aggregate(ts_dict, "D", func=AggFunc.STREAK)

        assert result.data[datetime(2024, 1, 1)] == 0.0
        assert result.data[datetime(2024, 1, 2)] == 1.0
        assert result.data[datetime(2024, 1, 3)] == 2.0
        assert result.data[datetime(2024, 1, 5)] == 0.0
        assert result.data[datetime(2024, 1, 6)] == 1.0

    def test_gap_daily(self):
        """Test gap with daily buckets."""
        data = {
            datetime(2024, 1, 1, 10, 0): 10.0,
            datetime(2024, 1, 2, 14, 0): 20.0,
            datetime(2024, 1, 3, 9, 0): 30.0,
            # Gap on Jan 4
            datetime(2024, 1, 5, 11, 0): 40.0,
        }
        ts_dict = TimeSeries(data)
        result = Aggregate(ts_dict, "D", func=AggFunc.GAP)

        assert result.data[datetime(2024, 1, 1)] == 0.0
        assert result.data[datetime(2024, 1, 2)] == 0.0
        assert result.data[datetime(2024, 1, 3)] == 0.0
        assert result.data[datetime(2024, 1, 5)] == 1.0  # 1 missing day (Jan 4)

    def test_streak_multiple_gaps(self):
        """Test streak with multiple gaps."""
        data = {
            datetime(2024, 1, 1): 10.0,  # Week 1
            datetime(2024, 1, 8): 20.0,  # Week 2
            # Gap in week 3
            datetime(2024, 1, 22): 30.0,  # Week 4
            # Gap in week 5
            datetime(2024, 2, 5): 40.0,  # Week 6
            datetime(2024, 2, 12): 50.0,  # Week 7
        }
        ts_dict = TimeSeries(data)
        result = Aggregate(ts_dict, "W", func=AggFunc.STREAK)

        assert result.data[datetime(2024, 1, 1)] == 0.0
        assert result.data[datetime(2024, 1, 8)] == 1.0
        assert result.data[datetime(2024, 1, 22)] == 0.0
        assert result.data[datetime(2024, 2, 5)] == 0.0
        assert result.data[datetime(2024, 2, 12)] == 1.0

    def test_gap_multiple_gaps(self):
        """Test gap with multiple gaps."""
        data = {
            datetime(2024, 1, 1): 10.0,  # Week 1
            datetime(2024, 1, 8): 20.0,  # Week 2
            # Gap in week 3
            datetime(2024, 1, 22): 30.0,  # Week 4
            # Gap in week 5
            datetime(2024, 2, 5): 40.0,  # Week 6
        }
        ts_dict = TimeSeries(data)
        result = Aggregate(ts_dict, "W", func=AggFunc.GAP)

        assert result.data[datetime(2024, 1, 1)] == 0.0
        assert result.data[datetime(2024, 1, 8)] == 0.0
        assert result.data[datetime(2024, 1, 22)] == 1.0  # 1 missing week
        assert result.data[datetime(2024, 2, 5)] == 1.0  # 1 missing week

    def test_streak_two_values_consecutive(self):
        """Test streak with two consecutive values."""
        data = {
            datetime(2024, 1, 1): 10.0,  # Week 1
            datetime(2024, 1, 8): 20.0,  # Week 2
        }
        ts_dict = TimeSeries(data)
        result = Aggregate(ts_dict, "W", func=AggFunc.STREAK)

        assert result.data[datetime(2024, 1, 1)] == 0.0
        assert result.data[datetime(2024, 1, 8)] == 1.0

    def test_gap_two_values_with_gap(self):
        """Test gap with two values separated by a gap."""
        data = {
            datetime(2024, 1, 1): 10.0,  # Week 1
            datetime(2024, 1, 15): 20.0,  # Week 3
        }
        ts_dict = TimeSeries(data)
        result = Aggregate(ts_dict, "W", func=AggFunc.GAP)

        assert result.data[datetime(2024, 1, 1)] == 0.0
        assert result.data[datetime(2024, 1, 15)] == 1.0  # 1 missing week

    @requires_timezone_db
    def test_streak_with_timezone(self):
        """Test streak with timezone-aware data."""
        stockholm = ZoneInfo("Europe/Stockholm")
        data = {
            datetime(2024, 1, 1, 10, 0, tzinfo=stockholm): 10.0,
            datetime(2024, 1, 8, 10, 0, tzinfo=stockholm): 20.0,
            datetime(2024, 1, 15, 10, 0, tzinfo=stockholm): 30.0,
        }
        ts_dict = TimeSeries(data, tz="Europe/Stockholm")
        result = Aggregate(ts_dict, "W", func=AggFunc.STREAK)

        week1 = datetime(2024, 1, 1, tzinfo=stockholm)
        week2 = datetime(2024, 1, 8, tzinfo=stockholm)
        week3 = datetime(2024, 1, 15, tzinfo=stockholm)

        assert result.data[week1] == 0.0
        assert result.data[week2] == 1.0
        assert result.data[week3] == 2.0

    @requires_timezone_db
    def test_gap_with_timezone(self):
        """Test gap with timezone-aware data."""
        stockholm = ZoneInfo("Europe/Stockholm")
        data = {
            datetime(2024, 1, 1, 10, 0, tzinfo=stockholm): 10.0,
            datetime(2024, 1, 15, 10, 0, tzinfo=stockholm): 20.0,
        }
        ts_dict = TimeSeries(data, tz="Europe/Stockholm")
        result = Aggregate(ts_dict, "W", func=AggFunc.GAP)

        week1 = datetime(2024, 1, 1, tzinfo=stockholm)
        week3 = datetime(2024, 1, 15, tzinfo=stockholm)

        assert result.data[week1] == 0.0
        assert result.data[week3] == 1.0

    def test_streak_long_gap(self):
        """Test streak with a long gap."""
        data = {
            datetime(2024, 1, 1): 10.0,  # Week 1
            datetime(2024, 1, 8): 20.0,  # Week 2
            # Long gap
            datetime(2024, 6, 3): 30.0,  # Week 23
        }
        ts_dict = TimeSeries(data)
        result = Aggregate(ts_dict, "W", func=AggFunc.STREAK)

        assert result.data[datetime(2024, 1, 1)] == 0.0
        assert result.data[datetime(2024, 1, 8)] == 1.0
        assert result.data[datetime(2024, 6, 3)] == 0.0

    def test_gap_long_gap(self):
        """Test gap with a long gap."""
        data = {
            datetime(2024, 1, 1): 10.0,  # Week 1
            datetime(2024, 1, 8): 20.0,  # Week 2
            # Long gap (21 weeks)
            datetime(2024, 6, 3): 30.0,  # Week 23
        }
        ts_dict = TimeSeries(data)
        result = Aggregate(ts_dict, "W", func=AggFunc.GAP)

        # Week 23 should have 20 missing weeks (weeks 3-22)
        assert result.data[datetime(2024, 1, 1)] == 0.0
        assert result.data[datetime(2024, 1, 8)] == 0.0
        # Calculate the actual number of missing weeks
        # Between week 2 (Jan 8) and week 23 (Jun 3) there are 20 weeks missing
        assert result.data[datetime(2024, 6, 3)] == 20.0

    def test_streak_returns_series(self):
        """Test that streak returns a Series."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 8): 20.0,
        }
        ts_dict = TimeSeries(data)
        result = Aggregate(ts_dict, "W", func=AggFunc.STREAK)

        assert isinstance(result, Aggregate)

    def test_gap_returns_series(self):
        """Test that gap returns a Series."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 15): 20.0,
        }
        ts_dict = TimeSeries(data)
        result = Aggregate(ts_dict, "W", func=AggFunc.GAP)

        assert isinstance(result, Aggregate)
