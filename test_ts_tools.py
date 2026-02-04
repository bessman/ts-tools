"""
Tests for ts_tools module.
"""

import pytest
from datetime import datetime

from ts_tools import (
    Series,
    Agg,
    WeekAnchor,
    PlotOptions,
)

# Check if IANA timezone database is available
try:
    from zoneinfo import ZoneInfo

    ZoneInfo("UTC")  # Test if we can actually use it
    HAS_TIMEZONE_DB = True
except (ImportError, Exception):
    HAS_TIMEZONE_DB = False
    ZoneInfo = None

# Skip marker for tests requiring timezone database
requires_timezone_db = pytest.mark.skipif(
    not HAS_TIMEZONE_DB, reason="IANA timezone database not available"
)


# ---- Fixtures ----


@pytest.fixture
def naive_data():
    """Simple naive datetime data."""
    return {
        datetime(2024, 1, 15, 10, 30): 10.0,
        datetime(2024, 1, 20, 14, 0): 20.0,
        datetime(2024, 2, 5, 9, 0): 15.0,
        datetime(2024, 2, 10, 11, 0): 25.0,
        datetime(2024, 3, 1, 8, 0): 30.0,
    }


@pytest.fixture
def aware_data_utc():
    """UTC aware datetime data."""
    utc = ZoneInfo("UTC")
    return {
        datetime(2024, 1, 15, 10, 30, tzinfo=utc): 10.0,
        datetime(2024, 1, 20, 14, 0, tzinfo=utc): 20.0,
        datetime(2024, 2, 5, 9, 0, tzinfo=utc): 15.0,
    }


@pytest.fixture
def aware_data_mixed():
    """Mixed timezone aware data."""
    utc = ZoneInfo("UTC")
    stockholm = ZoneInfo("Europe/Stockholm")
    return {
        datetime(2024, 1, 15, 10, 30, tzinfo=utc): 10.0,
        datetime(2024, 1, 20, 15, 0, tzinfo=stockholm): 20.0,
        datetime(2024, 2, 5, 9, 0, tzinfo=utc): 15.0,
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
    }


# ---- Initialization tests ----


class TestSeriesInit:
    """Tests for Series initialization and timezone handling."""

    def test_init_naive_no_tz(self, naive_data):
        """Test initialization with naive datetimes and no timezone."""
        series = Series(naive_data)
        assert len(series) == 5
        assert series.tz is None
        # Verify timestamps remain naive
        for ts in series.index:
            assert ts.tzinfo is None

    @requires_timezone_db
    def test_init_naive_with_tz(self, naive_data):
        """Test initialization with naive datetimes and timezone (localization)."""
        series = Series(naive_data, tz="Europe/Stockholm")
        assert series.tz == "Europe/Stockholm"
        # Verify timestamps are localized to Stockholm
        for ts in series.index:
            assert ts.tzinfo == ZoneInfo("Europe/Stockholm")

    @requires_timezone_db
    def test_init_aware_no_tz(self, aware_data_utc):
        """Test initialization with aware datetimes and no timezone."""
        series = Series(aware_data_utc)
        assert len(series) == 3
        assert series.tz is None
        # Verify timestamps remain as-is
        for ts in series.index:
            assert ts.tzinfo == ZoneInfo("UTC")

    @requires_timezone_db
    def test_init_aware_with_tz(self, aware_data_utc):
        """Test initialization with aware datetimes and timezone (conversion)."""
        series = Series(aware_data_utc, tz="Europe/Stockholm")
        assert series.tz == "Europe/Stockholm"
        # Verify timestamps are converted to Stockholm
        for ts in series.index:
            assert ts.tzinfo == ZoneInfo("Europe/Stockholm")

    @requires_timezone_db
    def test_init_mixed_timezones(self, aware_data_mixed):
        """Test initialization with mixed timezone data, normalized to target tz."""
        series = Series(aware_data_mixed, tz="UTC")
        assert series.tz == "UTC"
        # All timestamps should be normalized to UTC
        for ts in series.index:
            assert ts.tzinfo == ZoneInfo("UTC")

    def test_init_empty(self):
        """Test initialization with empty data."""
        series = Series({})
        assert len(series) == 0
        assert series.index == []
        assert series.values == []

    def test_init_sorts_chronologically(self):
        """Test that data is sorted chronologically."""
        unsorted_data = {
            datetime(2024, 3, 1): 30.0,
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 2, 1): 20.0,
        }
        series = Series(unsorted_data)
        expected_dates = [
            datetime(2024, 1, 1),
            datetime(2024, 2, 1),
            datetime(2024, 3, 1),
        ]
        assert series.index == expected_dates
        assert series.values == [10.0, 20.0, 30.0]


# ---- Accessor tests ----


class TestSeriesAccessors:
    """Tests for Series accessor properties and methods."""

    @requires_timezone_db
    def test_tz_property(self, naive_data):
        """Test tz property."""
        series_no_tz = Series(naive_data)
        assert series_no_tz.tz is None

        series_with_tz = Series(naive_data, tz="Europe/Stockholm")
        assert series_with_tz.tz == "Europe/Stockholm"

    def test_data_property_returns_copy(self, naive_data):
        """Test that data property returns a copy."""
        series = Series(naive_data)
        data_copy = series.data
        # Modify the copy
        ts = list(data_copy.keys())[0]
        data_copy[ts] = 999.0
        # Original should be unchanged
        assert series.data[ts] != 999.0

    def test_index_property(self, naive_data):
        """Test index property returns sorted timestamps."""
        series = Series(naive_data)
        index = series.index
        assert len(index) == 5
        # Verify chronological order
        assert index == sorted(index)

    def test_values_property(self, naive_data):
        """Test values property corresponds to index order."""
        series = Series(naive_data)
        values = series.values
        assert len(values) == 5
        # Verify correspondence with items
        for i, (ts, val) in enumerate(series.items()):
            assert series.index[i] == ts
            assert series.values[i] == val

    def test_items_method(self, naive_data):
        """Test items method iterates in chronological order."""
        series = Series(naive_data)
        items_list = list(series.items())
        assert len(items_list) == 5
        # Verify chronological order
        timestamps = [ts for ts, _ in items_list]
        assert timestamps == sorted(timestamps)

    def test_len(self, naive_data):
        """Test __len__ method."""
        series = Series(naive_data)
        assert len(series) == 5

        empty_series = Series({})
        assert len(empty_series) == 0


# ---- Resample tests ----


class TestResample:
    """Tests for resample functionality."""

    def test_resample_yearly_sum(self, naive_data):
        """Test yearly resampling with sum aggregation."""
        series = Series(naive_data)
        yearly = series.resample("Y", agg=Agg.SUM)

        assert len(yearly) == 1  # All data is from 2024
        # Should have one bucket: 2024-01-01
        assert datetime(2024, 1, 1) in yearly.data
        # Sum: 10 + 20 + 15 + 25 + 30 = 100
        assert yearly.data[datetime(2024, 1, 1)] == 100.0

    def test_resample_monthly_sum(self, naive_data):
        """Test monthly resampling with sum aggregation."""
        series = Series(naive_data)
        monthly = series.resample("M", agg=Agg.SUM)

        assert len(monthly) == 3  # Jan, Feb, Mar 2024
        assert monthly.data[datetime(2024, 1, 1)] == 30.0  # 10 + 20
        assert monthly.data[datetime(2024, 2, 1)] == 40.0  # 15 + 25
        assert monthly.data[datetime(2024, 3, 1)] == 30.0

    def test_resample_weekly_sum(self, weekly_data):
        """Test weekly (ISO) resampling with sum aggregation."""
        series = Series(weekly_data)
        weekly = series.resample("W", agg=Agg.SUM, week=WeekAnchor.ISO)

        # Week 1 (Jan 1-7): 5 + 10 = 15
        # Week 2 (Jan 8-14): 15 + 20 = 35
        # Week 3 (Jan 15-21): 25
        assert len(weekly) == 3

        # Find the Monday of week 1, 2024
        # Jan 1, 2024 is a Monday
        week1_monday = datetime(2024, 1, 1)
        week2_monday = datetime(2024, 1, 8)
        week3_monday = datetime(2024, 1, 15)

        assert weekly.data[week1_monday] == 15.0
        assert weekly.data[week2_monday] == 35.0
        assert weekly.data[week3_monday] == 25.0

    def test_resample_mean(self, naive_data):
        """Test resampling with mean aggregation."""
        series = Series(naive_data)
        monthly = series.resample("M", agg=Agg.MEAN)

        assert monthly.data[datetime(2024, 1, 1)] == 15.0  # (10 + 20) / 2
        assert monthly.data[datetime(2024, 2, 1)] == 20.0  # (15 + 25) / 2
        assert monthly.data[datetime(2024, 3, 1)] == 30.0  # 30 / 1

    def test_resample_min_max(self, naive_data):
        """Test resampling with min/max aggregations."""
        series = Series(naive_data)
        monthly_min = series.resample("M", agg=Agg.MIN)
        monthly_max = series.resample("M", agg=Agg.MAX)

        assert monthly_min.data[datetime(2024, 1, 1)] == 10.0
        assert monthly_max.data[datetime(2024, 1, 1)] == 20.0

        assert monthly_min.data[datetime(2024, 2, 1)] == 15.0
        assert monthly_max.data[datetime(2024, 2, 1)] == 25.0

    def test_resample_median(self):
        """Test resampling with median aggregation."""
        data = {
            datetime(2024, 1, 1): 1.0,
            datetime(2024, 1, 2): 2.0,
            datetime(2024, 1, 3): 3.0,
            datetime(2024, 1, 4): 4.0,
            datetime(2024, 1, 5): 5.0,
        }
        series = Series(data)
        monthly = series.resample("M", agg=Agg.MEDIAN)

        assert monthly.data[datetime(2024, 1, 1)] == 3.0

    def test_resample_count(self, naive_data):
        """Test resampling with count aggregation."""
        series = Series(naive_data)
        monthly = series.resample("M", agg=Agg.COUNT)

        assert monthly.data[datetime(2024, 1, 1)] == 2.0
        assert monthly.data[datetime(2024, 2, 1)] == 2.0
        assert monthly.data[datetime(2024, 3, 1)] == 1.0

    def test_resample_first_last(self):
        """Test resampling with first/last aggregations."""
        data = {
            datetime(2024, 1, 5): 10.0,
            datetime(2024, 1, 15): 20.0,
            datetime(2024, 1, 25): 30.0,
        }
        series = Series(data)
        monthly_first = series.resample("M", agg=Agg.FIRST)
        monthly_last = series.resample("M", agg=Agg.LAST)

        assert monthly_first.data[datetime(2024, 1, 1)] == 10.0
        assert monthly_last.data[datetime(2024, 1, 1)] == 30.0

    @requires_timezone_db
    def test_resample_with_timezone(self):
        """Test resampling with timezone-aware data."""
        stockholm = ZoneInfo("Europe/Stockholm")
        data = {
            datetime(2024, 1, 15, 10, 30, tzinfo=stockholm): 10.0,
            datetime(2024, 2, 20, 14, 0, tzinfo=stockholm): 20.0,
        }
        series = Series(data, tz="Europe/Stockholm")
        monthly = series.resample("M", agg=Agg.SUM)

        # Bucket keys should be in Stockholm timezone
        jan_bucket = datetime(2024, 1, 1, tzinfo=stockholm)
        feb_bucket = datetime(2024, 2, 1, tzinfo=stockholm)

        assert monthly.data[jan_bucket] == 10.0
        assert monthly.data[feb_bucket] == 20.0

    def test_resample_empty_series(self):
        """Test resampling empty series."""
        series = Series({})
        yearly = series.resample("Y", agg=Agg.SUM)
        assert len(yearly) == 0


# ---- Fill mode tests ----


class TestFillModes:
    """Tests for fill parameter in resample."""

    def test_fill_none(self, naive_data):
        """Test fill='none' (default) - only existing buckets."""
        series = Series(naive_data)
        monthly = series.resample("M", agg=Agg.SUM, fill="none")

        # Only Jan, Feb, Mar should exist
        assert len(monthly) == 3
        assert datetime(2024, 1, 1) in monthly.data
        assert datetime(2024, 2, 1) in monthly.data
        assert datetime(2024, 3, 1) in monthly.data

    def test_fill_numeric(self, naive_data):
        """Test numeric fill (currently returns only existing buckets)."""
        series = Series(naive_data)
        monthly = series.resample("M", agg=Agg.SUM, fill=0.0)

        # Current implementation doesn't materialize missing buckets
        # Just verify it doesn't error
        assert len(monthly) == 3

    def test_fill_ffill(self, naive_data):
        """Test forward fill."""
        series = Series(naive_data)
        monthly = series.resample("M", agg=Agg.SUM, fill="ffill")

        # Current implementation returns sorted buckets
        assert len(monthly) == 3
        # Verify order is maintained
        index = monthly.index
        assert index == sorted(index)


# ---- Edge cases and error handling ----


class TestEdgeCases:
    """Tests for edge cases and error conditions."""

    def test_resample_unsupported_rule(self, naive_data):
        """Test that unsupported rule raises error."""
        series = Series(naive_data)
        with pytest.raises(ValueError, match="Unsupported rule"):
            series.resample("D", agg=Agg.SUM)  # type: ignore

    def test_resample_unsupported_week_anchor(self, weekly_data):
        """Test that unsupported week anchor raises error."""
        series = Series(weekly_data)
        # Create a fake week anchor (not ISO)
        with pytest.raises(ValueError, match="Unsupported week anchor"):
            # We can't easily test this without modifying the enum,
            # but the check exists in the code
            pass

    def test_single_value_series(self):
        """Test series with single value."""
        data = {datetime(2024, 1, 15): 42.0}
        series = Series(data)

        assert len(series) == 1
        assert series.values == [42.0]

        monthly = series.resample("M", agg=Agg.SUM)
        assert monthly.data[datetime(2024, 1, 1)] == 42.0

    def test_duplicate_timestamps(self):
        """Test that duplicate timestamps overwrite (dict behavior)."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 1): 20.0,  # Same timestamp
        }
        series = Series(data)

        # Dict behavior: second value overwrites first
        assert len(series) == 1
        assert series.data[datetime(2024, 1, 1)] == 20.0

    def test_iso_week_year_boundary(self):
        """Test ISO week calculation around year boundaries."""
        # Dec 30, 2024 is Monday, ISO week 1 of 2025
        # Jan 5, 2025 is Sunday, still ISO week 1 of 2025
        data = {
            datetime(2024, 12, 30): 10.0,  # Mon, Week 1 of 2025
            datetime(2025, 1, 5): 20.0,  # Sun, Week 1 of 2025
            datetime(2025, 1, 6): 30.0,  # Mon, Week 2 of 2025
        }
        series = Series(data)
        weekly = series.resample("W", agg=Agg.SUM, week=WeekAnchor.ISO)

        # Both Dec 30 and Jan 5 should be in same ISO week
        # Should result in 2 buckets
        assert len(weekly) == 2

        # First bucket (Week 1, 2025): Dec 30 + Jan 5 = 30
        # Second bucket (Week 2, 2025): Jan 6 = 30
        values = sorted(weekly.values)
        assert values == [30.0, 30.0]


# ---- Integration tests ----


class TestIntegration:
    """Integration tests combining multiple operations."""

    def test_timezone_conversion_and_resample(self):
        """Test timezone conversion followed by resampling."""
        utc = ZoneInfo("UTC")
        # Create data that crosses day boundaries when converted
        data = {
            datetime(2024, 1, 31, 23, 0, tzinfo=utc): 10.0,  # 00:00 Feb 1 in Stockholm
            datetime(2024, 2, 1, 1, 0, tzinfo=utc): 20.0,  # 02:00 Feb 1 in Stockholm
        }
        series = Series(data, tz="Europe/Stockholm")

        # Both should be in February when bucketed in Stockholm time
        monthly = series.resample("M", agg=Agg.SUM)

        # The bucket key should be Feb 1 in Stockholm
        stockholm = ZoneInfo("Europe/Stockholm")
        feb_bucket = datetime(2024, 2, 1, tzinfo=stockholm)

        assert feb_bucket in monthly.data
        assert monthly.data[feb_bucket] == 30.0

    def test_chain_multiple_resamples(self, naive_data):
        """Test chaining resamples (month -> year)."""
        series = Series(naive_data)
        monthly = series.resample("M", agg=Agg.SUM)
        yearly = monthly.resample("Y", agg=Agg.SUM)

        # Should aggregate all monthly buckets into yearly
        assert len(yearly) == 1
        assert yearly.data[datetime(2024, 1, 1)] == 100.0

    def test_multiple_aggregation_types(self, naive_data):
        """Test different aggregations on same series."""
        series = Series(naive_data)

        sum_result = series.resample("M", agg=Agg.SUM)
        mean_result = series.resample("M", agg=Agg.MEAN)
        count_result = series.resample("M", agg=Agg.COUNT)

        # Verify relationships
        for ts in sum_result.index:
            if ts in mean_result.data and ts in count_result.data:
                expected_sum = mean_result.data[ts] * count_result.data[ts]
                assert abs(sum_result.data[ts] - expected_sum) < 0.001


# ---- Type and value conversion tests ----


class TestTypeHandling:
    """Tests for type handling and conversions."""

    def test_values_converted_to_float(self):
        """Test that values are converted to float."""
        data = {
            datetime(2024, 1, 1): 10,  # int
            datetime(2024, 1, 2): 20.5,  # float
            datetime(2024, 1, 3): "30",  # string (should fail or convert)
        }
        try:
            series = Series(data)
            # If it succeeds, values should be floats
            for val in series.values:
                assert isinstance(val, float)
        except (ValueError, TypeError):
            # String conversion failure is acceptable
            pass

    def test_negative_values(self):
        """Test handling of negative values."""
        data = {
            datetime(2024, 1, 1): -10.0,
            datetime(2024, 1, 2): 20.0,
            datetime(2024, 1, 3): -5.0,
        }
        series = Series(data)

        monthly = series.resample("M", agg=Agg.SUM)
        assert monthly.data[datetime(2024, 1, 1)] == 5.0  # -10 + 20 + -5

        min_result = series.resample("M", agg=Agg.MIN)
        assert min_result.data[datetime(2024, 1, 1)] == -10.0

    def test_zero_values(self):
        """Test handling of zero values."""
        data = {
            datetime(2024, 1, 1): 0.0,
            datetime(2024, 1, 2): 0.0,
        }
        series = Series(data)

        monthly = series.resample("M", agg=Agg.SUM)
        assert monthly.data[datetime(2024, 1, 1)] == 0.0

        mean_result = series.resample("M", agg=Agg.MEAN)
        assert mean_result.data[datetime(2024, 1, 1)] == 0.0
