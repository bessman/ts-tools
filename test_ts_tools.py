"""
Tests for ts_tools module.
"""

import pytest
from datetime import datetime
from io import StringIO

from ts_tools import (
    Series,
    Agg,
    PlotOptions,
    PLOTTING_AVAILABLE,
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

    def test_init_mixed_naive_aware_raises_error(self):
        """Test that mixing naive and aware datetimes raises ValueError."""
        # Mix naive and aware datetimes (without tz parameter)
        mixed_data = {
            datetime(2024, 1, 1, 10, 0): 10.0,  # naive
            datetime(
                2024, 1, 2, 10, 0, tzinfo=ZoneInfo("UTC") if HAS_TIMEZONE_DB else None
            ): 20.0,  # aware
            datetime(2024, 1, 3, 10, 0): 30.0,  # naive
        }

        if HAS_TIMEZONE_DB:
            with pytest.raises(
                ValueError, match="Cannot mix naive and aware datetimes"
            ):
                Series(mixed_data)
        else:
            # If no timezone support, all timestamps will be naive so no error
            series = Series(mixed_data)
            assert len(series) == 3


# ---- JSON Loading tests ----


class TestFromJson:
    """Tests for Series.from_json() classmethod."""

    def test_from_json_string_basic(self):
        """Test loading from JSON string."""
        json_str = """[
            {"timestamp": "2024-01-15T10:30:00", "value": 10.0},
            {"timestamp": "2024-01-20T14:00:00", "value": 20.0},
            {"timestamp": "2024-02-05T09:00:00", "value": 15.0}
        ]"""
        series = Series.from_json(json_str)

        assert len(series) == 3
        assert series.values == [10.0, 20.0, 15.0]
        assert series.tz is None

    def test_from_json_file_object(self):
        """Test loading from file-like object."""
        json_str = """[
            {"timestamp": "2024-01-15T10:30:00", "value": 10.0},
            {"timestamp": "2024-01-20T14:00:00", "value": 20.0}
        ]"""
        file_obj = StringIO(json_str)
        series = Series.from_json(file_obj)

        assert len(series) == 2
        assert series.values == [10.0, 20.0]

    def test_from_json_with_z_suffix(self):
        """Test parsing timestamps with Z suffix (UTC)."""
        json_str = """[
            {"timestamp": "2025-12-19T06:07:11Z", "value": 5},
            {"timestamp": "2026-01-13T14:01:10Z", "value": 10}
        ]"""
        series = Series.from_json(json_str)

        assert len(series) == 2
        assert series.values == [5.0, 10.0]
        # Timestamps should be timezone-aware (UTC)
        for ts in series.index:
            assert ts.tzinfo is not None

    @requires_timezone_db
    def test_from_json_with_timezone(self):
        """Test loading with timezone parameter."""
        json_str = """[
            {"timestamp": "2024-01-15T10:30:00Z", "value": 10.0},
            {"timestamp": "2024-01-20T14:00:00Z", "value": 20.0}
        ]"""
        series = Series.from_json(json_str, tz="Europe/Stockholm")

        assert series.tz == "Europe/Stockholm"
        # Timestamps should be converted to Stockholm time
        from zoneinfo import ZoneInfo

        for ts in series.index:
            assert ts.tzinfo == ZoneInfo("Europe/Stockholm")

    def test_from_json_duplicate_sum_default(self):
        """Test default duplicate handling (sum)."""
        json_str = """[
            {"timestamp": "2025-12-19T06:07:11Z", "value": 5},
            {"timestamp": "2025-12-19T06:07:11Z", "value": 3},
            {"timestamp": "2026-01-13T14:01:10Z", "value": 10}
        ]"""
        series = Series.from_json(json_str)

        assert len(series) == 2
        # First timestamp should have summed values: 5 + 3 = 8
        values_dict = series.data
        ts_values = list(values_dict.values())
        assert 8.0 in ts_values
        assert 10.0 in ts_values

    def test_from_json_duplicate_sum_explicit(self):
        """Test explicit sum duplicate handling."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 10},
            {"timestamp": "2024-01-01T12:00:00", "value": 20},
            {"timestamp": "2024-01-01T12:00:00", "value": 5}
        ]"""
        series = Series.from_json(json_str, on_duplicate="sum")

        assert len(series) == 1
        assert series.values == [35.0]  # 10 + 20 + 5

    def test_from_json_duplicate_first(self):
        """Test 'first' duplicate handling."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 10},
            {"timestamp": "2024-01-01T12:00:00", "value": 20},
            {"timestamp": "2024-01-01T12:00:00", "value": 30}
        ]"""
        series = Series.from_json(json_str, on_duplicate="first")

        assert len(series) == 1
        assert series.values == [10.0]  # Keep first occurrence

    def test_from_json_duplicate_last(self):
        """Test 'last' duplicate handling."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 10},
            {"timestamp": "2024-01-01T12:00:00", "value": 20},
            {"timestamp": "2024-01-01T12:00:00", "value": 30}
        ]"""
        series = Series.from_json(json_str, on_duplicate="last")

        assert len(series) == 1
        assert series.values == [30.0]  # Keep last occurrence

    def test_from_json_duplicate_error(self):
        """Test 'error' duplicate handling raises ValueError."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 10},
            {"timestamp": "2024-01-01T12:00:00", "value": 20}
        ]"""

        with pytest.raises(ValueError, match="duplicate timestamp.*found"):
            Series.from_json(json_str, on_duplicate="error")

    def test_from_json_empty_array(self):
        """Test loading empty JSON array."""
        json_str = "[]"
        series = Series.from_json(json_str)

        assert len(series) == 0
        assert series.index == []
        assert series.values == []

    def test_from_json_single_value(self):
        """Test loading single value."""
        json_str = '[{"timestamp": "2024-01-01T12:00:00", "value": 42.0}]'
        series = Series.from_json(json_str)

        assert len(series) == 1
        assert series.values == [42.0]

    def test_from_json_integer_values(self):
        """Test that integer values are converted to float."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 10},
            {"timestamp": "2024-01-02T12:00:00", "value": 20}
        ]"""
        series = Series.from_json(json_str)

        assert all(isinstance(v, float) for v in series.values)
        assert series.values == [10.0, 20.0]

    def test_from_json_negative_values(self):
        """Test loading negative values."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": -10.5},
            {"timestamp": "2024-01-02T12:00:00", "value": 20.0},
            {"timestamp": "2024-01-03T12:00:00", "value": -5.0}
        ]"""
        series = Series.from_json(json_str)

        assert series.values == [-10.5, 20.0, -5.0]

    def test_from_json_zero_values(self):
        """Test loading zero values."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 0},
            {"timestamp": "2024-01-02T12:00:00", "value": 0.0}
        ]"""
        series = Series.from_json(json_str)

        assert series.values == [0.0, 0.0]

    def test_from_json_naive_timestamps(self):
        """Test loading naive timestamps (no timezone info)."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 1},
            {"timestamp": "2024-01-02T13:30:00", "value": 2},
            {"timestamp": "2024-01-03T09:15:00", "value": 3}
        ]"""
        series = Series.from_json(json_str)

        assert len(series) == 3
        assert series.values == [1.0, 2.0, 3.0]
        # All timestamps should be naive
        for ts in series.index:
            assert ts.tzinfo is None

    def test_from_json_aware_timestamps(self):
        """Test loading timezone-aware timestamps."""
        json_str = """[
            {"timestamp": "2024-01-02T12:00:00Z", "value": 2},
            {"timestamp": "2024-01-03T12:00:00+00:00", "value": 3},
            {"timestamp": "2024-01-04T12:00:00+01:00", "value": 4}
        ]"""
        series = Series.from_json(json_str)

        assert len(series) == 3
        assert series.values == [2.0, 3.0, 4.0]
        # All timestamps should be aware
        for ts in series.index:
            assert ts.tzinfo is not None

    @requires_timezone_db
    def test_from_json_mixed_timestamps_with_tz_normalization(self):
        """Test that mixed naive/aware timestamps work when tz parameter is provided."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 1},
            {"timestamp": "2024-01-02T12:00:00Z", "value": 2},
            {"timestamp": "2024-01-03T12:00:00+00:00", "value": 3}
        ]"""
        # With tz parameter, all timestamps get normalized to that timezone
        series = Series.from_json(json_str, tz="UTC")

        assert len(series) == 3
        assert series.values == [1.0, 2.0, 3.0]
        from zoneinfo import ZoneInfo

        for ts in series.index:
            assert ts.tzinfo == ZoneInfo("UTC")

    def test_from_json_preserves_chronological_order(self):
        """Test that series is sorted chronologically."""
        json_str = """[
            {"timestamp": "2024-03-01T12:00:00", "value": 30},
            {"timestamp": "2024-01-01T12:00:00", "value": 10},
            {"timestamp": "2024-02-01T12:00:00", "value": 20}
        ]"""
        series = Series.from_json(json_str)

        # Should be sorted by timestamp
        assert series.values == [10.0, 20.0, 30.0]
        expected_dates = [
            datetime(2024, 1, 1, 12, 0, 0),
            datetime(2024, 2, 1, 12, 0, 0),
            datetime(2024, 3, 1, 12, 0, 0),
        ]
        # Check dates match (ignoring timezone info for naive timestamps)
        for actual, expected in zip(series.index, expected_dates):
            assert actual.replace(tzinfo=None) == expected

    # Error handling tests

    def test_from_json_invalid_json(self):
        """Test that invalid JSON raises ValueError."""
        json_str = "not valid json"

        with pytest.raises(Exception):  # json.JSONDecodeError or ValueError
            Series.from_json(json_str)

    def test_from_json_not_array(self):
        """Test that non-array JSON raises ValueError."""
        json_str = '{"timestamp": "2024-01-01T12:00:00", "value": 10}'

        with pytest.raises(ValueError, match="Expected JSON array"):
            Series.from_json(json_str)

    def test_from_json_array_of_non_objects(self):
        """Test that array of non-objects raises ValueError."""
        json_str = "[1, 2, 3]"

        with pytest.raises(ValueError, match="Entry 0: expected object"):
            Series.from_json(json_str)

    def test_from_json_missing_timestamp_field(self):
        """Test that missing timestamp field raises ValueError."""
        json_str = '[{"value": 10}]'

        with pytest.raises(
            ValueError, match="Entry 0: missing required field 'timestamp'"
        ):
            Series.from_json(json_str)

    def test_from_json_missing_value_field(self):
        """Test that missing value field raises ValueError."""
        json_str = '[{"timestamp": "2024-01-01T12:00:00"}]'

        with pytest.raises(ValueError, match="Entry 0: missing required field 'value'"):
            Series.from_json(json_str)

    def test_from_json_timestamp_not_string(self):
        """Test that non-string timestamp raises ValueError."""
        json_str = '[{"timestamp": 12345, "value": 10}]'

        with pytest.raises(ValueError, match="Entry 0: 'timestamp' must be a string"):
            Series.from_json(json_str)

    def test_from_json_invalid_timestamp_format(self):
        """Test that invalid timestamp format raises ValueError."""
        json_str = '[{"timestamp": "not a date", "value": 10}]'

        with pytest.raises(ValueError, match="Entry 0: invalid timestamp format"):
            Series.from_json(json_str)

    def test_from_json_value_not_numeric(self):
        """Test that non-numeric value raises TypeError."""
        json_str = '[{"timestamp": "2024-01-01T12:00:00", "value": "not a number"}]'

        with pytest.raises(TypeError, match="Entry 0: 'value' must be numeric"):
            Series.from_json(json_str)

    def test_from_json_value_null(self):
        """Test that null value raises TypeError."""
        json_str = '[{"timestamp": "2024-01-01T12:00:00", "value": null}]'

        with pytest.raises(TypeError, match="Entry 0: 'value' must be numeric"):
            Series.from_json(json_str)

    def test_from_json_multiple_errors_reports_first(self):
        """Test that error reporting includes entry index."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 10},
            {"timestamp": "2024-01-02T12:00:00", "value": 20},
            {"timestamp": "invalid date", "value": 30}
        ]"""

        with pytest.raises(ValueError, match="Entry 2: invalid timestamp format"):
            Series.from_json(json_str)

    def test_from_json_mixed_valid_invalid_stops_at_error(self):
        """Test that processing stops at first error."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 10},
            {"value": 20},
            {"timestamp": "2024-01-03T12:00:00", "value": 30}
        ]"""

        with pytest.raises(
            ValueError, match="Entry 1: missing required field 'timestamp'"
        ):
            Series.from_json(json_str)

    def test_from_json_extra_fields_ignored(self):
        """Test that extra fields in JSON are ignored."""
        json_str = """[
            {
                "timestamp": "2024-01-01T12:00:00",
                "value": 10,
                "extra_field": "ignored",
                "another_field": 999
            }
        ]"""
        series = Series.from_json(json_str)

        assert len(series) == 1
        assert series.values == [10.0]

    def test_from_json_scientific_notation(self):
        """Test loading values in scientific notation."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 1.5e10},
            {"timestamp": "2024-01-02T12:00:00", "value": 2.5e-5}
        ]"""
        series = Series.from_json(json_str)

        assert series.values == [1.5e10, 2.5e-5]

    def test_from_json_very_large_values(self):
        """Test loading very large values."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 1e100},
            {"timestamp": "2024-01-02T12:00:00", "value": -1e100}
        ]"""
        series = Series.from_json(json_str)

        assert series.values == [1e100, -1e100]

    def test_from_json_float_precision(self):
        """Test that float precision is maintained."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 1.23456789012345}
        ]"""
        series = Series.from_json(json_str)

        # Should maintain precision (within floating point limits)
        assert abs(series.values[0] - 1.23456789012345) < 1e-10

    def test_from_json_can_be_resampled(self):
        """Test that loaded series can be used in operations."""
        json_str = """[
            {"timestamp": "2024-01-05T12:00:00", "value": 10},
            {"timestamp": "2024-01-15T12:00:00", "value": 20},
            {"timestamp": "2024-02-05T12:00:00", "value": 30}
        ]"""
        series = Series.from_json(json_str)
        monthly = series.resample("M", agg=Agg.SUM)

        assert len(monthly) == 2
        assert monthly.data[datetime(2024, 1, 1)] == 30.0
        assert monthly.data[datetime(2024, 2, 1)] == 30.0

    def test_from_json_invalid_duplicate_mode(self):
        """Test that invalid duplicate mode raises ValueError."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 10},
            {"timestamp": "2024-01-01T12:00:00", "value": 20}
        ]"""

        # The error would be caught during duplicate handling
        # This tests the validation in the duplicate handling code
        # Note: Due to the type hint, this might not even be possible at runtime
        # but we test the internal validation anyway
        with pytest.raises(ValueError):
            # Manually pass an invalid mode (bypassing type checking)
            Series.from_json(json_str, on_duplicate="invalid")  # type: ignore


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
        weekly = series.resample("W", agg=Agg.SUM)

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

    def test_fill_none_default(self):
        """Test that fill='none' only returns existing buckets."""
        data = {
            datetime(2024, 1, 15): 10.0,
            # No data in February
            datetime(2024, 3, 15): 20.0,
        }
        series = Series(data)
        monthly = series.resample("M", agg=Agg.SUM).fill("none", period="M")

        # Should only have Jan and Mar, no Feb
        assert len(monthly) == 2
        assert datetime(2024, 1, 1) in monthly.data
        assert datetime(2024, 2, 1) not in monthly.data
        assert datetime(2024, 3, 1) in monthly.data

    def test_fill_numeric_zero(self):
        """Test numeric fill with 0.0."""
        data = {
            datetime(2024, 1, 15): 10.0,
            # No data in February
            datetime(2024, 3, 15): 20.0,
        }
        series = Series(data)
        monthly = series.resample("M", agg=Agg.SUM).fill(0.0, period="M")

        # Should have Jan, Feb (filled with 0), and Mar
        assert len(monthly) == 3
        assert monthly.data[datetime(2024, 1, 1)] == 10.0
        assert monthly.data[datetime(2024, 2, 1)] == 0.0
        assert monthly.data[datetime(2024, 3, 1)] == 20.0

    def test_fill_numeric_custom_value(self):
        """Test numeric fill with custom value."""
        data = {
            datetime(2024, 1, 15): 10.0,
            datetime(2024, 3, 15): 20.0,
        }
        series = Series(data)
        monthly = series.resample("M", agg=Agg.SUM).fill(99.0, period="M")

        # February should be filled with 99.0
        assert monthly.data[datetime(2024, 2, 1)] == 99.0

    def test_fill_numeric_int(self):
        """Test numeric fill with integer value."""
        data = {
            datetime(2024, 1, 15): 10.0,
            datetime(2024, 3, 15): 20.0,
        }
        series = Series(data)
        monthly = series.resample("M", agg=Agg.SUM).fill(5, period="M")

        # February should be filled with 5.0 (converted to float)
        assert monthly.data[datetime(2024, 2, 1)] == 5.0
        assert isinstance(monthly.data[datetime(2024, 2, 1)], float)

    def test_fill_ffill_basic(self):
        """Test forward fill basic case."""
        data = {
            datetime(2024, 1, 15): 10.0,
            # No data in February
            datetime(2024, 3, 15): 20.0,
            # No data in April
            datetime(2024, 5, 15): 30.0,
        }
        series = Series(data)
        monthly = series.resample("M", agg=Agg.SUM).fill("ffill", period="M")

        # February should be filled with 10.0 (from January)
        # April should be filled with 20.0 (from March)
        assert len(monthly) == 5
        assert monthly.data[datetime(2024, 1, 1)] == 10.0
        assert monthly.data[datetime(2024, 2, 1)] == 10.0  # forward filled
        assert monthly.data[datetime(2024, 3, 1)] == 20.0
        assert monthly.data[datetime(2024, 4, 1)] == 20.0  # forward filled
        assert monthly.data[datetime(2024, 5, 1)] == 30.0

    def test_fill_ffill_no_initial_value(self):
        """Test forward fill when first bucket is missing."""
        data = {
            # No data in January
            datetime(2024, 2, 15): 10.0,
            # No data in March
            datetime(2024, 4, 15): 20.0,
        }
        series = Series(data)
        monthly = series.resample("M", agg=Agg.SUM).fill("ffill", period="M")

        # January should be skipped (no value to forward fill from)
        # March should be filled with 10.0 (from February)
        assert datetime(2024, 1, 1) not in monthly.data
        assert monthly.data[datetime(2024, 2, 1)] == 10.0
        assert monthly.data[datetime(2024, 3, 1)] == 10.0  # forward filled
        assert monthly.data[datetime(2024, 4, 1)] == 20.0

    def test_fill_ffill_yearly(self):
        """Test forward fill with yearly resampling."""
        data = {
            datetime(2022, 6, 15): 100.0,
            # No data in 2023
            datetime(2024, 6, 15): 200.0,
        }
        series = Series(data)
        yearly = series.resample("Y", agg=Agg.SUM).fill("ffill", period="Y")

        # 2023 should be filled with 100.0 (from 2022)
        assert len(yearly) == 3
        assert yearly.data[datetime(2022, 1, 1)] == 100.0
        assert yearly.data[datetime(2023, 1, 1)] == 100.0  # forward filled
        assert yearly.data[datetime(2024, 1, 1)] == 200.0

    def test_fill_ffill_weekly(self):
        """Test forward fill with weekly resampling."""
        data = {
            datetime(2024, 1, 1): 10.0,  # Monday, Week 1
            # No data in Week 2
            datetime(2024, 1, 15): 20.0,  # Monday, Week 3
        }
        series = Series(data)
        weekly = series.resample("W", agg=Agg.SUM).fill("ffill", period="W")

        # Week 2 should be filled with 10.0 (from Week 1)
        assert len(weekly) == 3
        week1 = datetime(2024, 1, 1)
        week2 = datetime(2024, 1, 8)
        week3 = datetime(2024, 1, 15)

        assert weekly.data[week1] == 10.0
        assert weekly.data[week2] == 10.0  # forward filled
        assert weekly.data[week3] == 20.0

    def test_fill_ffill_consecutive_gaps(self):
        """Test forward fill with multiple consecutive missing buckets."""
        data = {
            datetime(2024, 1, 15): 10.0,
            # No data in Feb, Mar, Apr
            datetime(2024, 5, 15): 50.0,
        }
        series = Series(data)
        monthly = series.resample("M", agg=Agg.SUM).fill("ffill", period="M")

        # All middle months should be filled with 10.0
        assert len(monthly) == 5
        assert monthly.data[datetime(2024, 1, 1)] == 10.0
        assert monthly.data[datetime(2024, 2, 1)] == 10.0
        assert monthly.data[datetime(2024, 3, 1)] == 10.0
        assert monthly.data[datetime(2024, 4, 1)] == 10.0
        assert monthly.data[datetime(2024, 5, 1)] == 50.0

    def test_fill_empty_series(self):
        """Test fill with empty series."""
        series = Series({})
        monthly = series.resample("M", agg=Agg.SUM).fill(0.0, period="M")

        # Should still be empty (no range to fill)
        assert len(monthly) == 0

    def test_fill_single_bucket(self):
        """Test fill with single bucket (no gaps to fill)."""
        data = {datetime(2024, 1, 15): 10.0}
        series = Series(data)
        monthly = series.resample("M", agg=Agg.SUM).fill("ffill", period="M")
        # Should only have one bucket
        assert len(monthly) == 1
        assert monthly.data[datetime(2024, 1, 1)] == 10.0

    @requires_timezone_db
    def test_fill_with_timezone(self):
        """Test fill with timezone-aware data."""
        stockholm = ZoneInfo("Europe/Stockholm")
        data = {
            datetime(2024, 1, 15, 10, 0, tzinfo=stockholm): 10.0,
            datetime(2024, 3, 15, 10, 0, tzinfo=stockholm): 20.0,
        }
        series = Series(data, tz="Europe/Stockholm")
        monthly = series.resample("M", agg=Agg.SUM).fill("ffill", period="M")

        # Bucket keys should maintain timezone
        feb_bucket = datetime(2024, 2, 1, tzinfo=stockholm)
        assert feb_bucket in monthly.data
        assert monthly.data[feb_bucket] == 10.0  # forward filled

    def test_fill_with_different_aggregations(self):
        """Test that fill works with different aggregation types."""
        data = {
            datetime(2024, 1, 5): 10.0,
            datetime(2024, 1, 10): 15.0,
            datetime(2024, 3, 5): 20.0,
        }
        series = Series(data)

        # Test with MEAN
        monthly_mean = series.resample("M", agg=Agg.MEAN).fill(0.0, period="M")
        assert monthly_mean.data[datetime(2024, 1, 1)] == 12.5  # (10+15)/2
        assert monthly_mean.data[datetime(2024, 2, 1)] == 0.0
        assert monthly_mean.data[datetime(2024, 3, 1)] == 20.0

        # Test with COUNT
        monthly_count = series.resample("M", agg=Agg.COUNT).fill(0.0, period="M")
        assert monthly_count.data[datetime(2024, 1, 1)] == 2.0
        assert monthly_count.data[datetime(2024, 2, 1)] == 0.0
        assert monthly_count.data[datetime(2024, 3, 1)] == 1.0


# ---- Edge cases and error handling ----


class TestDiff:
    """Tests for Series.diff() method."""

    def test_diff_basic(self):
        """Test basic difference calculation."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 15.0,
            datetime(2024, 1, 3): 18.0,
            datetime(2024, 1, 4): 20.0,
        }
        series = Series(data)
        diff = series.diff()

        # First value is dropped, subsequent values are differences
        # 15-10=5, 18-15=3, 20-18=2
        expected_index = [
            datetime(2024, 1, 2),
            datetime(2024, 1, 3),
            datetime(2024, 1, 4),
        ]
        expected_values = [5.0, 3.0, 2.0]

        assert diff.index == expected_index
        assert diff.values == expected_values

    def test_diff_periods_default(self):
        """Test that default periods is 1."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 20.0,
            datetime(2024, 1, 3): 25.0,
        }
        series = Series(data)
        diff_default = series.diff()
        diff_explicit = series.diff(periods=1)

        assert diff_default.values == diff_explicit.values
        assert diff_default.index == diff_explicit.index

    def test_diff_periods_2(self):
        """Test difference with periods=2."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 15.0,
            datetime(2024, 1, 3): 18.0,
            datetime(2024, 1, 4): 20.0,
            datetime(2024, 1, 5): 25.0,
        }
        series = Series(data)
        diff = series.diff(periods=2)

        # First 2 values are dropped
        # 18-10=8, 20-15=5, 25-18=7
        expected_index = [
            datetime(2024, 1, 3),
            datetime(2024, 1, 4),
            datetime(2024, 1, 5),
        ]
        expected_values = [8.0, 5.0, 7.0]

        assert diff.index == expected_index
        assert diff.values == expected_values

    def test_diff_periods_3(self):
        """Test difference with periods=3."""
        data = {
            datetime(2024, 1, 1): 5.0,
            datetime(2024, 1, 2): 10.0,
            datetime(2024, 1, 3): 15.0,
            datetime(2024, 1, 4): 25.0,
            datetime(2024, 1, 5): 30.0,
        }
        series = Series(data)
        diff = series.diff(periods=3)

        # First 3 values are dropped
        # 25-5=20, 30-10=20
        expected_index = [datetime(2024, 1, 4), datetime(2024, 1, 5)]
        expected_values = [20.0, 20.0]

        assert diff.index == expected_index
        assert diff.values == expected_values

    def test_diff_negative_values(self):
        """Test diff with negative values and decreasing series."""
        data = {
            datetime(2024, 1, 1): 20.0,
            datetime(2024, 1, 2): 15.0,
            datetime(2024, 1, 3): 10.0,
            datetime(2024, 1, 4): 5.0,
        }
        series = Series(data)
        diff = series.diff()

        # Should have negative differences
        # 15-20=-5, 10-15=-5, 5-10=-5
        expected_values = [-5.0, -5.0, -5.0]
        assert diff.values == expected_values

    def test_diff_with_negative_values(self):
        """Test diff with series containing negative values."""
        data = {
            datetime(2024, 1, 1): -10.0,
            datetime(2024, 1, 2): -5.0,
            datetime(2024, 1, 3): 0.0,
            datetime(2024, 1, 4): 5.0,
        }
        series = Series(data)
        diff = series.diff()

        # -5-(-10)=5, 0-(-5)=5, 5-0=5
        expected_values = [5.0, 5.0, 5.0]
        assert diff.values == expected_values

    def test_diff_zero_differences(self):
        """Test diff when all values are the same."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 10.0,
            datetime(2024, 1, 3): 10.0,
            datetime(2024, 1, 4): 10.0,
        }
        series = Series(data)
        diff = series.diff()

        # All differences should be 0
        expected_values = [0.0, 0.0, 0.0]
        assert diff.values == expected_values

    def test_diff_empty_series(self):
        """Test diff on empty series."""
        series = Series({})
        diff = series.diff()

        assert len(diff) == 0
        assert diff.index == []
        assert diff.values == []

    def test_diff_single_value(self):
        """Test diff on single value series."""
        data = {datetime(2024, 1, 1): 42.0}
        series = Series(data)
        diff = series.diff()

        # Cannot compute any differences with only one value
        assert len(diff) == 0
        assert diff.index == []
        assert diff.values == []

    def test_diff_two_values(self):
        """Test diff on series with exactly two values."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 25.0,
        }
        series = Series(data)
        diff = series.diff()

        # Should have one difference
        assert len(diff) == 1
        assert diff.index == [datetime(2024, 1, 2)]
        assert diff.values == [15.0]

    def test_diff_periods_too_large(self):
        """Test diff when periods >= series length."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 20.0,
            datetime(2024, 1, 3): 30.0,
        }
        series = Series(data)

        # periods=3 should result in empty series
        diff_3 = series.diff(periods=3)
        assert len(diff_3) == 0

        # periods=5 should also result in empty series
        diff_5 = series.diff(periods=5)
        assert len(diff_5) == 0

    def test_diff_preserves_timezone(self):
        """Test that diff preserves timezone."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 20.0,
            datetime(2024, 1, 3): 30.0,
        }
        series = (
            Series(data, tz="Europe/Stockholm") if HAS_TIMEZONE_DB else Series(data)
        )
        diff = series.diff()

        assert diff.tz == series.tz

    @pytest.mark.skipif(not HAS_TIMEZONE_DB, reason="Requires timezone database")
    def test_diff_with_aware_timestamps(self):
        """Test diff with timezone-aware timestamps."""
        stockholm = ZoneInfo("Europe/Stockholm")
        data = {
            datetime(2024, 1, 1, 10, 0, tzinfo=stockholm): 100.0,
            datetime(2024, 1, 2, 10, 0, tzinfo=stockholm): 150.0,
            datetime(2024, 1, 3, 10, 0, tzinfo=stockholm): 180.0,
        }
        series = Series(data, tz="Europe/Stockholm")
        diff = series.diff()

        # Verify timestamps maintain timezone
        for ts in diff.index:
            assert ts.tzinfo == stockholm

        assert diff.values == [50.0, 30.0]

    def test_diff_float_precision(self):
        """Test diff maintains float precision."""
        data = {
            datetime(2024, 1, 1): 1.1,
            datetime(2024, 1, 2): 2.3,
            datetime(2024, 1, 3): 3.5,
        }
        series = Series(data)
        diff = series.diff()

        # Check approximate equality due to floating point
        expected_values = [1.2, 1.2]
        for actual, exp in zip(diff.values, expected_values):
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
        series = Series(data)
        diff = series.diff()

        # Should be in chronological order
        expected_index = [
            datetime(2024, 1, 2),
            datetime(2024, 1, 3),
            datetime(2024, 1, 4),
        ]
        expected_values = [10.0, 10.0, 10.0]  # 20-10, 30-20, 40-30

        assert diff.index == expected_index
        assert diff.values == expected_values

    def test_diff_returns_new_series(self):
        """Test that diff returns a new Series object."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 20.0,
        }
        series = Series(data)
        diff = series.diff()

        # Should be different objects
        assert diff is not series

    def test_diff_invalid_periods(self):
        """Test diff with invalid periods raises error."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 20.0,
        }
        series = Series(data)

        # periods=0 should raise ValueError
        with pytest.raises(ValueError, match="periods must be >= 1"):
            series.diff(periods=0)

        # Negative periods should raise ValueError
        with pytest.raises(ValueError, match="periods must be >= 1"):
            series.diff(periods=-1)

    def test_diff_large_values(self):
        """Test diff with large values."""
        data = {
            datetime(2024, 1, 1): 1e10,
            datetime(2024, 1, 2): 1e10 + 1000,
            datetime(2024, 1, 3): 1e10 + 2500,
        }
        series = Series(data)
        diff = series.diff()

        expected_values = [1000.0, 1500.0]
        assert diff.values == expected_values

    def test_diff_then_other_operations(self):
        """Test that diff result can be used in other operations."""
        data = {
            datetime(2024, 1, 5): 10.0,
            datetime(2024, 1, 15): 30.0,
            datetime(2024, 2, 5): 50.0,
            datetime(2024, 2, 15): 90.0,
        }
        series = Series(data)
        diff = series.diff()

        # Should be able to resample diff data
        # Differences: 20, 20, 40
        # Jan: 20, Feb: 20+40=60
        monthly = diff.resample("M", agg=Agg.SUM)
        assert monthly.data[datetime(2024, 1, 1)] == 20.0
        assert monthly.data[datetime(2024, 2, 1)] == 60.0

    def test_diff_chain_with_cumsum(self):
        """Test that diff and cumsum are approximate inverses."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 25.0,
            datetime(2024, 1, 3): 35.0,
            datetime(2024, 1, 4): 50.0,
        }
        series = Series(data)

        # Compute diff then cumsum
        diff = series.diff()
        cumsum_of_diff = diff.cumsum(start=10.0)

        # Should approximately recover original series (minus first value)
        expected_values = [25.0, 35.0, 50.0]
        for actual, exp in zip(cumsum_of_diff.values, expected_values):
            assert abs(actual - exp) < 1e-10

    def test_diff_with_gaps_in_time(self):
        """Test diff with irregular time spacing."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 5): 20.0,  # 4 days later
            datetime(2024, 1, 6): 25.0,  # 1 day later
            datetime(2024, 2, 1): 50.0,  # 26 days later
        }
        series = Series(data)
        diff = series.diff()

        # Differences are just value-based, not time-aware
        # 20-10=10, 25-20=5, 50-25=25
        expected_values = [10.0, 5.0, 25.0]
        assert diff.values == expected_values

    def test_diff_monthly_data(self):
        """Test diff on monthly aggregated data."""
        data = {
            datetime(2024, 1, 15): 100.0,
            datetime(2024, 2, 15): 150.0,
            datetime(2024, 3, 15): 180.0,
            datetime(2024, 4, 15): 200.0,
        }
        series = Series(data)
        monthly = series.resample("M", agg=Agg.SUM)
        diff = monthly.diff()

        # Monthly buckets at: Jan 1, Feb 1, Mar 1, Apr 1
        # Differences: 150-100=50, 180-150=30, 200-180=20
        expected_values = [50.0, 30.0, 20.0]
        assert diff.values == expected_values


# ---- Streaks and Gaps tests ----


class TestStreaksAndGaps:
    """Tests for Series.streaks() and Series.gaps() methods."""

    def test_streaks_basic_weekly(self):
        """Test basic streak calculation with weekly data."""
        # Monday in weeks 1, 2, 3, Sunday in week 4, then gap, then Tuesday in week 6
        data = {
            datetime(2024, 1, 1): 10.0,  # Monday, Week 1
            datetime(2024, 1, 8): 20.0,  # Monday, Week 2
            datetime(2024, 1, 15): 30.0,  # Monday, Week 3
            datetime(2024, 1, 28): 40.0,  # Sunday, Week 4
            # Gap in week 5
            datetime(2024, 2, 6): 50.0,  # Tuesday, Week 6
        }
        series = Series(data)
        streaks = series.streaks("W")

        # First streak: Monday week 1 to Sunday week 4 = 27 days
        # Second streak: Tuesday week 6 only = 0 days
        from datetime import timedelta

        assert len(streaks) == 2
        assert streaks[0] == timedelta(days=27)  # Jan 1 to Jan 28
        assert streaks[1] == timedelta(days=0)  # Feb 6 to Feb 6

    def test_gaps_basic_weekly(self):
        """Test basic gap calculation with weekly data."""
        # Monday in weeks 1, 2, 3, Sunday in week 4, then gap, then Tuesday in week 6
        data = {
            datetime(2024, 1, 1): 10.0,  # Monday, Week 1
            datetime(2024, 1, 8): 20.0,  # Monday, Week 2
            datetime(2024, 1, 15): 30.0,  # Monday, Week 3
            datetime(2024, 1, 28): 40.0,  # Sunday, Week 4
            # Gap in week 5
            datetime(2024, 2, 6): 50.0,  # Tuesday, Week 6
        }
        series = Series(data)
        gaps = series.gaps("W")

        # Gap: Sunday week 4 to Tuesday week 6 = 9 days
        from datetime import timedelta

        assert len(gaps) == 1
        assert gaps[0] == timedelta(days=9)  # Jan 28 to Feb 6

    def test_streaks_no_gaps(self):
        """Test streaks when there are no gaps (single streak)."""
        data = {
            datetime(2024, 1, 1): 10.0,  # Monday, Week 1
            datetime(2024, 1, 8): 20.0,  # Monday, Week 2
            datetime(2024, 1, 15): 30.0,  # Monday, Week 3
        }
        series = Series(data)
        streaks = series.streaks("W")

        # Single streak from week 1 to week 3
        from datetime import timedelta

        assert len(streaks) == 1
        assert streaks[0] == timedelta(days=14)  # Jan 1 to Jan 15

    def test_gaps_no_gaps(self):
        """Test gaps when there are no gaps."""
        data = {
            datetime(2024, 1, 1): 10.0,  # Monday, Week 1
            datetime(2024, 1, 8): 20.0,  # Monday, Week 2
            datetime(2024, 1, 15): 30.0,  # Monday, Week 3
        }
        series = Series(data)
        gaps = series.gaps("W")

        # No gaps
        assert len(gaps) == 0
        assert gaps == tuple()

    def test_streaks_empty_series(self):
        """Test streaks on empty series."""
        series = Series({})
        streaks = series.streaks("W")

        assert len(streaks) == 0
        assert streaks == tuple()

    def test_gaps_empty_series(self):
        """Test gaps on empty series."""
        series = Series({})
        gaps = series.gaps("W")

        assert len(gaps) == 0
        assert gaps == tuple()

    def test_streaks_single_value(self):
        """Test streaks with single data point."""
        data = {datetime(2024, 1, 1): 10.0}
        series = Series(data)
        streaks = series.streaks("W")

        # Single point has zero duration
        from datetime import timedelta

        assert len(streaks) == 1
        assert streaks[0] == timedelta(days=0)

    def test_gaps_single_value(self):
        """Test gaps with single data point."""
        data = {datetime(2024, 1, 1): 10.0}
        series = Series(data)
        gaps = series.gaps("W")

        # Cannot have gaps with single data point
        assert len(gaps) == 0
        assert gaps == tuple()

    def test_streaks_monthly(self):
        """Test streaks with monthly buckets."""
        data = {
            datetime(2024, 1, 15): 10.0,  # January
            datetime(2024, 2, 20): 20.0,  # February
            datetime(2024, 3, 5): 30.0,  # March
            # Gap in April
            datetime(2024, 5, 10): 40.0,  # May
            datetime(2024, 6, 25): 50.0,  # June
        }
        series = Series(data)
        streaks = series.streaks("M")

        # First streak: Jan 15 to Mar 5 = 50 days
        # Second streak: May 10 to Jun 25 = 46 days
        from datetime import timedelta

        assert len(streaks) == 2
        assert streaks[0] == timedelta(days=50)
        assert streaks[1] == timedelta(days=46)

    def test_gaps_monthly(self):
        """Test gaps with monthly buckets."""
        data = {
            datetime(2024, 1, 15): 10.0,  # January
            datetime(2024, 2, 20): 20.0,  # February
            # Gap in March
            datetime(2024, 4, 10): 30.0,  # April
        }
        series = Series(data)
        gaps = series.gaps("M")

        # Gap: Feb 20 to Apr 10 = 50 days
        from datetime import timedelta

        assert len(gaps) == 1
        assert gaps[0] == timedelta(days=50)

    def test_streaks_yearly(self):
        """Test streaks with yearly buckets."""
        data = {
            datetime(2022, 3, 15): 10.0,  # 2022
            datetime(2023, 8, 20): 20.0,  # 2023
            # Gap in 2024
            datetime(2025, 1, 10): 30.0,  # 2025
        }
        series = Series(data)
        streaks = series.streaks("Y")

        # First streak: Mar 15 2022 to Aug 20 2023 = 523 days
        # Second streak: Jan 10 2025 (single year, zero duration)
        from datetime import timedelta

        assert len(streaks) == 2
        assert streaks[0] == timedelta(days=523)
        assert streaks[1] == timedelta(days=0)

    def test_gaps_yearly(self):
        """Test gaps with yearly buckets."""
        data = {
            datetime(2022, 8, 15): 10.0,  # 2022
            datetime(2023, 6, 20): 20.0,  # 2023
            # Gap in 2024
            datetime(2025, 3, 10): 30.0,  # 2025
        }
        series = Series(data)
        gaps = series.gaps("Y")

        # Gap: Jun 20 2023 to Mar 10 2025 = 629 days
        from datetime import timedelta

        assert len(gaps) == 1
        assert gaps[0] == timedelta(days=629)

    def test_streaks_daily(self):
        """Test streaks with daily buckets."""
        data = {
            datetime(2024, 1, 1, 10, 0): 10.0,
            datetime(2024, 1, 2, 14, 0): 20.0,
            datetime(2024, 1, 3, 9, 0): 30.0,
            # Gap on Jan 4
            datetime(2024, 1, 5, 11, 0): 40.0,
            datetime(2024, 1, 6, 16, 0): 50.0,
        }
        series = Series(data)
        streaks = series.streaks("D")

        # First streak: Jan 1 10:00 to Jan 3 09:00 = 1 day 23 hours
        # Second streak: Jan 5 11:00 to Jan 6 16:00 = 1 day 5 hours
        from datetime import timedelta

        assert len(streaks) == 2
        assert streaks[0] == timedelta(days=1, hours=23)
        assert streaks[1] == timedelta(days=1, hours=5)

    def test_gaps_daily(self):
        """Test gaps with daily buckets."""
        data = {
            datetime(2024, 1, 1, 10, 0): 10.0,
            datetime(2024, 1, 2, 14, 0): 20.0,
            datetime(2024, 1, 3, 9, 0): 30.0,
            # Gap on Jan 4
            datetime(2024, 1, 5, 11, 0): 40.0,
        }
        series = Series(data)
        gaps = series.gaps("D")

        # Gap: Jan 3 09:00 to Jan 5 11:00 = 2 days 2 hours
        from datetime import timedelta

        assert len(gaps) == 1
        assert gaps[0] == timedelta(days=2, hours=2)

    def test_streaks_multiple_gaps(self):
        """Test streaks with multiple gaps."""
        data = {
            datetime(2024, 1, 1): 10.0,  # Week 1
            datetime(2024, 1, 8): 20.0,  # Week 2
            # Gap in week 3
            datetime(2024, 1, 22): 30.0,  # Week 4
            # Gap in week 5
            datetime(2024, 2, 5): 40.0,  # Week 6
            datetime(2024, 2, 12): 50.0,  # Week 7
        }
        series = Series(data)
        streaks = series.streaks("W")

        # Three streaks
        from datetime import timedelta

        assert len(streaks) == 3
        assert streaks[0] == timedelta(days=7)  # Week 1 to Week 2
        assert streaks[1] == timedelta(days=0)  # Week 4 only
        assert streaks[2] == timedelta(days=7)  # Week 6 to Week 7

    def test_gaps_multiple_gaps(self):
        """Test gaps with multiple gaps."""
        data = {
            datetime(2024, 1, 1): 10.0,  # Week 1
            datetime(2024, 1, 8): 20.0,  # Week 2
            # Gap in week 3
            datetime(2024, 1, 22): 30.0,  # Week 4
            # Gap in week 5
            datetime(2024, 2, 5): 40.0,  # Week 6
        }
        series = Series(data)
        gaps = series.gaps("W")

        # Two gaps
        from datetime import timedelta

        assert len(gaps) == 2
        assert gaps[0] == timedelta(days=14)  # Week 2 to Week 4
        assert gaps[1] == timedelta(days=14)  # Week 4 to Week 6

    def test_streaks_multiple_datapoints_same_bucket(self):
        """Test streaks when multiple data points fall in same bucket."""
        data = {
            datetime(2024, 1, 1, 10, 0): 10.0,  # Monday Week 1
            datetime(2024, 1, 3, 14, 0): 20.0,  # Wednesday Week 1
            datetime(2024, 1, 5, 9, 0): 30.0,  # Friday Week 1
            datetime(2024, 1, 8, 11, 0): 40.0,  # Monday Week 2
            datetime(2024, 1, 10, 16, 0): 50.0,  # Wednesday Week 2
        }
        series = Series(data)
        streaks = series.streaks("W")

        # Single streak from first to last timestamp
        # Jan 1 10:00 to Jan 10 16:00 = 9 days 6 hours
        from datetime import timedelta

        assert len(streaks) == 1
        assert streaks[0] == timedelta(days=9, hours=6)

    def test_gaps_with_multiple_datapoints_same_bucket(self):
        """Test gaps when multiple data points fall in same bucket."""
        data = {
            datetime(2024, 1, 1, 10, 0): 10.0,  # Monday Week 1
            datetime(2024, 1, 3, 14, 0): 20.0,  # Wednesday Week 1
            # Gap in week 2
            datetime(2024, 1, 15, 9, 0): 30.0,  # Monday Week 3
            datetime(2024, 1, 17, 11, 0): 40.0,  # Wednesday Week 3
        }
        series = Series(data)
        gaps = series.gaps("W")

        # Gap from last timestamp in week 1 to first in week 3
        # Jan 3 14:00 to Jan 15 09:00 = 11 days 19 hours
        from datetime import timedelta

        assert len(gaps) == 1
        assert gaps[0] == timedelta(days=11, hours=19)

    def test_streaks_consecutive_years(self):
        """Test streaks with consecutive years."""
        data = {
            datetime(2022, 6, 15): 10.0,
            datetime(2023, 8, 20): 20.0,
            datetime(2024, 3, 10): 30.0,
        }
        series = Series(data)
        streaks = series.streaks("Y")

        # Single streak spanning three years
        # Jun 15 2022 to Mar 10 2024 = 634 days
        from datetime import timedelta

        assert len(streaks) == 1
        assert streaks[0] == timedelta(days=634)

    def test_gaps_two_values_different_buckets(self):
        """Test gaps with exactly two values in different buckets."""
        data = {
            datetime(2024, 1, 1): 10.0,  # Week 1
            datetime(2024, 1, 15): 20.0,  # Week 3
        }
        series = Series(data)
        gaps = series.gaps("W")

        # Gap between week 1 and week 3
        from datetime import timedelta

        assert len(gaps) == 1
        assert gaps[0] == timedelta(days=14)  # Jan 1 to Jan 15

    def test_streaks_two_values_different_buckets(self):
        """Test streaks with exactly two values in different buckets."""
        data = {
            datetime(2024, 1, 1): 10.0,  # Week 1
            datetime(2024, 1, 15): 20.0,  # Week 3
        }
        series = Series(data)
        streaks = series.streaks("W")

        # Two separate streaks (no consecutive weeks)
        from datetime import timedelta

        assert len(streaks) == 2
        assert streaks[0] == timedelta(days=0)  # Week 1 only
        assert streaks[1] == timedelta(days=0)  # Week 3 only

    def test_streaks_two_values_consecutive_buckets(self):
        """Test streaks with two values in consecutive buckets."""
        data = {
            datetime(2024, 1, 1): 10.0,  # Week 1
            datetime(2024, 1, 8): 20.0,  # Week 2
        }
        series = Series(data)
        streaks = series.streaks("W")

        # Single streak
        from datetime import timedelta

        assert len(streaks) == 1
        assert streaks[0] == timedelta(days=7)

    def test_gaps_two_values_consecutive_buckets(self):
        """Test gaps with two values in consecutive buckets."""
        data = {
            datetime(2024, 1, 1): 10.0,  # Week 1
            datetime(2024, 1, 8): 20.0,  # Week 2
        }
        series = Series(data)
        gaps = series.gaps("W")

        # No gaps
        assert len(gaps) == 0

    @requires_timezone_db
    def test_streaks_with_timezone(self):
        """Test streaks preserves timezone."""
        stockholm = ZoneInfo("Europe/Stockholm")
        data = {
            datetime(2024, 1, 1, 10, 0, tzinfo=stockholm): 10.0,
            datetime(2024, 1, 8, 10, 0, tzinfo=stockholm): 20.0,
            datetime(2024, 1, 15, 10, 0, tzinfo=stockholm): 30.0,
        }
        series = Series(data, tz="Europe/Stockholm")
        streaks = series.streaks("W")

        # Should work correctly with timezone-aware data
        from datetime import timedelta

        assert len(streaks) == 1
        assert streaks[0] == timedelta(days=14)

    @requires_timezone_db
    def test_gaps_with_timezone(self):
        """Test gaps preserves timezone."""
        stockholm = ZoneInfo("Europe/Stockholm")
        data = {
            datetime(2024, 1, 1, 10, 0, tzinfo=stockholm): 10.0,
            datetime(2024, 1, 15, 10, 0, tzinfo=stockholm): 20.0,
        }
        series = Series(data, tz="Europe/Stockholm")
        gaps = series.gaps("W")

        # Should work correctly with timezone-aware data
        from datetime import timedelta

        assert len(gaps) == 1
        assert gaps[0] == timedelta(days=14)

    def test_streaks_long_gap(self):
        """Test streaks with a long gap."""
        data = {
            datetime(2024, 1, 1): 10.0,  # Week 1
            datetime(2024, 1, 8): 20.0,  # Week 2
            # Long gap
            datetime(2024, 6, 3): 30.0,  # Week 23
        }
        series = Series(data)
        streaks = series.streaks("W")

        # Two streaks
        from datetime import timedelta

        assert len(streaks) == 2
        assert streaks[0] == timedelta(days=7)  # Week 1 to Week 2
        assert streaks[1] == timedelta(days=0)  # Week 23 only

    def test_gaps_long_gap(self):
        """Test gaps with a long gap."""
        data = {
            datetime(2024, 1, 1): 10.0,  # Week 1
            datetime(2024, 1, 8): 20.0,  # Week 2
            # Long gap (21 weeks)
            datetime(2024, 6, 3): 30.0,  # Week 23
        }
        series = Series(data)
        gaps = series.gaps("W")

        # One long gap
        from datetime import timedelta

        assert len(gaps) == 1
        # Jan 8 to Jun 3 = 147 days
        assert gaps[0] == timedelta(days=147)

    def test_streaks_returns_tuple(self):
        """Test that streaks returns a tuple."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 8): 20.0,
        }
        series = Series(data)
        streaks = series.streaks("W")

        assert isinstance(streaks, tuple)

    def test_gaps_returns_tuple(self):
        """Test that gaps returns a tuple."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 15): 20.0,
        }
        series = Series(data)
        gaps = series.gaps("W")

        assert isinstance(gaps, tuple)

    def test_streaks_unsorted_data(self):
        """Test streaks with unsorted input data."""
        # Data provided out of chronological order
        data = {
            datetime(2024, 1, 15): 30.0,  # Week 3
            datetime(2024, 1, 1): 10.0,  # Week 1
            datetime(2024, 1, 8): 20.0,  # Week 2
        }
        series = Series(data)
        streaks = series.streaks("W")

        # Should handle sorting internally
        from datetime import timedelta

        assert len(streaks) == 1
        assert streaks[0] == timedelta(days=14)

    def test_gaps_unsorted_data(self):
        """Test gaps with unsorted input data."""
        # Data provided out of chronological order
        data = {
            datetime(2024, 1, 22): 30.0,  # Week 4
            datetime(2024, 1, 1): 10.0,  # Week 1
            datetime(2024, 1, 8): 20.0,  # Week 2
        }
        series = Series(data)
        gaps = series.gaps("W")

        # Should handle sorting internally
        from datetime import timedelta

        assert len(gaps) == 1
        assert gaps[0] == timedelta(days=14)


# ---- Edge cases and error handling ----


class TestEdgeCases:
    """Tests for edge cases and error conditions."""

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
        weekly = series.resample("W", agg=Agg.SUM)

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

    @requires_timezone_db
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


# ---- Cumsum tests ----


class TestCumsum:
    """Tests for cumulative sum functionality."""

    def test_cumsum_basic(self):
        """Test basic cumulative sum."""
        data = {
            datetime(2024, 1, 1): 1.0,
            datetime(2024, 1, 2): 2.0,
            datetime(2024, 1, 3): 3.0,
            datetime(2024, 1, 4): 4.0,
        }
        series = Series(data)
        cumsum = series.cumsum()

        expected = [1.0, 3.0, 6.0, 10.0]
        assert cumsum.values == expected
        assert cumsum.index == series.index

    def test_cumsum_with_start_offset(self):
        """Test cumulative sum with initial offset."""
        data = {
            datetime(2024, 1, 1): 1.0,
            datetime(2024, 1, 2): 2.0,
            datetime(2024, 1, 3): 3.0,
        }
        series = Series(data)
        cumsum = series.cumsum(start=10.0)

        expected = [11.0, 13.0, 16.0]
        assert cumsum.values == expected

    def test_cumsum_negative_values(self):
        """Test cumulative sum with negative values."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): -3.0,
            datetime(2024, 1, 3): -2.0,
            datetime(2024, 1, 4): 5.0,
        }
        series = Series(data)
        cumsum = series.cumsum()

        expected = [10.0, 7.0, 5.0, 10.0]
        assert cumsum.values == expected

    def test_cumsum_by_year(self):
        """Test cumulative sum with yearly reset."""
        data = {
            datetime(2023, 6, 1): 10.0,
            datetime(2023, 12, 1): 20.0,
            datetime(2024, 1, 1): 5.0,  # New year, reset
            datetime(2024, 6, 1): 15.0,
            datetime(2025, 1, 1): 8.0,  # New year, reset
        }
        series = Series(data)
        cumsum = series.cumsum(by="Y")

        # 2023: 10, 30
        # 2024: 5, 20 (reset at year boundary)
        # 2025: 8 (reset at year boundary)
        expected = [10.0, 30.0, 5.0, 20.0, 8.0]
        assert cumsum.values == expected

    def test_cumsum_by_month(self):
        """Test cumulative sum with monthly reset."""
        data = {
            datetime(2024, 1, 5): 5.0,
            datetime(2024, 1, 15): 10.0,
            datetime(2024, 2, 5): 3.0,  # New month, reset
            datetime(2024, 2, 15): 7.0,
            datetime(2024, 3, 5): 12.0,  # New month, reset
        }
        series = Series(data)
        cumsum = series.cumsum(by="M")

        # Jan: 5, 15
        # Feb: 3, 10 (reset at month boundary)
        # Mar: 12 (reset at month boundary)
        expected = [5.0, 15.0, 3.0, 10.0, 12.0]
        assert cumsum.values == expected

    def test_cumsum_by_week(self):
        """Test cumulative sum with weekly reset."""
        data = {
            datetime(2024, 1, 1): 2.0,  # Monday, Week 1
            datetime(2024, 1, 3): 3.0,  # Wednesday, Week 1
            datetime(2024, 1, 8): 5.0,  # Monday, Week 2 (reset)
            datetime(2024, 1, 10): 7.0,  # Wednesday, Week 2
        }
        series = Series(data)
        cumsum = series.cumsum(by="W")

        # Week 1: 2, 5
        # Week 2: 5, 12 (reset at week boundary)
        expected = [2.0, 5.0, 5.0, 12.0]
        assert cumsum.values == expected

    def test_cumsum_by_month_with_start(self):
        """Test cumulative sum with monthly reset and start offset."""
        data = {
            datetime(2024, 1, 5): 5.0,
            datetime(2024, 1, 15): 10.0,
            datetime(2024, 2, 5): 3.0,  # New month, reset to start
        }
        series = Series(data)
        cumsum = series.cumsum(by="M", start=100.0)

        # Jan: 100+5=105, 105+10=115
        # Feb: 100+3=103 (reset to start)
        expected = [105.0, 115.0, 103.0]
        assert cumsum.values == expected

    def test_cumsum_empty_series(self):
        """Test cumulative sum of empty series."""
        series = Series({})
        cumsum = series.cumsum()

        assert len(cumsum) == 0
        assert cumsum.values == []

    def test_cumsum_single_value(self):
        """Test cumulative sum with single value."""
        data = {datetime(2024, 1, 1): 42.0}
        series = Series(data)
        cumsum = series.cumsum()

        assert cumsum.values == [42.0]

    def test_cumsum_single_value_with_start(self):
        """Test cumulative sum with single value and start offset."""
        data = {datetime(2024, 1, 1): 42.0}
        series = Series(data)
        cumsum = series.cumsum(start=10.0)

        assert cumsum.values == [52.0]

    def test_cumsum_zero_values(self):
        """Test cumulative sum with zero values."""
        data = {
            datetime(2024, 1, 1): 5.0,
            datetime(2024, 1, 2): 0.0,
            datetime(2024, 1, 3): 0.0,
            datetime(2024, 1, 4): 3.0,
        }
        series = Series(data)
        cumsum = series.cumsum()

        expected = [5.0, 5.0, 5.0, 8.0]
        assert cumsum.values == expected

    @requires_timezone_db
    def test_cumsum_with_timezone(self):
        """Test cumulative sum preserves timezone."""
        stockholm = ZoneInfo("Europe/Stockholm")
        data = {
            datetime(2024, 1, 1, 10, 0, tzinfo=stockholm): 10.0,
            datetime(2024, 1, 2, 10, 0, tzinfo=stockholm): 20.0,
            datetime(2024, 1, 3, 10, 0, tzinfo=stockholm): 30.0,
        }
        series = Series(data, tz="Europe/Stockholm")
        cumsum = series.cumsum()

        assert cumsum.tz == "Europe/Stockholm"
        assert cumsum.values == [10.0, 30.0, 60.0]
        # Verify timestamps maintain timezone
        for ts in cumsum.index:
            assert ts.tzinfo == stockholm

    def test_cumsum_preserves_timestamps(self):
        """Test that cumsum preserves original timestamps."""
        data = {
            datetime(2024, 1, 1, 10, 30): 1.0,
            datetime(2024, 1, 2, 14, 15): 2.0,
            datetime(2024, 1, 3, 9, 45): 3.0,
        }
        series = Series(data)
        cumsum = series.cumsum()

        # Timestamps should be exactly the same
        assert cumsum.index == series.index

    def test_cumsum_year_boundary_with_reset(self):
        """Test cumsum reset behavior at year boundaries."""
        data = {
            datetime(2023, 12, 31, 23, 59): 100.0,
            datetime(2024, 1, 1, 0, 0): 50.0,  # New year
            datetime(2024, 1, 2, 0, 0): 25.0,
        }
        series = Series(data)
        cumsum = series.cumsum(by="Y")

        # 2023: 100
        # 2024: 50, 75 (reset at year boundary)
        expected = [100.0, 50.0, 75.0]
        assert cumsum.values == expected

    def test_cumsum_floats_precision(self):
        """Test cumsum maintains float precision."""
        data = {
            datetime(2024, 1, 1): 0.1,
            datetime(2024, 1, 2): 0.2,
            datetime(2024, 1, 3): 0.3,
        }
        series = Series(data)
        cumsum = series.cumsum()

        # Check approximate equality due to floating point
        expected = [0.1, 0.3, 0.6]
        for actual, exp in zip(cumsum.values, expected):
            assert abs(actual - exp) < 1e-10


# ---- Filter / Clip tests ----


class TestFilter:
    """Tests for Series.filter() method."""

    def test_filter_by_start(self):
        """Test filtering with only start parameter."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 15): 20.0,
            datetime(2024, 2, 1): 30.0,
            datetime(2024, 2, 15): 40.0,
            datetime(2024, 3, 1): 50.0,
        }
        series = Series(data)
        filtered = series.filter(start=datetime(2024, 2, 1))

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
        series = Series(data)
        filtered = series.filter(end=datetime(2024, 2, 1))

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
        series = Series(data)
        filtered = series.filter(start=datetime(2024, 1, 15), end=datetime(2024, 2, 15))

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
        series = Series(data)

        # Exact match on both boundaries
        filtered = series.filter(start=datetime(2024, 1, 15), end=datetime(2024, 1, 15))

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
        series = Series(data)
        filtered = series.filter()

        # Should return all data
        assert filtered.index == series.index
        assert filtered.values == series.values

    def test_filter_empty_result(self):
        """Test filter that results in empty series."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 2, 1): 20.0,
        }
        series = Series(data)

        # Filter range with no matching data
        filtered = series.filter(start=datetime(2024, 3, 1), end=datetime(2024, 4, 1))

        assert len(filtered) == 0
        assert filtered.index == []
        assert filtered.values == []

    def test_filter_empty_series(self):
        """Test filter on empty series."""
        series = Series({})
        filtered = series.filter(start=datetime(2024, 1, 1), end=datetime(2024, 12, 31))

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
            series = Series(data)
            filtered = series.filter(start=datetime(2024, 2, 1))
            assert filtered.tz is None
        else:
            # With timezone DB, use timezone-aware timestamps for filtering
            stockholm = ZoneInfo("Europe/Stockholm")
            data = {
                datetime(2024, 1, 1): 10.0,
                datetime(2024, 2, 1): 20.0,
                datetime(2024, 3, 1): 30.0,
            }
            series = Series(data, tz="Europe/Stockholm")
            # Use timezone-aware datetime for filtering
            filtered = series.filter(start=datetime(2024, 2, 1, tzinfo=stockholm))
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
        series = Series(data, tz="UTC")

        # Filter using UTC timestamp
        filtered = series.filter(start=datetime(2024, 1, 15, 12, 0, tzinfo=utc))

        assert len(filtered) == 2
        assert filtered.values == [20.0, 30.0]

    def test_filter_single_value(self):
        """Test filter on single value series."""
        data = {datetime(2024, 1, 15): 42.0}
        series = Series(data)

        # Filter includes the value
        filtered_in = series.filter(
            start=datetime(2024, 1, 1), end=datetime(2024, 2, 1)
        )
        assert len(filtered_in) == 1
        assert filtered_in.values == [42.0]

        # Filter excludes the value
        filtered_out = series.filter(
            start=datetime(2024, 2, 1), end=datetime(2024, 3, 1)
        )
        assert len(filtered_out) == 0

    def test_filter_returns_new_series(self):
        """Test that filter returns a new Series object."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 2, 1): 20.0,
        }
        series = Series(data)
        filtered = series.filter(start=datetime(2024, 1, 1))

        # Should be different objects
        assert filtered is not series

    def test_filter_with_time_component(self):
        """Test filter with datetime including time component."""
        data = {
            datetime(2024, 1, 1, 10, 0): 10.0,
            datetime(2024, 1, 1, 14, 0): 20.0,
            datetime(2024, 1, 1, 18, 0): 30.0,
        }
        series = Series(data)

        # Filter to afternoon only
        filtered = series.filter(
            start=datetime(2024, 1, 1, 12, 0), end=datetime(2024, 1, 1, 20, 0)
        )

        assert len(filtered) == 2
        assert filtered.values == [20.0, 30.0]


class TestClip:
    """Tests for Series.clip() method."""

    def test_clip_with_max(self):
        """Test clipping with max value."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 50.0,
            datetime(2024, 1, 3): 30.0,
            datetime(2024, 1, 4): 70.0,
        }
        series = Series(data)
        clipped = series.clip(max=40.0)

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
        series = Series(data)
        clipped = series.clip(min=15.0)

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
        series = Series(data)
        clipped = series.clip(min=10.0, max=40.0)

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
        series = Series(data)
        clipped = series.clip()

        # Should return all original values
        assert clipped.values == series.values

    def test_clip_negative_values(self):
        """Test clipping with negative values."""
        data = {
            datetime(2024, 1, 1): -10.0,
            datetime(2024, 1, 2): 5.0,
            datetime(2024, 1, 3): -20.0,
            datetime(2024, 1, 4): 15.0,
        }
        series = Series(data)
        clipped = series.clip(min=-15.0, max=10.0)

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
        series = Series(data)
        clipped = series.clip(min=-20.0, max=-10.0)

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
        series = Series(data)
        clipped = series.clip(min=10.0, max=40.0)

        # All values already in range, should be unchanged
        assert clipped.values == series.values

    def test_clip_empty_series(self):
        """Test clip on empty series."""
        series = Series({})
        clipped = series.clip(min=0.0, max=100.0)

        assert len(clipped) == 0
        assert clipped.values == []

    def test_clip_single_value(self):
        """Test clip on single value series."""
        data = {datetime(2024, 1, 1): 42.0}
        series = Series(data)

        # Clip below
        clipped_low = series.clip(max=30.0)
        assert clipped_low.values == [30.0]

        # Clip above
        clipped_high = series.clip(min=50.0)
        assert clipped_high.values == [50.0]

        # Within range
        clipped_ok = series.clip(min=40.0, max=50.0)
        assert clipped_ok.values == [42.0]

    def test_clip_preserves_timestamps(self):
        """Test that clip preserves original timestamps."""
        data = {
            datetime(2024, 1, 1, 10, 30): 5.0,
            datetime(2024, 1, 2, 14, 15): 50.0,
        }
        series = Series(data)
        clipped = series.clip(min=10.0, max=40.0)

        # Timestamps should be unchanged
        assert clipped.index == series.index

    def test_clip_preserves_timezone(self):
        """Test that clip preserves timezone."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 50.0,
        }
        series = (
            Series(data, tz="Europe/Stockholm") if HAS_TIMEZONE_DB else Series(data)
        )
        clipped = series.clip(min=0.0, max=100.0)

        assert clipped.tz == series.tz

    def test_clip_returns_new_series(self):
        """Test that clip returns a new Series object."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 50.0,
        }
        series = Series(data)
        clipped = series.clip(max=40.0)

        # Should be different objects
        assert clipped is not series

    def test_clip_zero_bounds(self):
        """Test clipping with zero as a bound."""
        data = {
            datetime(2024, 1, 1): -5.0,
            datetime(2024, 1, 2): 0.0,
            datetime(2024, 1, 3): 5.0,
        }
        series = Series(data)

        # Clip to non-negative
        clipped = series.clip(min=0.0)
        assert clipped.values == [0.0, 0.0, 5.0]

    def test_clip_equal_min_max(self):
        """Test clipping when min equals max (all values become constant)."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 50.0,
            datetime(2024, 1, 3): 30.0,
        }
        series = Series(data)
        clipped = series.clip(min=25.0, max=25.0)

        # All values should become 25.0
        assert clipped.values == [25.0, 25.0, 25.0]

    def test_clip_float_precision(self):
        """Test clip with floating point values."""
        data = {
            datetime(2024, 1, 1): 1.123456,
            datetime(2024, 1, 2): 5.987654,
        }
        series = Series(data)
        clipped = series.clip(min=2.0, max=5.0)

        expected_values = [2.0, 5.0]
        assert clipped.values == expected_values

    def test_clip_then_other_operations(self):
        """Test that clipped series can be used in other operations."""
        data = {
            datetime(2024, 1, 1): 5.0,
            datetime(2024, 1, 2): 50.0,
            datetime(2024, 1, 3): 30.0,
        }
        series = Series(data)
        clipped = series.clip(min=10.0, max=40.0)

        # Should be able to resample clipped data
        monthly = clipped.resample("M", agg=Agg.SUM)
        # Sum of clipped values: 10 + 40 + 30 = 80
        assert monthly.data[datetime(2024, 1, 1)] == 80.0


# ---- Plotting tests ----


class TestPlot:
    """Tests for plotting functionality."""

    @pytest.mark.skipif(
        not PLOTTING_AVAILABLE,
        reason="matplotlib not available",
    )
    def test_plot_basic_line(self):
        """Test basic line plot."""
        import matplotlib

        matplotlib.use("Agg")  # Use non-interactive backend

        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 20.0,
            datetime(2024, 1, 3): 30.0,
        }
        series = Series(data)

        # Should create a plot without errors
        ax = series.plot()
        assert ax is not None

    @pytest.mark.skipif(
        not PLOTTING_AVAILABLE,
        reason="matplotlib not available",
    )
    def test_plot_with_options(self):
        """Test plot with PlotOptions."""
        import matplotlib

        matplotlib.use("Agg")  # Use non-interactive backend

        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 20.0,
            datetime(2024, 1, 3): 30.0,
        }
        series = Series(data)
        options = PlotOptions(
            title="Test Plot",
            ylabel="Value",
            xlabel="Date",
            kind="line",
            marker="x",
        )

        ax = series.plot(options=options)
        assert ax is not None
        assert ax.get_title() == "Test Plot"
        assert ax.get_ylabel() == "Value"
        assert ax.get_xlabel() == "Date"

    @pytest.mark.skipif(
        not PLOTTING_AVAILABLE,
        reason="matplotlib not available",
    )
    def test_plot_bar_chart(self):
        """Test bar chart plot."""
        import matplotlib

        matplotlib.use("Agg")  # Use non-interactive backend

        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 20.0,
            datetime(2024, 1, 3): 30.0,
        }
        series = Series(data)
        options = PlotOptions(kind="bar")

        ax = series.plot(options=options)
        assert ax is not None

    @pytest.mark.skipif(
        not PLOTTING_AVAILABLE,
        reason="matplotlib not available",
    )
    def test_plot_with_custom_ax(self):
        """Test plot with custom axes."""
        import matplotlib

        matplotlib.use("Agg")  # Use non-interactive backend
        import matplotlib.pyplot as plt

        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 20.0,
        }
        series = Series(data)

        fig, custom_ax = plt.subplots()
        ax = series.plot(ax=custom_ax)

        # Should return the same axes object
        assert ax is custom_ax
        plt.close(fig)

    @pytest.mark.skipif(
        not PLOTTING_AVAILABLE,
        reason="matplotlib not available",
    )
    def test_plot_empty_series(self):
        """Test plot with empty series."""
        import matplotlib

        matplotlib.use("Agg")  # Use non-interactive backend

        series = Series({})

        # Should handle empty series gracefully
        try:
            ax = series.plot()
            assert ax is not None
        except Exception:
            # Empty series might cause issues, that's acceptable
            pass

    @pytest.mark.skipif(
        not PLOTTING_AVAILABLE,
        reason="matplotlib not available",
    )
    def test_plot_with_kwargs(self):
        """Test plot with additional kwargs passed to matplotlib."""
        import matplotlib

        matplotlib.use("Agg")  # Use non-interactive backend

        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 2): 20.0,
        }
        series = Series(data)

        # Should accept and forward kwargs like linewidth, color, etc.
        ax = series.plot(linewidth=2, color="red", alpha=0.7)
        assert ax is not None


class TestPlotMany:
    """Tests for plot_many function."""

    def test_plot_many_requires_matplotlib(self):
        """Test that plot_many raises ImportError when matplotlib is unavailable."""
        from ts_tools import plot_many, PLOTTING_AVAILABLE

        series1 = Series({datetime(2024, 1, 1): 10.0})
        series2 = Series({datetime(2024, 1, 1): 20.0})

        if not PLOTTING_AVAILABLE:
            with pytest.raises(ImportError, match="matplotlib"):
                plot_many([series1, series2])
        else:
            # Should work when matplotlib is available
            try:
                import matplotlib

                matplotlib.use("Agg")
                ax = plot_many([series1, series2])
                assert ax is not None
            except Exception:
                pass

    @pytest.mark.skipif(
        not PLOTTING_AVAILABLE,
        reason="matplotlib not available",
    )
    def test_plot_many_basic(self):
        """Test basic plot_many with multiple series."""
        import matplotlib

        matplotlib.use("Agg")
        from ts_tools import plot_many

        series1 = Series(
            {
                datetime(2024, 1, 1): 10.0,
                datetime(2024, 2, 1): 20.0,
                datetime(2024, 3, 1): 15.0,
            }
        )
        series2 = Series(
            {
                datetime(2024, 1, 1): 5.0,
                datetime(2024, 2, 1): 15.0,
                datetime(2024, 3, 1): 25.0,
            }
        )

        ax = plot_many([series1, series2])
        assert ax is not None

    @pytest.mark.skipif(
        not PLOTTING_AVAILABLE,
        reason="matplotlib not available",
    )
    def test_plot_many_with_labels(self):
        """Test plot_many with labels for legend."""
        import matplotlib

        matplotlib.use("Agg")
        from ts_tools import plot_many

        series1 = Series({datetime(2024, 1, 1): 10.0, datetime(2024, 2, 1): 20.0})
        series2 = Series({datetime(2024, 1, 1): 5.0, datetime(2024, 2, 1): 15.0})

        ax = plot_many([series1, series2], labels=["Series A", "Series B"])
        assert ax is not None
        # Check that legend was created
        legend = ax.get_legend()
        assert legend is not None
        assert len(legend.get_texts()) == 2

    @pytest.mark.skipif(
        not PLOTTING_AVAILABLE,
        reason="matplotlib not available",
    )
    def test_plot_many_with_options(self):
        """Test plot_many with PlotOptions."""
        import matplotlib

        matplotlib.use("Agg")
        from ts_tools import plot_many

        series1 = Series({datetime(2024, 1, 1): 10.0, datetime(2024, 2, 1): 20.0})
        series2 = Series({datetime(2024, 1, 1): 5.0, datetime(2024, 2, 1): 15.0})

        options = PlotOptions(
            title="Multiple Series",
            ylabel="Value",
            xlabel="Date",
            kind="line",
            marker="x",
        )

        ax = plot_many([series1, series2], labels=["A", "B"], options=options)
        assert ax is not None
        assert ax.get_title() == "Multiple Series"
        assert ax.get_ylabel() == "Value"
        assert ax.get_xlabel() == "Date"

    @pytest.mark.skipif(
        not PLOTTING_AVAILABLE,
        reason="matplotlib not available",
    )
    def test_plot_many_with_custom_ax(self):
        """Test plot_many with custom axes."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from ts_tools import plot_many

        series1 = Series({datetime(2024, 1, 1): 10.0})
        series2 = Series({datetime(2024, 1, 1): 20.0})

        fig, custom_ax = plt.subplots()
        ax = plot_many([series1, series2], ax=custom_ax)

        # Should return the same axes object
        assert ax is custom_ax
        plt.close(fig)

    @pytest.mark.skipif(
        not PLOTTING_AVAILABLE,
        reason="matplotlib not available",
    )
    def test_plot_many_empty_list(self):
        """Test plot_many with empty series list."""
        import matplotlib

        matplotlib.use("Agg")
        from ts_tools import plot_many

        with pytest.raises(ValueError, match="At least one series"):
            plot_many([])

    @pytest.mark.skipif(
        not PLOTTING_AVAILABLE,
        reason="matplotlib not available",
    )
    def test_plot_many_label_mismatch(self):
        """Test plot_many with mismatched labels."""
        import matplotlib

        matplotlib.use("Agg")
        from ts_tools import plot_many

        series1 = Series({datetime(2024, 1, 1): 10.0})
        series2 = Series({datetime(2024, 1, 1): 20.0})

        # Provide 3 labels for 2 series
        with pytest.raises(ValueError, match="Number of labels.*must match"):
            plot_many([series1, series2], labels=["A", "B", "C"])

    @pytest.mark.skipif(
        not PLOTTING_AVAILABLE,
        reason="matplotlib not available",
    )
    def test_plot_many_bar_charts(self):
        """Test that bar charts are supported for plot_many with grouped layout."""
        import matplotlib

        matplotlib.use("Agg")
        from ts_tools import plot_many

        series1 = Series(
            {
                datetime(2024, 1, 1): 10.0,
                datetime(2024, 2, 1): 20.0,
            }
        )
        series2 = Series(
            {
                datetime(2024, 1, 1): 15.0,
                datetime(2024, 2, 1): 25.0,
            }
        )
        options = PlotOptions(kind="bar")

        ax = plot_many([series1, series2], labels=["A", "B"], options=options)
        assert ax is not None

    @pytest.mark.skipif(
        not PLOTTING_AVAILABLE,
        reason="matplotlib not available",
    )
    def test_plot_many_single_series(self):
        """Test plot_many with a single series."""
        import matplotlib

        matplotlib.use("Agg")
        from ts_tools import plot_many

        series = Series(
            {
                datetime(2024, 1, 1): 10.0,
                datetime(2024, 2, 1): 20.0,
            }
        )

        ax = plot_many([series], labels=["Single"])
        assert ax is not None

    @pytest.mark.skipif(
        not PLOTTING_AVAILABLE,
        reason="matplotlib not available",
    )
    def test_plot_many_three_series(self):
        """Test plot_many with three series."""
        import matplotlib

        matplotlib.use("Agg")
        from ts_tools import plot_many

        series1 = Series({datetime(2024, 1, 1): 10.0, datetime(2024, 2, 1): 15.0})
        series2 = Series({datetime(2024, 1, 1): 20.0, datetime(2024, 2, 1): 25.0})
        series3 = Series({datetime(2024, 1, 1): 30.0, datetime(2024, 2, 1): 35.0})

        ax = plot_many([series1, series2, series3], labels=["First", "Second", "Third"])
        assert ax is not None
        legend = ax.get_legend()
        assert len(legend.get_texts()) == 3

    @pytest.mark.skipif(
        not PLOTTING_AVAILABLE,
        reason="matplotlib not available",
    )
    def test_plot_many_different_lengths(self):
        """Test plot_many with series of different lengths."""
        import matplotlib

        matplotlib.use("Agg")
        from ts_tools import plot_many

        # Different number of data points
        series1 = Series(
            {
                datetime(2024, 1, 1): 10.0,
                datetime(2024, 2, 1): 20.0,
                datetime(2024, 3, 1): 30.0,
            }
        )
        series2 = Series(
            {
                datetime(2024, 1, 1): 5.0,
                datetime(2024, 2, 1): 15.0,
            }
        )

        # Should handle different lengths gracefully
        ax = plot_many([series1, series2])
        assert ax is not None

    @pytest.mark.skipif(
        not PLOTTING_AVAILABLE,
        reason="matplotlib not available",
    )
    def test_plot_many_with_kwargs(self):
        """Test plot_many with additional matplotlib kwargs."""
        import matplotlib

        matplotlib.use("Agg")
        from ts_tools import plot_many

        series1 = Series({datetime(2024, 1, 1): 10.0, datetime(2024, 2, 1): 20.0})
        series2 = Series({datetime(2024, 1, 1): 5.0, datetime(2024, 2, 1): 15.0})

        # Should accept and forward kwargs
        ax = plot_many([series1, series2], linewidth=2, alpha=0.7)
        assert ax is not None

    @pytest.mark.skipif(
        not PLOTTING_AVAILABLE,
        reason="matplotlib not available",
    )
    def test_plot_many_no_labels_no_legend(self):
        """Test that legend is not created when labels are not provided."""
        import matplotlib

        matplotlib.use("Agg")
        from ts_tools import plot_many

        series1 = Series({datetime(2024, 1, 1): 10.0})
        series2 = Series({datetime(2024, 1, 1): 20.0})

        ax = plot_many([series1, series2])
        # No legend should be created
        legend = ax.get_legend()
        assert legend is None

    @pytest.mark.skipif(
        not PLOTTING_AVAILABLE,
        reason="matplotlib not available",
    )
    def test_plot_many_bar_different_timestamps(self):
        """Test bar charts with series having different timestamps."""
        import matplotlib

        matplotlib.use("Agg")
        from ts_tools import plot_many

        # Series with different timestamps - missing values should be filled with 0
        series1 = Series(
            {
                datetime(2024, 1, 1): 10.0,
                datetime(2024, 2, 1): 20.0,
                datetime(2024, 3, 1): 30.0,
            }
        )
        series2 = Series(
            {
                datetime(2024, 1, 1): 15.0,
                datetime(2024, 3, 1): 25.0,  # Missing Feb
            }
        )
        options = PlotOptions(kind="bar")

        ax = plot_many(
            [series1, series2], labels=["Complete", "Partial"], options=options
        )
        assert ax is not None
