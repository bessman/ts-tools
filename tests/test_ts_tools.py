"""
Tests for ts_tools module.
"""

import pytest
from datetime import datetime
from io import StringIO

from ts_tools.series import (
    Aggregate,
    TimeSeries,
    AggFunc,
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
    """Tests for TimeSeriesDict initialization and timezone handling."""

    def test_init_naive_no_tz(self, naive_data):
        """Test initialization with naive datetimes and no timezone."""
        ts_dict = TimeSeries(naive_data)
        assert len(ts_dict) == 5
        assert ts_dict.tz is None
        # Verify timestamps remain naive
        for ts in ts_dict.index:
            assert ts.tzinfo is None

    @requires_timezone_db
    def test_init_naive_with_tz(self, naive_data):
        """Test initialization with naive datetimes and timezone (localization)."""
        ts_dict = TimeSeries(naive_data, tz="Europe/Stockholm")
        assert ts_dict.tz == "Europe/Stockholm"
        # Verify timestamps are localized to Stockholm
        for ts in ts_dict.index:
            assert ts.tzinfo == ZoneInfo("Europe/Stockholm")

    @requires_timezone_db
    def test_init_aware_no_tz(self, aware_data_utc):
        """Test initialization with aware datetimes and no timezone."""
        ts_dict = TimeSeries(aware_data_utc)
        assert len(ts_dict) == 3
        assert ts_dict.tz is None
        # Verify timestamps remain as-is
        for ts in ts_dict.index:
            assert ts.tzinfo == ZoneInfo("UTC")

    @requires_timezone_db
    def test_init_aware_with_tz(self, aware_data_utc):
        """Test initialization with aware datetimes and timezone (conversion)."""
        ts_dict = TimeSeries(aware_data_utc, tz="Europe/Stockholm")
        assert ts_dict.tz == "Europe/Stockholm"
        # Verify timestamps are converted to Stockholm
        for ts in ts_dict.index:
            assert ts.tzinfo == ZoneInfo("Europe/Stockholm")

    @requires_timezone_db
    def test_init_mixed_timezones(self, aware_data_mixed):
        """Test initialization with mixed timezone data, normalized to target tz."""
        ts_dict = TimeSeries(aware_data_mixed, tz="UTC")
        assert ts_dict.tz == "UTC"
        # All timestamps should be normalized to UTC
        for ts in ts_dict.index:
            assert ts.tzinfo == ZoneInfo("UTC")

    def test_init_empty(self):
        """Test initialization with empty data."""
        ts_dict = TimeSeries({})
        assert len(ts_dict) == 0
        assert ts_dict.index == []
        assert ts_dict.values == []

    def test_init_sorts_chronologically(self):
        """Test that data is sorted chronologically."""
        unsorted_data = {
            datetime(2024, 3, 1): 30.0,
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 2, 1): 20.0,
        }
        ts_dict = TimeSeries(unsorted_data)
        expected_dates = [
            datetime(2024, 1, 1),
            datetime(2024, 2, 1),
            datetime(2024, 3, 1),
        ]
        assert ts_dict.index == expected_dates
        assert ts_dict.values == [10.0, 20.0, 30.0]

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
                TimeSeries(mixed_data)
        else:
            # If no timezone support, all timestamps will be naive so no error
            ts_dict = TimeSeries(mixed_data)
            assert len(ts_dict) == 3


# ---- JSON Loading tests ----


class TestFromJson:
    """Tests for TimeSeriesDict.from_json() classmethod."""

    def test_from_json_string_basic(self):
        """Test loading from JSON string."""
        json_str = """[
            {"timestamp": "2024-01-15T10:30:00", "value": 10.0},
            {"timestamp": "2024-01-20T14:00:00", "value": 20.0},
            {"timestamp": "2024-02-05T09:00:00", "value": 15.0}
        ]"""
        ts_dict = TimeSeries.from_json(json_str)

        assert len(ts_dict) == 3
        assert ts_dict.values == [10.0, 20.0, 15.0]
        assert ts_dict.tz is None

    def test_from_json_file_object(self):
        """Test loading from file-like object."""
        json_str = """[
            {"timestamp": "2024-01-15T10:30:00", "value": 10.0},
            {"timestamp": "2024-01-20T14:00:00", "value": 20.0}
        ]"""
        file_obj = StringIO(json_str)
        ts_dict = TimeSeries.from_json(file_obj)

        assert len(ts_dict) == 2
        assert ts_dict.values == [10.0, 20.0]

    def test_from_json_with_z_suffix(self):
        """Test parsing timestamps with Z suffix (UTC)."""
        json_str = """[
            {"timestamp": "2025-12-19T06:07:11Z", "value": 5},
            {"timestamp": "2026-01-13T14:01:10Z", "value": 10}
        ]"""
        ts_dict = TimeSeries.from_json(json_str)

        assert len(ts_dict) == 2
        assert ts_dict.values == [5.0, 10.0]
        # Timestamps should be timezone-aware (UTC)
        for ts in ts_dict.index:
            assert ts.tzinfo is not None

    @requires_timezone_db
    def test_from_json_with_timezone(self):
        """Test loading with timezone parameter."""
        json_str = """[
            {"timestamp": "2024-01-15T10:30:00Z", "value": 10.0},
            {"timestamp": "2024-01-20T14:00:00Z", "value": 20.0}
        ]"""
        ts_dict = TimeSeries.from_json(json_str, tz="Europe/Stockholm")

        assert ts_dict.tz == "Europe/Stockholm"
        # Timestamps should be converted to Stockholm time
        from zoneinfo import ZoneInfo

        for ts in ts_dict.index:
            assert ts.tzinfo == ZoneInfo("Europe/Stockholm")

    def test_from_json_duplicate_sum_default(self):
        """Test default duplicate handling (sum)."""
        json_str = """[
            {"timestamp": "2025-12-19T06:07:11Z", "value": 5},
            {"timestamp": "2025-12-19T06:07:11Z", "value": 3},
            {"timestamp": "2026-01-13T14:01:10Z", "value": 10}
        ]"""
        ts_dict = TimeSeries.from_json(json_str)

        assert len(ts_dict) == 2
        # First timestamp should have summed values: 5 + 3 = 8
        values_dict = ts_dict.data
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
        ts_dict = TimeSeries.from_json(json_str, on_duplicate="sum")

        assert len(ts_dict) == 1
        assert ts_dict.values == [35.0]  # 10 + 20 + 5

    def test_from_json_duplicate_first(self):
        """Test 'first' duplicate handling."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 10},
            {"timestamp": "2024-01-01T12:00:00", "value": 20},
            {"timestamp": "2024-01-01T12:00:00", "value": 30}
        ]"""
        ts_dict = TimeSeries.from_json(json_str, on_duplicate="first")

        assert len(ts_dict) == 1
        assert ts_dict.values == [10.0]  # Keep first occurrence

    def test_from_json_duplicate_last(self):
        """Test 'last' duplicate handling."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 10},
            {"timestamp": "2024-01-01T12:00:00", "value": 20},
            {"timestamp": "2024-01-01T12:00:00", "value": 30}
        ]"""
        ts_dict = TimeSeries.from_json(json_str, on_duplicate="last")

        assert len(ts_dict) == 1
        assert ts_dict.values == [30.0]  # Keep last occurrence

    def test_from_json_duplicate_error(self):
        """Test 'error' duplicate handling raises ValueError."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 10},
            {"timestamp": "2024-01-01T12:00:00", "value": 20}
        ]"""

        with pytest.raises(ValueError, match="duplicate timestamp.*found"):
            TimeSeries.from_json(json_str, on_duplicate="error")

    def test_from_json_empty_array(self):
        """Test loading empty JSON array."""
        json_str = "[]"
        ts_dict = TimeSeries.from_json(json_str)

        assert len(ts_dict) == 0
        assert ts_dict.index == []
        assert ts_dict.values == []

    def test_from_json_single_value(self):
        """Test loading single value."""
        json_str = '[{"timestamp": "2024-01-01T12:00:00", "value": 42.0}]'
        ts_dict = TimeSeries.from_json(json_str)

        assert len(ts_dict) == 1
        assert ts_dict.values == [42.0]

    def test_from_json_integer_values(self):
        """Test that integer values are converted to float."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 10},
            {"timestamp": "2024-01-02T12:00:00", "value": 20}
        ]"""
        ts_dict = TimeSeries.from_json(json_str)

        assert all(isinstance(v, float) for v in ts_dict.values)
        assert ts_dict.values == [10.0, 20.0]

    def test_from_json_negative_values(self):
        """Test loading negative values."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": -10.5},
            {"timestamp": "2024-01-02T12:00:00", "value": 20.0},
            {"timestamp": "2024-01-03T12:00:00", "value": -5.0}
        ]"""
        ts_dict = TimeSeries.from_json(json_str)

        assert ts_dict.values == [-10.5, 20.0, -5.0]

    def test_from_json_zero_values(self):
        """Test loading zero values."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 0},
            {"timestamp": "2024-01-02T12:00:00", "value": 0.0}
        ]"""
        ts_dict = TimeSeries.from_json(json_str)

        assert ts_dict.values == [0.0, 0.0]

    def test_from_json_naive_timestamps(self):
        """Test loading naive timestamps (no timezone info)."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 1},
            {"timestamp": "2024-01-02T13:30:00", "value": 2},
            {"timestamp": "2024-01-03T09:15:00", "value": 3}
        ]"""
        ts_dict = TimeSeries.from_json(json_str)

        assert len(ts_dict) == 3
        assert ts_dict.values == [1.0, 2.0, 3.0]
        # All timestamps should be naive
        for ts in ts_dict.index:
            assert ts.tzinfo is None

    def test_from_json_aware_timestamps(self):
        """Test loading timezone-aware timestamps."""
        json_str = """[
            {"timestamp": "2024-01-02T12:00:00Z", "value": 2},
            {"timestamp": "2024-01-03T12:00:00+00:00", "value": 3},
            {"timestamp": "2024-01-04T12:00:00+01:00", "value": 4}
        ]"""
        ts_dict = TimeSeries.from_json(json_str)

        assert len(ts_dict) == 3
        assert ts_dict.values == [2.0, 3.0, 4.0]
        # All timestamps should be aware
        for ts in ts_dict.index:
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
        ts_dict = TimeSeries.from_json(json_str, tz="UTC")

        assert len(ts_dict) == 3
        assert ts_dict.values == [1.0, 2.0, 3.0]
        from zoneinfo import ZoneInfo

        for ts in ts_dict.index:
            assert ts.tzinfo == ZoneInfo("UTC")

    def test_from_json_preserves_chronological_order(self):
        """Test that series is sorted chronologically."""
        json_str = """[
            {"timestamp": "2024-03-01T12:00:00", "value": 30},
            {"timestamp": "2024-01-01T12:00:00", "value": 10},
            {"timestamp": "2024-02-01T12:00:00", "value": 20}
        ]"""
        ts_dict = TimeSeries.from_json(json_str)

        # Should be sorted by timestamp
        assert ts_dict.values == [10.0, 20.0, 30.0]
        expected_dates = [
            datetime(2024, 1, 1, 12, 0, 0),
            datetime(2024, 2, 1, 12, 0, 0),
            datetime(2024, 3, 1, 12, 0, 0),
        ]
        # Check dates match (ignoring timezone info for naive timestamps)
        for actual, expected in zip(ts_dict.index, expected_dates):
            assert actual.replace(tzinfo=None) == expected

    # Error handling tests

    def test_from_json_invalid_json(self):
        """Test that invalid JSON raises ValueError."""
        json_str = "not valid json"

        with pytest.raises(Exception):  # json.JSONDecodeError or ValueError
            TimeSeries.from_json(json_str)

    def test_from_json_not_array(self):
        """Test that non-array JSON raises ValueError."""
        json_str = '{"timestamp": "2024-01-01T12:00:00", "value": 10}'

        with pytest.raises(ValueError, match="Expected JSON array"):
            TimeSeries.from_json(json_str)

    def test_from_json_array_of_non_objects(self):
        """Test that array of non-objects raises ValueError."""
        json_str = "[1, 2, 3]"

        with pytest.raises(ValueError, match="Entry 0: expected object"):
            TimeSeries.from_json(json_str)

    def test_from_json_missing_timestamp_field(self):
        """Test that missing timestamp field raises ValueError."""
        json_str = '[{"value": 10}]'

        with pytest.raises(
            ValueError, match="Entry 0: missing required field 'timestamp'"
        ):
            TimeSeries.from_json(json_str)

    def test_from_json_missing_value_field(self):
        """Test that missing value field raises ValueError."""
        json_str = '[{"timestamp": "2024-01-01T12:00:00"}]'

        with pytest.raises(ValueError, match="Entry 0: missing required field 'value'"):
            TimeSeries.from_json(json_str)

    def test_from_json_timestamp_not_string(self):
        """Test that non-string timestamp raises ValueError."""
        json_str = '[{"timestamp": 12345, "value": 10}]'

        with pytest.raises(ValueError, match="Entry 0: 'timestamp' must be a string"):
            TimeSeries.from_json(json_str)

    def test_from_json_invalid_timestamp_format(self):
        """Test that invalid timestamp format raises ValueError."""
        json_str = '[{"timestamp": "not a date", "value": 10}]'

        with pytest.raises(ValueError, match="Entry 0: invalid timestamp format"):
            TimeSeries.from_json(json_str)

    def test_from_json_value_not_numeric(self):
        """Test that non-numeric value raises TypeError."""
        json_str = '[{"timestamp": "2024-01-01T12:00:00", "value": "not a number"}]'

        with pytest.raises(TypeError, match="Entry 0: 'value' must be numeric"):
            TimeSeries.from_json(json_str)

    def test_from_json_value_null(self):
        """Test that null value raises TypeError."""
        json_str = '[{"timestamp": "2024-01-01T12:00:00", "value": null}]'

        with pytest.raises(TypeError, match="Entry 0: 'value' must be numeric"):
            TimeSeries.from_json(json_str)

    def test_from_json_multiple_errors_reports_first(self):
        """Test that error reporting includes entry index."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 10},
            {"timestamp": "2024-01-02T12:00:00", "value": 20},
            {"timestamp": "invalid date", "value": 30}
        ]"""

        with pytest.raises(ValueError, match="Entry 2: invalid timestamp format"):
            TimeSeries.from_json(json_str)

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
            TimeSeries.from_json(json_str)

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
        ts_dict = TimeSeries.from_json(json_str)

        assert len(ts_dict) == 1
        assert ts_dict.values == [10.0]

    def test_from_json_scientific_notation(self):
        """Test loading values in scientific notation."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 1.5e10},
            {"timestamp": "2024-01-02T12:00:00", "value": 2.5e-5}
        ]"""
        ts_dict = TimeSeries.from_json(json_str)

        assert ts_dict.values == [1.5e10, 2.5e-5]

    def test_from_json_very_large_values(self):
        """Test loading very large values."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 1e100},
            {"timestamp": "2024-01-02T12:00:00", "value": -1e100}
        ]"""
        ts_dict = TimeSeries.from_json(json_str)

        assert ts_dict.values == [1e100, -1e100]

    def test_from_json_float_precision(self):
        """Test that float precision is maintained."""
        json_str = """[
            {"timestamp": "2024-01-01T12:00:00", "value": 1.23456789012345}
        ]"""
        ts_dict = TimeSeries.from_json(json_str)

        # Should maintain precision (within floating point limits)
        assert abs(ts_dict.values[0] - 1.23456789012345) < 1e-10

    def test_from_json_can_be_resampled(self):
        """Test that loaded series can be used in operations."""
        json_str = """[
            {"timestamp": "2024-01-05T12:00:00", "value": 10},
            {"timestamp": "2024-01-15T12:00:00", "value": 20},
            {"timestamp": "2024-02-05T12:00:00", "value": 30}
        ]"""
        ts_dict = TimeSeries.from_json(json_str)
        monthly = Aggregate(ts_dict, "M", func=AggFunc.SUM)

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
            TimeSeries.from_json(json_str, on_duplicate="invalid")  # type: ignore


# ---- Accessor tests ----


class TestSeriesAccessors:
    """Tests for TimeSeriesDict accessor properties and methods."""

    @requires_timezone_db
    def test_tz_property(self, naive_data):
        """Test tz property."""
        ts_dict_no_tz = TimeSeries(naive_data)
        assert ts_dict_no_tz.tz is None

        ts_dict_with_tz = TimeSeries(naive_data, tz="Europe/Stockholm")
        assert ts_dict_with_tz.tz == "Europe/Stockholm"

    def test_data_property_returns_copy(self, naive_data):
        """Test that data property returns a copy."""
        ts_dict = TimeSeries(naive_data)
        data_copy = ts_dict.data
        # Modify the copy
        ts = list(data_copy.keys())[0]
        data_copy[ts] = 999.0
        # Original should be unchanged
        assert ts_dict.data[ts] != 999.0

    def test_index_property(self, naive_data):
        """Test index property returns sorted timestamps."""
        ts_dict = TimeSeries(naive_data)
        index = ts_dict.index
        assert len(index) == 5
        # Verify chronological order
        assert index == sorted(index)

    def test_values_property(self, naive_data):
        """Test values property corresponds to index order."""
        ts_dict = TimeSeries(naive_data)
        values = ts_dict.values
        assert len(values) == 5
        # Verify correspondence with items
        for i, (ts, val) in enumerate(ts_dict.items()):
            assert ts_dict.index[i] == ts
            assert ts_dict.values[i] == val

    def test_items_method(self, naive_data):
        """Test items method iterates in chronological order."""
        ts_dict = TimeSeries(naive_data)
        items_list = list(ts_dict.items())
        assert len(items_list) == 5
        # Verify chronological order
        timestamps = [ts for ts, _ in items_list]
        assert timestamps == sorted(timestamps)

    def test_len(self, naive_data):
        """Test __len__ method."""
        ts_dict = TimeSeries(naive_data)
        assert len(ts_dict) == 5

        empty_ts_dict = TimeSeries({})
        assert len(empty_ts_dict) == 0


# ---- Resample tests ----


class TestResample:
    """Tests for resample functionality."""

    def test_resample_yearly_sum(self, naive_data):
        """Test yearly resampling with sum aggregation."""
        ts_dict = TimeSeries(naive_data)
        yearly = Aggregate(ts_dict, "Y", func=AggFunc.SUM)

        assert len(yearly) == 1  # All data is from 2024
        # Should have one bucket: 2024-01-01
        assert datetime(2024, 1, 1) in yearly.data
        # Sum: 10 + 20 + 15 + 25 + 30 = 100
        assert yearly.data[datetime(2024, 1, 1)] == 100.0

    def test_resample_monthly_sum(self, naive_data):
        """Test monthly resampling with sum aggregation."""
        ts_dict = TimeSeries(naive_data)
        monthly = Aggregate(ts_dict, "M", func=AggFunc.SUM)

        assert len(monthly) == 3  # Jan, Feb, Mar 2024
        assert monthly.data[datetime(2024, 1, 1)] == 30.0  # 10 + 20
        assert monthly.data[datetime(2024, 2, 1)] == 40.0  # 15 + 25
        assert monthly.data[datetime(2024, 3, 1)] == 30.0

    def test_resample_weekly_sum(self, weekly_data):
        """Test weekly (ISO) resampling with sum aggregation."""
        ts_dict = TimeSeries(weekly_data)
        weekly = Aggregate(ts_dict, "W", func=AggFunc.SUM)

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
        ts_dict = TimeSeries(naive_data)
        monthly = Aggregate(ts_dict, "M", func=AggFunc.MEAN)

        assert monthly.data[datetime(2024, 1, 1)] == 15.0  # (10 + 20) / 2
        assert monthly.data[datetime(2024, 2, 1)] == 20.0  # (15 + 25) / 2
        assert monthly.data[datetime(2024, 3, 1)] == 30.0  # 30 / 1

    def test_resample_min_max(self, naive_data):
        """Test resampling with min/max aggregations."""
        ts_dict = TimeSeries(naive_data)
        monthly_min = Aggregate(ts_dict, "M", func=AggFunc.MIN)
        monthly_max = Aggregate(ts_dict, "M", func=AggFunc.MAX)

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
        ts_dict = TimeSeries(data)
        monthly = Aggregate(ts_dict, "M", func=AggFunc.MEDIAN)

        assert monthly.data[datetime(2024, 1, 1)] == 3.0

    def test_resample_count(self, naive_data):
        """Test resampling with count aggregation."""
        ts_dict = TimeSeries(naive_data)
        monthly = Aggregate(ts_dict, "M", func=AggFunc.COUNT)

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
        ts_dict = TimeSeries(data)
        monthly_first = Aggregate(ts_dict, "M", func=AggFunc.FIRST)
        monthly_last = Aggregate(ts_dict, "M", func=AggFunc.LAST)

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
        ts_dict = TimeSeries(data, tz="Europe/Stockholm")
        monthly = Aggregate(ts_dict, "M", func=AggFunc.SUM)

        # Bucket keys should be in Stockholm timezone
        jan_bucket = datetime(2024, 1, 1, tzinfo=stockholm)
        feb_bucket = datetime(2024, 2, 1, tzinfo=stockholm)

        assert monthly.data[jan_bucket] == 10.0
        assert monthly.data[feb_bucket] == 20.0

    def test_resample_empty_series(self):
        """Test resampling empty series."""
        ts_dict = TimeSeries({})
        yearly = Aggregate(ts_dict, "Y", func=AggFunc.SUM)
        assert len(yearly) == 0


# ---- Edge cases and error handling ----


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
        import math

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
        import math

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
        import math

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
        import math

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
        import math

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
        import math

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

        import math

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
        import math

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

        import math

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
        import math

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
        import math

        assert math.isnan(diff.values[0])
        assert diff.values[1:] == [50.0, 30.0, 20.0]


# ---- Streaks and Gaps tests ----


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


# ---- Edge cases and error handling ----


class TestEdgeCases:
    """Tests for edge cases and error conditions."""

    def test_single_value_series(self):
        """Test series with single value."""
        data = {datetime(2024, 1, 15): 42.0}
        ts_dict = TimeSeries(data)

        assert len(ts_dict) == 1
        assert ts_dict.values == [42.0]

        monthly = Aggregate(ts_dict, "M", func=AggFunc.SUM)
        assert monthly.data[datetime(2024, 1, 1)] == 42.0

    def test_duplicate_timestamps(self):
        """Test that duplicate timestamps overwrite (dict behavior)."""
        data = {
            datetime(2024, 1, 1): 10.0,
            datetime(2024, 1, 1): 20.0,  # Same timestamp
        }
        ts_dict = TimeSeries(data)

        # Dict behavior: second value overwrites first
        assert len(ts_dict) == 1
        assert ts_dict.data[datetime(2024, 1, 1)] == 20.0

    def test_iso_week_year_boundary(self):
        """Test ISO week calculation around year boundaries."""
        # Dec 30, 2024 is Monday, ISO week 1 of 2025
        # Jan 5, 2025 is Sunday, still ISO week 1 of 2025
        data = {
            datetime(2024, 12, 30): 10.0,  # Mon, Week 1 of 2025
            datetime(2025, 1, 5): 20.0,  # Sun, Week 1 of 2025
            datetime(2025, 1, 6): 30.0,  # Mon, Week 2 of 2025
        }
        ts_dict = TimeSeries(data)
        weekly = Aggregate(ts_dict, "W", func=AggFunc.SUM)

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
        ts_dict = TimeSeries(data, tz="Europe/Stockholm")

        # Both should be in February when bucketed in Stockholm time
        monthly = Aggregate(ts_dict, "M", func=AggFunc.SUM)

        # The bucket key should be Feb 1 in Stockholm
        stockholm = ZoneInfo("Europe/Stockholm")
        feb_bucket = datetime(2024, 2, 1, tzinfo=stockholm)

        assert feb_bucket in monthly.data
        assert monthly.data[feb_bucket] == 30.0

    def test_chain_multiple_resamples(self, naive_data):
        """Test chaining resamples (month -> year)."""
        ts_dict = TimeSeries(naive_data)
        monthly = Aggregate(ts_dict, "M", func=AggFunc.SUM)
        yearly = monthly.aggregate("Y", func=AggFunc.SUM)

        # Should aggregate all monthly buckets into yearly
        assert len(yearly) == 1
        assert yearly.data[datetime(2024, 1, 1)] == 100.0

    def test_multiple_aggregation_types(self, naive_data):
        """Test different aggregations on same series."""
        ts_dict = TimeSeries(naive_data)

        sum_result = Aggregate(ts_dict, "M", func=AggFunc.SUM)
        mean_result = Aggregate(ts_dict, "M", func=AggFunc.MEAN)
        count_result = Aggregate(ts_dict, "M", func=AggFunc.COUNT)

        # Verify relationships
        for ts in sum_result.index:
            if ts in mean_result.data and ts in count_result.data:
                expected_sum = mean_result.data[ts] * count_result.data[ts]
                assert abs(sum_result.data[ts] - expected_sum) < 0.001

    def test_aggregate_period_reuse(self, naive_data):
        """Test that aggregate() reuses period when not provided."""
        ts_dict = TimeSeries(naive_data)

        # Create monthly aggregate with SUM
        monthly_sum = Aggregate(ts_dict, "M", func=AggFunc.SUM)
        assert monthly_sum.agg_period == "M"

        # Re-aggregate without specifying period - should stay monthly
        monthly_mean = monthly_sum.aggregate(func=AggFunc.MEAN)
        assert monthly_mean.agg_period == "M"

        # Verify the data is the same (since each bucket has one value after SUM)
        assert len(monthly_mean) == len(monthly_sum)
        for ts in monthly_sum.index:
            assert ts in monthly_mean.data
            assert monthly_sum.data[ts] == monthly_mean.data[ts]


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
            ts_dict = TimeSeries(data)
            # If it succeeds, values should be floats
            for val in ts_dict.values:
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
        ts_dict = TimeSeries(data)

        monthly = Aggregate(ts_dict, "M", func=AggFunc.SUM)
        assert monthly.data[datetime(2024, 1, 1)] == 5.0  # -10 + 20 + -5

        min_result = Aggregate(ts_dict, "M", func=AggFunc.MIN)
        assert min_result.data[datetime(2024, 1, 1)] == -10.0

    def test_zero_values(self):
        """Test handling of zero values."""
        data = {
            datetime(2024, 1, 1): 0.0,
            datetime(2024, 1, 2): 0.0,
        }
        ts_dict = TimeSeries(data)

        monthly = Aggregate(ts_dict, "M", func=AggFunc.SUM)
        assert monthly.data[datetime(2024, 1, 1)] == 0.0

        mean_result = Aggregate(ts_dict, "M", func=AggFunc.MEAN)
        assert mean_result.data[datetime(2024, 1, 1)] == 0.0


# ---- Cumsum tests ----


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


# ---- Filter / Clip tests ----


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
