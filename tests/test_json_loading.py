"""
Tests for TimeSeries.from_json() loading functionality.
"""

import pytest
from datetime import datetime
from io import StringIO

from ts_tools.series import TimeSeries, Aggregate, AggFunc

from conftest import requires_timezone_db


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
