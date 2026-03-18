"""
Tests for TimeSeries initialization and accessor properties.
"""

import pytest
from datetime import datetime

from ts_tools.series import TimeSeries

from conftest import HAS_TIMEZONE_DB, ZoneInfo, requires_timezone_db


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
