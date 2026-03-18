"""
Tests for basic aggregation/resampling functionality.
"""

import pytest
from datetime import datetime

from ts_tools.series import TimeSeries, Aggregate, AggFunc

from conftest import ZoneInfo, requires_timezone_db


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
