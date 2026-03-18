"""
Tests for integration scenarios, edge cases, and type handling.
"""

import pytest
from datetime import datetime

from ts_tools.series import TimeSeries, Aggregate, AggFunc

from conftest import ZoneInfo, requires_timezone_db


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
