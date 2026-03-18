"""
Shared test fixtures and configuration for ts_tools tests.
"""

import pytest
from datetime import datetime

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
