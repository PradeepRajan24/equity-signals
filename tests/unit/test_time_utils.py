"""Unit tests for time_utils — market hours, trading days, candle timestamps."""

from datetime import date, datetime, time
from zoneinfo import ZoneInfo

import pytest

from src.utils.time_utils import (
    candle_timestamps_for_day,
    floor_to_timeframe,
    is_market_open,
    is_trading_day,
    market_close_time,
    market_open_time,
    next_market_open,
    previous_trading_day,
    to_ist,
    trading_days_between,
)

IST = ZoneInfo("Asia/Kolkata")


class TestIsTradingDay:
    def test_weekday_is_trading_day(self):
        assert is_trading_day(date(2024, 3, 18)) is True  # Monday

    def test_saturday_is_not_trading_day(self):
        assert is_trading_day(date(2024, 3, 16)) is False  # Saturday

    def test_sunday_is_not_trading_day(self):
        assert is_trading_day(date(2024, 3, 17)) is False  # Sunday

    def test_nse_holiday_is_not_trading_day(self):
        # Republic Day 2024
        assert is_trading_day(date(2024, 1, 26)) is False

    def test_normal_friday_is_trading_day(self):
        assert is_trading_day(date(2024, 3, 15)) is True  # Friday


class TestIsMarketOpen:
    def test_during_market_hours_is_open(self):
        dt = datetime(2024, 3, 15, 10, 30, tzinfo=IST)  # 10:30 AM IST Friday
        assert is_market_open(dt) is True

    def test_at_market_open_is_open(self):
        dt = datetime(2024, 3, 15, 9, 15, tzinfo=IST)
        assert is_market_open(dt) is True

    def test_at_market_close_is_open(self):
        dt = datetime(2024, 3, 15, 15, 30, tzinfo=IST)
        assert is_market_open(dt) is True

    def test_before_market_open_is_closed(self):
        dt = datetime(2024, 3, 15, 9, 0, tzinfo=IST)
        assert is_market_open(dt) is False

    def test_after_market_close_is_closed(self):
        dt = datetime(2024, 3, 15, 15, 31, tzinfo=IST)
        assert is_market_open(dt) is False

    def test_weekend_is_closed(self):
        dt = datetime(2024, 3, 16, 11, 0, tzinfo=IST)  # Saturday
        assert is_market_open(dt) is False

    def test_holiday_is_closed(self):
        dt = datetime(2024, 1, 26, 11, 0, tzinfo=IST)  # Republic Day
        assert is_market_open(dt) is False


class TestFloorToTimeframe:
    def test_floor_to_5m_on_boundary(self):
        dt = datetime(2024, 3, 15, 9, 15, tzinfo=IST)
        result = floor_to_timeframe(dt, 5)
        assert result == datetime(2024, 3, 15, 9, 15, tzinfo=IST)

    def test_floor_to_5m_off_boundary(self):
        dt = datetime(2024, 3, 15, 9, 17, tzinfo=IST)
        result = floor_to_timeframe(dt, 5)
        assert result == datetime(2024, 3, 15, 9, 15, tzinfo=IST)

    def test_floor_to_15m(self):
        dt = datetime(2024, 3, 15, 10, 22, tzinfo=IST)
        result = floor_to_timeframe(dt, 15)
        assert result == datetime(2024, 3, 15, 10, 15, tzinfo=IST)

    def test_floor_to_1h(self):
        dt = datetime(2024, 3, 15, 11, 45, tzinfo=IST)
        result = floor_to_timeframe(dt, 60)
        assert result == datetime(2024, 3, 15, 11, 0, tzinfo=IST)

    def test_floor_to_1m_unchanged(self):
        dt = datetime(2024, 3, 15, 9, 23, tzinfo=IST)
        result = floor_to_timeframe(dt, 1)
        assert result.minute == 23


class TestCandleTimestampsForDay:
    def test_1m_candles_count(self):
        d = date(2024, 3, 15)  # Friday
        timestamps = candle_timestamps_for_day(d, 1)
        # 9:15 to 15:29 = 375 minutes
        assert len(timestamps) == 375

    def test_5m_candles_start_at_market_open(self):
        d = date(2024, 3, 15)
        timestamps = candle_timestamps_for_day(d, 5)
        assert timestamps[0] == datetime(2024, 3, 15, 9, 15, tzinfo=IST)

    def test_5m_candles_count(self):
        d = date(2024, 3, 15)
        timestamps = candle_timestamps_for_day(d, 5)
        # 375 minutes / 5 = 75 candles
        assert len(timestamps) == 75

    def test_non_trading_day_returns_empty(self):
        d = date(2024, 3, 16)  # Saturday
        assert candle_timestamps_for_day(d, 5) == []

    def test_daily_candle_returns_one_timestamp(self):
        d = date(2024, 3, 15)
        timestamps = candle_timestamps_for_day(d, 1440)
        assert len(timestamps) == 1
        assert timestamps[0] == datetime(2024, 3, 15, 9, 15, tzinfo=IST)


class TestTradingDaysBetween:
    def test_range_within_week(self):
        days = trading_days_between(date(2024, 3, 11), date(2024, 3, 15))
        assert len(days) == 5  # Mon-Fri

    def test_range_excludes_weekend(self):
        days = trading_days_between(date(2024, 3, 15), date(2024, 3, 18))
        assert date(2024, 3, 16) not in days  # Saturday
        assert date(2024, 3, 17) not in days  # Sunday

    def test_single_day(self):
        days = trading_days_between(date(2024, 3, 15), date(2024, 3, 15))
        assert days == [date(2024, 3, 15)]


class TestPreviousTradingDay:
    def test_monday_returns_friday(self):
        assert previous_trading_day(date(2024, 3, 18)) == date(2024, 3, 15)

    def test_tuesday_returns_monday(self):
        assert previous_trading_day(date(2024, 3, 19)) == date(2024, 3, 18)

    def test_skips_holiday(self):
        # Day after Republic Day 2024 (Jan 26 = Friday, so prev trading = Jan 25)
        result = previous_trading_day(date(2024, 1, 29))  # Monday
        # Jan 26 is holiday, so previous is Jan 25 (Thursday)
        assert result == date(2024, 1, 25)
