"""Tests for candle gap-filling and edge cases."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from src.data.candle_aggregator import fill_gaps
from tests.conftest import make_candle, make_candle_series

IST = ZoneInfo("Asia/Kolkata")


class TestFillGaps:
    def test_no_gaps_returns_same_candles(self):
        # Continuous 5m series for one day (market open to first 3 candles)
        start = datetime(2024, 3, 15, 9, 15, tzinfo=IST)
        candles = [
            make_candle(timestamp=start, timeframe=5, close=100.0),
            make_candle(timestamp=start + timedelta(minutes=5), timeframe=5, close=101.0),
            make_candle(timestamp=start + timedelta(minutes=10), timeframe=5, close=102.0),
        ]
        result = fill_gaps(candles, 5)
        # All three should be present
        assert len(result) >= 3

    def test_single_candle_returns_it(self):
        candles = [make_candle(timeframe=5)]
        result = fill_gaps(candles, 5)
        assert len(result) == 1

    def test_empty_returns_empty(self):
        result = fill_gaps([], 5)
        assert result == []

    def test_filler_has_zero_volume(self):
        # Two candles with a gap in between
        start = datetime(2024, 3, 15, 9, 15, tzinfo=IST)
        candles = [
            make_candle(timestamp=start, timeframe=5, close=100.0),
            make_candle(timestamp=start + timedelta(minutes=15), timeframe=5, close=102.0),
        ]
        result = fill_gaps(candles, 5)
        # The missing 9:20 candle should be filled
        filled = [c for c in result if c.volume == 0]
        assert len(filled) >= 1

    def test_filler_close_equals_prev_close(self):
        start = datetime(2024, 3, 15, 9, 15, tzinfo=IST)
        candles = [
            make_candle(timestamp=start, timeframe=5, close=100.0),
            make_candle(timestamp=start + timedelta(minutes=15), timeframe=5, close=102.0),
        ]
        result = fill_gaps(candles, 5)
        # The 9:20 filler should have close = 100.0 (prev candle close)
        filler = next((c for c in result if c.volume == 0), None)
        assert filler is not None
        assert filler.close == 100.0
        assert filler.open == 100.0

    def test_does_not_mutate_input(self):
        start = datetime(2024, 3, 15, 9, 15, tzinfo=IST)
        candles = [make_candle(timestamp=start, timeframe=5)]
        original_len = len(candles)
        fill_gaps(candles, 5)
        assert len(candles) == original_len

    def test_result_is_sorted_ascending(self):
        start = datetime(2024, 3, 15, 9, 15, tzinfo=IST)
        candles = [
            make_candle(timestamp=start, timeframe=5, close=100.0),
            make_candle(timestamp=start + timedelta(minutes=15), timeframe=5, close=102.0),
        ]
        result = fill_gaps(candles, 5)
        for i in range(len(result) - 1):
            assert result[i].timestamp <= result[i + 1].timestamp
