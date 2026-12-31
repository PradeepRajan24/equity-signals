"""Unit tests for candle_aggregator — aggregation, gap filling, validation."""

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from src.data.candle_aggregator import (
    aggregate_candles,
    aggregate_ticks_to_candle,
    fill_gaps,
    validate_candle_sequence,
)
from src.data.models import Candle
from tests.conftest import make_candle, make_candle_series

IST = ZoneInfo("Asia/Kolkata")


class TestAggregateCandles:
    def test_5m_aggregation_groups_correctly(self):
        """5 consecutive 1m candles should produce 1 five-minute candle."""
        candles = make_candle_series(5, timeframe=1)
        result = aggregate_candles(candles, 5)
        assert len(result) == 1
        assert result[0].timeframe == 5

    def test_5m_open_is_first_candle_open(self):
        candles = make_candle_series(5, timeframe=1, base_price=100.0)
        result = aggregate_candles(candles, 5)
        assert result[0].open == candles[0].open

    def test_5m_close_is_last_candle_close(self):
        candles = make_candle_series(5, timeframe=1)
        result = aggregate_candles(candles, 5)
        assert result[0].close == candles[-1].close

    def test_5m_high_is_max_of_source_highs(self):
        candles = make_candle_series(5, timeframe=1)
        result = aggregate_candles(candles, 5)
        expected_high = max(c.high for c in candles)
        assert result[0].high == expected_high

    def test_5m_low_is_min_of_source_lows(self):
        candles = make_candle_series(5, timeframe=1)
        result = aggregate_candles(candles, 5)
        expected_low = min(c.low for c in candles)
        assert result[0].low == expected_low

    def test_5m_volume_is_sum_of_source_volumes(self):
        candles = make_candle_series(5, timeframe=1, volume=1000)
        result = aggregate_candles(candles, 5)
        assert result[0].volume == 5000

    def test_10_candles_into_two_5m_buckets(self):
        candles = make_candle_series(10, timeframe=1)
        result = aggregate_candles(candles, 5)
        assert len(result) == 2

    def test_15_1m_candles_into_three_5m(self):
        candles = make_candle_series(15, timeframe=1)
        result = aggregate_candles(candles, 5)
        assert len(result) == 3

    def test_1m_to_1m_returns_same_count(self):
        candles = make_candle_series(10, timeframe=1)
        result = aggregate_candles(candles, 1)
        assert len(result) == 10

    def test_returns_sorted_ascending(self):
        candles = make_candle_series(10, timeframe=1)
        result = aggregate_candles(candles, 5)
        for i in range(len(result) - 1):
            assert result[i].timestamp < result[i + 1].timestamp

    def test_empty_input_returns_empty(self):
        result = aggregate_candles([], 5)
        assert result == []

    def test_does_not_mutate_input(self):
        candles = make_candle_series(5, timeframe=1)
        original_len = len(candles)
        aggregate_candles(candles, 5)
        assert len(candles) == original_len  # input unchanged

    def test_symbol_preserved_in_aggregated(self):
        candles = make_candle_series(5, symbol="HDFC", timeframe=1)
        result = aggregate_candles(candles, 5)
        assert result[0].symbol == "HDFC"

    def test_exchange_preserved_in_aggregated(self):
        candles = make_candle_series(5, timeframe=1)
        result = aggregate_candles(candles, 5)
        assert result[0].exchange == "NSE"

    def test_partial_bucket_at_end_is_included(self):
        """7 candles into 5m buckets: first full bucket (5) + partial (2)."""
        candles = make_candle_series(7, timeframe=1)
        result = aggregate_candles(candles, 5)
        assert len(result) == 2


class TestAggregateTicksToCandle:
    def test_basic_tick_aggregation(self):
        ts = datetime(2024, 3, 15, 9, 15, tzinfo=IST)
        ticks = [
            (ts, 100.0, 100),
            (ts + timedelta(seconds=10), 101.0, 200),
            (ts + timedelta(seconds=20), 99.5, 150),
        ]
        candle = aggregate_ticks_to_candle(ticks, ts, "RELIANCE", "NSE", 1)
        assert candle is not None
        assert candle.open == 100.0
        assert candle.high == 101.0
        assert candle.low == 99.5
        assert candle.close == 99.5
        assert candle.volume == 450

    def test_empty_ticks_returns_none(self):
        ts = datetime(2024, 3, 15, 9, 15, tzinfo=IST)
        result = aggregate_ticks_to_candle([], ts, "RELIANCE", "NSE", 1)
        assert result is None

    def test_single_tick(self):
        ts = datetime(2024, 3, 15, 9, 15, tzinfo=IST)
        ticks = [(ts, 100.0, 500)]
        candle = aggregate_ticks_to_candle(ticks, ts, "RELIANCE", "NSE", 1)
        assert candle is not None
        assert candle.open == candle.high == candle.low == candle.close == 100.0


class TestValidateCandleSequence:
    def test_valid_sequence_has_no_warnings(self):
        candles = make_candle_series(5, timeframe=1)
        warnings = validate_candle_sequence(candles)
        assert warnings == []

    def test_detects_high_below_low(self):
        bad = make_candle(high=98.0, low=101.0)
        warnings = validate_candle_sequence([bad])
        assert any("high < low" in w for w in warnings)

    def test_detects_nonpositive_close(self):
        bad = make_candle(open=0.0, close=0.0, high=1.0, low=0.0)
        warnings = validate_candle_sequence([bad])
        assert any("non-positive" in w for w in warnings)

    def test_detects_high_below_close(self):
        bad = make_candle(open=100.0, high=100.5, low=99.0, close=101.0)
        warnings = validate_candle_sequence([bad])
        assert any("high below open/close" in w for w in warnings)

    def test_detects_low_above_open(self):
        bad = make_candle(open=100.0, high=102.0, low=101.0, close=101.5)
        warnings = validate_candle_sequence([bad])
        assert any("low above open/close" in w for w in warnings)
