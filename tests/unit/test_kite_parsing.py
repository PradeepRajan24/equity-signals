"""Unit tests for Kite client parsing helpers (no broker connection needed)."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from src.data.kite_client import _parse_instrument, _parse_kite_candle, _parse_kite_tick

IST = ZoneInfo("Asia/Kolkata")


class TestParseInstrument:
    def test_basic_instrument_parsing(self):
        row = {
            "instrument_token": 738561,
            "tradingsymbol": "RELIANCE",
            "exchange": "NSE",
            "name": "RELIANCE INDUSTRIES",
            "instrument_type": "EQ",
            "segment": "NSE",
            "lot_size": 1,
            "tick_size": 0.05,
            "expiry": None,
            "strike": None,
        }
        instrument = _parse_instrument(row)
        assert instrument.instrument_token == 738561
        assert instrument.symbol == "RELIANCE"
        assert instrument.exchange == "NSE"
        assert instrument.instrument_type == "EQ"
        assert instrument.lot_size == 1
        assert instrument.is_active is True

    def test_instrument_with_strike(self):
        row = {
            "instrument_token": 99999,
            "tradingsymbol": "RELIANCE2400CE",
            "exchange": "NFO",
            "name": "RELIANCE",
            "instrument_type": "CE",
            "segment": "NFO-OPT",
            "lot_size": 250,
            "tick_size": 0.05,
            "expiry": None,
            "strike": 2400.0,
        }
        instrument = _parse_instrument(row)
        assert instrument.strike == 2400.0
        assert instrument.lot_size == 250


class TestParseKiteCandle:
    def test_parses_candle_with_iso_timestamp(self):
        row = {
            "date": "2024-03-15T09:15:00+05:30",
            "open": 2900.0,
            "high": 2910.5,
            "low": 2895.0,
            "close": 2905.0,
            "volume": 45230,
            "oi": 0,
        }
        candle = _parse_kite_candle(row, "RELIANCE", "NSE", 1)
        assert candle.symbol == "RELIANCE"
        assert candle.open == 2900.0
        assert candle.high == 2910.5
        assert candle.low == 2895.0
        assert candle.close == 2905.0
        assert candle.volume == 45230
        assert candle.timeframe == 1

    def test_parses_candle_with_datetime_object(self):
        row = {
            "date": datetime(2024, 3, 15, 9, 15, tzinfo=IST),
            "open": 100.0,
            "high": 105.0,
            "low": 99.0,
            "close": 103.0,
            "volume": 5000,
            "oi": 0,
        }
        candle = _parse_kite_candle(row, "INFY", "NSE", 5)
        assert candle.timestamp.tzinfo is not None
        assert candle.timeframe == 5

    def test_naive_timestamp_gets_ist_timezone(self):
        row = {
            "date": datetime(2024, 3, 15, 9, 15),  # naive
            "open": 100.0,
            "high": 101.0,
            "low": 99.0,
            "close": 100.5,
            "volume": 1000,
            "oi": 0,
        }
        candle = _parse_kite_candle(row, "TCS", "NSE", 1)
        assert candle.timestamp.tzinfo is not None


class TestParseKiteTick:
    def test_basic_tick_parsing(self):
        raw = {
            "instrument_token": 738561,
            "tradingsymbol": "RELIANCE",
            "exchange": "NSE",
            "last_price": 2905.0,
            "volume": 100000,
            "oi": 0,
            "change": 0.5,
            "timestamp": "2024-03-15T10:30:00+05:30",
            "depth": {
                "buy": [{"price": 2904.5, "quantity": 500}],
                "sell": [{"price": 2905.5, "quantity": 300}],
            },
        }
        tick = _parse_kite_tick(raw)
        assert tick.instrument_token == 738561
        assert tick.last_price == 2905.0
        assert tick.volume == 100000
        assert tick.bid == 2904.5
        assert tick.ask == 2905.5

    def test_tick_without_depth(self):
        raw = {
            "instrument_token": 12345,
            "last_price": 100.0,
            "volume": 5000,
            "change": 0.0,
        }
        tick = _parse_kite_tick(raw)
        assert tick.last_price == 100.0
        assert tick.bid == 0.0
        assert tick.ask == 0.0

    def test_tick_is_immutable(self):
        raw = {
            "instrument_token": 1,
            "last_price": 50.0,
            "volume": 100,
        }
        tick = _parse_kite_tick(raw)
        with pytest.raises(Exception):
            tick.last_price = 99.0  # type: ignore[misc]
