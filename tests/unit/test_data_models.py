"""Unit tests for data models — immutability and schema validation."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from src.data.models import Candle, Instrument, Tick

IST = ZoneInfo("Asia/Kolkata")


class TestCandleImmutability:
    def test_candle_is_frozen(self):
        candle = Candle(
            timestamp=datetime(2024, 3, 15, 9, 15, tzinfo=IST),
            symbol="RELIANCE",
            exchange="NSE",
            timeframe=1,
            open=100.0,
            high=102.0,
            low=99.0,
            close=101.0,
            volume=10000,
        )
        with pytest.raises(Exception):
            candle.close = 200.0  # type: ignore[misc]

    def test_candle_requires_ohlc(self):
        with pytest.raises(ValidationError):
            Candle(  # type: ignore[call-arg]
                timestamp=datetime(2024, 3, 15, 9, 15, tzinfo=IST),
                symbol="RELIANCE",
                exchange="NSE",
                timeframe=1,
                # missing open, high, low, close
            )

    def test_candle_defaults_volume_to_zero(self):
        candle = Candle(
            timestamp=datetime(2024, 3, 15, 9, 15, tzinfo=IST),
            symbol="RELIANCE",
            exchange="NSE",
            timeframe=1,
            open=100.0,
            high=102.0,
            low=99.0,
            close=101.0,
        )
        assert candle.volume == 0

    def test_candle_default_exchange_is_nse(self):
        candle = Candle(
            timestamp=datetime(2024, 3, 15, 9, 15, tzinfo=IST),
            symbol="RELIANCE",
            timeframe=1,
            open=100.0,
            high=102.0,
            low=99.0,
            close=101.0,
        )
        assert candle.exchange == "NSE"


class TestInstrumentImmutability:
    def test_instrument_is_frozen(self):
        instrument = Instrument(
            instrument_token=12345,
            symbol="RELIANCE",
            exchange="NSE",
        )
        with pytest.raises(Exception):
            instrument.symbol = "HDFC"  # type: ignore[misc]

    def test_instrument_defaults(self):
        inst = Instrument(instrument_token=1, symbol="TEST", exchange="NSE")
        assert inst.instrument_type == "EQ"
        assert inst.lot_size == 1
        assert inst.tick_size == 0.05
        assert inst.is_active is True
