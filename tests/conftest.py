"""Shared pytest fixtures for all test layers."""

import json
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from src.data.models import Candle

IST = ZoneInfo("Asia/Kolkata")


def make_candle(
    *,
    timestamp: datetime | None = None,
    symbol: str = "RELIANCE",
    exchange: str = "NSE",
    timeframe: int = 1,
    open: float = 100.0,
    high: float = 102.0,
    low: float = 99.0,
    close: float = 101.0,
    volume: int = 10000,
    oi: int = 0,
) -> Candle:
    """Factory for test candles."""
    ts = timestamp or datetime(2024, 3, 15, 9, 15, tzinfo=IST)
    return Candle(
        timestamp=ts,
        symbol=symbol,
        exchange=exchange,
        timeframe=timeframe,
        open=open,
        high=high,
        low=low,
        close=close,
        volume=volume,
        oi=oi,
    )


def make_candle_series(
    count: int,
    *,
    start_ts: datetime | None = None,
    symbol: str = "RELIANCE",
    timeframe: int = 1,
    base_price: float = 100.0,
    price_increment: float = 0.1,
    volume: int = 10000,
) -> list[Candle]:
    """Build a series of sequential candles for testing."""
    ts = start_ts or datetime(2024, 3, 15, 9, 15, tzinfo=IST)
    candles: list[Candle] = []
    price = base_price
    for i in range(count):
        close_price = price + price_increment * i
        open_price = close_price - 0.05
        candles.append(
            make_candle(
                timestamp=ts + timedelta(minutes=timeframe * i),
                symbol=symbol,
                timeframe=timeframe,
                open=open_price,
                high=close_price + 0.5,
                low=open_price - 0.5,
                close=close_price,
                volume=volume,
            )
        )
    return candles


@pytest.fixture
def sample_candles() -> list[Candle]:
    """20 sequential 1-minute candles for RELIANCE."""
    return make_candle_series(20)


@pytest.fixture
def sample_candle() -> Candle:
    return make_candle()
