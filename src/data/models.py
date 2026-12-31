"""Immutable data models for OHLCV candles, ticks, and instruments."""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class Candle(BaseModel):
    """An immutable OHLCV candle."""

    model_config = ConfigDict(frozen=True)

    timestamp: datetime
    symbol: str
    exchange: str = "NSE"
    timeframe: int  # minutes
    open: float
    high: float
    low: float
    close: float
    volume: int = 0
    oi: int = 0  # open interest


class Tick(BaseModel):
    """An immutable market tick (last traded price with metadata)."""

    model_config = ConfigDict(frozen=True)

    timestamp: datetime
    instrument_token: int
    symbol: str
    exchange: str = "NSE"
    last_price: float
    volume: int = 0
    oi: int = 0
    bid: float = 0.0
    ask: float = 0.0
    bid_qty: int = 0
    ask_qty: int = 0
    change: float = 0.0


class Instrument(BaseModel):
    """An immutable instrument definition."""

    model_config = ConfigDict(frozen=True)

    instrument_token: int
    symbol: str
    exchange: str = "NSE"
    name: str = ""
    instrument_type: str = "EQ"
    segment: str = "NSE"
    lot_size: int = 1
    tick_size: float = 0.05
    expiry: Optional[datetime] = None
    strike: Optional[float] = None
    is_active: bool = True


class CandleRange(BaseModel):
    """A request for OHLCV data over a date range."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    exchange: str = "NSE"
    timeframe: int
    from_dt: datetime
    to_dt: datetime
    instrument_token: Optional[int] = None
