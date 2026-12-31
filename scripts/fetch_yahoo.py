#!/usr/bin/env python3
"""
Fetch historical OHLCV data from Yahoo Finance and persist it to TimescaleDB.

NSE symbols on Yahoo Finance use the .NS suffix (e.g. RELIANCE.NS).
Also seeds the instruments table so backfill_historical.py is not required.

Interval limits (Yahoo Finance):
  1m  → last 7 days
  5m  → last 60 days per chunk (fetched in overlapping chunks to maximise history)
  15m → last 60 days per chunk
  60m → last 730 days
  1d  → all available

For intraday intervals (5m / 15m) the script fetches multiple 58-day chunks
going backwards in time to collect as much history as Yahoo holds in its cache
(typically 60–180 days depending on the symbol).

Usage:
    python scripts/fetch_yahoo.py                         # 5m, max chunks
    python scripts/fetch_yahoo.py --interval 60m          # hourly, 730 days
    python scripts/fetch_yahoo.py --interval 5m --chunks 4
    python scripts/fetch_yahoo.py --symbols RELIANCE INFY --interval 5m
"""

import argparse
import asyncio
import hashlib
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

import yfinance as yf

from src.config.universe import UNIVERSE_MAP
from src.data.models import Candle, Instrument
from src.data.repository import save_candles, save_instruments
from src.utils.logging_config import configure_logging, get_logger

logger = get_logger(__name__)

DEFAULT_WATCHLIST = UNIVERSE_MAP["nifty50"]

# Yahoo interval string → timeframe in minutes
_INTERVAL_TO_TIMEFRAME: dict[str, int] = {
    "1m":  1,
    "5m":  5,
    "15m": 15,
    "30m": 30,
    "60m": 60,
    "1h":  60,
    "1d":  1440,
}

# Intraday intervals that require chunked fetching (60-day Yahoo limit per chunk)
_INTRADAY_INTERVALS = {"1m", "5m", "15m", "30m"}

# Chunk window size in days (stay under Yahoo's 60-day hard limit)
_CHUNK_DAYS = 58

# Recommended period for non-intraday intervals
_PERIOD_FOR_INTERVAL: dict[str, str] = {
    "60m": "730d",
    "1h":  "730d",
    "1d":  "max",
}


def _symbol_token(symbol: str, exchange: str) -> int:
    """Generate a synthetic instrument_token from symbol+exchange hash."""
    digest = hashlib.md5(f"{exchange}:{symbol}".encode()).hexdigest()
    return int(digest[:8], 16)


def _yahoo_ticker(symbol: str, exchange: str) -> str:
    suffix = ".NS" if exchange == "NSE" else ".BO"
    return f"{symbol}{suffix}"


def _to_naive_utc(ts: pd.Timestamp) -> datetime:
    if ts.tzinfo is not None:
        return ts.tz_convert("UTC").tz_localize(None).to_pydatetime()
    return ts.to_pydatetime()


def _flatten(raw: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex columns and normalise to lowercase."""
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [col[0].lower() for col in raw.columns]
    else:
        raw.columns = [c.lower() for c in raw.columns]
    return raw


def _df_to_candles(df: pd.DataFrame, symbol: str, exchange: str, timeframe: int) -> list[Candle]:
    """Convert a yfinance DataFrame to a list of Candle objects."""
    candles = []
    for ts, row in df.iterrows():
        close = float(row["close"])
        high  = float(row["high"])
        low   = float(row["low"])
        open_ = float(row["open"])
        if close <= 0 or high <= 0 or low <= 0 or open_ <= 0:
            continue
        candles.append(Candle(
            timestamp=_to_naive_utc(ts),
            symbol=symbol,
            exchange=exchange,
            timeframe=timeframe,
            open=open_,
            high=high,
            low=max(low, 0.01),
            close=close,
            volume=int(row.get("volume", 0) or 0),
            oi=0,
        ))
    return candles


def fetch_intraday_chunked(
    symbol: str,
    exchange: str,
    interval: str,
    n_chunks: int,
) -> list[Candle]:
    """
    Fetch intraday data in overlapping 58-day windows going backwards.

    Yahoo Finance caches intraday data for varying depths (often 60–180 days).
    By requesting multiple start/end windows we collect everything available.

    Returns deduplicated candles sorted ascending.
    """
    ticker = _yahoo_ticker(symbol, exchange)
    timeframe = _INTERVAL_TO_TIMEFRAME[interval]

    all_rows: dict[datetime, Candle] = {}  # keyed by timestamp for dedup
    now = datetime.now(timezone.utc)

    for chunk in range(n_chunks):
        end_dt   = now - timedelta(days=chunk * _CHUNK_DAYS)
        start_dt = end_dt - timedelta(days=_CHUNK_DAYS)

        raw = yf.download(
            ticker,
            start=start_dt.strftime("%Y-%m-%d"),
            end=end_dt.strftime("%Y-%m-%d"),
            interval=interval,
            auto_adjust=True,
            progress=False,
        )
        if raw.empty:
            break  # no more data available further back

        raw = _flatten(raw)
        chunk_candles = _df_to_candles(raw, symbol, exchange, timeframe)
        for c in chunk_candles:
            all_rows[c.timestamp] = c

    return sorted(all_rows.values(), key=lambda c: c.timestamp)


def fetch_candles_period(
    symbol: str,
    exchange: str,
    interval: str,
    period: str,
) -> list[Candle]:
    """Fetch using Yahoo's period parameter (for non-intraday intervals)."""
    ticker = _yahoo_ticker(symbol, exchange)
    timeframe = _INTERVAL_TO_TIMEFRAME[interval]

    raw = yf.download(
        ticker,
        period=period,
        interval=interval,
        auto_adjust=True,
        progress=False,
    )
    if raw.empty:
        return []
    raw = _flatten(raw)
    return _df_to_candles(raw, symbol, exchange, timeframe)


def make_instrument(symbol: str, exchange: str) -> Instrument:
    return Instrument(
        instrument_token=_symbol_token(symbol, exchange),
        symbol=symbol,
        exchange=exchange,
        name=symbol,
        instrument_type="EQ",
        segment=exchange,
        lot_size=1,
        tick_size=0.05,
        is_active=True,
    )


async def main(
    symbols: list[str],
    exchange: str,
    interval: str,
    n_chunks: int,
) -> None:
    configure_logging()

    is_intraday = interval in _INTRADAY_INTERVALS
    period = _PERIOD_FOR_INTERVAL.get(interval, "max")
    timeframe = _INTERVAL_TO_TIMEFRAME[interval]

    logger.info(
        "fetch_yahoo.starting",
        symbols=len(symbols),
        interval=interval,
        intraday=is_intraday,
        chunks=n_chunks if is_intraday else 1,
        timeframe_min=timeframe,
    )

    if is_intraday:
        print(f"  Interval: {interval} (intraday — fetching {n_chunks} × {_CHUNK_DAYS}-day chunks)")
        print(f"  Max lookback: ~{n_chunks * _CHUNK_DAYS} days (Yahoo may cap earlier)")
    else:
        print(f"  Interval: {interval}  |  Period: {period}")
    print()

    # Seed instruments
    instruments = [make_instrument(s, exchange) for s in symbols]
    n_inst = await save_instruments(instruments)
    print(f"  Instruments seeded: {n_inst}")

    total = 0
    for symbol in symbols:
        print(f"  {symbol}.NS...", end=" ", flush=True)

        if is_intraday:
            candles = fetch_intraday_chunked(symbol, exchange, interval, n_chunks)
        else:
            candles = fetch_candles_period(symbol, exchange, interval, period)

        if not candles:
            print("no data — skipped")
            continue

        saved = await save_candles(candles)
        total += saved
        print(f"{len(candles)} candles fetched, {saved} saved")
        logger.info("fetch_yahoo.symbol_done", symbol=symbol, fetched=len(candles), saved=saved)

    logger.info("fetch_yahoo.complete", total_candles=total)
    print(f"\n  Done. Total candles saved: {total}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch OHLCV data from Yahoo Finance into DB")
    parser.add_argument(
        "--universe", default="nifty50",
        choices=list(UNIVERSE_MAP.keys()),
        help="Predefined symbol universe (default: nifty50). Ignored if --symbols is set.",
    )
    parser.add_argument(
        "--symbols", nargs="+", default=None,
        help="Override universe with specific NSE symbols (no .NS suffix)",
    )
    parser.add_argument("--exchange", default="NSE", choices=["NSE", "BSE"])
    parser.add_argument(
        "--interval", default="5m",
        choices=list(_INTERVAL_TO_TIMEFRAME.keys()),
        help="Bar interval (default: 5m)",
    )
    parser.add_argument(
        "--chunks", type=int, default=3,
        help="Number of 58-day chunks for intraday intervals (default: 3 ≈ 174 days)",
    )
    args = parser.parse_args()
    symbols = args.symbols if args.symbols else UNIVERSE_MAP[args.universe]
    asyncio.run(main(symbols, args.exchange, args.interval, args.chunks))
