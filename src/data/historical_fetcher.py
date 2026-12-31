"""
Historical data backfill service.

Fetches OHLCV data from broker and persists to the database.
Handles gaps, deduplication (via upsert), and rate limiting.
"""

import asyncio
from datetime import date, timedelta

import structlog

from src.config.constants import TIMEFRAMES, TIMEFRAME_1M
from src.data.broker_client import BrokerClient
from src.data.candle_aggregator import aggregate_candles, validate_candle_sequence
from src.data.models import CandleRange
from src.data.repository import find_instrument, get_latest_candle, save_candles
from src.utils.time_utils import previous_trading_day, trading_days_between

logger = structlog.get_logger(__name__)


async def backfill_symbol(
    broker: BrokerClient,
    symbol: str,
    exchange: str = "NSE",
    days: int = 365,
    timeframes: tuple[int, ...] = TIMEFRAMES,
) -> dict[int, int]:
    """
    Backfill historical OHLCV data for a single symbol.

    Strategy:
    1. Fetch 1-minute candles from broker (authoritative).
    2. Aggregate into 5m, 15m, 1h, 1d and upsert all timeframes.
    3. Skip periods already present in DB (unless force=True).

    Returns a dict mapping timeframe → number of candles inserted.
    """
    instrument = await find_instrument(symbol, exchange)
    if instrument is None:
        raise ValueError(f"Instrument not found: {symbol}:{exchange}. Run seed_instruments first.")

    today = date.today()
    from_date = today - timedelta(days=days)

    # Check what's already in the DB to avoid redundant fetches
    latest_1m = await get_latest_candle(symbol, TIMEFRAME_1M, exchange)
    if latest_1m is not None:
        db_latest_date = latest_1m.timestamp.date()
        if db_latest_date >= previous_trading_day(today):
            logger.info("backfill.already_current", symbol=symbol, latest=db_latest_date)
            return {tf: 0 for tf in timeframes}
        from_date = db_latest_date  # only fetch missing portion

    from_dt = _date_to_market_open(from_date, exchange)
    to_dt = _date_to_market_close(today, exchange)

    logger.info(
        "backfill.fetching_1m",
        symbol=symbol,
        from_date=from_date.isoformat(),
        to_date=today.isoformat(),
    )

    request = CandleRange(
        symbol=symbol,
        exchange=exchange,
        timeframe=TIMEFRAME_1M,
        from_dt=from_dt,
        to_dt=to_dt,
        instrument_token=instrument.instrument_token,
    )

    candles_1m = await broker.fetch_historical(request)

    if not candles_1m:
        logger.warning("backfill.no_data", symbol=symbol)
        return {tf: 0 for tf in timeframes}

    # Validate data quality
    warnings = validate_candle_sequence(candles_1m)
    for warning in warnings:
        logger.warning("backfill.data_quality", symbol=symbol, warning=warning)

    inserted: dict[int, int] = {}

    # Save 1m candles
    count_1m = await save_candles(candles_1m)
    inserted[TIMEFRAME_1M] = count_1m
    logger.info("backfill.saved_1m", symbol=symbol, count=count_1m)

    # Aggregate and save higher timeframes
    for tf in timeframes:
        if tf == TIMEFRAME_1M:
            continue
        aggregated = aggregate_candles(candles_1m, tf)
        count = await save_candles(aggregated)
        inserted[tf] = count
        logger.info("backfill.saved_tf", symbol=symbol, timeframe=tf, count=count)

    return inserted


async def backfill_watchlist(
    broker: BrokerClient,
    symbols: list[str],
    exchange: str = "NSE",
    days: int = 365,
    concurrency: int = 3,
) -> dict[str, dict[int, int]]:
    """
    Backfill multiple symbols with controlled concurrency.

    Returns a dict mapping symbol → {timeframe → count}.
    """
    semaphore = asyncio.Semaphore(concurrency)
    results: dict[str, dict[int, int]] = {}

    async def _fetch_one(symbol: str) -> None:
        async with semaphore:
            try:
                counts = await backfill_symbol(broker, symbol, exchange, days)
                results[symbol] = counts
            except Exception:
                logger.exception("backfill.symbol_failed", symbol=symbol)
                results[symbol] = {}

    await asyncio.gather(*[_fetch_one(s) for s in symbols])
    return results


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _date_to_market_open(d: date, exchange: str = "NSE") -> "datetime":
    from datetime import datetime
    from src.utils.time_utils import IST, market_open_time
    return market_open_time(d)


def _date_to_market_close(d: date, exchange: str = "NSE") -> "datetime":
    from src.utils.time_utils import market_close_time
    return market_close_time(d)
