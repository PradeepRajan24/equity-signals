"""
Candle aggregation: convert 1-minute candles into higher timeframes.

All functions are pure — they return new lists and never mutate inputs.

TickAggregator is the only stateful class; it accepts individual ticks and
returns a completed Candle when a timeframe period closes.
"""

from datetime import datetime, timedelta

from src.config.constants import TIMEFRAME_1D, TIMEFRAME_1M, TIMEFRAME_5M
from src.data.models import Candle, Tick
from src.utils.time_utils import floor_to_timeframe, market_close_time, market_open_time


class TickAggregator:
    """
    Stateful tick-to-candle aggregator for a single symbol/timeframe.

    Accepts ticks one at a time and returns a completed Candle when the
    current timeframe period ends (i.e. the next tick falls in a new bucket).

    Example:
        agg = TickAggregator("RELIANCE", "NSE", 5)
        for tick in ticks:
            candle = agg.on_tick(tick)
            if candle is not None:
                process(candle)
    """

    def __init__(self, symbol: str, exchange: str, timeframe: int) -> None:
        self._symbol = symbol
        self._exchange = exchange
        self._timeframe = timeframe
        self._current_bucket: datetime | None = None
        # (timestamp, price, volume) tuples accumulated for the current period
        self._ticks: list[tuple[datetime, float, int]] = []

    def on_tick(self, tick: Tick) -> Candle | None:
        """
        Process one tick.

        Returns a completed Candle if the previous period has just closed,
        otherwise returns None (period still accumulating).
        """
        bucket = floor_to_timeframe(tick.timestamp, self._timeframe)

        if self._current_bucket is None:
            # First tick ever — open the first bucket
            self._current_bucket = bucket
            self._ticks = [(tick.timestamp, tick.last_price, tick.volume)]
            return None

        if bucket == self._current_bucket:
            # Same period — accumulate (immutable append via list concat)
            self._ticks = [*self._ticks, (tick.timestamp, tick.last_price, tick.volume)]
            return None

        # New period — close the completed candle and reset buffer
        completed = aggregate_ticks_to_candle(
            self._ticks,
            timestamp=self._current_bucket,
            symbol=self._symbol,
            exchange=self._exchange,
            timeframe=self._timeframe,
        )
        self._current_bucket = bucket
        self._ticks = [(tick.timestamp, tick.last_price, tick.volume)]
        return completed


def aggregate_candles(
    candles_1m: list[Candle],
    target_timeframe: int,
) -> list[Candle]:
    """
    Aggregate a list of 1-minute candles into the target timeframe.

    Args:
        candles_1m: Source 1-minute candles, sorted ascending by timestamp.
        target_timeframe: Target timeframe in minutes (5, 15, 60, 1440).

    Returns:
        New list of aggregated candles sorted ascending.
        Partial candles at the end (incomplete period) are included if they
        have at least one source candle.
    """
    if not candles_1m:
        return []

    if target_timeframe == TIMEFRAME_1M:
        return list(candles_1m)  # return new list, same objects (immutable)

    # Group 1m candles by their target period boundary
    groups: dict[datetime, list[Candle]] = {}
    for candle in candles_1m:
        bucket = floor_to_timeframe(candle.timestamp, target_timeframe)
        if bucket not in groups:
            groups[bucket] = []
        groups[bucket] = [*groups[bucket], candle]

    result: list[Candle] = []
    for bucket_ts in sorted(groups):
        bucket_candles = groups[bucket_ts]
        aggregated = _merge_candles(bucket_ts, bucket_candles, target_timeframe)
        result.append(aggregated)

    return result


def aggregate_ticks_to_candle(
    ticks: list[tuple[datetime, float, int]],
    timestamp: datetime,
    symbol: str,
    exchange: str,
    timeframe: int,
) -> Candle | None:
    """
    Build a single candle from a list of (timestamp, price, volume) tuples.

    Returns None if ticks is empty.
    """
    if not ticks:
        return None

    prices = [t[1] for t in ticks]
    total_volume = sum(t[2] for t in ticks)

    return Candle(
        timestamp=timestamp,
        symbol=symbol,
        exchange=exchange,
        timeframe=timeframe,
        open=prices[0],
        high=max(prices),
        low=min(prices),
        close=prices[-1],
        volume=total_volume,
        oi=0,
    )


def fill_gaps(
    candles: list[Candle],
    timeframe: int,
) -> list[Candle]:
    """
    Fill missing candles in a series with synthetic flat candles
    (open=high=low=close=prev_close, volume=0).

    Only fills gaps within trading hours on trading days.
    Returns a new sorted list.
    """
    if len(candles) <= 1:
        return list(candles)

    from src.utils.time_utils import candle_timestamps_for_day, is_trading_day

    # Build expected timestamp set from the trading calendar
    first_date = candles[0].timestamp.date()
    last_date = candles[-1].timestamp.date()

    expected: set[datetime] = set()
    current_date = first_date
    while current_date <= last_date:
        if is_trading_day(current_date):
            for ts in candle_timestamps_for_day(current_date, timeframe):
                expected.add(ts)
        current_date += timedelta(days=1)

    existing: dict[datetime, Candle] = {c.timestamp: c for c in candles}
    result: list[Candle] = []
    prev_close = candles[0].open

    for ts in sorted(expected):
        if ts in existing:
            candle = existing[ts]
            result.append(candle)
            prev_close = candle.close
        elif ts >= candles[0].timestamp and ts <= candles[-1].timestamp:
            # Gap within data range — fill with flat candle
            filler = Candle(
                timestamp=ts,
                symbol=candles[0].symbol,
                exchange=candles[0].exchange,
                timeframe=timeframe,
                open=prev_close,
                high=prev_close,
                low=prev_close,
                close=prev_close,
                volume=0,
                oi=0,
            )
            result.append(filler)

    return result


def validate_candle_sequence(candles: list[Candle]) -> list[str]:
    """
    Validate that a candle sequence has no obvious data quality issues.

    Returns a list of warning strings (empty = clean data).
    """
    warnings: list[str] = []

    for i, candle in enumerate(candles):
        if candle.high < candle.low:
            warnings.append(f"Candle {i} ({candle.timestamp}): high < low")
        if candle.open <= 0 or candle.close <= 0:
            warnings.append(f"Candle {i} ({candle.timestamp}): non-positive OHLC")
        if candle.high < max(candle.open, candle.close):
            warnings.append(f"Candle {i} ({candle.timestamp}): high below open/close")
        if candle.low > min(candle.open, candle.close):
            warnings.append(f"Candle {i} ({candle.timestamp}): low above open/close")

    return warnings


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _merge_candles(
    bucket_timestamp: datetime,
    source_candles: list[Candle],
    timeframe: int,
) -> Candle:
    """Merge multiple 1m candles into one OHLCV candle for the given bucket."""
    assert source_candles, "Cannot merge empty candle list"

    first = source_candles[0]
    return Candle(
        timestamp=bucket_timestamp,
        symbol=first.symbol,
        exchange=first.exchange,
        timeframe=timeframe,
        open=first.open,
        high=max(c.high for c in source_candles),
        low=min(c.low for c in source_candles),
        close=source_candles[-1].close,
        volume=sum(c.volume for c in source_candles),
        oi=source_candles[-1].oi,  # OI at end of period
    )
