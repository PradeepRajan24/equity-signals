"""OHLCV repository — all reads/writes go through this module."""

import json
from datetime import datetime, timedelta
from typing import Any

import structlog
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine

from src.config.settings import get_settings
from src.data.models import Candle, Instrument

logger = structlog.get_logger(__name__)


def _make_engine(database_url: str | None = None) -> AsyncEngine:
    url = database_url or get_settings().database_url
    # asyncpg requires postgresql+asyncpg:// scheme
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
    return create_async_engine(url, echo=False, pool_size=5, max_overflow=10)


_engine: AsyncEngine | None = None


def get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        _engine = _make_engine()
    return _engine


# ---------------------------------------------------------------------------
# Candle Repository
# ---------------------------------------------------------------------------

async def save_candles(candles: list[Candle], conn: AsyncConnection | None = None) -> int:
    """
    Upsert a list of Candle objects into the ohlcv table.

    Returns the number of rows inserted/updated.
    """
    if not candles:
        return 0

    rows = [_candle_to_row(c) for c in candles]

    upsert_sql = text("""
        INSERT INTO ohlcv (timestamp, symbol, exchange, timeframe, open, high, low, close, volume, oi)
        VALUES (:timestamp, :symbol, :exchange, :timeframe, :open, :high, :low, :close, :volume, :oi)
        ON CONFLICT (timestamp, symbol, exchange, timeframe)
        DO UPDATE SET
            open   = EXCLUDED.open,
            high   = EXCLUDED.high,
            low    = EXCLUDED.low,
            close  = EXCLUDED.close,
            volume = EXCLUDED.volume,
            oi     = EXCLUDED.oi
    """)

    async def _execute(c: AsyncConnection) -> int:
        await c.execute(upsert_sql, rows)
        return len(rows)

    if conn is not None:
        count = await _execute(conn)
    else:
        async with get_engine().begin() as c:
            count = await _execute(c)

    logger.debug("repository.candles_saved", count=count)
    return count


async def get_candles(
    symbol: str,
    timeframe: int,
    from_dt: datetime,
    to_dt: datetime,
    exchange: str = "NSE",
    conn: AsyncConnection | None = None,
) -> list[Candle]:
    """
    Fetch candles for a symbol/timeframe in [from_dt, to_dt].

    Returns a new list sorted by timestamp ascending.
    """
    query = text("""
        SELECT timestamp, symbol, exchange, timeframe, open, high, low, close, volume, oi
        FROM ohlcv
        WHERE symbol = :symbol
          AND exchange = :exchange
          AND timeframe = :timeframe
          AND timestamp >= :from_dt
          AND timestamp <= :to_dt
        ORDER BY timestamp ASC
    """)
    params = {
        "symbol": symbol,
        "exchange": exchange,
        "timeframe": timeframe,
        "from_dt": from_dt,
        "to_dt": to_dt,
    }

    async def _fetch(c: AsyncConnection) -> list[Candle]:
        result = await c.execute(query, params)
        return [_row_to_candle(row) for row in result.mappings()]

    if conn is not None:
        return await _fetch(conn)

    async with get_engine().connect() as c:
        return await _fetch(c)


async def get_latest_candle(
    symbol: str,
    timeframe: int,
    exchange: str = "NSE",
    conn: AsyncConnection | None = None,
) -> Candle | None:
    """Return the most recent candle for a symbol/timeframe, or None."""
    query = text("""
        SELECT timestamp, symbol, exchange, timeframe, open, high, low, close, volume, oi
        FROM ohlcv
        WHERE symbol = :symbol
          AND exchange = :exchange
          AND timeframe = :timeframe
        ORDER BY timestamp DESC
        LIMIT 1
    """)
    params = {"symbol": symbol, "exchange": exchange, "timeframe": timeframe}

    async def _fetch(c: AsyncConnection) -> Candle | None:
        result = await c.execute(query, params)
        row = result.mappings().first()
        return _row_to_candle(row) if row else None

    if conn is not None:
        return await _fetch(conn)

    async with get_engine().connect() as c:
        return await _fetch(c)


async def get_latest_n_candles(
    symbol: str,
    timeframe: int,
    n: int,
    exchange: str = "NSE",
    conn: AsyncConnection | None = None,
) -> list[Candle]:
    """Return the N most recent candles, sorted ascending."""
    query = text("""
        SELECT timestamp, symbol, exchange, timeframe, open, high, low, close, volume, oi
        FROM (
            SELECT timestamp, symbol, exchange, timeframe, open, high, low, close, volume, oi
            FROM ohlcv
            WHERE symbol = :symbol
              AND exchange = :exchange
              AND timeframe = :timeframe
            ORDER BY timestamp DESC
            LIMIT :n
        ) sub
        ORDER BY timestamp ASC
    """)
    params = {"symbol": symbol, "exchange": exchange, "timeframe": timeframe, "n": n}

    async def _fetch(c: AsyncConnection) -> list[Candle]:
        result = await c.execute(query, params)
        return [_row_to_candle(row) for row in result.mappings()]

    if conn is not None:
        return await _fetch(conn)

    async with get_engine().connect() as c:
        return await _fetch(c)


# ---------------------------------------------------------------------------
# Instrument Repository
# ---------------------------------------------------------------------------

async def save_instruments(instruments: list[Instrument], conn: AsyncConnection | None = None) -> int:
    """Upsert instruments. Returns count."""
    if not instruments:
        return 0

    rows = [_instrument_to_row(i) for i in instruments]
    upsert_sql = text("""
        INSERT INTO instruments
            (instrument_token, symbol, exchange, name, instrument_type, segment,
             lot_size, tick_size, expiry, strike, is_active, updated_at)
        VALUES
            (:instrument_token, :symbol, :exchange, :name, :instrument_type, :segment,
             :lot_size, :tick_size, :expiry, :strike, :is_active, NOW())
        ON CONFLICT (instrument_token) DO UPDATE SET
            symbol          = EXCLUDED.symbol,
            exchange        = EXCLUDED.exchange,
            name            = EXCLUDED.name,
            instrument_type = EXCLUDED.instrument_type,
            lot_size        = EXCLUDED.lot_size,
            tick_size       = EXCLUDED.tick_size,
            is_active       = EXCLUDED.is_active,
            updated_at      = NOW()
    """)

    async def _execute(c: AsyncConnection) -> int:
        await c.execute(upsert_sql, rows)
        return len(rows)

    if conn is not None:
        return await _execute(conn)

    async with get_engine().begin() as c:
        return await _execute(c)


async def find_instrument(
    symbol: str,
    exchange: str = "NSE",
    conn: AsyncConnection | None = None,
) -> Instrument | None:
    """Look up a single instrument by symbol and exchange."""
    query = text("""
        SELECT instrument_token, symbol, exchange, name, instrument_type, segment,
               lot_size, tick_size, expiry, strike, is_active
        FROM instruments
        WHERE symbol = :symbol AND exchange = :exchange AND is_active = TRUE
        LIMIT 1
    """)

    async def _fetch(c: AsyncConnection) -> Instrument | None:
        result = await c.execute(query, {"symbol": symbol, "exchange": exchange})
        row = result.mappings().first()
        return _row_to_instrument(row) if row else None

    if conn is not None:
        return await _fetch(conn)

    async with get_engine().connect() as c:
        return await _fetch(c)


# ---------------------------------------------------------------------------
# Signal Repository
# ---------------------------------------------------------------------------

async def save_signal(signal: Any, conn: AsyncConnection | None = None) -> None:
    """
    Persist a Signal to the signals table.

    Args:
        signal: A Signal Pydantic model instance.
        conn:   Optional connection for transaction participation.
    """
    insert_sql = text("""
        INSERT INTO signals
            (generated_at, symbol, exchange, direction, confidence_pct,
             expected_move_pct, time_horizon_min, model_version, feature_snapshot)
        VALUES
            (:generated_at, :symbol, :exchange, :direction, :confidence_pct,
             :expected_move_pct, :time_horizon_min, :model_version,
             CAST(:feature_snapshot AS JSONB))
        ON CONFLICT DO NOTHING
    """)
    params = {
        "generated_at": signal.generated_at,
        "symbol": signal.symbol,
        "exchange": signal.exchange,
        "direction": signal.direction.value,
        "confidence_pct": signal.confidence_pct,
        "expected_move_pct": signal.expected_move_pct,
        "time_horizon_min": signal.time_horizon_min,
        "model_version": signal.model_version,
        "feature_snapshot": json.dumps(signal.feature_snapshot),
    }

    async def _execute(c: AsyncConnection) -> None:
        await c.execute(insert_sql, params)

    if conn is not None:
        await _execute(conn)
    else:
        async with get_engine().begin() as c:
            await _execute(c)


async def query_signals(
    symbol: str | None = None,
    direction: str | None = None,
    from_dt: datetime | None = None,
    to_dt: datetime | None = None,
    offset: int = 0,
    limit: int = 50,
    conn: AsyncConnection | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """
    Paginated signal query with optional filters.

    Returns:
        (rows, total_count) tuple.
    """
    filters = []
    params: dict[str, Any] = {"limit": limit, "offset": offset}

    if symbol:
        filters.append("symbol = :symbol")
        params["symbol"] = symbol
    if direction:
        filters.append("direction = :direction")
        params["direction"] = direction
    if from_dt:
        filters.append("generated_at >= :from_dt")
        params["from_dt"] = from_dt
    if to_dt:
        filters.append("generated_at <= :to_dt")
        params["to_dt"] = to_dt

    where = ("WHERE " + " AND ".join(filters)) if filters else ""

    data_sql = text(f"""
        SELECT id, generated_at, symbol, exchange, direction, confidence_pct,
               expected_move_pct, time_horizon_min, model_version,
               was_correct, actual_move_pct
        FROM signals
        {where}
        ORDER BY generated_at DESC
        LIMIT :limit OFFSET :offset
    """)
    count_sql = text(f"SELECT COUNT(*) FROM signals {where}")

    async def _fetch(c: AsyncConnection) -> tuple[list[dict[str, Any]], int]:
        count_result = await c.execute(count_sql, params)
        total = count_result.scalar() or 0
        data_result = await c.execute(data_sql, params)
        rows = [dict(r) for r in data_result.mappings()]
        return rows, int(total)

    if conn is not None:
        return await _fetch(conn)
    async with get_engine().connect() as c:
        return await _fetch(c)


async def get_signal_by_id(
    signal_id: int,
    conn: AsyncConnection | None = None,
) -> dict[str, Any] | None:
    """Return a single signal row by primary key, or None."""
    query = text("""
        SELECT id, generated_at, symbol, exchange, direction, confidence_pct,
               expected_move_pct, time_horizon_min, model_version,
               was_correct, actual_move_pct, feature_snapshot
        FROM signals
        WHERE id = :id
    """)

    async def _fetch(c: AsyncConnection) -> dict[str, Any] | None:
        result = await c.execute(query, {"id": signal_id})
        row = result.mappings().first()
        return dict(row) if row else None

    if conn is not None:
        return await _fetch(conn)
    async with get_engine().connect() as c:
        return await _fetch(c)


async def get_unevaluated_signals(
    lookback_hours: int = 24,
    conn: AsyncConnection | None = None,
) -> list[dict[str, Any]]:
    """
    Return signals whose time horizon has elapsed but outcome is not yet recorded.

    Includes close_price from feature_snapshot (needed to compute actual move).
    """
    query = text("""
        SELECT id, generated_at, symbol, exchange, direction,
               time_horizon_min, confidence_pct,
               feature_snapshot->>'close_price' AS close_price
        FROM signals
        WHERE was_correct IS NULL
          AND generated_at >= NOW() - make_interval(hours => :hours)
          AND generated_at + (time_horizon_min || ' minutes')::interval < NOW()
        ORDER BY generated_at ASC
    """)

    async def _fetch(c: AsyncConnection) -> list[dict[str, Any]]:
        result = await c.execute(query, {"hours": lookback_hours})
        return [dict(r) for r in result.mappings()]

    if conn is not None:
        return await _fetch(conn)
    async with get_engine().connect() as c:
        return await _fetch(c)


async def update_signal_outcome(
    signal_id: int,
    outcome: dict[str, Any],
    conn: AsyncConnection | None = None,
) -> None:
    """Write was_correct and actual_move_pct back to a signal row."""
    update_sql = text("""
        UPDATE signals
        SET was_correct      = :was_correct,
            actual_move_pct  = :actual_move_pct,
            outcome_at       = NOW()
        WHERE id = :id
    """)
    params = {
        "id": signal_id,
        "was_correct": outcome["was_correct"],
        "actual_move_pct": outcome["actual_move_pct"],
    }

    async def _execute(c: AsyncConnection) -> None:
        await c.execute(update_sql, params)

    if conn is not None:
        await _execute(conn)
    else:
        async with get_engine().begin() as c:
            await _execute(c)


async def get_evaluated_signals(
    window_days: int = 7,
    conn: AsyncConnection | None = None,
) -> list[dict[str, Any]]:
    """Return evaluated signals (was_correct IS NOT NULL) from the last window_days."""
    query = text("""
        SELECT id, generated_at, symbol, direction, was_correct
        FROM signals
        WHERE was_correct IS NOT NULL
          AND generated_at >= NOW() - (:days || ' days')::interval
        ORDER BY generated_at DESC
    """)

    async def _fetch(c: AsyncConnection) -> list[dict[str, Any]]:
        result = await c.execute(query, {"days": window_days})
        return [dict(r) for r in result.mappings()]

    if conn is not None:
        return await _fetch(conn)
    async with get_engine().connect() as c:
        return await _fetch(c)


async def get_candle_at(
    symbol: str,
    timeframe: int,
    at: datetime,
    exchange: str = "NSE",
    tolerance_minutes: int = 2,
    conn: AsyncConnection | None = None,
) -> dict[str, Any] | None:
    """
    Fetch the candle closest to `at` (within tolerance_minutes).

    Used by the accuracy tracker to look up the exit price.
    """
    query = text("""
        SELECT timestamp, symbol, exchange, open, high, low, close, volume
        FROM ohlcv
        WHERE symbol    = :symbol
          AND exchange  = :exchange
          AND timeframe = :timeframe
          AND timestamp BETWEEN :from_ts AND :to_ts
        ORDER BY ABS(EXTRACT(EPOCH FROM (timestamp - :at))) ASC
        LIMIT 1
    """)
    params = {
        "symbol": symbol,
        "exchange": exchange,
        "timeframe": timeframe,
        "at": at,
        "from_ts": at - timedelta(minutes=tolerance_minutes),
        "to_ts": at + timedelta(minutes=tolerance_minutes),
    }

    async def _fetch(c: AsyncConnection) -> dict[str, Any] | None:
        result = await c.execute(query, params)
        row = result.mappings().first()
        return dict(row) if row else None

    if conn is not None:
        return await _fetch(conn)
    async with get_engine().connect() as c:
        return await _fetch(c)


# ---------------------------------------------------------------------------
# Instrument search
# ---------------------------------------------------------------------------

async def search_instruments(
    query: str | None = None,
    exchange: str | None = None,
    limit: int = 100,
    conn: AsyncConnection | None = None,
) -> list[dict[str, Any]]:
    """Search instruments by symbol prefix or name substring."""
    filters = ["is_active = TRUE"]
    params: dict[str, Any] = {"limit": limit}

    if query:
        filters.append("(symbol ILIKE :q OR name ILIKE :q)")
        params["q"] = f"%{query}%"
    if exchange:
        filters.append("exchange = :exchange")
        params["exchange"] = exchange

    where = "WHERE " + " AND ".join(filters)
    sql = text(f"""
        SELECT instrument_token, symbol, exchange, name, instrument_type,
               lot_size, tick_size
        FROM instruments
        {where}
        ORDER BY symbol ASC
        LIMIT :limit
    """)

    async def _fetch(c: AsyncConnection) -> list[dict[str, Any]]:
        result = await c.execute(sql, params)
        return [dict(r) for r in result.mappings()]

    if conn is not None:
        return await _fetch(conn)
    async with get_engine().connect() as c:
        return await _fetch(c)


# ---------------------------------------------------------------------------
# Model registry listing
# ---------------------------------------------------------------------------

async def list_model_registry(
    conn: AsyncConnection | None = None,
) -> list[dict[str, Any]]:
    """Return all model registry entries, newest first."""
    query = text("""
        SELECT version, timeframe, label_horizon, sample_count, model_path,
               wf_accuracy, is_active, created_at, promoted_at, retired_at
        FROM model_registry
        ORDER BY created_at DESC
    """)

    async def _fetch(c: AsyncConnection) -> list[dict[str, Any]]:
        result = await c.execute(query)
        return [dict(r) for r in result.mappings()]

    if conn is not None:
        return await _fetch(conn)
    async with get_engine().connect() as c:
        return await _fetch(c)


# ---------------------------------------------------------------------------
# Private helpers (pure functions)
# ---------------------------------------------------------------------------

def _candle_to_row(c: Candle) -> dict[str, Any]:
    return {
        "timestamp": c.timestamp,
        "symbol": c.symbol,
        "exchange": c.exchange,
        "timeframe": c.timeframe,
        "open": c.open,
        "high": c.high,
        "low": c.low,
        "close": c.close,
        "volume": c.volume,
        "oi": c.oi,
    }


def _row_to_candle(row: Any) -> Candle:
    return Candle(
        timestamp=row["timestamp"],
        symbol=row["symbol"],
        exchange=row["exchange"],
        timeframe=row["timeframe"],
        open=float(row["open"]),
        high=float(row["high"]),
        low=float(row["low"]),
        close=float(row["close"]),
        volume=int(row["volume"]),
        oi=int(row["oi"]),
    )


def _instrument_to_row(i: Instrument) -> dict[str, Any]:
    return {
        "instrument_token": i.instrument_token,
        "symbol": i.symbol,
        "exchange": i.exchange,
        "name": i.name,
        "instrument_type": i.instrument_type,
        "segment": i.segment,
        "lot_size": i.lot_size,
        "tick_size": i.tick_size,
        "expiry": i.expiry,
        "strike": i.strike,
        "is_active": i.is_active,
    }


def _row_to_instrument(row: Any) -> Instrument:
    return Instrument(
        instrument_token=int(row["instrument_token"]),
        symbol=row["symbol"],
        exchange=row["exchange"],
        name=row.get("name", ""),
        instrument_type=row.get("instrument_type", "EQ"),
        segment=row.get("segment", "NSE"),
        lot_size=int(row.get("lot_size", 1)),
        tick_size=float(row.get("tick_size", 0.05)),
        expiry=row.get("expiry"),
        strike=float(row["strike"]) if row.get("strike") else None,
        is_active=bool(row.get("is_active", True)),
    )
