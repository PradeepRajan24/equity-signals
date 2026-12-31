"""IST timezone utilities and market calendar helpers."""

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from src.config.constants import (
    IST,
    MARKET_CLOSE_HOUR,
    MARKET_CLOSE_MINUTE,
    MARKET_OPEN_HOUR,
    MARKET_OPEN_MINUTE,
    NSE_HOLIDAYS,
)

_MARKET_OPEN = time(MARKET_OPEN_HOUR, MARKET_OPEN_MINUTE)
_MARKET_CLOSE = time(MARKET_CLOSE_HOUR, MARKET_CLOSE_MINUTE)


def now_ist() -> datetime:
    """Return current datetime in IST."""
    return datetime.now(tz=IST)


def to_ist(dt: datetime) -> datetime:
    """Convert any timezone-aware datetime to IST."""
    return dt.astimezone(IST)


def is_trading_day(d: date) -> bool:
    """Return True if d is a weekday that is not an NSE holiday."""
    if d.weekday() >= 5:  # Saturday=5, Sunday=6
        return False
    return d.isoformat() not in NSE_HOLIDAYS


def is_market_open(dt: datetime | None = None) -> bool:
    """Return True if the given datetime (or now) falls within NSE market hours."""
    dt_ist = to_ist(dt) if dt is not None else now_ist()
    if not is_trading_day(dt_ist.date()):
        return False
    current_time = dt_ist.time().replace(second=0, microsecond=0)
    return _MARKET_OPEN <= current_time <= _MARKET_CLOSE


def market_open_time(d: date) -> datetime:
    """Return the market open datetime for a given date (IST)."""
    return datetime.combine(d, _MARKET_OPEN, tzinfo=IST)


def market_close_time(d: date) -> datetime:
    """Return the market close datetime for a given date (IST)."""
    return datetime.combine(d, _MARKET_CLOSE, tzinfo=IST)


def next_market_open(dt: datetime | None = None) -> datetime:
    """Return the next market open datetime from the given datetime (or now)."""
    dt_ist = to_ist(dt) if dt is not None else now_ist()
    candidate = dt_ist.date()

    # If we're before today's open, today could be next
    if dt_ist.time() < _MARKET_OPEN and is_trading_day(candidate):
        return market_open_time(candidate)

    # Otherwise advance to the next trading day
    candidate += timedelta(days=1)
    while not is_trading_day(candidate):
        candidate += timedelta(days=1)
    return market_open_time(candidate)


def previous_trading_day(d: date) -> date:
    """Return the previous trading day before d."""
    candidate = d - timedelta(days=1)
    while not is_trading_day(candidate):
        candidate -= timedelta(days=1)
    return candidate


def trading_days_between(start: date, end: date) -> list[date]:
    """Return all trading days in [start, end] inclusive."""
    days: list[date] = []
    current = start
    while current <= end:
        if is_trading_day(current):
            days.append(current)
        current += timedelta(days=1)
    return days


def floor_to_timeframe(dt: datetime, timeframe_minutes: int) -> datetime:
    """Floor a datetime to the nearest timeframe boundary (e.g., 5m → :00, :05, :10, ...)."""
    if timeframe_minutes >= 1440:
        # Daily: floor to market open of that day
        return market_open_time(dt.date())
    total_minutes = dt.hour * 60 + dt.minute
    floored_minutes = (total_minutes // timeframe_minutes) * timeframe_minutes
    return dt.replace(
        hour=floored_minutes // 60,
        minute=floored_minutes % 60,
        second=0,
        microsecond=0,
    )


def candle_timestamps_for_day(d: date, timeframe_minutes: int) -> list[datetime]:
    """Return all candle open timestamps for a given trading day and timeframe."""
    if not is_trading_day(d):
        return []
    if timeframe_minutes >= 1440:
        return [market_open_time(d)]

    open_dt = market_open_time(d)
    close_dt = market_close_time(d)
    timestamps: list[datetime] = []
    current = open_dt
    while current < close_dt:
        timestamps.append(current)
        current += timedelta(minutes=timeframe_minutes)
    return timestamps
