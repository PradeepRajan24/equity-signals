"""Zerodha Kite Connect broker client implementation."""

import asyncio
import time as time_module
from collections.abc import Callable
from datetime import datetime
from typing import Any

import pyotp
import structlog

from src.config.constants import (
    IST,
    KITE_HISTORICAL_REQUESTS_PER_SECOND,
    KITE_MAX_INSTRUMENTS_PER_SUBSCRIBE,
    TIMEFRAME_1D,
    TIMEFRAME_1H,
    TIMEFRAME_1M,
    TIMEFRAME_15M,
    TIMEFRAME_5M,
)
from src.config.settings import get_settings
from src.data.broker_client import BrokerAuthError, BrokerDataError, BrokerRateLimitError
from src.data.models import Candle, CandleRange, Instrument, Tick

logger = structlog.get_logger(__name__)

# Kite API interval strings for each timeframe (minutes)
_KITE_INTERVALS: dict[int, str] = {
    TIMEFRAME_1M: "minute",
    TIMEFRAME_5M: "5minute",
    TIMEFRAME_15M: "15minute",
    TIMEFRAME_1H: "60minute",
    TIMEFRAME_1D: "day",
}

# Max days per historical request per interval (Kite limits)
_KITE_MAX_DAYS: dict[int, int] = {
    TIMEFRAME_1M: 60,
    TIMEFRAME_5M: 100,
    TIMEFRAME_15M: 200,
    TIMEFRAME_1H: 400,
    TIMEFRAME_1D: 2000,
}


class KiteClient:
    """
    Zerodha Kite Connect client.

    Handles TOTP-based authentication, rate-limited historical data fetching,
    and WebSocket tick streaming with auto-reconnect.
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._kite: Any = None  # kiteconnect.KiteConnect
        self._ticker: Any = None  # kiteconnect.KiteTicker
        self._last_request_time = 0.0
        self._min_request_interval = 1.0 / KITE_HISTORICAL_REQUESTS_PER_SECOND

    async def authenticate(self) -> None:
        """Authenticate with Kite using access token (preferred) or TOTP login."""
        try:
            from kiteconnect import KiteConnect  # type: ignore[import]
        except ImportError as exc:
            raise BrokerAuthError("kiteconnect package not installed") from exc

        settings = self._settings
        self._kite = KiteConnect(api_key=settings.kite_api_key)

        if settings.kite_access_token:
            self._kite.set_access_token(settings.kite_access_token)
            logger.info("kite.authenticated", method="access_token")
            return

        # TOTP-based login (for automated authentication)
        try:
            totp = pyotp.TOTP(settings.kite_totp_secret.get_secret_value())
            session = await asyncio.to_thread(
                self._kite.generate_session,
                settings.kite_user_id,
                settings.kite_password.get_secret_value(),
                totp.now(),
                settings.kite_api_secret.get_secret_value(),
            )
            self._kite.set_access_token(session["access_token"])
            logger.info("kite.authenticated", method="totp")
        except Exception as exc:
            raise BrokerAuthError(f"Kite TOTP authentication failed: {exc}") from exc

    async def get_instruments(self, exchange: str = "NSE") -> list[Instrument]:
        """Fetch instrument list for the given exchange."""
        self._ensure_authenticated()
        try:
            raw = await asyncio.to_thread(self._kite.instruments, exchange)
        except Exception as exc:
            raise BrokerDataError(f"Failed to fetch instruments: {exc}") from exc

        return [_parse_instrument(row) for row in raw]

    async def fetch_historical(self, request: CandleRange) -> list[Candle]:
        """
        Fetch historical candles with automatic chunking and rate limiting.

        Kite limits each request to a fixed number of days per interval.
        This method transparently chunks the request and merges results.
        """
        self._ensure_authenticated()

        if request.timeframe not in _KITE_INTERVALS:
            raise BrokerDataError(f"Unsupported timeframe: {request.timeframe}")

        interval = _KITE_INTERVALS[request.timeframe]
        max_days = _KITE_MAX_DAYS[request.timeframe]

        # Determine instrument token
        instrument_token = request.instrument_token
        if instrument_token is None:
            raise BrokerDataError(
                "instrument_token is required for Kite historical fetch. "
                "Use get_instruments() to look up the token."
            )

        candles: list[Candle] = []
        chunk_start = request.from_dt
        total_days = (request.to_dt - request.from_dt).days

        while chunk_start < request.to_dt:
            chunk_end = min(
                request.to_dt,
                chunk_start.replace(hour=23, minute=59)
                + __import__("datetime").timedelta(days=max_days - 1),
            )

            await self._rate_limit()
            try:
                raw = await asyncio.to_thread(
                    self._kite.historical_data,
                    instrument_token,
                    chunk_start,
                    chunk_end,
                    interval,
                    continuous=False,
                    oi=True,
                )
            except Exception as exc:
                error_str = str(exc).lower()
                if "too many requests" in error_str or "429" in error_str:
                    raise BrokerRateLimitError(f"Kite rate limit hit: {exc}") from exc
                raise BrokerDataError(f"Kite historical fetch failed: {exc}") from exc

            for row in raw:
                candles.append(
                    _parse_kite_candle(row, request.symbol, request.exchange, request.timeframe)
                )

            chunk_start = chunk_end + __import__("datetime").timedelta(minutes=1)

        candles.sort(key=lambda c: c.timestamp)
        logger.info(
            "kite.historical_fetched",
            symbol=request.symbol,
            timeframe=request.timeframe,
            candle_count=len(candles),
        )
        return candles

    async def subscribe_ticks(
        self,
        instrument_tokens: list[int],
        on_tick: Callable[[Tick], None],
    ) -> None:
        """Subscribe to real-time WebSocket tick stream."""
        self._ensure_authenticated()

        if len(instrument_tokens) > KITE_MAX_INSTRUMENTS_PER_SUBSCRIBE:
            raise BrokerDataError(
                f"Cannot subscribe to more than {KITE_MAX_INSTRUMENTS_PER_SUBSCRIBE} instruments"
            )

        try:
            from kiteconnect import KiteTicker  # type: ignore[import]
        except ImportError as exc:
            raise BrokerAuthError("kiteconnect package not installed") from exc

        settings = self._settings
        self._ticker = KiteTicker(settings.kite_api_key, settings.kite_access_token)

        # Build token → symbol map (caller is responsible for providing this elsewhere;
        # here we store a reference so callbacks can resolve symbols)
        self._token_map: dict[int, str] = {}

        def on_ticks(ws: Any, ticks: list[dict]) -> None:  # type: ignore[type-arg]
            for raw_tick in ticks:
                try:
                    tick = _parse_kite_tick(raw_tick)
                    on_tick(tick)
                except Exception:
                    logger.exception("kite.tick_parse_error", raw=raw_tick)

        def on_connect(ws: Any, response: Any) -> None:
            ws.subscribe(instrument_tokens)
            ws.set_mode(ws.MODE_FULL, instrument_tokens)
            logger.info("kite.ws_connected", token_count=len(instrument_tokens))

        def on_error(ws: Any, code: int, reason: str) -> None:
            logger.error("kite.ws_error", code=code, reason=reason)

        def on_close(ws: Any, code: int, reason: str) -> None:
            logger.warning("kite.ws_closed", code=code, reason=reason)

        self._ticker.on_ticks = on_ticks
        self._ticker.on_connect = on_connect
        self._ticker.on_error = on_error
        self._ticker.on_close = on_close

        # Run WebSocket in thread (KiteTicker uses its own thread internally)
        await asyncio.to_thread(self._ticker.connect, threaded=True, disable_ssl_verification=False)

    async def unsubscribe(self, instrument_tokens: list[int]) -> None:
        if self._ticker is not None:
            await asyncio.to_thread(self._ticker.unsubscribe, instrument_tokens)

    async def close(self) -> None:
        if self._ticker is not None:
            try:
                await asyncio.to_thread(self._ticker.close)
            except Exception:
                pass
        logger.info("kite.connection_closed")

    def _ensure_authenticated(self) -> None:
        if self._kite is None:
            raise BrokerAuthError("Not authenticated. Call authenticate() first.")

    async def _rate_limit(self) -> None:
        """Enforce the Kite rate limit (3 requests/second)."""
        elapsed = time_module.monotonic() - self._last_request_time
        if elapsed < self._min_request_interval:
            await asyncio.sleep(self._min_request_interval - elapsed)
        self._last_request_time = time_module.monotonic()


# --- Parsing helpers ---

def _parse_instrument(row: dict) -> Instrument:  # type: ignore[type-arg]
    return Instrument(
        instrument_token=row["instrument_token"],
        symbol=row["tradingsymbol"],
        exchange=row.get("exchange", "NSE"),
        name=row.get("name", ""),
        instrument_type=row.get("instrument_type", "EQ"),
        segment=row.get("segment", "NSE"),
        lot_size=int(row.get("lot_size", 1)),
        tick_size=float(row.get("tick_size", 0.05)),
        expiry=row.get("expiry") or None,
        strike=float(row["strike"]) if row.get("strike") else None,
        is_active=True,
    )


def _parse_kite_candle(row: dict, symbol: str, exchange: str, timeframe: int) -> Candle:  # type: ignore[type-arg]
    ts = row["date"]
    if isinstance(ts, str):
        ts = datetime.fromisoformat(ts)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=IST)
    return Candle(
        timestamp=ts,
        symbol=symbol,
        exchange=exchange,
        timeframe=timeframe,
        open=float(row["open"]),
        high=float(row["high"]),
        low=float(row["low"]),
        close=float(row["close"]),
        volume=int(row.get("volume", 0)),
        oi=int(row.get("oi", 0)),
    )


def _parse_kite_tick(raw: dict) -> Tick:  # type: ignore[type-arg]
    ts = raw.get("timestamp") or datetime.now(tz=IST)
    if isinstance(ts, str):
        ts = datetime.fromisoformat(ts)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=IST)
    return Tick(
        timestamp=ts,
        instrument_token=raw["instrument_token"],
        symbol=raw.get("tradingsymbol", ""),
        exchange=raw.get("exchange", "NSE"),
        last_price=float(raw.get("last_price", 0)),
        volume=int(raw.get("volume", 0)),
        oi=int(raw.get("oi", 0)),
        bid=float(raw.get("depth", {}).get("buy", [{}])[0].get("price", 0)),
        ask=float(raw.get("depth", {}).get("sell", [{}])[0].get("price", 0)),
        bid_qty=int(raw.get("depth", {}).get("buy", [{}])[0].get("quantity", 0)),
        ask_qty=int(raw.get("depth", {}).get("sell", [{}])[0].get("quantity", 0)),
        change=float(raw.get("change", 0)),
    )
