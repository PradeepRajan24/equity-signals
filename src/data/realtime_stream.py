"""
Real-time tick streamer — subscribes to broker WebSocket and publishes
each tick to a Redis Stream.

Architecture:
  BrokerWebSocket → TickStreamer → Redis Stream "ticks:{symbol}"

Redis Stream entry format (field→value):
  symbol       → "RELIANCE"
  exchange     → "NSE"
  last_price   → "2450.50"
  volume       → "12345"
  oi           → "0"
  bid          → "2450.45"
  ask          → "2450.55"
  timestamp    → "2024-01-15T09:30:00"
"""

import asyncio
import json
from datetime import datetime

import structlog

from src.data.broker_client import BrokerClient
from src.data.models import Tick

logger = structlog.get_logger(__name__)

_HEARTBEAT_INTERVAL = 10       # seconds between heartbeat checks
_MAX_MISSED_HEARTBEATS = 3     # alert after this many consecutive misses
_INITIAL_BACKOFF = 1.0         # seconds
_MAX_BACKOFF = 30.0            # seconds
_STREAM_MAX_LEN = 10_000       # max entries per Redis stream (approx)


class TickStreamer:
    """
    Subscribes to a broker WebSocket and fans out ticks to Redis Streams.

    Each symbol gets its own Redis Stream at key "ticks:{symbol}".
    The streamer auto-reconnects with exponential backoff on disconnect.
    """

    def __init__(self) -> None:
        self._running = False
        self._missed_heartbeats = 0
        self._last_tick_at: datetime | None = None

    async def start(
        self,
        broker: BrokerClient,
        instrument_tokens: list[int],
        redis_client: object,
    ) -> None:
        """
        Start streaming ticks.

        Args:
            broker:             Authenticated broker client.
            instrument_tokens:  List of tokens to subscribe to.
            redis_client:       Connected async Redis client.
        """
        self._running = True
        backoff = _INITIAL_BACKOFF
        logger.info("tick_streamer.starting", n_instruments=len(instrument_tokens))

        while self._running:
            try:
                async for tick in broker.stream_ticks(instrument_tokens):
                    if not self._running:
                        break
                    await self._publish_tick(tick, redis_client)
                    self._last_tick_at = datetime.now()
                    self._missed_heartbeats = 0
                    backoff = _INITIAL_BACKOFF  # reset backoff on successful tick
            except Exception as exc:
                if not self._running:
                    break
                logger.warning(
                    "tick_streamer.reconnect",
                    error=str(exc),
                    backoff_seconds=backoff,
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, _MAX_BACKOFF)

        logger.info("tick_streamer.stopped")

    def stop(self) -> None:
        """Signal the streamer to stop after the current tick is processed."""
        self._running = False
        logger.info("tick_streamer.stop_requested")

    async def _publish_tick(self, tick: Tick, redis_client: object) -> None:
        """Publish a single tick to the Redis stream for its symbol."""
        stream_key = f"ticks:{tick.symbol}"
        fields = {
            "symbol": tick.symbol,
            "exchange": tick.exchange,
            "last_price": str(tick.last_price),
            "volume": str(tick.volume),
            "oi": str(tick.oi),
            "bid": str(tick.bid),
            "ask": str(tick.ask),
            "bid_qty": str(tick.bid_qty),
            "ask_qty": str(tick.ask_qty),
            "change": str(tick.change),
            "timestamp": tick.timestamp.isoformat(),
        }
        await redis_client.xadd(stream_key, fields, maxlen=_STREAM_MAX_LEN, approximate=True)

    async def _heartbeat_loop(self, alert_callback=None) -> None:
        """
        Background task: checks for stalled tick stream.
        Fires alert_callback if heartbeats are consistently missed.
        """
        while self._running:
            await asyncio.sleep(_HEARTBEAT_INTERVAL)
            now = datetime.now()
            if self._last_tick_at is not None:
                elapsed = (now - self._last_tick_at).total_seconds()
                if elapsed > _HEARTBEAT_INTERVAL:
                    self._missed_heartbeats += 1
                    logger.warning(
                        "tick_streamer.heartbeat_missed",
                        missed=self._missed_heartbeats,
                        seconds_since_last_tick=round(elapsed, 1),
                    )
                    if self._missed_heartbeats >= _MAX_MISSED_HEARTBEATS and alert_callback:
                        await alert_callback(f"No ticks for {elapsed:.0f}s — possible stall")
                else:
                    self._missed_heartbeats = 0
