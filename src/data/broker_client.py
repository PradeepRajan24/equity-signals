"""Abstract broker interface using Python Protocol (structural subtyping)."""

from collections.abc import AsyncIterator, Callable
from typing import Protocol, runtime_checkable

from src.data.models import Candle, CandleRange, Instrument, Tick



@runtime_checkable
class BrokerClient(Protocol):
    """
    Structural interface that all broker implementations must satisfy.

    Methods return immutable Pydantic models and never mutate arguments.
    """

    async def authenticate(self) -> None:
        """Authenticate with the broker. Raises BrokerAuthError on failure."""
        ...

    async def get_instruments(self, exchange: str = "NSE") -> list[Instrument]:
        """Fetch the full instrument list for an exchange."""
        ...

    async def fetch_historical(self, request: CandleRange) -> list[Candle]:
        """
        Fetch historical OHLCV candles for a symbol and timeframe.

        Returns candles sorted by timestamp ascending.
        Respects broker rate limits internally.
        """
        ...

    async def subscribe_ticks(
        self,
        instrument_tokens: list[int],
        on_tick: Callable[[Tick], None],
    ) -> None:
        """
        Subscribe to real-time tick stream for the given instrument tokens.

        Calls on_tick for each incoming tick. Handles reconnection internally.
        """
        ...

    def stream_ticks(
        self,
        instrument_tokens: list[int],
    ) -> AsyncIterator[Tick]:
        """
        Async iterator over live ticks for the given instrument tokens.

        Yields one Tick per trade.  The caller is responsible for reconnection
        (TickStreamer handles this with exponential backoff).
        """
        ...

    async def unsubscribe(self, instrument_tokens: list[int]) -> None:
        """Unsubscribe from tick stream for the given tokens."""
        ...

    async def close(self) -> None:
        """Close all connections gracefully."""
        ...


class BrokerError(Exception):
    """Base class for broker-related errors."""


class BrokerAuthError(BrokerError):
    """Raised when broker authentication fails."""


class BrokerRateLimitError(BrokerError):
    """Raised when broker rate limit is hit (after retries exhausted)."""


class BrokerDataError(BrokerError):
    """Raised when broker returns unexpected or malformed data."""
