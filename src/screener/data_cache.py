"""Bulk daily OHLCV download from Yahoo Finance with a local parquet cache.

Builds a panel of daily candles for an entire universe (e.g. Nifty 500)
so the screener can rank stocks point-in-time without re-downloading.

Cache layout: data/cache/daily/{SYMBOL}.parquet, one file per symbol.
"""

from __future__ import annotations

import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache" / "daily"

# Re-download a symbol if its cache is older than this many days
CACHE_STALE_DAYS = 1

BATCH_SIZE = 50
BATCH_PAUSE_SEC = 1.0

REQUIRED_COLS = ["open", "high", "low", "close", "volume"]


def _cache_path(symbol: str) -> Path:
    return CACHE_DIR / f"{symbol.replace('&', '_AND_')}.parquet"


def _is_fresh(path: Path, as_of: date) -> bool:
    """Cache is fresh if it exists and covers data up to a recent trading day."""
    if not path.exists():
        return False
    try:
        df = pd.read_parquet(path, columns=["close"])
    except Exception:
        return False
    if df.empty:
        return False
    last = df.index.max().date()
    return (as_of - last) <= timedelta(days=CACHE_STALE_DAYS + 3)  # +3 covers weekends/holidays


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten yfinance output to lowercase OHLCV columns with a date index."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)
    cols = [c for c in REQUIRED_COLS if c in df.columns]
    out = df[cols].dropna(subset=["close"])
    out.index = pd.to_datetime(out.index).tz_localize(None)
    out.index.name = "date"
    return out


def _download_batch(symbols: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    """Download a batch of NSE symbols; returns symbol -> normalized frame."""
    tickers = [f"{s}.NS" for s in symbols]
    raw = yf.download(
        tickers, start=start, end=end, interval="1d",
        group_by="ticker", auto_adjust=True, progress=False, threads=True,
    )
    result: dict[str, pd.DataFrame] = {}
    if raw is None or raw.empty:
        return result
    for sym in symbols:
        ticker = f"{sym}.NS"
        try:
            sub = raw[ticker] if isinstance(raw.columns, pd.MultiIndex) else raw
        except KeyError:
            continue
        frame = _normalize(sub)
        if not frame.empty:
            result[sym] = frame
    return result


def load_universe_daily(
    symbols: list[str],
    start: str = "2021-01-01",
    end: str | None = None,
    refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Load daily OHLCV for all symbols, downloading only stale/missing ones.

    Returns dict of symbol -> DataFrame(open, high, low, close, volume),
    silently dropping symbols Yahoo has no data for (delisted/renamed).
    """
    if not symbols:
        raise ValueError("symbols list is empty")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    today = date.today()
    end = end or (today + timedelta(days=1)).isoformat()

    panel: dict[str, pd.DataFrame] = {}
    missing: list[str] = []
    for sym in symbols:
        path = _cache_path(sym)
        if not refresh and _is_fresh(path, today):
            panel[sym] = pd.read_parquet(path)
        else:
            missing.append(sym)

    failed: list[str] = []
    for i in range(0, len(missing), BATCH_SIZE):
        batch = missing[i : i + BATCH_SIZE]
        fetched = _download_batch(batch, start, end)
        for sym in batch:
            frame = fetched.get(sym)
            if frame is None or frame.empty:
                failed.append(sym)
                continue
            frame.to_parquet(_cache_path(sym))
            panel[sym] = frame
        if i + BATCH_SIZE < len(missing):
            time.sleep(BATCH_PAUSE_SEC)

    if failed:
        print(f"[data_cache] no data for {len(failed)} symbols: {', '.join(failed[:15])}"
              + (" ..." if len(failed) > 15 else ""))
    return panel


def build_field_panel(panel: dict[str, pd.DataFrame], field: str) -> pd.DataFrame:
    """Pivot per-symbol frames into one wide DataFrame: index=date, columns=symbol."""
    if field not in REQUIRED_COLS:
        raise ValueError(f"unknown field {field!r}, expected one of {REQUIRED_COLS}")
    series = {sym: df[field] for sym, df in panel.items() if field in df.columns}
    wide = pd.DataFrame(series).sort_index()
    return wide
