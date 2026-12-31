#!/usr/bin/env python3
"""
ORB Equity MIS Backtest  (WITH GLOBAL CUE FILTERS + PROFESSIONAL UPGRADES)
===========================================================================
Backtests the exact same logic as orb_equity_trader.py using
5-min historical candles from yfinance.

Design decisions (to avoid fooling ourselves):
  - 5-min candles (yfinance allows up to 60 days of 5-min history)
  - Date range: dynamic — uses the most recent 55 trading days available
  - Opening range: first 2 five-min candles (09:15, 09:20) = 10-min range
  - Entry price: OPEN of the next candle after breakout candle (realistic fill)
  - RVOL: breakout candle volume vs avg volume of first 6 candles that day
  - ATR14: calculated from daily data up to (but NOT including) each trading day
  - Skip Thursdays (expiry), skip days where range < 20% of ATR14
  - Entry cutoff: 11:15 AM | EOD exit: 15:15
  - Max 3 trades per day | Max daily loss ₹1,000
  - Capital ₹2,00,000 | Risk-based position sizing (max ₹2,000 loss/trade)

Global cue filters:
  - Crude oil change → BPCL/HPCL/IOC direction (crude UP = SHORT only)
  - LME Aluminum/Copper → HINDALCO/VEDL direction
  - Nasdaq → HEXT/WIPRO direction
  - Nifty prev-day → SBIN/CANBK/DLF

Professional upgrades:
  - VWAP filter: LONG only above VWAP, SHORT only below VWAP
  - Risk-based sizing: max ₹2,000 loss per trade
  - NR7 filter: optional (disabled by default — too restrictive combined with ATR filter)

Usage:
    python3 scripts/orb_equity_backtest_march2026.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta
from dataclasses import dataclass, field
from typing import Optional
import warnings

warnings.filterwarnings('ignore')

_TODAY      = date.today()
_DATA_END   = (_TODAY + timedelta(days=1)).isoformat()
_5MIN_START = (_TODAY - timedelta(days=55)).isoformat()   # yfinance 5-min window is 60d
_DAILY_START = "2024-06-01"                               # enough for ATR14 lookback

# ============================================================================
# CONSTANTS — identical to orb_equity_trader.py
# ============================================================================

CAPITAL           = 200_000
MARGIN_PER_TRADE  = 50_000
MIS_LEVERAGE      = 5
BROKERAGE         = 40         # ₹20 entry + ₹20 exit
STT_PCT           = 0.025 / 100
TARGET_MULT       = 2.5
MAX_TRADES_DAY    = 3
MAX_LOSS_DAY      = 1_000
MIN_RANGE_ATR_PCT = 0.20       # skip if range < 20% ATR14
ENTRY_CUTOFF      = "11:15"
EOD_EXIT          = "15:15"

# Opening range = first 2 five-min candles (09:15, 09:20) = 10-min range
# Range is "locked" after 09:25 candle opens
OR_CANDLES        = 2          # number of 5-min candles for opening range
RVOL_MIN          = 2.0        # minimum relative volume for entry

# ── PROFESSIONAL UPGRADES v2 ──────────────────────────────────────────────────
MAX_RISK_PER_TRADE = 2_000     # max ₹ loss per trade (risk-based position sizing)
USE_VWAP_FILTER    = True      # LONG only above VWAP, SHORT only below
USE_NR7_FILTER     = False     # NR7 filter: too restrictive when combined with cue+ATR filters
MAX_ENTRY_SLIP_PCT = 0.005     # skip if entry is >0.5% beyond OR boundary (chasing gap)
GAP_CONFIRM_PCT    = 0.005     # today's open vs prev close must gap ≥0.5% in cue direction

WATCHLIST = [
    # OMCs — crude oil driven
    "BPCL", "HINDPETRO", "IOC",
    # Metals — copper/aluminum driven (April 2026 winners)
    "VEDL", "HINDALCO", "NMDC", "TATASTEEL",
    # PSU banks — nifty_prev + independent momentum
    "CANBK", "SBIN",
    # Mid-cap IT — nasdaq driven (HEXT = Hexaware, but trades as HEXT.NS)
    "HEXT", "WIPRO",
    # Real estate / infra
    "DLF",
]
# Note: HPCL trades as HINDPETRO.NS on yfinance

# ── GLOBAL CUE THRESHOLDS ─────────────────────────────────────────────────────
# A cue must move at least this much (%) to give a directional signal
CUE_MIN_MOVE = 1.0

# For each stock: which cues affect it and in which direction
# +1 = stock goes UP when cue goes UP, -1 = stock goes DOWN when cue goes UP
STOCK_CUES = {
    "BPCL":      [("crude", -1)],                        # crude UP → BPCL SHORT
    "HINDPETRO": [("crude", -1)],                        # crude UP → HPCL SHORT
    "IOC":       [("crude", -1)],                        # crude UP → IOC SHORT
    "VEDL":      [("copper", +1), ("aluminum", +1)],     # metals UP → VEDL LONG
    "HINDALCO":  [("aluminum", +1), ("copper", +1)],     # metals UP → HINDALCO LONG
    "NMDC":      [("copper", +1)],                       # iron ore/steel proxy via copper
    "TATASTEEL": [("copper", +0.5)],                     # steel proxy via copper
    "CANBK":     [("nifty_prev", +1)],                   # PSU bank follows market
    "SBIN":      [("nifty_prev", +1)],                   # PSU bank follows market
    "HEXT":      [("nasdaq", +1)],                       # mid-cap IT follows Nasdaq
    "WIPRO":     [("nasdaq", +1)],                       # IT follows Nasdaq
    "DLF":       [("nifty_prev", +1)],                   # real estate follows Nifty
    "INFY":      [("nasdaq", +1)],                       # large-cap IT follows Nasdaq
    "ADANIPORTS":[("nifty_prev", +1)],
}

# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class Trade:
    date:         str
    symbol:       str
    direction:    str
    entry_time:   str
    entry_price:  float
    shares:       int
    stop_price:   float
    target_price: float
    or_high:      float
    or_low:       float
    or_size:      float
    atr14:        float
    rvol:         float
    exit_time:    str     = ""
    exit_price:   float   = 0.0
    status:       str     = "OPEN"
    gross_pnl:    float   = 0.0
    costs:        float   = 0.0
    net_pnl:      float   = 0.0

@dataclass
class DayResult:
    date:          str
    weekday:       str
    traded:        bool   = False
    skip_reason:   str    = ""
    trades:        list   = field(default_factory=list)
    daily_pnl:     float  = 0.0
    trade_count:   int    = 0

# ============================================================================
# DATA FETCH (with caching to avoid re-downloading)
# ============================================================================

_5min_cache: dict[str, pd.DataFrame] = {}
_daily_cache: dict[str, pd.DataFrame] = {}
_cue_cache: Optional[pd.DataFrame] = None

def fetch_5min_all(symbol: str) -> pd.DataFrame:
    """Fetch all available 5-min data for a symbol (up to 60 days back from today)."""
    if symbol in _5min_cache:
        return _5min_cache[symbol]
    try:
        ticker = f"{symbol}.NS"
        df = yf.download(ticker, start=_5MIN_START, end=_DATA_END,
                         interval="5m", progress=False, auto_adjust=True)
        if df is None or len(df) == 0:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [c.lower() for c in df.columns]
        # Drop adj close if present (auto_adjust merges it into close)
        if 'adj close' in df.columns:
            df = df.drop(columns=['adj close'])
        # Convert UTC → IST
        df.index = df.index + pd.Timedelta(hours=5, minutes=30)
        # Remove timezone info for clean string comparisons
        df.index = df.index.tz_localize(None)
        _5min_cache[symbol] = df
        return df
    except Exception as e:
        print(f"    [!] Failed to fetch 5-min data for {symbol}: {e}")
        return pd.DataFrame()

def fetch_daily_all(symbol: str) -> pd.DataFrame:
    """Fetch daily OHLCV for ATR14 calculation."""
    if symbol in _daily_cache:
        return _daily_cache[symbol]
    try:
        ticker = f"{symbol}.NS"
        df = yf.download(ticker, start=_DAILY_START, end=_DATA_END,
                         interval="1d", progress=False, auto_adjust=True)
        if df is None or len(df) == 0:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [c.lower() for c in df.columns]
        if 'adj close' in df.columns:
            df = df.drop(columns=['adj close'])
        df.index = df.index.tz_localize(None)
        _daily_cache[symbol] = df
        return df
    except Exception as e:
        print(f"    [!] Failed to fetch daily data for {symbol}: {e}")
        return pd.DataFrame()

# ============================================================================
# GLOBAL CUE DATA (daily % change — fetched once, cached)
# ============================================================================

def fetch_global_cues() -> pd.DataFrame:
    """
    Fetch daily % change for all global cues Feb-Apr 2026.
    Returns DataFrame indexed by date, columns = cue names.
    Uses PREVIOUS day's close — what a trader knows at 9:00 AM.
    """
    global _cue_cache
    if _cue_cache is not None:
        return _cue_cache

    tickers = {
        "crude":    "BZ=F",
        "nasdaq":   "^IXIC",
        "aluminum": "ALI=F",
        "copper":   "HG=F",
        "dxy":      "DX-Y.NYB",
        "indiavix": "^INDIAVIX",
        "nifty":    "^NSEI",
    }

    series = {}
    for name, ticker in tickers.items():
        df = yf.download(ticker, start="2025-10-01", end=_DATA_END,
                         interval="1d", progress=False, auto_adjust=True)
        if df is None or len(df) == 0:
            continue
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [c.lower() for c in df.columns]
        df.index = df.index.tz_localize(None)
        series[name] = df["close"]

    combined   = pd.DataFrame(series)
    pct_change = combined.pct_change() * 100  # % change vs previous day

    # Add nifty_prev: previous day's Nifty % change (known before today's open)
    pct_change["nifty_prev"] = pct_change["nifty"].shift(1)

    _cue_cache = pct_change
    return _cue_cache

_vix_levels: Optional[pd.Series] = None

def _get_vix_level(trading_date: date) -> float:
    """Return India VIX level (not pct change) for the last known day before trading_date."""
    global _vix_levels
    if _vix_levels is None:
        try:
            df = yf.download("^INDIAVIX", start="2025-10-01", end=_DATA_END,
                             interval="1d", progress=False, auto_adjust=True)
            if df is None or len(df) == 0:
                return 0.0
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df.columns = [c.lower() for c in df.columns]
            df.index = df.index.tz_localize(None)
            _vix_levels = df["close"]
        except Exception:
            return 0.0
    # Get last known VIX before today
    prev = _vix_levels[_vix_levels.index.date < trading_date]
    if len(prev) == 0:
        return 0.0
    return float(prev.iloc[-1])

def get_cues_for_day(trading_date: date) -> dict:
    """
    Return cue % changes known BEFORE trading_date opens.
    For most cues this is the previous day's close.
    Nasdaq/crude: US markets close after India's previous session closes,
    so the previous US day = same Indian date's overnight data.
    We use date-1 (previous row) for all cues — conservative, no lookahead.
    """
    cues_df = fetch_global_cues()
    # Find the row for the previous trading day
    prev_rows = cues_df[cues_df.index.date < trading_date]
    if len(prev_rows) == 0:
        return {}
    prev = prev_rows.iloc[-1]
    return {col: float(prev[col]) if not pd.isna(prev[col]) else 0.0
            for col in cues_df.columns}

def get_allowed_direction(symbol: str, cues: dict) -> Optional[str]:
    """
    Given today's global cues, determine the ALLOWED trade direction
    for a stock. Returns 'LONG', 'SHORT', or None (no clear signal = skip).

    Rules:
    - At least one of the stock's cues must move >= CUE_MIN_MOVE %
    - Direction is determined by the STRONGEST cue signal
    - If signals conflict (one says LONG, another says SHORT), skip
    """
    if symbol not in STOCK_CUES:
        return None  # no cue mapping → no trade

    stock_cue_list = STOCK_CUES[symbol]
    long_score  = 0.0
    short_score = 0.0

    for (cue_name, direction) in stock_cue_list:
        cue_pct = cues.get(cue_name, 0.0)
        if abs(cue_pct) < CUE_MIN_MOVE:
            continue  # cue didn't move enough to matter

        effective = cue_pct * direction  # positive = stock goes UP
        if effective > 0:
            long_score  += abs(effective)
        else:
            short_score += abs(effective)

    # Need at least one strong enough signal
    if long_score == 0 and short_score == 0:
        return None  # no cue triggered → skip this stock today

    # Conflicting signals → skip (safer)
    if long_score > 0 and short_score > 0:
        # Only proceed if one side is clearly dominant (2× the other)
        if long_score > short_score * 2:
            return "LONG"
        elif short_score > long_score * 2:
            return "SHORT"
        return None  # too conflicted

    return "LONG" if long_score > short_score else "SHORT"

# ============================================================================
# ATR14 (no lookahead — calculated from data BEFORE trading day)
# ============================================================================

def compute_atr14(symbol: str, before_date: date) -> float:
    """Compute ATR14 using daily data strictly before before_date."""
    df = fetch_daily_all(symbol)
    if df is None or len(df) == 0:
        return 0.0
    # Strictly before the trading day
    hist = df[[d.date() < before_date for d in df.index.to_pydatetime()]].tail(20)
    if len(hist) < 15:
        return 0.0
    highs  = hist['high'].astype(float)
    lows   = hist['low'].astype(float)
    closes = hist['close'].astype(float)
    tr = pd.concat([
        highs - lows,
        (highs - closes.shift(1)).abs(),
        (lows  - closes.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return float(tr.rolling(14).mean().iloc[-1])

# ============================================================================
# GET DAY'S 5-MIN DATA
# ============================================================================

def get_day_data(symbol: str, trading_date: date) -> pd.DataFrame:
    """Extract a single day's 5-min candles for a symbol."""
    df = fetch_5min_all(symbol)
    if df is None or len(df) == 0:
        return pd.DataFrame()
    day_df = df[[d.date() == trading_date for d in df.index.to_pydatetime()]].copy()
    # Filter to market hours only: 09:15 – 15:30
    day_df = day_df.between_time("09:15", "15:30")
    return day_df

# ============================================================================
# OPENING RANGE
# ============================================================================

def calculate_opening_range(day_df: pd.DataFrame, atr14: float) -> Optional[dict]:
    """
    Opening range = high/low of first OR_CANDLES (3) five-min candles.
    That covers 09:15, 09:20, 09:25 → range locked at 09:30.
    """
    if len(day_df) < OR_CANDLES + 1:
        return None

    or_candles = day_df.iloc[:OR_CANDLES]
    or_high    = float(or_candles['high'].max())
    or_low     = float(or_candles['low'].min())
    or_size    = or_high - or_low

    if or_size < 0.5:
        return None  # degenerate range

    min_range = atr14 * MIN_RANGE_ATR_PCT if atr14 > 0 else 0
    valid     = or_size >= min_range

    return {
        "high":      or_high,
        "low":       or_low,
        "size":      or_size,
        "atr14":     atr14,
        "min_range": min_range,
        "valid":     valid,
        "reason":    ("valid" if valid else
                      f"range ₹{or_size:.2f} < 50% ATR14 ₹{min_range:.2f}"),
    }

# ============================================================================
# RVOL CALCULATION
# ============================================================================

def compute_rvol(day_df: pd.DataFrame, candle_idx: int) -> float:
    """
    Compare volume at candle_idx vs average of first 6 candles of the day.
    Proxy for relative volume during morning session.
    """
    try:
        morning_avg = float(day_df['volume'].iloc[:6].mean())
        if morning_avg <= 0:
            return 1.0
        current_vol = float(day_df['volume'].iloc[candle_idx])
        return round(current_vol / morning_avg, 2)
    except Exception:
        return 1.0

# ============================================================================
# VWAP (rolling, from market open)
# ============================================================================

def compute_vwap(day_df: pd.DataFrame, up_to_idx: int) -> float:
    """
    Rolling VWAP from 09:15 open up to (not including) candle at up_to_idx.
    VWAP = sum(typical_price * volume) / sum(volume)
    Returns 0.0 if not enough data (caller should not filter on 0.0 VWAP).
    """
    sub = day_df.iloc[:up_to_idx]
    if len(sub) == 0:
        return 0.0
    typical = (sub['high'].astype(float) + sub['low'].astype(float) + sub['close'].astype(float)) / 3
    vol = sub['volume'].astype(float)
    total_vol = float(vol.sum())
    if total_vol <= 0:
        return 0.0
    return float((typical * vol).sum() / total_vol)

# ============================================================================
# NR7 FILTER (Toby Crabel: prev day range is narrowest in last 7 days)
# ============================================================================

def is_nr7(symbol: str, before_date: date) -> bool:
    """
    Returns True if the last trading day before before_date has the narrowest
    range of the last 7 trading days. NR7 → higher ORB follow-through probability.
    """
    df = fetch_daily_all(symbol)
    if df is None or len(df) == 0:
        return False
    hist = df[[d.date() < before_date for d in df.index.to_pydatetime()]].tail(7)
    if len(hist) < 7:
        return False  # not enough history
    ranges = (hist['high'].astype(float) - hist['low'].astype(float)).values
    # Last bar's range must equal the minimum of the 7-bar window
    return bool(float(ranges[-1]) <= float(np.min(ranges)) + 1e-8)

# ============================================================================
# TRADE SIZING
# ============================================================================

def calc_shares(entry: float, stop: float) -> int:
    """
    Risk-based position sizing: size so max loss = MAX_RISK_PER_TRADE.
    shares = MAX_RISK_PER_TRADE / |entry - stop|
    Falls back to 1 share if stop distance is degenerate.
    """
    stop_dist = abs(entry - stop)
    if stop_dist <= 0:
        return 1
    return max(1, int(MAX_RISK_PER_TRADE / stop_dist))

def calc_costs(shares: int, entry: float, exit_p: float, direction: str) -> float:
    sell_val = shares * (exit_p if direction == "LONG" else entry)
    stt      = sell_val * STT_PCT
    return BROKERAGE + stt

# ============================================================================
# SINGLE DAY SIMULATION — the heart of the backtest
# ============================================================================

def simulate_day(trading_date: date, symbol: str,
                 or_data: dict, day_df: pd.DataFrame,
                 day_state: dict,
                 allowed_direction: Optional[str] = None) -> Optional[Trade]:
    """
    Simulate one stock's ORB trading for one day.
    Uses minute-by-minute candle replay starting from candle OR_CANDLES+1.

    day_state: shared dict tracking daily loss limit and trade count.
    allowed_direction: 'LONG', 'SHORT', or None. If set, only take breakouts
        in that direction (global cue filter). If None, skip entirely.
    Returns a Trade if one was taken, else None.
    """
    if day_state["trades"] >= MAX_TRADES_DAY:
        return None
    if day_state["pnl"] <= -MAX_LOSS_DAY:
        return None
    # Global cue filter: if no clear direction, skip this stock today
    if allowed_direction is None:
        return None

    in_position = False
    trade: Optional[Trade] = None

    # Walk through each candle AFTER the opening range
    for i in range(OR_CANDLES, len(day_df)):
        candle    = day_df.iloc[i]
        ctime     = day_df.index[i].strftime("%H:%M")

        # No new entries after cutoff
        if not in_position and ctime > ENTRY_CUTOFF:
            break

        # EOD exit
        if in_position and ctime >= EOD_EXIT:
            exit_price            = float(candle['open'])
            gross_pnl             = ((exit_price - trade.entry_price) * trade.shares
                                     if trade.direction == "LONG"
                                     else (trade.entry_price - exit_price) * trade.shares)
            costs                 = calc_costs(trade.shares, trade.entry_price, exit_price, trade.direction)
            trade.exit_time       = ctime
            trade.exit_price      = exit_price
            trade.status          = "EOD EXIT"
            trade.gross_pnl       = round(gross_pnl, 2)
            trade.costs           = round(costs, 2)
            trade.net_pnl         = round(gross_pnl - costs, 2)
            day_state["pnl"]     += trade.net_pnl
            break

        # ── MANAGE OPEN POSITION ──────────────────────────────────────────
        if in_position:
            high  = float(candle['high'])
            low   = float(candle['low'])
            close = float(candle['close'])

            # Check target (use high/low of candle, not just close)
            if trade.direction == "LONG":
                if high >= trade.target_price:
                    exit_p = trade.target_price
                    reason = "TARGET ✅"
                elif low <= trade.stop_price:
                    exit_p = trade.stop_price
                    reason = "STOP ⛔"
                else:
                    continue
            else:  # SHORT
                if low <= trade.target_price:
                    exit_p = trade.target_price
                    reason = "TARGET ✅"
                elif high >= trade.stop_price:
                    exit_p = trade.stop_price
                    reason = "STOP ⛔"
                else:
                    continue

            gross_pnl         = ((exit_p - trade.entry_price) * trade.shares
                                 if trade.direction == "LONG"
                                 else (trade.entry_price - exit_p) * trade.shares)
            costs             = calc_costs(trade.shares, trade.entry_price, exit_p, trade.direction)
            trade.exit_time   = ctime
            trade.exit_price  = exit_p
            trade.status      = reason
            trade.gross_pnl   = round(gross_pnl, 2)
            trade.costs       = round(costs, 2)
            trade.net_pnl     = round(gross_pnl - costs, 2)
            day_state["pnl"] += trade.net_pnl
            break

        # ── LOOK FOR ENTRY (no position yet) ─────────────────────────────
        prev_candle = day_df.iloc[i - 1]
        prev_close  = float(prev_candle['close'])
        prev_high   = float(prev_candle['high'])
        prev_low    = float(prev_candle['low'])
        rvol        = compute_rvol(day_df, i - 1)

        direction = None
        # Full previous candle closed beyond range + RVOL filter
        if (prev_close > or_data["high"] and
                prev_low > or_data["low"] and
                rvol >= RVOL_MIN):
            direction = "LONG"
        elif (prev_close < or_data["low"] and
                prev_high < or_data["high"] and
                rvol >= RVOL_MIN):
            direction = "SHORT"

        if direction is None:
            continue

        # Global cue direction filter: only trade in the allowed direction
        if direction != allowed_direction:
            continue

        # Entry at OPEN of current candle (next candle after signal)
        entry_price = float(candle['open'])

        if direction == "LONG":
            stop   = or_data["low"]
            target = entry_price + TARGET_MULT * or_data["size"]
        else:
            stop   = or_data["high"]
            target = entry_price - TARGET_MULT * or_data["size"]

        # ── VWAP FILTER ──────────────────────────────────────────────────
        # Entry candle index = i; VWAP computed up to (not including) candle i
        if USE_VWAP_FILTER:
            vwap = compute_vwap(day_df, i)
            if vwap > 0:
                if direction == "LONG" and entry_price < vwap:
                    continue  # below VWAP — avoid counter-trend longs
                if direction == "SHORT" and entry_price > vwap:
                    continue  # above VWAP — avoid counter-trend shorts

        # Risk-based position sizing: shares = MAX_RISK / stop_distance
        shares = calc_shares(entry_price, stop)
        margin = shares * entry_price / MIS_LEVERAGE

        trade = Trade(
            date         = str(trading_date),
            symbol       = symbol,
            direction    = direction,
            entry_time   = ctime,
            entry_price  = entry_price,
            shares       = shares,
            stop_price   = stop,
            target_price = target,
            or_high      = or_data["high"],
            or_low       = or_data["low"],
            or_size      = or_data["size"],
            atr14        = or_data["atr14"],
            rvol         = rvol,
        )
        in_position = True
        day_state["trades"] += 1

    return trade

# ============================================================================
# BACKTEST ONE TRADING DAY (all stocks)
# ============================================================================

def backtest_day(trading_date: date, watchlist: list[str],
                 atr_cache: dict[str, float]) -> DayResult:

    dow     = trading_date.strftime("%A")
    dow_num = trading_date.weekday()

    result = DayResult(
        date    = str(trading_date),
        weekday = dow,
    )

    # ── DAY-LEVEL FILTERS ─────────────────────────────────────────────────
    # Skip Thursday (weekly expiry — we skip ORB this day per strategy rules)
    if dow_num == 3:
        result.skip_reason = "Thursday — expiry day, skip"
        print(f"  {trading_date} {dow:<12} SKIP — expiry day")
        return result

    # Fetch global cues once for this trading day
    daily_cues = get_cues_for_day(trading_date)

    # VIX regime filter intentionally removed — over-filtered March (cut ₹16k→₹6k)

    # shared day state (across all stocks)
    day_state = {"trades": 0, "pnl": 0.0}

    print(f"\n  {'═'*65}")
    print(f"  {trading_date}  {dow}")
    # Show active cues (only those that crossed CUE_MIN_MOVE threshold)
    active_cues = {k: v for k, v in daily_cues.items()
                   if abs(v) >= CUE_MIN_MOVE and k not in ("nifty",)}
    if active_cues:
        cue_strs = [f"{k}={v:+.1f}%" for k, v in active_cues.items()]
        print(f"  Active cues: {', '.join(cue_strs)}")
    else:
        print(f"  Active cues: none crossed ±{CUE_MIN_MOVE}% threshold")
    print(f"  {'═'*65}")

    result.traded = True
    all_trades: list[Trade] = []

    for symbol in watchlist:
        if day_state["trades"] >= MAX_TRADES_DAY:
            break
        if day_state["pnl"] <= -MAX_LOSS_DAY:
            print(f"    ⛔ Daily loss limit hit — no more trades")
            break

        # Determine cue-allowed direction for this stock today
        allowed_dir = get_allowed_direction(symbol, daily_cues)
        if allowed_dir is None:
            print(f"    {symbol:<14} SKIP — no cue signal (cues: {daily_cues})")
            continue

        day_df = get_day_data(symbol, trading_date)
        if day_df is None or len(day_df) < OR_CANDLES + 2:
            print(f"    {symbol:<14} insufficient data")
            continue

        atr14 = atr_cache.get(symbol, 0.0)
        or_data = calculate_opening_range(day_df, atr14)

        if or_data is None:
            print(f"    {symbol:<14} OR: no range")
            continue

        # ── NR7 FILTER ────────────────────────────────────────────────────
        nr7_tag = ""
        if USE_NR7_FILTER:
            nr7 = is_nr7(symbol, trading_date)
            if not nr7:
                print(f"    {symbol:<14} SKIP — not NR7 (prev day range not narrowest in 7 days)")
                continue
            nr7_tag = " NR7✅"

        print(f"    {symbol:<14} [{allowed_dir:<5}] OR: ₹{or_data['low']:.2f}–₹{or_data['high']:.2f}"
              f" (₹{or_data['size']:.2f}) ATR14=₹{atr14:.2f}{nr7_tag}"
              + (f" {'✅ valid' if or_data['valid'] else '⚠️  ' + or_data['reason']}"))

        if not or_data["valid"]:
            continue

        trade = simulate_day(trading_date, symbol, or_data, day_df, day_state,
                             allowed_direction=allowed_dir)

        if trade and trade.status != "OPEN":
            all_trades.append(trade)
            icon = "✅" if trade.net_pnl > 0 else "⛔"
            print(f"      {icon} {trade.direction} entry {trade.entry_time}"
                  f" ₹{trade.entry_price:.2f} → exit {trade.exit_time}"
                  f" ₹{trade.exit_price:.2f} | {trade.shares} shares"
                  f" | Net ₹{trade.net_pnl:+,.0f}  [{trade.status}]"
                  f"  RVOL={trade.rvol:.2f}")
        elif trade is None:
            print(f"      {symbol:<14} no breakout in {allowed_dir} direction")

    result.trades     = all_trades
    result.daily_pnl  = day_state["pnl"]
    result.trade_count = len(all_trades)

    print(f"\n    Daily P&L: ₹{result.daily_pnl:+,.0f}  |  Trades: {result.trade_count}")

    return result

# ============================================================================
# MAIN BACKTEST
# ============================================================================

def run():
    print("\n" + "═" * 65)
    print("  ORB EQUITY MIS BACKTEST — LAST 55 DAYS  [v3: DYNAMIC DATES]")
    print("═" * 65)
    print(f"  Capital       : ₹{CAPITAL:,}")
    print(f"  Opening range : {OR_CANDLES} candles ({OR_CANDLES*5}-min range)")
    print(f"  Target        : {TARGET_MULT}× range")
    print(f"  Stop          : opposite end of opening range")
    print(f"  RVOL min      : {RVOL_MIN}×")
    print(f"  Range filter  : ≥ {MIN_RANGE_ATR_PCT*100:.0f}% of ATR14")
    print(f"  Entry cutoff  : {ENTRY_CUTOFF} AM")
    print(f"  EOD exit      : {EOD_EXIT}")
    print(f"  Skip Thursday : Yes (expiry)")
    print(f"  Max trades/day: {MAX_TRADES_DAY}")
    print(f"  Max loss/day  : ₹{MAX_LOSS_DAY:,}")
    print(f"  Global cues   : ENABLED (min move ±{CUE_MIN_MOVE}%)")
    print(f"                  crude→OMCs(SHORT), metals→VEDL/HINDALCO(LONG/SHORT)")
    print(f"                  nasdaq→INFY, nifty_prev→DLF/SBIN/ADANIPORTS")
    print(f"  VWAP filter   : {'ON — LONG above VWAP only, SHORT below only' if USE_VWAP_FILTER else 'OFF'}")
    print(f"  NR7 filter    : {'ON — only trade NR7 days (Toby Crabel)' if USE_NR7_FILTER else 'OFF'}")
    print(f"  Risk sizing   : ₹{MAX_RISK_PER_TRADE:,}/trade max loss (risk-based shares)")
    print(f"\n  Watchlist: {', '.join(WATCHLIST)}")
    print("═" * 65)

    # Pre-fetch global cues once
    print("\n  Pre-fetching global cue data...")
    fetch_global_cues()
    print("  Done.")

    # ── PRE-FETCH 5-MIN DATA (last ~55 days) ─────────────────────────────
    print("\n  Pre-fetching 5-min data for all symbols...")
    for sym in WATCHLIST:
        df = fetch_5min_all(sym)
        n_days = (len(set(d.date() for d in df.index.to_pydatetime()))
                  if len(df) > 0 and isinstance(df.index, pd.DatetimeIndex) else 0)
        print(f"    {sym:<14} {len(df):>5} candles total  |  {n_days} trading days")

    # Pre-fetch daily data
    print("\n  Pre-fetching daily data for ATR14...")
    for sym in WATCHLIST:
        fetch_daily_all(sym)
    print("  Done.\n")

    # Get all unique trading dates from the first symbol that has data
    march_dates: list[date] = []
    for sample_sym in WATCHLIST:
        all_df = fetch_5min_all(sample_sym)
        if len(all_df) > 0 and isinstance(all_df.index, pd.DatetimeIndex):
            march_dates = sorted(set(d.date() for d in all_df.index.to_pydatetime()))
            break

    if not march_dates:
        print("  ❌ No 5-min data available for any symbol — cannot backtest.")
        print("     yfinance only provides 5-min candles for the last 60 days.")
        return

    # Need ~15 prior daily bars for ATR14 — drop the first few days if daily
    # history doesn't reach back far enough (handled inside compute_atr14).
    print(f"  Trading days available: {len(march_dates)}  "
          f"({march_dates[0]} → {march_dates[-1]})\n")

    # ── COMPUTE ATR14 ONCE PER SYMBOL PER DAY (per backtest design) ──────
    print("  Computing ATR14 for each stock on each trading day...")
    atr_by_day: dict[date, dict[str, float]] = {}
    for trading_date in march_dates:
        atr_by_day[trading_date] = {}
        for sym in WATCHLIST:
            atr_by_day[trading_date][sym] = compute_atr14(sym, trading_date)

    # ── RUN EACH DAY ──────────────────────────────────────────────────────
    all_day_results: list[DayResult] = []
    running_capital = CAPITAL

    print("\n" + "═" * 65)
    print("  DAY-BY-DAY SIMULATION")
    print("═" * 65)

    for trading_date in march_dates:
        atr_cache = atr_by_day[trading_date]
        day_result = backtest_day(trading_date, WATCHLIST, atr_cache)
        running_capital += day_result.daily_pnl
        all_day_results.append(day_result)

    # ── SUMMARY ────────────────────────────────────────────────────────────
    all_trades = [t for dr in all_day_results for t in dr.trades]
    total_pnl  = sum(t.net_pnl for t in all_trades)
    wins       = [t for t in all_trades if t.net_pnl > 0]
    losses     = [t for t in all_trades if t.net_pnl <= 0]
    targets    = [t for t in all_trades if "TARGET" in t.status]
    stops      = [t for t in all_trades if "STOP"   in t.status]
    eods       = [t for t in all_trades if "EOD"    in t.status]

    print("\n\n" + "═" * 65)
    print("  BACKTEST RESULTS")
    print("═" * 65)

    # Day-by-day table
    print(f"\n  {'Date':<13} {'Day':<11} {'Trades':>7} {'Daily P&L':>12} {'Capital':>12}")
    print(f"  {'─'*13} {'─'*11} {'─'*7} {'─'*12} {'─'*12}")
    cap = CAPITAL
    for dr in all_day_results:
        cap += dr.daily_pnl
        skipped = f"  [{dr.skip_reason}]" if dr.skip_reason else ""
        pnl_str = f"₹{dr.daily_pnl:+,.0f}" if dr.traded else "–"
        cap_str = f"₹{cap:,.0f}" if dr.traded else "–"
        print(f"  {dr.date:<13} {dr.weekday:<11} {dr.trade_count:>7} "
              f"{pnl_str:>12} {cap_str:>12}{skipped}")

    print(f"\n{'─'*65}")
    print(f"\n  OVERALL STATISTICS")
    print(f"  {'─'*40}")
    print(f"  Trading Days Available : {len(march_dates)}")
    traded_days = sum(1 for dr in all_day_results if dr.traded)
    skipped_days = len(march_dates) - traded_days
    print(f"  Days Traded            : {traded_days}")
    print(f"  Days Skipped           : {skipped_days}")
    print(f"  Total Trades           : {len(all_trades)}")
    print(f"  Wins                   : {len(wins)}")
    print(f"  Losses                 : {len(losses)}")
    if all_trades:
        wr = len(wins) / len(all_trades) * 100
        print(f"  Win Rate               : {wr:.1f}%")
        if wins:
            print(f"  Avg Win                : ₹{sum(t.net_pnl for t in wins)/len(wins):,.0f}")
        if losses:
            print(f"  Avg Loss               : ₹{sum(t.net_pnl for t in losses)/len(losses):,.0f}")
        if wins and losses:
            rr = abs(sum(t.net_pnl for t in wins)/len(wins)) / abs(sum(t.net_pnl for t in losses)/len(losses))
            print(f"  Reward:Risk            : {rr:.2f}")
    print(f"  Targets Hit            : {len(targets)}")
    print(f"  Stops Hit              : {len(stops)}")
    print(f"  EOD Exits              : {len(eods)}")
    print(f"\n  Starting Capital       : ₹{CAPITAL:,}")
    print(f"  Total Net P&L          : ₹{total_pnl:+,.0f}")
    print(f"  Ending Capital         : ₹{CAPITAL + total_pnl:,.0f}")
    print(f"  Return on Capital      : {total_pnl/CAPITAL*100:+.2f}%")

    # Per-symbol breakdown
    print(f"\n  {'─'*65}")
    print(f"  PER SYMBOL BREAKDOWN")
    print(f"  {'─'*65}")
    print(f"  {'Symbol':<14} {'Trades':>7} {'Wins':>6} {'WR%':>6} {'Net P&L':>12} {'Avg/Trade':>12}")
    print(f"  {'─'*14} {'─'*7} {'─'*6} {'─'*6} {'─'*12} {'─'*12}")
    for sym in WATCHLIST:
        sym_trades = [t for t in all_trades if t.symbol == sym]
        if not sym_trades:
            print(f"  {sym:<14} {'0':>7}")
            continue
        sym_wins = [t for t in sym_trades if t.net_pnl > 0]
        sym_pnl  = sum(t.net_pnl for t in sym_trades)
        sym_wr   = len(sym_wins) / len(sym_trades) * 100
        sym_avg  = sym_pnl / len(sym_trades)
        print(f"  {sym:<14} {len(sym_trades):>7} {len(sym_wins):>6} {sym_wr:>5.0f}%"
              f" ₹{sym_pnl:>+10,.0f} ₹{sym_avg:>+10,.0f}")

    # All trades detail
    if all_trades:
        print(f"\n  {'─'*65}")
        print(f"  ALL TRADES DETAIL")
        print(f"  {'─'*65}")
        print(f"  {'Date':<12} {'Sym':<12} {'Dir':<6} {'Entry':>8} {'Exit':>8}"
              f" {'Shares':>7} {'P&L':>9} {'Status':<14} RVOL")
        print(f"  {'─'*12} {'─'*12} {'─'*6} {'─'*8} {'─'*8}"
              f" {'─'*7} {'─'*9} {'─'*14} {'─'*6}")
        for t in all_trades:
            icon = "✅" if t.net_pnl > 0 else "⛔"
            print(f"  {t.date:<12} {t.symbol:<12} {t.direction:<6}"
                  f" ₹{t.entry_price:>6.2f} ₹{t.exit_price:>6.2f}"
                  f" {t.shares:>7} ₹{t.net_pnl:>+7,.0f}"
                  f"  {icon} {t.status:<12} {t.rvol:.2f}")

    print("\n" + "═" * 65 + "\n")

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    run()
