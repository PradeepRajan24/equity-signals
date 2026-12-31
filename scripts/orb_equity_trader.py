#!/usr/bin/env python3
"""
ORB Equity MIS Paper Trader + Zerodha Alert
============================================
Monitors top stocks from pre-market scan for Opening Range Breakouts.

Runs two things simultaneously:
  1. Paper trades automatically in the background (tracks P&L)
  2. Prints Zerodha MIS order alerts so you can execute manually

Rules:
  - Opening range : 9:15–9:30 AM (15-min) | 9:15–9:45 if VIX > 20
  - Entry         : Full candle close beyond range + RVOL >= 1.5
  - Stop          : Opposite end of opening range
  - Target        : Entry ± 1.5× range size
  - Entry cutoff  : 11:15 AM (no new trades after this)
  - EOD exit      : 3:15 PM (all positions closed)
  - Capital       : ₹50,000 | ₹12,500 margin per trade (5× MIS = ₹62,500 control)
  - Max trades    : 3 per day | Max daily loss : ₹1,000

Usage:
    # Run pre-market scan first, then:
    python3 scripts/orb_equity_trader.py

    # Or pass specific stocks to watch:
    python3 scripts/orb_equity_trader.py --stocks BPCL VEDL HINDALCO
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Optional
import time as time_module
import warnings

warnings.filterwarnings('ignore')

# ============================================================================
# CONSTANTS
# ============================================================================

CAPITAL          = 50_000
MARGIN_PER_TRADE = 12_500     # 25% of capital per trade
MIS_LEVERAGE     = 5          # Zerodha MIS up to 5× for most F&O stocks
BROKERAGE        = 40         # ₹20 entry + ₹20 exit (Zerodha)
STT_PCT          = 0.025 / 100  # 0.025% on sell side (MIS)
TARGET_MULT      = 1.5        # Target = 1.5× range
MAX_TRADES_DAY   = 3
MAX_LOSS_DAY     = 1_000
RANGE_END_15     = "09:30"    # 15-min range end (normal VIX)
RANGE_END_30     = "09:45"    # 30-min range end (high VIX)
ENTRY_CUTOFF     = "11:15"    # No new entries after this
EOD_EXIT         = "15:15"    # Force exit all positions
MIN_RANGE_ATR_PCT = 0.50      # Skip if range < 50% of 14-day ATR

# Default watchlist (overridden by --stocks or pre-market scan output)
DEFAULT_WATCHLIST = [
    "BPCL", "HPCL", "VEDL", "HINDALCO", "TATASTEEL",
    "DLF", "SBIN", "INFY", "IOC", "ADANIPORTS"
]

# ============================================================================
# DATA STRUCTURES
# ============================================================================

@dataclass
class OpeningRange:
    high:         float
    low:          float
    size:         float
    calculated_at: str
    atr14:        float = 0.0

@dataclass
class Position:
    symbol:        str
    direction:     str          # LONG / SHORT
    entry_time:    str
    entry_price:   float
    shares:        int
    stop_price:    float
    target_price:  float
    opening_range: OpeningRange
    margin_used:   float
    status:        str = "OPEN"
    peak_price:    float = 0.0  # for trailing
    exit_time:     Optional[str] = None
    exit_price:    Optional[float] = None
    pnl:           Optional[float] = None

@dataclass
class DayState:
    capital:          float = CAPITAL
    total_margin_used: float = 0.0
    trades_taken:     int = 0
    daily_pnl:        float = 0.0
    open_positions:   dict = field(default_factory=dict)   # symbol → Position
    closed_trades:    list = field(default_factory=list)
    ranges:           dict = field(default_factory=dict)   # symbol → OpeningRange
    range_calculated: dict = field(default_factory=dict)   # symbol → bool

# ============================================================================
# DATA FETCH
# ============================================================================

def fetch_1min_data(symbol: str, period: str = "6d") -> Optional[pd.DataFrame]:
    """Fetch 1-min OHLCV for NSE symbol."""
    try:
        ticker = f"{symbol}.NS"
        df = yf.download(ticker, period=period, interval="1m", progress=False)
        if df is None or len(df) == 0:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [c.lower() for c in df.columns]
        # Convert UTC to IST
        df.index = df.index + pd.Timedelta(hours=5, minutes=30)
        return df
    except Exception:
        return None

def fetch_daily_atr(symbol: str, period: int = 14) -> float:
    """Fetch 14-day ATR for minimum range filter."""
    try:
        ticker = f"{symbol}.NS"
        df = yf.download(ticker, period="60d", interval="1d", progress=False)
        if df is None or len(df) < period + 1:
            return 0.0
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [c.lower() for c in df.columns]
        highs  = df['high'].astype(float)
        lows   = df['low'].astype(float)
        closes = df['close'].astype(float)

        tr = pd.concat([
            highs - lows,
            (highs - closes.shift(1)).abs(),
            (lows  - closes.shift(1)).abs()
        ], axis=1).max(axis=1)
        atr = tr.rolling(period).mean().iloc[-1]
        return float(atr)
    except Exception:
        return 0.0

def get_india_vix() -> float:
    """Get current India VIX."""
    try:
        df = yf.download("^INDIAVIX", period="1d", interval="1m", progress=False)
        if df is None or len(df) == 0:
            return 15.0
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [c.lower() for c in df.columns]
        return round(float(df['close'].iloc[-1]), 2)
    except Exception:
        return 15.0

def get_current_price(df: pd.DataFrame) -> float:
    """Get latest close price from 1-min data."""
    return float(df['close'].iloc[-1])

def calculate_rvol(df: pd.DataFrame, current_time: str) -> float:
    """
    Relative volume: last fully-closed candle's volume vs the average volume
    of the same HH:MM time slot over previous trading days in the data.
    Falls back to today's running average if no prior-day slots exist.
    """
    try:
        today_str = df.index[-1].strftime("%Y-%m-%d")
        today_df  = df[df.index.strftime("%Y-%m-%d") == today_str]
        if len(today_df) < 2:
            return 1.0
        # Use the last fully closed candle (iloc[-2]), matching check_breakout
        ref_candle  = today_df.index[-2]
        current_vol = float(today_df['volume'].iloc[-2])
        slot_hhmm   = ref_candle.strftime("%H:%M")

        # Same time slot on previous days
        prev_days = df[
            (df.index.strftime("%Y-%m-%d") != today_str) &
            (df.index.strftime("%H:%M") == slot_hhmm)
        ]
        if len(prev_days) >= 2:
            avg_vol = float(prev_days['volume'].mean())
        else:
            avg_vol = float(today_df['volume'].iloc[:-1].mean())

        return round(current_vol / avg_vol, 2) if avg_vol > 0 else 1.0
    except Exception:
        return 1.0

# ============================================================================
# OPENING RANGE CALCULATION
# ============================================================================

def calculate_opening_range(df: pd.DataFrame, range_end: str, atr14: float) -> Optional[OpeningRange]:
    """Calculate opening range from 9:15 to range_end."""
    try:
        today_str = df.index[-1].strftime("%Y-%m-%d")
        range_df  = df[
            (df.index.strftime("%Y-%m-%d") == today_str) &
            (df.index.strftime("%H:%M") >= "09:15") &
            (df.index.strftime("%H:%M") <= range_end)
        ]
        if len(range_df) < 3:
            return None

        or_high = float(range_df['high'].max())
        or_low  = float(range_df['low'].min())
        or_size = or_high - or_low

        return OpeningRange(
            high          = or_high,
            low           = or_low,
            size          = or_size,
            calculated_at = range_end,
            atr14         = atr14,
        )
    except Exception:
        return None

def is_range_valid(orng: OpeningRange) -> tuple[bool, str]:
    """Check if opening range is worth trading."""
    if orng.size < 1.0:
        return False, f"Range ₹{orng.size:.2f} too small (< ₹1)"
    if orng.atr14 > 0:
        min_range = orng.atr14 * MIN_RANGE_ATR_PCT
        if orng.size < min_range:
            return False, f"Range ₹{orng.size:.2f} < 50% ATR14 ₹{min_range:.2f} → skip"
    return True, f"Range ₹{orng.size:.2f} — valid"

# ============================================================================
# TRADE LOGIC
# ============================================================================

def calculate_shares(price: float) -> int:
    """Calculate shares for ₹12,500 margin with 5× MIS leverage."""
    controlled_value = MARGIN_PER_TRADE * MIS_LEVERAGE
    shares = int(controlled_value / price)
    return max(1, shares)

def calculate_costs(shares: int, entry: float, exit_price: float, direction: str) -> float:
    """Brokerage + STT for a round-trip MIS trade."""
    sell_value = shares * (exit_price if direction == "LONG" else entry)
    stt        = sell_value * STT_PCT
    return BROKERAGE + stt

def check_breakout(symbol: str, orng: OpeningRange, df: pd.DataFrame,
                   state: DayState, now_time: str) -> Optional[str]:
    """
    Check if current candle closes beyond range.
    Returns 'LONG', 'SHORT', or None.
    """
    if symbol in state.open_positions:
        return None  # already in trade for this stock

    if state.trades_taken >= MAX_TRADES_DAY:
        return None

    if state.daily_pnl <= -MAX_LOSS_DAY:
        return None

    if now_time > ENTRY_CUTOFF:
        return None

    # Need at least the last full candle
    today_str   = df.index[-1].strftime("%Y-%m-%d")
    today_df    = df[df.index.strftime("%Y-%m-%d") == today_str]
    if len(today_df) < 2:
        return None

    # Use previous fully closed candle (not current)
    last_close  = float(today_df['close'].iloc[-2])
    last_high   = float(today_df['high'].iloc[-2])
    last_low    = float(today_df['low'].iloc[-2])

    rvol = calculate_rvol(df, now_time)

    # Full candle close beyond range + volume confirmation
    if last_close > orng.high and last_low > orng.low and rvol >= 1.5:
        return "LONG"
    if last_close < orng.low and last_high < orng.high and rvol >= 1.5:
        return "SHORT"

    return None

def open_position(symbol: str, direction: str, price: float,
                  orng: OpeningRange, now_time: str, state: DayState) -> Position:
    """Open a new paper trade position."""
    shares = calculate_shares(price)
    margin = shares * price / MIS_LEVERAGE

    if direction == "LONG":
        stop   = orng.low
        target = price + TARGET_MULT * orng.size
    else:
        stop   = orng.high
        target = price - TARGET_MULT * orng.size

    pos = Position(
        symbol        = symbol,
        direction     = direction,
        entry_time    = now_time,
        entry_price   = price,
        shares        = shares,
        stop_price    = stop,
        target_price  = target,
        opening_range = orng,
        margin_used   = margin,
        peak_price    = price,
    )

    state.open_positions[symbol] = pos
    state.total_margin_used += margin
    state.trades_taken += 1

    return pos

def close_position(symbol: str, exit_price: float, reason: str,
                   now_time: str, state: DayState) -> Position:
    """Close a paper trade position and record P&L."""
    pos = state.open_positions.pop(symbol)
    pos.status     = reason
    pos.exit_time  = now_time
    pos.exit_price = exit_price

    if pos.direction == "LONG":
        gross_pnl = (exit_price - pos.entry_price) * pos.shares
    else:
        gross_pnl = (pos.entry_price - exit_price) * pos.shares

    costs   = calculate_costs(pos.shares, pos.entry_price, exit_price, pos.direction)
    net_pnl = gross_pnl - costs
    pos.pnl = net_pnl

    state.daily_pnl        += net_pnl
    state.total_margin_used -= pos.margin_used
    state.closed_trades.append(pos)

    return pos

def check_exits(symbol: str, df: pd.DataFrame, state: DayState, now_time: str) -> Optional[tuple[str, float]]:
    """
    Check if open position should be closed.
    Returns (reason, exit_price) or None.
    """
    if symbol not in state.open_positions:
        return None

    pos   = state.open_positions[symbol]
    price = get_current_price(df)

    # Update peak
    if pos.direction == "LONG" and price > pos.peak_price:
        pos.peak_price = price
    elif pos.direction == "SHORT" and price < pos.peak_price:
        pos.peak_price = price

    # Target
    if pos.direction == "LONG" and price >= pos.target_price:
        return ("TARGET ✅", pos.target_price)
    if pos.direction == "SHORT" and price <= pos.target_price:
        return ("TARGET ✅", pos.target_price)

    # Stop
    if pos.direction == "LONG" and price <= pos.stop_price:
        return ("STOP ⛔", pos.stop_price)
    if pos.direction == "SHORT" and price >= pos.stop_price:
        return ("STOP ⛔", pos.stop_price)

    # EOD
    if now_time >= EOD_EXIT:
        return ("EOD EXIT 🕐", price)

    return None

# ============================================================================
# PRINT HELPERS
# ============================================================================

def print_alert(symbol: str, direction: str, price: float, shares: int,
                stop: float, target: float, margin: float, now_time: str):
    """Print Zerodha MIS order alert."""
    action = "BUY" if direction == "LONG" else "SELL"
    print(f"\n{'─'*65}")
    print(f"  🔔 {now_time}  BREAKOUT SIGNAL — ZERODHA ALERT")
    print(f"{'─'*65}")
    print(f"  Action   : {action} {shares} shares of {symbol}  [MIS — intraday]")
    print(f"  Entry    : ₹{price:.2f}")
    print(f"  Stop Loss: ₹{stop:.2f}  (₹{abs(price - stop):.2f} risk/share)")
    print(f"  Target   : ₹{target:.2f}  (₹{abs(target - price):.2f} profit/share)")
    print(f"  Margin   : ₹{margin:,.0f}  (5× MIS leverage)")
    print(f"  Max Loss : ₹{abs(price - stop) * shares:,.0f}")
    print(f"  Max Gain : ₹{abs(target - price) * shares:,.0f}")
    print(f"  R:R Ratio: 1:{abs(target - price) / abs(price - stop):.1f}")
    print(f"{'─'*65}")

def print_exit_alert(pos: Position):
    """Print exit result."""
    icon = "✅" if pos.pnl and pos.pnl > 0 else "⛔"
    print(f"\n  {icon} {pos.exit_time}  {pos.status}  |  {pos.symbol}")
    print(f"     Entry ₹{pos.entry_price:.2f} → Exit ₹{pos.exit_price:.2f}"
          f"  |  {pos.shares} shares")
    print(f"     Net P&L : ₹{pos.pnl:+,.0f}")

def print_status(watchlist: list, state: DayState, now_time: str, prices: dict):
    """Print current status line for all watched stocks."""
    parts = []
    for sym in watchlist:
        price = prices.get(sym, 0)
        if sym in state.open_positions:
            pos   = state.open_positions[sym]
            if pos.direction == "LONG":
                unreal = (price - pos.entry_price) * pos.shares
            else:
                unreal = (pos.entry_price - price) * pos.shares
            parts.append(f"{sym} ₹{price:.1f} [{pos.direction} ₹{unreal:+.0f}]")
        else:
            parts.append(f"{sym} ₹{price:.1f}")
    print(f"\r  {now_time}  |  Daily P&L: ₹{state.daily_pnl:+,.0f}  |  "
          + "  ".join(parts), end="", flush=True)

# ============================================================================
# MAIN TRADER
# ============================================================================

def run(watchlist: list[str]):
    today = datetime.now().date()
    vix   = get_india_vix()

    # Determine range end based on VIX
    range_end = RANGE_END_30 if vix >= 20 else RANGE_END_15

    print("\n" + "═" * 65)
    print(f"  ORB EQUITY MIS TRADER — {today}")
    print("═" * 65)
    print(f"  Capital       : ₹{CAPITAL:,}")
    print(f"  Margin/trade  : ₹{MARGIN_PER_TRADE:,} (5× = ₹{MARGIN_PER_TRADE * MIS_LEVERAGE:,} control)")
    print(f"  India VIX     : {vix:.1f}")
    print(f"  Opening Range : {range_end} end")
    print(f"  Target        : {TARGET_MULT}× range")
    print(f"  Entry Cutoff  : {ENTRY_CUTOFF} AM")
    print(f"  EOD Exit      : {EOD_EXIT} PM")
    print(f"  Max Trades    : {MAX_TRADES_DAY}/day")
    print(f"  Max Day Loss  : ₹{MAX_LOSS_DAY:,}")
    print(f"\n  Watching      : {', '.join(watchlist)}")
    print("═" * 65)

    # Pre-load ATR14 for all symbols
    print("\n  Loading ATR14 data...")
    atr_cache = {}
    for sym in watchlist:
        atr_cache[sym] = fetch_daily_atr(sym)
        print(f"    {sym:<14} ATR14 = ₹{atr_cache[sym]:.2f}")

    state = DayState()

    print(f"\n  ⏳ Waiting for market open (9:15 AM)...")

    while True:
        now      = datetime.now()
        now_time = now.strftime("%H:%M")

        # ── MARKET CLOSED ───────────────────────────────────────────────────
        if now_time >= "15:30":
            # Force exit any remaining open positions
            for sym in list(state.open_positions.keys()):
                df = fetch_1min_data(sym)
                if df is not None:
                    price = get_current_price(df)
                    pos   = close_position(sym, price, "EOD EXIT 🕐", now_time, state)
                    print_exit_alert(pos)
            break

        # ── BEFORE MARKET ──────────────────────────────────────────────────
        if now_time < "09:15":
            print(f"\r  ⏳ {now_time} — Waiting for 9:15 AM...", end="", flush=True)
            time_module.sleep(30)
            continue

        # ── DAILY LOSS LIMIT ───────────────────────────────────────────────
        if state.daily_pnl <= -MAX_LOSS_DAY and not state.open_positions:
            print(f"\n  ⛔ Daily loss limit ₹{MAX_LOSS_DAY:,} hit — no more new trades")
            # Keep running to manage existing positions
            if now_time >= EOD_EXIT:
                break
            time_module.sleep(60)
            continue

        # ── PER SYMBOL LOOP ────────────────────────────────────────────────
        prices = {}
        for sym in watchlist:
            df = fetch_1min_data(sym)
            if df is None:
                continue

            price    = get_current_price(df)
            prices[sym] = price

            # ── CALCULATE OPENING RANGE ────────────────────────────────────
            if (now_time >= range_end and
                    sym not in state.range_calculated and
                    not state.range_calculated.get(sym, False)):

                orng = calculate_opening_range(df, range_end, atr_cache.get(sym, 0))
                if orng:
                    state.ranges[sym]          = orng
                    state.range_calculated[sym] = True
                    valid, msg = is_range_valid(orng)
                    print(f"\n\n  {'─'*63}")
                    print(f"  {sym} OPENING RANGE @ {range_end}")
                    print(f"  {'─'*63}")
                    print(f"  High   : ₹{orng.high:.2f}")
                    print(f"  Low    : ₹{orng.low:.2f}")
                    print(f"  Size   : ₹{orng.size:.2f}")
                    print(f"  ATR14  : ₹{orng.atr14:.2f}")
                    print(f"  Status : {'✅ ' + msg if valid else '⚠️  ' + msg}")
                    if valid:
                        print(f"  LONG trigger : above ₹{orng.high:.2f}")
                        print(f"  SHORT trigger: below ₹{orng.low:.2f}")

            # ── CHECK EXITS ON OPEN POSITIONS ──────────────────────────────
            if sym in state.open_positions:
                result = check_exits(sym, df, state, now_time)
                if result:
                    reason, exit_price = result
                    pos = close_position(sym, exit_price, reason, now_time, state)
                    print_exit_alert(pos)
                continue

            # ── CHECK BREAKOUT ─────────────────────────────────────────────
            if (sym in state.ranges and
                    state.range_calculated.get(sym) and
                    now_time <= ENTRY_CUTOFF):

                orng      = state.ranges[sym]
                valid, _  = is_range_valid(orng)
                if not valid:
                    continue

                direction = check_breakout(sym, orng, df, state, now_time)
                if direction:
                    pos = open_position(sym, direction, price, orng, now_time, state)
                    print_alert(
                        sym, direction, price, pos.shares,
                        pos.stop_price, pos.target_price,
                        pos.margin_used, now_time
                    )
                    print(f"\n  📋 PAPER TRADE OPENED: {direction} {sym}"
                          f" @ ₹{price:.2f} | {pos.shares} shares | Margin ₹{pos.margin_used:,.0f}")

        # ── STATUS LINE ────────────────────────────────────────────────────
        if prices:
            print_status(watchlist, state, now_time, prices)

        time_module.sleep(60)

    # ── END OF DAY SUMMARY ─────────────────────────────────────────────────
    print(f"\n\n{'═'*65}")
    print(f"  END OF DAY SUMMARY — {today}")
    print(f"{'═'*65}")
    print(f"  Starting Capital  : ₹{CAPITAL:,}")
    print(f"  Total Trades      : {len(state.closed_trades)}")
    print(f"  Daily P&L         : ₹{state.daily_pnl:+,.0f}")
    print(f"  Ending Capital    : ₹{CAPITAL + state.daily_pnl:,.0f}")
    print(f"  Return on Capital : {state.daily_pnl / CAPITAL * 100:+.2f}%")

    if state.closed_trades:
        wins   = [t for t in state.closed_trades if t.pnl and t.pnl > 0]
        losses = [t for t in state.closed_trades if t.pnl and t.pnl <= 0]
        print(f"\n  {'Symbol':<12} {'Dir':<7} {'Entry':>8} {'Exit':>8} {'Shares':>7} {'P&L':>10} Status")
        print(f"  {'─'*12} {'─'*7} {'─'*8} {'─'*8} {'─'*7} {'─'*10} {'─'*12}")
        for t in state.closed_trades:
            print(f"  {t.symbol:<12} {t.direction:<7} ₹{t.entry_price:>6.2f} "
                  f"₹{t.exit_price:>6.2f} {t.shares:>7} ₹{t.pnl:>+8,.0f}  {t.status}")
        print(f"\n  Wins  : {len(wins)}")
        print(f"  Losses: {len(losses)}")
        if wins and losses:
            avg_win  = sum(t.pnl for t in wins) / len(wins)
            avg_loss = sum(t.pnl for t in losses) / len(losses)
            print(f"  Avg Win  : ₹{avg_win:,.0f}")
            print(f"  Avg Loss : ₹{avg_loss:,.0f}")
    else:
        print("\n  No trades taken today")

    print("═" * 65 + "\n")

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ORB Equity MIS Paper Trader")
    parser.add_argument(
        "--stocks", nargs="+",
        help="Stocks to watch (e.g. BPCL VEDL HINDALCO). "
             "Defaults to pre-market scan output or default list."
    )
    args = parser.parse_args()

    watchlist = args.stocks if args.stocks else DEFAULT_WATCHLIST

    # Try to import pre-market scan results if available
    try:
        from orb_premarket_scan import run as premarket_run  # type: ignore
        if not args.stocks:
            print("  Running pre-market scan first to get today's watchlist...\n")
            scan = premarket_run()
            if scan and scan.get("top5"):
                watchlist = [s["symbol"] for s in scan["top5"]]
                print(f"\n  Using pre-market scan watchlist: {', '.join(watchlist)}")
    except ImportError:
        pass

    run(watchlist)
