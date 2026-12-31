#!/usr/bin/env python3
"""
Cue-Driven Swing Backtest — Feb 2026 → present
===============================================
Strategy: Hold positions for days/weeks. Enter when global cue fires strongly.
Exit at target or trail a stop to lock in profits.

Key design decisions:
  - Stop   : 1.5 × ATR14 (adapts to each stock's volatility)
  - Target : 2.5 × ATR14 (achievable — empirically never reached with 5× target)
  - Trailing stop : activates once profit ≥ 2×ATR, trails 1×ATR behind peak
  - No NR7 requirement — cue-triggered day is sufficient
  - Entry: today's open if cue fired yesterday (prev-day cue)
  - Max hold: 20 trading days
  - Cash pool is the only concurrency constraint

Usage:
    python3 scripts/nr7_swing_backtest.py              # Feb-Jun 2026
    python3 scripts/nr7_swing_backtest.py --month march
    python3 scripts/nr7_swing_backtest.py --month may
    python3 scripts/nr7_swing_backtest.py --month all
    python3 scripts/nr7_swing_backtest.py --from 2026-01-01 --to 2026-06-10
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import date, timedelta, datetime
from dataclasses import dataclass, replace as dc_replace
from typing import Optional
import argparse
import warnings
warnings.filterwarnings('ignore')

TODAY = date.today()
DATA_END = (TODAY + timedelta(days=1)).isoformat()  # exclusive upper bound for yfinance

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

CAPITAL          = 200_000
RISK_PER_TRADE   = 2_000       # max ₹ loss per trade (1% of capital)
ATR_STOP_MULT    = 1.5         # stop = entry ± 1.5 × ATR14
ATR_TARGET_MULT  = 2.5         # initial target = entry ± 2.5 × ATR14 (realistic — 5× was never hit)
ATR_TRAIL_TRIGGER= 2.0         # once profit ≥ 2×ATR, activate trailing stop
ATR_TRAIL_DIST   = 1.0         # trailing stop sits 1×ATR behind current high/low
MAX_HOLD_DAYS    = 20          # max 20 trading days before forced exit
MAX_CONCURRENT   = 999         # no artificial cap — cash pool is the only constraint
MAX_POSITION_PCT = 1.0         # no per-position cap — risk-based sizing only
MIN_POSITION_VAL = 5_000       # skip entry if cash can't fund at least ₹5,000 position

# Position filtering mode — controls how many signals enter on a given day:
#   "none"   : all valid signals enter (no cap)
#   "sector" : best stock per sector per cue (1 per sector group, ranked by ATR)
#   "top_n"  : top N signals globally ranked by abs(cue_move) × ATR
FILTER_MODE      = "none"
TOP_N            = 10          # used only when FILTER_MODE = "top_n"

# Sector grouping — used when FILTER_MODE = "sector"
SECTOR_MAP = {
    "BPCL": "omc",      "HINDPETRO": "omc",    "IOC": "omc",
    "VEDL": "metals",   "HINDALCO": "metals",   "NMDC": "metals",   "TATASTEEL": "metals",
    "CANBK": "banks",   "SBIN": "banks",        "BANKBARODA": "banks",
    "HEXT": "it",       "WIPRO": "it",          "INFY": "it",       "HCLTECH": "it",
    "DLF": "infra",     "ADANIPORTS": "infra",
    "DRREDDY": "pharma","SUNPHARMA": "pharma",  "CIPLA": "pharma",
    "HINDUNILVR": "fmcg","ITC": "fmcg",         "DABUR": "fmcg",
    "NTPC": "power",    "TATAPOWER": "power",   "ADANIGREEN": "power",
    "MPHASIS": "semis", "COFORGE": "semis",
}
BROKERAGE        = 40          # ₹20 in + ₹20 out
STT_PCT          = 0.001       # 0.1% STT on sell side
CUE_MIN_MOVE     = 0.8         # cue must move ≥0.8% (lower = more trades)

# Market regime filter — backtest analysis (Feb–Jun 2026) showed shorts lose
# heavily in rising markets (Apr–May: 0–12% WR, -₹18k) and longs lose in
# falling markets (Feb, Jun). Align trade direction with the Nifty trend:
#   LONG  allowed only when Nifty close > its REGIME_SMA-day SMA
#   SHORT allowed only when Nifty close < its REGIME_SMA-day SMA
USE_REGIME_FILTER = True
REGIME_SMA        = 20
LONG_ONLY         = True   # shorts lost ₹-8.6k net Feb–Jun (37% WR); longs +₹4.9k

WATCHLIST = [
    # Crude-oil driven OMCs
    "BPCL", "HINDPETRO", "IOC",
    # Metals — big movers on global commodity days
    "VEDL", "HINDALCO", "NMDC", "TATASTEEL",
    # PSU banks — follow Nifty
    "CANBK", "SBIN", "BANKBARODA",
    # IT — follow Nasdaq
    "HEXT", "WIPRO", "INFY", "HCLTECH",
    # Real estate / infra
    "DLF", "ADANIPORTS",
    # Pharma — follow US Health ETF (XLV); export revenue = USD/INR sensitivity
    "DRREDDY", "SUNPHARMA", "CIPLA",
    # FMCG — follow US market sentiment (Nasdaq) + DXY (import cost)
    "HINDUNILVR", "ITC", "DABUR",
    # Power / Renewables — follow Nasdaq (risk-on/off) + nat gas (fuel cost)
    "NTPC", "TATAPOWER", "ADANIGREEN",
    # Semiconductors / Electronics mfg — follow Nasdaq + SOX (sub-₹4k only)
    "MPHASIS", "COFORGE",
]

STOCK_CUES = {
    # OMCs
    "BPCL":       [("crude",    -1)],
    "HINDPETRO":  [("crude",    -1)],
    "IOC":        [("crude",    -1)],
    # Metals
    "VEDL":       [("copper",   +1), ("aluminum", +1)],
    "HINDALCO":   [("aluminum", +1), ("copper",   +1)],
    "NMDC":       [("copper",   +1)],
    "TATASTEEL":  [("copper",   +1)],
    # PSU banks
    "CANBK":      [("nifty_prev", +1)],
    "SBIN":       [("nifty_prev", +1)],
    "BANKBARODA": [("nifty_prev", +1)],
    # IT
    "HEXT":       [("nasdaq",   +1)],
    "WIPRO":      [("nasdaq",   +1)],
    "INFY":       [("nasdaq",   +1)],
    "HCLTECH":    [("nasdaq",   +1)],
    # Real estate / infra
    "DLF":        [("nifty_prev", +1)],
    "ADANIPORTS": [("nifty_prev", +1)],
    # Pharma — US Health ETF strongest predictor (corr ~0.28), with Nasdaq secondary
    "DRREDDY":    [("xlv", +1), ("nasdaq", +1)],
    "SUNPHARMA":  [("xlv", +1), ("nasdaq", +1)],
    "CIPLA":      [("xlv", +1)],
    # FMCG — Nasdaq sentiment drives consumer risk-on; DXY negative (higher DXY = import costs)
    "HINDUNILVR": [("nasdaq", +1), ("dxy", -1)],
    "ITC":        [("nasdaq", +1)],
    "DABUR":      [("nasdaq", +1)],
    # Power / Renewables — Nasdaq risk-on; nat gas inverse (lower gas cost = better margins)
    "NTPC":       [("nat_gas", -1)],
    "TATAPOWER":  [("nasdaq",  +1), ("nat_gas", -1)],
    "ADANIGREEN": [("nasdaq",  +1)],
    # Mid-cap IT — follow Nasdaq + SOX
    "MPHASIS":    [("nasdaq", +1), ("sox", +1)],
    "COFORGE":    [("nasdaq", +1), ("sox", +1)],
}

# ─────────────────────────────────────────────────────────────────────────────
# DATA STRUCTURES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SwingTrade:
    symbol:       str
    direction:    str
    entry_date:   str
    entry_price:  float
    shares:       int
    stop_price:   float
    target_price: float
    atr14:        float
    cue_name:     str
    cue_move:     float
    trail_active: bool  = False
    best_price:   float = 0.0   # highest high (LONG) or lowest low (SHORT) seen
    exit_date:    str   = ""
    exit_price:   float = 0.0
    exit_reason:  str   = "OPEN"
    days_held:    int   = 0
    gross_pnl:    float = 0.0
    costs:        float = 0.0
    net_pnl:      float = 0.0

# ─────────────────────────────────────────────────────────────────────────────
# DATA CACHES
# ─────────────────────────────────────────────────────────────────────────────

_daily_cache: dict[str, pd.DataFrame] = {}
_cue_cache:   Optional[pd.DataFrame]  = None

def fetch_daily(symbol: str) -> pd.DataFrame:
    if symbol in _daily_cache:
        return _daily_cache[symbol]
    try:
        df = yf.download(f"{symbol}.NS", start="2025-01-01", end=DATA_END,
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
    except Exception:
        return pd.DataFrame()

def fetch_global_cues() -> pd.DataFrame:
    global _cue_cache
    if _cue_cache is not None:
        return _cue_cache
    tickers = {
        "crude":    "BZ=F",       # Brent crude oil
        "nasdaq":   "^IXIC",      # Nasdaq Composite
        "aluminum": "ALI=F",      # Aluminum futures
        "copper":   "HG=F",       # Copper futures
        "dxy":      "DX-Y.NYB",   # US Dollar Index
        "indiavix": "^INDIAVIX",  # India VIX
        "nifty":    "^NSEI",      # Nifty 50
        "xlv":      "XLV",        # SPDR Health Care ETF (pharma proxy)
        "nat_gas":  "NG=F",       # Natural gas futures (power sector cost)
        "sox":      "^SOX",       # Philadelphia Semiconductor Index
    }
    series = {}
    for name, ticker in tickers.items():
        try:
            df = yf.download(ticker, start="2025-06-01", end=DATA_END,
                             interval="1d", progress=False, auto_adjust=True)
            if df is None or len(df) == 0:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df.columns = [c.lower() for c in df.columns]
            df.index = df.index.tz_localize(None)
            series[name] = df["close"]
        except Exception:
            pass
    combined = pd.DataFrame(series).pct_change() * 100
    combined["nifty_prev"] = combined["nifty"].shift(1)
    _cue_cache = combined
    return _cue_cache

def get_cues_for_day(d: date) -> dict:
    df = fetch_global_cues()
    prev = df[df.index.date < d]
    if len(prev) == 0:
        return {}
    row = prev.iloc[-1]
    return {c: float(row[c]) if not pd.isna(row[c]) else 0.0 for c in df.columns}

_nifty_levels: Optional[pd.DataFrame] = None

def get_market_regime(d: date) -> Optional[str]:
    """
    Returns 'BULL' if Nifty's last close before d is above its 20-day SMA,
    'BEAR' if below, None if not enough data. No lookahead — uses only
    closes strictly before the trading day.
    """
    global _nifty_levels
    if _nifty_levels is None:
        try:
            df = yf.download("^NSEI", start="2025-06-01", end=DATA_END,
                             interval="1d", progress=False, auto_adjust=True)
            if df is None or len(df) == 0:
                return None
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df.columns = [c.lower() for c in df.columns]
            df.index = df.index.tz_localize(None)
            _nifty_levels = df
        except Exception:
            return None
    hist = _nifty_levels[_nifty_levels.index.date < d]
    if len(hist) < REGIME_SMA:
        return None
    closes = hist['close'].astype(float)
    sma = float(closes.tail(REGIME_SMA).mean())
    return "BULL" if float(closes.iloc[-1]) > sma else "BEAR"

def get_allowed_direction(symbol: str, cues: dict) -> tuple[Optional[str], str, float]:
    if symbol not in STOCK_CUES:
        return None, '', 0.0
    long_s = short_s = 0.0
    best_name, best_move = '', 0.0
    for cue_name, coeff in STOCK_CUES[symbol]:
        pct = cues.get(cue_name, 0.0)
        if abs(pct) < CUE_MIN_MOVE:
            continue
        eff = pct * coeff
        if abs(pct) > abs(best_move):
            best_name, best_move = cue_name, pct
        if eff > 0:
            long_s  += abs(eff)
        else:
            short_s += abs(eff)
    if long_s == 0 and short_s == 0:
        return None, '', 0.0
    if long_s > 0 and short_s > 0:
        if long_s > short_s * 1.5:
            return "LONG",  best_name, best_move
        if short_s > long_s * 1.5:
            return "SHORT", best_name, best_move
        return None, '', 0.0
    return ("LONG" if long_s > short_s else "SHORT"), best_name, best_move

# ─────────────────────────────────────────────────────────────────────────────
# ATR14 (no lookahead)
# ─────────────────────────────────────────────────────────────────────────────

def compute_atr14(symbol: str, before_date: date) -> float:
    df = fetch_daily(symbol)
    if df is None or len(df) == 0:
        return 0.0
    hist = df[[d.date() < before_date for d in df.index.to_pydatetime()]].tail(20)
    if len(hist) < 15:
        return 0.0
    h = hist['high'].astype(float)
    l = hist['low'].astype(float)
    c = hist['close'].astype(float)
    tr = pd.concat([(h - l), (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    return float(tr.rolling(14).mean().iloc[-1])

def get_ohlc(symbol: str, d: date) -> tuple[float, float, float, float]:
    df = fetch_daily(symbol)
    if df is None or len(df) == 0:
        return 0, 0, 0, 0
    row = df[[x.date() == d for x in df.index.to_pydatetime()]]
    if len(row) == 0:
        return 0, 0, 0, 0
    return (float(row['open'].iloc[0]), float(row['high'].iloc[0]),
            float(row['low'].iloc[0]),  float(row['close'].iloc[0]))

def get_prev_close(symbol: str, before_date: date) -> float:
    """Return the most recent close before before_date."""
    df = fetch_daily(symbol)
    if df is None or len(df) == 0:
        return 0.0
    hist = df[[x.date() < before_date for x in df.index.to_pydatetime()]]
    if len(hist) == 0:
        return 0.0
    return float(hist['close'].iloc[-1])

# ─────────────────────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────────────────────

def compute_sharpe(equity_curve: list[tuple]) -> float:
    """Annualized Sharpe ratio from daily (date, equity_value) pairs. Risk-free = 0."""
    if len(equity_curve) < 10:
        return 0.0
    vals = pd.Series([v for _, v in equity_curve], dtype=float)
    rets = vals.pct_change().dropna()
    if float(rets.std()) == 0:
        return 0.0
    return float(rets.mean() / rets.std() * np.sqrt(252))

def compute_max_drawdown(equity_curve: list[tuple]) -> tuple[float, float]:
    """Returns (max_drawdown_pct, max_drawdown_abs). Ignores leading zero padding."""
    if not equity_curve:
        return 0.0, 0.0
    vals = [v for _, v in equity_curve if v > 0]
    if not vals:
        return 0.0, 0.0
    peak = vals[0]
    max_dd_pct = max_dd_abs = 0.0
    for v in vals:
        if v > peak:
            peak = v
        dd_abs = peak - v
        dd_pct = dd_abs / peak * 100
        if dd_pct > max_dd_pct:
            max_dd_pct, max_dd_abs = dd_pct, dd_abs
    return max_dd_pct, max_dd_abs


def calc_shares(entry: float, stop: float, available_cash: float = float('inf')) -> int:
    dist = abs(entry - stop)
    if dist <= 0:
        return 1
    risk_based  = max(1, int(RISK_PER_TRADE / dist))
    # Cap: can't use more than MAX_POSITION_PCT of total capital OR available cash
    position_cap = min(available_cash, CAPITAL * MAX_POSITION_PCT)
    cash_based   = max(1, int(position_cap / entry))
    return min(risk_based, cash_based)

def calc_costs(shares: int, entry: float, exit_p: float, direction: str) -> float:
    sell_val = shares * (exit_p if direction == "LONG" else entry)
    return BROKERAGE + sell_val * STT_PCT

# ─────────────────────────────────────────────────────────────────────────────
# MAIN BACKTEST
# ─────────────────────────────────────────────────────────────────────────────

def run_backtest(start_date: date, end_date: date, label: str,
                 carry_in: Optional[list] = None,
                 starting_cash: float = float(CAPITAL)) -> tuple[list, list, float, list]:
    """Returns (closed_trades, still_open_positions, portfolio_value, equity_curve)."""

    ref_df = fetch_daily("BPCL")
    all_dates = sorted(
        d.date() for d in ref_df.index.to_pydatetime()
        if start_date <= d.date() <= end_date
    )

    symbols_ok = [s for s in WATCHLIST if len(fetch_daily(s)) > 0]

    open_pos: list[SwingTrade] = list(carry_in) if carry_in else []
    closed:   list[SwingTrade] = []
    equity_curve: list[tuple] = []  # (date, portfolio_value)

    # Real cash pool. starting_cash = total portfolio value passed in.
    # Subtract capital already locked in carried-over positions.
    locked = sum(p.entry_price * p.shares for p in open_pos)
    cash   = starting_cash - locked

    print(f"\n{'═'*65}")
    print(f"  SWING BACKTEST — {label}  [{start_date} → {end_date}]")
    print(f"{'═'*65}")
    print(f"  ATR stop: {ATR_STOP_MULT}×ATR14 | Target: {ATR_TARGET_MULT}×ATR14 | "
          f"Trail trigger: {ATR_TRAIL_TRIGGER}×ATR | Max hold: {MAX_HOLD_DAYS}d")
    print(f"  Starting cash: ₹{cash:,.0f}\n")

    for today in all_dates:

        # ── 1. MANAGE OPEN POSITIONS ─────────────────────────────────────
        still_open = []
        for pos in open_pos:
            pos.days_held += 1
            o, h, l, c = get_ohlc(pos.symbol, today)
            if h == 0:
                still_open.append(pos)
                continue

            # Update best price seen (for trailing stop)
            if pos.direction == "LONG":
                pos.best_price = max(pos.best_price, h)
            else:
                pos.best_price = min(pos.best_price, l) if pos.best_price > 0 else l

            # Activate trailing stop once profit ≥ ATR_TRAIL_TRIGGER × ATR
            profit_pts = ((pos.best_price - pos.entry_price) if pos.direction == "LONG"
                          else (pos.entry_price - pos.best_price))
            if not pos.trail_active and profit_pts >= ATR_TRAIL_TRIGGER * pos.atr14:
                pos.trail_active = True
                # Move stop to lock in profit: best_price - 1×ATR (LONG) or best_price + 1×ATR (SHORT)
                new_stop = (pos.best_price - ATR_TRAIL_DIST * pos.atr14 if pos.direction == "LONG"
                            else pos.best_price + ATR_TRAIL_DIST * pos.atr14)
                if pos.direction == "LONG"  and new_stop > pos.stop_price:
                    pos.stop_price = round(new_stop, 2)
                if pos.direction == "SHORT" and new_stop < pos.stop_price:
                    pos.stop_price = round(new_stop, 2)
                print(f"  {today}  TRAIL  {pos.symbol:<12} stop moved to ₹{pos.stop_price:.2f} "
                      f"(profit={profit_pts:.2f} ≥ {ATR_TRAIL_TRIGGER}×ATR={ATR_TRAIL_TRIGGER*pos.atr14:.2f})")
            elif pos.trail_active:
                # Keep ratcheting trailing stop
                new_stop = (pos.best_price - ATR_TRAIL_DIST * pos.atr14 if pos.direction == "LONG"
                            else pos.best_price + ATR_TRAIL_DIST * pos.atr14)
                if pos.direction == "LONG"  and new_stop > pos.stop_price:
                    pos.stop_price = round(new_stop, 2)
                if pos.direction == "SHORT" and new_stop < pos.stop_price:
                    pos.stop_price = round(new_stop, 2)

            exit_price, exit_reason = 0.0, ""

            if pos.direction == "LONG":
                if h >= pos.target_price:
                    exit_price, exit_reason = pos.target_price, "TARGET ✅"
                elif l <= pos.stop_price:
                    exit_price, exit_reason = pos.stop_price, "STOP ⛔"
                elif pos.days_held >= MAX_HOLD_DAYS:
                    exit_price, exit_reason = c, f"MAX_HOLD({MAX_HOLD_DAYS}d)"
            else:
                if l <= pos.target_price:
                    exit_price, exit_reason = pos.target_price, "TARGET ✅"
                elif h >= pos.stop_price:
                    exit_price, exit_reason = pos.stop_price, "STOP ⛔"
                elif pos.days_held >= MAX_HOLD_DAYS:
                    exit_price, exit_reason = c, f"MAX_HOLD({MAX_HOLD_DAYS}d)"

            if exit_price > 0:
                gross = ((exit_price - pos.entry_price) * pos.shares if pos.direction == "LONG"
                         else (pos.entry_price - exit_price) * pos.shares)
                costs = calc_costs(pos.shares, pos.entry_price, exit_price, pos.direction)
                pos.exit_date, pos.exit_price = str(today), exit_price
                pos.exit_reason = exit_reason
                pos.gross_pnl   = round(gross, 2)
                pos.costs       = round(costs, 2)
                pos.net_pnl     = round(gross - costs, 2)
                closed.append(pos)
                # Return proceeds to cash pool
                proceeds = exit_price * pos.shares if pos.direction == "LONG" else pos.entry_price * pos.shares
                cash += proceeds - costs
                icon = "✅" if pos.net_pnl > 0 else "⛔"
                trail = " 📈TRAILED" if pos.trail_active else ""
                print(f"  {today}  CLOSE {icon} {pos.symbol:<12} {pos.direction:<5} "
                      f"₹{pos.entry_price:.2f}→₹{exit_price:.2f} ×{pos.shares} | "
                      f"₹{pos.net_pnl:+,.0f} [{exit_reason}] {pos.days_held}d{trail}  "
                      f"[cash ₹{cash:,.0f}]")
            else:
                still_open.append(pos)
        open_pos = still_open

        # ── 2. LOOK FOR NEW ENTRIES ──────────────────────────────────────
        cues = get_cues_for_day(today)
        if not cues:
            continue

        # Market regime: align trade direction with Nifty trend
        regime = get_market_regime(today) if USE_REGIME_FILTER else None

        # Build full candidate list first
        candidates = []
        for sym in symbols_ok:
            if any(p.symbol == sym for p in open_pos):
                continue

            direction, cue_name, cue_move = get_allowed_direction(sym, cues)
            if direction is None:
                continue

            # Long-only mode: shorts had 37% WR and lost money Feb–Jun 2026
            if LONG_ONLY and direction == "SHORT":
                continue

            # Regime filter: LONG only in BULL, SHORT only in BEAR
            if USE_REGIME_FILTER and regime is not None:
                if direction == "LONG" and regime != "BULL":
                    continue
                if direction == "SHORT" and regime != "BEAR":
                    continue

            o, h, l, c = get_ohlc(sym, today)
            if o <= 0:
                continue

            # Gap-alignment filter
            prev_c = get_prev_close(sym, today)
            if prev_c > 0:
                gap_pct = (o - prev_c) / prev_c * 100
                if direction == "SHORT" and gap_pct > 0.0:
                    continue
                if direction == "LONG"  and gap_pct < -0.5:
                    continue

            atr = compute_atr14(sym, today)
            if atr <= 0:
                continue

            candidates.append((sym, direction, cue_name, cue_move, o, atr))

        # Apply filter mode to trim candidates
        if FILTER_MODE == "sector":
            seen: dict[tuple, tuple] = {}
            for cand in candidates:
                sym, direction, cue_name, cue_move, o, atr = cand
                sector = SECTOR_MAP.get(sym, sym)
                key = (sector, direction)
                score = abs(cue_move) * atr
                if key not in seen or score > abs(seen[key][3]) * seen[key][5]:
                    seen[key] = cand
            candidates = list(seen.values())

        elif FILTER_MODE == "top_n":
            candidates.sort(key=lambda x: abs(x[3]) * x[5], reverse=True)
            candidates = candidates[:TOP_N]

        # Always sort by signal strength — strongest get cash first
        candidates.sort(key=lambda x: abs(x[3]) * x[5], reverse=True)

        # Enter surviving candidates, respecting real cash pool
        for sym, direction, cue_name, cue_move, entry, atr in candidates:  # noqa
            if len(open_pos) >= MAX_CONCURRENT:
                break
            if cash < MIN_POSITION_VAL:
                # Not enough cash to open a meaningful position — stop trying
                break

            stop   = round(entry - ATR_STOP_MULT * atr, 2) if direction == "LONG" else round(entry + ATR_STOP_MULT * atr, 2)
            target = round(entry + ATR_TARGET_MULT * atr, 2) if direction == "LONG" else round(entry - ATR_TARGET_MULT * atr, 2)
            shares = calc_shares(entry, stop, available_cash=cash)

            cost = shares * entry
            cash -= cost

            pos = SwingTrade(
                symbol      = sym,
                direction   = direction,
                entry_date  = str(today),
                entry_price = entry,
                shares      = shares,
                stop_price  = stop,
                target_price= target,
                atr14       = atr,
                cue_name    = cue_name,
                cue_move    = cue_move,
                best_price  = entry,
            )
            open_pos.append(pos)
            rr = abs(target - entry) / abs(entry - stop)
            print(f"  {today}  ENTER  {sym:<12} {direction:<5} ₹{entry:.2f} | "
                  f"stop ₹{stop:.2f} | target ₹{target:.2f} | ×{shares} | "
                  f"ATR={atr:.2f} | R:R={rr:.1f} | {cue_name}={cue_move:+.1f}%  "
                  f"[cost ₹{cost:,.0f} | cash ₹{cash:,.0f}]")

        # ── END-OF-DAY equity snapshot ───────────────────────────────────
        pos_value = sum(
            (get_ohlc(p.symbol, today)[3] or p.entry_price) * p.shares
            for p in open_pos
        )
        equity_curve.append((today, cash + pos_value))

    # ── MARK-TO-MARKET any still-open positions ──────────────────────────
    # MTM = snapshot P&L only; positions carry over to next period with their
    # original entry price intact. Cash stays locked in the positions.
    last_date = all_dates[-1]
    mtm_closed = []
    for pos in open_pos:
        _, _, _, c = get_ohlc(pos.symbol, last_date)
        if c > 0:
            gross = ((c - pos.entry_price) * pos.shares if pos.direction == "LONG"
                     else (pos.entry_price - c) * pos.shares)
            costs = calc_costs(pos.shares, pos.entry_price, c, pos.direction)
            mtm_pos = SwingTrade(
                symbol=pos.symbol, direction=pos.direction,
                entry_date=pos.entry_date, entry_price=pos.entry_price,
                shares=pos.shares, stop_price=pos.stop_price,
                target_price=pos.target_price, atr14=pos.atr14,
                cue_name=pos.cue_name, cue_move=pos.cue_move,
                trail_active=pos.trail_active, best_price=pos.best_price,
                exit_date=str(last_date), exit_price=c,
                exit_reason="MTM (still open)",
                days_held=pos.days_held,
                gross_pnl=round(gross, 2),
                costs=round(costs, 2),
                net_pnl=round(gross - costs, 2),
            )
            mtm_closed.append(mtm_pos)
            closed.append(mtm_pos)
            icon = "✅" if mtm_pos.net_pnl > 0 else "⛔"
            print(f"  {last_date}  MTM   {icon} {pos.symbol:<12} "
                  f"₹{pos.entry_price:.2f}→₹{c:.2f} ×{pos.shares} | "
                  f"₹{mtm_pos.net_pnl:+,.0f} [MTM {pos.days_held}d]")

    invested = sum(p.entry_price * p.shares for p in open_pos)
    total_val = cash + invested
    print(f"\n  Cash in hand : ₹{cash:,.0f}")
    print(f"  In positions : ₹{invested:,.0f}")
    print(f"  Total value  : ₹{total_val:,.0f}  (started ₹{starting_cash:,.0f})")

    # Pass open positions AND their locked cash into next period
    return closed, open_pos, total_val, equity_curve


def print_summary(trades: list, label: str,
                  equity_curve: Optional[list] = None,
                  starting_capital: float = CAPITAL) -> None:
    if not trades:
        print(f"\n  {label}: no trades\n")
        return

    # Exclude MTM snapshots from stats — only count actually closed trades
    closed_trades = [t for t in trades if "MTM" not in t.exit_reason]
    mtm_trades    = [t for t in trades if "MTM"     in t.exit_reason]

    if not closed_trades and not mtm_trades:
        print(f"\n  {label}: no closed trades\n")
        return

    stat_trades = closed_trades if closed_trades else trades
    total    = sum(t.net_pnl for t in stat_trades)
    mtm_pnl  = sum(t.net_pnl for t in mtm_trades)  # still open, unrealised
    wins     = [t for t in stat_trades if t.net_pnl > 0]
    losses   = [t for t in stat_trades if t.net_pnl <= 0]
    targets  = [t for t in stat_trades if "TARGET" in t.exit_reason]
    stops    = [t for t in stat_trades if "STOP"   in t.exit_reason]
    trails   = [t for t in stat_trades if t.trail_active]

    print(f"\n{'═'*65}")
    print(f"  {label} SUMMARY")
    print(f"{'─'*65}")
    print(f"  Closed trades : {len(stat_trades)}  (wins={len(wins)}, losses={len(losses)})")
    if mtm_trades:
        print(f"  Still open    : {len(mtm_trades)}  (MTM P&L ₹{mtm_pnl:+,.0f})")
    if not stat_trades:
        print(f"{'═'*65}\n")
        return
    wr = len(wins) / len(stat_trades) * 100
    print(f"  Win Rate      : {wr:.1f}%")
    if wins:
        print(f"  Avg Win       : ₹{sum(t.net_pnl for t in wins)/len(wins):,.0f}")
    if losses:
        print(f"  Avg Loss      : ₹{sum(t.net_pnl for t in losses)/len(losses):,.0f}")
    if wins and losses:
        rr = abs(sum(t.net_pnl for t in wins)/len(wins)) / abs(sum(t.net_pnl for t in losses)/len(losses))
        print(f"  Reward:Risk   : {rr:.2f}")
    avg_hold = sum(t.days_held for t in stat_trades) / len(stat_trades)
    print(f"  Avg hold      : {avg_hold:.1f}d  | Targets={len(targets)} Stops={len(stops)} Trailed={len(trails)}")
    print(f"  Net P&L       : ₹{total:+,.0f}  (realised)")
    annualised = (total / starting_capital) * (252 / max(1, sum(t.days_held for t in stat_trades) / len(stat_trades))) * 100 if stat_trades else 0
    print(f"  Return        : {total/starting_capital*100:+.2f}%  on ₹{starting_capital:,.0f}")
    print(f"  Ann. Return   : {annualised:+.1f}% (approx)")

    if equity_curve:
        sharpe  = compute_sharpe(equity_curve)
        dd_pct, dd_abs = compute_max_drawdown(equity_curve)
        print(f"  Sharpe Ratio  : {sharpe:.2f}")
        print(f"  Max Drawdown  : {dd_pct:.1f}%  (₹{dd_abs:,.0f})")

    print(f"\n  {'Date':<12} {'Sym':<12} {'Dir':<6} {'Entry':>8} {'Exit':>8} "
          f"{'Sh':>5} {'P&L':>9} {'Held':>4}  Exit reason")
    print(f"  {'─'*12} {'─'*12} {'─'*6} {'─'*8} {'─'*8} "
          f"{'─'*5} {'─'*9} {'─'*4}  {'─'*20}")
    for t in sorted(trades, key=lambda x: x.entry_date):
        icon = "✅" if t.net_pnl > 0 else ("~" if "MTM" in t.exit_reason else "⛔")
        trail = "📈" if t.trail_active else "  "
        print(f"  {t.entry_date:<12} {t.symbol:<12} {t.direction:<6} "
              f"₹{t.entry_price:>6.1f} ₹{t.exit_price:>6.1f} "
              f"{t.shares:>5} ₹{t.net_pnl:>+7,.0f} {t.days_held:>3}d  "
              f"{icon}{trail} {t.exit_reason}")
    print(f"{'═'*65}\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--month", default="all",
                        choices=["feb", "march", "april", "may", "june", "all"])
    parser.add_argument("--from", dest="date_from", default=None,
                        help="Start date YYYY-MM-DD")
    parser.add_argument("--to", dest="date_to", default=None,
                        help="End date YYYY-MM-DD")
    args = parser.parse_args()

    print(f"\n{'═'*65}")
    print(f"  CUE-DRIVEN SWING  |  ATR stops  |  up to {MAX_HOLD_DAYS}d hold")
    print(f"  Capital ₹{CAPITAL:,} | Risk/trade ₹{RISK_PER_TRADE:,} | No concurrency cap")
    print(f"  Stop={ATR_STOP_MULT}×ATR | Target={ATR_TARGET_MULT}×ATR | Trail@{ATR_TRAIL_TRIGGER}×ATR")
    print(f"  Cue threshold ±{CUE_MIN_MOVE}%  |  {len(WATCHLIST)} stocks")
    print(f"{'═'*65}")

    print("\n  Fetching data...")
    for sym in WATCHLIST:
        df = fetch_daily(sym)
        print(f"    {sym:<14} {len(df)} daily bars" if len(df) > 0 else f"    {sym:<14} NO DATA")
    fetch_global_cues()
    print("  Done.\n")

    # Custom date range takes priority
    if args.date_from and args.date_to:
        d_from = date.fromisoformat(args.date_from)
        d_to   = date.fromisoformat(args.date_to)
        label  = f"{args.date_from} → {args.date_to}"
        trades, _, _, eq = run_backtest(d_from, d_to, label)
        print_summary(trades, label, equity_curve=eq)
        return

    # Month-by-month with carry-over
    # Months are run in order; open positions carry forward between periods.
    # For the combined summary we deduplicate: keep only the final close for each
    # trade that spans multiple periods (MTM snapshots are excluded from combined).
    MONTHS = [
        ("feb",   date(2026, 2, 18), date(2026, 2, 28),  "FEB 2026"),
        ("march", date(2026, 3,  1), date(2026, 3, 31),  "MAR 2026"),
        ("april", date(2026, 4,  1), date(2026, 4, 30),  "APR 2026"),
        ("may",   date(2026, 5,  1), date(2026, 5, 30),  "MAY 2026"),
        ("june",  date(2026, 6,  1), TODAY,               "JUN 2026"),
    ]

    run_months = [m for m in MONTHS if args.month == "all" or args.month == m[0]]

    cash          = float(CAPITAL)
    carry_pos: list = []
    all_closed:   list = []   # truly closed (no MTM)
    all_equity:   list = []   # combined equity curve across all periods

    for key, d_from, d_to, label in run_months:
        if d_from > TODAY:
            break
        d_to = min(d_to, TODAY)
        trades, carry_pos, cash, eq = run_backtest(
            d_from, d_to, label, carry_in=carry_pos, starting_cash=cash)
        all_equity.extend(eq)

        # Truly closed this period (not MTM snapshots)
        period_closed = [t for t in trades if "MTM" not in t.exit_reason]
        all_closed.extend(period_closed)

        print_summary(trades, label, equity_curve=eq)

    # Combined summary: add final MTM positions (still open at end of last period)
    if carry_pos:
        last_date = min(TODAY, run_months[-1][2])
        for pos in carry_pos:
            _, _, _, c = get_ohlc(pos.symbol, last_date)
            if c > 0:
                gross = ((c - pos.entry_price) * pos.shares if pos.direction == "LONG"
                         else (pos.entry_price - c) * pos.shares)
                costs = calc_costs(pos.shares, pos.entry_price, c, pos.direction)
                final_mtm = dc_replace(
                    pos,
                    exit_date=str(last_date), exit_price=c,
                    exit_reason="MTM (still open)",
                    gross_pnl=round(gross, 2), costs=round(costs, 2),
                    net_pnl=round(gross - costs, 2),
                )
                all_closed.append(final_mtm)

    if args.month == "all" and all_closed:
        label = f"FEB–{run_months[-1][3].split()[0]} 2026 COMBINED"
        print_summary(all_closed, label,
                      equity_curve=all_equity,
                      starting_capital=CAPITAL)


if __name__ == "__main__":
    main()
