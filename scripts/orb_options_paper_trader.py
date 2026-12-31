#!/usr/bin/env python3
"""
ORB Options Paper Trader
========================
Tracks ATM Call/Put option premium live during market hours.

Rules:
  - Buy ATM CE on LONG breakout, ATM PE on SHORT breakout
  - Target  : +40% premium
  - Stop    : -30% premium
  - Trail   : Exit if premium drops ₹30 from peak
  - EOD     : Force exit at 3:15 PM

Filters (upgraded):
  1. VIX filter    : Skip if India VIX < 12 (no volatility)
                     Use 30-min range if VIX >= 20
  2. Day filter    : Skip Thursday (expiry day)
                     Caution on Wednesday (day before expiry)
  3. Trend filter  : Skip if prev day Nifty -0.5% to +0.5% (sideways)
  4. Entry cutoff  : No new entries after 11:15 AM
  5. Range minimum : Skip if range < 50 pts (raised from 30)

Usage:
    python3 scripts/orb_options_paper_trader.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import yfinance as yf
import pandas as pd
import numpy as np
from scipy.stats import norm
from datetime import datetime, date, timedelta
import time as time_module
import warnings

warnings.filterwarnings('ignore')

# ============================================================================
# CONSTANTS
# ============================================================================

CAPITAL      = 50_000
LOT_SIZE     = 75
LOTS         = 1
BROKERAGE    = 50
SLIPPAGE_PTS = 5
r            = 0.065     # Risk-free rate
IV           = 0.15      # Implied volatility (updated at runtime if possible)

TARGET_PCT   = 0.40      # Exit at +40% premium
STOP_PCT     = 0.30      # Exit at -30% premium
TRAIL_DROP   = 30        # Exit if premium drops ₹30 from peak
EOD_EXIT     = "15:15"   # Force exit time

# ── NEW FILTERS ──────────────────────────────────────────────────────────────
VIX_MIN      = 12.0      # Skip if India VIX < this (no vol, whipsaws)
VIX_HIGH     = 20.0      # Use 30-min range if VIX >= this
RANGE_MIN    = 50        # Skip if opening range < 50 pts (raised from 30)
TREND_MIN    = 0.5       # Skip if prev-day Nifty abs(%) < this (sideways)
ENTRY_CUTOFF = "11:15"   # No new entries after this time

# ============================================================================
# BLACK-SCHOLES PRICING
# ============================================================================

def bs_price(S, K, T, r, sigma, option_type='CE'):
    if T <= 0:
        return max(S - K, 0) if option_type == 'CE' else max(K - S, 0)
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    if option_type == 'CE':
        return S * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)
    else:
        return K * np.exp(-r*T) * norm.cdf(-d2) - S * norm.cdf(-d1)

def get_india_vix() -> float:
    """Fetch current India VIX level."""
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

def get_prev_day_nifty_pct() -> float:
    """Get previous trading day Nifty % change for trend filter."""
    try:
        df = yf.download("^NSEI", period="5d", interval="1d", progress=False)
        if df is None or len(df) < 3:
            return 1.0  # Assume trend exists if data unavailable
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [c.lower() for c in df.columns]
        closes = df['close'].dropna()
        pct    = (float(closes.iloc[-2]) - float(closes.iloc[-3])) / float(closes.iloc[-3]) * 100
        return round(pct, 2)
    except Exception:
        return 1.0

def get_expiry():
    """Get nearest Thursday expiry."""
    today = date.today()
    # Find next Thursday
    days_ahead = 3 - today.weekday()  # Thursday = 3
    if days_ahead <= 0:
        days_ahead += 7
    return today + timedelta(days=days_ahead)

def days_to_expiry():
    expiry = get_expiry()
    return (expiry - date.today()).days

# ============================================================================
# LIVE DATA
# ============================================================================

def get_live_nifty():
    """Fetch latest Nifty 1-min data."""
    try:
        df = yf.download("^NSEI", period="1d", interval="1m", progress=False)
        if df is None or len(df) == 0:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [c.lower() for c in df.columns]
        df.index = df.index + pd.Timedelta(hours=5, minutes=30)
        return df
    except:
        return None

# ============================================================================
# MAIN PAPER TRADER
# ============================================================================

def run():
    today    = datetime.now().date()
    dte      = days_to_expiry()
    dow      = datetime.now().weekday()  # 0=Mon, 4=Fri
    vix      = get_india_vix()
    prev_pct = get_prev_day_nifty_pct()

    # Determine range end based on VIX
    range_end_time = "09:45" if vix >= VIX_HIGH else "09:45"  # both use 9:45 here; scan flags 15-min

    print("\n" + "="*70)
    print(f"ORB OPTIONS PAPER TRADER — {today}")
    print("="*70)
    print(f"Capital       : ₹{CAPITAL:,}")
    print(f"Instrument    : NIFTY ATM CE or PE")
    print(f"Days to Expiry: {dte}")
    print(f"India VIX     : {vix:.1f}")
    print(f"Prev Day Nifty: {prev_pct:+.2f}%")
    print(f"Target        : +{TARGET_PCT*100:.0f}% premium")
    print(f"Stop          : -{STOP_PCT*100:.0f}% premium")
    print(f"Trail Stop    : ₹{TRAIL_DROP} from peak")
    print(f"Entry Cutoff  : {ENTRY_CUTOFF} AM")
    print(f"EOD Exit      : {EOD_EXIT}")
    print("="*70)

    # ── PRE-MARKET FILTERS ────────────────────────────────────────────────────
    # Filter 1: Skip Thursday (expiry day — theta destroys premium)
    if dow == 3:
        print(f"\n⛔ TODAY IS THURSDAY — EXPIRY DAY")
        print(f"   Theta decay is maximum. Options lose value rapidly.")
        print(f"   SKIPPING today. Run on Monday/Tuesday/Friday instead.")
        print(f"   Capital safe at ₹{CAPITAL:,}")
        return

    # Filter 2: Caution on Wednesday
    if dow == 2:
        print(f"\n⚠️  TODAY IS WEDNESDAY — DAY BEFORE EXPIRY")
        print(f"   Theta decay accelerating. Reduce position size by 50%.")
        print(f"   Proceeding with caution...")

    # Filter 3: VIX too low
    if vix < VIX_MIN:
        print(f"\n⛔ INDIA VIX {vix:.1f} < {VIX_MIN} — VOLATILITY TOO LOW")
        print(f"   Opening ranges will be too narrow. High whipsaw risk.")
        print(f"   SKIPPING today. Better to wait for VIX > {VIX_MIN}.")
        print(f"   Capital safe at ₹{CAPITAL:,}")
        return

    # Filter 4: Trend filter — skip sideways days
    if abs(prev_pct) < TREND_MIN:
        print(f"\n⛔ PREV DAY NIFTY {prev_pct:+.2f}% — SIDEWAYS MARKET")
        print(f"   ORB fails in sideways/consolidation markets.")
        print(f"   Need prev day |move| > {TREND_MIN}% for trend confirmation.")
        print(f"   SKIPPING today. Capital safe at ₹{CAPITAL:,}")
        return

    print(f"\n✅ All pre-market filters passed — proceeding")
    print(f"   {'LONG bias' if prev_pct > 0 else 'SHORT bias'} (prev day {prev_pct:+.2f}%)")

    # ── STATE ──────────────────────────────────────────────────────────────
    or_high       = None
    or_low        = None
    or_size       = None
    or_calculated = False
    trade         = None     # active trade dict
    peak_premium  = None

    print("\n⏳ Waiting for market open (9:15 AM)...")

    while True:
        now      = datetime.now()
        now_time = now.strftime("%H:%M")

        # ── MARKET CLOSED ──────────────────────────────────────────────
        if now_time >= "15:30":
            if trade and trade['status'] == 'OPEN':
                trade['status']   = 'EOD EXIT'
                trade['exit_time'] = now_time
                df = get_live_nifty()
                if df is not None:
                    spot = float(df['close'].iloc[-1])
                    T    = (dte - now.hour/24) / 365
                    prem = bs_price(spot, trade['strike'], T, r, IV, trade['type'])
                    trade['exit_premium'] = prem
                    trade['pnl'] = (prem - trade['entry_premium']) * LOT_SIZE * LOTS - BROKERAGE
                print_trade_result(trade, CAPITAL)
            print("\n🔔 Market closed for the day.")
            break

        # ── BEFORE MARKET ──────────────────────────────────────────────
        if now_time < "09:15":
            print(f"\r⏳ {now_time} — Waiting for 9:15 AM...", end="", flush=True)
            time_module.sleep(30)
            continue

        # ── FETCH DATA ─────────────────────────────────────────────────
        df = get_live_nifty()
        if df is None:
            time_module.sleep(30)
            continue

        spot      = float(df['close'].iloc[-1])
        last_time = df.index[-1].strftime('%H:%M')

        # ── CALCULATE OPENING RANGE AT 9:45 ───────────────────────────
        if now_time >= "09:45" and not or_calculated:
            or_df      = df.between_time("09:15", "09:44")
            or_high    = float(or_df['high'].max())
            or_low     = float(or_df['low'].min())
            or_size    = or_high - or_low
            or_calculated = True

            # ATM strike (nearest 100 to spot)
            atm = round(spot / 100) * 100

            print(f"\n\n{'='*70}")
            print(f"OPENING RANGE CALCULATED @ 9:45 AM")
            print(f"{'='*70}")
            print(f"  OR HIGH   : {or_high:.2f}")
            print(f"  OR LOW    : {or_low:.2f}")
            print(f"  OR SIZE   : {or_size:.2f} pts")
            print(f"  ATM       : {atm}")

            if or_size < RANGE_MIN:
                print(f"\n  ⚠️  Range {or_size:.1f} pts < {RANGE_MIN} pts → SKIPPING TODAY")
                print(f"  Capital safe at ₹{CAPITAL:,}")
                break
            else:
                print(f"\n  ✅ Range {or_size:.1f} pts — VALID, watching for breakout...")
                print(f"  LONG trigger  : above {or_high + SLIPPAGE_PTS:.2f}")
                print(f"  SHORT trigger : below {or_low - SLIPPAGE_PTS:.2f}")
                print(f"\n{'─'*70}")
                print(f"{'Time':<8} {'Nifty':>8} {'Premium':>10} {'P&L':>10} {'Status'}")
                print(f"{'─'*70}")

        # ── CHECK FOR BREAKOUT ─────────────────────────────────────────
        if or_calculated and trade is None and now_time <= ENTRY_CUTOFF:
            atm = round(spot / 100) * 100

            if spot > or_high + SLIPPAGE_PTS:
                # LONG breakout → Buy CE
                T             = (dte - now.hour/24) / 365
                entry_prem    = bs_price(spot, atm, T, r, IV, 'CE')
                trade = {
                    'type'           : 'CE',
                    'direction'      : 'LONG',
                    'strike'         : atm,
                    'entry_time'     : now_time,
                    'entry_spot'     : spot,
                    'entry_premium'  : entry_prem,
                    'target_premium' : entry_prem * (1 + TARGET_PCT),
                    'stop_premium'   : entry_prem * (1 - STOP_PCT),
                    'cost'           : entry_prem * LOT_SIZE * LOTS,
                    'status'         : 'OPEN',
                    'exit_premium'   : None,
                    'exit_time'      : None,
                    'pnl'            : None,
                }
                peak_premium = entry_prem
                print(f"\n🟢 {now_time} LONG BREAKOUT — Buying NIFTY {atm} CE")
                print(f"   Entry Premium : ₹{entry_prem:.2f}")
                print(f"   Cost          : ₹{trade['cost']:.0f}")
                print(f"   Target        : ₹{trade['target_premium']:.2f} (+40%)")
                print(f"   Stop          : ₹{trade['stop_premium']:.2f} (-30%)")
                print(f"{'─'*70}")

            elif spot < or_low - SLIPPAGE_PTS:
                # SHORT breakout → Buy PE
                T             = (dte - now.hour/24) / 365
                entry_prem    = bs_price(spot, atm, T, r, IV, 'PE')
                trade = {
                    'type'           : 'PE',
                    'direction'      : 'SHORT',
                    'strike'         : atm,
                    'entry_time'     : now_time,
                    'entry_spot'     : spot,
                    'entry_premium'  : entry_prem,
                    'target_premium' : entry_prem * (1 + TARGET_PCT),
                    'stop_premium'   : entry_prem * (1 - STOP_PCT),
                    'cost'           : entry_prem * LOT_SIZE * LOTS,
                    'status'         : 'OPEN',
                    'exit_premium'   : None,
                    'exit_time'      : None,
                    'pnl'            : None,
                }
                peak_premium = entry_prem
                print(f"\n🔴 {now_time} SHORT BREAKOUT — Buying NIFTY {atm} PE")
                print(f"   Entry Premium : ₹{entry_prem:.2f}")
                print(f"   Cost          : ₹{trade['cost']:.0f}")
                print(f"   Target        : ₹{trade['target_premium']:.2f} (+40%)")
                print(f"   Stop          : ₹{trade['stop_premium']:.2f} (-30%)")
                print(f"{'─'*70}")

        # ── NO BREAKOUT BY ENTRY CUTOFF ────────────────────────────────
        if or_calculated and trade is None and now_time > ENTRY_CUTOFF:
            print(f"\n⚪ {now_time} — No breakout by {ENTRY_CUTOFF} AM → SKIP TODAY")
            print(f"Capital safe at ₹{CAPITAL:,}")
            break

        # ── MANAGE OPEN TRADE ──────────────────────────────────────────
        if trade and trade['status'] == 'OPEN':
            T       = (dte - now.hour/24) / 365
            premium = bs_price(spot, trade['strike'], T, r, IV, trade['type'])
            pnl     = (premium - trade['entry_premium']) * LOT_SIZE * LOTS - BROKERAGE

            # Update peak
            if premium > peak_premium:
                peak_premium = premium

            # Print status every minute
            print(f"{now_time:<8} {spot:>8.2f} {premium:>10.2f} {pnl:>+10.0f}  OPEN  (peak ₹{peak_premium:.2f})")

            # Check exits
            if premium >= trade['target_premium']:
                trade['status']        = 'TARGET HIT ✅'
                trade['exit_premium']  = trade['target_premium']
                trade['exit_time']     = now_time
                trade['pnl']           = (trade['target_premium'] - trade['entry_premium']) * LOT_SIZE * LOTS - BROKERAGE
                print_trade_result(trade, CAPITAL)
                break

            elif premium <= trade['stop_premium']:
                trade['status']        = 'STOP HIT ⛔'
                trade['exit_premium']  = trade['stop_premium']
                trade['exit_time']     = now_time
                trade['pnl']           = (trade['stop_premium'] - trade['entry_premium']) * LOT_SIZE * LOTS - BROKERAGE
                print_trade_result(trade, CAPITAL)
                break

            elif peak_premium - premium >= TRAIL_DROP:
                trade['status']        = 'TRAIL STOP ⚡'
                trade['exit_premium']  = premium
                trade['exit_time']     = now_time
                trade['pnl']           = (premium - trade['entry_premium']) * LOT_SIZE * LOTS - BROKERAGE
                print_trade_result(trade, CAPITAL)
                break

            elif now_time >= EOD_EXIT:
                trade['status']        = 'EOD EXIT 🕐'
                trade['exit_premium']  = premium
                trade['exit_time']     = now_time
                trade['pnl']           = pnl
                print_trade_result(trade, CAPITAL)
                break

        elif or_calculated and trade is None:
            print(f"\r{now_time} | Nifty: {spot:.2f} | Watching for breakout... Long>{or_high+5:.0f} Short<{or_low-5:.0f}", end="", flush=True)

        time_module.sleep(60)

# ============================================================================
# PRINT RESULT
# ============================================================================

def print_trade_result(trade, capital):
    print(f"\n{'='*70}")
    print(f"TRADE RESULT")
    print(f"{'='*70}")
    print(f"  Status         : {trade['status']}")
    print(f"  Direction      : {trade['direction']} ({trade['type']})")
    print(f"  Strike         : NIFTY APR {trade['strike']} {trade['type']}")
    print(f"  Entry Time     : {trade['entry_time']}")
    print(f"  Exit Time      : {trade['exit_time']}")
    print(f"  Entry Premium  : ₹{trade['entry_premium']:.2f}")
    print(f"  Exit Premium   : ₹{trade['exit_premium']:.2f}")
    print(f"  Premium Move   : ₹{trade['exit_premium'] - trade['entry_premium']:+.2f}")
    print(f"  Lot Cost       : ₹{trade['cost']:.0f}")
    print(f"  Net P&L        : ₹{trade['pnl']:+,.0f}")
    print(f"  Return on Trade: {(trade['pnl']/trade['cost'])*100:+.2f}%")
    print(f"  Return on ₹50k : {(trade['pnl']/capital)*100:+.2f}%")
    print(f"  Final Capital  : ₹{capital + trade['pnl']:,.0f}")
    print("="*70)

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    run()
