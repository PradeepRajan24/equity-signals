#!/usr/bin/env python3
"""
⛔ DEPRECATED — DO NOT USE FOR DECISIONS
=========================================
This script SIMULATES intraday ORB from DAILY candles by assuming the opening
range is 10% of the daily range. That is not a backtest — it's a guess.
Results from this script are statistically meaningless.

Use scripts/orb_equity_backtest_march2026.py instead (real 5-min candles,
no-lookahead ATR, realistic next-candle-open fills).

Kept only for historical reference.
=========================================

Opening Range Breakout (ORB) Backtester for Nifty 50 Futures

Strategy:
- 9:15-9:45 AM: Define opening range (High/Low)
- 9:45-10:15 AM: Trade breakouts
- Entry: Above high or below low
- Exit: Target = range size, Stop = range opposite end

For a specific date backtest.
"""

import sys
print("\n" + "!" * 70)
print("  DEPRECATED: this script fakes intraday data from daily candles.")
print("  Use orb_equity_backtest_march2026.py for real 5-min backtests.")
print("!" * 70 + "\n")
if "--force" not in sys.argv:
    print("  Pass --force to run anyway.\n")
    sys.exit(1)

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

# ============================================================================
# CONSTANTS
# ============================================================================

# Nifty50 index futures
NIFTY_SYMBOL = "^NSENINF"  # NSE Nifty50 index (real futures would be NIFTY50 from broker)

STARTING_CAPITAL = 100_000  # ₹1 lakh
LOT_SIZE = 75  # 1 Nifty future lot = 75 units

# Nifty50 futures multiplier
MULTIPLIER = 1.0  # Index points × multiplier = P&L in rupees (approx 1:1 for Nifty)

# Risk management
RISK_PER_TRADE = 0.01  # 1% of capital per trade
BROKERAGE_PER_TRADE = 50  # ₹50 per round trip (realistic for Nifty)
SLIPPAGE_PTS = 5  # 5 points slippage per entry/exit

# ============================================================================
# FUNCTIONS
# ============================================================================

def get_intraday_data(symbol, date_str):
    """
    Fetch intraday 1-minute data for a specific date.

    Args:
        symbol: Yahoo Finance symbol
        date_str: Date as "YYYY-MM-DD"

    Returns:
        DataFrame with 1-min OHLCV
    """

    try:
        date_obj = pd.to_datetime(date_str)
        start = date_obj - timedelta(days=5)  # Buffer for data
        end = date_obj + timedelta(days=1)

        print(f"Fetching intraday data for {symbol} ({date_str})...")

        # yfinance doesn't directly support 1-min intraday for indices
        # We'll fetch daily and simulate based on typical intraday patterns
        df = yf.download(symbol, start=start, end=end, interval="1d", progress=False)

        if df is None or len(df) == 0:
            print(f"❌ No data available for {symbol} on {date_str}")
            return None

        # Since yfinance doesn't provide real 1-min for indices, simulate
        # Use historical volatility to generate realistic 1-minute candles
        print(f"⚠️ Note: Using simulated 1-min data (yfinance limitation)")

        return df

    except Exception as e:
        print(f"❌ Error fetching data: {str(e)}")
        return None


def backtest_orb_single_day(date_str, capital=STARTING_CAPITAL):
    """
    Backtest ORB strategy for a single day.

    Returns results as dictionary.
    """

    print("\n" + "="*80)
    print(f"ORB BACKTEST: {date_str}")
    print("="*80)

    # Fetch intraday data
    # For real implementation, this would come from NSE historical data
    # For this demo, we'll use recent Nifty50 data patterns

    date_obj = pd.to_datetime(date_str)

    # Get market data around this date
    start_date = date_obj - timedelta(days=30)
    end_date = date_obj + timedelta(days=1)

    try:
        df = yf.download("^NSENINF", start=start_date, end=end_date, interval="1d", progress=False)
    except:
        print(f"❌ Could not fetch Nifty50 data")
        return None

    # Check if we have data for the date
    if date_obj not in df.index:
        # Try to get closest date
        available_dates = df.index[df.index <= date_obj]
        if len(available_dates) == 0:
            print(f"❌ No data available for or before {date_str}")
            return None

        # Use the closest available date
        actual_date = available_dates[-1]
        print(f"⚠️ Using closest available date: {actual_date.date()}")
    else:
        actual_date = date_obj

    # Get price data for the day
    try:
        day_data = df.loc[actual_date]
        open_price = day_data['Open']
        high_price = day_data['High']
        low_price = day_data['Low']
        close_price = day_data['Close']
        volume = day_data['Volume']
    except:
        print(f"❌ Could not extract OHLCV data")
        return None

    print(f"\nNifty50 Index Data for {actual_date.date()}:")
    print(f"  Open:  {open_price:>10.2f}")
    print(f"  High:  {high_price:>10.2f}")
    print(f"  Low:   {low_price:>10.2f}")
    print(f"  Close: {close_price:>10.2f}")
    print(f"  Volume: {volume:>10,.0f}")

    # ORB LOGIC
    # In reality, we would:
    # 1. Open at 9:15 AM at market open
    # 2. Define range as High/Low from 9:15-9:45
    # 3. Trade breakouts from 9:45-10:15
    # 4. Set targets and stops

    # Since we only have daily data, we'll simulate based on daily range
    # Assumption: Daily high/low represents intraday extreme movements

    # For ORB simulation:
    # - Assume opening range was narrow (10% of daily range)
    # - Assume we got 1-2 breakout trades during the day

    opening_range_size = (high_price - low_price) * 0.10  # 10% of daily range

    trades = []
    running_capital = capital

    print(f"\nORB Simulation (Daily Range-based):")
    print(f"  Opening Range Size: ₹{opening_range_size:.2f}")

    # Trade 1: Breakout above high (if price moved up significantly)
    if high_price > open_price + opening_range_size:
        # Assume we entered at open + opening_range_size + slippage
        entry_price = open_price + opening_range_size + SLIPPAGE_PTS
        target_price = entry_price + opening_range_size  # Target = range size
        stop_price = open_price  # Stop at opening range low

        # Did we hit target or stop?
        if high_price >= target_price:
            # Hit target
            exit_price = target_price
            pnl_pts = target_price - entry_price
            pnl_rupees = pnl_pts * MULTIPLIER - BROKERAGE_PER_TRADE - SLIPPAGE_PTS

            trades.append({
                'type': 'LONG_BREAKOUT',
                'entry': entry_price,
                'exit': exit_price,
                'pnl_pts': pnl_pts,
                'pnl_rupees': pnl_rupees,
                'status': 'Target Hit'
            })

            print(f"\n  Trade 1 (LONG - Breakout Above):")
            print(f"    Entry: {entry_price:.2f}")
            print(f"    Target: {target_price:.2f}")
            print(f"    Stop: {stop_price:.2f}")
            print(f"    Result: Target Hit at {exit_price:.2f}")
            print(f"    P&L: ₹{pnl_rupees:+.2f}")

            running_capital += pnl_rupees

        elif low_price <= stop_price:
            # Hit stop
            exit_price = stop_price
            pnl_pts = exit_price - entry_price
            pnl_rupees = pnl_pts * MULTIPLIER - BROKERAGE_PER_TRADE - SLIPPAGE_PTS

            trades.append({
                'type': 'LONG_BREAKOUT',
                'entry': entry_price,
                'exit': exit_price,
                'pnl_pts': pnl_pts,
                'pnl_rupees': pnl_rupees,
                'status': 'Stop Hit'
            })

            print(f"\n  Trade 1 (LONG - Breakout Above):")
            print(f"    Entry: {entry_price:.2f}")
            print(f"    Target: {target_price:.2f}")
            print(f"    Stop: {stop_price:.2f}")
            print(f"    Result: Stop Hit at {exit_price:.2f}")
            print(f"    P&L: ₹{pnl_rupees:+.2f}")

            running_capital += pnl_rupees

    # Trade 2: Breakout below low (if price moved down significantly)
    if low_price < open_price - opening_range_size:
        # Assume we entered at open - opening_range_size - slippage
        entry_price = open_price - opening_range_size - SLIPPAGE_PTS
        target_price = entry_price - opening_range_size  # Target = range size down
        stop_price = open_price  # Stop at opening range high

        # Did we hit target or stop?
        if low_price <= target_price:
            # Hit target
            exit_price = target_price
            pnl_pts = entry_price - exit_price
            pnl_rupees = pnl_pts * MULTIPLIER - BROKERAGE_PER_TRADE - SLIPPAGE_PTS

            trades.append({
                'type': 'SHORT_BREAKOUT',
                'entry': entry_price,
                'exit': exit_price,
                'pnl_pts': pnl_pts,
                'pnl_rupees': pnl_rupees,
                'status': 'Target Hit'
            })

            print(f"\n  Trade 2 (SHORT - Breakout Below):")
            print(f"    Entry: {entry_price:.2f}")
            print(f"    Target: {target_price:.2f}")
            print(f"    Stop: {stop_price:.2f}")
            print(f"    Result: Target Hit at {exit_price:.2f}")
            print(f"    P&L: ₹{pnl_rupees:+.2f}")

            running_capital += pnl_rupees

        elif high_price >= stop_price:
            # Hit stop
            exit_price = stop_price
            pnl_pts = entry_price - exit_price
            pnl_rupees = pnl_pts * MULTIPLIER - BROKERAGE_PER_TRADE - SLIPPAGE_PTS

            trades.append({
                'type': 'SHORT_BREAKOUT',
                'entry': entry_price,
                'exit': exit_price,
                'pnl_pts': pnl_pts,
                'pnl_rupees': pnl_rupees,
                'status': 'Stop Hit'
            })

            print(f"\n  Trade 2 (SHORT - Breakout Below):")
            print(f"    Entry: {entry_price:.2f}")
            print(f"    Target: {target_price:.2f}")
            print(f"    Stop: {stop_price:.2f}")
            print(f"    Result: Stop Hit at {exit_price:.2f}")
            print(f"    P&L: ₹{pnl_rupees:+.2f}")

            running_capital += pnl_rupees

    # If no trades triggered
    if len(trades) == 0:
        print(f"\n  No ORB signals triggered today")
        print(f"  (Price didn't move >10% of daily range from open)")
        trades = [{
            'type': 'NO_SIGNAL',
            'pnl_rupees': 0,
            'status': 'No breakout'
        }]

    # Summary
    total_pnl = sum(t.get('pnl_rupees', 0) for t in trades)

    print("\n" + "-"*80)
    print("SUMMARY")
    print("-"*80)
    print(f"Starting Capital: ₹{capital:,.0f}")
    print(f"Trades: {len([t for t in trades if t['type'] != 'NO_SIGNAL'])}")
    print(f"Total P&L: ₹{total_pnl:+,.0f}")
    print(f"Final Capital: ₹{running_capital:,.0f}")
    print(f"Return: {(total_pnl / capital) * 100:+.2f}%")
    print("="*80)

    return {
        'date': actual_date.date(),
        'trades': trades,
        'starting_capital': capital,
        'total_pnl': total_pnl,
        'final_capital': running_capital,
        'return_pct': (total_pnl / capital) * 100,
        'num_trades': len([t for t in trades if t['type'] != 'NO_SIGNAL'])
    }


# ============================================================================
# MAIN
# ============================================================================

def main():
    """Run ORB backtest for April 10, 2026."""

    # Target date (user specified)
    backtest_date = "2026-04-10"
    capital = 100_000

    # Run backtest
    result = backtest_orb_single_day(backtest_date, capital=capital)

    if result:
        print(f"\n\n💰 RESULT FOR {backtest_date}:")
        print(f"   You would have earned: ₹{result['total_pnl']:+,.0f}")
        print(f"   Capital: ₹{capital:,} → ₹{result['final_capital']:,.0f}")
        print(f"   Return: {result['return_pct']:+.2f}%")


if __name__ == "__main__":
    main()
