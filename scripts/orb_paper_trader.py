#!/usr/bin/env python3
"""
Opening Range Breakout (ORB) Paper Trader - LIVE REAL-TIME

Monitors Nifty50 during market hours and executes ORB strategy on paper.

Usage:
    python3 scripts/orb_paper_trader.py

Logs all trades to: logs/orb_paper_trades_YYYY-MM-DD.json
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, time
from pathlib import Path
import time as time_module
import warnings

warnings.filterwarnings('ignore')

# ============================================================================
# CONSTANTS
# ============================================================================

NIFTY_SYMBOL = "^NSENINF"  # NSE Nifty50 index
MARKET_OPEN = time(9, 15)  # 9:15 AM
RANGE_END = time(9, 45)    # 9:45 AM
TRADE_END = time(15, 30)   # 3:30 PM market close
LOT_SIZE = 75
MULTIPLIER = 1.0
STARTING_CAPITAL = 100_000
SLIPPAGE_PTS = 5
BROKERAGE_PER_TRADE = 50

LOG_DIR = "logs"
Path(LOG_DIR).mkdir(exist_ok=True)

# ============================================================================
# PAPER TRADING STATE
# ============================================================================

class PaperTrade:
    def __init__(self):
        self.capital = STARTING_CAPITAL
        self.open_positions = []
        self.closed_trades = []
        self.daily_pnl = 0
        self.trades_today = 0

    def to_dict(self):
        return {
            'capital': self.capital,
            'open_positions': self.open_positions,
            'closed_trades': self.closed_trades,
            'daily_pnl': self.daily_pnl,
            'trades_today': self.trades_today,
            'timestamp': datetime.now().isoformat()
        }

# ============================================================================
# FUNCTIONS
# ============================================================================

def get_live_nifty_data(minutes=120):
    """
    Fetch latest Nifty50 1-minute data.
    yfinance historical data (best we can do without paid API).
    """
    try:
        end = datetime.now()
        start = end - timedelta(minutes=minutes+60)

        df = yf.download(NIFTY_SYMBOL, start=start.date(), end=(end + timedelta(days=1)).date(),
                         interval="1m", progress=False)

        if df is None or len(df) == 0:
            return None

        # Handle MultiIndex
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df.columns = [c.lower() for c in df.columns]

        # Flatten arrays if needed
        for col in ['open', 'high', 'low', 'close', 'volume']:
            if col in df.columns:
                if df[col].dtype == 'object':
                    df[col] = df[col].apply(lambda x: float(x[0]) if isinstance(x, np.ndarray) else float(x))

        return df[['open', 'high', 'low', 'close', 'volume']]

    except Exception as e:
        print(f"❌ Error fetching live data: {e}")
        return None

def calculate_opening_range(df_today):
    """
    Calculate opening range from 9:15-9:45 AM data.
    """
    if df_today is None or len(df_today) == 0:
        return None

    try:
        # Get first 30 minutes of data (9:15-9:45)
        range_data = df_today.iloc[:30]  # 30 1-min candles

        if len(range_data) < 10:
            return None

        opening_high = range_data['high'].max()
        opening_low = range_data['low'].min()
        range_size = opening_high - opening_low

        return {
            'high': opening_high,
            'low': opening_low,
            'size': range_size,
            'calculated_at': df_today.index[-1]
        }
    except Exception as e:
        print(f"❌ Error calculating opening range: {e}")
        return None

def check_breakout_signal(current_price, opening_range):
    """
    Check if current price breaks above or below opening range.
    Returns: 'LONG', 'SHORT', or None
    """
    if opening_range is None:
        return None

    high = opening_range['high']
    low = opening_range['low']

    if current_price > high + SLIPPAGE_PTS:
        return 'LONG'
    elif current_price < low - SLIPPAGE_PTS:
        return 'SHORT'
    else:
        return None

def simulate_trade(direction, entry_price, opening_range):
    """
    Simulate ORB trade parameters.
    Direction: 'LONG' or 'SHORT'
    """
    range_size = opening_range['size']

    if direction == 'LONG':
        target_price = entry_price + range_size
        stop_price = opening_range['low']
    else:  # SHORT
        target_price = entry_price - range_size
        stop_price = opening_range['high']

    return {
        'direction': direction,
        'entry_price': entry_price,
        'target_price': target_price,
        'stop_price': stop_price,
        'range_size': range_size
    }

def run_paper_trading_day():
    """
    Run paper trading for a single market day.
    """

    today = datetime.now().date()
    log_file = f"{LOG_DIR}/orb_paper_trades_{today}.json"

    print("\n" + "="*80)
    print(f"ORB PAPER TRADING - {today}")
    print("="*80)

    trader = PaperTrade()
    all_trades = []
    opening_range = None
    range_calculated_at = None

    while True:
        now = datetime.now().time()

        # Market closed, finalize day
        if now >= TRADE_END:
            break

        # Market not open yet
        if now < MARKET_OPEN:
            print(f"⏳ Waiting for market open (9:15 AM)... Current time: {now.strftime('%H:%M:%S')}")
            time_module.sleep(30)
            continue

        # Fetch live data
        df = get_live_nifty_data(minutes=120)
        if df is None:
            print(f"⏰ {now.strftime('%H:%M:%S')} - No data available, retrying...")
            time_module.sleep(30)
            continue

        current_price = df['close'].iloc[-1]
        if isinstance(current_price, np.ndarray):
            current_price = float(current_price[0])
        else:
            current_price = float(current_price)

        # Calculate opening range once at 9:45 AM
        if now >= RANGE_END and opening_range is None:
            opening_range = calculate_opening_range(df)
            range_calculated_at = now

            if opening_range:
                print(f"\n✅ {now.strftime('%H:%M:%S')} - OPENING RANGE CALCULATED")
                print(f"   High:  {opening_range['high']:.2f}")
                print(f"   Low:   {opening_range['low']:.2f}")
                print(f"   Size:  {opening_range['size']:.2f} points")
                print(f"   Current Price: {current_price:.2f}")
                print(f"   → Waiting for breakout between {opening_range['low']:.2f} and {opening_range['high']:.2f}...\n")

        # Check for breakout signals (after 9:45 AM)
        if opening_range and now >= RANGE_END:
            signal = check_breakout_signal(current_price, opening_range)

            if signal and len(all_trades) < 2:  # Max 2 trades per day (1 LONG, 1 SHORT)
                # Check we haven't already taken this signal
                existing_signal = next((t for t in all_trades if t['direction'] == signal), None)
                if not existing_signal:

                    trade_params = simulate_trade(signal, current_price, opening_range)
                    trade_params['entry_time'] = now.strftime('%H:%M:%S')
                    trade_params['entry_datetime'] = datetime.now().isoformat()

                    print(f"🔔 {now.strftime('%H:%M:%S')} - {signal} BREAKOUT SIGNAL!")
                    print(f"   Entry Price: {current_price:.2f}")
                    print(f"   Target: {trade_params['target_price']:.2f}")
                    print(f"   Stop: {trade_params['stop_price']:.2f}")

                    all_trades.append(trade_params)

        # Check for exits on existing trades
        for i, trade in enumerate(all_trades):
            if 'exit_price' in trade:
                continue  # Already closed

            # Check target hit
            if trade['direction'] == 'LONG' and current_price >= trade['target_price']:
                trade['exit_price'] = trade['target_price']
                trade['exit_time'] = now.strftime('%H:%M:%S')
                trade['exit_datetime'] = datetime.now().isoformat()
                trade['status'] = 'Target Hit'

                pnl_pts = trade['target_price'] - trade['entry_price']
                trade['pnl_points'] = pnl_pts
                trade['pnl_rupees'] = pnl_pts * MULTIPLIER - BROKERAGE_PER_TRADE

                print(f"\n✅ {now.strftime('%H:%M:%S')} - LONG TARGET HIT")
                print(f"   Exit Price: {trade['exit_price']:.2f}")
                print(f"   P&L: ₹{trade['pnl_rupees']:+,.0f}")

                trader.capital += trade['pnl_rupees']
                trader.closed_trades.append(trade)
                trader.daily_pnl += trade['pnl_rupees']
                trader.trades_today += 1

            elif trade['direction'] == 'SHORT' and current_price <= trade['target_price']:
                trade['exit_price'] = trade['target_price']
                trade['exit_time'] = now.strftime('%H:%M:%S')
                trade['exit_datetime'] = datetime.now().isoformat()
                trade['status'] = 'Target Hit'

                pnl_pts = trade['entry_price'] - trade['target_price']
                trade['pnl_points'] = pnl_pts
                trade['pnl_rupees'] = pnl_pts * MULTIPLIER - BROKERAGE_PER_TRADE

                print(f"\n✅ {now.strftime('%H:%M:%S')} - SHORT TARGET HIT")
                print(f"   Exit Price: {trade['exit_price']:.2f}")
                print(f"   P&L: ₹{trade['pnl_rupees']:+,.0f}")

                trader.capital += trade['pnl_rupees']
                trader.closed_trades.append(trade)
                trader.daily_pnl += trade['pnl_rupees']
                trader.trades_today += 1

            # Check stop hit
            elif trade['direction'] == 'LONG' and current_price <= trade['stop_price']:
                trade['exit_price'] = trade['stop_price']
                trade['exit_time'] = now.strftime('%H:%M:%S')
                trade['exit_datetime'] = datetime.now().isoformat()
                trade['status'] = 'Stop Hit'

                pnl_pts = trade['stop_price'] - trade['entry_price']
                trade['pnl_points'] = pnl_pts
                trade['pnl_rupees'] = pnl_pts * MULTIPLIER - BROKERAGE_PER_TRADE

                print(f"\n⛔ {now.strftime('%H:%M:%S')} - LONG STOP HIT")
                print(f"   Exit Price: {trade['exit_price']:.2f}")
                print(f"   P&L: ₹{trade['pnl_rupees']:+,.0f}")

                trader.capital += trade['pnl_rupees']
                trader.closed_trades.append(trade)
                trader.daily_pnl += trade['pnl_rupees']
                trader.trades_today += 1

            elif trade['direction'] == 'SHORT' and current_price >= trade['stop_price']:
                trade['exit_price'] = trade['stop_price']
                trade['exit_time'] = now.strftime('%H:%M:%S')
                trade['exit_datetime'] = datetime.now().isoformat()
                trade['status'] = 'Stop Hit'

                pnl_pts = trade['entry_price'] - trade['stop_price']
                trade['pnl_points'] = pnl_pts
                trade['pnl_rupees'] = pnl_pts * MULTIPLIER - BROKERAGE_PER_TRADE

                print(f"\n⛔ {now.strftime('%H:%M:%S')} - SHORT STOP HIT")
                print(f"   Exit Price: {trade['exit_price']:.2f}")
                print(f"   P&L: ₹{trade['pnl_rupees']:+,.0f}")

                trader.capital += trade['pnl_rupees']
                trader.closed_trades.append(trade)
                trader.daily_pnl += trade['pnl_rupees']
                trader.trades_today += 1

        # Print status every 5 minutes
        print(f"⏰ {now.strftime('%H:%M:%S')} - Current Nifty: {current_price:.2f} | Capital: ₹{trader.capital:,.0f} | Daily P&L: ₹{trader.daily_pnl:+,.0f}")

        time_module.sleep(60)  # Check every minute

    # Save results
    result = {
        'date': str(today),
        'starting_capital': STARTING_CAPITAL,
        'ending_capital': trader.capital,
        'daily_pnl': trader.daily_pnl,
        'return_pct': (trader.daily_pnl / STARTING_CAPITAL) * 100,
        'trades_completed': len(trader.closed_trades),
        'trades': trader.closed_trades,
        'open_positions': trader.open_positions,
        'timestamp': datetime.now().isoformat()
    }

    with open(log_file, 'w') as f:
        json.dump(result, f, indent=2)

    # Print daily summary
    print("\n" + "="*80)
    print(f"DAILY SUMMARY - {today}")
    print("="*80)
    print(f"Starting Capital: ₹{STARTING_CAPITAL:,.0f}")
    print(f"Ending Capital: ₹{trader.capital:,.0f}")
    print(f"Daily P&L: ₹{trader.daily_pnl:+,.0f}")
    print(f"Return: {(trader.daily_pnl / STARTING_CAPITAL) * 100:+.2f}%")
    print(f"Trades Completed: {len(trader.closed_trades)}")

    if trader.closed_trades:
        wins = [t for t in trader.closed_trades if t['pnl_rupees'] > 0]
        losses = [t for t in trader.closed_trades if t['pnl_rupees'] < 0]

        print(f"\nWins: {len(wins)}")
        print(f"Losses: {len(losses)}")
        print(f"Win Rate: {(len(wins) / len(trader.closed_trades) * 100):.1f}%")

        if wins:
            print(f"Avg Win: ₹{np.mean([t['pnl_rupees'] for t in wins]):,.0f}")
        if losses:
            print(f"Avg Loss: ₹{abs(np.mean([t['pnl_rupees'] for t in losses])):,.0f}")

    print(f"\nResults saved to: {log_file}")
    print("="*80 + "\n")

    return result

def main():
    """Run paper trading for 3 consecutive days."""

    print("\n" + "="*80)
    print("ORB PAPER TRADING - 3 DAY RUN")
    print("="*80)
    print(f"Capital: ₹{STARTING_CAPITAL:,}")
    print(f"Strategy: Opening Range Breakout (9:15-9:45 AM range)")
    print(f"Signals: Breakout above/below range (9:45-3:30 PM)")
    print(f"Targets: Range size from entry")
    print(f"Stops: Opposite end of range")
    print("="*80 + "\n")

    cumulative_pnl = 0
    daily_results = []

    for day in range(3):
        print(f"\n📅 DAY {day + 1} OF 3")
        result = run_paper_trading_day()
        daily_results.append(result)
        cumulative_pnl += result['daily_pnl']

        if day < 2:
            print(f"\nWaiting for next trading day...\n")
            time_module.sleep(3600)  # Wait 1 hour before next day

    # Print 3-day summary
    print("\n" + "="*80)
    print("3-DAY PAPER TRADING SUMMARY")
    print("="*80)

    total_trades = sum(r['trades_completed'] for r in daily_results)
    total_wins = sum(len([t for t in r['trades'] if t['pnl_rupees'] > 0]) for r in daily_results)

    print(f"\nStarting Capital: ₹{STARTING_CAPITAL:,.0f}")
    print(f"Cumulative P&L: ₹{cumulative_pnl:+,.0f}")
    print(f"Final Capital: ₹{STARTING_CAPITAL + cumulative_pnl:,.0f}")
    print(f"Total Return: {(cumulative_pnl / STARTING_CAPITAL) * 100:+.2f}%")
    print(f"\nTotal Trades: {total_trades}")
    print(f"Total Wins: {total_wins}")

    if total_trades > 0:
        print(f"Win Rate: {(total_wins / total_trades * 100):.1f}%")

    for i, result in enumerate(daily_results):
        print(f"\nDay {i+1}: ₹{result['daily_pnl']:+,.0f} ({result['return_pct']:+.2f}%) | {result['trades_completed']} trades")

    print("\n" + "="*80)

if __name__ == "__main__":
    main()
