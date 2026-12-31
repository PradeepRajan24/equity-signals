#!/usr/bin/env python3
"""
ORB Strategy: Detailed Month-by-Month Analysis
Analyzes each trading day to understand what worked and what didn't.
"""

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

NIFTY_SYMBOL = "^NSEI"
STARTING_CAPITAL = 100_000
BROKERAGE_PER_TRADE = 50
SLIPPAGE_PTS = 5

# ============================================================================
# FUNCTIONS
# ============================================================================

def analyze_orb_month_detailed(year, month):
    """
    Analyze ORB strategy with detailed daily breakdown.
    """

    print(f"\n{'='*100}")
    print(f"DETAILED ANALYSIS: {month:02d}/{year}")
    print(f"{'='*100}")

    # Get all trading days in the month
    if month == 12:
        end_date = datetime(year + 1, 1, 1) - timedelta(days=1)
    else:
        end_date = datetime(year, month + 1, 1) - timedelta(days=1)

    start_date = datetime(year, month, 1)

    try:
        df = yf.download(NIFTY_SYMBOL, start=start_date, end=end_date + timedelta(days=1),
                         interval="1d", progress=False)
    except Exception as e:
        print(f"❌ Error fetching data: {e}")
        return None

    if df is None or len(df) == 0:
        print(f"❌ No data available")
        return None

    # Handle MultiIndex columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.columns = [c.lower() if isinstance(c, str) else str(c).lower() for c in df.columns]

    # Flatten if needed
    for col in ['open', 'high', 'low', 'close', 'volume']:
        if col in df.columns and df[col].dtype == 'object':
            df[col] = df[col].apply(lambda x: float(x[0]) if isinstance(x, np.ndarray) else float(x))

    # Filter to trading days only
    df = df[df.index.weekday < 5]

    # Daily breakdown
    daily_results = []
    capital = STARTING_CAPITAL

    print(f"\n{'Date':<12} {'Range':<15} {'Daily H/L':<15} {'# Trades':<10} {'Daily P&L':<15} {'Win Rate':<12} {'Capital':<15}")
    print("-" * 100)

    for idx, (date, row) in enumerate(df.iterrows()):
        open_price = float(row['open'])
        high_price = float(row['high'])
        low_price = float(row['low'])
        close_price = float(row['close'])
        volume = float(row['volume']) if 'volume' in df.columns else 0

        # Simulate opening range (10% of daily range)
        daily_range = high_price - low_price
        opening_range_size = daily_range * 0.10
        range_high = open_price + opening_range_size / 2
        range_low = open_price - opening_range_size / 2

        # Track trades for this day
        day_trades = []

        # Trade 1: Long breakout
        if high_price > range_high + opening_range_size:
            entry_price = range_high + SLIPPAGE_PTS
            target_price = entry_price + opening_range_size
            stop_price = range_low

            if high_price >= target_price:
                exit_price = target_price
                pnl_pts = target_price - entry_price
                pnl_rupees = pnl_pts - BROKERAGE_PER_TRADE - SLIPPAGE_PTS
                status = 'Target'
            elif low_price <= stop_price:
                exit_price = stop_price
                pnl_pts = exit_price - entry_price
                pnl_rupees = pnl_pts - BROKERAGE_PER_TRADE - SLIPPAGE_PTS
                status = 'Stop'
            else:
                exit_price = close_price
                pnl_pts = exit_price - entry_price
                pnl_rupees = pnl_pts - BROKERAGE_PER_TRADE - SLIPPAGE_PTS
                status = 'EOD'

            day_trades.append({
                'type': 'LONG',
                'entry': entry_price,
                'exit': exit_price,
                'pnl': pnl_rupees,
                'status': status
            })

        # Trade 2: Short breakout
        if low_price < range_low - opening_range_size:
            entry_price = range_low - SLIPPAGE_PTS
            target_price = entry_price - opening_range_size
            stop_price = range_high

            if low_price <= target_price:
                exit_price = target_price
                pnl_pts = entry_price - exit_price
                pnl_rupees = pnl_pts - BROKERAGE_PER_TRADE - SLIPPAGE_PTS
                status = 'Target'
            elif high_price >= stop_price:
                exit_price = stop_price
                pnl_pts = entry_price - exit_price
                pnl_rupees = pnl_pts - BROKERAGE_PER_TRADE - SLIPPAGE_PTS
                status = 'Stop'
            else:
                exit_price = close_price
                pnl_pts = entry_price - exit_price
                pnl_rupees = pnl_pts - BROKERAGE_PER_TRADE - SLIPPAGE_PTS
                status = 'EOD'

            day_trades.append({
                'type': 'SHORT',
                'entry': entry_price,
                'exit': exit_price,
                'pnl': pnl_rupees,
                'status': status
            })

        # Calculate daily P&L
        daily_pnl = sum(t['pnl'] for t in day_trades)
        num_trades = len(day_trades)
        wins = sum(1 for t in day_trades if t['pnl'] > 0)
        win_rate = (wins / num_trades * 100) if num_trades > 0 else 0

        capital += daily_pnl

        daily_results.append({
            'date': date.date(),
            'range_size': opening_range_size,
            'daily_range': daily_range,
            'high': high_price,
            'low': low_price,
            'num_trades': num_trades,
            'daily_pnl': daily_pnl,
            'win_rate': win_rate,
            'trades': day_trades,
            'volume': volume
        })

        # Print daily row
        range_str = f"{opening_range_size:.1f}pts"
        daily_range_str = f"{low_price:.0f}-{high_price:.0f}"
        pnl_str = f"₹{daily_pnl:+,.0f}"
        wr_str = f"{win_rate:.0f}%" if num_trades > 0 else "N/A"

        print(f"{str(date.date()):<12} {range_str:<15} {daily_range_str:<15} {num_trades:<10} {pnl_str:<15} {wr_str:<12} ₹{capital:,.0f}")

    # Monthly summary
    print("\n" + "="*100)
    print("MONTHLY SUMMARY")
    print("="*100)

    total_trades = sum(d['num_trades'] for d in daily_results)
    total_pnl = sum(d['daily_pnl'] for d in daily_results)
    profitable_days = sum(1 for d in daily_results if d['daily_pnl'] > 0)
    trading_days = len(daily_results)

    all_trades = []
    for day in daily_results:
        all_trades.extend(day['trades'])

    if all_trades:
        pnls = [t['pnl'] for t in all_trades]
        total_wins = sum(1 for p in pnls if p > 0)
        total_losses = sum(1 for p in pnls if p < 0)
        win_rate = total_wins / len(pnls) if len(pnls) > 0 else 0
        avg_win = np.mean([p for p in pnls if p > 0]) if total_wins > 0 else 0
        avg_loss = np.mean([p for p in pnls if p < 0]) if total_losses > 0 else 0
        best_trade = max(pnls)
        worst_trade = min(pnls)
    else:
        total_wins = 0
        total_losses = 0
        win_rate = 0
        avg_win = 0
        avg_loss = 0
        best_trade = 0
        worst_trade = 0

    print(f"\nTrading Days: {trading_days}")
    print(f"Profitable Days: {profitable_days} ({profitable_days/trading_days*100:.1f}%)")
    print(f"Total Trades: {total_trades}")
    print(f"Total Wins: {total_wins} | Losses: {total_losses}")
    print(f"Win Rate: {win_rate*100:.1f}%")
    print(f"Avg Win: ₹{avg_win:+,.0f}")
    print(f"Avg Loss: ₹{avg_loss:+,.0f}")
    print(f"Best Trade: ₹{best_trade:+,.0f}")
    print(f"Worst Trade: ₹{worst_trade:+,.0f}")
    print(f"\nTotal Monthly P&L: ₹{total_pnl:+,.0f}")
    print(f"Final Capital: ₹{capital:,.0f}")
    print(f"Return: {(total_pnl/STARTING_CAPITAL)*100:+.2f}%")

    # Market analysis
    print("\n" + "="*100)
    print("MARKET ANALYSIS")
    print("="*100)

    avg_range = np.mean([d['range_size'] for d in daily_results])
    avg_daily_range = np.mean([d['daily_range'] for d in daily_results])
    avg_volume = np.mean([d['volume'] for d in daily_results])

    # Trend analysis
    opens = [d['daily_range'] for d in daily_results]  # Using as proxy
    close_prices = [daily_results[i]['daily_range'] for i in range(len(daily_results))]

    first_5_days = [d['daily_range'] for d in daily_results[:5]]
    last_5_days = [d['daily_range'] for d in daily_results[-5:]]

    print(f"\nAvg Opening Range Size: {avg_range:.1f} points")
    print(f"Avg Daily Range: {avg_daily_range:.1f} points")
    print(f"Avg Daily Volume: {avg_volume/1e7:.2f}M")

    print(f"\nFirst 5 days avg range: {np.mean(first_5_days):.1f}pts")
    print(f"Last 5 days avg range: {np.mean(last_5_days):.1f}pts")

    if np.mean(last_5_days) > np.mean(first_5_days):
        print(f"Trend: INCREASING volatility (expanding ranges)")
    else:
        print(f"Trend: DECREASING volatility (contracting ranges)")

    # Days with breakout signals
    days_with_signals = sum(1 for d in daily_results if d['num_trades'] > 0)
    print(f"\nDays with ORB Signals: {days_with_signals}/{trading_days} ({days_with_signals/trading_days*100:.1f}%)")

    return {
        'month': f"{month:02d}/{year}",
        'trading_days': trading_days,
        'profitable_days': profitable_days,
        'total_trades': total_trades,
        'total_wins': total_wins,
        'total_losses': total_losses,
        'win_rate': win_rate,
        'total_pnl': total_pnl,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'best_trade': best_trade,
        'worst_trade': worst_trade,
        'final_capital': capital,
        'return_pct': (total_pnl/STARTING_CAPITAL)*100,
        'avg_range': avg_range,
        'avg_daily_range': avg_daily_range,
        'days_with_signals': days_with_signals
    }

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "="*100)
    print("ORB STRATEGY: DETAILED MONTH-BY-MONTH ANALYSIS")
    print("="*100)

    months = [
        (2024, 12),  # December 2024
        (2025, 1),   # January 2025
        (2025, 2),   # February 2025
        (2025, 3),   # March 2025
    ]

    results = []

    for year, month in months:
        result = analyze_orb_month_detailed(year, month)
        if result:
            results.append(result)

    # Final comparison table
    print("\n\n" + "="*100)
    print("MONTH-BY-MONTH COMPARISON")
    print("="*100)

    if results:
        results_df = pd.DataFrame(results)
        print("\n" + results_df[['month', 'trading_days', 'profitable_days', 'total_trades', 'win_rate', 'total_pnl', 'return_pct', 'avg_range']].to_string(index=False))

    print("\n" + "="*100)

if __name__ == "__main__":
    main()
