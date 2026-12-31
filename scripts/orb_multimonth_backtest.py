#!/usr/bin/env python3
"""
⛔ DEPRECATED — DO NOT USE FOR DECISIONS
=========================================
This script SIMULATES intraday ORB from DAILY candles (opening range assumed
to be 10% of daily range). Results are statistically meaningless.

Use scripts/orb_equity_backtest_march2026.py instead (real 5-min candles).
Kept only for historical reference.
=========================================

ORB Strategy: Multi-Month Backtest
December 2025 → January 2026 → February 2026 → March 2026

Validates if ORB strategy is consistently profitable across different market conditions.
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

NIFTY_SYMBOL = "^NSEI"  # NSE Nifty50 index (yfinance compatible)
STARTING_CAPITAL = 100_000
LOT_SIZE = 75
MULTIPLIER = 1.0
BROKERAGE_PER_TRADE = 50
SLIPPAGE_PTS = 5

# ============================================================================
# FUNCTIONS
# ============================================================================

def backtest_orb_month(year, month):
    """
    Backtest ORB strategy for entire month.

    Returns:
        dict with monthly stats
    """

    print(f"\n{'='*80}")
    print(f"ORB BACKTEST: {month:02d}/{year}")
    print(f"{'='*80}")

    # Get all trading days in the month
    if month == 12:
        end_date = datetime(year + 1, 1, 1) - timedelta(days=1)
    else:
        end_date = datetime(year, month + 1, 1) - timedelta(days=1)

    start_date = datetime(year, month, 1)

    print(f"Period: {start_date.date()} to {end_date.date()}")

    try:
        # Fetch daily data for the month
        df = yf.download(NIFTY_SYMBOL, start=start_date, end=end_date + timedelta(days=1),
                         interval="1d", progress=False)
    except Exception as e:
        print(f"❌ Error fetching data: {e}")
        return None

    if df is None or len(df) == 0:
        print(f"❌ No data available for {month:02d}/{year}")
        return None

    # Handle MultiIndex columns
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Normalize column names
    df.columns = [c.lower() if isinstance(c, str) else str(c).lower() for c in df.columns]

    # Flatten if needed
    for col in ['open', 'high', 'low', 'close', 'volume']:
        if col in df.columns and df[col].dtype == 'object':
            df[col] = df[col].apply(lambda x: float(x[0]) if isinstance(x, np.ndarray) else float(x))

    # Filter to trading days only (exclude weekends)
    df = df[df.index.weekday < 5]

    trading_days = len(df)
    print(f"Trading Days: {trading_days}")

    # ORB LOGIC
    # For daily data, we'll use daily high/low as proxy for intraday range
    # Assumption: Opening range = 10% of daily range (conservative)

    trades = []
    running_capital = STARTING_CAPITAL

    for idx, (date, row) in enumerate(df.iterrows()):
        open_price = row['open']
        high_price = row['high']
        low_price = row['low']
        close_price = row['close']

        # Flatten if arrays
        if isinstance(open_price, np.ndarray):
            open_price = float(open_price[0])
        if isinstance(high_price, np.ndarray):
            high_price = float(high_price[0])
        if isinstance(low_price, np.ndarray):
            low_price = float(low_price[0])
        if isinstance(close_price, np.ndarray):
            close_price = float(close_price[0])

        open_price = float(open_price)
        high_price = float(high_price)
        low_price = float(low_price)
        close_price = float(close_price)

        # Simulate opening range (10% of daily range)
        opening_range_size = (high_price - low_price) * 0.10
        range_high = open_price + opening_range_size / 2
        range_low = open_price - opening_range_size / 2

        # Trade 1: Long breakout above range
        if high_price > range_high + opening_range_size:
            entry_price = range_high + SLIPPAGE_PTS
            target_price = entry_price + opening_range_size
            stop_price = range_low

            if high_price >= target_price:
                exit_price = target_price
                pnl_pts = target_price - entry_price
                pnl_rupees = pnl_pts * MULTIPLIER - BROKERAGE_PER_TRADE - SLIPPAGE_PTS
                status = 'Target Hit'
            elif low_price <= stop_price:
                exit_price = stop_price
                pnl_pts = exit_price - entry_price
                pnl_rupees = pnl_pts * MULTIPLIER - BROKERAGE_PER_TRADE - SLIPPAGE_PTS
                status = 'Stop Hit'
            else:
                exit_price = close_price
                pnl_pts = exit_price - entry_price
                pnl_rupees = pnl_pts * MULTIPLIER - BROKERAGE_PER_TRADE - SLIPPAGE_PTS
                status = 'End of Day'

            trades.append({
                'date': date.date(),
                'type': 'LONG',
                'entry': entry_price,
                'exit': exit_price,
                'pnl_pts': pnl_pts,
                'pnl_rupees': pnl_rupees,
                'status': status
            })

            running_capital += pnl_rupees

        # Trade 2: Short breakout below range
        if low_price < range_low - opening_range_size:
            entry_price = range_low - SLIPPAGE_PTS
            target_price = entry_price - opening_range_size
            stop_price = range_high

            if low_price <= target_price:
                exit_price = target_price
                pnl_pts = entry_price - exit_price
                pnl_rupees = pnl_pts * MULTIPLIER - BROKERAGE_PER_TRADE - SLIPPAGE_PTS
                status = 'Target Hit'
            elif high_price >= stop_price:
                exit_price = stop_price
                pnl_pts = entry_price - exit_price
                pnl_rupees = pnl_pts * MULTIPLIER - BROKERAGE_PER_TRADE - SLIPPAGE_PTS
                status = 'Stop Hit'
            else:
                exit_price = close_price
                pnl_pts = entry_price - exit_price
                pnl_rupees = pnl_pts * MULTIPLIER - BROKERAGE_PER_TRADE - SLIPPAGE_PTS
                status = 'End of Day'

            trades.append({
                'date': date.date(),
                'type': 'SHORT',
                'entry': entry_price,
                'exit': exit_price,
                'pnl_pts': pnl_pts,
                'pnl_rupees': pnl_rupees,
                'status': status
            })

            running_capital += pnl_rupees

    # Calculate statistics
    if len(trades) == 0:
        print(f"\n❌ No trades triggered")
        return {
            'month': f"{month:02d}/{year}",
            'trading_days': trading_days,
            'num_trades': 0,
            'winning_trades': 0,
            'losing_trades': 0,
            'win_rate': 0,
            'total_pnl': 0,
            'avg_win': 0,
            'avg_loss': 0,
            'best_trade': 0,
            'worst_trade': 0,
            'final_capital': STARTING_CAPITAL,
            'return_pct': 0
        }

    trades_df = pd.DataFrame(trades)
    pnls = trades_df['pnl_rupees'].values

    total_pnl = pnls.sum()
    wins = (pnls > 0).sum()
    losses = (pnls < 0).sum()
    win_rate = wins / len(pnls) if len(pnls) > 0 else 0

    avg_win = pnls[pnls > 0].mean() if wins > 0 else 0
    avg_loss = pnls[pnls < 0].mean() if losses > 0 else 0
    best_trade = pnls.max()
    worst_trade = pnls.min()

    # Print summary
    print(f"\n📊 RESULTS:")
    print(f"  Trades: {len(trades)}")
    print(f"  Wins: {wins} | Losses: {losses}")
    print(f"  Win Rate: {win_rate*100:.1f}%")
    print(f"  Total P&L: ₹{total_pnl:+,.0f}")
    print(f"  Avg Win: ₹{avg_win:+,.0f}")
    print(f"  Avg Loss: ₹{avg_loss:+,.0f}")
    print(f"  Best Trade: ₹{best_trade:+,.0f}")
    print(f"  Worst Trade: ₹{worst_trade:+,.0f}")
    print(f"  Final Capital: ₹{running_capital:,.0f}")
    print(f"  Return: {(total_pnl/STARTING_CAPITAL)*100:+.2f}%")

    return {
        'month': f"{month:02d}/{year}",
        'trading_days': trading_days,
        'num_trades': len(trades),
        'winning_trades': wins,
        'losing_trades': losses,
        'win_rate': win_rate,
        'total_pnl': total_pnl,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'best_trade': best_trade,
        'worst_trade': worst_trade,
        'final_capital': running_capital,
        'return_pct': (total_pnl / STARTING_CAPITAL) * 100
    }

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "="*80)
    print("ORB STRATEGY: 4-MONTH BACKTEST")
    print("December 2024 → January 2025 → February 2025 → March 2025")
    print("="*80)

    results = []

    # Run backtests
    months = [
        (2024, 12),  # December 2024
        (2025, 1),   # January 2025
        (2025, 2),   # February 2025
        (2025, 3),   # March 2025
    ]

    for year, month in months:
        result = backtest_orb_month(year, month)
        if result:
            results.append(result)

    # Print summary table
    print("\n" + "="*80)
    print("4-MONTH SUMMARY")
    print("="*80)

    if not results:
        print("❌ No results to display")
        return

    results_df = pd.DataFrame(results)

    print("\n" + results_df.to_string(index=False))

    # Calculate totals
    print("\n" + "-"*80)
    print("AGGREGATE STATISTICS")
    print("-"*80)

    total_trading_days = results_df['trading_days'].sum()
    total_trades = results_df['num_trades'].sum()
    total_wins = results_df['winning_trades'].sum()
    total_losses = results_df['losing_trades'].sum()
    total_pnl = results_df['total_pnl'].sum()
    overall_win_rate = total_wins / total_trades if total_trades > 0 else 0

    print(f"\nTotal Trading Days: {total_trading_days}")
    print(f"Total Trades: {total_trades}")
    print(f"Total Wins: {total_wins}")
    print(f"Total Losses: {total_losses}")
    print(f"Overall Win Rate: {overall_win_rate*100:.1f}%")
    print(f"\nCumulative P&L: ₹{total_pnl:+,.0f}")
    print(f"Cumulative Return: {(total_pnl/(STARTING_CAPITAL*4))*100:+.2f}% per month avg")
    print(f"Final Capital (after 4 months): ₹{STARTING_CAPITAL + total_pnl:,.0f}")

    # Monthly average
    monthly_avg = total_pnl / 4
    print(f"\nAverage Monthly P&L: ₹{monthly_avg:+,.0f}")
    print(f"Avg Monthly Return: {(monthly_avg/STARTING_CAPITAL)*100:+.2f}%")

    # Target analysis
    target_monthly = 60_000
    target_4month = target_monthly * 4
    gap = total_pnl - target_4month

    print(f"\n📈 TARGET ANALYSIS (₹60k/month):")
    print(f"  4-Month Target: ₹{target_4month:,}")
    print(f"  4-Month Actual: ₹{total_pnl:+,.0f}")
    print(f"  Gap: ₹{gap:+,.0f}")

    if gap >= 0:
        print(f"  ✅ EXCEEDED TARGET by ₹{gap:,.0f}")
    else:
        print(f"  ⚠️  BELOW TARGET by ₹{abs(gap):,.0f}")

    print("\n" + "="*80)

if __name__ == "__main__":
    main()
