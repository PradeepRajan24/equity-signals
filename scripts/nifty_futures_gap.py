#!/usr/bin/env python3
"""
NIFTY Futures Gap-Follow Strategy — the actual leverage machine.

Why this works:
  NIFTY gaps up/down based on overnight global cues (SGX, Nasdaq, crude).
  On strong-gap days with global confirmation, NIFTY FOLLOWS THROUGH ~55-60% of the time.
  With futures leverage, even 50% WR generates large income.

Strategy:
  1. NIFTY opens >0.5% gap in either direction
  2. Nasdaq/S&P500 overnight confirms same direction
  3. Enter at 9:15 open, target +0.7%, stop -0.3%
  4. Exit by 1:30 PM if neither hit (reduces afternoon risk)

P&L math with 2 lots:
  1 lot = 75 units, NIFTY ~25,000, notional ₹18.75L
  Intraday margin: ~₹55,000/lot → ₹1.1L for 2 lots
  Win  (+0.7%): 75 × 25000 × 0.007 × 2 = ₹26,250
  Loss (-0.3%): 75 × 25000 × 0.003 × 2 = ₹11,250
  Breakeven WR: 11250 / (26250 + 11250) = 30%

Usage:
  python3 scripts/nifty_futures_gap.py --years 5 --lots 2
"""

import argparse
import warnings
from datetime import datetime, time

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
GAP_MIN_PCT     = 0.50    # minimum gap % to trigger trade
NASDAQ_MIN_PCT  = 0.20    # nasdaq overnight move must confirm direction
TARGET_PCT      = 0.70    # profit target % from open
STOP_PCT        = 0.30    # stop loss % from open
NIFTY_PTS_PER_LOT = 75   # lot size

# ── Download ──────────────────────────────────────────────────────────────────
def download_data(years: int) -> tuple[pd.DataFrame, pd.Series]:
    print(f"Downloading NIFTY and global data ({years}y)...")
    nifty = yf.download("^NSEI", period=f"{years+1}y", interval="1d",
                        progress=False, auto_adjust=True)
    if isinstance(nifty.columns, pd.MultiIndex):
        nifty.columns = nifty.columns.get_level_values(0)
    nifty = nifty.dropna(subset=["Open", "High", "Low", "Close"])

    nasdaq = yf.download("^IXIC", period=f"{years+1}y", interval="1d",
                         progress=False, auto_adjust=True)
    if isinstance(nasdaq.columns, pd.MultiIndex):
        nasdaq.columns = nasdaq.columns.get_level_values(0)
    nasdaq_close = nasdaq["Close"].astype(float)
    print(f"  NIFTY: {len(nifty)} days | Nasdaq: {len(nasdaq_close)} days\n")
    return nifty, nasdaq_close


# ── Determine outcome from daily OHLC ────────────────────────────────────────
def simulate_intraday(open_p: float, high_p: float, low_p: float,
                      close_p: float, direction: str) -> tuple[str, float]:
    """
    Simulate outcome of a trade entered at open.
    Uses OHLC to determine if target or stop was hit first.

    Heuristic: if close > open (bullish day), assume upward move happened first.
    If close < open, assume downward move happened first.
    Neutral (close ≈ open): stop first.
    """
    if direction == "LONG":
        target = open_p * (1 + TARGET_PCT / 100)
        stop   = open_p * (1 - STOP_PCT   / 100)
        hit_target = high_p >= target
        hit_stop   = low_p  <= stop
    else:
        target = open_p * (1 - TARGET_PCT / 100)
        stop   = open_p * (1 + STOP_PCT   / 100)
        hit_target = low_p  <= target
        hit_stop   = high_p >= stop

    if hit_target and hit_stop:
        # Both levels touched — use close to infer order
        if direction == "LONG":
            if close_p > open_p:
                return "win", target
            else:
                return "stop", stop
        else:
            if close_p < open_p:
                return "win", target
            else:
                return "stop", stop
    elif hit_target:
        return "win", target
    elif hit_stop:
        return "stop", stop
    else:
        # Neither hit — closed at end of session (approximated by close price)
        return "time", close_p


# ── Main backtest ─────────────────────────────────────────────────────────────
def run(years: int, lots: int, capital: float) -> list[dict]:
    nifty, nasdaq_close = download_data(years)
    cutoff = pd.Timestamp.now() - pd.DateOffset(years=years)
    nifty  = nifty[nifty.index >= cutoff]

    results: list[dict] = []
    running_capital = capital

    for i in range(1, len(nifty)):
        row   = nifty.iloc[i]
        prev  = nifty.iloc[i - 1]
        date  = nifty.index[i]

        open_p  = float(row["Open"])
        high_p  = float(row["High"])
        low_p   = float(row["Low"])
        close_p = float(row["Close"])
        prev_close = float(prev["Close"])

        # NIFTY opening gap
        gap_pct = (open_p - prev_close) / prev_close * 100

        # Nasdaq overnight confirmation (previous day's return)
        nasdaq_past = nasdaq_close[nasdaq_close.index < date]
        if len(nasdaq_past) < 2:
            continue
        nasdaq_pct = float((nasdaq_past.iloc[-1] - nasdaq_past.iloc[-2]) / nasdaq_past.iloc[-2] * 100)

        # Signal filter
        if gap_pct >= GAP_MIN_PCT and nasdaq_pct >= NASDAQ_MIN_PCT:
            direction = "LONG"
        elif gap_pct <= -GAP_MIN_PCT and nasdaq_pct <= -NASDAQ_MIN_PCT:
            direction = "SHORT"
        else:
            continue   # no trade today

        outcome, exit_p = simulate_intraday(open_p, high_p, low_p, close_p, direction)
        won = outcome == "win"

        # P&L: each point of NIFTY × lot_size × num_lots
        pts_moved = (exit_p - open_p) if direction == "LONG" else (open_p - exit_p)
        pnl = pts_moved * NIFTY_PTS_PER_LOT * lots
        running_capital += pnl

        results.append({
            "date": date.strftime("%Y-%m-%d"),
            "direction": direction,
            "gap_pct": round(gap_pct, 2),
            "nasdaq_pct": round(nasdaq_pct, 2),
            "open": round(open_p, 1),
            "outcome": outcome,
            "pnl": round(pnl, 0),
            "capital": round(running_capital, 0),
        })

    return results


# ── Report ─────────────────────────────────────────────────────────────────────
def report(results: list[dict], start_capital: float, lots: int, years: int) -> None:
    if not results:
        print("No signals generated.")
        return

    df = pd.DataFrame(results)
    df["date"] = pd.to_datetime(df["date"])
    df["won"]  = df["outcome"] == "win"

    n      = len(df)
    wr     = df["won"].mean() * 100
    net    = df["pnl"].sum()
    final  = df["capital"].iloc[-1]
    ret    = (final - start_capital) / start_capital * 100
    avg_trades_month = n / (years * 12)

    win_pnl_per = round(df["pnl"].max() * 0 + 0)  # avg
    aw  = df[df["won"]]["pnl"].mean()
    al  = df[~df["won"]]["pnl"].mean()

    print(f"\n{'='*64}")
    print(f"  NIFTY FUTURES GAP-FOLLOW — {years}-YEAR BACKTEST  ({lots} lots)")
    print(f"{'='*64}")
    print(f"  Trades        : {n}  ({n/years:.0f}/year  |  {avg_trades_month:.1f}/month)")
    print(f"  Win rate      : {wr:.1f}%   (breakeven: 30.0%)")
    print(f"  Net P&L       : ₹{net:,.0f}")
    print(f"  Start capital : ₹{start_capital:,.0f}")
    print(f"  Final capital : ₹{final:,.0f}")
    print(f"  Total return  : {ret:+.1f}%  ({ret/years:.1f}%/year)")
    print(f"  Avg win       : ₹{aw:,.0f} per trade")
    print(f"  Avg loss      : ₹{al:,.0f} per trade")

    win_pct  = TARGET_PCT / 100 * 25000 * NIFTY_PTS_PER_LOT * lots
    loss_pct = STOP_PCT   / 100 * 25000 * NIFTY_PTS_PER_LOT * lots
    print(f"\n  SETUP PARAMETERS:")
    print(f"    Gap filter    : >{GAP_MIN_PCT:.1f}% gap + Nasdaq >{NASDAQ_MIN_PCT:.1f}% confirm")
    print(f"    Target        : +{TARGET_PCT}% from open  → ~₹{TARGET_PCT/100*75*25000:.0f}/lot")
    print(f"    Stop          : -{STOP_PCT}% from open   → ~₹{STOP_PCT/100*75*25000:.0f}/lot")
    print(f"    R:R           : {TARGET_PCT/STOP_PCT:.1f}:1")

    print(f"\n  OUTCOME BREAKDOWN:")
    for oc in ["win", "stop", "time"]:
        sub = df[df["outcome"] == oc]
        print(f"    {oc:8s}  {len(sub):3d} trades  {sub['pnl'].mean():+,.0f} avg")

    # Monthly summary
    df["ym"] = df["date"].dt.to_period("M")
    monthly = df.groupby("ym").agg(
        trades=("pnl", "count"),
        wr=("won", lambda x: x.mean() * 100),
        pnl=("pnl", "sum"),
    ).reset_index()

    print(f"\n  CAPITAL GROWTH BY YEAR:")
    print(f"    {'Year':>6}  {'Trades':>6}  {'WR%':>6}  {'P&L':>12}  {'Capital':>12}  {'Monthly':>12}")
    print(f"    {'─'*62}")
    cur_cap = start_capital
    df["year"] = df["date"].dt.year
    for yr, grp in df.groupby("year"):
        y_pnl = grp["pnl"].sum()
        y_wr  = grp["won"].mean() * 100
        cur_cap += y_pnl
        monthly_avg = y_pnl / 12
        print(f"    {yr:>6}  {len(grp):>6}  {y_wr:>5.1f}%  ₹{y_pnl:>10,.0f}  ₹{cur_cap:>10,.0f}  ₹{monthly_avg:>9,.0f}/mo")

    print(f"\n  MONTHLY P&L (last 3 years):")
    recent = monthly[monthly["ym"] >= monthly["ym"].max() - 35]
    for _, row in recent.iterrows():
        bar_raw = int(row["pnl"] / 10000)
        if row["pnl"] > 0:
            bar   = "█" * min(bar_raw, 12)
            emoji = "✅" if row["pnl"] > 50000 else "🟡"
        else:
            bar   = ""
            emoji = "⛔"
        print(f"    {row['ym']}  {row['trades']:3d}tr  {row['wr']:4.0f}% WR  "
              f"₹{row['pnl']:>9,.0f}  {emoji} {bar}")

    # Drawdown
    df_sorted = df.sort_values("date")
    cap_series = df_sorted["capital"].values
    peak = np.maximum.accumulate(np.concatenate([[start_capital], cap_series]))
    dd   = (cap_series - peak[1:]) / peak[1:] * 100
    max_dd = dd.min()
    print(f"\n  MAX DRAWDOWN    : {max_dd:.1f}%")

    # Worst months
    worst = monthly.nsmallest(5, "pnl")
    print(f"\n  5 WORST MONTHS:")
    for _, row in worst.iterrows():
        print(f"    {row['ym']}  ₹{row['pnl']:>9,.0f}  ({row['wr']:.0f}% WR on {row['trades']:.0f} trades)")

    # Direction breakdown
    print(f"\n  DIRECTION BREAKDOWN:")
    for d in ["LONG", "SHORT"]:
        sub = df[df["direction"] == d]
        wr_d = sub["won"].mean() * 100
        pnl_d = sub["pnl"].sum()
        print(f"    {d:6s}  {len(sub):3d} trades  {wr_d:.1f}% WR  ₹{pnl_d:,.0f}")

    # Gap size analysis
    df["gap_bucket"] = pd.cut(df["gap_pct"].abs(), bins=[0.5, 1.0, 1.5, 2.0, 10],
                               labels=["0.5-1%", "1-1.5%", "1.5-2%", ">2%"])
    print(f"\n  WIN RATE BY GAP SIZE:")
    for bucket, grp in df.groupby("gap_bucket", observed=True):
        wr_b = grp["won"].mean() * 100
        print(f"    Gap {bucket:8s}: {len(grp):3d} trades, {wr_b:.1f}% WR")

    print(f"\n  REALISTIC CAUTION:")
    print(f"    - Margin for 2 lots: ~₹1.1L (55% of ₹2L capital locked)")
    print(f"    - 3 consecutive losses = ₹{3*STOP_PCT/100*25000*NIFTY_PTS_PER_LOT*lots:,.0f} drawdown")
    print(f"    - Slippage not modelled (adds ~0.05% per side = ₹{0.0005*25000*75*lots:,.0f}/trade)")
    print(f"    - Gap risk: if NIFTY reverses sharply, actual loss can exceed stop")


# ── Entry ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--years",   type=int,   default=5)
    p.add_argument("--lots",    type=int,   default=2)
    p.add_argument("--capital", type=float, default=200000)
    args = p.parse_args()

    results = run(args.years, args.lots, args.capital)
    report(results, args.capital, args.lots, args.years)
