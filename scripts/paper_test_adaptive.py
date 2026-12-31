#!/usr/bin/env python3
"""
Paper-test the Adaptive Signal Engine on 2 years of historical data.
Simulates the full learning loop day-by-day:
  - Generate NR7 signals each day (using only past data)
  - Enter positions, track to target/stop/max-hold
  - After each close, update learned weights
  - Show if learning improved performance over time

Usage:
  python3 scripts/paper_test_adaptive.py
  python3 scripts/paper_test_adaptive.py --years 2 --capital 200000
"""

import argparse
import warnings
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ── Config ────────────────────────────────────────────────────────────────────
CAPITAL       = 200_000
RISK_PER_TRADE= 2_000
ATR_STOP      = 1.5
ATR_TARGET    = 5.0
MAX_HOLD      = 20
NR7_WINDOW    = 7
ATR_PERIOD    = 14
LOOKBACK      = 40          # days needed before first signal
BROKERAGE     = 40          # ₹ per trade (entry + exit combined)
LEARN_ALPHA   = 0.3
CUE_MIN       = 0.5
MAX_CONCURRENT= 5

WATCHLIST = [
    "BPCL","HINDPETRO","IOC",
    "VEDL","HINDALCO","NMDC","TATASTEEL",
    "CANBK","SBIN","BANKBARODA",
    "HEXT","WIPRO","INFY","HCLTECH",
    "DLF","ADANIPORTS",
    "DRREDDY","SUNPHARMA","CIPLA",
    "HINDUNILVR","ITC","DABUR",
    "NTPC","TATAPOWER","ADANIGREEN",
    "MPHASIS","COFORGE",
]

SECTOR_MAP = {
    "BPCL":"omc","HINDPETRO":"omc","IOC":"omc",
    "VEDL":"metals","HINDALCO":"metals","NMDC":"metals","TATASTEEL":"metals",
    "CANBK":"banks","SBIN":"banks","BANKBARODA":"banks",
    "HEXT":"it","WIPRO":"it","INFY":"it","HCLTECH":"it",
    "DLF":"infra","ADANIPORTS":"infra",
    "DRREDDY":"pharma","SUNPHARMA":"pharma","CIPLA":"pharma",
    "HINDUNILVR":"fmcg","ITC":"fmcg","DABUR":"fmcg",
    "NTPC":"power","TATAPOWER":"power","ADANIGREEN":"power",
    "MPHASIS":"semis","COFORGE":"semis",
}

STOCK_CUES = {
    "BPCL":[("crude",-1),("nifty_prev",+1)],
    "HINDPETRO":[("crude",-1),("nifty_prev",+1)],
    "IOC":[("crude",-1),("nifty_prev",+1)],
    "VEDL":[("aluminum",+1),("copper",+1),("dxy",-1)],
    "HINDALCO":[("aluminum",+1),("copper",+1)],
    "NMDC":[("copper",+1),("nifty_prev",+1)],
    "TATASTEEL":[("copper",+1),("nifty_prev",+1)],
    "CANBK":[("nifty_prev",+1)],
    "SBIN":[("nifty_prev",+1)],
    "BANKBARODA":[("nifty_prev",+1)],
    "HEXT":[("nasdaq",+1),("dxy",-1)],
    "WIPRO":[("nasdaq",+1),("dxy",-1)],
    "INFY":[("nasdaq",+1),("dxy",-1)],
    "HCLTECH":[("nasdaq",+1),("dxy",-1)],
    "DLF":[("nifty_prev",+1)],
    "ADANIPORTS":[("nifty_prev",+1)],
    "DRREDDY":[("nasdaq",+1)],
    "SUNPHARMA":[("nasdaq",+1)],
    "CIPLA":[("nasdaq",+1)],
    "HINDUNILVR":[("nasdaq",+1),("dxy",-1)],
    "ITC":[("nasdaq",+1)],
    "DABUR":[("nasdaq",+1)],
    "NTPC":[("nifty_prev",+1)],
    "TATAPOWER":[("nifty_prev",+1)],
    "ADANIGREEN":[("nifty_prev",+1)],
    "MPHASIS":[("nasdaq",+1),("sox",+1)],
    "COFORGE":[("nasdaq",+1),("sox",+1)],
}

CUE_TICKERS = {
    "nasdaq":"^IXIC","crude":"CL=F","aluminum":"ALI=F",
    "copper":"HG=F","dxy":"DX-Y.NYB","sox":"^SOX","nifty_prev":"^NSEI",
}

# ── Data classes ──────────────────────────────────────────────────────────────
@dataclass
class Position:
    symbol:     str
    sector:     str
    direction:  str
    entry_date: str
    entry:      float
    stop:       float
    target:     float
    shares:     int
    macro_key:  str
    days_held:  int = 0

@dataclass
class Trade:
    symbol:     str
    sector:     str
    direction:  str
    entry_date: str
    exit_date:  str
    entry:      float
    exit:       float
    shares:     int
    net_pnl:    float
    outcome:    str
    macro_key:  str
    days_held:  int

# ── Helpers ───────────────────────────────────────────────────────────────────
def compute_atr(high, low, close, period=14):
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def macro_key(crude_p, nasdaq_pct, dxy_p):
    c = "high" if crude_p > 95 else ("low" if crude_p < 70 else "mid")
    n = "up" if nasdaq_pct > 1 else ("down" if nasdaq_pct < -1 else "flat")
    d = "strong" if dxy_p > 104 else ("weak" if dxy_p < 100 else "neutral")
    return f"{c}|{n}|{d}"


def get_learned(memory, mk, sector, direction):
    key = f"{mk}__{sector}__{direction}"
    w   = memory.get(key, {"win_rate": 0.5, "n": 0})
    conf = min(w["n"] / 10.0, 1.0)
    return 0.5 * (1 - conf) + w["win_rate"] * conf


def update_memory(memory, mk, sector, direction, won):
    key = f"{mk}__{sector}__{direction}"
    if key not in memory:
        memory[key] = {"win_rate": 0.5, "n": 0}
    w = memory[key]
    w["win_rate"] = (1 - LEARN_ALPHA) * w["win_rate"] + LEARN_ALPHA * (1.0 if won else 0.0)
    w["n"] += 1


def cue_score(symbol, cue_pcts, direction):
    cues = STOCK_CUES.get(symbol, [])
    score = 0.0
    for name, polarity in cues:
        pct = cue_pcts.get(name, 0)
        if direction == "LONG":
            aligned = (polarity > 0 and pct > 0.5) or (polarity < 0 and pct < -0.5)
        else:
            aligned = (polarity > 0 and pct < -0.5) or (polarity < 0 and pct > 0.5)
        if aligned:
            score += abs(pct) * abs(polarity)
    return score

# ── Download ──────────────────────────────────────────────────────────────────
def download_all(years):
    print(f"Downloading {len(WATCHLIST)} stocks + {len(CUE_TICKERS)} global cues ({years}y)...")

    stocks = {}
    for sym in WATCHLIST:
        df = yf.download(sym + ".NS", period=f"{years+1}y", interval="1d",
                         progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if len(df) > 50:
            df["atr"]   = compute_atr(df["High"], df["Low"], df["Close"])
            df["range"] = df["High"] - df["Low"]
            stocks[sym] = df
    print(f"  {len(stocks)}/{len(WATCHLIST)} stocks loaded")

    cues = {}
    for name, ticker in CUE_TICKERS.items():
        df = yf.download(ticker, period=f"{years+1}y", interval="1d",
                         progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if len(df) > 10:
            cues[name] = df["Close"].astype(float)
    print(f"  {len(cues)}/{len(CUE_TICKERS)} cue tickers loaded\n")

    return stocks, cues

# ── Main simulation ────────────────────────────────────────────────────────────
def run(years=2):
    stocks, cues = download_all(years)

    # Common trading dates from Nifty
    nifty_dates = sorted(set(stocks["SBIN"].index.date)) if "SBIN" in stocks else []
    cutoff = pd.Timestamp.now() - pd.DateOffset(years=years)
    trading_days = [d for d in nifty_dates if pd.Timestamp(d) >= cutoff]

    memory: dict = {}
    open_pos: dict[str, Position] = {}
    trades: list[Trade] = []
    cash = float(CAPITAL)

    for day_idx, date in enumerate(trading_days):
        ts = pd.Timestamp(date)

        # ── Compute cue % moves (prev day) ────────────────────────────────────
        cue_pcts: dict[str, float] = {}
        cue_prices: dict[str, float] = {}
        for name, series in cues.items():
            past = series[series.index < ts]
            if len(past) >= 2:
                cue_pcts[name]  = float((past.iloc[-1] - past.iloc[-2]) / past.iloc[-2] * 100)
                cue_prices[name] = float(past.iloc[-1])

        crude_p  = cue_prices.get("crude",  80)
        nasdaq_p = cue_pcts.get("nasdaq",   0)
        dxy_p    = cue_prices.get("dxy",   102)
        mk       = macro_key(crude_p, nasdaq_p, dxy_p)

        # ── Check exits ────────────────────────────────────────────────────────
        for pid in list(open_pos.keys()):
            pos = open_pos[pid]
            sym_data = stocks.get(pos.symbol)
            if sym_data is None:
                continue
            day_rows = sym_data[sym_data.index.date == date]
            if day_rows.empty:
                pos.days_held += 1
                continue

            hi = float(day_rows["High"].iloc[0])
            lo = float(day_rows["Low"].iloc[0])
            cl = float(day_rows["Close"].iloc[0])
            pos.days_held += 1

            outcome = exit_p = None
            if pos.direction == "LONG":
                if hi >= pos.target:
                    exit_p, outcome = pos.target, "TARGET ✅"
                elif lo <= pos.stop:
                    exit_p, outcome = pos.stop, "STOP ⛔"
                elif pos.days_held >= MAX_HOLD:
                    exit_p, outcome = cl, f"MAX_HOLD"
                    outcome += " ✅" if cl > pos.entry else " ⛔"
            else:
                if lo <= pos.target:
                    exit_p, outcome = pos.target, "TARGET ✅"
                elif hi >= pos.stop:
                    exit_p, outcome = pos.stop, "STOP ⛔"
                elif pos.days_held >= MAX_HOLD:
                    exit_p, outcome = cl, f"MAX_HOLD"
                    outcome += " ✅" if cl < pos.entry else " ⛔"

            if outcome:
                won = "✅" in outcome
                gross = (exit_p - pos.entry) * pos.shares if pos.direction == "LONG" \
                        else (pos.entry - exit_p) * pos.shares
                net = gross - BROKERAGE
                cash += pos.entry * pos.shares + net   # return capital + net pnl
                update_memory(memory, pos.macro_key, pos.sector, pos.direction, won)
                trades.append(Trade(
                    symbol=pos.symbol, sector=pos.sector, direction=pos.direction,
                    entry_date=pos.entry_date, exit_date=str(date),
                    entry=pos.entry, exit=exit_p, shares=pos.shares,
                    net_pnl=round(net, 2), outcome=outcome,
                    macro_key=pos.macro_key, days_held=pos.days_held,
                ))
                del open_pos[pid]

        # ── Scan for new signals ───────────────────────────────────────────────
        if day_idx < LOOKBACK:
            continue

        candidates = []
        for sym, df in stocks.items():
            past = df[df.index < ts]
            if len(past) < NR7_WINDOW + ATR_PERIOD + 2:
                continue

            last  = past.iloc[-1]
            prev  = past.iloc[-2]
            nr7hi = past["range"].iloc[-(NR7_WINDOW+1):-1].max()

            if float(last["range"]) >= nr7hi:
                continue

            price = float(last["Close"])
            atr   = float(last["atr"])
            if atr == 0 or price < 50:
                continue

            gap_pct = (price - float(prev["Close"])) / float(prev["Close"]) * 100
            sector  = SECTOR_MAP.get(sym, "other")

            for direction in ["LONG", "SHORT"]:
                if direction == "LONG"  and gap_pct < -0.5: continue
                if direction == "SHORT" and gap_pct >  0.0: continue

                cs = cue_score(sym, cue_pcts, direction)
                if cs < CUE_MIN:
                    continue

                ls       = get_learned(memory, mk, sector, direction)
                combined = cs * ls
                stop   = price - ATR_STOP * atr   if direction == "LONG" else price + ATR_STOP * atr
                target = price + ATR_TARGET * atr  if direction == "LONG" else price - ATR_TARGET * atr
                shares = max(1, int(RISK_PER_TRADE / (ATR_STOP * atr)))
                cost   = shares * price

                if cost > cash * 0.40:   # cap single position at 40% of remaining cash
                    continue

                candidates.append((combined, sym, direction, price, stop, target, shares, cost, sector, mk))

        candidates.sort(key=lambda x: x[0], reverse=True)

        for comb, sym, direction, price, stop, target, shares, cost, sector, mkey in candidates:
            if len(open_pos) >= MAX_CONCURRENT:
                break
            pid = f"{sym}_{direction}_{date}"
            if pid in open_pos:
                continue
            if cash < cost:
                continue
            cash -= cost
            open_pos[pid] = Position(
                symbol=sym, sector=sector, direction=direction,
                entry_date=str(date), entry=price, stop=stop, target=target,
                shares=shares, macro_key=mkey,
            )

    return trades, memory, cash

# ── Reporting ─────────────────────────────────────────────────────────────────
def report(trades: list, memory: dict, final_cash: float):
    if not trades:
        print("No trades completed.")
        return

    df = pd.DataFrame([t.__dict__ for t in trades])
    df["won"]   = df["outcome"].str.contains("✅")
    df["month"] = pd.to_datetime(df["exit_date"]).dt.to_period("M")

    total   = len(df)
    wins    = df["won"].sum()
    wr      = wins / total * 100
    net_pnl = df["net_pnl"].sum()
    avg_win  = df[df["won"]]["net_pnl"].mean()
    avg_loss = df[~df["won"]]["net_pnl"].mean()
    rr       = abs(avg_win / avg_loss) if avg_loss != 0 else 0

    print(f"\n{'='*60}")
    print(f"  PAPER TEST RESULTS  ({total} trades)")
    print(f"{'='*60}")
    print(f"  Win Rate    : {wr:.1f}%  ({wins}W / {total-wins}L)")
    print(f"  Net P&L     : ₹{net_pnl:,.0f}")
    print(f"  Avg Win     : ₹{avg_win:,.0f}   Avg Loss: ₹{avg_loss:,.0f}")
    print(f"  Reward:Risk : {rr:.2f}x")
    print(f"  Final Cash  : ₹{final_cash:,.0f}")
    print(f"  Return      : {(final_cash - CAPITAL)/CAPITAL*100:+.1f}%")

    # Monthly P&L
    print(f"\n  {'Month':<10} {'Trades':>7} {'WR%':>7} {'Net P&L':>10}  {'vs ₹5k target':>14}")
    print(f"  {'-'*52}")
    for month, grp in df.groupby("month"):
        mw  = grp["won"].sum()
        mwr = mw / len(grp) * 100
        mp  = grp["net_pnl"].sum()
        tgt = "✅" if mp >= 5000 else ("🟡" if mp >= 0 else "⛔")
        print(f"  {str(month):<10} {len(grp):>7} {mwr:>6.0f}% {mp:>10,.0f}  {tgt}")

    # Learning curve — rolling 20-trade win rate
    df_sorted = df.sort_values("exit_date").reset_index(drop=True)
    df_sorted["rolling_wr"] = df_sorted["won"].rolling(20, min_periods=5).mean() * 100
    print(f"\n  LEARNING CURVE (rolling 20-trade win rate):")
    print(f"  {'Trade #':<10} {'Date':<12} {'Running WR%':>12}")
    print(f"  {'-'*36}")
    checkpoints = list(range(0, len(df_sorted), max(1, len(df_sorted)//10))) + [len(df_sorted)-1]
    for i in checkpoints:
        row = df_sorted.iloc[i]
        rwr = row["rolling_wr"]
        bar = "█" * int(rwr / 5) if not np.isnan(rwr) else ""
        print(f"  {i+1:<10} {row['exit_date']:<12} {rwr:>10.1f}%  {bar}")

    # What the engine learned
    if memory:
        rows = []
        for k, w in memory.items():
            parts = k.split("__")
            if len(parts) == 3:
                rows.append({"Macro": parts[0], "Sector": parts[1],
                              "Dir": parts[2], "WR%": round(w["win_rate"]*100,1), "N": w["n"]})
        ldf = pd.DataFrame(rows).sort_values("WR%", ascending=False)
        print(f"\n  TOP 10 LEARNED PATTERNS:")
        print(ldf.head(10).to_string(index=False))
        print(f"\n  BOTTOM 5 (avoid these):")
        print(ldf.tail(5).to_string(index=False))

    # Sector breakdown
    sec = df.groupby("sector").agg(
        Trades=("won","count"), WR=("won","mean"), PnL=("net_pnl","sum")
    ).assign(WR=lambda x: (x.WR*100).round(1)).sort_values("PnL", ascending=False)
    print(f"\n  SECTOR BREAKDOWN:")
    print(sec.to_string())
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--years",   type=int,   default=2)
    parser.add_argument("--capital", type=float, default=200_000)
    args = parser.parse_args()

    CAPITAL = args.capital
    trades, memory, final_cash = run(years=args.years)
    report(trades, memory, final_cash)
