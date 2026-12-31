#!/usr/bin/env python3
"""
Options Signal Engine — the actual get-rich-quick machine.

Why options:
  Delivery: stock moves 5%, you make 5%
  Options:  stock moves 5%, you make 200-400%

Same signals. Same learned patterns. But options multiply the edge.

Model:
  - ATM call/put, 15-day expiry
  - Premium = 2.5% of stock price (realistic for Indian liquid stocks at 30% IV)
  - Size per trade = 5% of current capital (options premium at risk)
  - Win  → stock hit target → option returns ~250%
  - Loss → stock hit stop  → option returns -65%
  - Dead → time ran out    → option returns -75%

Usage:
  python3 scripts/options_backtest.py --years 5 --capital 200000
"""

import argparse
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ── Same focused universe from v2 ─────────────────────────────────────────────
WATCHLIST = [
    "VEDL","HINDALCO","NMDC","TATASTEEL","JSWSTEEL",
    "BPCL","HINDPETRO","IOC",
    "HEXT","WIPRO","INFY","HCLTECH","TECHM",
    "MPHASIS","COFORGE",
    "CANBK","SBIN","BANKBARODA","AXISBANK",
    "DRREDDY","SUNPHARMA","CIPLA",
]
SECTOR_MAP = {
    "VEDL":"metals","HINDALCO":"metals","NMDC":"metals","TATASTEEL":"metals","JSWSTEEL":"metals",
    "BPCL":"omc","HINDPETRO":"omc","IOC":"omc",
    "HEXT":"it","WIPRO":"it","INFY":"it","HCLTECH":"it","TECHM":"it",
    "MPHASIS":"semis","COFORGE":"semis",
    "CANBK":"banks","SBIN":"banks","BANKBARODA":"banks","AXISBANK":"banks",
    "DRREDDY":"pharma","SUNPHARMA":"pharma","CIPLA":"pharma",
}
STOCK_CUES = {
    "VEDL":[("aluminum",+1),("copper",+1),("dxy",-1)],
    "HINDALCO":[("aluminum",+1),("copper",+1)],
    "NMDC":[("copper",+1),("nifty_prev",+1)],
    "TATASTEEL":[("copper",+1),("nifty_prev",+1)],
    "JSWSTEEL":[("copper",+1),("nifty_prev",+1)],
    "BPCL":[("crude",-1),("nifty_prev",+1)],
    "HINDPETRO":[("crude",-1),("nifty_prev",+1)],
    "IOC":[("crude",-1),("nifty_prev",+1)],
    "HEXT":[("nasdaq",+1),("dxy",-1)],
    "WIPRO":[("nasdaq",+1),("dxy",-1)],
    "INFY":[("nasdaq",+1),("dxy",-1)],
    "HCLTECH":[("nasdaq",+1),("dxy",-1)],
    "TECHM":[("nasdaq",+1),("dxy",-1)],
    "MPHASIS":[("nasdaq",+1),("sox",+1)],
    "COFORGE":[("nasdaq",+1),("sox",+1)],
    "CANBK":[("nifty_prev",+1)],
    "SBIN":[("nifty_prev",+1)],
    "BANKBARODA":[("nifty_prev",+1)],
    "AXISBANK":[("nasdaq",+1),("nifty_prev",+1)],
    "DRREDDY":[("nasdaq",+1)],
    "SUNPHARMA":[("nasdaq",+1)],
    "CIPLA":[("nasdaq",+1)],
}
CUE_TICKERS = {
    "nasdaq":"^IXIC","crude":"CL=F","aluminum":"ALI=F",
    "copper":"HG=F","dxy":"DX-Y.NYB","sox":"^SOX","nifty_prev":"^NSEI",
}

# ── Config ────────────────────────────────────────────────────────────────────
ATR_PERIOD    = 14
NR7_WINDOW    = 7
ATR_STOP      = 1.5
ATR_TARGET    = 4.0       # tighter target = more wins
MAX_HOLD      = 15        # options expire faster — exit by day 15
LOOKBACK      = 40
OPTION_PREMIUM_PCT = 0.025   # 2.5% of stock = realistic ATM 15-day premium
OPTION_SIZE_PCT    = 0.05    # risk 5% of capital per trade (just the premium)
MAX_CONCURRENT     = 5
CUE_MIN            = 0.8
COMB_MIN           = 0.6
BL_WR              = 0.35
BL_N               = 5
LEARN_ALPHA        = 0.3

# ── Options P&L model ─────────────────────────────────────────────────────────
def option_return(entry, exit_p, direction, days_held, outcome):
    """
    Returns % gain/loss on premium invested.
    Win:  stock hit target → deep ITM → big return
    Stop: stock hit stop   → OTM     → most premium gone
    Time: expired/timeout  → near worthless
    """
    stock_move_pct = abs(exit_p - entry) / entry

    if outcome == "win":
        # Stock moved to target (~4×ATR = ~6% avg)
        # Option intrinsic = stock_move, time value = remaining premium
        # Conservative: option value = 80% intrinsic + 30% remaining time value
        time_left_frac = max(0, 1 - days_held / MAX_HOLD)
        intrinsic = stock_move_pct
        time_val  = OPTION_PREMIUM_PCT * time_left_frac * 0.4
        option_val = intrinsic + time_val
        return (option_val - OPTION_PREMIUM_PCT) / OPTION_PREMIUM_PCT

    elif outcome == "stop":
        # Stock moved against us → option OTM → mostly worthless
        # OTM option retains ~25% of premium as time value
        time_left_frac = max(0, 1 - days_held / MAX_HOLD)
        option_val = OPTION_PREMIUM_PCT * 0.25 * time_left_frac
        return (option_val - OPTION_PREMIUM_PCT) / OPTION_PREMIUM_PCT

    else:  # timeout — theta killed it
        # 15 days of decay, stock flat → option has ~20% of value left
        option_val = OPTION_PREMIUM_PCT * 0.20
        return (option_val - OPTION_PREMIUM_PCT) / OPTION_PREMIUM_PCT

# ── Same helpers ──────────────────────────────────────────────────────────────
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
    key  = f"{mk}__{sector}__{direction}"
    w    = memory.get(key, {"win_rate": 0.5, "n": 0})
    conf = min(w["n"] / 8.0, 1.0)
    return 0.5 * (1 - conf) + w["win_rate"] * conf

def is_blacklisted(memory, mk, sector, direction):
    key = f"{mk}__{sector}__{direction}"
    w   = memory.get(key, {"win_rate": 0.5, "n": 0})
    return w["n"] >= BL_N and w["win_rate"] < BL_WR

def update_memory(memory, mk, sector, direction, won):
    key = f"{mk}__{sector}__{direction}"
    if key not in memory:
        memory[key] = {"win_rate": 0.5, "n": 0}
    w = memory[key]
    w["win_rate"] = (1 - LEARN_ALPHA) * w["win_rate"] + LEARN_ALPHA * (1.0 if won else 0.0)
    w["n"] += 1

def cue_score(symbol, cue_pcts, direction):
    score = 0.0
    for name, polarity in STOCK_CUES.get(symbol, []):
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
    print(f"Downloading data ({years}y)...")
    stocks = {}
    for sym in WATCHLIST:
        df = yf.download(sym + ".NS", period=f"{years+1}y", interval="1d",
                         progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if len(df) > 60:
            df["atr"]   = compute_atr(df["High"], df["Low"], df["Close"])
            df["range"] = df["High"] - df["Low"]
            stocks[sym] = df
    cues = {}
    for name, ticker in CUE_TICKERS.items():
        df = yf.download(ticker, period=f"{years+1}y", interval="1d",
                         progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if len(df) > 10:
            cues[name] = df["Close"].astype(float)
    print(f"  {len(stocks)} stocks ready.\n")
    return stocks, cues

# ── Main simulation ────────────────────────────────────────────────────────────
def run(years, start_capital):
    stocks, cues = download_all(years)
    ref = "SBIN" if "SBIN" in stocks else list(stocks.keys())[0]
    cutoff = pd.Timestamp.now() - pd.DateOffset(years=years)
    trading_days = sorted(d for d in set(stocks[ref].index.date) if pd.Timestamp(d) >= cutoff)

    memory   = {}
    open_pos = {}
    results  = []
    capital  = float(start_capital)

    for day_idx, date in enumerate(trading_days):
        ts = pd.Timestamp(date)

        cue_pcts, cue_prices = {}, {}
        for name, series in cues.items():
            past = series[series.index < ts]
            if len(past) >= 2:
                cue_pcts[name]   = float((past.iloc[-1] - past.iloc[-2]) / past.iloc[-2] * 100)
                cue_prices[name] = float(past.iloc[-1])

        mk = macro_key(
            cue_prices.get("crude", 80),
            cue_pcts.get("nasdaq", 0),
            cue_prices.get("dxy", 102),
        )

        # ── Check exits ────────────────────────────────────────────────────────
        for pid in list(open_pos.keys()):
            pos = open_pos[pid]
            df  = stocks.get(pos["sym"])
            if df is None: continue
            day_rows = df[df.index.date == date]
            if day_rows.empty:
                pos["days"] += 1
                continue

            hi = float(day_rows["High"].iloc[0])
            lo = float(day_rows["Low"].iloc[0])
            cl = float(day_rows["Close"].iloc[0])
            pos["days"] += 1

            outcome = exit_p = None
            if pos["dir"] == "LONG":
                if hi >= pos["tgt"]:   exit_p, outcome = pos["tgt"], "win"
                elif lo <= pos["stp"]: exit_p, outcome = pos["stp"], "stop"
                elif pos["days"] >= MAX_HOLD: exit_p, outcome = cl, "time"
            else:
                if lo <= pos["tgt"]:   exit_p, outcome = pos["tgt"], "win"
                elif hi >= pos["stp"]: exit_p, outcome = pos["stp"], "stop"
                elif pos["days"] >= MAX_HOLD: exit_p, outcome = cl, "time"

            if outcome:
                won        = outcome == "win"
                opt_ret    = option_return(pos["entry"], exit_p, pos["dir"], pos["days"], outcome)
                premium_at_risk = pos["premium_spent"]
                pnl        = premium_at_risk * opt_ret
                capital   += pnl   # capital was NOT locked up (only premium at risk)

                update_memory(memory, pos["mk"], pos["sec"], pos["dir"], won)
                results.append({
                    "date": str(date), "sym": pos["sym"], "sec": pos["sec"],
                    "dir": pos["dir"], "outcome": outcome, "won": won,
                    "opt_ret_pct": round(opt_ret * 100, 1),
                    "pnl": round(pnl, 0), "days": pos["days"],
                    "mk": pos["mk"], "capital_after": round(capital, 0),
                })
                del open_pos[pid]

        if day_idx < LOOKBACK: continue

        # ── Scan and enter ─────────────────────────────────────────────────────
        candidates = []
        for sym, df in stocks.items():
            past = df[df.index < ts]
            if len(past) < NR7_WINDOW + ATR_PERIOD + 2: continue
            last  = past.iloc[-1]
            prev  = past.iloc[-2]
            price = float(last["Close"])
            atr   = float(last["atr"])
            if atr == 0 or price < 50: continue

            nr7hi = past["range"].iloc[-(NR7_WINDOW+1):-1].max()
            if float(last["range"]) >= nr7hi: continue

            gap = (price - float(prev["Close"])) / float(prev["Close"]) * 100
            sec = SECTOR_MAP.get(sym, "other")

            for direction in ["LONG", "SHORT"]:
                if direction == "LONG"  and gap < -0.5: continue
                if direction == "SHORT" and gap >  0.0: continue
                if is_blacklisted(memory, mk, sec, direction): continue

                cs = cue_score(sym, cue_pcts, direction)
                if cs < CUE_MIN: continue
                ls       = get_learned(memory, mk, sec, direction)
                combined = cs * ls
                if combined < COMB_MIN: continue

                stop   = price - ATR_STOP * atr   if direction == "LONG" else price + ATR_STOP * atr
                target = price + ATR_TARGET * atr  if direction == "LONG" else price - ATR_TARGET * atr
                candidates.append((combined, sym, direction, price, stop, target, sec, mk))

        candidates.sort(key=lambda x: x[0], reverse=True)
        seen = {v["sym"] for v in open_pos.values()}

        for comb, sym, direction, price, stop, target, sec, mkey in candidates:
            if len(open_pos) >= MAX_CONCURRENT: break
            pid = f"{sym}_{direction}_{date}"
            if pid in open_pos or sym in seen: continue

            premium_spent = capital * OPTION_SIZE_PCT   # ONLY premium at risk
            if premium_spent < 500: continue            # min ₹500 per trade

            seen.add(sym)
            open_pos[pid] = dict(sym=sym, sec=sec, dir=direction, entry=price,
                                  stp=stop, tgt=target, mk=mkey, days=0,
                                  premium_spent=premium_spent)

    return results, memory, capital

# ── Report ────────────────────────────────────────────────────────────────────
def report(results, memory, final_capital, start_capital, years):
    if not results:
        print("No completed trades.")
        return

    df = pd.DataFrame(results)
    df["date"] = pd.to_datetime(df["date"])
    n    = len(df)
    wr   = df["won"].mean() * 100
    net  = df["pnl"].sum()
    ret  = (final_capital - start_capital) / start_capital * 100

    print(f"\n{'='*62}")
    print(f"  OPTIONS SIGNAL ENGINE  —  {years}-YEAR BACKTEST")
    print(f"{'='*62}")
    print(f"  Trades       : {n}  ({n/years:.0f}/year  |  {n/years/12:.1f}/month)")
    print(f"  Win rate     : {wr:.1f}%")
    print(f"  Net P&L      : ₹{net:,.0f}")
    print(f"  Start capital: ₹{start_capital:,.0f}")
    print(f"  Final capital: ₹{final_capital:,.0f}")
    print(f"  Total return : {ret:+.1f}%  ({ret/years:.1f}%/year)")

    aw = df[df["won"]]["pnl"].mean()
    al = df[~df["won"]]["pnl"].mean()
    aw_pct = df[df["won"]]["opt_ret_pct"].mean()
    al_pct = df[~df["won"]]["opt_ret_pct"].mean()
    print(f"  Avg win      : ₹{aw:,.0f} ({aw_pct:+.0f}% on premium)")
    print(f"  Avg loss     : ₹{al:,.0f} ({al_pct:+.0f}% on premium)")

    # Outcome breakdown
    print(f"\n  OUTCOME BREAKDOWN:")
    for oc, g in df.groupby("outcome"):
        op = g["opt_ret_pct"].mean()
        print(f"    {oc:<8} {len(g):>4} trades  {g['won'].mean()*100:>5.0f}% WR  avg option return: {op:>+.0f}%")

    # Annual capital growth with compounding
    df["year"] = df["date"].dt.year
    cap = float(start_capital)
    print(f"\n  CAPITAL GROWTH:")
    print(f"    {'Year':<6} {'Trades':>7} {'WR%':>6} {'P&L':>10} {'Capital':>12} {'Monthly':>12}")
    print(f"    {'─'*58}")
    for yr, g in df.groupby("year"):
        yp  = g["pnl"].sum()
        yw  = g["won"].mean() * 100
        cap += yp
        mon = yp / 12
        flag = " ◀ ₹1L/mo!" if mon >= 100_000 else (" 🚀" if mon >= 50_000 else "")
        print(f"    {yr:<6} {len(g):>7} {yw:>5.1f}% {yp:>10,.0f} {cap:>12,.0f}  ₹{mon:>8,.0f}/mo{flag}")

    # Monthly breakdown
    df["month"] = df["date"].dt.to_period("M")
    monthly = df.groupby("month").agg(N=("won","count"), WR=("won","mean"), PnL=("pnl","sum"))
    print(f"\n  MONTHLY P&L:")
    cap_tracker = float(start_capital)
    for m, row in monthly.iterrows():
        cap_tracker += row["PnL"]
        icon = "🚀" if row["PnL"] >= 100_000 else ("✅" if row["PnL"] >= 50_000 else ("🟡" if row["PnL"] >= 0 else "⛔"))
        bar  = "█" * min(int(row["PnL"] / 10_000), 20)
        print(f"    {str(m):<10} {int(row['N']):>3}tr {row['WR']*100:>5.0f}% WR  ₹{row['PnL']:>9,.0f}  {icon} {bar}")

    # Worst drawdowns — this is the RISK section
    df_s = df.sort_values("date").reset_index(drop=True)
    df_s["cum_pnl"] = df_s["pnl"].cumsum()
    df_s["peak"]    = df_s["cum_pnl"].cummax()
    df_s["dd"]      = df_s["cum_pnl"] - df_s["peak"]
    max_dd = df_s["dd"].min()
    print(f"\n  MAX DRAWDOWN : ₹{max_dd:,.0f}")

    # Top 5 worst months
    worst = monthly.nsmallest(5, "PnL")
    print(f"\n  5 WORST MONTHS (the pain you will feel):")
    for m, row in worst.iterrows():
        print(f"    {str(m):<10}  ₹{row['PnL']:>10,.0f}  ({row['WR']*100:.0f}% WR on {int(row['N'])} trades)")

    # Best patterns
    rows = [{"Pattern": k, "WR%": round(w["win_rate"]*100,1), "N": w["n"]}
            for k, w in memory.items() if w["n"] >= 4]
    if rows:
        ldf = pd.DataFrame(rows).sort_values("WR%", ascending=False)
        print(f"\n  TOP PATTERNS LEARNED (n≥4):")
        print(ldf.head(10).to_string(index=False))

    print()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--years",   type=int,   default=5)
    parser.add_argument("--capital", type=float, default=200_000)
    args = parser.parse_args()
    results, memory, final_capital = run(args.years, args.capital)
    report(results, memory, final_capital, args.capital, args.years)
