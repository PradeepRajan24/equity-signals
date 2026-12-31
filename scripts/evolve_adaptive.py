#!/usr/bin/env python3
"""
Evolve the Adaptive Signal Engine toward 80-90% win rate.
Downloads 5 years of data once, then iterates through parameter configs,
blacklisting losing patterns, tightening entry filters — until the best
possible win rate is found.

Usage:
  python3 scripts/evolve_adaptive.py
  python3 scripts/evolve_adaptive.py --years 5
"""

import argparse
import warnings
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ── Universe ──────────────────────────────────────────────────────────────────
WATCHLIST = [
    "BPCL", "HINDPETRO", "IOC",
    "VEDL", "HINDALCO", "NMDC", "TATASTEEL",
    "CANBK", "SBIN", "BANKBARODA",
    "HEXT", "WIPRO", "INFY", "HCLTECH",
    "DRREDDY", "SUNPHARMA", "CIPLA",
    "HINDUNILVR", "ITC", "DABUR",
    "NTPC", "TATAPOWER", "ADANIGREEN",
    "MPHASIS", "COFORGE",
    "DLF", "ADANIPORTS",
]

SECTOR_MAP = {
    "BPCL":"omc","HINDPETRO":"omc","IOC":"omc",
    "VEDL":"metals","HINDALCO":"metals","NMDC":"metals","TATASTEEL":"metals",
    "CANBK":"banks","SBIN":"banks","BANKBARODA":"banks",
    "HEXT":"it","WIPRO":"it","INFY":"it","HCLTECH":"it",
    "DRREDDY":"pharma","SUNPHARMA":"pharma","CIPLA":"pharma",
    "HINDUNILVR":"fmcg","ITC":"fmcg","DABUR":"fmcg",
    "NTPC":"power","TATAPOWER":"power","ADANIGREEN":"power",
    "MPHASIS":"semis","COFORGE":"semis",
    "DLF":"infra","ADANIPORTS":"infra",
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
    "DLF":[("nifty_prev",+1)],
    "ADANIPORTS":[("nifty_prev",+1)],
}

CUE_TICKERS = {
    "nasdaq":"^IXIC","crude":"CL=F","aluminum":"ALI=F",
    "copper":"HG=F","dxy":"DX-Y.NYB","sox":"^SOX","nifty_prev":"^NSEI",
}

NR7_WINDOW  = 7
ATR_PERIOD  = 14
LOOKBACK    = 40
BROKERAGE   = 40
MAX_HOLD    = 20
MAX_CONC    = 5
LEARN_ALPHA = 0.3
CAPITAL     = 200_000
RISK        = 2_000

# ── Parameter configs to evolve through ──────────────────────────────────────
CONFIGS = [
    dict(name="Baseline",          atr_t=5.0, atr_s=1.5, cue_min=0.5,  comb_min=0.5,  bl_wr=0.0,  bl_n=99),
    dict(name="Tighter target",    atr_t=3.5, atr_s=1.5, cue_min=1.0,  comb_min=0.8,  bl_wr=0.30, bl_n=5),
    dict(name="Selective entry",   atr_t=3.0, atr_s=1.5, cue_min=1.0,  comb_min=1.0,  bl_wr=0.32, bl_n=5),
    dict(name="High cue filter",   atr_t=3.0, atr_s=1.5, cue_min=1.5,  comb_min=1.0,  bl_wr=0.35, bl_n=4),
    dict(name="2:1 + blacklist",   atr_t=2.5, atr_s=1.5, cue_min=1.5,  comb_min=1.2,  bl_wr=0.38, bl_n=4),
    dict(name="Tight + strict",    atr_t=2.0, atr_s=1.5, cue_min=2.0,  comb_min=1.5,  bl_wr=0.40, bl_n=4),
    dict(name="Inverted RR 1",     atr_t=1.5, atr_s=2.0, cue_min=1.0,  comb_min=0.8,  bl_wr=0.35, bl_n=4),
    dict(name="Inverted RR 2",     atr_t=1.5, atr_s=2.5, cue_min=1.0,  comb_min=0.8,  bl_wr=0.35, bl_n=4),
    dict(name="Ultra selective",   atr_t=2.0, atr_s=2.0, cue_min=2.0,  comb_min=1.8,  bl_wr=0.40, bl_n=3),
    dict(name="Max WR hunt",       atr_t=1.5, atr_s=3.0, cue_min=1.5,  comb_min=1.0,  bl_wr=0.40, bl_n=3),
]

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


def is_blacklisted(memory, mk, sector, direction, bl_wr, bl_n):
    key = f"{mk}__{sector}__{direction}"
    w   = memory.get(key, {"win_rate": 0.5, "n": 0})
    return w["n"] >= bl_n and w["win_rate"] < bl_wr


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

# ── Data download (once) ──────────────────────────────────────────────────────
def download_all(years):
    print(f"Downloading {len(WATCHLIST)} stocks + {len(CUE_TICKERS)} cues ({years}y)...")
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

    print(f"  {len(stocks)} stocks, {len(cues)} cues ready.\n")
    return stocks, cues


# ── Single simulation run ─────────────────────────────────────────────────────
def run_sim(stocks, cues, trading_days, cfg):
    memory  = {}
    open_pos = {}
    results  = []
    cash     = float(CAPITAL)

    atr_t    = cfg["atr_t"]
    atr_s    = cfg["atr_s"]
    cue_min  = cfg["cue_min"]
    comb_min = cfg["comb_min"]
    bl_wr    = cfg["bl_wr"]
    bl_n     = cfg["bl_n"]

    for day_idx, date in enumerate(trading_days):
        ts = pd.Timestamp(date)

        # Global cue % moves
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
            rows = stocks.get(pos["sym"], pd.DataFrame())
            day_rows = rows[rows.index.date == date] if not rows.empty else pd.DataFrame()
            if day_rows.empty:
                pos["days"] += 1
                continue

            hi = float(day_rows["High"].iloc[0])
            lo = float(day_rows["Low"].iloc[0])
            cl = float(day_rows["Close"].iloc[0])
            pos["days"] += 1

            outcome = exit_p = None
            if pos["dir"] == "LONG":
                if hi >= pos["tgt"]:    exit_p, won = pos["tgt"], True
                elif lo <= pos["stp"]:  exit_p, won = pos["stp"], False
                elif pos["days"] >= MAX_HOLD:
                    exit_p, won = cl, cl > pos["entry"]
            else:
                if lo <= pos["tgt"]:    exit_p, won = pos["tgt"], True
                elif hi >= pos["stp"]:  exit_p, won = pos["stp"], False
                elif pos["days"] >= MAX_HOLD:
                    exit_p, won = cl, cl < pos["entry"]

            if exit_p is not None:
                gross = (exit_p - pos["entry"]) * pos["shares"] if pos["dir"] == "LONG" \
                        else (pos["entry"] - exit_p) * pos["shares"]
                net   = gross - BROKERAGE
                cash += pos["entry"] * pos["shares"] + net
                update_memory(memory, pos["mk"], pos["sec"], pos["dir"], won)
                results.append({"date": str(date), "sym": pos["sym"], "sec": pos["sec"],
                                  "dir": pos["dir"], "won": won, "net": net,
                                  "days": pos["days"], "mk": pos["mk"]})
                del open_pos[pid]

        if day_idx < LOOKBACK:
            continue

        # ── Scan signals ───────────────────────────────────────────────────────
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
            gap = (price - float(prev["Close"])) / float(prev["Close"]) * 100
            sec = SECTOR_MAP.get(sym, "other")

            for direction in ["LONG", "SHORT"]:
                if direction == "LONG"  and gap < -0.5: continue
                if direction == "SHORT" and gap >  0.0: continue
                if is_blacklisted(memory, mk, sec, direction, bl_wr, bl_n): continue

                cs = cue_score(sym, cue_pcts, direction)
                if cs < cue_min: continue
                ls = get_learned(memory, mk, sec, direction)
                combined = cs * ls
                if combined < comb_min: continue

                stop   = price - atr_s * atr if direction == "LONG" else price + atr_s * atr
                target = price + atr_t * atr if direction == "LONG" else price - atr_t * atr
                shares = max(1, int(RISK / (atr_s * atr)))
                cost   = shares * price
                if cost > cash * 0.40: continue

                candidates.append((combined, sym, direction, price, stop, target, shares, cost, sec, mk))

        candidates.sort(key=lambda x: x[0], reverse=True)
        for comb, sym, direction, price, stop, target, shares, cost, sec, mkey in candidates:
            if len(open_pos) >= MAX_CONC: break
            pid = f"{sym}_{direction}_{date}"
            if pid in open_pos or cash < cost: continue
            cash -= cost
            open_pos[pid] = dict(sym=sym, sec=sec, dir=direction, entry=price,
                                  stp=stop, tgt=target, shares=shares, mk=mkey, days=0)

    return results, memory, cash


# ── Run all configs and report ────────────────────────────────────────────────
def run_all(years):
    stocks, cues = download_all(years)

    ref_sym = "SBIN" if "SBIN" in stocks else list(stocks.keys())[0]
    cutoff  = pd.Timestamp.now() - pd.DateOffset(years=years)
    all_dates = sorted(set(stocks[ref_sym].index.date))
    trading_days = [d for d in all_dates if pd.Timestamp(d) >= cutoff]

    print(f"Simulating {years} years  ({len(trading_days)} trading days)\n")
    print(f"{'Config':<20} {'Trades':>7} {'WR%':>6} {'NetP&L':>10} {'Recent WR%':>11} {'Return%':>8}")
    print("─" * 70)

    all_results = []
    for cfg in CONFIGS:
        results, memory, final_cash = run_sim(stocks, cues, trading_days, cfg)
        if not results:
            print(f"  {cfg['name']:<18}  no trades")
            continue
        df   = pd.DataFrame(results)
        n    = len(df)
        wr   = df["won"].mean() * 100
        net  = df["net"].sum()
        ret  = (final_cash - CAPITAL) / CAPITAL * 100
        # Recent 6-month win rate
        df["date"] = pd.to_datetime(df["date"])
        cutoff6m = df["date"].max() - pd.DateOffset(months=6)
        recent_wr = df[df["date"] >= cutoff6m]["won"].mean() * 100 if len(df[df["date"] >= cutoff6m]) > 0 else 0
        star = " ◀ BEST" if wr >= 70 else (" ✅" if wr >= 60 else "")
        print(f"  {cfg['name']:<18} {n:>7} {wr:>5.1f}% {net:>10,.0f} {recent_wr:>10.1f}% {ret:>7.1f}%{star}")
        all_results.append((wr, recent_wr, cfg, results, memory, final_cash))

    if not all_results:
        print("No results.")
        return

    # Pick best by recent win rate
    best = max(all_results, key=lambda x: x[1])
    best_wr, best_recent, best_cfg, best_res, best_mem, best_cash = best

    print(f"\n{'='*60}")
    print(f"  BEST CONFIG: {best_cfg['name']}")
    print(f"  atr_target={best_cfg['atr_t']}  atr_stop={best_cfg['atr_s']}")
    print(f"  cue_min={best_cfg['cue_min']}  combined_min={best_cfg['comb_min']}")
    print(f"  blacklist_wr={best_cfg['bl_wr']}  blacklist_n={best_cfg['bl_n']}")
    print(f"{'='*60}\n")

    df = pd.DataFrame(best_res)
    df["date"] = pd.to_datetime(df["date"])
    df["won_int"] = df["won"].astype(int)
    n   = len(df)
    wr  = df["won"].mean() * 100
    net = df["net"].sum()

    print(f"  Total trades : {n}")
    print(f"  Win rate     : {wr:.1f}%")
    print(f"  Net P&L      : ₹{net:,.0f}")
    print(f"  Final cash   : ₹{best_cash:,.0f}")
    print(f"  Return       : {(best_cash-CAPITAL)/CAPITAL*100:+.1f}%")
    avg_w = df[df["won"]]["net"].mean()
    avg_l = df[~df["won"]]["net"].mean()
    print(f"  Avg win      : ₹{avg_w:,.0f}   Avg loss: ₹{avg_l:,.0f}")
    print(f"  R:R          : {abs(avg_w/avg_l):.2f}x")

    # Monthly breakdown
    df["month"] = df["date"].dt.to_period("M")
    print(f"\n  {'Month':<10} {'Trades':>7} {'WR%':>6} {'P&L':>10}")
    print(f"  {'─'*38}")
    for m, g in df.groupby("month"):
        mw = g["won"].mean() * 100
        mp = g["net"].sum()
        icon = "✅" if mp > 5000 else ("🟡" if mp >= 0 else "⛔")
        print(f"  {str(m):<10} {len(g):>7} {mw:>5.0f}% {mp:>10,.0f}  {icon}")

    # Learning curve
    df_s = df.sort_values("date").reset_index(drop=True)
    df_s["roll_wr"] = df_s["won"].rolling(20, min_periods=5).mean() * 100
    print(f"\n  LEARNING CURVE (rolling 20-trade win rate):")
    print(f"  {'Trade':>6}  {'Date':<12}  {'Win Rate':>9}  Bar")
    print(f"  {'─'*50}")
    step = max(1, len(df_s) // 12)
    checkpoints = list(range(0, len(df_s), step)) + [len(df_s) - 1]
    for i in sorted(set(checkpoints)):
        row = df_s.iloc[i]
        rwr = row["roll_wr"]
        if np.isnan(rwr): continue
        bar = "█" * int(rwr / 5)
        marker = " ◀ 80%+" if rwr >= 80 else (" ◀ 70%" if rwr >= 70 else "")
        print(f"  {i+1:>6}  {str(row['date'].date()):<12}  {rwr:>8.1f}%  {bar}{marker}")

    # Sector breakdown
    sec = df.groupby("sec").agg(N=("won","count"), WR=("won","mean"), PnL=("net","sum"))
    sec["WR%"] = (sec["WR"] * 100).round(1)
    sec = sec.drop("WR", axis=1).sort_values("PnL", ascending=False)
    print(f"\n  SECTOR BREAKDOWN:")
    print(sec.to_string())

    # Top learned patterns
    if best_mem:
        rows = []
        for k, w in best_mem.items():
            parts = k.split("__")
            if len(parts) == 3 and w["n"] >= 3:
                rows.append({"Pattern": k, "WR%": round(w["win_rate"]*100,1), "N": w["n"]})
        ldf = pd.DataFrame(rows).sort_values("WR%", ascending=False)
        print(f"\n  TOP LEARNED PATTERNS (n≥3):")
        print(ldf.head(12).to_string(index=False))

    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=int, default=5)
    args = parser.parse_args()
    run_all(years=args.years)
