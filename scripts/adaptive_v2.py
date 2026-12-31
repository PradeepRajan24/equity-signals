#!/usr/bin/env python3
"""
Adaptive Engine v2 — rebuilt from ground up.

Problems with v1:
  - Fixed ₹2k risk → no compounding, gains stay flat
  - Only NR7 signal → too few trades, misses big momentum moves
  - Wrong universe → FMCG/Power dragged returns down
  - Fixed target → left money on the table on high-conviction setups

Changes:
  1. THREE signal types — NR7+cue, Breakout+volume, Oversold reversal
  2. Dynamic sizing — risk 2% of CURRENT capital (compounds as capital grows)
  3. Tiered targets — high-confidence patterns get bigger targets (3-5× ATR)
  4. Trailing stop — once in profit 2×ATR, trail 1×ATR behind best price
  5. Focused universe — metals, omc, it, semis, banks only (proven sectors)
  6. Blacklist — patterns with WR < 35% after 5 trades are skipped

Usage:
  python3 scripts/adaptive_v2.py
  python3 scripts/adaptive_v2.py --years 5 --capital 200000
"""

import argparse
import warnings
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ── Universe (focused — dropped FMCG, Power: both 50% WR, negative expected value) ──
WATCHLIST = [
    # Metals — 74.8% WR, best sector
    "VEDL", "HINDALCO", "NMDC", "TATASTEEL", "JSWSTEEL",
    # OMC — 72.8% WR
    "BPCL", "HINDPETRO", "IOC",
    # IT — 70.4% WR
    "HEXT", "WIPRO", "INFY", "HCLTECH", "TECHM",
    # Semis — 63.6% WR
    "MPHASIS", "COFORGE",
    # Banks — 75% WR (few trades, need more)
    "CANBK", "SBIN", "BANKBARODA", "AXISBANK",
    # Pharma — 66.7% WR
    "DRREDDY", "SUNPHARMA", "CIPLA",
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
NR7_WINDOW   = 7
ATR_PERIOD   = 14
ATR_STOP     = 1.5
MAX_HOLD     = 20
LOOKBACK     = 40
BROKERAGE    = 40
RISK_PCT     = 0.02      # risk 2% of current capital per trade
MAX_CAP_PCT  = 0.25      # max 25% of capital in one position
MAX_CONC     = 4         # max concurrent positions
CUE_MIN      = 0.8       # raised from 0.5
COMB_MIN     = 0.7       # minimum combined score
BL_WR        = 0.35      # blacklist if WR < 35%
BL_N         = 5         # after at least 5 trades
LEARN_ALPHA  = 0.3
VOL_MULT     = 1.5       # volume must be 1.5x avg for breakout signal
OVERSOLD_PCT = -0.05     # 5% drop in 3 days triggers reversal signal
TRAIL_TRIGGER= 2.0       # start trailing after 2× ATR profit
TRAIL_DIST   = 1.0       # trail 1× ATR behind best price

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

def target_mult(learned_wr):
    """Higher confidence → bigger target → more profit per win"""
    if learned_wr > 0.85: return 4.0
    elif learned_wr > 0.75: return 3.0
    elif learned_wr > 0.65: return 2.5
    else: return 2.0

def calc_shares(capital, price, atr, risk_pct=RISK_PCT):
    risk_amt  = capital * risk_pct
    stop_dist = ATR_STOP * atr
    shares    = max(1, int(risk_amt / stop_dist))
    cost      = shares * price
    if cost > capital * MAX_CAP_PCT:
        shares = max(1, int(capital * MAX_CAP_PCT / price))
    return shares

# ── Download ──────────────────────────────────────────────────────────────────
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
            df["vol20"] = df["Volume"].rolling(20).mean()
            df["rsi"]   = _rsi(df["Close"])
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

def _rsi(close, period=14):
    delta = close.diff()
    gain  = delta.clip(lower=0).ewm(span=period).mean()
    loss  = (-delta.clip(upper=0)).ewm(span=period).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

# ── Signal generation ─────────────────────────────────────────────────────────
def gen_signals(sym, past, cue_pcts, cue_prices, memory):
    """Returns list of (combined_score, direction, signal_type, price, stop, target, shares_fn)"""
    if len(past) < NR7_WINDOW + ATR_PERIOD + 5:
        return []

    last  = past.iloc[-1]
    prev  = past.iloc[-2]
    price = float(last["Close"])
    atr   = float(last["atr"])
    if atr == 0 or price < 50:
        return []

    sec  = SECTOR_MAP.get(sym, "other")
    mk   = macro_key(cue_prices.get("crude",80), cue_pcts.get("nasdaq",0), cue_prices.get("dxy",102))
    gap  = (price - float(prev["Close"])) / float(prev["Close"]) * 100
    sigs = []

    for direction in ["LONG", "SHORT"]:
        if is_blacklisted(memory, mk, sec, direction):
            continue
        cs = cue_score(sym, cue_pcts, direction)
        if cs < CUE_MIN:
            continue
        ls       = get_learned(memory, mk, sec, direction)
        combined = cs * ls
        if combined < COMB_MIN:
            continue

        # ── Signal 1: NR7 (volatility compression → explosive move) ──────────
        nr7hi = past["range"].iloc[-(NR7_WINDOW+1):-1].max()
        if float(last["range"]) < nr7hi:
            if direction == "LONG" and gap >= -0.5:
                stop   = price - ATR_STOP * atr
                tgt    = price + target_mult(ls) * atr
                sigs.append((combined * 1.0, direction, "NR7", price, stop, tgt, mk, ls))
            elif direction == "SHORT" and gap <= 0.0:
                stop   = price + ATR_STOP * atr
                tgt    = price - target_mult(ls) * atr
                sigs.append((combined * 1.0, direction, "NR7", price, stop, tgt, mk, ls))

        # ── Signal 2: Breakout — new 20-day high + volume surge ───────────────
        high20 = float(past["High"].iloc[-21:-1].max()) if len(past) > 21 else 0
        vol20  = float(last["vol20"]) if not pd.isna(last["vol20"]) else 0
        vol_ok = vol20 > 0 and float(last["Volume"]) > VOL_MULT * vol20

        if direction == "LONG" and float(last["High"]) > high20 and vol_ok:
            stop = float(prev["Low"]) - 0.5 * atr
            tgt  = price + target_mult(min(ls + 0.1, 1.0)) * atr
            sigs.append((combined * 1.2, direction, "BRKOUT", price, stop, tgt, mk, ls))

        # ── Signal 3: Oversold reversal — stock fell hard, cues turning ───────
        if direction == "LONG" and len(past) >= 4:
            ret3d = (price - float(past["Close"].iloc[-4])) / float(past["Close"].iloc[-4])
            rsi   = float(last["rsi"]) if not pd.isna(last["rsi"]) else 50
            if ret3d < OVERSOLD_PCT and rsi < 38 and gap > -0.5:
                stop = price - ATR_STOP * atr
                tgt  = float(past["Close"].iloc[-4])  # target = pre-drop level
                if tgt > price:
                    sigs.append((combined * 1.1, direction, "REVERSAL", price, stop, tgt, mk, ls))

    return sigs

# ── Simulation ────────────────────────────────────────────────────────────────
def run(years, start_capital):
    stocks, cues = download_all(years)
    ref = "SBIN" if "SBIN" in stocks else list(stocks.keys())[0]
    cutoff = pd.Timestamp.now() - pd.DateOffset(years=years)
    trading_days = sorted(d for d in set(stocks[ref].index.date) if pd.Timestamp(d) >= cutoff)
    print(f"Simulating {years} years ({len(trading_days)} trading days)\n")

    memory   = {}
    open_pos = {}
    results  = []
    cash     = float(start_capital)
    best_prices = {}   # for trailing stop

    for day_idx, date in enumerate(trading_days):
        ts = pd.Timestamp(date)

        # Cue data
        cue_pcts, cue_prices = {}, {}
        for name, series in cues.items():
            past = series[series.index < ts]
            if len(past) >= 2:
                cue_pcts[name]   = float((past.iloc[-1] - past.iloc[-2]) / past.iloc[-2] * 100)
                cue_prices[name] = float(past.iloc[-1])

        # ── Check exits (trailing stop + fixed) ───────────────────────────────
        for pid in list(open_pos.keys()):
            pos = open_pos[pid]
            df  = stocks.get(pos["sym"])
            if df is None:
                continue
            day_rows = df[df.index.date == date]
            if day_rows.empty:
                pos["days"] += 1
                continue

            hi = float(day_rows["High"].iloc[0])
            lo = float(day_rows["Low"].iloc[0])
            cl = float(day_rows["Close"].iloc[0])
            pos["days"] += 1
            atr = float(df[df.index < ts]["atr"].iloc[-1]) if len(df[df.index < ts]) else pos["atr"]

            # Update trailing stop
            if pos["dir"] == "LONG":
                best_prices[pid] = max(best_prices.get(pid, pos["entry"]), hi)
                profit_atr = (best_prices[pid] - pos["entry"]) / atr
                if profit_atr >= TRAIL_TRIGGER:
                    trail_stop = best_prices[pid] - TRAIL_DIST * atr
                    pos["stp"] = max(pos["stp"], trail_stop)
            else:
                best_prices[pid] = min(best_prices.get(pid, pos["entry"]), lo)
                profit_atr = (pos["entry"] - best_prices[pid]) / atr
                if profit_atr >= TRAIL_TRIGGER:
                    trail_stop = best_prices[pid] + TRAIL_DIST * atr
                    pos["stp"] = min(pos["stp"], trail_stop)

            exit_p = won = None
            if pos["dir"] == "LONG":
                if hi >= pos["tgt"]:    exit_p, won = pos["tgt"], True
                elif lo <= pos["stp"]:  exit_p, won = pos["stp"], False
                elif pos["days"] >= MAX_HOLD: exit_p, won = cl, cl > pos["entry"]
            else:
                if lo <= pos["tgt"]:    exit_p, won = pos["tgt"], True
                elif hi >= pos["stp"]:  exit_p, won = pos["stp"], False
                elif pos["days"] >= MAX_HOLD: exit_p, won = cl, cl < pos["entry"]

            if exit_p is not None:
                gross = (exit_p - pos["entry"]) * pos["shares"] if pos["dir"] == "LONG" \
                        else (pos["entry"] - exit_p) * pos["shares"]
                net   = gross - BROKERAGE
                cash += pos["entry"] * pos["shares"] + net
                update_memory(memory, pos["mk"], pos["sec"], pos["dir"], won)
                results.append({
                    "date": str(date), "sym": pos["sym"], "sec": pos["sec"],
                    "dir": pos["dir"], "sig": pos["sig"], "won": won,
                    "net": net, "days": pos["days"], "mk": pos["mk"],
                    "entry": pos["entry"], "exit": exit_p, "shares": pos["shares"],
                })
                best_prices.pop(pid, None)
                del open_pos[pid]

        if day_idx < LOOKBACK:
            continue

        # ── Scan for new signals ───────────────────────────────────────────────
        candidates = []
        for sym, df in stocks.items():
            past = df[df.index < ts]
            sigs = gen_signals(sym, past, cue_pcts, cue_prices, memory)
            for combined, direction, sig_type, price, stop, tgt, mk, ls in sigs:
                shares = calc_shares(cash, price, float(past["atr"].iloc[-1]))
                cost   = shares * price
                if cost > cash * MAX_CAP_PCT or cash < cost:
                    continue
                candidates.append((combined, sym, direction, sig_type, price, stop, tgt, shares, cost,
                                    SECTOR_MAP.get(sym,"other"), mk, float(past["atr"].iloc[-1])))

        candidates.sort(key=lambda x: x[0], reverse=True)
        seen_syms = {v["sym"] for v in open_pos.values()}

        for comb, sym, direction, sig_type, price, stop, tgt, shares, cost, sec, mk, atr in candidates:
            if len(open_pos) >= MAX_CONC: break
            pid = f"{sym}_{direction}_{date}"
            if pid in open_pos or sym in seen_syms or cash < cost: continue
            cash -= cost
            seen_syms.add(sym)
            open_pos[pid] = dict(sym=sym, sec=sec, dir=direction, sig=sig_type,
                                  entry=price, stp=stop, tgt=tgt, shares=shares,
                                  mk=mk, atr=atr, days=0)

    return results, memory, cash

# ── Report ────────────────────────────────────────────────────────────────────
def report(results, memory, final_cash, start_capital, years):
    if not results:
        print("No completed trades.")
        return

    df = pd.DataFrame(results)
    df["date"] = pd.to_datetime(df["date"])
    n   = len(df)
    wr  = df["won"].mean() * 100
    net = df["net"].sum()
    ret = (final_cash - start_capital) / start_capital * 100
    aw  = df[df["won"]]["net"].mean()
    al  = df[~df["won"]]["net"].mean()

    print(f"\n{'='*62}")
    print(f"  ADAPTIVE ENGINE v2  —  {years}-YEAR RESULTS")
    print(f"{'='*62}")
    print(f"  Trades      : {n}  ({n/years:.0f}/year  |  {n/years/12:.1f}/month)")
    print(f"  Win rate    : {wr:.1f}%")
    print(f"  Net P&L     : ₹{net:,.0f}")
    print(f"  Avg win     : ₹{aw:,.0f}   Avg loss: ₹{al:,.0f}")
    print(f"  Reward:Risk : {abs(aw/al):.2f}x")
    print(f"  Start cap   : ₹{start_capital:,.0f}")
    print(f"  Final cap   : ₹{final_cash:,.0f}")
    print(f"  Total return: {ret:+.1f}%  ({ret/years:.1f}%/year)")

    # Signal type breakdown
    print(f"\n  SIGNAL TYPE BREAKDOWN:")
    for sig, g in df.groupby("sig"):
        sw = g["won"].mean() * 100
        sp = g["net"].sum()
        print(f"    {sig:<10} {len(g):>4} trades  {sw:>5.1f}% WR  ₹{sp:>8,.0f} P&L")

    # Sector breakdown
    print(f"\n  SECTOR BREAKDOWN:")
    sec = df.groupby("sec").agg(N=("won","count"), WR=("won","mean"), PnL=("net","sum"))
    sec["WR%"] = (sec["WR"]*100).round(1)
    sec = sec.drop("WR", axis=1).sort_values("PnL", ascending=False)
    print(sec.to_string())

    # Annual capital growth (compounding effect)
    print(f"\n  CAPITAL GROWTH (compounding):")
    df["year"] = df["date"].dt.year
    cap = float(start_capital)
    print(f"    {'Year':<8} {'Trades':>7} {'WR%':>6} {'P&L':>10} {'Capital':>12} {'Monthly avg':>12}")
    print(f"    {'─'*58}")
    for yr, g in df.groupby("year"):
        yp  = g["net"].sum()
        yw  = g["won"].mean() * 100
        cap += yp
        mon = yp / 12
        print(f"    {yr:<8} {len(g):>7} {yw:>5.1f}% {yp:>10,.0f} {cap:>12,.0f}  ₹{mon:>9,.0f}/mo")

    # Monthly breakdown
    df["month"] = df["date"].dt.to_period("M")
    print(f"\n  MONTHLY P&L (last 24 months):")
    monthly = df.groupby("month").agg(N=("won","count"), WR=("won","mean"), PnL=("net","sum"))
    monthly["WR%"] = (monthly["WR"]*100).round(0)
    for m, row in monthly.tail(24).iterrows():
        icon = "✅" if row["PnL"] > 10000 else ("🟡" if row["PnL"] >= 0 else "⛔")
        bar  = "█" * min(int(row["PnL"] / 2000), 20)
        print(f"    {str(m):<10} {int(row['N']):>3}tr  {row['WR%']:>4.0f}%  ₹{row['PnL']:>8,.0f}  {icon} {bar}")

    # Learning curve
    df_s = df.sort_values("date").reset_index(drop=True)
    df_s["roll"] = df_s["won"].rolling(25, min_periods=8).mean() * 100
    print(f"\n  LEARNING CURVE (rolling 25-trade win rate):")
    step = max(1, len(df_s) // 14)
    prev_shown = -1
    for i in range(0, len(df_s), step):
        if i == prev_shown: continue
        prev_shown = i
        row = df_s.iloc[i]
        rwr = row["roll"]
        if np.isnan(rwr): continue
        bar    = "█" * int(rwr / 5)
        marker = " ◀ 80%+" if rwr >= 80 else (" ◀ 70%" if rwr >= 70 else "")
        print(f"    #{i+1:<5} {str(row['date'].date()):<13} {rwr:>6.1f}%  {bar}{marker}")

    # Top learned patterns
    rows = [{"Pattern": k, "WR%": round(w["win_rate"]*100,1), "N": w["n"]}
            for k, w in memory.items() if w["n"] >= 4]
    if rows:
        ldf = pd.DataFrame(rows).sort_values("WR%", ascending=False)
        print(f"\n  TOP 15 LEARNED PATTERNS (n≥4):")
        print(ldf.head(15).to_string(index=False))
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--years",   type=int,   default=5)
    parser.add_argument("--capital", type=float, default=200_000)
    args = parser.parse_args()
    results, memory, final_cash = run(args.years, args.capital)
    report(results, memory, final_cash, args.capital, args.years)
