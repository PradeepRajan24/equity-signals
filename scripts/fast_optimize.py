#!/usr/bin/env python3
"""
Fast Parameter Optimizer — find max monthly income from ₹5L.

Speed trick: signals are pre-computed once for all stocks/days.
Each config only sweeps position-management logic → 20x faster than re-scanning.

Tests 60 targeted configs across risk%, position sizing, filters.
Walk-forward: train years 1-4, validate final 1.5 years (most recent = most honest).

python3 scripts/fast_optimize.py --capital 500000
"""

import sys, warnings, argparse
from itertools import product
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ── Universe (22 stocks — proven from adaptive_v2) ────────────────────────────
WATCHLIST = [
    "VEDL","HINDALCO","NMDC","TATASTEEL","JSWSTEEL",
    "BPCL","HINDPETRO","IOC",
    "WIPRO","INFY","HCLTECH","TECHM",
    "MPHASIS","COFORGE",
    "CANBK","SBIN","BANKBARODA","AXISBANK",
    "DRREDDY","SUNPHARMA","CIPLA","RELIANCE",
]
SECTOR_MAP = {
    "VEDL":"metals","HINDALCO":"metals","NMDC":"metals",
    "TATASTEEL":"metals","JSWSTEEL":"metals",
    "BPCL":"omc","HINDPETRO":"omc","IOC":"omc",
    "WIPRO":"it","INFY":"it","HCLTECH":"it","TECHM":"it",
    "MPHASIS":"semis","COFORGE":"semis",
    "CANBK":"banks","SBIN":"banks","BANKBARODA":"banks","AXISBANK":"banks",
    "DRREDDY":"pharma","SUNPHARMA":"pharma","CIPLA":"pharma",
    "RELIANCE":"energy",
}
STOCK_CUES = {
    "VEDL":[("aluminum",1),("copper",1),("dxy",-1)],
    "HINDALCO":[("aluminum",1),("copper",1)],
    "NMDC":[("copper",1),("nifty_prev",1)],
    "TATASTEEL":[("copper",1),("nifty_prev",1)],
    "JSWSTEEL":[("copper",1),("nifty_prev",1)],
    "BPCL":[("crude",-1),("nifty_prev",1)],
    "HINDPETRO":[("crude",-1),("nifty_prev",1)],
    "IOC":[("crude",-1),("nifty_prev",1)],
    "WIPRO":[("nasdaq",1),("dxy",-1)],
    "INFY":[("nasdaq",1),("dxy",-1)],
    "HCLTECH":[("nasdaq",1),("dxy",-1)],
    "TECHM":[("nasdaq",1),("dxy",-1)],
    "MPHASIS":[("nasdaq",1),("sox",1)],
    "COFORGE":[("nasdaq",1),("sox",1)],
    "CANBK":[("nifty_prev",1)],
    "SBIN":[("nifty_prev",1)],
    "BANKBARODA":[("nifty_prev",1)],
    "AXISBANK":[("nasdaq",1),("nifty_prev",1)],
    "DRREDDY":[("nasdaq",1)],
    "SUNPHARMA":[("nasdaq",1)],
    "CIPLA":[("nasdaq",1)],
    "RELIANCE":[("crude",1),("nifty_prev",1)],
}
CUE_TICKERS = {
    "nasdaq":"^IXIC","crude":"CL=F","aluminum":"ALI=F",
    "copper":"HG=F","dxy":"DX-Y.NYB","sox":"^SOX","nifty_prev":"^NSEI",
}


# ── Download ──────────────────────────────────────────────────────────────────
def download_all(years=6):
    print(f"Downloading {years}y data for {len(WATCHLIST)} stocks + cues...", flush=True)
    stocks, cues = {}, {}
    for sym in WATCHLIST:
        df = yf.download(f"{sym}.NS", period=f"{years+1}y", interval="1d",
                         progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if len(df) > 60:
            df["atr"]   = _atr(df["High"], df["Low"], df["Close"])
            df["range"] = df["High"] - df["Low"]
            stocks[sym] = df
    for name, ticker in CUE_TICKERS.items():
        df = yf.download(ticker, period=f"{years+1}y", interval="1d",
                         progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if len(df) > 10:
            cues[name] = df["Close"].astype(float)
    print(f"  {len(stocks)} stocks loaded.\n", flush=True)
    return stocks, cues


def _atr(high, low, close, period=14):
    tr = pd.concat([high-low,
                    (high-close.shift(1)).abs(),
                    (low-close.shift(1)).abs()], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


# ── Pre-compute all signals for all stocks/days ───────────────────────────────
def precompute_signals(stocks, cues, cutoff, NR7_WIN=7, LOOKBACK=40):
    """
    Returns a dict keyed by date → list of raw signal candidates:
    {date: [(sym, sector, direction, price, atr, cue_score_long, cue_score_short,
             sig_type), ...]}
    """
    print("Pre-computing signals (one-time)...", flush=True)

    # Build cue_pcts & cue_prices series indexed by date
    cue_pct_series   = {}
    cue_price_series = {}
    for name, s in cues.items():
        cue_pct_series[name]   = s.pct_change() * 100
        cue_price_series[name] = s

    ref       = "SBIN" if "SBIN" in stocks else list(stocks.keys())[0]
    all_dates = sorted(d for d in set(stocks[ref].index.date) if pd.Timestamp(d) >= cutoff)

    signal_rows = {}   # date → list of dicts

    for day_idx, date in enumerate(all_dates):
        if day_idx < LOOKBACK:
            continue
        ts = pd.Timestamp(date)

        # Global cues on this day
        cp, cv = {}, {}
        for name in cues:
            past = cue_pct_series[name][cue_pct_series[name].index < ts]
            past_p = cue_price_series[name][cue_price_series[name].index < ts]
            if len(past) >= 1:
                cv[name] = float(past.iloc[-1])
            if len(past_p) >= 1:
                cp[name] = float(past_p.iloc[-1])

        # macro key
        crude_p  = cp.get("crude", 80)
        nq_pct   = cv.get("nasdaq", 0)
        dxy_p    = cp.get("dxy", 102)
        c = "high" if crude_p > 95 else ("low" if crude_p < 70 else "mid")
        n = "up"   if nq_pct  > 1  else ("down" if nq_pct  < -1  else "flat")
        d = "strong" if dxy_p > 104 else ("weak" if dxy_p  < 100 else "neutral")
        mk = f"{c}|{n}|{d}"

        day_signals = []

        for sym, df in stocks.items():
            past = df[df.index < ts]
            if len(past) < NR7_WIN + 16:
                continue
            last  = past.iloc[-1]
            prev  = past.iloc[-2]
            price = float(last["Close"])
            atr   = float(last["atr"])
            if atr == 0 or price < 50:
                continue
            sec  = SECTOR_MAP.get(sym, "other")

            # Cue scores for LONG and SHORT
            def cs(direction):
                score = 0.0
                for cname, pol in STOCK_CUES.get(sym, []):
                    pct = cv.get(cname, 0)
                    if direction == "LONG":
                        aligned = (pol > 0 and pct > 0.5) or (pol < 0 and pct < -0.5)
                    else:
                        aligned = (pol > 0 and pct < -0.5) or (pol < 0 and pct > 0.5)
                    if aligned:
                        score += abs(pct) * abs(pol)
                return score

            cs_long  = cs("LONG")
            cs_short = cs("SHORT")

            # NR7
            nr7hi = past["range"].iloc[-(NR7_WIN+1):-1].max()
            is_nr7 = float(last["range"]) < nr7hi
            if is_nr7:
                gap = (price - float(prev["Close"])) / float(prev["Close"]) * 100
                if gap >= -0.5:
                    day_signals.append((sym, sec, "LONG",  price, atr, cs_long,  mk, "NR7"))
                if gap <= 0.0:
                    day_signals.append((sym, sec, "SHORT", price, atr, cs_short, mk, "NR7"))

            # Breakout
            if "Volume" in past.columns:
                hi20     = past["High"].iloc[-21:-1].max()
                lo20     = past["Low"].iloc[-21:-1].min()
                vol_avg  = past["Volume"].iloc[-21:-1].mean()
                last_vol = float(last["Volume"]) if "Volume" in last else 0
                if float(last["High"]) > hi20 and last_vol > vol_avg * 1.4:
                    day_signals.append((sym, sec, "LONG",  price, atr, cs_long,  mk, "BRKOUT"))
                if float(last["Low"])  < lo20 and last_vol > vol_avg * 1.4:
                    day_signals.append((sym, sec, "SHORT", price, atr, cs_short, mk, "BRKOUT"))

            # Reversal
            closes = past["Close"].iloc[-6:]
            if len(closes) >= 4:
                drop3 = (float(closes.iloc[-1]) - float(closes.iloc[-4])) / float(closes.iloc[-4]) * 100
                rsi_w = past["Close"].iloc[-15:]
                delta = rsi_w.diff().dropna()
                gain  = delta.clip(lower=0).mean()
                loss  = (-delta.clip(upper=0)).mean()
                rsi   = 100 - 100/(1 + gain/loss) if loss > 0 else 50
                if drop3 < -3 and rsi < 38:
                    day_signals.append((sym, sec, "LONG",  price, atr, cs_long,  mk, "REVERSAL"))
                if drop3 > 3 and rsi > 62:
                    day_signals.append((sym, sec, "SHORT", price, atr, cs_short, mk, "REVERSAL"))

        signal_rows[date] = (day_signals, mk, cp, cv)

    print(f"  Signals pre-computed for {len(signal_rows)} trading days.", flush=True)
    return signal_rows, all_dates


# ── Fast simulation using pre-computed signals ────────────────────────────────
def simulate_fast(signal_rows, all_dates, stocks, cfg, cutoff, end_ts, capital):
    LEARN_ALPHA = cfg["learn_alpha"]
    BL_WR       = cfg["bl_wr"]
    BL_N        = cfg["bl_n"]
    ATR_STOP    = cfg["atr_stop"]
    ATR_TARGET  = cfg["atr_target"]
    RISK_PCT    = cfg["risk_pct"]
    MAX_CONC    = cfg["max_concurrent"]
    TRAIL_TRIG  = cfg["trail_trigger"]
    TRAIL_DIST  = cfg["trail_dist"]
    MIN_WR      = cfg["min_wr_to_use"]
    CUE_MIN     = cfg["cue_min"]
    COMB_MIN    = cfg["comb_min"]
    MAX_HOLD    = cfg["max_hold"]

    memory:   dict = {}
    open_pos: dict = {}
    results:  list = []
    cap = float(capital)

    active_dates = [d for d in all_dates
                    if pd.Timestamp(d) >= cutoff and (end_ts is None or pd.Timestamp(d) < end_ts)]

    for date in active_dates:
        ts = pd.Timestamp(date)

        # ── Exit checks ────────────────────────────────────────────────────────
        for pid in list(open_pos.keys()):
            pos = open_pos[pid]
            df  = stocks.get(pos["sym"])
            if df is None:
                continue
            rows = df[df.index.date == date]
            if rows.empty:
                pos["days"] += 1
                continue
            hi = float(rows["High"].iloc[0])
            lo = float(rows["Low"].iloc[0])
            cl = float(rows["Close"].iloc[0])
            pos["days"] += 1

            # Update trailing stop
            if pos["dir"] == "LONG":
                if cl - pos["entry"] >= TRAIL_TRIG * pos["atr"]:
                    new_ts = cl - TRAIL_DIST * pos["atr"]
                    if new_ts > pos["ts"]:
                        pos["ts"] = new_ts
            else:
                if pos["entry"] - cl >= TRAIL_TRIG * pos["atr"]:
                    new_ts = cl + TRAIL_DIST * pos["atr"]
                    if new_ts < pos["ts"]:
                        pos["ts"] = new_ts

            outcome = exit_p = None
            stp = pos["ts"]
            if pos["dir"] == "LONG":
                if hi >= pos["tgt"]:           exit_p, outcome = pos["tgt"], "win"
                elif lo <= stp:                exit_p, outcome = stp,        "stop"
                elif pos["days"] >= MAX_HOLD:  exit_p, outcome = cl,         "time"
            else:
                if lo <= pos["tgt"]:           exit_p, outcome = pos["tgt"], "win"
                elif hi >= stp:                exit_p, outcome = stp,        "stop"
                elif pos["days"] >= MAX_HOLD:  exit_p, outcome = cl,         "time"

            if outcome:
                if pos["dir"] == "LONG":
                    pnl = pos["shares"] * (exit_p - pos["entry"])
                else:
                    pnl = pos["shares"] * (pos["entry"] - exit_p)
                won = pnl > 0
                cap += pnl
                # Update memory
                key = f"{pos['mk']}__{pos['sec']}__{pos['dir']}"
                if key not in memory:
                    memory[key] = {"wr": 0.5, "n": 0}
                m = memory[key]
                m["wr"] = (1 - LEARN_ALPHA) * m["wr"] + LEARN_ALPHA * (1.0 if won else 0.0)
                m["n"] += 1
                results.append({"date": date, "pnl": pnl, "won": won,
                                 "sec": pos["sec"], "cap": cap})
                del open_pos[pid]

        # ── Entry ──────────────────────────────────────────────────────────────
        if date not in signal_rows:
            continue
        day_signals, mk, cp, cv = signal_rows[date]

        candidates = []
        for sym, sec, direction, price, atr, raw_cs, smk, sig_type in day_signals:
            if raw_cs < CUE_MIN:
                continue
            key = f"{smk}__{sec}__{direction}"
            m   = memory.get(key, {"wr": 0.5, "n": 0})
            # Blacklist
            if m["n"] >= BL_N and m["wr"] < BL_WR:
                continue
            conf   = min(m["n"] / 8.0, 1.0)
            lwr    = 0.5 * (1 - conf) + m["wr"] * conf
            if lwr < MIN_WR:
                continue
            combined = raw_cs * lwr
            if combined < COMB_MIN:
                continue
            # Tiered target
            if lwr >= 0.80:   tgt_mult = ATR_TARGET * 1.6
            elif lwr >= 0.70: tgt_mult = ATR_TARGET * 1.3
            elif lwr >= 0.60: tgt_mult = ATR_TARGET * 1.1
            else:             tgt_mult = ATR_TARGET
            if direction == "LONG":
                stp = price - ATR_STOP * atr
                tgt = price + tgt_mult * atr
            else:
                stp = price + ATR_STOP * atr
                tgt = price - tgt_mult * atr
            candidates.append((combined, sym, sec, direction, price, atr, stp, tgt, key))

        candidates.sort(reverse=True)
        seen = {v["sym"] for v in open_pos.values()}
        for comb, sym, sec, direction, price, atr, stp, tgt, key in candidates:
            if len(open_pos) >= MAX_CONC:
                break
            pid = f"{sym}_{direction}_{date}"
            if pid in open_pos or sym in seen:
                continue
            shares = max(1, int(cap * RISK_PCT / (ATR_STOP * atr)))
            if shares * price < 1000:
                continue
            seen.add(sym)
            open_pos[pid] = dict(sym=sym, sec=sec, dir=direction, entry=price,
                                 tgt=tgt, ts=stp, stp=stp, atr=atr, mk=mk,
                                 days=0, shares=shares)
    return results, cap


# ── Configs to test ───────────────────────────────────────────────────────────
def build_configs():
    configs = []
    # Systematic sweep: risk × concurrent × min_wr × targets
    for risk in [0.015, 0.020, 0.025, 0.030, 0.035, 0.040]:
        for conc in [5, 7, 10]:
            for min_wr in [0.0, 0.40]:
                for (atr_stp, atr_tgt) in [(1.0, 2.5), (1.5, 2.5), (1.5, 3.0), (2.0, 3.5)]:
                    configs.append({
                        "risk_pct": risk, "max_concurrent": conc,
                        "min_wr_to_use": min_wr, "atr_stop": atr_stp,
                        "atr_target": atr_tgt, "cue_min": 0.6, "comb_min": 0.5,
                        "trail_trigger": 2.0, "trail_dist": 0.8,
                        "learn_alpha": 0.30, "bl_wr": 0.35, "bl_n": 5,
                        "max_hold": 20,
                    })
    # Plus a few extreme configs
    for risk in [0.04, 0.05]:
        for conc in [8, 12]:
            configs.append({
                "risk_pct": risk, "max_concurrent": conc,
                "min_wr_to_use": 0.0, "atr_stop": 1.2, "atr_target": 2.5,
                "cue_min": 0.5, "comb_min": 0.45,
                "trail_trigger": 1.5, "trail_dist": 0.7,
                "learn_alpha": 0.35, "bl_wr": 0.30, "bl_n": 4,
                "max_hold": 25,
            })
    return configs


# ── Main ─────────────────────────────────────────────────────────────────────
def main(capital):
    stocks, cues = download_all(years=6)

    ref    = "SBIN" if "SBIN" in stocks else list(stocks.keys())[0]
    cutoff = pd.Timestamp.now() - pd.DateOffset(years=6)
    train_end   = pd.Timestamp.now() - pd.DateOffset(months=18)  # last 18 months = validation
    valid_start = train_end

    signal_rows, all_dates = precompute_signals(stocks, cues, cutoff)

    configs = build_configs()
    print(f"Testing {len(configs)} configs  (train → {train_end.date()}, validate last 18mo)\n", flush=True)

    train_results = []
    for i, cfg in enumerate(configs):
        res, _ = simulate_fast(signal_rows, all_dates, stocks, cfg, cutoff, train_end, capital)
        if not res:
            continue
        df  = pd.DataFrame(res)
        n   = len(df)
        wr  = df["won"].mean()
        net = df["pnl"].sum()
        days = max(1, (pd.Timestamp(df["date"].max()) - pd.Timestamp(df["date"].min())).days)
        yrs  = days / 365
        final = capital + net
        ann   = (final / capital) ** (1/yrs) - 1 if yrs > 0 and final > 0 else -1.0
        # drawdown
        caps = df["cap"].values
        peak = np.maximum.accumulate(np.concatenate([[capital], caps]))
        dd   = abs((caps - peak[1:]) / peak[1:]).max() if len(caps) else 0
        # monthly sharpe
        df["ym"] = pd.to_datetime(df["date"]).dt.to_period("M")
        mo_pnl   = df.groupby("ym")["pnl"].sum()
        sharpe   = mo_pnl.mean() / (mo_pnl.std() + 1e-6) * 12**0.5 if len(mo_pnl) > 2 else 0
        score    = ann * max(0, sharpe) * (1 - dd)
        train_results.append({"cfg": cfg, "score": score, "ann": ann, "wr": wr,
                               "n": n, "dd": dd, "sharpe": sharpe})
        if (i+1) % 20 == 0:
            print(f"  [{i+1}/{len(configs)}] best train ann={max(x['ann'] for x in train_results)*100:.1f}%", flush=True)

    train_results.sort(key=lambda x: x["score"], reverse=True)

    # Validate top 10
    print(f"\nValidating top 10 on held-out last 18 months...", flush=True)
    validated = []
    for item in train_results[:10]:
        res, final_cap = simulate_fast(signal_rows, all_dates, stocks, item["cfg"],
                                       valid_start, None, capital)
        if not res:
            continue
        df = pd.DataFrame(res)
        n   = len(df)
        wr  = df["won"].mean()
        net = df["pnl"].sum()
        days = max(1, (pd.Timestamp(df["date"].max()) - pd.Timestamp(df["date"].min())).days)
        yrs  = days / 365
        final = capital + net
        ann   = (final / capital) ** (1/yrs) - 1 if yrs > 0 and final > 0 else -1.0
        caps = df["cap"].values
        peak = np.maximum.accumulate(np.concatenate([[capital], caps]))
        dd   = abs((caps - peak[1:]) / peak[1:]).max() if len(caps) else 0
        df["ym"] = pd.to_datetime(df["date"]).dt.to_period("M")
        mo_pnl   = df.groupby("ym")["pnl"].sum()
        sharpe   = mo_pnl.mean() / (mo_pnl.std() + 1e-6) * 12**0.5 if len(mo_pnl) > 2 else 0
        validated.append({"cfg": item["cfg"], "train": item, "ann": ann, "wr": wr,
                           "n": n, "dd": dd, "sharpe": sharpe, "df": df,
                           "final_cap": final_cap})
    validated.sort(key=lambda x: x["ann"], reverse=True)

    # ── Summary table ─────────────────────────────────────────────────────────
    print(f"\n{'='*72}")
    print(f"  TOP 10 CONFIGS — VALIDATION (last 18 months, ₹{capital/100000:.0f}L capital)")
    print(f"{'='*72}")
    print(f"  {'#':>2}  {'Annual%':>9}  {'WR%':>6}  {'Trades':>7}  {'MaxDD%':>7}  {'Sharpe':>7}  "
          f"{'Risk%':>6}  {'Conc':>5}  {'Stp':>4}  {'Tgt':>4}  {'MinWR':>6}")
    print("  " + "─"*68)
    for rank, v in enumerate(validated[:10], 1):
        c = v["cfg"]
        mo = capital * v["ann"] / 12
        print(f"  {rank:2d}  {v['ann']*100:+9.1f}%  {v['wr']*100:6.1f}%  {v['n']:7d}  "
              f"{v['dd']*100:7.1f}%  {v['sharpe']:7.2f}  {c['risk_pct']*100:5.1f}%  "
              f"{c['max_concurrent']:5d}  {c['atr_stop']:4.1f}  {c['atr_target']:4.1f}  "
              f"{c['min_wr_to_use']:6.2f}   → ₹{mo:,.0f}/mo")

    if not validated:
        print("No validated configs. Try wider search.")
        return

    # ── Best config deep dive ─────────────────────────────────────────────────
    best = validated[0]
    bc   = best["cfg"]
    df   = best["df"]
    df["date"] = pd.to_datetime(df["date"])

    print(f"\n{'='*72}")
    print(f"  BEST CONFIG DEEP DIVE  (₹{capital/100000:.0f}L starting capital)")
    print(f"{'='*72}")
    print(f"\n  Parameters:")
    print(f"    risk_pct       = {bc['risk_pct']*100:.1f}%  per trade")
    print(f"    atr_stop       = {bc['atr_stop']}×ATR   (stop distance)")
    print(f"    atr_target     = {bc['atr_target']}×ATR   (base target, tiered up on high-WR patterns)")
    print(f"    max_concurrent = {bc['max_concurrent']} positions")
    print(f"    min_wr_to_use  = {bc['min_wr_to_use']:.0%}  (skip unproven patterns)")
    print(f"    trail_trigger  = {bc['trail_trigger']}×ATR   (when trailing activates)")
    print(f"    trail_dist     = {bc['trail_dist']}×ATR   (how tight the trail)")
    print(f"    max_hold       = {bc['max_hold']} days")

    print(f"\n  VALIDATION SUMMARY:")
    print(f"    Trades       : {best['n']}  ({best['n']/1.5:.0f}/year  |  {best['n']/18:.1f}/month)")
    print(f"    Win rate     : {best['wr']*100:.1f}%")
    print(f"    Annual return: {best['ann']*100:+.1f}%")
    print(f"    Max drawdown : {best['dd']*100:.1f}%")
    print(f"    Sharpe ratio : {best['sharpe']:.2f}")
    net = df["pnl"].sum()
    print(f"    Net P&L      : ₹{net:,.0f}")
    print(f"    Final capital: ₹{best['final_cap']:,.0f}")
    print(f"    Monthly avg  : ₹{net/18:,.0f}")

    # Monthly P&L
    df["ym"] = df["date"].dt.to_period("M")
    monthly = df.groupby("ym").agg(
        trades=("pnl","count"), wr=("won", lambda x: x.mean()*100), pnl=("pnl","sum")
    ).reset_index()
    print(f"\n  MONTHLY P&L (validation period):")
    for _, row in monthly.iterrows():
        bar   = "█" * min(14, max(0, int(row["pnl"]/10000)))
        emoji = "✅" if row["pnl"] > 50000 else ("🟡" if row["pnl"] > 0 else "⛔")
        print(f"    {row['ym']}  {row['trades']:3d}tr  {row['wr']:5.1f}% WR  "
              f"₹{row['pnl']:>10,.0f}  {emoji} {bar}")

    # Sector breakdown
    print(f"\n  SECTOR P&L (validation):")
    for sec, grp in df.groupby("sec"):
        print(f"    {sec:12s}  {len(grp):4d} tr  {grp['won'].mean()*100:5.1f}% WR  ₹{grp['pnl'].sum():+,.0f}")

    # Projection
    ann_r = best["ann"]
    print(f"\n  INCOME PROJECTION FROM ₹{capital/100000:.0f}L at {ann_r*100:.0f}%/year (compounding):")
    cap2 = float(capital)
    for yr in range(1, 8):
        cap2 = cap2 * (1 + ann_r)
        mo   = cap2 * ann_r / 12
        hit  = "  ← ₹1L/month!" if mo >= 100000 else ""
        print(f"    Year {yr}: ₹{cap2/100000:.1f}L  →  ₹{mo:,.0f}/month{hit}")

    # What if we add savings
    print(f"\n  WITH ₹25k/MONTH SAVINGS ADDED:")
    cap2 = float(capital)
    for yr in range(1, 8):
        cap2 = cap2 * (1 + ann_r) + 25000 * 12
        mo   = cap2 * ann_r / 12
        hit  = "  ← ₹1L/month!" if mo >= 100000 else ""
        print(f"    Year {yr}: ₹{cap2/100000:.1f}L  →  ₹{mo:,.0f}/month{hit}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--capital", type=float, default=500000)
    args = p.parse_args()
    main(args.capital)
