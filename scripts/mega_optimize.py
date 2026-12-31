#!/usr/bin/env python3
"""
Mega Optimizer — exhaustive search for maximum monthly income from ₹5L.

Approach:
  1. Download 6 years of data (Nifty50 liquid stocks)
  2. Random-search 120 parameter combinations
  3. Walk-forward: train years 1-4, validate years 5-6
  4. Score = (validation annual return) × (1 - max_drawdown_penalty)
  5. Show top 5 configs + run best config with ₹5L capital

Parameters explored:
  risk_pct      : 0.015 … 0.04   (per-trade risk as % of capital)
  atr_stop      : 0.8 … 2.0
  atr_target    : 1.5 … 4.0
  cue_min       : 0.5 … 1.5
  comb_min      : 0.4 … 0.8
  max_concurrent: 4 … 12
  trail_trigger : 1.2 … 2.5     (trailing stop activation)
  trail_dist    : 0.5 … 1.2     (how tight the trail is)
  min_wr_to_use : 0.35 … 0.60   (only trade patterns learned ≥ this WR)
  signals       : all combos of NR7, BRKOUT, REVERSAL

Usage:
  python3 scripts/mega_optimize.py --n 120 --capital 500000
"""

import argparse
import random
import warnings
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")
random.seed(42)
np.random.seed(42)

# ── Extended universe — top 35 liquid Nifty stocks ────────────────────────────
WATCHLIST = [
    # Metals
    "VEDL","HINDALCO","NMDC","TATASTEEL","JSWSTEEL",
    # OMC
    "BPCL","HINDPETRO","IOC",
    # IT
    "HEXT","WIPRO","INFY","HCLTECH","TECHM",
    # Semi/midcap IT
    "MPHASIS","COFORGE","LTIM",
    # Banks
    "CANBK","SBIN","BANKBARODA","AXISBANK","ICICIBANK","KOTAKBANK",
    # Pharma
    "DRREDDY","SUNPHARMA","CIPLA",
    # Auto
    "TATAMOTORS","BAJAJ-AUTO",
    # Conglomerate/Energy
    "RELIANCE","ONGC",
    # Consumer/FMCG (added back with lower weight)
    "ITC",
    # Cement/Infra
    "ULTRACEMCO","SHREECEM",
    # Diversified
    "ADANIENT","ADANIPORTS",
]

SECTOR_MAP = {
    "VEDL":"metals","HINDALCO":"metals","NMDC":"metals","TATASTEEL":"metals","JSWSTEEL":"metals",
    "BPCL":"omc","HINDPETRO":"omc","IOC":"omc",
    "HEXT":"it","WIPRO":"it","INFY":"it","HCLTECH":"it","TECHM":"it",
    "MPHASIS":"semis","COFORGE":"semis","LTIM":"semis",
    "CANBK":"banks","SBIN":"banks","BANKBARODA":"banks","AXISBANK":"banks",
    "ICICIBANK":"banks","KOTAKBANK":"banks",
    "DRREDDY":"pharma","SUNPHARMA":"pharma","CIPLA":"pharma",
    "TATAMOTORS":"auto","BAJAJ-AUTO":"auto",
    "RELIANCE":"energy","ONGC":"energy",
    "ITC":"fmcg",
    "ULTRACEMCO":"cement","SHREECEM":"cement",
    "ADANIENT":"infra","ADANIPORTS":"infra",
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
    "LTIM":[("nasdaq",+1),("sox",+1)],
    "CANBK":[("nifty_prev",+1)],
    "SBIN":[("nifty_prev",+1)],
    "BANKBARODA":[("nifty_prev",+1)],
    "AXISBANK":[("nasdaq",+1),("nifty_prev",+1)],
    "ICICIBANK":[("nasdaq",+1),("nifty_prev",+1)],
    "KOTAKBANK":[("nasdaq",+1),("nifty_prev",+1)],
    "DRREDDY":[("nasdaq",+1)],
    "SUNPHARMA":[("nasdaq",+1)],
    "CIPLA":[("nasdaq",+1)],
    "TATAMOTORS":[("nasdaq",+1),("crude",-1)],
    "BAJAJ-AUTO":[("nifty_prev",+1)],
    "RELIANCE":[("crude",+1),("nifty_prev",+1)],
    "ONGC":[("crude",+1)],
    "ITC":[("nifty_prev",+1)],
    "ULTRACEMCO":[("nifty_prev",+1)],
    "SHREECEM":[("nifty_prev",+1)],
    "ADANIENT":[("nifty_prev",+1)],
    "ADANIPORTS":[("nifty_prev",+1)],
}

CUE_TICKERS = {
    "nasdaq":"^IXIC","crude":"CL=F","aluminum":"ALI=F",
    "copper":"HG=F","dxy":"DX-Y.NYB","sox":"^SOX","nifty_prev":"^NSEI",
}

# ── Dataclass for config ───────────────────────────────────────────────────────
@dataclass
class Config:
    risk_pct:       float = 0.020
    atr_stop:       float = 1.50
    atr_target:     float = 2.50
    cue_min:        float = 0.80
    comb_min:       float = 0.60
    max_concurrent: int   = 6
    trail_trigger:  float = 2.00
    trail_dist:     float = 1.00
    min_wr_to_use:  float = 0.00   # skip pattern if learned WR < this
    use_nr7:        bool  = True
    use_brkout:     bool  = True
    use_reversal:   bool  = True
    learn_alpha:    float = 0.30
    bl_wr:          float = 0.35
    bl_n:           int   = 5
    max_hold:       int   = 20
    atr_period:     int   = 14
    nr7_window:     int   = 7
    lookback:       int   = 40


# ── Helper functions ───────────────────────────────────────────────────────────
def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def macro_key(crude_p: float, nasdaq_pct: float, dxy_p: float) -> str:
    c = "high" if crude_p > 95 else ("low" if crude_p < 70 else "mid")
    n = "up"   if nasdaq_pct > 1 else ("down" if nasdaq_pct < -1 else "flat")
    d = "strong" if dxy_p > 104 else ("weak" if dxy_p < 100 else "neutral")
    return f"{c}|{n}|{d}"


def get_learned(memory: dict, mk: str, sector: str, direction: str) -> float:
    key  = f"{mk}__{sector}__{direction}"
    w    = memory.get(key, {"win_rate": 0.5, "n": 0})
    conf = min(w["n"] / 8.0, 1.0)
    return 0.5 * (1 - conf) + w["win_rate"] * conf


def is_blacklisted(memory: dict, mk: str, sector: str, direction: str, cfg: Config) -> bool:
    key = f"{mk}__{sector}__{direction}"
    w   = memory.get(key, {"win_rate": 0.5, "n": 0})
    return w["n"] >= cfg.bl_n and w["win_rate"] < cfg.bl_wr


def update_memory(memory: dict, mk: str, sector: str, direction: str,
                  won: bool, cfg: Config) -> None:
    key = f"{mk}__{sector}__{direction}"
    if key not in memory:
        memory[key] = {"win_rate": 0.5, "n": 0}
    w = memory[key]
    w["win_rate"] = (1 - cfg.learn_alpha) * w["win_rate"] + cfg.learn_alpha * (1.0 if won else 0.0)
    w["n"] += 1


def cue_score(symbol: str, cue_pcts: dict, direction: str) -> float:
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


# ── Tiered target based on learned WR ─────────────────────────────────────────
def tiered_target(learned_wr: float, base_tgt: float, atr: float) -> float:
    if learned_wr >= 0.80:
        mult = base_tgt * 1.6
    elif learned_wr >= 0.70:
        mult = base_tgt * 1.3
    elif learned_wr >= 0.60:
        mult = base_tgt * 1.1
    else:
        mult = base_tgt
    return mult * atr


# ── Core simulation ────────────────────────────────────────────────────────────
def simulate(stocks: dict, cues: dict, cfg: Config,
             cutoff: pd.Timestamp, end_ts: Optional[pd.Timestamp],
             start_capital: float) -> tuple[list[dict], dict, float]:

    ref = "SBIN" if "SBIN" in stocks else list(stocks.keys())[0]
    all_dates = sorted(d for d in set(stocks[ref].index.date) if pd.Timestamp(d) >= cutoff)
    if end_ts:
        all_dates = [d for d in all_dates if pd.Timestamp(d) < end_ts]

    memory:   dict = {}
    open_pos: dict = {}
    results:  list = []
    capital = float(start_capital)

    for day_idx, date in enumerate(all_dates):
        ts = pd.Timestamp(date)

        cue_pcts:   dict = {}
        cue_prices: dict = {}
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

            # Update trailing stop
            if pos["dir"] == "LONG":
                profit_pts = cl - pos["entry"]
                if profit_pts >= cfg.trail_trigger * pos["atr"]:
                    new_trail = cl - cfg.trail_dist * pos["atr"]
                    if new_trail > pos["trail_stp"]:
                        pos["trail_stp"] = new_trail
            else:
                profit_pts = pos["entry"] - cl
                if profit_pts >= cfg.trail_trigger * pos["atr"]:
                    new_trail = cl + cfg.trail_dist * pos["atr"]
                    if new_trail < pos["trail_stp"]:
                        pos["trail_stp"] = new_trail

            outcome = exit_p = None
            active_stop = pos["trail_stp"] if pos["trail_stp"] != pos["stp"] else pos["stp"]

            if pos["dir"] == "LONG":
                if hi >= pos["tgt"]:             exit_p, outcome = pos["tgt"], "win"
                elif lo <= active_stop:          exit_p, outcome = active_stop, "stop"
                elif pos["days"] >= cfg.max_hold: exit_p, outcome = cl, "time"
            else:
                if lo <= pos["tgt"]:              exit_p, outcome = pos["tgt"], "win"
                elif hi >= active_stop:           exit_p, outcome = active_stop, "stop"
                elif pos["days"] >= cfg.max_hold:  exit_p, outcome = cl, "time"

            if outcome:
                won  = outcome in ("win",) or (outcome == "time" and (
                    (pos["dir"] == "LONG"  and exit_p > pos["entry"]) or
                    (pos["dir"] == "SHORT" and exit_p < pos["entry"])
                ))
                shares = pos["shares"]
                if pos["dir"] == "LONG":
                    pnl = shares * (exit_p - pos["entry"])
                else:
                    pnl = shares * (pos["entry"] - exit_p)
                capital += pnl
                update_memory(memory, pos["mk"], pos["sec"], pos["dir"], won, cfg)
                results.append({
                    "date": str(date), "sym": pos["sym"], "sec": pos["sec"],
                    "dir": pos["dir"], "outcome": outcome, "won": won,
                    "pnl": round(pnl, 0), "days": pos["days"],
                    "mk": pos["mk"], "capital_after": round(capital, 0),
                })
                del open_pos[pid]

        if day_idx < cfg.lookback:
            continue

        # ── Scan for new entries ───────────────────────────────────────────────
        candidates = []
        for sym, df in stocks.items():
            past  = df[df.index < ts]
            if len(past) < cfg.nr7_window + cfg.atr_period + 10:
                continue
            last  = past.iloc[-1]
            prev  = past.iloc[-2]
            price = float(last["Close"])
            atr   = float(last["atr"])
            if atr == 0 or price < 50:
                continue
            sec = SECTOR_MAP.get(sym, "other")

            # Compute signals
            signals_found = []

            # 1. NR7 signal
            if cfg.use_nr7:
                nr7_hi = past["range"].iloc[-(cfg.nr7_window + 1):-1].max()
                if float(last["range"]) < nr7_hi:
                    gap = (price - float(prev["Close"])) / float(prev["Close"]) * 100
                    for d in ["LONG", "SHORT"]:
                        if d == "LONG"  and gap < -0.5: continue
                        if d == "SHORT" and gap >  0.0: continue
                        signals_found.append(("NR7", d))

            # 2. Breakout signal (20-day high + volume surge)
            if cfg.use_brkout and "Volume" in past.columns:
                hi20 = past["High"].iloc[-21:-1].max()
                vol_avg = past["Volume"].iloc[-21:-1].mean()
                if float(last["High"]) > hi20 and float(last["Volume"]) > vol_avg * 1.4:
                    signals_found.append(("BRKOUT", "LONG"))
                lo20 = past["Low"].iloc[-21:-1].min()
                if float(last["Low"]) < lo20 and float(last["Volume"]) > vol_avg * 1.4:
                    signals_found.append(("BRKOUT", "SHORT"))

            # 3. Oversold reversal
            if cfg.use_reversal:
                closes = past["Close"].iloc[-6:]
                if len(closes) >= 4:
                    drop3 = (float(closes.iloc[-1]) - float(closes.iloc[-4])) / float(closes.iloc[-4]) * 100
                    rsi_window = past["Close"].iloc[-15:]
                    delta = rsi_window.diff().dropna()
                    gain = delta.clip(lower=0).mean()
                    loss = (-delta.clip(upper=0)).mean()
                    rsi  = 100 - (100 / (1 + gain / loss)) if loss != 0 else 50
                    if drop3 < -3 and rsi < 38:
                        signals_found.append(("REVERSAL", "LONG"))
                    if drop3 > 3 and rsi > 62:
                        signals_found.append(("REVERSAL", "SHORT"))

            for sig_type, direction in signals_found:
                if is_blacklisted(memory, mk, sec, direction, cfg):
                    continue
                cs = cue_score(sym, cue_pcts, direction)
                if cs < cfg.cue_min:
                    continue
                ls = get_learned(memory, mk, sec, direction)
                if ls < cfg.min_wr_to_use:
                    continue
                combined = cs * ls
                if combined < cfg.comb_min:
                    continue

                stop   = price - cfg.atr_stop * atr   if direction == "LONG" else price + cfg.atr_stop * atr
                target_dist = tiered_target(ls, cfg.atr_target, atr)
                target = price + target_dist if direction == "LONG" else price - target_dist
                candidates.append((combined, sym, direction, price, stop, target, sec, mk, atr, sig_type))

        candidates.sort(key=lambda x: x[0], reverse=True)
        seen = {v["sym"] for v in open_pos.values()}

        for comb, sym, direction, price, stop, target, sec, mkey, atr, sig in candidates:
            if len(open_pos) >= cfg.max_concurrent:
                break
            pid = f"{sym}_{direction}_{date}"
            if pid in open_pos or sym in seen:
                continue
            risk_amt = capital * cfg.risk_pct
            shares   = max(1, int(risk_amt / (cfg.atr_stop * atr)))
            if shares * price < 1000:
                continue
            seen.add(sym)
            open_pos[pid] = dict(
                sym=sym, sec=sec, dir=direction, entry=price,
                stp=stop, tgt=target, trail_stp=stop, mk=mkey,
                days=0, shares=shares, atr=atr, sig=sig,
            )

    return results, memory, capital


# ── Score a config ────────────────────────────────────────────────────────────
def score_config(results: list, start_capital: float) -> dict:
    if not results:
        return {"annual_ret": -1.0, "wr": 0.0, "n": 0, "sharpe": -1.0, "max_dd": 1.0}
    df = pd.DataFrame(results)
    df["date"] = pd.to_datetime(df["date"])
    n    = len(df)
    wr   = df["won"].mean()
    net  = df["pnl"].sum()
    # Compute annual return
    days = max(1, (df["date"].max() - df["date"].min()).days)
    years = days / 365
    final  = start_capital + net
    annual = (final / start_capital) ** (1 / years) - 1 if years > 0 and final > 0 else -1.0
    # Sharpe (monthly returns)
    df["ym"] = df["date"].dt.to_period("M")
    monthly = df.groupby("ym")["pnl"].sum()
    if len(monthly) > 2:
        sharpe = monthly.mean() / (monthly.std() + 1e-6) * (12 ** 0.5)
    else:
        sharpe = 0.0
    # Max drawdown on capital curve
    cap_arr = df["capital_after"].values
    if len(cap_arr) > 0:
        peak = np.maximum.accumulate(np.concatenate([[start_capital], cap_arr]))
        dd   = (cap_arr - peak[1:]) / peak[1:]
        max_dd = abs(dd.min()) if len(dd) > 0 else 0
    else:
        max_dd = 0
    return {"annual_ret": annual, "wr": wr, "n": n, "sharpe": sharpe, "max_dd": max_dd}


# ── Download data ─────────────────────────────────────────────────────────────
def download_all(years: int = 7) -> tuple[dict, dict]:
    print(f"Downloading {years}y data for {len(WATCHLIST)} stocks + 7 cues...")
    stocks = {}
    for sym in WATCHLIST:
        df = yf.download(sym + ".NS", period=f"{years+1}y", interval="1d",
                         progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        if len(df) > 80:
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


# ── Random config generator ───────────────────────────────────────────────────
def random_config(rng: random.Random) -> Config:
    sig_combos = [
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (True, True, False),
        (True, False, True),
        (False, True, True),
        (True, True, True),
    ]
    use_nr7, use_brkout, use_rev = rng.choice(sig_combos)
    return Config(
        risk_pct       = rng.choice([0.015, 0.020, 0.025, 0.030, 0.035, 0.040]),
        atr_stop       = rng.choice([0.8, 1.0, 1.2, 1.5, 1.8, 2.0]),
        atr_target     = rng.choice([1.5, 2.0, 2.5, 3.0, 3.5, 4.0]),
        cue_min        = rng.choice([0.4, 0.5, 0.6, 0.8, 1.0, 1.2]),
        comb_min       = rng.choice([0.35, 0.45, 0.55, 0.65, 0.75]),
        max_concurrent = rng.choice([4, 5, 6, 7, 8, 10]),
        trail_trigger  = rng.choice([1.2, 1.5, 2.0, 2.5]),
        trail_dist     = rng.choice([0.5, 0.7, 0.8, 1.0, 1.2]),
        min_wr_to_use  = rng.choice([0.0, 0.35, 0.40, 0.45, 0.50]),
        use_nr7        = use_nr7,
        use_brkout     = use_brkout,
        use_reversal   = use_rev,
        learn_alpha    = rng.choice([0.20, 0.25, 0.30, 0.35]),
        bl_wr          = rng.choice([0.30, 0.35, 0.40]),
        bl_n           = rng.choice([4, 5, 6]),
        max_hold       = rng.choice([15, 20, 25, 30]),
    )


# ── Main ─────────────────────────────────────────────────────────────────────
def main(n_configs: int, capital: float) -> None:
    stocks, cues = download_all(years=7)

    ref    = "SBIN" if "SBIN" in stocks else list(stocks.keys())[0]
    all_ts = sorted(stocks[ref].index)
    cutoff_all  = all_ts[0] + pd.DateOffset(years=1)    # skip first year for warmup
    train_end   = pd.Timestamp.now() - pd.DateOffset(years=2)  # train on older years
    valid_start = train_end
    valid_end   = None                                          # up to now

    print(f"Walk-forward split:")
    print(f"  Train period : {cutoff_all.date()} → {train_end.date()}")
    print(f"  Valid period : {valid_start.date()} → today")
    print(f"  Running {n_configs} random configs on TRAIN, then validating top-10...\n")

    rng     = random.Random(42)
    results_train = []

    for i in range(n_configs):
        cfg  = random_config(rng)
        res, _, _ = simulate(stocks, cues, cfg, cutoff_all, train_end, capital)
        sc   = score_config(res, capital)
        if i % 20 == 0:
            print(f"  [{i+1:3d}/{n_configs}] best so far: "
                  f"{max((x['score'] for x in results_train), default=0.0):.3f}")
        # Composite score: annual return weighted by Sharpe, penalised for drawdown
        composite = sc["annual_ret"] * max(0, sc["sharpe"]) * (1 - sc["max_dd"])
        results_train.append({"cfg": cfg, "score": composite, "train": sc})

    results_train.sort(key=lambda x: x["score"], reverse=True)
    top10 = results_train[:10]

    print("\nValidating top 10 on HELD-OUT period...")
    validated = []
    for item in top10:
        res, mem, final = simulate(stocks, cues, item["cfg"], valid_start, valid_end, capital)
        sc = score_config(res, capital)
        validated.append({"cfg": item["cfg"], "train": item["train"], "valid": sc,
                          "memory": mem, "results": res, "final_cap": final})

    validated.sort(key=lambda x: x["valid"]["annual_ret"], reverse=True)

    print(f"\n{'='*72}")
    print(f"  TOP 5 CONFIGS — VALIDATION RESULTS (on held-out {valid_start.date()} → now)")
    print(f"{'='*72}")
    header = f"  {'#':>2}  {'Annual%':>8}  {'WR%':>6}  {'Trades':>7}  {'MaxDD%':>7}  {'Sharpe':>7}  Signals"
    print(header)
    print("  " + "─" * 68)
    for rank, v in enumerate(validated[:5], 1):
        c   = v["cfg"]
        sc  = v["valid"]
        sigs = "+".join(s for s, b in [("NR7",c.use_nr7),("BRK",c.use_brkout),("REV",c.use_reversal)] if b)
        print(f"  {rank:2d}  {sc['annual_ret']*100:+8.1f}%  {sc['wr']*100:6.1f}%  "
              f"{sc['n']:7d}  {sc['max_dd']*100:7.1f}%  {sc['sharpe']:7.2f}  {sigs}")

    # ── Full report for best config ────────────────────────────────────────────
    best = validated[0]
    bc   = best["cfg"]
    bs   = best["valid"]

    print(f"\n{'='*72}")
    print(f"  BEST CONFIG FULL REPORT  (₹{capital/100000:.0f}L starting capital)")
    print(f"{'='*72}")
    print(f"\n  Config parameters:")
    print(f"    risk_pct       = {bc.risk_pct:.3f}  ({bc.risk_pct*100:.1f}% of capital per trade)")
    print(f"    atr_stop       = {bc.atr_stop}")
    print(f"    atr_target     = {bc.atr_target} (base, tiered upward on high-WR patterns)")
    print(f"    cue_min        = {bc.cue_min}")
    print(f"    comb_min       = {bc.comb_min}")
    print(f"    max_concurrent = {bc.max_concurrent}")
    print(f"    trail_trigger  = {bc.trail_trigger}×ATR")
    print(f"    trail_dist     = {bc.trail_dist}×ATR")
    print(f"    min_wr_to_use  = {bc.min_wr_to_use:.0%} (skip patterns with lower learned WR)")
    print(f"    signals        = {'NR7 ' if bc.use_nr7 else ''}{'BRKOUT ' if bc.use_brkout else ''}{'REVERSAL' if bc.use_reversal else ''}")
    print(f"    learn_alpha    = {bc.learn_alpha}")
    print(f"    max_hold       = {bc.max_hold} days")

    df = pd.DataFrame(best["results"])
    if df.empty:
        print("\n  No trades in validation period.")
        return
    df["date"] = pd.to_datetime(df["date"])

    print(f"\n  VALIDATION PERIOD SUMMARY:")
    print(f"    Trades        : {bs['n']}  ({bs['n']/2:.0f}/year  |  {bs['n']/24:.1f}/month)")
    print(f"    Win rate      : {bs['wr']*100:.1f}%")
    print(f"    Annual return : {bs['annual_ret']*100:+.1f}%")
    print(f"    Max drawdown  : {bs['max_dd']*100:.1f}%")
    print(f"    Sharpe ratio  : {bs['sharpe']:.2f}")
    print(f"    Net P&L       : ₹{df['pnl'].sum():,.0f}")
    print(f"    Final capital : ₹{best['final_cap']:,.0f}")

    print(f"\n  CAPITAL GROWTH BY YEAR (validation only):")
    df["year"] = df["date"].dt.year
    cur = capital
    print(f"    {'Year':>6}  {'Trades':>7}  {'WR%':>6}  {'P&L':>12}  {'Capital':>12}  {'Monthly':>12}")
    print(f"    {'─'*60}")
    for yr, grp in df.groupby("year"):
        yp  = grp["pnl"].sum()
        ywr = grp["won"].mean() * 100
        cur += yp
        print(f"    {yr:>6}  {len(grp):>7}  {ywr:>5.1f}%  ₹{yp:>10,.0f}  ₹{cur:>10,.0f}  ₹{yp/12:>9,.0f}/mo")

    # Monthly bar chart
    df["ym"] = df["date"].dt.to_period("M")
    monthly = df.groupby("ym").agg(
        trades=("pnl","count"), wr=("won", lambda x: x.mean()*100), pnl=("pnl","sum")
    ).reset_index()
    print(f"\n  MONTHLY P&L:")
    for _, row in monthly.iterrows():
        bar = "█" * min(12, max(0, int(row["pnl"] / 15000)))
        emoji = "✅" if row["pnl"] > 50000 else ("🟡" if row["pnl"] > 0 else "⛔")
        print(f"    {row['ym']}  {row['trades']:3d}tr  {row['wr']:5.1f}% WR  ₹{row['pnl']:>10,.0f}  {emoji} {bar}")

    # Sector breakdown
    print(f"\n  SECTOR P&L:")
    for sec, grp in df.groupby("sec"):
        swr = grp["won"].mean() * 100
        sp  = grp["pnl"].sum()
        print(f"    {sec:12s}  {len(grp):4d} trades  {swr:5.1f}% WR  ₹{sp:+,.0f}")

    # Signal breakdown
    if "sig" in df.columns:
        print(f"\n  SIGNAL TYPE P&L:")
        for sig, grp in df.groupby("sig"):
            swr = grp["won"].mean() * 100
            sp  = grp["pnl"].sum()
            print(f"    {sig:12s}  {len(grp):4d} trades  {swr:5.1f}% WR  ₹{sp:+,.0f}")

    # Top learned patterns
    mem = best["memory"]
    pat_rows = [
        {"pattern": k, "wr": v["win_rate"]*100, "n": v["n"]}
        for k, v in mem.items() if v["n"] >= 5
    ]
    if pat_rows:
        pat_df = pd.DataFrame(pat_rows).sort_values("wr", ascending=False)
        print(f"\n  TOP LEARNED PATTERNS (n≥5):")
        for _, r in pat_df.head(10).iterrows():
            print(f"    {r['pattern']:50s}  {r['wr']:5.1f}% WR  n={r['n']:.0f}")

    # Monthly income projection with compounding
    annual_r = bs["annual_ret"]
    print(f"\n  MONTHLY INCOME PROJECTION FROM ₹{capital/100000:.0f}L at {annual_r*100:.0f}%/year:")
    cap = capital
    for yr in range(1, 8):
        cap = cap * (1 + annual_r)
        mo  = cap * annual_r / 12
        hit = "  ← ₹1L/month!" if mo >= 100000 else ""
        print(f"    Year {yr}: ₹{cap/100000:.1f}L  →  ₹{mo:,.0f}/month{hit}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n",       type=int,   default=120,    help="Number of random configs to test")
    p.add_argument("--capital", type=float, default=500000, help="Starting capital in rupees")
    p.parse_args()
    args = p.parse_args()
    main(args.n, args.capital)
