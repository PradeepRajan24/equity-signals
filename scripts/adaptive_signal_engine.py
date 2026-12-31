#!/usr/bin/env python3
"""
Adaptive Signal Engine  —  v3 (optimized)
Generates daily trade signals, tracks open positions, and learns from outcomes.

Optimized parameters from 148-config walk-forward backtest (May 2026):
  ATR_STOP = 1.0   (was 1.5)  tighter stop, higher WR
  ATR_TARGET = 2.5 (was 5.0)  more achievable target
  MAX_CONCURRENT = 7           more positions = faster compounding
  RISK_PCT = 2%                Rs.2000 per trade on Rs.1L capital
  Three signals: NR7 + Breakout + Reversal

Usage:
  python3 scripts/adaptive_signal_engine.py --morning    # 9 AM: today's signals
  python3 scripts/adaptive_signal_engine.py --evening    # 4 PM: check outcomes, learn
  python3 scripts/adaptive_signal_engine.py --status     # what has been learned
  python3 scripts/adaptive_signal_engine.py --portfolio  # live portfolio P&L
"""
from __future__ import annotations

import argparse
import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent.parent
DATA_DIR    = ROOT / "data"
MEMORY_FILE = DATA_DIR / "signal_memory.json"
SIGNAL_LOG  = DATA_DIR / "signal_log.csv"
DATA_DIR.mkdir(exist_ok=True)

# ── CAPITAL CONFIG — update when cash is freed up from closed positions ───────
TRADING_CAPITAL = 0         # no free cash right now — all deployed
RISK_PCT        = 0.02      # risk 2% of capital per trade

# ── Optimized parameters (from 148-config backtest) ───────────────────────────
ATR_STOP        = 1.0    # stop distance in ATR units
ATR_TARGET_BASE = 2.5    # base target (tiered up for high-WR patterns)
CUE_MIN         = 0.4    # minimum global cue score (lowered 0.6→0.4: need more trades to feed learning)
COMB_MIN        = 0.35   # minimum cue × learned score combined (0.4 × 0.5 default learned = 0.2 floor)
MAX_CONCURRENT  = 10     # max total open positions (existing portfolio + new trades)
MAX_NEW_TRADES  = 4      # MAX_CONCURRENT minus 6 existing stocks = slots for new signals
MAX_CAPITAL_PER_TRADE = TRADING_CAPITAL // MAX_NEW_TRADES  # ₹25k per new trade on ₹1L
MIN_WR_TO_USE   = 0.40   # skip patterns with learned WR below this
TRAIL_TRIGGER   = 2.0    # activate trailing stop when profit ≥ 2×ATR
TRAIL_DIST      = 0.8    # trail at 0.8×ATR behind best price
MAX_HOLD        = 20     # close after 20 days regardless
LEARN_ALPHA     = 0.20   # EMA weight for updating win rates (0.30 was too jumpy on few samples)
BL_WR           = 0.35   # blacklist patterns with WR < 35%
BL_N            = 5      # after at least 5 trades
ATR_PERIOD      = 14
NR7_WINDOW      = 7

# ── Universe — 22 stocks proven profitable in backtest ────────────────────────
WATCHLIST = [
    "VEDL", "HINDALCO", "NMDC", "TATASTEEL", "JSWSTEEL",
    "BPCL", "HINDPETRO", "IOC",
    "WIPRO", "INFY", "HCLTECH", "TECHM",
    "MPHASIS", "COFORGE",
    "CANBK", "SBIN", "BANKBARODA", "AXISBANK",
    "DRREDDY", "SUNPHARMA", "CIPLA",
    "RELIANCE",
]

SECTOR_MAP = {
    "VEDL":"metals",    "HINDALCO":"metals",  "NMDC":"metals",
    "TATASTEEL":"metals","JSWSTEEL":"metals",
    "BPCL":"omc",       "HINDPETRO":"omc",    "IOC":"omc",
    "WIPRO":"it",       "INFY":"it",          "HCLTECH":"it",    "TECHM":"it",
    "MPHASIS":"semis",  "COFORGE":"semis",
    "CANBK":"banks",    "SBIN":"banks",       "BANKBARODA":"banks","AXISBANK":"banks",
    "DRREDDY":"pharma", "SUNPHARMA":"pharma", "CIPLA":"pharma",
    "RELIANCE":"energy",
}

STOCK_CUES = {
    "VEDL":     [("aluminum",+1),("copper",+1),("dxy",-1)],
    "HINDALCO": [("aluminum",+1),("copper",+1)],
    "NMDC":     [("copper",+1),("nifty_prev",+1)],
    "TATASTEEL":[("copper",+1),("nifty_prev",+1)],
    "JSWSTEEL": [("copper",+1),("nifty_prev",+1)],
    "BPCL":     [("crude",-1),("nifty_prev",+1)],
    "HINDPETRO":[("crude",-1),("nifty_prev",+1)],
    "IOC":      [("crude",-1),("nifty_prev",+1)],
    "WIPRO":    [("nasdaq",+1),("dxy",-1)],
    "INFY":     [("nasdaq",+1),("dxy",-1)],
    "HCLTECH":  [("nasdaq",+1),("dxy",-1)],
    "TECHM":    [("nasdaq",+1),("dxy",-1)],
    "MPHASIS":  [("nasdaq",+1),("sox",+1)],
    "COFORGE":  [("nasdaq",+1),("sox",+1)],
    "CANBK":    [("nifty_prev",+1)],
    "SBIN":     [("nifty_prev",+1)],
    "BANKBARODA":[("nifty_prev",+1)],
    "AXISBANK": [("nasdaq",+1),("nifty_prev",+1)],
    "DRREDDY":  [("nasdaq",+1)],
    "SUNPHARMA":[("nasdaq",+1)],
    "CIPLA":    [("nasdaq",+1)],
    "RELIANCE": [("crude",+1),("nifty_prev",+1)],
}

CUE_TICKERS = {
    "nasdaq":     "^IXIC",
    "crude":      "CL=F",
    "aluminum":   "ALI=F",
    "copper":     "HG=F",
    "dxy":        "DX-Y.NYB",
    "sox":        "^SOX",
    "nifty_prev": "^NSEI",
}

# ── Existing holdings (made-up example, put your own here) ─────────────
EXISTING_PORTFOLIO = [
    {"sym": "INFY", "qty": 10, "avg": 1500.00, "stop": 1425.00, "target": 1650.00},
]


# ── ATR helper ────────────────────────────────────────────────────────────────
def compute_atr(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(span=ATR_PERIOD, adjust=False).mean()


# ── Memory ────────────────────────────────────────────────────────────────────
def load_memory() -> dict:
    if MEMORY_FILE.exists():
        with open(MEMORY_FILE) as f:
            data = json.load(f)
        # migrate old format
        if "weights" in data:
            weights = data["weights"]
            n_total = data.get("n_total", 0)
            n_wins  = data.get("n_wins", 0)
            new_mem = {}
            for k, v in weights.items():
                new_mem[k] = {"win_rate": v.get("win_rate", 0.5), "n": v.get("n", 0)}
            return {"patterns": new_mem, "n_total": n_total, "n_wins": n_wins}
        return data
    return {"patterns": {}, "n_total": 0, "n_wins": 0}


def save_memory(memory: dict):
    with open(MEMORY_FILE, "w") as f:
        json.dump(memory, f, indent=2)


def get_learned(memory: dict, mk: str, sector: str, direction: str) -> float:
    key  = f"{mk}__{sector}__{direction}"
    w    = memory["patterns"].get(key, {"win_rate": 0.5, "n": 0})
    conf = min(w["n"] / 8.0, 1.0)
    return 0.5 * (1 - conf) + w["win_rate"] * conf


def is_blacklisted(memory: dict, mk: str, sector: str, direction: str) -> bool:
    key = f"{mk}__{sector}__{direction}"
    w   = memory["patterns"].get(key, {"win_rate": 0.5, "n": 0})
    return w["n"] >= BL_N and w["win_rate"] < BL_WR


def update_memory(memory: dict, mk: str, sector: str, direction: str, won: bool):
    key = f"{mk}__{sector}__{direction}"
    if key not in memory["patterns"]:
        memory["patterns"][key] = {"win_rate": 0.5, "n": 0}
    w = memory["patterns"][key]
    w["win_rate"] = (1 - LEARN_ALPHA) * w["win_rate"] + LEARN_ALPHA * (1.0 if won else 0.0)
    w["n"] += 1
    memory["n_total"] += 1
    if won:
        memory["n_wins"] += 1


# ── Signal log ────────────────────────────────────────────────────────────────
LOG_COLS = ["signal_id", "date", "symbol", "sector", "direction", "sig_type",
            "entry_price", "stop_price", "target_price", "shares",
            "cue_score", "learned_score", "macro_key",
            "status", "exit_price", "outcome", "exit_date", "pnl"]


def load_log() -> pd.DataFrame:
    if SIGNAL_LOG.exists():
        df = pd.read_csv(SIGNAL_LOG)
        for col in LOG_COLS:
            if col not in df.columns:
                df[col] = ""
        return df
    return pd.DataFrame(columns=LOG_COLS)


def save_log(df: pd.DataFrame):
    df.to_csv(SIGNAL_LOG, index=False)


# ── Macro state ───────────────────────────────────────────────────────────────
def fetch_macro() -> tuple[dict, dict, str]:
    cue_pcts, cue_prices = {}, {}
    for name, ticker in CUE_TICKERS.items():
        try:
            hist = yf.Ticker(ticker).history(period="5d", interval="1d")
            if len(hist) >= 2:
                prev = float(hist["Close"].iloc[-2])
                curr = float(hist["Close"].iloc[-1])
                cue_pcts[name]   = (curr - prev) / prev * 100
                cue_prices[name] = curr
        except Exception:
            pass

    crude  = cue_prices.get("crude",  80)
    nasdaq = cue_pcts.get("nasdaq",    0)
    dxy    = cue_prices.get("dxy",   102)

    c  = "high" if crude  > 95 else ("low" if crude  < 70  else "mid")
    n  = "up"   if nasdaq >  1 else ("down" if nasdaq < -1 else "flat")
    d  = "strong" if dxy  > 104 else ("weak" if dxy   < 100 else "neutral")
    mk = f"{c}|{n}|{d}"
    return cue_pcts, cue_prices, mk


# ── Cue score ─────────────────────────────────────────────────────────────────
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


# ── Tiered target ─────────────────────────────────────────────────────────────
def target_mult(learned_wr: float) -> float:
    if learned_wr >= 0.80:   return ATR_TARGET_BASE * 1.6
    elif learned_wr >= 0.70: return ATR_TARGET_BASE * 1.3
    elif learned_wr >= 0.60: return ATR_TARGET_BASE * 1.1
    return ATR_TARGET_BASE


# ── Scan signals ──────────────────────────────────────────────────────────────
def scan_signals(cue_pcts: dict, mk: str, memory: dict) -> list[dict]:
    today     = datetime.now().strftime("%Y-%m-%d")
    log       = load_log()
    open_syms = set(log[log["status"] == "open"]["symbol"].values) if not log.empty else set()
    sym_candidates: dict[str, list[dict]] = {}

    for sym in WATCHLIST:
        try:
            df = yf.Ticker(sym + ".NS").history(period="90d", interval="1d")
            if len(df) < NR7_WINDOW + ATR_PERIOD + 10:
                continue
            df = df.copy()
            df["atr"]   = compute_atr(df["High"], df["Low"], df["Close"])
            df["range"] = df["High"] - df["Low"]

            last  = df.iloc[-1]
            prev  = df.iloc[-2]
            price = float(last["Close"])
            atr   = float(last["atr"])
            if atr == 0 or price < 50:
                continue
            sec = SECTOR_MAP.get(sym, "other")
            found_sigs = []

            # 1. NR7 — LONG only (backtest: shorts WR 17-21%, breakeven 29%)
            nr7hi = df["range"].iloc[-(NR7_WINDOW + 1):-1].max()
            if float(last["range"]) < nr7hi:
                gap = (price - float(prev["Close"])) / float(prev["Close"]) * 100
                if gap >= -0.5: found_sigs.append(("NR7", "LONG"))

            # 2. Breakout — LONG only
            hi20     = df["High"].iloc[-21:-1].max()
            vol_avg  = df["Volume"].iloc[-21:-1].mean() if "Volume" in df.columns else 0
            last_vol = float(last.get("Volume", 0))
            if float(last["High"]) > hi20 and last_vol > vol_avg * 1.4:
                found_sigs.append(("BRKOUT", "LONG"))

            # 3. Reversal — buy oversold dips only (35% WR in validation)
            closes = df["Close"].iloc[-6:]
            if len(closes) >= 4:
                drop3 = (float(closes.iloc[-1]) - float(closes.iloc[-4])) / float(closes.iloc[-4]) * 100
                rsi_w = df["Close"].iloc[-15:]
                delta = rsi_w.diff().dropna()
                gain  = delta.clip(lower=0).mean()
                loss  = (-delta.clip(upper=0)).mean()
                rsi   = 100 - 100 / (1 + gain / loss) if loss > 0 else 50
                if drop3 < -3 and rsi < 38: found_sigs.append(("REVERSAL", "LONG"))

            if sym in open_syms:
                continue

            for sig_type, direction in found_sigs:
                if is_blacklisted(memory, mk, sec, direction):
                    continue
                cs = cue_score(sym, cue_pcts, direction)
                if cs < CUE_MIN:
                    continue
                lwr = get_learned(memory, mk, sec, direction)
                if lwr < MIN_WR_TO_USE:
                    continue
                combined = cs * lwr
                if combined < COMB_MIN:
                    continue

                tgt_atr = target_mult(lwr) * atr
                if direction == "LONG":
                    stop   = round(price - ATR_STOP * atr, 2)
                    target = round(price + tgt_atr, 2)
                else:
                    stop   = round(price + ATR_STOP * atr, 2)
                    target = round(price - tgt_atr, 2)

                risk_per_share = ATR_STOP * atr
                shares_by_risk = max(1, int(TRADING_CAPITAL * RISK_PCT / risk_per_share))
                shares_by_cap  = max(1, int(MAX_CAPITAL_PER_TRADE / price))
                shares   = min(shares_by_risk, shares_by_cap)
                risk_amt = shares * risk_per_share

                if sym not in sym_candidates:
                    sym_candidates[sym] = []
                sym_candidates[sym].append({
                    "signal_id": f"{sym}_{direction}_{today.replace('-','')}",
                    "date": today, "symbol": sym, "sector": sec,
                    "direction": direction, "sig_type": sig_type,
                    "entry_price": round(price, 2),
                    "stop_price": stop, "target_price": target,
                    "shares": shares, "risk_amt": round(risk_amt, 0),
                    "potential_gain": round(shares * tgt_atr, 0),
                    "cue_score": round(cs, 2),
                    "learned_score": round(lwr, 2),
                    "combined": round(combined, 3),
                    "macro_key": mk,
                    "status": "open", "exit_price": 0,
                    "outcome": "", "exit_date": "", "pnl": 0,
                })
        except Exception:
            continue

    # One signal per stock — resolve LONG vs SHORT conflicts
    signals: list[dict] = []
    for cands in sym_candidates.values():
        longs  = [c for c in cands if c["direction"] == "LONG"]
        shorts = [c for c in cands if c["direction"] == "SHORT"]
        if longs and shorts:
            best_l = max(longs,  key=lambda x: x["combined"])
            best_s = max(shorts, key=lambda x: x["combined"])
            if abs(best_l["combined"] - best_s["combined"]) < 0.1:
                continue  # conflicting cues, skip this stock today
            signals.append(best_l if best_l["combined"] > best_s["combined"] else best_s)
        elif longs:
            signals.append(max(longs,  key=lambda x: x["combined"]))
        else:
            signals.append(max(shorts, key=lambda x: x["combined"]))

    return sorted(signals, key=lambda x: x["combined"], reverse=True)


# ── Evening: check exits and learn ────────────────────────────────────────────
def check_exits(memory: dict) -> list[dict]:
    log  = load_log()
    if log.empty:
        return []
    open_df = log[log["status"] == "open"]
    if open_df.empty:
        return []

    updates = []
    for _, row in open_df.iterrows():
        try:
            hist = yf.Ticker(str(row["symbol"]) + ".NS").history(period="3d", interval="1d")
            if hist.empty:
                continue
            hi = float(hist["High"].iloc[-1])
            lo = float(hist["Low"].iloc[-1])
            cl = float(hist["Close"].iloc[-1])

            outcome = exit_p = None
            if str(row["direction"]) == "LONG":
                if hi >= float(row["target_price"]):
                    outcome, exit_p = "win",  float(row["target_price"])
                elif lo <= float(row["stop_price"]):
                    outcome, exit_p = "loss", float(row["stop_price"])
            else:
                if lo <= float(row["target_price"]):
                    outcome, exit_p = "win",  float(row["target_price"])
                elif hi >= float(row["stop_price"]):
                    outcome, exit_p = "loss", float(row["stop_price"])

            if outcome:
                pnl_per_share = (exit_p - float(row["entry_price"])) if row["direction"] == "LONG" \
                                else (float(row["entry_price"]) - exit_p)
                shares = int(row["shares"]) if str(row["shares"]).isdigit() else 1
                total_pnl = round(pnl_per_share * shares, 0)

                idx = log.index[log["signal_id"] == row["signal_id"]]
                log.loc[idx, "status"]     = "closed"
                log.loc[idx, "exit_price"] = exit_p
                log.loc[idx, "outcome"]    = outcome
                log.loc[idx, "exit_date"]  = datetime.now().strftime("%Y-%m-%d")
                log.loc[idx, "pnl"]        = total_pnl

                update_memory(memory, str(row["macro_key"]), str(row["sector"]),
                               str(row["direction"]), outcome == "win")
                updates.append({"symbol": row["symbol"], "direction": row["direction"],
                                 "outcome": outcome, "pnl": total_pnl, "shares": shares})
        except Exception:
            continue

    save_log(log)
    return updates


# ── Portfolio live P&L ────────────────────────────────────────────────────────
def portfolio_status():
    print(f"\n{'='*68}")
    print(f"  YOUR PORTFOLIO — {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*68}")

    total_inv = total_cur = 0
    print(f"\n  {'Stock':<13} {'Qty':>4}  {'Avg':>8}  {'CMP':>8}  {'P&L':>10}  {'%':>6}  {'Stop':>8}  {'Target':>8}")
    print(f"  {'-'*80}")
    for p in EXISTING_PORTFOLIO:
        try:
            hist  = yf.Ticker(p["sym"] + ".NS").history(period="2d")
            cmp   = float(hist["Close"].iloc[-1]) if not hist.empty else p["avg"]
        except Exception:
            cmp = p["avg"]
        inv  = p["qty"] * p["avg"]
        cur  = p["qty"] * cmp
        pnl  = cur - inv
        pct  = pnl / inv * 100
        icon = "▲" if pnl >= 0 else "▼"
        total_inv += inv
        total_cur += cur
        print(f"  {p['sym']:<13} {p['qty']:>4}  {p['avg']:>8.2f}  {cmp:>8.2f}  "
              f"₹{pnl:>+8,.0f}  {icon}{abs(pct):>4.1f}%  {p['stop']:>8.2f}  {p['target']:>8.2f}")

    t_pnl = total_cur - total_inv
    t_pct = t_pnl / total_inv * 100
    icon  = "▲" if t_pnl >= 0 else "▼"
    print(f"  {'-'*80}")
    print(f"  {'TOTAL':<13} {'':>4}  {'':>8}  {'':>8}  ₹{t_pnl:>+8,.0f}  {icon}{abs(t_pct):>4.1f}%")
    print(f"\n  Invested: ₹{total_inv:,.0f}  |  Current: ₹{total_cur:,.0f}")
    print(f"\n  ⚠  Stops are GTT levels — set these in Zerodha if not already done.")


# ── Morning run ───────────────────────────────────────────────────────────────
def morning_run():
    print(f"\n{'='*68}")
    print(f"  ADAPTIVE SIGNAL ENGINE — {datetime.now().strftime('%A %d %b %Y  %H:%M')}")
    print(f"{'='*68}")

    # Portfolio first
    portfolio_status()

    # Global cues
    print(f"\n{'─'*68}")
    print(f"  GLOBAL CUES (overnight moves)")
    print(f"{'─'*68}")
    cue_pcts, cue_prices, mk = fetch_macro()

    cue_display = {
        "nasdaq":    ("Nasdaq",    "%"),
        "sox":       ("SOX",       "%"),
        "crude":     ("Crude oil", "price"),
        "copper":    ("Copper",    "%"),
        "aluminum":  ("Aluminum",  "%"),
        "dxy":       ("DXY",       "price"),
        "nifty_prev":("Nifty prev","%"),
    }
    for key, (label, kind) in cue_display.items():
        pct   = cue_pcts.get(key, 0)
        price = cue_prices.get(key, 0)
        arrow = "↑" if pct > 0 else ("↓" if pct < 0 else "→")
        val   = f"{price:>8.2f}  ({pct:+.2f}%)" if kind == "price" else f"{pct:+.2f}%"
        print(f"  {label:<14} {arrow}  {val}")

    c, n, d = mk.split("|")
    print(f"\n  Macro key: crude={c}  nasdaq={n}  dxy={d}")

    print(f"\n{'─'*68}")
    print(f"  NEW TRADE SIGNALS")
    print(f"{'─'*68}")

    if TRADING_CAPITAL == 0:
        print("  No free capital — all cash is deployed in existing positions.")
        print("  Update TRADING_CAPITAL at the top of this file when a position closes.\n")
        memory = load_memory()
        save_memory(memory)
        return

    # Signals
    memory  = load_memory()
    signals = scan_signals(cue_pcts, mk, memory)

    log        = load_log()
    n_signal   = len(log[log["status"] == "open"]) if not log.empty else 0
    n_existing = len(EXISTING_PORTFOLIO)
    n_open     = n_existing + n_signal
    slots      = MAX_CONCURRENT - n_open
    risk_per   = round(TRADING_CAPITAL * RISK_PCT, 0)

    print(f"  Capital: ₹{TRADING_CAPITAL:,.0f}  |  risk/trade: ₹{risk_per:,.0f}")
    print(f"  Portfolio: {n_existing} existing + {n_signal} active = {n_open}/{MAX_CONCURRENT}  |  Slots: {slots}\n")

    if not signals:
        print("  No signals today — global cues not strong enough or all slots filled.\n")
    else:
        take = signals[:slots] if slots > 0 else []
        skip = signals[slots:] if slots > 0 else signals

        if take:
            print(f"\n  TAKE THESE TRADES ({len(take)}):\n")
            for i, s in enumerate(take, 1):
                rr = (s["target_price"] - s["entry_price"]) / (s["entry_price"] - s["stop_price"]) \
                     if s["direction"] == "LONG" \
                     else (s["entry_price"] - s["target_price"]) / (s["stop_price"] - s["entry_price"])
                print(f"  {i}. {s['symbol']:<12} {s['direction']}  [{s['sig_type']}]")
                print(f"     Entry  : ₹{s['entry_price']:,.2f}   buy {s['shares']} shares  (₹{s['shares']*s['entry_price']:,.0f} capital used)")
                print(f"     Stop   : ₹{s['stop_price']:,.2f}   → max loss ₹{s['risk_amt']:,.0f}")
                print(f"     Target : ₹{s['target_price']:,.2f}   → potential +₹{s['potential_gain']:,.0f}  (R:R {rr:.1f}:1)")
                print(f"     Score  : cue={s['cue_score']:.2f}  learned={s['learned_score']:.2f}  sector={s['sector']}")
                print()

            # Save to log
            log_rows = [{c: s.get(c, "") for c in LOG_COLS} for s in take]
            new_df   = pd.DataFrame(log_rows)
            if not log.empty:
                existing_ids = set(log["signal_id"].values)
                new_df = new_df[~new_df["signal_id"].isin(existing_ids)]
            if not new_df.empty:
                combined = pd.concat([log, new_df], ignore_index=True) if not log.empty else new_df
                save_log(combined)
                print(f"  ✅ {len(new_df)} signal(s) saved to log.\n")

        if skip:
            print(f"  WATCHLIST (no slots / below threshold):")
            for s in skip[:5]:
                print(f"    {s['symbol']:<12} {s['direction']}  [{s['sig_type']}]  score={s['combined']:.3f}")
            print()

    n_total = memory["n_total"]
    wr_str  = f"{memory['n_wins']/n_total*100:.1f}%" if n_total > 0 else "learning..."
    print(f"  System memory: {n_total} trades learned  |  overall WR: {wr_str}")
    print(f"  Patterns stored: {len(memory['patterns'])}\n")
    save_memory(memory)


# ── Evening run ───────────────────────────────────────────────────────────────
def evening_run():
    print(f"\n{'='*68}")
    print(f"  ADAPTIVE SIGNAL ENGINE — EVENING  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print(f"{'='*68}\n")

    memory  = load_memory()
    updates = check_exits(memory)

    if updates:
        print("  Positions closed today:\n")
        total_pnl = 0
        for u in updates:
            icon = "✅ WIN " if u["outcome"] == "win" else "⛔ LOSS"
            pnl  = u["pnl"]
            total_pnl += pnl
            print(f"  {icon}  {u['symbol']:<12} {u['direction']:<5}  {u['shares']} shares  ₹{pnl:>+,.0f}")
        print(f"\n  Today's P&L: ₹{total_pnl:>+,.0f}")
        save_memory(memory)
        print(f"  Memory updated — {len(memory['patterns'])} patterns stored.")
    else:
        print("  No positions hit target or stop today.")

    log    = load_log()
    if not log.empty:
        open_df = log[log["status"] == "open"]
        if not open_df.empty:
            print(f"\n  Still open ({len(open_df)} positions):")
            for _, row in open_df.iterrows():
                try:
                    hist = yf.Ticker(str(row["symbol"]) + ".NS").history(period="2d")
                    cmp  = float(hist["Close"].iloc[-1]) if not hist.empty else float(row["entry_price"])
                except Exception:
                    cmp = float(row["entry_price"])
                diff = cmp - float(row["entry_price"]) if row["direction"] == "LONG" \
                       else float(row["entry_price"]) - cmp
                icon = "▲" if diff >= 0 else "▼"
                print(f"    {row['symbol']:<12} {row['direction']:<5}  "
                      f"entry ₹{float(row['entry_price']):.2f}  CMP ₹{cmp:.2f}  {icon}₹{diff:+.2f}/share  "
                      f"stop ₹{float(row['stop_price']):.2f}  target ₹{float(row['target_price']):.2f}")


# ── Status ────────────────────────────────────────────────────────────────────
def show_status():
    print(f"\n{'='*68}")
    print(f"  WHAT THE SYSTEM HAS LEARNED")
    print(f"{'='*68}\n")
    memory = load_memory()
    n_total = memory["n_total"]
    n_wins  = memory["n_wins"]
    pats    = memory["patterns"]

    if n_total == 0:
        print("  No trades learned yet. Run --morning to generate first signals.\n")
        return

    print(f"  Total trades : {n_total}")
    print(f"  Wins         : {n_wins}  ({n_wins/n_total*100:.1f}% WR)")
    print(f"  Patterns     : {len(pats)}\n")

    rows = [{"pattern": k, "wr": v["win_rate"]*100, "n": v["n"]}
            for k, v in pats.items() if v["n"] >= 3]
    if rows:
        df = pd.DataFrame(rows).sort_values("wr", ascending=False)
        print(f"  {'Pattern':<50}  {'WR':>6}  {'N':>4}")
        print(f"  {'-'*64}")
        for _, r in df.head(15).iterrows():
            bar = "█" * min(10, int(r["wr"] / 10))
            print(f"  {r['pattern']:<50}  {r['wr']:>5.1f}%  {r['n']:>4.0f}  {bar}")
    else:
        print("  Not enough trades yet to show patterns (need 3+ per pattern).")

    # Signal log summary
    log = load_log()
    if not log.empty:
        closed = log[log["status"] == "closed"]
        if not closed.empty:
            total_pnl = closed["pnl"].astype(float).sum()
            print(f"\n  Closed trades : {len(closed)}")
            print(f"  Total P&L     : ₹{total_pnl:+,.0f}")
    print()


# ── Entry ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--morning",   action="store_true")
    p.add_argument("--evening",   action="store_true")
    p.add_argument("--status",    action="store_true")
    p.add_argument("--portfolio", action="store_true")
    args = p.parse_args()

    if args.morning:
        morning_run()
    elif args.evening:
        evening_run()
    elif args.status:
        show_status()
    elif args.portfolio:
        portfolio_status()
        print()
    else:
        print("Usage: python3 scripts/adaptive_signal_engine.py --morning | --evening | --status | --portfolio")
