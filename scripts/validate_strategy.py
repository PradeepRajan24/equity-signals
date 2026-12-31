#!/usr/bin/env python3
"""
Strategy Validation — mirrors adaptive_signal_engine.py exactly.
Confirms the winning config on the actual 22-stock universe.

Walk-forward:  years 1-3.5 = training   |   last 18 months = validation
Capital: ₹5L (as planned)

Usage:
  python3 scripts/validate_strategy.py
"""
from __future__ import annotations

import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ── Exact same as adaptive_signal_engine.py ───────────────────────────────────
WATCHLIST = [
    "VEDL", "HINDALCO", "NMDC", "TATASTEEL", "JSWSTEEL",
    "BPCL", "HINDPETRO", "IOC",
    "WIPRO", "INFY", "HCLTECH", "TECHM",
    "MPHASIS", "COFORGE",
    "CANBK", "SBIN", "BANKBARODA", "AXISBANK",
    "DRREDDY", "SUNPHARMA", "CIPLA",
    "RELIANCE",
]

ATR_STOP       = 1.0
ATR_TARGET     = 2.5
MAX_CONCURRENT = 7
RISK_PCT       = 0.02
CAPITAL        = 500_000   # ₹5L
ATR_PERIOD     = 14
NR7_WINDOW     = 7
MAX_HOLD       = 20
YEARS          = 5

SIG_PRIORITY = {"BRKOUT": 3, "REVERSAL": 2, "NR7": 1}


# ── Indicators ────────────────────────────────────────────────────────────────
def compute_atr(df: pd.DataFrame) -> pd.Series:
    high, low, close = df["High"], df["Low"], df["Close"]
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(span=ATR_PERIOD, adjust=False).mean()


def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain  = delta.clip(lower=0).ewm(span=period, adjust=False).mean()
    loss  = (-delta.clip(upper=0)).ewm(span=period, adjust=False).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


# ── Signal generation ─────────────────────────────────────────────────────────
def generate_signals(sym: str, df: pd.DataFrame) -> list[dict]:
    df = df.copy()
    df["atr"]   = compute_atr(df)
    df["range"] = df["High"] - df["Low"]
    df["rsi"]   = compute_rsi(df["Close"])

    signals = []
    warmup  = max(NR7_WINDOW + ATR_PERIOD, 25)

    for i in range(warmup, len(df)):
        row   = df.iloc[i]
        prev  = df.iloc[i - 1]
        price = float(row["Close"])
        atr   = float(row["atr"])
        if atr == 0 or price < 50 or pd.isna(atr):
            continue

        date  = df.index[i]
        found = []

        # 1. NR7 — LONG only (shorts lose in bull market)
        nr7hi = df["range"].iloc[i - NR7_WINDOW - 1 : i - 1].max()
        if float(row["range"]) < nr7hi:
            gap = (price - float(prev["Close"])) / float(prev["Close"]) * 100
            if gap >= -0.5: found.append(("NR7", "LONG"))

        # 2. Breakout — LONG only
        hi20    = df["High"].iloc[i - 21 : i - 1].max()
        vol_avg = df["Volume"].iloc[i - 21 : i - 1].mean() if "Volume" in df.columns else 0
        vol_now = float(row.get("Volume", 0))
        if float(row["High"]) > hi20 and vol_now > vol_avg * 1.4:
            found.append(("BRKOUT", "LONG"))

        # 3. Reversal — LONG only (buy oversold dips)
        if i >= 4:
            c4   = df["Close"].iloc[i - 3 : i + 1]
            if len(c4) == 4:
                drop3 = (float(c4.iloc[-1]) - float(c4.iloc[0])) / float(c4.iloc[0]) * 100
                rsi   = float(row["rsi"]) if not pd.isna(row["rsi"]) else 50
                if drop3 < -3 and rsi < 38: found.append(("REVERSAL", "LONG"))

        for sig_type, direction in found:
            signals.append({
                "date":      date,
                "symbol":    sym,
                "price":     price,
                "atr":       atr,
                "sig_type":  sig_type,
                "direction": direction,
            })

    return signals


# ── Dedup: one signal per stock per day ───────────────────────────────────────
def dedup_signals(day_sigs: list[dict]) -> list[dict]:
    sym_map: dict[str, dict] = {}
    for s in day_sigs:
        sym = s["symbol"]
        if sym not in sym_map:
            sym_map[sym] = []
        sym_map[sym].append(s)

    result = []
    for sym, sigs in sym_map.items():
        longs  = [s for s in sigs if s["direction"] == "LONG"]
        shorts = [s for s in sigs if s["direction"] == "SHORT"]

        def best(lst: list[dict]) -> dict:
            return max(lst, key=lambda x: SIG_PRIORITY.get(x["sig_type"], 0))

        if longs and shorts:
            bl = best(longs);  bs = best(shorts)
            pl = SIG_PRIORITY.get(bl["sig_type"], 0)
            ps = SIG_PRIORITY.get(bs["sig_type"], 0)
            if pl == ps:
                continue   # equal priority = ambiguous, skip
            result.append(bl if pl > ps else bs)
        elif longs:
            result.append(best(longs))
        else:
            result.append(best(shorts))

    return result


# ── Simulation ────────────────────────────────────────────────────────────────
def simulate(all_signals: list[dict], price_data: dict[str, pd.DataFrame]) -> tuple[list, list]:
    capital   = float(CAPITAL)
    positions: list[dict] = []
    trades:    list[dict] = []

    sig_by_date: dict = {}
    for s in all_signals:
        d = s["date"]
        sig_by_date.setdefault(d, []).append(s)

    all_dates = sorted(sig_by_date)
    eq_curve  = [(all_dates[0], capital)] if all_dates else []

    for date in all_dates:
        # ── exits ────────────────────────────────────────────────────────────
        still_open = []
        for pos in positions:
            df = price_data.get(pos["symbol"])
            if df is None or date not in df.index:
                pos["hold"] += 1
                still_open.append(pos)
                continue

            row = df.loc[date]
            hi  = float(row["High"])
            lo  = float(row["Low"])
            cl  = float(row["Close"])

            hit_tgt = hit_stp = False
            if pos["direction"] == "LONG":
                hit_tgt = hi >= pos["target"]
                hit_stp = lo <= pos["stop"]
            else:
                hit_tgt = lo <= pos["target"]
                hit_stp = hi >= pos["stop"]

            outcome = exit_p = None
            if hit_tgt and hit_stp:
                if pos["direction"] == "LONG":
                    outcome, exit_p = ("win", pos["target"]) if cl > pos["entry"] else ("loss", pos["stop"])
                else:
                    outcome, exit_p = ("win", pos["target"]) if cl < pos["entry"] else ("loss", pos["stop"])
            elif hit_tgt:
                outcome, exit_p = "win",  pos["target"]
            elif hit_stp:
                outcome, exit_p = "loss", pos["stop"]
            elif pos["hold"] >= MAX_HOLD:
                outcome, exit_p = "time", cl

            if outcome:
                pts = (exit_p - pos["entry"]) if pos["direction"] == "LONG" \
                      else (pos["entry"] - exit_p)
                pnl = pts * pos["shares"]
                capital += pnl
                trades.append({
                    "date":      date,
                    "symbol":    pos["symbol"],
                    "direction": pos["direction"],
                    "sig_type":  pos["sig_type"],
                    "outcome":   outcome,
                    "pnl":       pnl,
                    "capital":   capital,
                })
            else:
                pos["hold"] += 1
                still_open.append(pos)

        positions = still_open

        # ── entries ──────────────────────────────────────────────────────────
        slots    = MAX_CONCURRENT - len(positions)
        open_sym = {p["symbol"] for p in positions}
        day_sigs = [s for s in sig_by_date[date] if s["symbol"] not in open_sym]
        day_sigs = dedup_signals(day_sigs)

        for sig in day_sigs[:slots]:
            price = sig["price"]
            atr   = sig["atr"]
            d     = sig["direction"]

            stop   = price - ATR_STOP * atr   if d == "LONG" else price + ATR_STOP * atr
            target = price + ATR_TARGET * atr  if d == "LONG" else price - ATR_TARGET * atr

            rps           = ATR_STOP * atr
            shares_risk   = max(1, int(capital * RISK_PCT / rps))
            shares_cap    = max(1, int(capital / MAX_CONCURRENT / price))
            shares        = min(shares_risk, shares_cap)

            positions.append({
                "symbol":    sig["symbol"],
                "direction": d,
                "sig_type":  sig["sig_type"],
                "entry":     price,
                "stop":      stop,
                "target":    target,
                "shares":    shares,
                "hold":      0,
            })

        eq_curve.append((date, capital))

    return trades, eq_curve


# ── Report ────────────────────────────────────────────────────────────────────
def report(trades: list, eq_curve: list, val_cutoff: pd.Timestamp) -> None:
    if not trades:
        print("No trades generated.")
        return

    df  = pd.DataFrame(trades)
    df["date"] = pd.to_datetime(df["date"])
    df["won"]  = df["outcome"] == "win"
    df["year"] = df["date"].dt.year
    df["ym"]   = df["date"].dt.to_period("M")

    train = df[df["date"] <  val_cutoff]
    val   = df[df["date"] >= val_cutoff]

    print(f"\n{'='*68}")
    print(f"  STRATEGY VALIDATION  —  {YEARS}y  |  {len(WATCHLIST)} stocks  |  ₹{CAPITAL:,.0f} capital")
    print(f"  Config : ATR_stop={ATR_STOP}  ATR_target={ATR_TARGET}  "
          f"max_pos={MAX_CONCURRENT}  risk={RISK_PCT*100:.0f}%")
    print(f"  Signals: NR7 + Breakout + Reversal")
    print(f"  Validation window: {val_cutoff.strftime('%Y-%m-%d')} → today (last 18 months)")
    print(f"{'='*68}")

    be = ATR_STOP / (ATR_STOP + ATR_TARGET) * 100

    def section(sub: pd.DataFrame, label: str, start_cap: float) -> float:
        if sub.empty:
            print(f"\n  {label}: no trades")
            return start_cap
        n      = len(sub)
        wr     = sub["won"].mean() * 100
        net    = sub["pnl"].sum()
        months = max((sub["date"].max() - sub["date"].min()).days / 30.44, 1)
        mo_avg = net / months
        final  = start_cap + net

        print(f"\n  ── {label} ──────────────────────────────────────────")
        print(f"  Trades     : {n}  ({n/months:.1f}/month)")
        print(f"  Win rate   : {wr:.1f}%   (breakeven = {be:.0f}%)")
        print(f"  Net P&L    : ₹{net:>+,.0f}")
        print(f"  Avg/month  : ₹{mo_avg:>+,.0f}")
        print(f"  Start cap  : ₹{start_cap:,.0f}  →  End cap: ₹{final:,.0f}  ({net/start_cap*100:+.1f}%)")

        aw = sub[sub["won"]]["pnl"].mean()   if sub["won"].any()    else 0
        al = sub[~sub["won"]]["pnl"].mean()  if (~sub["won"]).any() else 0
        print(f"  Avg win    : ₹{aw:+,.0f}   Avg loss: ₹{al:+,.0f}   EV/trade: ₹{sub['pnl'].mean():+,.0f}")

        print(f"\n  By signal type:")
        for st in ["NR7", "BRKOUT", "REVERSAL"]:
            s = sub[sub["sig_type"] == st]
            if not s.empty:
                pct = len(s) / n * 100
                print(f"    {st:<9}: {len(s):4d} trades ({pct:4.1f}%)  "
                      f"{s['won'].mean()*100:.1f}% WR  ₹{s['pnl'].sum():>+,.0f}")

        print(f"\n  By direction:")
        for d in ["LONG", "SHORT"]:
            s = sub[sub["direction"] == d]
            if not s.empty:
                print(f"    {d:<5}: {len(s):4d} trades  {s['won'].mean()*100:.1f}% WR  "
                      f"₹{s['pnl'].sum():>+,.0f}")

        return final

    train_end = section(train, "TRAINING  (years 1 – 3.5)", CAPITAL)
    val_end   = section(val,   "VALIDATION (last 18 months) ◄ what matters", train_end)

    # Drawdown
    eq = pd.DataFrame(eq_curve, columns=["date", "cap"])
    eq["date"] = pd.to_datetime(eq["date"])
    peak = eq["cap"].cummax()
    dd   = (eq["cap"] - peak) / peak * 100
    print(f"\n  Max drawdown (full period): {dd.min():.1f}%")

    # Year by year
    print(f"\n  YEAR BY YEAR:")
    print(f"  {'Year':>5}  {'Trades':>6}  {'WR%':>6}  {'Net P&L':>12}  {'Avg/month':>12}")
    print(f"  {'─'*52}")
    for yr, grp in df.groupby("year"):
        y_wr  = grp["won"].mean() * 100
        y_pnl = grp["pnl"].sum()
        y_mo  = y_pnl / 12
        tag   = "  ◄ validation" if pd.Timestamp(f"{yr}-06-01") >= val_cutoff else ""
        print(f"  {yr:>5}  {len(grp):>6}  {y_wr:>5.1f}%  ₹{y_pnl:>10,.0f}  ₹{y_mo:>9,.0f}/mo{tag}")

    # Monthly detail last 18 months
    monthly = val.groupby("ym").agg(
        n=("pnl","count"), wr=("won", lambda x: x.mean()*100), pnl=("pnl","sum")
    ).reset_index()
    print(f"\n  MONTHLY DETAIL (validation window):")
    for _, row in monthly.iterrows():
        bar   = "█" * min(int(row["pnl"] / 20000), 15) if row["pnl"] > 0 else ""
        icon  = "✅" if row["pnl"] > 0 else "⛔"
        print(f"  {row['ym']}  {row['n']:3d}tr  {row['wr']:5.1f}%WR  "
              f"₹{row['pnl']:>+9,.0f}  {icon} {bar}")

    val_mo = val["pnl"].sum() / 18
    print(f"\n  ═══════════════════════════════════════════")
    print(f"  VERDICT: ₹{val_mo:,.0f}/month average in validation")
    print(f"  (out-of-sample, last 18 months on ₹5L capital)")
    print(f"  ═══════════════════════════════════════════\n")


# ── Entry ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    cutoff     = pd.Timestamp.now() - pd.DateOffset(years=YEARS)
    val_cutoff = pd.Timestamp.now() - pd.DateOffset(months=18)

    print(f"\nDownloading {len(WATCHLIST)} stocks × {YEARS} years...\n")

    price_data:  dict[str, pd.DataFrame] = {}
    all_signals: list[dict] = []

    for i, sym in enumerate(WATCHLIST, 1):
        print(f"  [{i:2d}/{len(WATCHLIST)}] {sym:<12}", end=" ", flush=True)
        try:
            df = yf.Ticker(sym + ".NS").history(period=f"{YEARS+1}y", interval="1d")
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.dropna(subset=["Open", "High", "Low", "Close"])
            df.index = df.index.tz_localize(None)
            df = df[df.index >= cutoff]
            if len(df) < 100:
                print("skip (not enough data)")
                continue
            sigs = generate_signals(sym, df)
            all_signals.extend(sigs)
            price_data[sym] = df
            print(f"{len(df)} days  |  {len(sigs)} signals")
        except Exception as e:
            print(f"error: {e}")

    print(f"\nTotal signals : {len(all_signals)}")
    print(f"Stocks loaded : {len(price_data)}")
    print(f"Running simulation...\n")

    trades, eq_curve = simulate(all_signals, price_data)
    report(trades, eq_curve, val_cutoff)
