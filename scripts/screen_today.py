#!/usr/bin/env python3
"""Daily screener — print today's RS-rotation picks and market regime.

Run any evening (or pre-market) to see:
  - Market regime (risk_on / caution / risk_off) from Nifty vs SMA50/200
  - Top-ranked stocks passing the full screen (liquidity, stage-2 uptrend,
    near 52w high, relative strength)
  - Suggested position size for the configured capital

This is the live counterpart of scripts/rs_rotation_backtest.py — same
screener module, same parameters.

Usage:
  python3 scripts/screen_today.py
  python3 scripts/screen_today.py --top 20 --capital 400000
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config.universe import NIFTY_500
from src.screener.data_cache import build_field_panel, load_universe_daily
from src.screener.global_cues import compute_global_gates, fetch_global_daily
from src.screener.momentum_screener import (
    ScreenerConfig,
    compute_regime,
    compute_screener_panels,
)
from scripts.rs_rotation_backtest import MAX_POSITIONS, CAPITAL, fetch_nifty

REGIME_GUIDE = {
    "risk_on": "Nifty above SMA50 — new entries allowed",
    "caution": "Nifty between SMA50 and SMA200 — hold existing, NO new entries",
    "risk_off": "Nifty below SMA200 — EXIT all positions, sit in cash",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=15, help="how many ranked names to show")
    ap.add_argument("--capital", type=float, default=CAPITAL)
    ap.add_argument("--refresh", action="store_true", help="force re-download")
    args = ap.parse_args()

    print(f"Loading data for {len(NIFTY_500)} symbols ...")
    panel = load_universe_daily(NIFTY_500, refresh=args.refresh)
    open_p = build_field_panel(panel, "open")
    high_p = build_field_panel(panel, "high")
    low_p = build_field_panel(panel, "low")
    close_p = build_field_panel(panel, "close")
    vol_p = build_field_panel(panel, "volume")

    panels = compute_screener_panels(open_p, high_p, low_p, close_p, vol_p, ScreenerConfig())

    nifty = fetch_nifty("2024-01-01")
    regime = compute_regime(nifty)["regime"]
    reg_today = regime.iloc[-1]

    asof = close_p.index.max()
    ranked = panels.rs_rank.loc[asof].dropna().sort_values(ascending=False)
    eligible_count = int(panels.eligible.loc[asof].sum())

    cues = fetch_global_daily(start="2025-01-01")
    gates = compute_global_gates(cues, close_p.index)
    g = gates.iloc[-1]
    global_ok = bool(g.get("global_risk", False))

    print(f"\n{'═' * 66}")
    print(f"  RS ROTATION SCREEN — as of {asof.date()}")
    print(f"{'═' * 66}")
    print(f"  Regime: {reg_today.upper()}  ({REGIME_GUIDE[reg_today]})")
    print(f"  Nifty {nifty.iloc[-1]:,.0f} | SMA50 {nifty.rolling(50).mean().iloc[-1]:,.0f}"
          f" | SMA200 {nifty.rolling(200).mean().iloc[-1]:,.0f}")
    flag = lambda b: "▲" if b else "▼"
    print(f"  Global (overnight): Nasdaq {flag(g.get('nasdaq_up'))}"
          f"  S&P {flag(g.get('sp500_up'))}  Crude {flag(g.get('crude_up'))}"
          f"  Copper {flag(g.get('copper_up'))}  DXY {flag(not g.get('dxy_down'))}"
          f"   → GLOBAL GATE {'OPEN' if global_ok else 'CLOSED'}")
    print(f"  Eligible stocks: {eligible_count} of {close_p.shape[1]} in universe")

    per_slot = args.capital / MAX_POSITIONS
    print(f"\n  {'#':>3} {'SYMBOL':<14} {'CLOSE':>9} {'RS':>5} {'6M%':>7} {'3M%':>7}  {'~QTY':>5}")
    print(f"  {'-' * 58}")
    for i, (sym, rs) in enumerate(ranked.head(args.top).items(), 1):
        c = close_p.at[asof, sym]
        r6 = close_p[sym].pct_change(126).iloc[-1] * 100
        r3 = close_p[sym].pct_change(63).iloc[-1] * 100
        qty = int(per_slot // c)
        marker = " ←" if i <= MAX_POSITIONS else ""
        print(f"  {i:>3} {sym:<14} {c:>9,.1f} {rs:>5.2f} {r6:>+6.1f}% {r3:>+6.1f}%  {qty:>5}{marker}")

    print(f"\n  ← = top {MAX_POSITIONS} (portfolio slots at ₹{per_slot:,.0f} each, "
          f"capital ₹{args.capital:,.0f})")
    if reg_today != "risk_on":
        print(f"  ⚠ Regime is {reg_today.upper()} — do NOT open new positions.")
    elif not global_ok:
        print("  ⚠ Global gate CLOSED (Nasdaq/S&P below trend) — no new entries.")
    print()


if __name__ == "__main__":
    main()
