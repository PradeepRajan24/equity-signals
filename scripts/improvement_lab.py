#!/usr/bin/env python3
"""Improvement lab — test research-backed upgrades one at a time vs champion.

Protocol (per user): add each improvement ALONE on top of the champion; if it
degrades, drop it; combine all keepers; then ablate keepers one-by-one to
confirm each still earns its place.

Champion: N=10, buffer=30, reb=10d, global_risk gate, Nifty regime, raw RS.

Candidates (from RESEARCH_STRATEGY_LANDSCAPE.md):
  A. tighter buy/hold spread  – buffer 15 / 20 / 25 (vs champion 30)
  B. vol-targeted sizing      – scale-down-only at 15% ann (and 12% variant)
  C. vol-adjusted RS ranking  – rank by return/realized-vol
  D. low-turnover quality     – prefer low scaled share turnover in top-2N
  E. no regime timing         – disable Nifty regime ('time in market' test)

Decision metric: OOS total return and FULL Sharpe must not degrade materially;
prefer variants improving both FULL Sharpe and OOS.

Usage: python3 scripts/improvement_lab.py [--phase one|combo]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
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
from scripts.rs_rotation_backtest import CAPITAL, fetch_nifty, run_backtest, summarize

START = pd.Timestamp("2022-01-01")
OOS_SPLIT = pd.Timestamp("2025-01-01")
SHARES_PATH = Path(__file__).resolve().parents[1] / "data" / "cache" / "shares_outstanding.json"


def build_turnover_panel(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame | None:
    """Cross-sectional percentile of scaled share turnover (20d median volume /
    shares outstanding). Static shares outstanding — ordering caveat noted."""
    if not SHARES_PATH.exists():
        print("[lab] shares_outstanding.json missing — skipping quality variant")
        return None
    shares = {k: v for k, v in json.loads(SHARES_PATH.read_text()).items() if v}
    cols = [c for c in close.columns if c in shares]
    if len(cols) < 100:
        print(f"[lab] only {len(cols)} symbols with shares data — skipping quality variant")
        return None
    vol20 = volume[cols].rolling(20, min_periods=20).median()
    scaled = vol20.div(pd.Series({c: shares[c] for c in cols}))
    return scaled.rank(axis=1, pct=True)


def make_ctx():
    print(f"Loading data for {len(NIFTY_500)} symbols ...")
    panel = load_universe_daily(NIFTY_500)
    fields = {f: build_field_panel(panel, f) for f in ("open", "high", "low", "close", "volume")}
    calendar = fields["close"].index
    nifty = fetch_nifty("2021-01-01")
    nifty_aligned = nifty.reindex(calendar).ffill()
    regime = compute_regime(nifty_aligned)["regime"]
    gates = compute_global_gates(fetch_global_daily("2021-01-01"), calendar)
    panels_raw = compute_screener_panels(
        fields["open"], fields["high"], fields["low"], fields["close"], fields["volume"],
        ScreenerConfig(rank_mode="raw"))
    panels_voladj = compute_screener_panels(
        fields["open"], fields["high"], fields["low"], fields["close"], fields["volume"],
        ScreenerConfig(rank_mode="vol_adj"))
    st_panel = build_turnover_panel(fields["close"], fields["volume"])
    return fields, regime, gates, nifty, panels_raw, panels_voladj, st_panel


def run_one(name, fields, panels, regime, gate, nifty, **kw):
    end = fields["close"].index.max()
    out = []
    for seg, s, e in [("FULL", START, end),
                      ("IS", START, OOS_SPLIT - pd.Timedelta(days=1)),
                      ("OOS", OOS_SPLIT, end)]:
        res = run_backtest(fields["open"], fields["close"], panels, regime, s, e,
                           capital=CAPITAL, max_positions=10,
                           rebalance_days=10, entry_gate=gate, **kw)
        st = summarize(res, nifty, CAPITAL, name)
        st["segment"] = seg
        out.append(st)
    return out


def report(rows):
    by = {}
    for r in rows:
        by.setdefault(r["label"], {})[r["segment"]] = r
    print(f"\n  {'VARIANT':<40}{'FULL':>9}{'IS':>9}{'OOS':>9}{'Sharpe':>8}{'maxDD':>8}{'Trades':>7}")
    print("  " + "-" * 90)
    for label, segs in by.items():
        f, i, o = segs.get("FULL", {}), segs.get("IS", {}), segs.get("OOS", {})
        print(f"  {label:<40}"
              f"{f.get('total_ret', np.nan)*100:>+8.1f}%"
              f"{i.get('total_ret', np.nan)*100:>+8.1f}%"
              f"{o.get('total_ret', np.nan)*100:>+8.1f}%"
              f"{f.get('sharpe', np.nan):>8.2f}"
              f"{f.get('max_dd', np.nan)*100:>7.1f}%"
              f"{f.get('trades', 0):>7}")
    return by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="one", choices=["one", "combo"])
    args = ap.parse_args()

    fields, regime, gates, nifty, p_raw, p_voladj, st_panel = make_ctx()
    g = gates["global_risk"]
    rows = []

    if args.phase == "one":
        rows += run_one("CHAMPION (buf30, raw, regime, gate)", fields, p_raw, regime, g,
                        nifty, rank_buffer=30)
        for buf in (15, 20, 25):
            rows += run_one(f"A: buffer {buf}", fields, p_raw, regime, g, nifty,
                            rank_buffer=buf)
        for vt in (0.15, 0.12):
            rows += run_one(f"B: vol-target {int(vt*100)}%", fields, p_raw, regime, g,
                            nifty, rank_buffer=30, vol_target_ann=vt)
        rows += run_one("C: vol-adjusted ranking", fields, p_voladj, regime, g, nifty,
                        rank_buffer=30)
        if st_panel is not None:
            rows += run_one("D: low-turnover quality", fields, p_raw, regime, g, nifty,
                            rank_buffer=30, low_turnover_panel=st_panel)
        rows += run_one("E: no regime timing", fields, p_raw, regime, g, nifty,
                        rank_buffer=30, ignore_regime=True)
        rows += run_one("E2: no regime, no gate", fields, p_raw, regime, None, nifty,
                        rank_buffer=30, ignore_regime=True)
    else:
        # combo phase — keepers from phase one: buffer 15/20, vol-target 15%,
        # plus soft-caution middle path from the E finding (entries allowed in
        # caution zone, risk_off liquidation kept)
        rows += run_one("CHAMPION (reference)", fields, p_raw, regime, g, nifty,
                        rank_buffer=30)
        rows += run_one("soft-caution alone", fields, p_raw, regime, g, nifty,
                        rank_buffer=30, soft_caution=True)
        rows += run_one("buf20 + vol15", fields, p_raw, regime, g, nifty,
                        rank_buffer=20, vol_target_ann=0.15)
        rows += run_one("buf15 + vol15", fields, p_raw, regime, g, nifty,
                        rank_buffer=15, vol_target_ann=0.15)
        rows += run_one("buf20 + vol15 + soft-caution", fields, p_raw, regime, g, nifty,
                        rank_buffer=20, vol_target_ann=0.15, soft_caution=True)
        rows += run_one("buf15 + vol15 + soft-caution", fields, p_raw, regime, g, nifty,
                        rank_buffer=15, vol_target_ann=0.15, soft_caution=True)
        # ablations of the fullest combo
        rows += run_one("ablate vol15 (buf20+soft)", fields, p_raw, regime, g, nifty,
                        rank_buffer=20, soft_caution=True)
        rows += run_one("ablate buf (buf30+vol15+soft)", fields, p_raw, regime, g, nifty,
                        rank_buffer=30, vol_target_ann=0.15, soft_caution=True)
        rows += run_one("ablate soft (buf20+vol15)", fields, p_raw, regime, g, nifty,
                        rank_buffer=20, vol_target_ann=0.15)

    report(rows)
    out = Path(__file__).resolve().parents[1] / "data" / f"improvement_lab_{args.phase}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\n  saved: {out}")


if __name__ == "__main__":
    main()
