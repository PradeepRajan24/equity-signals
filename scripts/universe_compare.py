#!/usr/bin/env python3
"""Compare current ~287-name universe vs the full official Nifty-500 union (~569),
at realistic costs. Option-1 sanity check for "why not more stocks?".

Caveat (printed in output): the wider universe is TODAY'S Nifty-500 members, so
adding ~266 mid/small-caps amplifies survivorship bias. We test the wide universe
at BOTH 0.2%/side (optimistic) and 0.5%/side (small-cap-realistic) to gauge how
much of any gain is real vs cost-illusion.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config.universe import NIFTY_500 as CURRENT
from src.screener.data_cache import build_field_panel, load_universe_daily
from src.screener.global_cues import compute_global_gates, fetch_global_daily
from src.screener.momentum_screener import ScreenerConfig, compute_regime, compute_screener_panels
import scripts.rs_rotation_backtest as rs

START, SPLIT = pd.Timestamp("2022-01-01"), pd.Timestamp("2025-01-01")
UNION_PATH = Path("/tmp/nifty500_union.json")


def build_ctx(symbols: list[str]):
    panel = load_universe_daily(symbols)
    fields = {f: build_field_panel(panel, f) for f in ("open", "high", "low", "close", "volume")}
    return fields


def run(fields, regime, gate, nifty, cost, label):
    rs.COST_PCT_PER_SIDE = cost
    end = fields["close"].index.max()
    panels = compute_screener_panels(fields["open"], fields["high"], fields["low"],
                                     fields["close"], fields["volume"], ScreenerConfig())
    out = []
    for seg, s, e in [("FULL", START, end), ("OOS", SPLIT, end)]:
        r = rs.run_backtest(fields["open"], fields["close"], panels, regime, s, e,
                            capital=400_000, rebalance_days=10, entry_gate=gate,
                            max_positions=10, rank_buffer=15, vol_target_ann=0.15)
        out.append(rs.summarize(r, nifty, 400_000, label))
    f, o = out
    print(f"  {label:<40}{fields['close'].shape[1]:>5}"
          f"{f['total_ret']*100:>+9.1f}%{o['total_ret']*100:>+8.1f}%"
          f"{f['sharpe']:>7.2f}{f['max_dd']*100:>7.1f}%{f['trades']:>6}")


def main():
    union = json.load(open(UNION_PATH)) if UNION_PATH.exists() else CURRENT
    nifty = rs.fetch_nifty("2021-01-01")

    print("Loading both universes (cache) ...")
    cur = build_ctx(CURRENT)
    wide = build_ctx(union)
    cal = wide["close"].index
    nifty_cal = nifty.reindex(cal).ffill()
    regime = compute_regime(nifty_cal)["regime"]
    gate = compute_global_gates(fetch_global_daily("2021-01-01"), cal)["global_risk"]
    # current universe uses its own (subset) calendar; align regime/gate by reindex
    reg_cur = regime.reindex(cur["close"].index).ffill()
    gate_cur = gate.reindex(cur["close"].index).ffill()

    print(f"\n  {'UNIVERSE / cost':<40}{'NAMES':>5}{'FULL':>10}{'OOS':>8}{'Sharpe':>7}{'maxDD':>8}{'Trds':>6}")
    print("  " + "-" * 84)
    run(cur, reg_cur, gate_cur, nifty, 0.002, "current ~287 @ 0.2%/side (champion)")
    run(wide, regime, gate, nifty, 0.002, "full Nifty-500 ~569 @ 0.2%/side")
    run(wide, regime, gate, nifty, 0.005, "full Nifty-500 ~569 @ 0.5%/side (realistic)")
    print("\n  CAVEAT: wide universe = TODAY's Nifty-500 members → survivorship")
    print("  bias is larger for the added mid/small-caps. The 0.5%/side row is the")
    print("  honest read; gains there over the champion are the real signal.\n")


if __name__ == "__main__":
    main()
