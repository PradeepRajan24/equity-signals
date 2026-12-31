#!/usr/bin/env python3
"""Permutation sweep: global cues × sectors × RS rotation.

Variants tested (all with the champion config N=10/buf=30/reb=10d, ₹4L):
  1. baseline            – full universe, Nifty regime only
  2. global gates        – full universe + one global entry gate each
                           (global_risk, nasdaq_up, dxy_down)
  3. per-sector          – universe restricted to one sector (RS re-ranked
                           within the sector), sectors with >= MIN_SECTOR_SYMS
  4. sector + cue        – sector universe + its mapped global cue gate
                           (IT/pharma←Nasdaq, metals←copper, energy←crude)

Each variant reports FULL / IN-SAMPLE / OUT-OF-SAMPLE (split 2025-01-01).
Data panels are computed once and sliced per variant, so the whole grid
runs in one process.

Usage:  python3 scripts/sector_sweep.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config.universe import NIFTY_500
from src.screener.data_cache import build_field_panel, load_universe_daily
from src.screener.global_cues import SECTOR_CUE, compute_global_gates, fetch_global_daily
from src.screener.momentum_screener import (
    ScreenerConfig,
    compute_regime,
    compute_screener_panels,
)
from scripts.rs_rotation_backtest import CAPITAL, fetch_nifty, run_backtest, summarize

SECTOR_MAP_PATH = Path(__file__).resolve().parents[1] / "data" / "cache" / "sector_map.json"
MIN_SECTOR_SYMS = 15      # skip sectors too small to rotate within
START = pd.Timestamp("2022-01-01")
OOS_SPLIT = pd.Timestamp("2025-01-01")
# fewer slots for single-sector runs: a sector rarely has 10 strong names
SECTOR_POSITIONS = 5
SECTOR_BUFFER = 15


def load_sector_map() -> dict[str, str]:
    if not SECTOR_MAP_PATH.exists():
        raise FileNotFoundError(
            f"{SECTOR_MAP_PATH} missing — run the sector fetch first")
    raw = json.loads(SECTOR_MAP_PATH.read_text())
    return {sym: meta.get("sector", "Unknown") for sym, meta in raw.items()}


def run_variant(
    label: str,
    symbols: list[str],
    panel_fields: dict[str, pd.DataFrame],
    regime: pd.Series,
    nifty: pd.Series,
    end: pd.Timestamp,
    entry_gate: pd.Series | None = None,
    max_positions: int = 10,
    rank_buffer: int = 30,
) -> list[dict]:
    """Backtest one universe slice; returns [full, in-sample, oos] summaries."""
    cols = [s for s in symbols if s in panel_fields["close"].columns]
    if len(cols) < max_positions:
        return []
    sliced = {k: v[cols] for k, v in panel_fields.items()}
    panels = compute_screener_panels(
        sliced["open"], sliced["high"], sliced["low"],
        sliced["close"], sliced["volume"], ScreenerConfig(),
    )
    out = []
    for seg, s, e in [("FULL", START, end),
                      ("IS", START, OOS_SPLIT - pd.Timedelta(days=1)),
                      ("OOS", OOS_SPLIT, end)]:
        result = run_backtest(
            sliced["open"], sliced["close"], panels, regime, s, e,
            capital=CAPITAL, max_positions=max_positions,
            rank_buffer=rank_buffer, rebalance_days=10, entry_gate=entry_gate,
        )
        stats = summarize(result, nifty, CAPITAL, label)
        stats["segment"] = seg
        stats["n_universe"] = len(cols)
        out.append(stats)
    return out


def fmt_pct(x: float) -> str:
    return f"{x*100:+7.1f}%" if not np.isnan(x) else "      –"


def print_table(rows: list[dict]) -> None:
    by_label: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_label.setdefault(r["label"], {})[r["segment"]] = r
    print(f"\n  {'VARIANT':<34}{'UNIV':>5} {'FULL':>9} {'IS':>9} {'OOS':>9}"
          f" {'OOS DD':>8} {'SHARPE':>7} {'TRADES':>7}")
    print("  " + "-" * 82)
    for label, segs in by_label.items():
        full, oos = segs.get("FULL", {}), segs.get("OOS", {})
        is_ = segs.get("IS", {})
        print(f"  {label:<34}{full.get('n_universe', 0):>5}"
              f" {fmt_pct(full.get('total_ret', np.nan)):>9}"
              f" {fmt_pct(is_.get('total_ret', np.nan)):>9}"
              f" {fmt_pct(oos.get('total_ret', np.nan)):>9}"
              f" {fmt_pct(oos.get('max_dd', np.nan)):>8}"
              f" {full.get('sharpe', np.nan):>7.2f}"
              f" {full.get('trades', 0):>7}")


def main() -> None:
    sector_map = load_sector_map()

    print(f"Loading daily data for {len(NIFTY_500)} symbols ...")
    panel = load_universe_daily(NIFTY_500)
    fields = {f: build_field_panel(panel, f) for f in
              ("open", "high", "low", "close", "volume")}
    calendar = fields["close"].index
    end = calendar.max()

    nifty = fetch_nifty("2021-01-01")
    nifty_aligned = nifty.reindex(calendar).ffill()
    regime = compute_regime(nifty_aligned)["regime"]

    print("Fetching global cues (Nasdaq, S&P, crude, copper, DXY, USDINR) ...")
    cues = fetch_global_daily()
    gates = compute_global_gates(cues, calendar)

    all_syms = list(fields["close"].columns)
    sectors: dict[str, list[str]] = {}
    for sym in all_syms:
        sectors.setdefault(sector_map.get(sym, "Unknown"), []).append(sym)

    rows: list[dict] = []

    # 1. baseline
    print("Running baseline ...")
    rows += run_variant("baseline (Nifty regime only)", all_syms, fields,
                        regime, nifty, end)

    # 2. global gates on the full universe
    for gate_name in ("global_risk", "nasdaq_up", "dxy_down"):
        if gate_name not in gates.columns:
            continue
        print(f"Running full universe + {gate_name} ...")
        rows += run_variant(f"full + {gate_name}", all_syms, fields,
                            regime, nifty, end, entry_gate=gates[gate_name])

    # 3 & 4. per-sector, then sector + mapped cue
    for sector, syms in sorted(sectors.items(), key=lambda kv: -len(kv[1])):
        if sector == "Unknown" or len(syms) < MIN_SECTOR_SYMS:
            continue
        print(f"Running sector: {sector} ({len(syms)} syms) ...")
        rows += run_variant(f"sector: {sector}", syms, fields, regime, nifty,
                            end, max_positions=SECTOR_POSITIONS,
                            rank_buffer=SECTOR_BUFFER)
        cue = SECTOR_CUE.get(sector)
        if cue and cue in gates.columns:
            rows += run_variant(f"sector: {sector} + {cue}", syms, fields,
                                regime, nifty, end, entry_gate=gates[cue],
                                max_positions=SECTOR_POSITIONS,
                                rank_buffer=SECTOR_BUFFER)

    print_table(rows)
    print("\n  Champion baseline reference: FULL +99.4% / OOS +3.5% (N=10).")
    print("  Sector runs use N=5 slots (sectors lack 10 strong names at once),")
    print("  so absolute returns are not directly comparable to the baseline —")
    print("  compare sectors against each other and gates against baseline.\n")

    out_csv = Path(__file__).resolve().parents[1] / "data" / "sector_sweep_results.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"  Full results saved to {out_csv}")


if __name__ == "__main__":
    main()
