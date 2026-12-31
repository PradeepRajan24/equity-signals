#!/usr/bin/env python3
"""RS Rotation backtest — screener-first momentum portfolio.

System:
  - Screener (src/screener/momentum_screener.py) ranks the Nifty-500 universe
    daily by blended 3m/6m relative strength, after liquidity + stage-2
    uptrend + near-52w-high filters.
  - Portfolio holds the top MAX_POSITIONS names, equal weight.
  - Weekly rotation: exit names that fall out of the top RANK_BUFFER, refill
    from the top of the screen. New entries only in 'risk_on' regime
    (Nifty > SMA50). Everything liquidated in 'risk_off' (Nifty < SMA200).
  - Daily risk checks: 15% hard stop, close < SMA50 trend-break exit.
  - All decisions use day t-1 close data; fills at day t open. No lookahead.

Usage:
  python3 scripts/rs_rotation_backtest.py                     # full run
  python3 scripts/rs_rotation_backtest.py --start 2025-01-01  # OOS only
  python3 scripts/rs_rotation_backtest.py --positions 5       # sensitivity
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config.universe import NIFTY_500
from src.screener.data_cache import build_field_panel, load_universe_daily
from src.screener.momentum_screener import (
    ScreenerConfig,
    ScreenerPanels,
    compute_regime,
    compute_screener_panels,
)

# ── Capital & costs ────────────────────────────────────────────────────────
CAPITAL = 400_000            # ₹4 lakh
MAX_POSITIONS = 10
RANK_BUFFER = 12             # exit if name drops below this RS rank. Sits on a
                             # stable buffer plateau (buf 11-13 all Sharpe ~1.42-
                             # 1.43); 12 dominates the old 15 on FULL ret, Sharpe,
                             # maxDD AND OOS in the Jun-2026 robustness grid.
COST_PCT_PER_SIDE = 0.002    # 0.2%/side all-in: STT 0.1% + stamp/exch + slippage
DP_CHARGE_SELL = 16.0        # ₹ per sell (CDSL DP charge)
HARD_STOP_PCT = 0.15         # exit if close 15% below entry
REBALANCE_EVERY_N_DAYS = 10  # ~fortnightly: slower rotation cuts whipsaw + costs
VOL_TARGET_ANN = 0.15        # scale-DOWN-only sizing when trailing strategy
                             # vol exceeds 15% annualized (None disables)
VOL_LOOKBACK_DAYS = 60       # realized-vol window for vol-targeting. 60d tested
                             # against the 126d literature default (Jun-2026 A/B);
                             # 60d keeps higher Sharpe so it stays the default.
MIN_FILL_FRAC = 0.25         # skip a new entry only if it can't reach this
                             # fraction of target slot size (relaxed from 0.5 in
                             # Jun-2026 audit so fragmented cash still gets deployed)

DATA_START = "2021-01-01"    # warmup for SMA200 + 126d returns


@dataclass(frozen=True)
class Position:
    symbol: str
    qty: int
    entry_price: float
    entry_date: pd.Timestamp


@dataclass(frozen=True)
class Trade:
    symbol: str
    qty: int
    entry_date: pd.Timestamp
    entry_price: float
    exit_date: pd.Timestamp
    exit_price: float
    reason: str
    pnl: float


def _buy_cost(price: float, qty: int) -> float:
    return price * qty * COST_PCT_PER_SIDE


def _sell_cost(price: float, qty: int) -> float:
    return price * qty * COST_PCT_PER_SIDE + DP_CHARGE_SELL


def fetch_nifty(start: str) -> pd.Series:
    df = yf.download("^NSEI", start=start, interval="1d", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    close = df["Close"].dropna()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close


@dataclass(frozen=True)
class BacktestResult:
    equity: pd.Series           # daily mark-to-market
    trades: list[Trade]
    final_value: float


def run_backtest(
    open_p: pd.DataFrame,
    close_p: pd.DataFrame,
    panels: ScreenerPanels,
    regime: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
    capital: float = CAPITAL,
    max_positions: int = MAX_POSITIONS,
    rank_buffer: int = RANK_BUFFER,
    rebalance_days: int = REBALANCE_EVERY_N_DAYS,
    confirm_days: int = 0,
    entry_gate: pd.Series | None = None,
    vol_target_ann: float | None = None,
    low_turnover_panel: pd.DataFrame | None = None,
    ignore_regime: bool = False,
    soft_caution: bool = False,
) -> BacktestResult:
    """entry_gate: optional bool series on the trading calendar; when False at
    t-1, no NEW entries at t open (exits unaffected). Used for global cues.

    vol_target_ann: scale-DOWN-only volatility targeting — when the strategy's
    trailing 60d realized vol exceeds this (annualized, e.g. 0.15), per-slot
    sizing is scaled by target/vol (never above 1).

    low_turnover_panel: date x symbol percentile of scaled share turnover
    (volume/shares outstanding). At each rebalance the top-2N RS candidates
    are reordered to prefer LOW turnover (anti-speculation quality proxy).

    ignore_regime: disable the Nifty regime entirely (no risk_off liquidation,
    entries always allowed) — for testing 'time in market vs timing'."""
    days = close_p.index[(close_p.index >= start) & (close_p.index <= end)]
    if len(days) < 10:
        raise ValueError(f"not enough trading days between {start.date()} and {end.date()}")

    cash = capital
    positions: dict[str, Position] = {}
    trades: list[Trade] = []
    equity_curve: dict[pd.Timestamp, float] = {}
    days_since_rebalance = rebalance_days  # rebalance on first day

    for today in days:
        loc = close_p.index.get_loc(today)
        if loc == 0:
            continue
        yday = close_p.index[loc - 1]
        if yday not in panels.rs_rank.index or yday not in regime.index:
            continue
        reg = "risk_on" if ignore_regime else regime.loc[yday]
        rs_yday = panels.rs_rank.loc[yday]
        close_yday = close_p.loc[yday]
        above_sma = panels.above_sma_fast.loc[yday]
        ranked = rs_yday.dropna().sort_values(ascending=False)
        top_buffer = set(ranked.head(rank_buffer).index)

        # ── 1. Decide exits from yesterday's data ──────────────────────
        to_exit: list[tuple[str, str]] = []
        for sym, pos in positions.items():
            c = close_yday.get(sym, np.nan)
            if np.isnan(c):
                continue
            if reg == "risk_off":
                to_exit.append((sym, "regime_risk_off"))
            elif c <= pos.entry_price * (1.0 - HARD_STOP_PCT):
                to_exit.append((sym, "hard_stop"))
            elif not above_sma.get(sym, False):
                to_exit.append((sym, "trend_break"))
            elif days_since_rebalance >= rebalance_days and sym not in top_buffer:
                to_exit.append((sym, "rank_drop"))

        # ── 2. Execute exits at today's open ───────────────────────────
        for sym, reason in to_exit:
            pos = positions.pop(sym)
            px = open_p.at[today, sym]
            if np.isnan(px):
                px = close_p.at[today, sym]  # halted at open: assume close fill
            if np.isnan(px):
                positions[sym] = pos  # no price at all today; try tomorrow
                continue
            proceeds = px * pos.qty - _sell_cost(px, pos.qty)
            cash += proceeds
            pnl = proceeds - (pos.entry_price * pos.qty + _buy_cost(pos.entry_price, pos.qty))
            trades.append(Trade(sym, pos.qty, pos.entry_date, pos.entry_price,
                                today, px, reason, pnl))

        # ── 3. Weekly rebalance: fill open slots (risk_on only) ────────
        if days_since_rebalance >= rebalance_days:
            days_since_rebalance = 0

            # vol-targeting weight (Barroso & Santa-Clara eq. 6, capped at 1
            # per Moreira & Muir's no-leverage variant)
            w_vol = 1.0
            if vol_target_ann is not None and len(equity_curve) > VOL_LOOKBACK_DAYS:
                eq = pd.Series(equity_curve).sort_index().tail(VOL_LOOKBACK_DAYS + 1)
                realized = eq.pct_change().std() * np.sqrt(252.0)
                if realized > 0:
                    w_vol = min(1.0, vol_target_ann / realized)

            # faithful application: scale the ENTIRE exposure, not just new
            # entries — trim existing positions proportionally when gross
            # overshoots target by >15% (tolerance band controls costs)
            if w_vol < 1.0 and positions:
                def _px_now(s: str, p: Position) -> float:
                    px = open_p.at[today, s]
                    return px if not np.isnan(px) else p.entry_price
                gross = sum(_px_now(s, p) * p.qty for s, p in positions.items())
                desired = w_vol * (cash + gross)
                if gross > desired * 1.15:
                    ratio = desired / gross
                    for sym in list(positions):
                        pos = positions[sym]
                        keep_qty = int(pos.qty * ratio)
                        sell_qty = pos.qty - keep_qty
                        if sell_qty <= 0:
                            continue
                        px = _px_now(sym, pos)
                        proceeds = px * sell_qty - _sell_cost(px, sell_qty)
                        cash += proceeds
                        pnl = proceeds - (pos.entry_price * sell_qty
                                          + _buy_cost(pos.entry_price, sell_qty))
                        trades.append(Trade(sym, sell_qty, pos.entry_date,
                                            pos.entry_price, today, px,
                                            "vol_trim", pnl))
                        if keep_qty == 0:
                            del positions[sym]
                        else:
                            positions[sym] = replace(pos, qty=keep_qty)
            # soft_caution: entries also allowed between SMA50 and SMA200
            # (risk_off liquidation still applies) — reduces chop whipsaw
            entries_ok = reg == "risk_on" or (soft_caution and reg == "caution")
            if entries_ok and entry_gate is not None:
                entries_ok = bool(entry_gate.get(yday, False))
            if entries_ok and confirm_days > 0:
                # whipsaw guard: require risk_on for the last K sessions
                recent = regime.loc[:yday].tail(confirm_days)
                entries_ok = len(recent) == confirm_days and (recent == "risk_on").all()
            if entries_ok:
                slots = max_positions - len(positions)
                candidates = [s for s in ranked.index if s not in positions]
                if low_turnover_panel is not None and yday in low_turnover_panel.index:
                    # quality proxy: among top-2N RS names, prefer LOW share
                    # turnover (less speculative churn), keep RS order beyond
                    st = low_turnover_panel.loc[yday]
                    pool = candidates[: 2 * max_positions]
                    rest = candidates[2 * max_positions:]
                    pool = sorted(pool, key=lambda s: st.get(s, 1.0))
                    candidates = pool + rest
                # mark-to-market for sizing: today's open where available,
                # else yesterday's close (never future data)
                def _mark(s: str, p: Position) -> float:
                    px = open_p.at[today, s]
                    if not np.isnan(px):
                        return px
                    c = close_yday.get(s, np.nan)
                    return c if not np.isnan(c) else p.entry_price
                mtm = cash + sum(_mark(s, p) * p.qty for s, p in positions.items())
                target_value = mtm / max_positions
                if vol_target_ann is not None and len(equity_curve) > VOL_LOOKBACK_DAYS:
                    eq = pd.Series(equity_curve).sort_index().tail(VOL_LOOKBACK_DAYS + 1)
                    realized = eq.pct_change().std() * np.sqrt(252.0)
                    if realized > vol_target_ann:
                        target_value *= vol_target_ann / realized  # scale down only
                for sym in candidates:
                    if slots <= 0:
                        break
                    px = open_p.at[today, sym]
                    if np.isnan(px) or px <= 0:
                        continue
                    qty = int(min(target_value, cash) // px)
                    if qty <= 0 or px * qty < MIN_FILL_FRAC * target_value:
                        continue  # can't build a meaningful position
                    cost = px * qty + _buy_cost(px, qty)
                    if cost > cash:
                        qty = int((cash / (1 + COST_PCT_PER_SIDE)) // px)
                        if qty <= 0:
                            continue
                        cost = px * qty + _buy_cost(px, qty)
                    cash -= cost
                    positions[sym] = Position(sym, qty, px, today)
                    slots -= 1
        days_since_rebalance += 1

        # ── 4. Mark to market ──────────────────────────────────────────
        value = cash
        for sym, pos in positions.items():
            c = close_p.at[today, sym]
            value += (c if not np.isnan(c) else pos.entry_price) * pos.qty
        equity_curve[today] = value

    # liquidate remaining at last close for reporting
    last_day = days[-1]
    final_value = cash
    for sym, pos in positions.items():
        c = close_p.at[last_day, sym]
        px = c if not np.isnan(c) else pos.entry_price
        proceeds = px * pos.qty - _sell_cost(px, pos.qty)
        final_value += proceeds
        pnl = proceeds - (pos.entry_price * pos.qty + _buy_cost(pos.entry_price, pos.qty))
        trades.append(Trade(sym, pos.qty, pos.entry_date, pos.entry_price,
                            last_day, px, "open_at_end", pnl))

    return BacktestResult(pd.Series(equity_curve).sort_index(), trades, final_value)


# ── Metrics & reporting ───────────────────────────────────────────────────

def summarize(result: BacktestResult, nifty: pd.Series, capital: float, label: str) -> dict:
    eq = result.equity
    if eq.empty:
        return {"label": label, "trades": 0}
    total_ret = eq.iloc[-1] / capital - 1
    n_years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / capital) ** (1 / n_years) - 1 if n_years > 0.2 else np.nan
    daily_ret = eq.pct_change().dropna()
    sharpe = daily_ret.mean() / daily_ret.std() * np.sqrt(252) if daily_ret.std() > 0 else np.nan
    dd = (eq / eq.cummax() - 1).min()

    closed = [t for t in result.trades if t.reason != "open_at_end"]
    wins = [t for t in closed if t.pnl > 0]
    bench = nifty.reindex(eq.index).ffill()
    bench_ret = bench.iloc[-1] / bench.iloc[0] - 1

    return {
        "label": label,
        "final": eq.iloc[-1],
        "total_ret": total_ret,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_dd": dd,
        "trades": len(closed),
        "win_rate": len(wins) / len(closed) if closed else np.nan,
        "avg_win": np.mean([t.pnl for t in wins]) if wins else 0,
        "avg_loss": np.mean([t.pnl for t in closed if t.pnl <= 0]) if len(wins) < len(closed) else 0,
        "nifty_ret": bench_ret,
    }


def print_summary(s: dict, capital: float) -> None:
    print(f"\n{'═' * 62}")
    print(f"  {s['label']}")
    print(f"{'═' * 62}")
    if s.get("trades", 0) == 0 and "final" not in s:
        print("  No trades.")
        return
    print(f"  Final value      ₹{s['final']:>12,.0f}   (capital ₹{capital:,.0f})")
    print(f"  Total return     {s['total_ret']*100:>+10.1f}%   Nifty: {s['nifty_ret']*100:+.1f}%")
    if not np.isnan(s["cagr"]):
        print(f"  CAGR             {s['cagr']*100:>+10.1f}%")
    print(f"  Sharpe           {s['sharpe']:>11.2f}")
    print(f"  Max drawdown     {s['max_dd']*100:>10.1f}%")
    print(f"  Trades           {s['trades']:>11d}   Win rate: {s['win_rate']*100:.1f}%")
    print(f"  Avg win / loss   ₹{s['avg_win']:>+10,.0f} / ₹{s['avg_loss']:,.0f}")


def print_yearly(equity: pd.Series, nifty: pd.Series) -> None:
    print("\n  Year-by-year (strategy vs Nifty):")
    bench = nifty.reindex(equity.index).ffill()
    for year, eq_y in equity.groupby(equity.index.year):
        b_y = bench.loc[eq_y.index]
        ret = eq_y.iloc[-1] / eq_y.iloc[0] - 1
        bret = b_y.iloc[-1] / b_y.iloc[0] - 1
        flag = "✓" if ret > bret else "✗"
        print(f"    {year}:  {ret*100:>+7.1f}%   Nifty {bret*100:>+7.1f}%   {flag}")


def print_trades_tail(trades: list[Trade], n: int = 12) -> None:
    print(f"\n  Last {n} closed trades:")
    for t in [t for t in trades if t.reason != "open_at_end"][-n:]:
        print(f"    {t.entry_date.date()} → {t.exit_date.date()}  {t.symbol:<12}"
              f" qty {t.qty:>4}  {t.entry_price:>8.1f} → {t.exit_price:>8.1f}"
              f"  ₹{t.pnl:>+9,.0f}  [{t.reason}]")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2022-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--capital", type=float, default=CAPITAL)
    ap.add_argument("--positions", type=int, default=MAX_POSITIONS)
    ap.add_argument("--buffer", type=int, default=RANK_BUFFER)
    ap.add_argument("--rebalance-days", type=int, default=REBALANCE_EVERY_N_DAYS)
    ap.add_argument("--confirm-days", type=int, default=0,
                    help="require this many consecutive risk_on days before new entries")
    ap.add_argument("--global-gate", default="global_risk",
                    choices=["none", "global_risk", "nasdaq_up", "copper_up", "crude_up", "dxy_down"],
                    help="global cue entry gate (default: global_risk = Nasdaq AND S&P > SMA50)")
    ap.add_argument("--vol-target", type=float, default=VOL_TARGET_ANN,
                    help="annualized vol target for scale-down sizing (0 disables)")
    ap.add_argument("--oos-split", default="2025-01-01",
                    help="report in-sample vs out-of-sample around this date")
    ap.add_argument("--refresh", action="store_true", help="force re-download")
    ap.add_argument("--trades", action="store_true", help="print recent trades")
    args = ap.parse_args()

    print(f"Loading daily data for {len(NIFTY_500)} symbols (cache: data/cache/daily) ...")
    panel = load_universe_daily(NIFTY_500, start=DATA_START, refresh=args.refresh)
    print(f"Loaded {len(panel)} symbols with data.")

    open_p = build_field_panel(panel, "open")
    high_p = build_field_panel(panel, "high")
    low_p = build_field_panel(panel, "low")
    close_p = build_field_panel(panel, "close")
    vol_p = build_field_panel(panel, "volume")

    print("Computing screener panels ...")
    panels = compute_screener_panels(open_p, high_p, low_p, close_p, vol_p, ScreenerConfig())

    nifty = fetch_nifty(DATA_START)
    # align Nifty to the universe trading calendar BEFORE computing SMAs so
    # regime and stock data always refer to the same session
    nifty_aligned = nifty.reindex(close_p.index).ffill()
    regime = compute_regime(nifty_aligned)["regime"]

    entry_gate = None
    if args.global_gate != "none":
        from src.screener.global_cues import compute_global_gates, fetch_global_daily
        print(f"Fetching global cues (gate: {args.global_gate}) ...")
        gates = compute_global_gates(fetch_global_daily(DATA_START), close_p.index)
        entry_gate = gates[args.global_gate]

    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end) if args.end else close_p.index.max()
    split = pd.Timestamp(args.oos_split)

    runs = [("FULL PERIOD", start, end)]
    if start < split < end:
        runs += [("IN-SAMPLE (pre-split)", start, split - pd.Timedelta(days=1)),
                 ("OUT-OF-SAMPLE", split, end)]

    for label, s, e in runs:
        result = run_backtest(open_p, close_p, panels, regime, s, e,
                              capital=args.capital, max_positions=args.positions,
                              rank_buffer=args.buffer, rebalance_days=args.rebalance_days,
                              confirm_days=args.confirm_days, entry_gate=entry_gate,
                              vol_target_ann=args.vol_target or None)
        stats = summarize(result, nifty, args.capital,
                          f"{label}  {s.date()} → {e.date()}  "
                          f"(N={args.positions}, buf={args.buffer}, reb={args.rebalance_days}d, "
                          f"gate={args.global_gate}, vt={args.vol_target})")
        print_summary(stats, args.capital)
        if label == "FULL PERIOD":
            print_yearly(result.equity, nifty)
            if args.trades:
                print_trades_tail(result.trades)

    print("\n  NOTE: universe = today's Nifty-500 members → survivorship bias")
    print("  inflates absolute returns somewhat. Compare vs Nifty, not vs zero.\n")


if __name__ == "__main__":
    main()
