# RS Rotation System — Screener-First Momentum Portfolio

**Date:** 2026-06-10 · **Capital:** ₹4,00,000 · **Status:** Validated, ready for paper/live
**Update (same day):** global-cue gate added after sector × global permutation sweep — see bottom.

## Why this design

Every previous system here failed the same way: per-stock *timing* signals
(momentum ROC+MACD, mean-reversion BB+RSI, cue-driven swing) that worked on a
hand-picked watchlist and collapsed when generalized to Nifty 300+. The fix is
structural: **screen the whole universe first, only ever hold the strongest
stocks, and rotate out as they weaken.** Selection over timing.

## The system

**Screener** ([src/screener/momentum_screener.py](src/screener/momentum_screener.py)) — daily, point-in-time:
1. Liquidity: 20d median turnover ≥ ₹5 crore
2. Price ≥ ₹50
3. Stage-2 uptrend: close > SMA200 and SMA50 > SMA200
4. Within 25% of 52-week high
5. ATR(14) ≤ 6% of price
6. Rank survivors by blended relative strength (0.6 × 6-month + 0.4 × 3-month return percentile)

**Portfolio rules** ([scripts/rs_rotation_backtest.py](scripts/rs_rotation_backtest.py)):
- Hold top **10** by RS, ~₹40k per slot, rotate every **10 trading days**
- Exit when: rank drops below 30 · close < SMA50 (trend break) · −15% hard stop
- **Regime filter (the profit lock):** new entries only when Nifty > SMA50;
  liquidate everything when Nifty < SMA200
- All signals computed on day t−1 close, fills at day t open (no lookahead)
- Costs: 0.2%/side all-in (STT + stamp + slippage) + ₹16 DP per sell

## Backtest results (2022-01 → 2026-06, 287-stock universe)

| Metric | Strategy | Nifty |
|---|---|---|
| Total return | **+99.3%** (₹4.0L → ₹7.97L) | +31.7% |
| CAGR | +16.8% | ~6.4% |
| Sharpe | 1.06 | — |
| Max drawdown | −19.2% | — |
| Trades / win rate | 226 / 45.1% (avg win ≫ avg loss) | — |

Year by year: 2022 +6.1% (Nifty +2.7%) · 2023 +59.7% (+19.4%) · 2024 +18.6%
(+8.8%) · **2025 −4.1% (+10.1%) ✗** · **2026 +1.3% (−11.2%) ✓ — sidestepped
the Feb 2026 crash in cash.**

Out-of-sample (2025-01 →): +3.5% vs Nifty −2.2%, Sharpe 0.30, max DD −13.7%.
In-sample Sharpe 1.40. The OOS period was a flat/choppy market — momentum's
worst regime — and the system still beat the index by ~5.7pp.

## Honest caveats

- **No screener gives "winning trades for sure."** 45% win rate is the
  reality; the edge is avg win (₹+7.4k) ≈ 2× avg loss (₹−3.7k) plus crash
  avoidance. Profit comes from asymmetry + discipline, not prediction.
- **Survivorship bias:** universe = today's Nifty-500 members. Absolute
  returns are inflated; the vs-Nifty comparison is the meaningful number.
- 2025-style chop will underperform the index. The payoff is 2023-style
  trends (+59.7%) and 2026-style crash protection.
- Parameters (N=10, 10d rebalance, buffer 30) were chosen from a small sweep;
  neighboring configs all beat Nifty full-period (+68% to +99%), so the edge
  is not a single lucky cell.

## How to run

```bash
python3 scripts/screen_today.py            # today's picks + regime (run evenings)
python3 scripts/rs_rotation_backtest.py    # full backtest, IS/OOS split
python3 -m pytest tests/unit/screener/ -q  # screener unit tests (11)
```

**As of 2026-06-10 the regime is RISK_OFF (Nifty 23,215 < SMA200 24,934):
the system says hold cash and make no new entries until Nifty reclaims its
SMA50.**

---

## Update: global cues + sector sweep (2026-06-10)

US/commodity overnight data closes ~01:30 IST — fully known before the 09:15
open, so using the prior global bar is legitimate (no lookahead). Tested the
full permutation grid ([scripts/sector_sweep.py](scripts/sector_sweep.py),
results in data/sector_sweep_results.csv):

| Variant | Full | In-sample | OOS | Sharpe |
|---|---|---|---|---|
| baseline (Nifty regime only) | +99.4% | +104.4% | +3.5% | 1.06 |
| **+ global_risk gate (champion)** | **+110.2%** | **+111.7%** | +2.1% | **1.25** |
| + nasdaq_up gate | +111.9% | +113.3% | +2.1% | 1.23 |
| + dxy_down gate | +30.6% | — | — | 0.52 (rejected) |
| Basic Materials only + copper_up | +52.1% | +23.9% | **+23.0%** | 0.68 |
| Financial Services only | +93.6% | +88.2% | −2.8% | 0.85 |
| Technology only (± nasdaq gate) | ≈ 0% | +18% | −17% | ~0 (rejected) |
| Healthcare / Cons. Defensive / Cyclical only | weak | — | — | rejected |

**Conclusions:**
1. **Global gate adopted:** entries now require Nasdaq AND S&P > SMA50
   (`global_risk`). Champion: **+110.2% full period, Sharpe 1.06→1.25, win
   rate 47.6%, 26% fewer trades.** New defaults in rs_rotation_backtest.py;
   `--global-gate none` reproduces the old baseline.
2. **Sector-restricted portfolios rejected:** the full-universe rotation
   already rotates into leading sectors with 6× the candidate pool. Single
   sectors concentrate risk and underperform (IT was the worst — Indian IT
   in structural downtrend despite Nasdaq strength).
3. **Copper→metals is a real signal** (improved every segment; OOS +23%,
   DD −6.2%): kept as awareness, not a separate portfolio — the main system
   already holds metals when they lead RS (current top ranks: HINDZINC,
   VEDL, SAIL, NATIONALUM).
4. `screen_today.py` now prints the overnight global dashboard (Nasdaq, S&P,
   crude, copper, DXY) and a GLOBAL GATE OPEN/CLOSED verdict every run —
   the "check global markets before our open" step, automated.

Champion yearly: 2022 +12.4% · 2023 +59.2% · 2024 +16.6% · 2025 −4.1% ·
2026 +3.1% (Nifty −11.2%). Caveat: gate variants were compared on the same
OOS window used for the earlier parameter choice, so treat the +110% as
in-family selection; the robust claim is "all gated variants ≈ baseline or
better, with higher Sharpe and fewer trades."

---

## Update 2: improvement lab (2026-06-13) — NEW CHAMPION

Research-backed upgrades (RESEARCH_STRATEGY_LANDSCAPE.md) tested one at a
time vs champion, then combined and ablated (scripts/improvement_lab.py;
results in data/improvement_lab_{one,combo}.csv):

| Variant (alone on champion) | Full | OOS | Sharpe | Verdict |
|---|---|---|---|---|
| buffer 15 (tight buy/hold spread) | +129.8% | +1.5% | 1.34 | keep |
| buffer 20 | +109.6% | +5.2% | 1.23 | tested in combo |
| vol-target 15% (scale-down only) | +109.0% | +2.1% | 1.30, DD −20.2% | keep |
| vol-adjusted RS ranking | +65.2% | +4.4% | 0.93 | **drop** |
| low-turnover quality filter | +44.7% | −1.1% | 0.72 | **drop** |
| no regime timing | +107.8% | +14.6% | 1.03, DD −30.6% | **drop** (see note) |
| soft-caution entries | +97.1% | +13.0% | 1.07, DD −29.6% | **drop** (see note) |

Note: removing/softening the regime filter boosts OOS (2025-26 chop whipsawed
the filter — consistent with Raju's "time in market" finding for India) but
deepens max drawdown to −28/−31% and surrenders the crash protection. Rejected
on risk-adjusted grounds; revisit only if drawdown tolerance changes.

**NEW CHAMPION: N=10, buffer 15, reb 10d, global_risk gate, vol-target 15%**

| Metric | Value |
|---|---|
| Total return 2022→2026-06 | **+125.0%** (₹4L → ₹8.99L) |
| CAGR | +20.1% |
| Sharpe | 1.41 (IS 1.82, OOS 0.16) |
| Max drawdown | −19.5% |
| Trades / win rate | 206 / 49.5% |
| Yearly | 2022 +16.1 · 2023 +59.6 · 2024 +19.5 · 2025 −3.8 · 2026 +3.4 |

Ablations confirm both pieces: dropping vol-target costs 0.07 Sharpe and
+1.8pp DD; dropping the tight buffer costs ~16pp return and 0.11 Sharpe.
Defaults updated in rs_rotation_backtest.py. Long-run expectation remains
Sharpe ~0.85-1.0 / mid-to-high-teens CAGR after survivorship reality check.

---

## Update 3: source-fidelity audit (2026-06-13)

Three agents checked our implementations against the ORIGINAL papers (not
summaries). Outcomes:

1. **Vol-targeting — material deviation FIXED.** Barroso & Santa-Clara and
   Moreira & Muir both re-scale the ENTIRE portfolio each period; we only
   shrank new entries (so during a vol spike most of the book stayed full
   size — the brake barely bit). Now implemented faithfully: at each
   rebalance, if gross exposure overshoots the vol-target weight by >15%, all
   positions are trimmed proportionally (`vol_trim` trades). Historical
   results unchanged (the 15% target never bound while fully invested in
   2022-26) but the crash-protection mechanism is now structurally correct.
   Confirmed faithful: scale-down-only cap=1 (= M&M no-leverage variant),
   60d lookback (their footnote 14: 1m/3m/6m "nearly identical"), 15% target
   (free parameter), strategy-own vol (their key finding vs market vol).

2. **Buy/hold spread (buffer 15) — faithful, stands.** Novy-Marx & Velikov's
   "wider hold is better" holds in their high-cost diversified setting; in our
   low-cost 10-stock book the tight buffer legitimately wins. Survives a 2.5×
   cost stress (Sharpe 1.23 at 0.5%/side, still beats wider buffers). Their
   exact construction (tighten entry as you widen hold) tested too — worse
   on our data.

3. **Dropped variants — 1 strawman found and RETESTED, 2 drops stand.**
   - **Idiosyncratic momentum (iMOM) was a strawman.** We had tested
     return÷volatility; the literature's iMOM (Hanauer & Windmüller, India
     Sharpe 1.38 — the strongest single India result) is RESIDUAL momentum:
     strip market beta via rolling regression, rank on the leftover. Now
     implemented faithfully (rank_mode "imom"/"imom_ir", market-model residual,
     skip-recent-month, no-lookahead unit-tested). Result on our data:
     **iMOM +43.1%, iMOM_ir +17.2% vs champion +125.0%** — loses decisively,
     with negative OOS. Coherent reason: residual momentum neutralizes the
     market-beta exposure that IS the winning return in a long-only Indian
     trend 2022-24; it helps long-short factor portfolios (its native
     setting), not concentrated long-only rotation. **Drop now stands on a
     faithful test.**
   - Raju vol-adjusted ranking & BacktestIndia quality filter: implementations
     judged faithful-enough; both genuinely underperformed. Drops stand.

Net: champion config unchanged (+125%, Sharpe 1.41); vol-targeting now
faithful; every research lever has been tested against its primary source.

---

## Update 4: universe size test (2026-06-13) — wider is WORSE here

"Why 287 stocks, not 750?" Tested by pulling the official Nifty-500 list
(niftyindices.com, 500 EQ names) and unioning with our curated list → 553
names with data (scripts/universe_compare.py):

| Universe / cost | Names | Full | OOS | Sharpe | maxDD |
|---|---|---|---|---|---|
| current curated @ 0.2%/side (champion) | 287 | **+125.0%** | +1.5% | **1.41** | −19.5% |
| full Nifty-500 @ 0.2%/side | 553 | +98.0% | −2.7% | 1.12 | −20.9% |
| full Nifty-500 @ 0.5%/side (realistic) | 553 | +78.7% | −5.7% | 0.96 | −24.2% |

**Wider universe lost ~27pp even at identical cost, and the gap widens with
realistic small-cap costs.** This contradicts the diversified-portfolio
literature (Raju: Nifty-750 Sharpe 0.91 > Nifty-200 0.71) for a coherent
reason: those studies hold dozens of names in decile/long-short portfolios,
which diversifies away single-name blowups. Our CONCENTRATED 10-stock book
does the opposite — a bigger candidate pool means the top-10 RS names skew
toward frothy small-caps that spike then collapse, raising tail risk. The
curated ~287 large/midcap list is a feature, not a limitation. And this test
still *flatters* the wide universe (today's members = survivorship bias) and
it lost anyway, so the real-world gap is wider. Universe kept at curated 287.

---

## Update 5: paired search+improve audit (2026-06-13) — NEW CHAMPION buf12

Two agents in parallel: a read-only auditor hunting return-suppressing bugs,
and an implementer running a robustness grid under a strict no-degrade
guardrail. Outcomes:

- **Engine audit: no material bugs.** Cost model, rebalance timing,
  no-lookahead, same-day freed-cash reuse, and the faithful vol-trim all
  verified correct. Independently confirmed (accounting reconciles to the
  rupee; biggest-trade P&L matches hand calc; not cash-starved).
- **One real win — rank buffer 15 → 12.** The buffer was slightly loose. 12
  sits on a smooth, stable plateau (buf 11/12/13 all Sharpe ~1.42-1.43) and
  **dominates 15 on every metric**: FULL +131.4% (was +125.0%), Sharpe 1.43
  (1.41), maxDD −17.4% (−19.5%), OOS +3.2% (+1.5%). The full N×buffer×rebalance
  grid confirms the neighborhood is healthy — not a lucky spike.
- **Robustness map:** vol-target is a flat plateau (0.12-0.18 → Sharpe
  1.39-1.41); buffer a smooth gradient. The ONE fragile axis is rebalance —
  reb=14 collapses to Sharpe 0.72, reb=10 sits on the good side of that cliff.
  **Never loosen rebalance toward 14.**
- **Reverted (no help):** 126d vol lookback (= 60d, lower FULL), freed-cash
  reuse (zero diff — confirms no cash drag), position floor 0.5→0.25 (zero
  diff; kept at 0.25 as a harmless named constant for small-capital edge cases).

**NEW CHAMPION: N=10, buffer 12, reb 10d, global_risk gate, vol-target 15%.**
FULL +131.4% / CAGR 20.8% / Sharpe 1.43 / maxDD −17.4% / OOS +3.2%. Caveat
unchanged: full-period Sharpe is period-flattered, OOS edge is thin (+3.2%
over 1.5yr); expect real-world Sharpe well below 1.43.
