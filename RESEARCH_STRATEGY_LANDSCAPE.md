# Research: Does Anything Beat Our RS Rotation? (2026-06-11)

Deep-research sweep across academic literature (SSRN/JFE/JF/RFS), India-specific
studies (IIM-A, NISM, JEFAS), practitioner blogs, forums, and vendor claims.
22 research agents completed (5 search angles + 16 source extractions) before
the run was stopped; the formal 3-vote adversarial verification phase did NOT
run — "passed scrutiny" below means searcher/extractor-level checks only.

**Benchmark under test:** our RS rotation — ~16-18% CAGR, Sharpe 1.06-1.25,
maxDD ~−20%, net of Indian costs, no leverage (see RS_ROTATION_RESULTS.md).

## One-line verdict

**Nothing surfaced with credible net-of-cost Indian evidence of beating the
system as a class. The effort should go into 7 within-system improvements,
not switching strategies.**

## Tier 1 — strong, replicated evidence (none beats us outright)

1. **Volatility-managed momentum** (overlay, not a new class) — the only
   enhancement that survives its own refutation literature:
   - Barroso & Santa-Clara (JFE 2015): vol-targeting momentum doubles Sharpe
     0.53→0.97, cuts maxDD −96.7%→−45.2% (US, 1927-2011).
     https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2041429
   - Moreira & Muir (JF 2017): BUT with no-leverage cap (weights ≤ 1), Sharpe
     does NOT improve further; alpha falls 4.86%→2.12%. Unleveraged you get
     drawdown reduction, not extra CAGR.
   - Cederburg et al. (JFE 2020): vol management FAILS out-of-sample for ~100
     of 103 strategies — momentum is one of only 3 survivors.
     https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3357038
   - Hanauer & Windmüller (JBF 2023), incl. India: India momentum Sharpe 0.59
     → 1.01 (dynamic scaling) → **1.38 (idiosyncratic momentum)**.
2. **Buy/hold spread** — Novy-Marx & Velikov (RFS 2016): stricter rank to
   enter than to exit is the single most effective cost-mitigation technique.
   https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2535173

## Tier 2 — credible India-specific results

3. IIM-A quality factor (WP 2022-11-01): long-only quality alpha ~8.6%/yr,
   gross. Complement, not replacement.
4. **BacktestIndia 18.5-yr survivorship-adjusted study** (incl. delisted
   stocks, costs + taxes): pure momentum **14.01% net CAGR, −70.5% maxDD**;
   quality-momentum 17.95%, Sharpe 0.86. Key read: our 2022-26 Sharpe 1.06-1.25
   is period-flattered; expect ~0.85-1.0 long-run.
   https://backtestindia.com/blog/quality-momentum-india-backtest
5. Raju SSRN series: Nifty-750 universe beats Nifty-200 (Sharpe 0.91 vs 0.71);
   vol-adjusted ranking highest Sharpe of 4 momentum metrics in India;
   "time in market beats timing" — counter-evidence to our SMA200 exit (test!).
   https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4453680

## Tier 3 — the one thing that "beat" us

6. **Capitalmind Momentum PMS** (live since 2019, ₹750+ Cr): ~28-29% CAGR live
   vs ~19% NSE500. Design ≈ ours (Nifty500 universe, weekly review, vol-based
   weights, move-to-cash). Caveats: top-decile momentum regime 2019-24, PMS
   fees, their own 2022 self-audit admitted returns "seemed stretched" and
   included "a generous dose of luck." Existence proof that OUR class can do
   ~25%+ in a good regime — not a better class.

## 7 improvements worth testing on our data (ranked)

1. **Buy/hold spread**: enter only rank ≤10, hold until rank >20-25 (we
   already do 10/30 — formalize and test 10/20 vs 10/25 vs 10/30).
2. **Vol-scaled exposure (scale-DOWN only)**: trailing 126d strategy vol >
   target (12-15% ann.) → proportionally reduce gross exposure to cash.
   Expect smoother equity curve more than higher CAGR.
3. **Vol-adjusted / idiosyncratic RS ranking**: rank by return÷vol (NSE's own
   momentum indices do this) or residual-vs-Nifty momentum (India Sharpe 1.38).
4. **Quality filter on candidates**: among top-20 RS, drop bottom half by
   ROE / leverage / share-turnover (+3.94pp net CAGR in BacktestIndia study).
5. **Specification ensemble**: 5-7 parallel variants (3/6/9/12m blends, offset
   rebalance days) at equal weight — kills single-spec luck.
6. **Wider universe (Nifty-750)** — only with point-in-time constituents.
7. **Re-validate SMA200 exit vs staying invested** (Indian evidence says
   timing may cost CAGR; our 2026 crash-dodge says it saves drawdown — measure
   both legs).

## Claims to ignore

| Claim | Why |
|---|---|
| Wright Momentum smallcase 322%/4yr (~43% CAGR) | Unaudited vendor model returns, bull-bottom start date |
| SSRN "Sharpe 3, 133% OOS" Nifty-50 paper | Outside credible range; overfit/hidden leverage suspected |
| smallcase platform CAGRs (pre live-only era) | Backtests on current constituents = lookahead + survivorship by construction |
| Any >25% CAGR Indian backtest on current index members | Survivorship haircut quantified at ~5pp CAGR (arxiv.org/abs/2603.19380) |
| Dual momentum (GEM) headlines | ±2,000bps dispersion across near-identical specs; live lagged backtest |
| Gross-of-cost academic Indian momentum (~45%) | Costs excluded explicitly; long-short monthly churn |
| Published anomaly numbers at face value | McLean & Pontiff: −26% OOS, −58% post-publication decay |

## Honest expectations reset

Long-run survivorship-adjusted Indian momentum ≈ **14-18% net CAGR with
occasional −40%+ drawdowns in unguarded variants**. Our backtest's Sharpe
1.06-1.25 is likely period-flattered; plan around ~0.85-1.0. The system is at
or above everything with credible evidence — the edge from here is execution
discipline and the 7 tests above.
