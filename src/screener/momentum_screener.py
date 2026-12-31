"""Point-in-time momentum screener over a stock universe.

Every value computed for date t uses ONLY data up to and including t.
The backtest trades at t+1 open, so there is no lookahead.

Screen (all must pass to be eligible):
  1. Liquidity   – 20d median turnover >= MIN_TURNOVER_CR crore
  2. Price       – close >= MIN_PRICE (no penny stocks)
  3. Stage-2     – close > SMA200 and SMA50 > SMA200 (established uptrend)
  4. Near high   – close within NEAR_HIGH_PCT of 252d high
  5. Vol sanity  – 14d ATR% of price <= MAX_ATR_PCT (no junk spikes)

Rank (among eligible): blended relative strength
  0.6 * 126d return + 0.4 * 63d return, each cross-sectionally
  percentile-ranked so the two horizons are comparable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ScreenerConfig:
    min_turnover_cr: float = 5.0      # 20d median traded value, in ₹ crore
    min_price: float = 50.0
    sma_fast: int = 50
    sma_slow: int = 200
    near_high_pct: float = 0.25       # within 25% of 52-week high
    max_atr_pct: float = 6.0          # ATR(14) as % of close
    ret_long_days: int = 126          # ~6 months
    ret_short_days: int = 63          # ~3 months
    w_long: float = 0.6
    w_short: float = 0.4
    rank_mode: str = "raw"            # "raw" | "vol_adj" | "imom" | "imom_ir"
    imom_beta_days: int = 126         # market-beta estimation window (residual momentum)
    imom_skip_days: int = 21          # skip most-recent month (short-term reversal)


@dataclass(frozen=True)
class ScreenerPanels:
    """Wide date x symbol matrices the backtest consumes."""
    eligible: pd.DataFrame    # bool – passed all filters
    rs_rank: pd.DataFrame     # float 0..1 – cross-sectional RS percentile (NaN if ineligible)
    above_sma_fast: pd.DataFrame  # bool – close > SMA50, used as a per-position exit


def _atr_pct(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        keys=["hl", "hc", "lc"],
    ).groupby(level=1).max()
    atr = tr.rolling(n, min_periods=n).mean()
    return atr / close * 100.0


def _residual_momentum(
    close: pd.DataFrame, market_close: pd.Series, cfg: ScreenerConfig
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Idiosyncratic (residual) momentum, Blitz-Huij-Martens style, daily.

    For each stock, a trailing-window market-model regression strips the
    market-explained part of returns; the leftover (residual) carries the
    stock-specific momentum. Beta/alpha are rolling (use only trailing data),
    so there is no lookahead.

    Returns (cum_resid, cum_resid_over_residvol): the cumulative residual
    return over [t-beta_days, t-skip_days] and that quantity divided by the
    residual volatility (an information-ratio form, closest to BHM 2011).
    """
    r = close.pct_change(fill_method=None)
    m = market_close.reindex(close.index).pct_change(fill_method=None)
    w = cfg.imom_beta_days

    mean_m = m.rolling(w, min_periods=w).mean()
    var_m = (m * m).rolling(w, min_periods=w).mean() - mean_m**2
    mean_r = r.rolling(w, min_periods=w).mean()
    # cov(r_i, m) trailing-window, broadcast market series across columns
    cov = r.mul(m, axis=0).rolling(w, min_periods=w).mean().sub(mean_r.mul(mean_m, axis=0))
    beta = cov.div(var_m, axis=0)

    # demeaned residual: e = (r - mean_r) - beta*(m - mean_m), all trailing as-of t
    resid = r.sub(mean_r).sub(beta.mul(m.sub(mean_m), axis=0))

    skip = cfg.imom_skip_days
    win = w - skip
    resid_skipped = resid.shift(skip)
    cum = resid_skipped.rolling(win, min_periods=win).sum()
    sd = resid_skipped.rolling(win, min_periods=win).std()
    return cum, cum / sd


def compute_screener_panels(
    open_: pd.DataFrame,
    high: pd.DataFrame,
    low: pd.DataFrame,
    close: pd.DataFrame,
    volume: pd.DataFrame,
    cfg: ScreenerConfig = ScreenerConfig(),
    market_close: pd.Series | None = None,
) -> ScreenerPanels:
    """Compute eligibility + RS rank panels for the whole history at once.

    market_close: required when cfg.rank_mode is 'imom'/'imom_ir' — daily
    close of the market index (e.g. Nifty) used for residual momentum.
    """
    for name, df in [("high", high), ("low", low), ("volume", volume)]:
        if not df.index.equals(close.index) or not df.columns.equals(close.columns):
            raise ValueError(f"panel {name!r} is not aligned with close")

    turnover_cr = (close * volume).rolling(20, min_periods=20).median() / 1e7
    sma_fast = close.rolling(cfg.sma_fast, min_periods=cfg.sma_fast).mean()
    sma_slow = close.rolling(cfg.sma_slow, min_periods=cfg.sma_slow).mean()
    high_252 = close.rolling(252, min_periods=200).max()
    atr_pct = _atr_pct(high, low, close)

    eligible = (
        (turnover_cr >= cfg.min_turnover_cr)
        & (close >= cfg.min_price)
        & (close > sma_slow)
        & (sma_fast > sma_slow)
        & (close >= high_252 * (1.0 - cfg.near_high_pct))
        & (atr_pct <= cfg.max_atr_pct)
    ).fillna(False)

    if cfg.rank_mode in ("imom", "imom_ir"):
        if market_close is None:
            raise ValueError(f"rank_mode {cfg.rank_mode!r} requires market_close")
        cum, cum_ir = _residual_momentum(close, market_close, cfg)
        signal = cum if cfg.rank_mode == "imom" else cum_ir
        score = signal.where(eligible)
        rs_rank = score.rank(axis=1, pct=True)
        above_sma_fast = (close > sma_fast).fillna(False)
        return ScreenerPanels(eligible=eligible, rs_rank=rs_rank,
                              above_sma_fast=above_sma_fast)

    ret_long = close.pct_change(cfg.ret_long_days, fill_method=None)
    ret_short = close.pct_change(cfg.ret_short_days, fill_method=None)

    if cfg.rank_mode == "vol_adj":
        # Sharpe-style ranking: return divided by realized vol over the same
        # window (NSE momentum indices use vol-normalized scores)
        daily = close.pct_change(fill_method=None)
        vol_long = daily.rolling(cfg.ret_long_days, min_periods=cfg.ret_long_days).std()
        vol_short = daily.rolling(cfg.ret_short_days, min_periods=cfg.ret_short_days).std()
        ret_long = ret_long / (vol_long * np.sqrt(252.0))
        ret_short = ret_short / (vol_short * np.sqrt(252.0))
    elif cfg.rank_mode != "raw":
        raise ValueError(f"unknown rank_mode {cfg.rank_mode!r}")

    masked_long = ret_long.where(eligible)
    masked_short = ret_short.where(eligible)
    score = (
        cfg.w_long * masked_long.rank(axis=1, pct=True)
        + cfg.w_short * masked_short.rank(axis=1, pct=True)
    )
    rs_rank = score.rank(axis=1, pct=True)

    above_sma_fast = (close > sma_fast).fillna(False)

    return ScreenerPanels(eligible=eligible, rs_rank=rs_rank, above_sma_fast=above_sma_fast)


def top_candidates(panels: ScreenerPanels, dt: pd.Timestamp, n: int) -> list[str]:
    """Top-n symbols by RS rank on a given date (descending)."""
    if dt not in panels.rs_rank.index:
        return []
    row = panels.rs_rank.loc[dt].dropna().sort_values(ascending=False)
    return list(row.head(n).index)


def compute_regime(nifty_close: pd.Series, sma_risk_off: int = 200, sma_caution: int = 50) -> pd.DataFrame:
    """Market regime from Nifty: 'risk_on' (> SMA50), 'caution' (between), 'risk_off' (< SMA200).

    risk_on   – new entries allowed
    caution   – hold existing, no new entries
    risk_off  – exit everything, sit in cash
    """
    sma_s = nifty_close.rolling(sma_caution, min_periods=sma_caution).mean()
    sma_l = nifty_close.rolling(sma_risk_off, min_periods=sma_risk_off).mean()
    regime = pd.Series("caution", index=nifty_close.index)
    regime[nifty_close > sma_s] = "risk_on"
    regime[nifty_close < sma_l] = "risk_off"
    return regime.to_frame("regime")
