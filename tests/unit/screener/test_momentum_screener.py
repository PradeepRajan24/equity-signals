"""Unit tests for the point-in-time momentum screener."""

import numpy as np
import pandas as pd
import pytest

from src.screener.momentum_screener import (
    ScreenerConfig,
    compute_regime,
    compute_screener_panels,
    top_candidates,
)

N_DAYS = 320


def _make_panels(prices: dict[str, np.ndarray], volume: float = 1_000_000):
    """Build aligned OHLCV panels from per-symbol close arrays."""
    idx = pd.bdate_range("2024-01-01", periods=N_DAYS)
    close = pd.DataFrame({s: p for s, p in prices.items()}, index=idx)
    open_ = close.shift(1).fillna(close)
    high = close * 1.01
    low = close * 0.99
    vol = pd.DataFrame(volume, index=idx, columns=close.columns)
    return open_, high, low, close, vol


def _trend(start: float, daily_ret: float) -> np.ndarray:
    return start * np.cumprod(np.full(N_DAYS, 1.0 + daily_ret))


class TestEligibility:
    def test_uptrend_liquid_stock_is_eligible(self):
        o, h, l, c, v = _make_panels({"UP": _trend(100, 0.002), "FLAT": np.full(N_DAYS, 100.0)})
        panels = compute_screener_panels(o, h, l, c, v)
        # after warmup (252d for 52w high), the uptrend stock passes
        assert panels.eligible["UP"].iloc[-1]

    def test_downtrend_stock_is_excluded(self):
        o, h, l, c, v = _make_panels({"DOWN": _trend(500, -0.002), "UP": _trend(100, 0.002)})
        panels = compute_screener_panels(o, h, l, c, v)
        assert not panels.eligible["DOWN"].iloc[-1]

    def test_penny_stock_is_excluded(self):
        o, h, l, c, v = _make_panels({"PENNY": _trend(10, 0.002), "UP": _trend(100, 0.002)})
        panels = compute_screener_panels(o, h, l, c, v)
        assert not panels.eligible["PENNY"].iloc[-1]

    def test_illiquid_stock_is_excluded(self):
        o, h, l, c, v = _make_panels({"THIN": _trend(100, 0.002), "UP": _trend(100, 0.002)})
        v["THIN"] = 100  # ~₹10k/day turnover, far below 5cr
        panels = compute_screener_panels(o, h, l, c, v)
        assert not panels.eligible["THIN"].iloc[-1]

    def test_warmup_period_is_ineligible(self):
        o, h, l, c, v = _make_panels({"UP": _trend(100, 0.002)})
        panels = compute_screener_panels(o, h, l, c, v)
        assert not panels.eligible["UP"].iloc[:150].any()


class TestRanking:
    def test_stronger_momentum_ranks_higher(self):
        o, h, l, c, v = _make_panels({
            "STRONG": _trend(100, 0.004),
            "MILD": _trend(100, 0.001),
            "MID": _trend(100, 0.002),
        })
        panels = compute_screener_panels(o, h, l, c, v)
        last = c.index[-1]
        top = top_candidates(panels, last, 3)
        assert top[0] == "STRONG"

    def test_ineligible_stock_has_no_rank(self):
        o, h, l, c, v = _make_panels({"DOWN": _trend(500, -0.002), "UP": _trend(100, 0.002)})
        panels = compute_screener_panels(o, h, l, c, v)
        assert np.isnan(panels.rs_rank["DOWN"].iloc[-1])

    def test_no_lookahead_in_rank(self):
        """Rank at day t must not change when future prices change."""
        prices = {"A": _trend(100, 0.003), "B": _trend(100, 0.001)}
        o, h, l, c, v = _make_panels(prices)
        panels_full = compute_screener_panels(o, h, l, c, v)
        t = c.index[280]
        # mangle the future: crash A after day 280
        c2 = c.copy()
        c2.loc[c2.index > t, "A"] = 1.0
        panels_cut = compute_screener_panels(o, c2 * 1.01, c2 * 0.99, c2, v)
        pd.testing.assert_series_equal(
            panels_full.rs_rank.loc[t], panels_cut.rs_rank.loc[t]
        )


class TestResidualMomentum:
    def _market(self, n=N_DAYS):
        idx = pd.bdate_range("2024-01-01", periods=n)
        return pd.Series(_trend(20000, 0.0005), index=idx)

    def test_imom_requires_market(self):
        o, h, l, c, v = _make_panels({"A": _trend(100, 0.002), "B": _trend(100, 0.001)})
        with pytest.raises(ValueError, match="requires market_close"):
            compute_screener_panels(o, h, l, c, v, ScreenerConfig(rank_mode="imom"))

    def test_imom_no_lookahead(self):
        """Mangling strictly-future prices must not change a past rank row."""
        prices = {"A": _trend(100, 0.003), "B": _trend(100, 0.001), "C": _trend(100, 0.002)}
        o, h, l, c, v = _make_panels(prices)
        mkt = self._market()
        cfg = ScreenerConfig(rank_mode="imom")
        full = compute_screener_panels(o, h, l, c, v, cfg, market_close=mkt)
        t = c.index[300]
        fut = c.index > t
        c2, h2, l2, o2 = (x.copy() for x in (c, h, l, o))
        for x in (c2, h2, l2, o2):
            x.loc[fut] *= 0.5
        m2 = mkt.copy(); m2.loc[m2.index > t] *= 0.5
        cut = compute_screener_panels(o2, h2, l2, c2, v, cfg, market_close=m2)
        pd.testing.assert_series_equal(full.rs_rank.loc[t], cut.rs_rank.loc[t])

    def test_imom_ir_runs(self):
        o, h, l, c, v = _make_panels({"A": _trend(100, 0.003), "B": _trend(100, 0.001)})
        panels = compute_screener_panels(o, h, l, c, v,
                                         ScreenerConfig(rank_mode="imom_ir"),
                                         market_close=self._market())
        assert panels.rs_rank.shape == c.shape


class TestRegime:
    def test_rising_market_is_risk_on(self):
        idx = pd.bdate_range("2024-01-01", periods=300)
        nifty = pd.Series(_trend(20000, 0.001)[:300], index=idx)
        regime = compute_regime(nifty)["regime"]
        assert regime.iloc[-1] == "risk_on"

    def test_crashed_market_is_risk_off(self):
        idx = pd.bdate_range("2024-01-01", periods=300)
        vals = np.concatenate([_trend(20000, 0.001)[:250], _trend(20000, -0.02)[:50]])
        nifty = pd.Series(vals, index=idx)
        regime = compute_regime(nifty)["regime"]
        assert regime.iloc[-1] == "risk_off"


class TestValidation:
    def test_misaligned_panels_raise(self):
        o, h, l, c, v = _make_panels({"A": _trend(100, 0.002)})
        with pytest.raises(ValueError, match="not aligned"):
            compute_screener_panels(o, h, l, c.iloc[:-5], v)
