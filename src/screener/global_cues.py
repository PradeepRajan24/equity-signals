"""Global market cues available before the Indian open.

US equities, commodities and FX close by ~01:30 IST, hours before NSE opens
at 09:15. So the global bar dated D-1 (US calendar) is fully known before
India's session on day D — using it for decisions at day D open is NOT
lookahead.

Alignment rule used here: global series are reindexed onto the NSE trading
calendar with ffill, then the backtest reads row t-1 for trades at t open
(same convention as the stock panels).

Provides:
  - fetch_global_daily()  – close series for each cue ticker
  - compute_global_gates() – boolean panels: per-cue "favorable" state
  - GLOBAL_RISK gate       – Nasdaq AND S&P above SMA50 (broad risk appetite)
  - sector cue mapping     – which gate applies to which sector
"""

from __future__ import annotations

import pandas as pd
import yfinance as yf

CUE_TICKERS = {
    "nasdaq": "^IXIC",
    "sp500": "^GSPC",
    "crude": "CL=F",
    "copper": "HG=F",
    "dxy": "DX-Y.NYB",
    "usdinr": "INR=X",
}

TREND_SMA = 50

# Sector (yfinance GICS-style) -> cue rule applied as an *entry* gate.
#   exporters benefit from US strength; metals follow copper; energy follows
#   crude; domestic sectors get no extra gate (Nifty regime already covers them)
SECTOR_CUE = {
    "Technology": "nasdaq_up",
    "Healthcare": "nasdaq_up",          # pharma exporters track US risk appetite
    "Basic Materials": "copper_up",     # metals & mining
    "Energy": "crude_up",
    # Financial Services / Industrials / Consumer * : domestic — no global gate
}


def fetch_global_daily(start: str = "2021-01-01") -> pd.DataFrame:
    """Daily closes for all cue tickers, columns = cue names."""
    raw = yf.download(
        list(CUE_TICKERS.values()), start=start, interval="1d",
        auto_adjust=True, progress=False, group_by="ticker", threads=True,
    )
    if raw is None or raw.empty:
        raise RuntimeError("global cue download returned no data")
    out = {}
    for name, ticker in CUE_TICKERS.items():
        try:
            s = raw[ticker]["Close"].dropna()
        except KeyError:
            continue
        s.index = pd.to_datetime(s.index).tz_localize(None)
        out[name] = s
    df = pd.DataFrame(out).sort_index()
    missing = set(CUE_TICKERS) - set(df.columns)
    if missing:
        print(f"[global_cues] WARNING: no data for {sorted(missing)}")
    return df


def compute_global_gates(cues: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """Boolean gate panel aligned to the NSE calendar.

    Columns:
      nasdaq_up / sp500_up / crude_up / copper_up – close > SMA50
      dxy_down                                    – DXY below SMA50 (risk-on for EM)
      global_risk – nasdaq_up AND sp500_up (broad gate for the full portfolio)
    """
    aligned = cues.reindex(cues.index.union(calendar)).ffill().reindex(calendar)
    sma = aligned.rolling(TREND_SMA, min_periods=TREND_SMA).mean()
    up = aligned > sma

    gates = pd.DataFrame(index=calendar)
    for col in ("nasdaq", "sp500", "crude", "copper"):
        if col in up.columns:
            gates[f"{col}_up"] = up[col]
    if "dxy" in up.columns:
        gates["dxy_down"] = ~up["dxy"]
    gates["global_risk"] = gates.get("nasdaq_up", True) & gates.get("sp500_up", True)
    return gates.fillna(False)
