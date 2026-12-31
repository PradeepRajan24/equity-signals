# equity-signals

Screening, backtesting and trading signals for NSE/BSE equities.

## What is in it

- `src/screener`: a momentum screener (liquidity, trend, distance from the 52-week high, volatility, relative strength) and global market cues.
- `src/data`: broker clients (Zerodha Kite, Angel One), a live price stream, candle building and storage.
- `scripts`: backtests, parameter sweeps, paper trading and daily screens.
- `tests`: unit tests.

The main strategy and its backtest are written up in [RS_ROTATION_RESULTS.md](RS_ROTATION_RESULTS.md); other approaches are compared in [RESEARCH_STRATEGY_LANDSCAPE.md](RESEARCH_STRATEGY_LANDSCAPE.md).

## Backtest, 2022-01 to 2026-06

| | Strategy | Nifty |
|---|---|---|
| Total return | +99.3% | +31.7% |
| Out of sample (from 2025) | +3.5% | -2.2% |

The stock universe is today's index members, so absolute returns are flattered by survivorship bias. This is not investment advice.

## Running it

Needs Python 3.12 or newer.

    cp .env.example .env        # add your broker and Telegram details
    make install
    make test-unit
    python3 scripts/screen_today.py

The database targets in the `Makefile` expect a `docker/` folder that is not included. Price data is not in the repository.

## License

Copyright (c) 2026 Pradeep Rajan. All rights reserved. See [LICENSE](LICENSE).
