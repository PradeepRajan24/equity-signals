"""
NSE FII/DII flow data fetcher.

Retrieves daily institutional (FII and DII) net buy/sell data from the NSE public API
and computes flow metrics (positive/reversing) to enable flow-based exit decisions.

Usage:
    flow_data = fetch_nse_fii_dii(days_back=90)
    flow_exit_map = build_flow_exit_map(flow_data, signal_direction="BUY")
    # flow_exit_map[date] = True → institutions reversing, exit signal
"""

import json
import logging
import urllib.request
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Dict

import structlog

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class FlowReading:
    """Daily FII/DII flow snapshot."""
    date: date
    fii_net_cr: float       # FII net buy/sell in crores (positive = net buy)
    dii_net_cr: float       # DII net buy/sell in crores
    combined_net_cr: float  # fii_net_cr + dii_net_cr
    fii_3d_rolling: float   # rolling 3-day FII net
    flow_positive: bool     # True = institutions net buying
    flow_reversing: bool    # True = 2+ consecutive days FII selling


def fetch_nse_fii_dii(days_back: int = 90, use_archive: bool = True) -> Dict[date, FlowReading]:
    """
    Fetch NSE FII/DII daily net buy/sell data.

    Args:
        days_back: Number of days of historical data to fetch (max ~90 from NSE API).
        use_archive: If True, try to load archived data first (for backtesting).

    Returns:
        dict[date, FlowReading] — FII/DII readings keyed by trading date.
        Empty dict on network error (graceful degradation).
    """
    url = "https://www.nseindia.com/api/fiidiiTradeReact"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }

    # Try loading from archive first if requested
    if use_archive:
        from pathlib import Path
        archive_dir = Path("data/flow_archive")
        if archive_dir.exists():
            archive_files = sorted(archive_dir.glob("flow_*.json"))
            if archive_files:
                logger.info("flow_fetch.archive_attempt", n_files=len(archive_files))
                combined: Dict[date, FlowReading] = {}
                for archive_file in archive_files:
                    try:
                        with open(archive_file) as f:
                            data = json.load(f)
                        for date_str, reading_dict in data.items():
                            parsed_date = datetime.fromisoformat(date_str).date()
                            reading = FlowReading(
                                date=parsed_date,
                                fii_net_cr=reading_dict["fii_net_cr"],
                                dii_net_cr=reading_dict["dii_net_cr"],
                                combined_net_cr=reading_dict["combined_net_cr"],
                                fii_3d_rolling=reading_dict["fii_3d_rolling"],
                                flow_positive=reading_dict["flow_positive"],
                                flow_reversing=reading_dict["flow_reversing"],
                            )
                            combined[parsed_date] = reading
                    except Exception:
                        continue
                if combined:
                    logger.info("flow_fetch.archive_loaded", n_dates=len(combined))
                    return combined

    try:
        logger.info("flow_fetch.start", url=url, days_back=days_back)
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = json.loads(resp.read().decode())
    except Exception as e:
        logger.warning(
            "flow_fetch.error",
            error=str(e),
            message="NSE FII/DII API unreachable; flow-based exits disabled",
        )
        return {}

    if not isinstance(raw, list):
        logger.warning("flow_fetch.invalid_format", type=type(raw).__name__)
        return {}

    # Parse FII and DII rows
    fii_rows = {}
    dii_rows = {}

    for row in raw:
        try:
            category = row.get("category", "").strip()
            date_str = row.get("date", "").strip()
            net_cr = float(row.get("netValue", 0))

            if not date_str:
                continue

            # Parse date: NSE returns "01-Apr-2026" format
            try:
                parsed_date = datetime.strptime(date_str, "%d-%b-%Y").date()
            except ValueError:
                continue

            if category == "FII/FPI":
                fii_rows[parsed_date] = net_cr
            elif category == "DII":
                dii_rows[parsed_date] = net_cr
        except (KeyError, ValueError, TypeError):
            continue

    # Align and combine
    all_dates = sorted(set(fii_rows.keys()) | set(dii_rows.keys()))
    readings: Dict[date, FlowReading] = {}
    fii_history = []  # for rolling 3-day sum and reversal detection

    for d in all_dates:
        fii_net = fii_rows.get(d, 0.0)
        dii_net = dii_rows.get(d, 0.0)
        combined_net = fii_net + dii_net

        # Compute rolling 3-day FII net
        fii_history.append(fii_net)
        if len(fii_history) > 3:
            fii_history.pop(0)
        fii_3d_rolling = sum(fii_history)

        # Detect flow reversal: 2+ consecutive days FII selling
        flow_reversing = False
        if len(fii_history) >= 2:
            # Check if last 2 FII nets are both negative
            flow_reversing = all(x < 0 for x in fii_history[-2:])

        reading = FlowReading(
            date=d,
            fii_net_cr=fii_net,
            dii_net_cr=dii_net,
            combined_net_cr=combined_net,
            fii_3d_rolling=fii_3d_rolling,
            flow_positive=(combined_net >= 0),
            flow_reversing=flow_reversing,
        )
        readings[d] = reading

    logger.info(
        "flow_fetch.complete",
        n_dates=len(readings),
        date_range=f"{all_dates[0] if all_dates else 'N/A'} to {all_dates[-1] if all_dates else 'N/A'}",
    )
    return readings


def build_flow_exit_map(
    flow: Dict[date, FlowReading], signal_direction: str
) -> Dict[date, bool]:
    """
    Build a map of dates where flow-based exit should trigger.

    Args:
        flow: dict[date, FlowReading] from fetch_nse_fii_dii().
        signal_direction: "BUY" or "SELL".

    Returns:
        dict[date, bool] — True = flow says exit on this date.
    """
    flow_exit_map = {}

    for d, reading in flow.items():
        should_exit = False

        if signal_direction == "BUY":
            # For long positions, exit when FII is reversing (selling)
            should_exit = reading.flow_reversing
        elif signal_direction == "SELL":
            # For short positions, exit when FII is positive (buying, absorbing supply)
            should_exit = reading.flow_positive

        if should_exit:
            flow_exit_map[d] = True

    return flow_exit_map
