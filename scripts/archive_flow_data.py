#!/usr/bin/env python3
"""
Archive NSE FII/DII flow data for historical backtesting.

Run daily (after market close, e.g., 4:30 PM IST) to build a flow data archive.
Once you have 90+ days of data, use it to backtest the flow-exit system.

Usage:
    python scripts/archive_flow_data.py                    # Fetch and save today's data
    python scripts/archive_flow_data.py --list             # List archived files
    python scripts/archive_flow_data.py --load-all         # Load all archived data
"""

import argparse
import json
import os
import sys
from datetime import datetime, date
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.flow_fetcher import fetch_nse_fii_dii, FlowReading


def serialize_flow_reading(reading: FlowReading) -> dict:
    """Convert FlowReading to JSON-serializable dict."""
    return {
        "date": reading.date.isoformat(),
        "fii_net_cr": reading.fii_net_cr,
        "dii_net_cr": reading.dii_net_cr,
        "combined_net_cr": reading.combined_net_cr,
        "fii_3d_rolling": reading.fii_3d_rolling,
        "flow_positive": reading.flow_positive,
        "flow_reversing": reading.flow_reversing,
    }


def deserialize_flow_reading(d: dict) -> tuple[date, FlowReading]:
    """Convert JSON dict back to FlowReading."""
    parsed_date = datetime.fromisoformat(d["date"]).date()
    reading = FlowReading(
        date=parsed_date,
        fii_net_cr=d["fii_net_cr"],
        dii_net_cr=d["dii_net_cr"],
        combined_net_cr=d["combined_net_cr"],
        fii_3d_rolling=d["fii_3d_rolling"],
        flow_positive=d["flow_positive"],
        flow_reversing=d["flow_reversing"],
    )
    return parsed_date, reading


def get_archive_dir() -> str:
    """Get or create flow data archive directory."""
    archive_dir = "data/flow_archive"
    os.makedirs(archive_dir, exist_ok=True)
    return archive_dir


def archive_today() -> None:
    """Fetch today's FII/DII data and save to archive."""
    print("Fetching NSE FII/DII flow data...")
    flow = fetch_nse_fii_dii(days_back=30)

    if not flow:
        print("✗ No flow data returned from NSE API")
        return

    # Get the most recent date in the data
    most_recent_date = max(flow.keys())

    archive_dir = get_archive_dir()
    archive_path = os.path.join(
        archive_dir, f"flow_{most_recent_date.isoformat()}.json"
    )

    # Serialize for JSON
    serialized = {
        d.isoformat(): serialize_flow_reading(r)
        for d, r in flow.items()
    }

    with open(archive_path, "w") as f:
        json.dump(serialized, f, indent=2)

    print(f"✓ Archived {len(flow)} days to {archive_path}")
    print(f"  Date range: {min(flow.keys())} to {max(flow.keys())}")


def list_archives() -> None:
    """List all archived flow data files."""
    archive_dir = get_archive_dir()

    files = sorted(Path(archive_dir).glob("flow_*.json"))
    if not files:
        print("No archived flow data found.")
        return

    print(f"Archived flow data ({len(files)} files):\n")
    total_days = 0

    for filepath in files:
        with open(filepath) as f:
            data = json.load(f)

        n_days = len(data)
        dates = sorted(data.keys())
        total_days += n_days

        print(f"  {filepath.name}")
        print(f"    Days: {n_days}")
        print(f"    Range: {dates[0]} to {dates[-1]}")

    print(f"\n  Total days archived: {total_days}")


def load_all() -> dict[date, FlowReading]:
    """Load all archived flow data, deduplicated by date."""
    archive_dir = get_archive_dir()

    files = sorted(Path(archive_dir).glob("flow_*.json"))
    if not files:
        print("No archived flow data found.")
        return {}

    combined: dict[date, FlowReading] = {}

    for filepath in files:
        with open(filepath) as f:
            data = json.load(f)

        for date_str, reading_dict in data.items():
            d, reading = deserialize_flow_reading(reading_dict)
            combined[d] = reading  # Later files override earlier ones

    print(f"✓ Loaded {len(combined)} unique trading days from {len(files)} archive files")
    print(f"  Date range: {min(combined.keys())} to {max(combined.keys())}")

    return combined


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(
        description="Archive and manage NSE FII/DII flow data for backtesting."
    )
    p.add_argument(
        "--list", action="store_true",
        help="List all archived flow data files"
    )
    p.add_argument(
        "--load-all", action="store_true",
        help="Load all archived flow data and print summary"
    )
    return p.parse_args()


def main() -> None:
    """Main orchestration."""
    args = parse_args()

    if args.list:
        list_archives()
    elif args.load_all:
        flow = load_all()
    else:
        archive_today()


if __name__ == "__main__":
    main()
