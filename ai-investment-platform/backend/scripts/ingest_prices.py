"""
Ingest daily bars for the Phase 0 universe (20 large-cap US stocks) into SQLite.

Defaults to the FULL available history -- yfinance carries AAPL back to 1980,
and every name in the universe to its IPO. That depth exists for the backtest
rather than the dashboard: a trend-following lens tested only against a rising
market tells you almost nothing, and the archive needs to contain the dot-com
crash, 2008, COVID and 2022 for a leaderboard to mean anything.

The dashboard is unaffected -- it asks for a window per request (`?months=`),
and the deployed snapshot is trimmed separately by snapshot_for_deploy.py so a
~116MB working database doesn't become a ~116MB deployment.

Idempotent by design:
  - Instruments are upserted on (symbol, exchange) -- re-running never
    creates a duplicate instrument row.
  - Price bars are upserted on (instrument_id, interval, ts) -- re-fetching
    the same day just overwrites that row with the latest numbers instead
    of inserting a second copy.

That means it's always safe to just re-run this script to catch up on new
days, or to fix a partial run that errored halfway through.

Usage (from the repo root, with the venv active, after init_db.py):
    python backend/scripts/ingest_prices.py               # full history
    python backend/scripts/ingest_prices.py --months 23   # just the dashboard window
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import uuid
from datetime import datetime, timezone

from invest_platform.config.settings import DB_PATH
from invest_platform.config.universe import PHASE0_UNIVERSE
from invest_platform.infrastructure.db.session import get_connection
from invest_platform.infrastructure.market_data.yfinance_adapter import Bar, fetch_daily_bars

SOURCE = "yfinance"
# 50 years, i.e. "everything". yfinance clamps to each instrument's first
# trading day, so this is not 50 years of empty rows for a 2012 IPO.
FULL_HISTORY_MONTHS = 600


def upsert_instrument(conn: sqlite3.Connection, symbol: str, exchange: str, sector: str) -> str:
    """Return the instrument's id, creating the row on first sight."""
    row = conn.execute(
        "SELECT id FROM instruments WHERE symbol = ? AND exchange = ?",
        (symbol, exchange),
    ).fetchone()
    if row:
        return row["id"]

    instrument_id = str(uuid.uuid4())
    conn.execute(
        """
        INSERT INTO instruments (id, symbol, exchange, sector, metadata)
        VALUES (?, ?, ?, ?, ?)
        """,
        (instrument_id, symbol, exchange, sector, json.dumps({"phase": 0})),
    )
    return instrument_id


def upsert_bars(conn: sqlite3.Connection, instrument_id: str, bars: list[Bar]) -> int:
    now = datetime.now(timezone.utc).isoformat()
    conn.executemany(
        """
        INSERT INTO price_bars
            (instrument_id, ts, interval, open, high, low, close, adj_close, volume, source, ingested_at)
        VALUES (?, ?, '1d', ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (instrument_id, interval, ts) DO UPDATE SET
            open        = excluded.open,
            high        = excluded.high,
            low         = excluded.low,
            close       = excluded.close,
            adj_close   = excluded.adj_close,
            volume      = excluded.volume,
            ingested_at = excluded.ingested_at
        """,
        [
            (
                instrument_id,
                bar["ts"],
                bar["open"],
                bar["high"],
                bar["low"],
                bar["close"],
                bar["adj_close"],
                bar["volume"],
                SOURCE,
                now,
            )
            for bar in bars
        ],
    )
    return len(bars)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--months", type=int, default=FULL_HISTORY_MONTHS,
        help="how far back to fetch (default: full available history)",
    )
    args = parser.parse_args()

    conn = get_connection()
    total_bars = 0
    earliest: str | None = None
    try:
        for symbol, exchange, sector in PHASE0_UNIVERSE:
            print(f"Fetching {symbol:6s} ...", end=" ", flush=True)
            instrument_id = upsert_instrument(conn, symbol, exchange, sector)
            bars = fetch_daily_bars(symbol, months=args.months)
            n = upsert_bars(conn, instrument_id, bars)
            conn.commit()
            total_bars += n
            if bars:
                first = bars[0]["ts"][:10]
                earliest = first if earliest is None else min(earliest, first)
                print(f"{n:>6,} bars from {first}")
            else:
                print("no bars")
        print(f"\nDone. {total_bars:,} bars across {len(PHASE0_UNIVERSE)} instruments")
        if earliest:
            print(f"Earliest bar in the archive: {earliest}")
        print(f"-> {DB_PATH}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
