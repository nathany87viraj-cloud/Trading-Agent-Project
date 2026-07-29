"""
Ingest 2 years of daily bars for the Phase 0 universe (20 large-cap US
stocks) from yfinance into SQLite.

Idempotent by design:
  - Instruments are upserted on (symbol, exchange) -- re-running never
    creates a duplicate instrument row.
  - Price bars are upserted on (instrument_id, interval, ts) -- re-fetching
    the same day just overwrites that row with the latest numbers instead
    of inserting a second copy.

That means it's always safe to just re-run this script to catch up on new
days, or to fix a partial run that errored halfway through.

Usage (from the repo root, with the venv active, after init_db.py):
    python backend/scripts/ingest_prices.py
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone

from invest_platform.config.settings import DB_PATH
from invest_platform.config.universe import PHASE0_UNIVERSE
from invest_platform.infrastructure.db.session import get_connection
from invest_platform.infrastructure.market_data.yfinance_adapter import Bar, fetch_daily_bars

SOURCE = "yfinance"
PERIOD = "2y"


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
    conn = get_connection()
    total_bars = 0
    try:
        for symbol, exchange, sector in PHASE0_UNIVERSE:
            print(f"Fetching {symbol:6s} ...", end=" ", flush=True)
            instrument_id = upsert_instrument(conn, symbol, exchange, sector)
            bars = fetch_daily_bars(symbol, period=PERIOD)
            n = upsert_bars(conn, instrument_id, bars)
            conn.commit()
            total_bars += n
            print(f"{n} bars")
        print(f"\nDone. {total_bars} bars across {len(PHASE0_UNIVERSE)} instruments -> {DB_PATH}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
