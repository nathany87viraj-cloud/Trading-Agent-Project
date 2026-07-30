"""
Ingest current fundamentals + recent news for the Phase 0 universe.

Unlike ingest_prices.py, this script is NOT idempotent, and that is the
point. Price bars for a past day are settled facts, so re-fetching one
upserts in place. A fundamentals snapshot is only "what the provider said
at this moment", so every run APPENDS a new dated observation keyed on
`retrieved_at`. Running this daily is how the platform accumulates the
point-in-time archive it needs to score agent debates honestly -- see the
fundamentals comment block in schema.sql.

News is deduped on the provider's own item id, so re-running inside the
same news cycle won't create duplicate headlines; only genuinely new
stories are added.

Usage (from the repo root, with the venv active, after init_db.py):
    python backend/scripts/ingest_fundamentals.py
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from invest_platform.config.settings import DB_PATH
from invest_platform.config.universe import PHASE0_UNIVERSE
from invest_platform.infrastructure.db.session import get_connection
from invest_platform.infrastructure.market_data.yfinance_adapter import (
    fetch_fundamentals,
    fetch_news,
)

SOURCE = "yfinance"


def _instrument_id(conn: sqlite3.Connection, symbol: str, exchange: str) -> str | None:
    """
    Look up an existing instrument. Unlike ingest_prices.py this does NOT
    create missing rows: fundamentals for an instrument we have no price
    history for would be an orphan nothing can score against. Run
    ingest_prices.py first.
    """
    row = conn.execute(
        "SELECT id FROM instruments WHERE symbol = ? AND exchange = ?",
        (symbol, exchange),
    ).fetchone()
    return row["id"] if row else None


def write_fundamentals(
    conn: sqlite3.Connection, instrument_id: str, symbol: str, retrieved_at: str
) -> int:
    metrics = fetch_fundamentals(symbol)
    conn.executemany(
        """
        INSERT INTO fundamentals
            (instrument_id, metric, value, unit, period_end, reported_at, retrieved_at, source)
        VALUES (?, ?, ?, ?, NULL, NULL, ?, ?)
        ON CONFLICT (instrument_id, metric, retrieved_at) DO UPDATE SET
            value = excluded.value,
            unit  = excluded.unit
        """,
        [
            (instrument_id, m["metric"], m["value"], m["unit"], retrieved_at, SOURCE)
            for m in metrics
        ],
    )
    # period_end and reported_at stay NULL deliberately -- yfinance supplies
    # neither, and inventing them would make the archive look more
    # trustworthy than it is (schema.sql explains why an as-of query must
    # filter on retrieved_at instead).
    return len(metrics)


def write_news(
    conn: sqlite3.Connection, instrument_id: str, symbol: str, retrieved_at: str
) -> int:
    items = fetch_news(symbol)
    if not items:
        return 0
    # DO NOTHING, not DO UPDATE: the first time we saw a headline is the
    # honest retrieved_at for it. Overwriting on re-run would keep sliding
    # that timestamp forward and make old news look freshly discovered.
    conn.executemany(
        """
        INSERT INTO news_items
            (id, instrument_id, published_at, title, publisher, url, summary,
             content_type, retrieved_at, source)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (id) DO NOTHING
        """,
        [
            (
                item["id"],
                instrument_id,
                item["published_at"],
                item["title"],
                item["publisher"],
                item["url"],
                item["summary"],
                item["content_type"],
                retrieved_at,
                SOURCE,
            )
            for item in items
        ],
    )
    return len(items)


def main() -> None:
    conn = get_connection()
    # One timestamp for the whole run, not one per symbol: every metric in
    # this batch was observed in the same pass, and a shared retrieved_at
    # makes "the snapshot as of run N" a single exact query instead of a
    # range that might straddle two runs.
    retrieved_at = datetime.now(timezone.utc).isoformat()
    totals = {"metrics": 0, "news": 0, "skipped": 0}
    try:
        for symbol, exchange, _sector in PHASE0_UNIVERSE:
            instrument_id = _instrument_id(conn, symbol, exchange)
            if instrument_id is None:
                print(f"{symbol:6s} ... no instrument row; run ingest_prices.py first")
                totals["skipped"] += 1
                continue

            print(f"{symbol:6s} ...", end=" ", flush=True)
            n_metrics = write_fundamentals(conn, instrument_id, symbol, retrieved_at)
            n_news = write_news(conn, instrument_id, symbol, retrieved_at)
            conn.commit()
            totals["metrics"] += n_metrics
            totals["news"] += n_news
            print(f"{n_metrics} metrics, {n_news} news")

        print(
            f"\nDone at {retrieved_at}."
            f" {totals['metrics']} metric observations,"
            f" {totals['news']} news items seen,"
            f" {totals['skipped']} symbols skipped -> {DB_PATH}"
        )
    finally:
        conn.close()


if __name__ == "__main__":
    main()
