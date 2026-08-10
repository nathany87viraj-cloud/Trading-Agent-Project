"""
Restore the point-in-time archive from JSONL into a database.

The inverse of export_archive.py, and the reason the archive is the store of
record rather than a backup. The refresh workflow starts every run from a
fresh checkout with no working database: it rebuilds one from the committed
snapshot, replays the archive into it, ingests the day, and exports again.
Without this step each run would see an empty fundamentals table, re-append
observations it already had, and lose the dedup that keeps the record honest.

Symbols, not instrument ids
───────────────────────────
The archive stores `symbol`; this resolves it against whatever `instruments`
row exists locally. Instrument ids are database-local UUIDs, so an archive
keyed on them could only ever be restored into the exact database that wrote
it -- which would defeat the point of having a portable record.

An unknown symbol is skipped rather than fatal: it means the archive knows
about an instrument this database has no price history for, which is a thin
database, not a corrupt archive. Run ingest_prices.py first and re-import.

Idempotent: rows already present are left alone (`INSERT OR IGNORE` against
the tables' own primary keys), so running it twice changes nothing.

Usage (from the repo root, with the venv active):
    python backend/scripts/import_archive.py
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Iterator

from invest_platform.config.settings import DATA_DIR
from invest_platform.infrastructure.db.session import get_connection

ARCHIVE_DIR = DATA_DIR / "archive"
FUNDAMENTALS_PATH = ARCHIVE_DIR / "fundamentals.jsonl"
NEWS_PATH = ARCHIVE_DIR / "news.jsonl"


def _read(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with path.open() as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                sys.exit(f"{path}:{line_no} is not valid JSON: {exc}")


def _symbol_map(conn: sqlite3.Connection) -> dict[str, str]:
    return {r["symbol"]: r["id"] for r in conn.execute("SELECT id, symbol FROM instruments")}


def import_archive(conn: sqlite3.Connection) -> dict[str, int]:
    symbols = _symbol_map(conn)
    stats = {"fundamentals": 0, "news": 0, "unknown_symbols": 0}
    unknown: set[str] = set()

    for row in _read(FUNDAMENTALS_PATH):
        instrument_id = symbols.get(row["symbol"])
        if instrument_id is None:
            unknown.add(row["symbol"])
            continue
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO fundamentals
                (instrument_id, metric, value, unit, period_end,
                 reported_at, retrieved_at, source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (instrument_id, row["metric"], row["value"], row["unit"],
             row["period_end"], row["reported_at"], row["retrieved_at"], row["source"]),
        )
        stats["fundamentals"] += cur.rowcount

    for row in _read(NEWS_PATH):
        instrument_id = symbols.get(row["symbol"])
        if instrument_id is None:
            unknown.add(row["symbol"])
            continue
        cur = conn.execute(
            """
            INSERT OR IGNORE INTO news_items
                (id, instrument_id, published_at, title, publisher, url,
                 summary, content_type, retrieved_at, source)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (row["id"], instrument_id, row["published_at"], row["title"],
             row["publisher"], row["url"], row["summary"], row["content_type"],
             row["retrieved_at"], row["source"]),
        )
        stats["news"] += cur.rowcount

    conn.commit()
    stats["unknown_symbols"] = len(unknown)
    if unknown:
        print(f"Skipped {len(unknown)} unknown symbols: {', '.join(sorted(unknown))}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    conn = get_connection()
    try:
        stats = import_archive(conn)
    finally:
        conn.close()

    print(
        f"Restored from {ARCHIVE_DIR}\n"
        f"  fundamentals +{stats['fundamentals']} rows\n"
        f"  news         +{stats['news']} rows"
    )


if __name__ == "__main__":
    main()
