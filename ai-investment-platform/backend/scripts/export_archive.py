"""
Export the point-in-time archive to append-only JSONL.

Why this file exists
────────────────────
`fundamentals` and `news_items` are the only data in this system that cannot
be re-fetched. Price bars for a past day are settled facts -- delete them and
yfinance hands them back. A fundamentals snapshot is "what the provider said
at 14:03 on the 30th"; once that moment passes there is no way to recover it,
and the whole point-in-time discipline the scoring rests on depends on having
it. 240 rows of irreplaceable data next to 177,384 rows of reproducible data.

The working database is 220MB and gitignored, so nothing durable lives there
-- it is a local convenience, not a store of record. Committing it is not an
option either: a 5MB binary snapshot re-committed daily is ~1.25GB of git
history a year, and git cannot delta-compress SQLite pages.

JSONL solves both problems. It appends, so a day's ingest is a few hundred new
lines that git stores as a small delta; it is text, so the archive diffs and
reviews like source; and it is readable without this codebase, which matters
for something whose value is being an audit record. The archive is the store
of record. The database is a cache of it.

Idempotent by construction: rows already in the file are skipped, keyed on the
same natural keys the tables use. Running twice in one day appends nothing the
second time.

Usage (from the repo root, with the venv active):
    python backend/scripts/export_archive.py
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

# Natural keys, matching the tables' own uniqueness rules. `symbol` rather than
# `instrument_id`: instrument ids are database-local UUIDs, so an archive keyed
# on them could not be restored into a database built elsewhere -- which is
# exactly what the refresh workflow does every run.
FUNDAMENTALS_KEY = ("symbol", "metric", "retrieved_at")
# `id` is the provider's own story id and is the table's whole primary key, so
# it identifies a headline on its own -- a story filed against two instruments
# is one row here, matching how the table already stores it.
NEWS_KEY = ("id",)


def _read_keys(path: Path, key: tuple[str, ...]) -> set[tuple[str, ...]]:
    """Natural keys already in the archive. Missing file -> empty set."""
    if not path.exists():
        return set()
    seen: set[tuple[str, ...]] = set()
    with path.open() as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                # Loud rather than silent: a corrupt archive line means the
                # dedup below would re-append rows that are already there, and
                # silently doubling the record of what was known when is the
                # one failure this file exists to prevent.
                sys.exit(f"{path}:{line_no} is not valid JSON: {exc}")
            seen.add(tuple(str(row.get(k)) for k in key))
    return seen


def _rows(conn: sqlite3.Connection, sql: str) -> Iterator[dict[str, Any]]:
    for row in conn.execute(sql):
        yield {k: row[k] for k in row.keys()}


def _append(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        for row in rows:
            # sort_keys so a re-export of the same row is byte-identical and
            # git sees no diff; the file is meant to be reviewable.
            fh.write(json.dumps(row, sort_keys=True) + "\n")


def export(conn: sqlite3.Connection) -> dict[str, int]:
    """Append anything in the database that is not already in the archive."""
    fundamentals = list(_rows(conn, """
        SELECT i.symbol, f.metric, f.value, f.unit, f.source,
               f.period_end, f.reported_at, f.retrieved_at
        FROM fundamentals f
        JOIN instruments i ON i.id = f.instrument_id
        ORDER BY f.retrieved_at, i.symbol, f.metric
    """))
    news = list(_rows(conn, """
        SELECT n.id, i.symbol, n.published_at, n.title, n.publisher, n.url,
               n.summary, n.content_type, n.retrieved_at, n.source
        FROM news_items n
        JOIN instruments i ON i.id = n.instrument_id
        ORDER BY n.retrieved_at, i.symbol, n.id
    """))

    have_f = _read_keys(FUNDAMENTALS_PATH, FUNDAMENTALS_KEY)
    have_n = _read_keys(NEWS_PATH, NEWS_KEY)

    new_f = [r for r in fundamentals
             if tuple(str(r[k]) for k in FUNDAMENTALS_KEY) not in have_f]
    new_n = [r for r in news
             if tuple(str(r[k]) for k in NEWS_KEY) not in have_n]

    if new_f:
        _append(FUNDAMENTALS_PATH, new_f)
    if new_n:
        _append(NEWS_PATH, new_n)

    return {
        "fundamentals_added": len(new_f),
        "news_added": len(new_n),
        "fundamentals_total": len(have_f) + len(new_f),
        "news_total": len(have_n) + len(new_n),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()

    conn = get_connection()
    try:
        stats = export(conn)
    finally:
        conn.close()

    print(
        f"Archive at {ARCHIVE_DIR}\n"
        f"  fundamentals +{stats['fundamentals_added']} "
        f"({stats['fundamentals_total']} total)\n"
        f"  news         +{stats['news_added']} "
        f"({stats['news_total']} total)"
    )


if __name__ == "__main__":
    main()
