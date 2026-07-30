"""
SQLite connection helper.

One small function so every script -- and later, every repository class --
opens the database the same way, with the same pragmas. Centralizing this
now means there's exactly one place to change when Phase 0's raw sqlite3
calls eventually get replaced by SQLAlchemy against Postgres.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Iterator

from invest_platform.config.settings import DB_PATH, database_is_readonly


def get_connection() -> sqlite3.Connection:
    """
    Open the database, adapting to a read-only filesystem.

    On a serverless host the deployment bundle is mounted read-only, and two
    things that are harmless locally become fatal there: `sqlite3.connect` on a
    plain path will try to create the file (succeeding, silently, with an EMPTY
    database — so the dashboard renders zero rows rather than erroring, which is
    the worst possible failure mode), and `PRAGMA journal_mode = WAL` needs to
    write both the DB header and a `-shm` sidecar.

    Opening with `mode=ro` fixes both: a missing file raises instead of being
    created, and no journal is required. WAL stays on wherever the filesystem is
    writable, since that is what makes ingestion safe alongside a running
    dashboard.
    """
    if database_is_readonly():
        # uri=True is what makes the ?mode=ro query string meaningful rather
        # than part of the filename.
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    else:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("PRAGMA journal_mode = WAL;")  # safer for concurrent reads/writes

    conn.row_factory = sqlite3.Row  # lets you do row["symbol"] instead of row[1]
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session() -> Iterator[sqlite3.Connection]:
    """Context manager: commits on success, rolls back on exception."""
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
