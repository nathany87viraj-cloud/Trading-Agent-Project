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

from invest_platform.config.settings import DB_PATH


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # lets you do row["symbol"] instead of row[1]
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")  # safer for concurrent reads/writes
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
