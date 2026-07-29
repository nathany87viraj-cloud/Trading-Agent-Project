"""
Create the SQLite database and apply schema.sql.

Safe to re-run: every statement in schema.sql uses IF NOT EXISTS, so running
this twice just confirms the tables already exist instead of erroring.

Usage (from the repo root, with the venv active):
    python backend/scripts/init_db.py
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from invest_platform.config.settings import DB_PATH

SCHEMA_PATH = (
    Path(__file__).resolve().parents[1]
    / "src" / "invest_platform" / "infrastructure" / "db" / "schema.sql"
)


def main() -> None:
    schema_sql = SCHEMA_PATH.read_text()
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript(schema_sql)
        conn.commit()
    finally:
        conn.close()
    print(f"Database ready at {DB_PATH}")


if __name__ == "__main__":
    main()
