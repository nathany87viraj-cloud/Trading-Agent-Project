"""
Produce the read-only database snapshot the deployed dashboard serves.

Publishing data is deliberately a separate, explicit step rather than a side
effect of ingesting it. The working database at `backend/data/platform.db` stays
untracked and changes every time you ingest; this writes a clean copy to
`backend/data/snapshot/platform.db`, which IS committed and therefore becomes
public the moment it is pushed. Making that its own command means you never
publish a day's data by accident, and `git status` stays quiet while you work.

Why a VACUUM INTO rather than a file copy
─────────────────────────────────────────
The live database runs in WAL mode, so its recent writes may sit in a separate
`-wal` sidecar rather than the main file. Copying `platform.db` alone can
therefore ship a database missing its newest rows -- silently, since the result
is a perfectly valid older database. `VACUUM INTO` reads through the WAL and
writes a single self-contained file with no sidecars, which is exactly what a
read-only serverless mount needs (it cannot create the `-shm` file WAL mode
would otherwise demand).

Usage (from the repo root, with the venv active):
    python backend/scripts/snapshot_for_deploy.py
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

from invest_platform.config.settings import DATA_DIR, DB_PATH
from invest_platform.infrastructure.db.session import get_connection

SNAPSHOT_DIR = DATA_DIR / "snapshot"
SNAPSHOT_PATH = SNAPSHOT_DIR / "platform.db"


def _counts(conn: sqlite3.Connection) -> dict[str, int]:
    out = {}
    for table in ("instruments", "price_bars", "fundamentals", "news_items"):
        try:
            out[table] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        except sqlite3.OperationalError:
            out[table] = 0
    return out


def main() -> None:
    if not DB_PATH.exists():
        sys.exit(
            f"No database at {DB_PATH}. Run init_db.py and the ingest scripts first."
        )

    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    # VACUUM INTO refuses to overwrite, so clear any previous snapshot first.
    if SNAPSHOT_PATH.exists():
        SNAPSHOT_PATH.unlink()

    source = get_connection()
    try:
        before = _counts(source)
        source.execute("VACUUM INTO ?", (str(SNAPSHOT_PATH),))
    finally:
        source.close()

    # Verify the copy independently rather than trusting the write. A snapshot
    # that is short a table is the kind of thing you would otherwise discover
    # from a deployed dashboard rendering zeros.
    check = sqlite3.connect(f"file:{SNAPSHOT_PATH}?mode=ro", uri=True)
    try:
        after = _counts(check)
        journal = check.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        check.close()

    if after != before:
        sys.exit(f"Snapshot mismatch — source {before}, snapshot {after}")

    # A snapshot left in WAL mode would need a -shm sidecar it cannot create on
    # a read-only mount. VACUUM INTO produces a rollback-journal file; assert it.
    if journal.lower() == "wal":
        sys.exit(f"Snapshot is in WAL mode ({journal}) — it will not open read-only")

    size_mb = SNAPSHOT_PATH.stat().st_size / 1_000_000
    live_mb = DB_PATH.stat().st_size / 1_000_000
    print(f"Snapshot written: {SNAPSHOT_PATH}")
    print(f"  {live_mb:.1f} MB live -> {size_mb:.1f} MB snapshot (journal: {journal})")
    for table, count in after.items():
        print(f"  {table:16s} {count:,}")
    print()
    print("This file is committed and becomes PUBLIC when pushed. To deploy it:")
    print(f"  git add {SNAPSHOT_PATH.relative_to(Path.cwd())
                      if SNAPSHOT_PATH.is_relative_to(Path.cwd()) else SNAPSHOT_PATH}")
    print('  git commit -m "Refresh dashboard data snapshot"')
    print("  git push")


if __name__ == "__main__":
    main()
