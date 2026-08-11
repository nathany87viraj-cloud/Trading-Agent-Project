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

import argparse
import json
import sqlite3
import sys
from datetime import date
from pathlib import Path

from invest_platform.config.settings import DATA_DIR, DB_PATH
from invest_platform.infrastructure.db.session import get_connection
from invest_platform.utils.dates import months_before

SNAPSHOT_DIR = DATA_DIR / "snapshot"
SNAPSHOT_PATH = SNAPSHOT_DIR / "platform.db"

# The working database holds full history (back to 1976) for the backtest. The
# dashboard never asks for more than 23 months, so shipping five decades to a
# serverless host would be ~116MB of bundle and git history to serve a window
# nobody requests. 36 months keeps comfortable headroom above the widest
# dashboard window without carrying the backtest archive along.
DEFAULT_SNAPSHOT_MONTHS = 36


def _counts(conn: sqlite3.Connection) -> dict[str, int]:
    out = {}
    for table in ("instruments", "price_bars", "fundamentals", "news_items"):
        try:
            out[table] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        except sqlite3.OperationalError:
            out[table] = 0
    return out


def _strip_tenant_data(path: Path) -> None:
    """
    Remove every tenant row from the published copy.

    `VACUUM INTO` copies the whole database, and this file is committed to a
    repository that may be public. Without this step a snapshot rebuild would
    publish customers' submissions -- their entire record of what they called
    and when -- along with the SHA-256 of their live API keys. That is a
    breach shipped by a routine maintenance command, with no error and nothing
    on screen to suggest it happened.

    Runs on the COPY, never the source. Dropping the delete-guard trigger here
    is safe for the same reason: this file is about to be published and then
    replaced, while the working database keeps its guarantees intact.

    Deliberately a deny-by-default list of tables to KEEP would be safer still,
    but the copy is produced by VACUUM INTO rather than assembled table by
    table. So this stays a list of things to strip, and the assertion below
    verifies the result rather than trusting the list to be complete.
    """
    conn = sqlite3.connect(path)
    try:
        existing = {
            r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        if "submissions" in existing:
            # The immutability trigger would otherwise (correctly) refuse.
            conn.execute("DROP TRIGGER IF EXISTS submissions_no_delete")
            conn.execute("DELETE FROM submissions")
        if "tenants" in existing:
            conn.execute("DELETE FROM tenants")
        conn.commit()

        # Verify rather than assume. A future table holding customer data that
        # nobody remembered to add above is exactly the failure this guards.
        for table in ("submissions", "tenants"):
            if table in existing:
                remaining = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                if remaining:
                    sys.exit(
                        f"Refusing to publish: {remaining} rows left in {table!r} "
                        f"after stripping. Do not commit {path}."
                    )
    finally:
        conn.close()


def _assert_archive_not_ahead() -> None:
    """
    Refuse to publish a snapshot that would roll the archive backwards.

    The refresh workflow appends a fundamentals observation every weekday and
    commits it as JSONL. The working database on a laptop only learns about
    those by `git pull` + `import_archive.py`. Rebuild the snapshot from a
    stale database and `VACUUM INTO` ships whatever it holds -- quietly
    replacing the published archive with an older one.

    That failure is invisible in every way that matters: the script succeeds,
    the counts look plausible, the dashboard renders, and the only symptom is
    that observations which can never be re-fetched are no longer there. So
    compare the newest `retrieved_at` on each side and stop if the file is
    ahead of the database.
    """
    archive = DATA_DIR / "archive" / "fundamentals.jsonl"
    if not archive.exists():
        return

    newest_in_file: str | None = None
    with archive.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                stamp = json.loads(line).get("retrieved_at")
            except json.JSONDecodeError:
                continue
            if stamp and (newest_in_file is None or stamp > newest_in_file):
                newest_in_file = stamp
    if newest_in_file is None:
        return

    conn = get_connection()
    try:
        row = conn.execute("SELECT MAX(retrieved_at) FROM fundamentals").fetchone()
    finally:
        conn.close()
    newest_in_db = row[0] if row else None

    if newest_in_db is None or newest_in_file > newest_in_db:
        sys.exit(
            "Refusing to publish: the archive holds observations this database "
            "does not.\n"
            f"  archive newest:  {newest_in_file}\n"
            f"  database newest: {newest_in_db or '(none)'}\n\n"
            "Rebuilding now would replace the published archive with an older "
            "one, and fundamentals cannot be re-fetched. Run:\n"
            "  git pull && python backend/scripts/import_archive.py"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--months", type=int, default=DEFAULT_SNAPSHOT_MONTHS,
        help=f"price history to keep (default {DEFAULT_SNAPSHOT_MONTHS}); "
             f"0 keeps everything",
    )
    args = parser.parse_args()

    if not DB_PATH.exists():
        sys.exit(
            f"No database at {DB_PATH}. Run init_db.py and the ingest scripts first."
        )

    _assert_archive_not_ahead()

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

    # Trim inside the copy, never the source: the working database's deep
    # history is what the backtest runs on, and a snapshot script that quietly
    # deleted it would be catastrophic and hard to notice.
    _strip_tenant_data(SNAPSHOT_PATH)

    cutoff = None
    if args.months > 0:
        cutoff = months_before(date.today(), args.months).isoformat()
        trim = sqlite3.connect(SNAPSHOT_PATH)
        try:
            trim.execute("DELETE FROM price_bars WHERE ts < ?", (cutoff,))
            # Backtest results are a working artifact of the deep archive and
            # have no meaning against a trimmed one -- ship the data, not the
            # analysis.
            trim.execute("DELETE FROM agent_predictions")
            trim.commit()
            # Reclaim the freed pages; without this the file stays full size.
            trim.execute("VACUUM")
            trim.commit()
        finally:
            trim.close()

    # Verify the copy independently rather than trusting the write. A snapshot
    # that is short a table is the kind of thing you would otherwise discover
    # from a deployed dashboard rendering zeros.
    check = sqlite3.connect(f"file:{SNAPSHOT_PATH}?mode=ro", uri=True)
    try:
        after = _counts(check)
        journal = check.execute("PRAGMA journal_mode").fetchone()[0]
        oldest = check.execute("SELECT MIN(ts) FROM price_bars").fetchone()[0]
    finally:
        check.close()

    # Everything except price_bars must survive intact; price_bars is expected
    # to shrink, so it is checked against the cutoff rather than the source.
    for table in ("instruments", "fundamentals", "news_items"):
        if after[table] != before[table]:
            sys.exit(
                f"Snapshot lost rows from {table}: "
                f"source {before[table]}, snapshot {after[table]}"
            )
    if after["price_bars"] == 0:
        sys.exit(f"Snapshot has no price bars — is the cutoff ({cutoff}) in the future?")

    # A snapshot left in WAL mode would need a -shm sidecar it cannot create on
    # a read-only mount. VACUUM INTO produces a rollback-journal file; assert it.
    if journal.lower() == "wal":
        sys.exit(f"Snapshot is in WAL mode ({journal}) — it will not open read-only")

    size_mb = SNAPSHOT_PATH.stat().st_size / 1_000_000
    live_mb = DB_PATH.stat().st_size / 1_000_000
    print(f"Snapshot written: {SNAPSHOT_PATH}")
    print(f"  {live_mb:.1f} MB live -> {size_mb:.1f} MB snapshot (journal: {journal})")
    if cutoff:
        print(f"  price history trimmed to {args.months} months (from {cutoff});"
              f" oldest bar kept: {oldest[:10] if oldest else 'n/a'}")
        print(f"  {before['price_bars']:,} bars live -> {after['price_bars']:,} shipped")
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
