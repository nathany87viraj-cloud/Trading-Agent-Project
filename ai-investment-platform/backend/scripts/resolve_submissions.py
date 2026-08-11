"""
Score every submission whose horizon has elapsed.

Where this belongs, and why it is NOT in the GitHub Action
──────────────────────────────────────────────────────────
The refresh workflow operates on committed, public data: it checks out the
repo, ingests prices and fundamentals, and commits the result. That model
works because the data is public and belongs in git.

Submissions are the opposite. They are a customer's private record, they live
in a database that is gitignored, and `snapshot_for_deploy.py` deliberately
strips them from the published copy. A CI runner therefore has no submissions
to resolve, and never will -- adding a resolve step to that workflow would be
a green checkmark running against an empty table.

So resolution belongs wherever the submissions database lives: the same host
that serves the API. On a real deployment this is a cron entry beside the
price ingest. Today, on a laptop, it is this script.

Ordering matters more than scheduling
─────────────────────────────────────
Resolution needs prices that did not exist when the call was made. Run it
AFTER prices refresh, not before, or the same rows stay pending for another
day. That is the only real constraint -- the operation is idempotent, so
running it twice, or hourly, or after a week away, all converge on the same
answer.

Usage (from the repo root, with the venv active):
    python backend/scripts/resolve_submissions.py
    python backend/scripts/resolve_submissions.py --tenant ten-3d8efae9ab24
"""
from __future__ import annotations

import argparse
import sys

from invest_platform.infrastructure.db.session import get_connection
from invest_platform.services import submission_service as svc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tenant", default=None,
        help="Resolve one tenant only. Omit to resolve every tenant, which is "
             "how the scheduled run should invoke it.",
    )
    args = parser.parse_args()

    conn = get_connection()
    try:
        tenant = None
        if args.tenant:
            row = conn.execute(
                "SELECT id, name FROM tenants WHERE id = ?", (args.tenant,)
            ).fetchone()
            if row is None:
                sys.exit(f"No tenant {args.tenant!r}")
            tenant = svc.Tenant(id=row["id"], name=row["name"])

        stats = svc.resolve_matured(conn, tenant)
    finally:
        conn.close()

    scope = tenant.name if tenant else "all tenants"
    print(
        f"Resolved against prices for {scope}:\n"
        f"  examined        {stats['examined']:>5}\n"
        f"  newly scored    {stats['resolved']:>5}\n"
        f"  still pending   {stats['still_pending']:>5}  (horizon not yet elapsed)\n"
        f"  not scoreable   {stats['not_applicable']:>5}  (move inside the noise band)"
    )


if __name__ == "__main__":
    main()
