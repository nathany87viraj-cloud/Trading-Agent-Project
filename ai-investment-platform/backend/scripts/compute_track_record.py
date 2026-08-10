"""
Compute and cache the council's track record.

Runs the council backtest and stores one row the dashboard reads instantly.
Re-run whenever the archive grows or the agents change -- the number is a
property of both, and a stale one is worse than none because it looks current.

Usage:
    python backend/scripts/compute_track_record.py
"""
from __future__ import annotations

from datetime import datetime, timezone

from invest_platform.agents.deterministic import build_all
from invest_platform.infrastructure.db.session import get_connection
from invest_platform.services.backtest_service import run_council_backtest


def main() -> None:
    conn = get_connection()
    try:
        # min_voters=2 because only 4 of 14 agents are backtestable; the
        # 3-voter default is designed for the full roster and is unreachable
        # for a 4-agent pool (it yields zero verdicts).
        result = run_council_backtest(conn, stride_sessions=10, min_voters=2)
        span = conn.execute("SELECT MIN(ts), MAX(ts) FROM price_bars").fetchone()

        conn.execute(
            """
            INSERT OR REPLACE INTO council_track_record
                (id, computed_at, verdicts_resolved, accuracy, baseline_accuracy,
                 stated_confidence, avg_return_pct, agents_tested, agents_total,
                 span_start, span_end)
            VALUES (1,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                result["verdicts_resolved"], result["accuracy"],
                result["baseline_accuracy"], result["stated_confidence"],
                result["avg_return_pct"], len(result["agents"]), len(build_all()),
                span[0][:10] if span[0] else None, span[1][:10] if span[1] else None,
            ),
        )
        conn.commit()

        print(f"verdicts   : {result['verdicts_resolved']:,}")
        print(f"accurate   : {result['accuracy']:.1%}")
        print(f"confident  : {result['stated_confidence']:.1%}")
        print(f"buy & hold : {result['baseline_accuracy']:.1%}")
        print(f"agents     : {len(result['agents'])} of {len(build_all())} testable")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
