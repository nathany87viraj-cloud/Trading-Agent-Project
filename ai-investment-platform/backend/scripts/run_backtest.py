"""
Score the price-only agents against 23 months of history.

Prints a per-lens leaderboard alongside the two baselines that make it
readable. Without them the numbers are unfalsifiable: a 58% hit rate sounds
good until you notice the market rose in 55% of the windows being scored.

Usage (from the repo root, with the venv active):
    python backend/scripts/run_backtest.py
    python backend/scripts/run_backtest.py --stride 10
"""
from __future__ import annotations

import argparse

from invest_platform.infrastructure.db.session import get_connection
from invest_platform.services import backtest_service as bt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stride", type=int, default=5,
        help="sessions between as-of dates (default 5 = weekly). Larger strides "
             "reduce the overlap between forward windows.",
    )
    parser.add_argument("--run-id", default=None, help="reuse/overwrite a run id")
    args = parser.parse_args()

    conn = get_connection()
    try:
        agents = bt.backtestable_agents()
        print(f"Backtesting {len(agents)} price-only agents: "
              f"{', '.join(a.key for a in agents)}")
        print("The other 10 read fundamentals, which the archive holds only as a")
        print("current snapshot — scoring them against history would be look-ahead.\n")

        result = bt.run_backtest(conn, stride_sessions=args.stride, run_id=args.run_id)
        print(f"run {result['run_id']} · {result['instruments']} instruments · "
              f"stride {result['stride_sessions']} sessions")
        print(f"  {result['predictions_written']:,} predictions written")
        print(f"  {result['resolved']:,} resolved · {result['pending']:,} pending "
              f"(horizon runs past the archive) · {result['not_applicable']:,} not scored "
              f"(no directional view, or move inside the noise band) · "
              f"{result['abstained']:,} abstained\n")

        # Baselines first: a leaderboard without them invites reading any
        # hit rate above 50% as skill.
        row = conn.execute(
            """
            SELECT COUNT(*), AVG(forward_return_pct > 0) * 1.0
            FROM agent_predictions WHERE run_id = ? AND score_status = 'AVAILABLE'
            """,
            (result["run_id"],),
        ).fetchone()
        base_long = row[1] or 0.0
        print(f"BASELINES over the same {row[0]:,} resolved windows")
        print(f"  always long : {base_long:.1%} hit")
        print(f"  always short: {1 - base_long:.1%} hit\n")

        board = bt.leaderboard(conn, result["run_id"])
        print(f"{'agent':24s} {'n':>5s} {'hit':>7s} {'vs base':>8s} "
              f"{'conv':>6s} {'skill':>8s} {'calibrated':>11s}")
        print("-" * 76)
        for r in board:
            rows = conn.execute(
                """
                SELECT directional_hit, conviction FROM agent_predictions
                WHERE run_id = ? AND score_status = 'AVAILABLE' AND agent_key = ?
                """,
                (result["run_id"], r["agent_key"]),
            ).fetchall()
            hit = r["hit_rate"]
            # What the agent would score if it stated its true hit rate as
            # conviction. The gap between this and `skill` is pure
            # miscalibration rather than a failure of the lens itself.
            calibrated = 1.0 - 4.0 * (
                sum((hit - h) ** 2 for h, _ in rows) / len(rows)
            )
            side_base = base_long if r["longs"] > r["shorts"] else 1 - base_long
            print(f"{r['agent_key']:24s} {r['resolved']:5d} {hit:6.1%} "
                  f"{hit - side_base:+7.1%} {r['avg_conviction']:6.2f} "
                  f"{r['skill']:+8.3f} {calibrated:+11.3f}")

        print()
        print("skill      : 1 − 4×Brier. 0.00 = coin flip, negative = worse than silence.")
        print("calibrated : the same outcomes scored as if conviction equalled the")
        print("             agent's own hit rate. Distance from `skill` is miscalibration:")
        print("             conviction is signal STRENGTH, and Brier reads it as a")
        print("             PROBABILITY of being right. They are not the same quantity.")
        # Derived from the run, not hardcoded: this caveat was written when the
        # archive held 23 months and silently kept claiming so after the archive
        # grew to five decades. A caveat that contradicts its own output is
        # worse than none.
        span = conn.execute(
            "SELECT MIN(as_of), MAX(as_of) FROM agent_predictions WHERE run_id = ?",
            (result["run_id"],),
        ).fetchone()
        print()
        print(f"Span: {span[0][:10]} to {span[1][:10]}.")
        print("Read with care: forward windows from adjacent as-of dates overlap heavily,")
        print("so the sample counts measure coverage, not independent observations —")
        print("the effective sample is far smaller than n suggests.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
