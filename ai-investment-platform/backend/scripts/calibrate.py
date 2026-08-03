"""
Fit and report conviction calibration from a backtest run.

Answers two questions, in order of importance:

  1. Does conviction carry information at all? If a 0.9 call from an agent does
     not land more often than its 0.3 call, conviction is noise and should be a
     flat constant -- varying it is adding randomness to position sizing.
  2. If it does, what is the map from stated conviction to actual probability?

Usage (from the repo root, with the venv active):
    python backend/scripts/calibrate.py                    # latest run
    python backend/scripts/calibrate.py --run-id full-history
"""
from __future__ import annotations

import argparse

from invest_platform.domain.scoring import calibration as cal
from invest_platform.infrastructure.db.session import get_connection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None, help="defaults to the most recent run")
    parser.add_argument("--bins", type=int, default=5)
    args = parser.parse_args()

    conn = get_connection()
    try:
        run_id = args.run_id or conn.execute(
            "SELECT run_id FROM agent_predictions ORDER BY rowid DESC LIMIT 1"
        ).fetchone()[0]

        span = conn.execute(
            "SELECT MIN(as_of), MAX(as_of) FROM agent_predictions WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        print(f"run {run_id} · {span[0][:10]} to {span[1][:10]}\n")

        agents = [
            r[0] for r in conn.execute(
                """
                SELECT DISTINCT agent_key FROM agent_predictions
                WHERE run_id = ? AND score_status = 'AVAILABLE' ORDER BY agent_key
                """,
                (run_id,),
            )
        ]

        summary = []
        for key in agents:
            rows = conn.execute(
                """
                SELECT conviction, directional_hit FROM agent_predictions
                WHERE run_id = ? AND agent_key = ? AND score_status = 'AVAILABLE'
                """,
                (run_id, key),
            ).fetchall()
            curve = cal.fit(key, [(r[0], bool(r[1])) for r in rows], n_bins=args.bins)
            if curve is None:
                print(f"{key}: no resolved calls\n")
                continue

            print(f"{key}  ({curve.samples:,} resolved, base rate {curve.base_rate:.1%})")
            print(f"  {'conviction':>12s} {'n':>7s} {'stated':>8s} {'actual':>8s} {'gap':>8s}")
            for b in curve.bins:
                print(f"  {b.lo:.2f}–{b.hi:.2f}   {b.samples:7,} "
                      f"{b.mean_conviction:8.1%} {b.hit_rate:8.1%} {b.gap:+8.1%}")

            mono = curve.monotonicity
            print(f"  spread {curve.spread:+.1%} · monotonicity "
                  f"{'n/a' if mono is None else f'{mono:.0%}'} · "
                  f"overconfidence {curve.mean_overconfidence:+.1%}")
            print(f"  -> conviction is "
                  f"{'INFORMATIVE' if curve.is_informative else 'NOT informative'}"
                  f"{'' if curve.is_informative else ' — replace it with a flat constant'}")

            raw = sum(cal.brier(r[0], bool(r[1])) for r in rows) / len(rows)
            fitted = sum(
                cal.brier(curve.apply(r[0]), bool(r[1])) for r in rows
            ) / len(rows)
            print(f"  skill: {cal.skill(raw):+.3f} raw -> {cal.skill(fitted):+.3f} calibrated\n")
            summary.append((key, cal.skill(raw), cal.skill(fitted), curve))

        if summary:
            print("=" * 66)
            print(f"{'agent':24s} {'raw':>8s} {'calibrated':>11s} {'conviction useful?':>20s}")
            for key, raw_s, cal_s, curve in sorted(summary, key=lambda x: -x[2]):
                print(f"{key:24s} {raw_s:+8.3f} {cal_s:+11.3f} "
                      f"{'yes' if curve.is_informative else 'no':>20s}")
            print()
            print("Calibration cannot create skill — it only stops the score being")
            print("dominated by miscalibrated confidence. A lens with no edge still")
            print("lands near 0.000 once calibrated; that is the honest reading, not")
            print("a failure of the fit.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
