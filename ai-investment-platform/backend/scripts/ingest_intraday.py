"""
Ingest intraday bars from Massive for the Phase 0 universe.

The data the intraday council needs to be testable. Yahoo caps 5-minute
history at roughly a month -- about 1,600 bars a name, which is too few to
conclude anything -- so this pulls from Massive, whose free tier reaches back
two years.

Not committed, and not in the GitHub Action
───────────────────────────────────────────
Unlike the fundamentals archive, intraday bars are **reproducible**: Massive
will hand them back on request, so losing them costs an API call rather than
history that no longer exists anywhere. They are also bulky -- two years of
5-minute bars across twenty names is roughly 780,000 rows -- which is exactly
what should not go into a git-committed snapshot.

So this runs locally, on the machine that holds the working database, for the
same reason `resolve_submissions.py` does. The refresh workflow exists to
protect what cannot be re-fetched; this can.

Rate limits
───────────
The free tier allows 5 calls a minute, so twenty symbols takes about four
minutes. The adapter backs off when the server says 429 rather than sleeping
on a fixed schedule, so a paid key runs at full speed with no change here.

Usage:
    python backend/scripts/ingest_intraday.py                  # last 7 days
    python backend/scripts/ingest_intraday.py --days 730       # full backfill
    python backend/scripts/ingest_intraday.py --interval 15m --days 90
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone

from invest_platform.config.env_file import load_env_file
from invest_platform.config.universe import PHASE0_UNIVERSE
from invest_platform.infrastructure.db import bar_repository
from invest_platform.infrastructure.db.session import get_connection
from invest_platform.infrastructure.market_data import massive_adapter as ma
from invest_platform.utils.sessions import is_regular_session

SOURCE = "massive"

# A week by default. Enough to cover a long weekend, a failed run, and a few
# days away, while staying inside a handful of API calls. The full backfill is
# an explicit --days, because pulling two years is a four-minute operation
# nobody should trigger by accident.
DEFAULT_DAYS = 7


def _instrument_id(conn, symbol: str, exchange: str) -> str | None:
    """
    Look up an existing instrument; do not create one.

    Same rule as the fundamentals ingest: intraday bars for an instrument with
    no daily history would be an orphan the council cannot reason about, since
    every longer-horizon feature reads the daily series. Run ingest_prices.py
    first.
    """
    row = conn.execute(
        "SELECT id FROM instruments WHERE symbol = ? AND exchange = ?",
        (symbol, exchange),
    ).fetchone()
    return row["id"] if row else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS,
                        help=f"calendar days to pull (default {DEFAULT_DAYS})")
    parser.add_argument("--interval", default="5m",
                        help="1m | 5m | 15m | 30m | 1h (default 5m)")
    parser.add_argument("--symbols", default=None,
                        help="comma-separated subset, e.g. AAPL,MSFT")
    parser.add_argument(
        "--regular-hours-only", action="store_true",
        help=(
            "discard pre- and after-hours bars at ingest. Off by default: "
            "extended-hours prints are genuinely informative for overnight "
            "gaps, and dropping them here is irreversible while filtering "
            "them at feature time is not."
        ),
    )
    args = parser.parse_args()

    load_env_file()
    try:
        ma.api_key()
    except ma.MassiveError as exc:
        sys.exit(str(exc))

    if args.interval not in bar_repository.VALID_INTERVALS or args.interval == "1d":
        sys.exit(
            f"--interval must be an intraday interval "
            f"({', '.join(sorted(bar_repository.VALID_INTERVALS - {'1d'}))}); "
            f"daily bars come from ingest_prices.py"
        )

    wanted = None
    if args.symbols:
        wanted = {s.strip().upper() for s in args.symbols.split(",") if s.strip()}

    conn = get_connection()
    totals = {"bars": 0, "symbols": 0, "skipped": 0, "empty": 0,
              "regular": 0, "extended": 0}
    started = datetime.now(timezone.utc)

    try:
        for symbol, exchange, _sector in PHASE0_UNIVERSE:
            if wanted and symbol not in wanted:
                continue

            instrument_id = _instrument_id(conn, symbol, exchange)
            if instrument_id is None:
                print(f"{symbol:6s} ... no instrument row; run ingest_prices.py first")
                totals["skipped"] += 1
                continue

            print(f"{symbol:6s} ...", end=" ", flush=True)
            try:
                bars = ma.fetch_intraday_bars(
                    symbol, interval=args.interval, days=args.days)
            except ma.MassiveError as exc:
                # One symbol's failure should not discard the work already
                # committed for the others -- especially at four minutes a run.
                print(f"FAILED: {exc}")
                totals["skipped"] += 1
                continue

            if not bars:
                print("no bars in window")
                totals["empty"] += 1
                continue

            # Most of what arrives is extended-hours -- typically ~59% of
            # bars at a median volume 86x thinner than the regular session.
            # Counted every run so the ratio stays visible rather than being
            # something you discover from a strange-looking VWAP.
            regular = sum(1 for b in bars if is_regular_session(b["ts"]))
            totals["regular"] += regular
            totals["extended"] += len(bars) - regular
            if args.regular_hours_only:
                bars = [b for b in bars if is_regular_session(b["ts"])]
                if not bars:
                    print("no regular-hours bars in window")
                    totals["empty"] += 1
                    continue

            n = bar_repository.upsert_bars(
                conn, instrument_id, bars,
                interval=args.interval, source=SOURCE,
            )
            conn.commit()
            totals["bars"] += n
            totals["symbols"] += 1
            print(f"{n:>6,} bars  {bars[0]['ts'][:16]} -> {bars[-1]['ts'][:16]}")

        elapsed = (datetime.now(timezone.utc) - started).total_seconds()
        print(
            f"\n{totals['bars']:,} bars across {totals['symbols']} symbols "
            f"in {elapsed:.0f}s"
            + (f", {totals['skipped']} skipped" if totals["skipped"] else "")
            + (f", {totals['empty']} empty" if totals["empty"] else "")
        )

        seen = totals["regular"] + totals["extended"]
        if seen:
            pct = totals["extended"] / seen * 100
            print(
                f"  {totals['regular']:,} regular-hours, "
                f"{totals['extended']:,} extended-hours ({pct:.0f}% of what the "
                f"provider returned)"
            )
            if not args.regular_hours_only:
                print(
                    "  Extended-hours bars are stored. Filter them with "
                    "utils.sessions.is_regular_session before computing any\n"
                    "  intraday feature — they are far thinner and will "
                    "dominate a naive VWAP."
                )

        rows = bar_repository.coverage(conn, args.interval)
        if rows:
            total_sessions = max(r["sessions"] for r in rows)
            print(
                f"\n{args.interval} coverage now: {sum(r['bars'] for r in rows):,} bars, "
                f"{len(rows)} symbols, up to {total_sessions} sessions each"
            )
    finally:
        conn.close()


if __name__ == "__main__":
    main()
