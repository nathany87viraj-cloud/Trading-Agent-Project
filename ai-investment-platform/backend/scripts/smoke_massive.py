"""
Check the Massive adapter against the live API.

The unit tests drive the adapter with a fake HTTP layer, which proves we
handle the *documented* response shape correctly. It cannot prove the
documentation is accurate, that your key covers the endpoint, or that a
minute bar arrives where a minute bar was requested. That is this script's
job, and it is the only thing here that needs network and credentials.

Usage:
    export MASSIVE_API_KEY=...          # free key from https://massive.com
    python backend/scripts/smoke_massive.py
    python backend/scripts/smoke_massive.py --symbol MSFT --interval 15m --days 10

Free-tier notes: 5 calls/minute, and the plan is documented as end-of-day, so
recent intraday bars may be absent until the session settles. A day or two of
lag is the plan working as sold, not a bug in this adapter.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from datetime import datetime

from invest_platform.config.env_file import load_env_file
from invest_platform.infrastructure.market_data import massive_adapter as ma


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="AAPL")
    parser.add_argument("--interval", default="5m",
                        help="1m | 5m | 15m | 30m | 1h | 1d")
    parser.add_argument("--days", type=int, default=5)
    args = parser.parse_args()

    # Read .env before touching the adapter, so a key in the file works
    # exactly like one exported in the shell.
    load_env_file()

    try:
        ma.api_key()
    except ma.MassiveError as exc:
        sys.exit(str(exc))

    print(f"Fetching {args.symbol} {args.interval} bars for the last {args.days} days…")
    try:
        bars = ma.fetch_intraday_bars(
            args.symbol, interval=args.interval, days=args.days)
    except ma.MassiveError as exc:
        sys.exit(f"FAILED: {exc}")

    if not bars:
        sys.exit(
            "No bars returned. On the free tier this usually means the window is\n"
            "too recent (the plan is end-of-day) — try --days 10. If a wider\n"
            "window is also empty, the plan may not cover this interval."
        )

    first, last = bars[0], bars[-1]
    print(f"\n  {len(bars):,} bars")
    print(f"  first  {first['ts']}  O {first['open']:.2f}  C {first['close']:.2f}")
    print(f"  last   {last['ts']}  O {last['open']:.2f}  C {last['close']:.2f}")

    # The checks worth making are the ones a healthy response can still fail.
    problems = []

    stamps = [b["ts"] for b in bars]
    if stamps != sorted(stamps):
        problems.append("bars are not chronological")
    if len(set(stamps)) != len(stamps):
        dupes = [s for s, n in Counter(stamps).items() if n > 1]
        problems.append(f"{len(dupes)} duplicate timestamps (PK collision on ingest)")

    # Does the spacing match what was asked for? A provider silently serving
    # daily bars for a minute request would otherwise pass every other check.
    if len(bars) > 2 and args.interval.endswith("m"):
        want_min = int(args.interval[:-1])
        deltas = [
            (datetime.fromisoformat(b["ts"]) - datetime.fromisoformat(a["ts"])).total_seconds() / 60
            for a, b in zip(bars, bars[1:])
        ]
        # The modal gap, ignoring the overnight jump between sessions.
        modal = Counter(round(d) for d in deltas).most_common(1)[0][0]
        print(f"  modal gap between bars: {modal} min (requested {want_min})")
        if modal != want_min:
            problems.append(f"expected {want_min}-minute spacing, saw {modal}")

    bad = [b for b in bars if not (b["low"] <= b["open"] <= b["high"]
                                   and b["low"] <= b["close"] <= b["high"])]
    if bad:
        problems.append(f"{len(bad)} bars where open/close fall outside low..high")

    if any(b["ts"][-6:] not in ("+00:00",) for b in bars):
        problems.append("timestamps are not UTC-offset as the schema expects")

    print()
    if problems:
        for p in problems:
            print(f"  PROBLEM: {p}")
        sys.exit(1)
    print("  All checks passed — shape matches what the adapter assumes.")


if __name__ == "__main__":
    main()
