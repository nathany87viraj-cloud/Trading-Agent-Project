"""
Writing price bars, for any interval, from any provider.

Extracted from `scripts/ingest_prices.py`, which had the same INSERT with
'1d' hardcoded into the VALUES clause. A second copy for intraday would have
been a near-identical forty lines whose only difference was two literals --
and the kind of duplication where the conflict clause gets fixed in one place
and not the other.

`source` is stored per row rather than assumed, and that matters more here
than it looks. The two providers disagree about what `close` means: the
Massive adapter requests split-adjusted bars, so its `close` is adjusted,
while the yfinance adapter reports a raw close with `adj_close` beside it.
A row that cannot say where it came from cannot be interpreted, and the two
now sit in the same table.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Any, Iterable

# Intervals the schema's primary key treats as distinct series. Checked on
# write because a typo like '5min' would not error -- it would silently open
# a third series that every query then misses.
VALID_INTERVALS = frozenset({"1m", "5m", "15m", "30m", "1h", "1d"})


def upsert_bars(
    conn: sqlite3.Connection,
    instrument_id: str,
    bars: Iterable[dict[str, Any]],
    *,
    interval: str,
    source: str,
) -> int:
    """
    Insert or refresh bars for one instrument and interval.

    Upsert rather than insert: a settled bar is a fact, so re-fetching a
    window already held rewrites it with the same values instead of failing
    on the primary key. That is what lets an ingest be re-run over an
    overlapping range without any bookkeeping about where it left off.

    `ingested_at` is refreshed on conflict while the bar's own `ts` is not --
    when we learned something and when it happened are different facts, and
    conflating them is the mistake the whole point-in-time discipline exists
    to avoid.
    """
    if interval not in VALID_INTERVALS:
        raise ValueError(
            f"interval must be one of {', '.join(sorted(VALID_INTERVALS))} — got {interval!r}"
        )

    rows = [
        (
            instrument_id, bar["ts"], interval,
            bar["open"], bar["high"], bar["low"], bar["close"],
            bar.get("adj_close"), bar.get("volume"), source,
            datetime.now(timezone.utc).isoformat(),
        )
        for bar in bars
    ]
    if not rows:
        return 0

    conn.executemany(
        """
        INSERT INTO price_bars
            (instrument_id, ts, interval, open, high, low, close,
             adj_close, volume, source, ingested_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (instrument_id, interval, ts) DO UPDATE SET
            open        = excluded.open,
            high        = excluded.high,
            low         = excluded.low,
            close       = excluded.close,
            adj_close   = excluded.adj_close,
            volume      = excluded.volume,
            source      = excluded.source,
            ingested_at = excluded.ingested_at
        """,
        rows,
    )
    return len(rows)


def coverage(conn: sqlite3.Connection, interval: str) -> list[dict[str, Any]]:
    """Per-symbol bar count and span for one interval — what an ingest reports."""
    return [
        {k: row[k] for k in row.keys()}
        for row in conn.execute(
            """
            SELECT i.symbol, COUNT(*) AS bars,
                   MIN(p.ts) AS first_ts, MAX(p.ts) AS last_ts,
                   COUNT(DISTINCT substr(p.ts, 1, 10)) AS sessions
            FROM price_bars p
            JOIN instruments i ON i.id = p.instrument_id
            WHERE p.interval = ?
            GROUP BY i.symbol
            ORDER BY i.symbol
            """,
            (interval,),
        )
    ]
