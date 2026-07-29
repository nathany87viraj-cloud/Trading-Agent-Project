"""
Read-only queries against the price database.

Why these live in `infrastructure/` and not in `api/`: ARCHITECTURE.md's one
non-negotiable rule is that anything touching the outside world stays out of
`domain/`, and the corollary is that the API layer stays a thin translator --
HTTP in, JSON out -- with no SQL of its own. Put the SQL here and the same
functions serve the dashboard today, a `CycleOrchestrator` later, and a
Postgres-backed rewrite without any caller changing.

Everything here is deliberately read-only. Ingestion writes (scripts/), the
dashboard reads (api/), and keeping those in separate modules means a bug in
a chart query can never corrupt the database.
"""
from __future__ import annotations

import sqlite3
from datetime import date, timedelta
from typing import Any, TypedDict


class SymbolSummary(TypedDict):
    symbol: str
    exchange: str
    sector: str
    bars: int
    first_ts: str
    last_ts: str
    first_close: float
    last_close: float
    pct_change: float
    last_volume: int | None


def _window_start(months: int) -> str:
    """
    ISO date `months` whole months before today, for use in a `ts >= ?`
    comparison against the TEXT timestamps in price_bars.

    String comparison is exact here because every ts is stored as a
    normalized ISO-8601 UTC string (see yfinance_adapter), so lexical order
    and chronological order are the same thing.
    """
    today = date.today()
    total = (today.year * 12 + today.month - 1) - months
    year, month = divmod(total, 12)
    month += 1
    next_month_first = date(year + month // 12, month % 12 + 1, 1)
    last_day = (next_month_first - timedelta(days=1)).day
    return date(year, month, min(today.day, last_day)).isoformat()


def list_symbols(conn: sqlite3.Connection, months: int = 23) -> list[SymbolSummary]:
    """
    One row per instrument: sector, bar count, date range, and the return
    across the window.

    The first/last close come from correlated subqueries rather than
    MIN/MAX aggregates because SQLite's MIN(close) would give the *lowest*
    close, not the *earliest* one -- a subtle wrong-answer bug rather than
    an error, which is exactly the kind worth writing out explicitly.
    """
    start = _window_start(months)
    rows = conn.execute(
        """
        SELECT
            i.symbol,
            i.exchange,
            i.sector,
            COUNT(p.ts)  AS bars,
            MIN(p.ts)    AS first_ts,
            MAX(p.ts)    AS last_ts,
            (SELECT close  FROM price_bars b
              WHERE b.instrument_id = i.id AND b.interval = '1d' AND b.ts >= ?
              ORDER BY b.ts ASC  LIMIT 1) AS first_close,
            (SELECT close  FROM price_bars b
              WHERE b.instrument_id = i.id AND b.interval = '1d' AND b.ts >= ?
              ORDER BY b.ts DESC LIMIT 1) AS last_close,
            (SELECT volume FROM price_bars b
              WHERE b.instrument_id = i.id AND b.interval = '1d' AND b.ts >= ?
              ORDER BY b.ts DESC LIMIT 1) AS last_volume
        FROM instruments i
        JOIN price_bars p
          ON p.instrument_id = i.id AND p.interval = '1d' AND p.ts >= ?
        GROUP BY i.id
        ORDER BY i.symbol
        """,
        (start, start, start, start),
    ).fetchall()

    out: list[SymbolSummary] = []
    for r in rows:
        first_close = r["first_close"]
        last_close = r["last_close"]
        # Guard the division rather than assuming: a brand-new instrument
        # with a single bar, or a bad upstream row, would otherwise 500 the
        # whole dashboard over one symbol.
        pct = ((last_close / first_close) - 1.0) * 100.0 if first_close else 0.0
        out.append(
            SymbolSummary(
                symbol=r["symbol"],
                exchange=r["exchange"],
                sector=r["sector"] or "Unclassified",
                bars=r["bars"],
                first_ts=r["first_ts"][:10],
                last_ts=r["last_ts"][:10],
                first_close=round(first_close, 4) if first_close else 0.0,
                last_close=round(last_close, 4) if last_close else 0.0,
                pct_change=round(pct, 2),
                last_volume=r["last_volume"],
            )
        )
    return out


def get_bars(conn: sqlite3.Connection, symbol: str, months: int = 23) -> list[dict[str, Any]]:
    """Daily bars for one symbol inside the window, oldest first."""
    rows = conn.execute(
        """
        SELECT p.ts, p.open, p.high, p.low, p.close, p.adj_close, p.volume
        FROM price_bars p
        JOIN instruments i ON i.id = p.instrument_id
        WHERE i.symbol = ? AND p.interval = '1d' AND p.ts >= ?
        ORDER BY p.ts ASC
        """,
        (symbol, _window_start(months)),
    ).fetchall()
    return [
        {
            "date": r["ts"][:10],
            "open": r["open"],
            "high": r["high"],
            "low": r["low"],
            "close": r["close"],
            "volume": r["volume"],
        }
        for r in rows
    ]


def coverage(conn: sqlite3.Connection, months: int = 23) -> dict[str, Any]:
    """Headline counts for the stat tiles."""
    start = _window_start(months)
    row = conn.execute(
        """
        SELECT COUNT(*) AS bars,
               COUNT(DISTINCT instrument_id) AS instruments,
               MIN(ts) AS first_ts,
               MAX(ts) AS last_ts
        FROM price_bars
        WHERE interval = '1d' AND ts >= ?
        """,
        (start,),
    ).fetchone()
    return {
        "bars": row["bars"],
        "instruments": row["instruments"],
        "first_date": row["first_ts"][:10] if row["first_ts"] else None,
        "last_date": row["last_ts"][:10] if row["last_ts"] else None,
        "window_months": months,
        "window_start": start,
    }
