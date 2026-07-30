"""
Assembles the point-in-time MarketContext each agent reads.

ARCHITECTURE.md section 5.1 makes `as_of` a mandatory parameter of context
assembly, and section 1.4 explains why: every fact has an event time and a
knowledge time, and gating on the wrong one lets the future leak into a
decision. This module is where that filtering actually happens. `MarketContext`
re-checks the result in its `__post_init__` -- that guard is the second line of
defence, and this is the line it's defending.

The three gates, and why they differ
────────────────────────────────────
    price_bars    ts <= as_of            a bar's event time and knowledge
                                         time are the same; bars aren't restated
    fundamentals  retrieved_at <= as_of  NOT period_end -- see the fundamentals
                                         block in schema.sql. yfinance carries
                                         no reporting date, so the moment we
                                         fetched it is the only honest bound
    news          published_at <= as_of  AND retrieved_at <= as_of. Published
                                         alone would imply archive coverage we
                                         did not have

One context per instrument per cycle, shared by all 20 agents -- that sharing
is what makes cross-agent comparison meaningful, since every agent provably saw
the same facts at the same moment.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from decimal import Decimal

from invest_platform.agents import features as F
from invest_platform.domain.models.market_context import (
    MarketContext,
    NewsSummary,
    PriceBar,
)

# Metrics the deterministic roster reads. Restricted rather than "everything in
# the table" so an agent can't quietly start arguing from a metric nobody
# reviewed the units of (see the units block in agents/deterministic.py).
_AGENT_METRICS = (
    "trailing_pe",
    "forward_pe",
    "price_to_book",
    "debt_to_equity",
    "roe",
    "profit_margin",
    "revenue_growth",
    "dividend_yield",
    "payout_ratio",
    "beta",
    "market_cap",
)


def _parse_ts(raw: str) -> datetime:
    """
    Parse a stored ISO-8601 timestamp, forcing UTC.

    Everything the ingestion path writes is already UTC-normalized (see
    yfinance_adapter), but a naive datetime reaching MarketContext would raise
    on the tz-aware check, so this is explicit rather than trusting the write
    path to have been perfect for every row ever inserted.
    """
    parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def load_price_bars(
    conn: sqlite3.Connection, instrument_id: str, as_of: datetime, *, limit: int = 400
) -> tuple[PriceBar, ...]:
    """
    The most recent `limit` daily bars at or before `as_of`, oldest first.

    400 is the default because the widest feature window is the 200-day moving
    average and the trend spread needs that average to be meaningful across a
    range of dates, not just on the final bar.
    """
    rows = conn.execute(
        """
        SELECT ts, open, high, low, close, adj_close, volume
        FROM price_bars
        WHERE instrument_id = ? AND interval = '1d' AND ts <= ?
        ORDER BY ts DESC
        LIMIT ?
        """,
        (instrument_id, as_of.isoformat(), limit),
    ).fetchall()

    bars = [
        PriceBar(
            ts=_parse_ts(r["ts"]),
            open=F.from_db_float(r["open"]),
            high=F.from_db_float(r["high"]),
            low=F.from_db_float(r["low"]),
            close=F.from_db_float(r["close"]),
            adj_close=F.from_db_float(r["adj_close"]),
            volume=r["volume"],
        )
        for r in rows
    ]
    bars.reverse()  # oldest first, so feature windows read naturally
    return tuple(bars)


def load_fundamentals(
    conn: sqlite3.Connection, instrument_id: str, as_of: datetime
) -> tuple[dict[str, object], datetime | None]:
    """
    The latest observation of each metric as known at `as_of`.

    Gated on `retrieved_at`, never `period_end` -- filtering on the fiscal
    period would let today's P/E answer a question dated last year, which is
    exactly the look-ahead bias MarketContext raises on.

    The returned knowledge-time is the MAXIMUM `retrieved_at` across the
    metrics included. Taking the max (the newest thing in the bundle) rather
    than the min is what makes MarketContext's `<= as_of` check meaningful: if
    the newest observation is within bounds, every older one is too.
    """
    placeholders = ",".join("?" * len(_AGENT_METRICS))
    rows = conn.execute(
        f"""
        SELECT f.metric, f.value, f.retrieved_at
        FROM fundamentals f
        JOIN (
            SELECT metric, MAX(retrieved_at) AS latest
            FROM fundamentals
            WHERE instrument_id = ? AND retrieved_at <= ?
            GROUP BY metric
        ) newest
          ON newest.metric = f.metric AND newest.latest = f.retrieved_at
        WHERE f.instrument_id = ? AND f.metric IN ({placeholders})
        """,
        (instrument_id, as_of.isoformat(), instrument_id, *_AGENT_METRICS),
    ).fetchall()

    values: dict[str, object] = {}
    newest: datetime | None = None
    for r in rows:
        decimal_value = F.from_db_float(r["value"])
        if decimal_value is None:
            # A NULL means the provider had no value for this metric. Omit the
            # key rather than storing None, so an agent's lookup returns None
            # and it abstains — the same path as a metric never fetched.
            continue
        values[r["metric"]] = decimal_value
        ts = _parse_ts(r["retrieved_at"])
        newest = ts if newest is None else max(newest, ts)

    return values, newest


def load_news(
    conn: sqlite3.Connection, instrument_id: str, as_of: datetime, *, limit: int = 20
) -> tuple[NewsSummary, ...]:
    """
    Recent headlines both published and retrieved at or before `as_of`.

    Both bounds are required. `published_at` alone would include a story that
    existed in the world but was not in our archive at that moment, implying
    coverage we never had; `retrieved_at` alone would admit a story we fetched
    early relative to its embargo. The tighter of the two is the honest gate,
    so both appear in the WHERE clause.
    """
    rows = conn.execute(
        """
        SELECT title, published_at, retrieved_at
        FROM news_items
        WHERE instrument_id = ? AND published_at <= ? AND retrieved_at <= ?
        ORDER BY published_at DESC
        LIMIT ?
        """,
        (instrument_id, as_of.isoformat(), as_of.isoformat(), limit),
    ).fetchall()

    return tuple(
        NewsSummary(
            headline=r["title"],
            published_at=_parse_ts(r["published_at"]),
            ingested_at=_parse_ts(r["retrieved_at"]),
            # No sentiment score: nothing computes one yet, and a fabricated
            # neutral 0.0 would read as "analysed and found neutral".
            sentiment=None,
        )
        for r in rows
    )


def load_peer_stats(
    conn: sqlite3.Connection,
    conn_instrument_id: str,
    sector: str,
    as_of: datetime,
    own_return_3m: Decimal | None,
) -> dict[str, Decimal]:
    """
    Sector aggregates for the SECTOR_TREND signal.

    Computed from the same archive under the same `as_of`, and deliberately
    EXCLUDING the instrument itself: a sector median that includes the name
    being measured against it is partly measuring the name against itself,
    which flattens exactly the relative signal these agents exist to detect.
    """
    stats: dict[str, Decimal] = {}

    peers = conn.execute(
        """
        SELECT id FROM instruments
        WHERE sector = ? AND id != ? AND is_active = 1
        """,
        (sector, conn_instrument_id),
    ).fetchall()
    peer_ids = [r["id"] for r in peers]
    if not peer_ids:
        return stats

    # Sector 3-month return: the mean of each peer's own 3-month return.
    peer_returns: list[Decimal] = []
    for peer_id in peer_ids:
        bars = load_price_bars(conn, peer_id, as_of, limit=F.SESSIONS_3M + 1)
        value = F.return_pct(bars, F.SESSIONS_3M)
        if value is not None:
            peer_returns.append(value)

    if peer_returns:
        sector_return = sum(peer_returns) / Decimal(len(peer_returns))
        stats[F.SECTOR_RETURN_3M_PCT] = sector_return
        if own_return_3m is not None:
            # Relative strength in percentage points, not a ratio: the agents'
            # thresholds are stated in pp and a ratio would silently rescale them.
            stats[F.RELATIVE_STRENGTH_3M_PCT] = own_return_3m - sector_return

    # Sector median ROE, for the margin-erosion lens.
    placeholders = ",".join("?" * len(peer_ids))
    roe_rows = conn.execute(
        f"""
        SELECT f.value
        FROM fundamentals f
        JOIN (
            SELECT instrument_id, MAX(retrieved_at) AS latest
            FROM fundamentals
            WHERE metric = 'roe' AND retrieved_at <= ?
              AND instrument_id IN ({placeholders})
            GROUP BY instrument_id
        ) newest
          ON newest.instrument_id = f.instrument_id
         AND newest.latest = f.retrieved_at
        WHERE f.metric = 'roe' AND f.value IS NOT NULL
        """,
        (as_of.isoformat(), *peer_ids),
    ).fetchall()

    roes = sorted(
        v for v in (F.from_db_float(r["value"]) for r in roe_rows) if v is not None
    )
    if roes:
        mid = len(roes) // 2
        # Median rather than mean: ROE is heavily skewed by a handful of
        # very-high-return names (AAPL's 141%), and a mean would drag the
        # sector bar up until every ordinary peer looked like it was eroding.
        stats[F.SECTOR_MEDIAN_ROE] = (
            roes[mid] if len(roes) % 2 else (roes[mid - 1] + roes[mid]) / Decimal("2")
        )

    return stats


def build_context(
    conn: sqlite3.Connection, symbol: str, as_of: datetime | None = None
) -> MarketContext:
    """
    Assemble the full point-in-time context for one instrument.

    `as_of` defaults to now. Passing an explicit past `as_of` produces the
    context as it would have looked then -- honest for price bars, and honest
    for fundamentals/news only back to the first ingest run (schema.sql
    explains why the archive can't be backfilled).
    """
    as_of = as_of or datetime.now(timezone.utc)
    if as_of.tzinfo is None:
        raise ValueError("as_of must be timezone-aware")

    row = conn.execute(
        "SELECT id, symbol, sector FROM instruments WHERE symbol = ?",
        (symbol.strip().upper(),),
    ).fetchone()
    if row is None:
        raise KeyError(f"no instrument with symbol {symbol!r}")

    instrument_id = row["id"]
    bars = load_price_bars(conn, instrument_id, as_of)
    technical = F.compute_technical_features(bars)
    fundamentals, reported_at = load_fundamentals(conn, instrument_id, as_of)
    news = load_news(conn, instrument_id, as_of)
    peer_stats = load_peer_stats(
        conn,
        instrument_id,
        row["sector"] or "",
        as_of,
        technical.get(F.RETURN_3M_PCT),
    )

    return MarketContext(
        as_of=as_of,
        instrument_id=instrument_id,
        symbol=row["symbol"],
        price_bars=bars,
        technical_features=technical,
        # Pass None, not {}, when nothing was found: MarketContext requires a
        # knowledge-time alongside any non-None fundamentals, and an empty dict
        # with no timestamp would trip that check for no reason.
        fundamentals=fundamentals or None,
        fundamentals_reported_at=reported_at if fundamentals else None,
        news=news,
        peer_stats=peer_stats,
    )
