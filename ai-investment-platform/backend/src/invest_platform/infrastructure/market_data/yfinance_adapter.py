"""
yfinance market data adapter.

ARCHITECTURE.md (section 3.3 and section 9 decision 4) is blunt about
yfinance: it's fine for prototyping, but it has no point-in-time
fundamentals, so it can never back an honest backtest of anything beyond
raw price history. Phase 0 therefore asked it for OHLCV bars and nothing
else. The agent council needs more than that -- P/E, D/E, ROE, dividends,
news -- so `fetch_fundamentals` and `fetch_news` are here too, but the
warning above still stands and is now load-bearing rather than advisory:

    Both are CURRENT SNAPSHOTS with no history and no reporting
    timestamps. They can be accumulated into a point-in-time archive
    going forward (every ingest appends a dated observation); they can
    NEVER be backfilled. Any debate scored against a date before the
    first ingest would be scored on data that did not exist yet.

See the fundamentals block in schema.sql for the full consequence, and
`utils/dates.py`-style honesty about what the source can and cannot do.
A future `polygon_adapter.py` or `sharadar_adapter.py` can implement the
same three function shapes -- and, unlike this one, can supply real
`reported_at` values -- and nothing above this file needs to know which
provider is behind it.
"""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone
from typing import Any, TypedDict

import pandas as pd
import yfinance as yf

from invest_platform.utils.dates import months_before


class Bar(TypedDict):
    ts: str  # ISO-8601, UTC
    open: float
    high: float
    low: float
    close: float
    adj_close: float | None
    volume: int | None


class Fundamental(TypedDict):
    metric: str
    value: float | None
    unit: str


class NewsItem(TypedDict):
    id: str
    published_at: str  # ISO-8601, UTC
    title: str
    publisher: str | None
    url: str | None
    summary: str | None
    content_type: str | None


def fetch_daily_bars(symbol: str, months: int = 23) -> list[Bar]:
    """
    Pull the last `months` months of daily OHLCV bars for `symbol` from
    Yahoo Finance.

    Takes a month count rather than yfinance's `period` string because that
    string only accepts a fixed menu of values ("1mo", "3mo", "6mo", "1y",
    "2y", ...) -- an arbitrary window like 23 months has to be expressed as
    an explicit start/end date range. Keeping the interface a plain integer
    also keeps this provider's vocabulary out of the callers, same reason
    the return type is a list of dicts rather than a DataFrame.

    Returns a plain list of dicts -- no pandas DataFrame leaks past this
    function -- so every caller (the ingestion script, tests, a future
    repository class) deals with one simple, stable shape regardless of
    what yfinance's return type looks like this month.
    """
    if months < 1:
        raise ValueError(f"months must be >= 1, got {months}")

    today = date.today()
    start = months_before(today, months)
    # yfinance treats `end` as exclusive, so ask for tomorrow to include
    # today's session (which _dataframe_to_bars drops anyway until it has
    # settled and has a real close).
    end = today + timedelta(days=1)

    ticker = yf.Ticker(symbol)
    # auto_adjust=False keeps Close and Adj Close as two separate columns,
    # matching the schema's two separate columns (close, adj_close).
    df = ticker.history(
        start=start.isoformat(),
        end=end.isoformat(),
        interval="1d",
        auto_adjust=False,
    )
    return _dataframe_to_bars(df)


# Required by schema.sql: these four columns are NOT NULL.
_REQUIRED = ("Open", "High", "Low", "Close")


def _dataframe_to_bars(df: pd.DataFrame) -> list[Bar]:
    bars: list[Bar] = []
    for ts, row in df.iterrows():
        # Yahoo returns a row for the session in progress (and, in practice,
        # for the most recent session before it settles) with OHL and Volume
        # populated but Close/Adj Close still NaN. float(NaN) lands in SQLite
        # as NULL and trips price_bars.close NOT NULL, so drop those rows --
        # a bar with no close isn't a bar yet. Re-running once it settles
        # picks it up, since ingestion upserts on (instrument, interval, ts).
        if any(pd.isna(row[col]) for col in _REQUIRED):
            continue

        # yfinance's index is a tz-aware pandas Timestamp (exchange-local
        # time). Normalize to UTC so every bar in the database uses one
        # consistent timezone convention, matching schema.sql's TEXT
        # timestamp columns.
        ts_utc = ts.tz_convert("UTC") if ts.tzinfo is not None else ts.tz_localize("UTC")
        volume = row.get("Volume")
        adj_close = row.get("Adj Close")
        bars.append(
            Bar(
                ts=ts_utc.isoformat(),
                open=float(row["Open"]),
                high=float(row["High"]),
                low=float(row["Low"]),
                close=float(row["Close"]),
                adj_close=float(adj_close) if pd.notna(adj_close) else None,
                volume=int(volume) if pd.notna(volume) else None,
            )
        )
    return bars


# ── fundamentals ────────────────────────────────────────────────────────
#
# Maps our metric names onto yfinance's `.info` keys. Ours are snake_case
# and provider-neutral on purpose: a later polygon_adapter or
# sharadar_adapter implements the same `fetch_fundamentals` shape with the
# same metric names, and nothing above this file has to care which provider
# produced a row.
#
# `unit` travels with each value because the units are genuinely
# inconsistent and getting one wrong is a silent 100x error. yfinance
# returns dividendYield already in percent (0.32 means 0.32%) while
# returnOnEquity and profitMargins are plain fractions (1.41 means 141%),
# and debtToEquity is a percentage-style ratio (79.5 means 0.795x). We
# store exactly what the provider gave and label the unit rather than
# "helpfully" normalizing, because a normalization applied here would be
# invisible to anything reading the table later.
_INFO_METRICS: tuple[tuple[str, str, str], ...] = (
    # (our metric name, yfinance .info key, unit)
    ("trailing_pe",     "trailingPE",      "x"),
    ("forward_pe",      "forwardPE",       "x"),
    ("price_to_book",   "priceToBook",     "x"),
    ("debt_to_equity",  "debtToEquity",    "pct"),
    ("roe",             "returnOnEquity",  "ratio"),
    ("profit_margin",   "profitMargins",   "ratio"),
    ("revenue_growth",  "revenueGrowth",   "ratio"),
    ("dividend_yield",  "dividendYield",   "pct"),
    ("dividend_rate",   "dividendRate",    "usd"),
    ("payout_ratio",    "payoutRatio",     "ratio"),
    ("beta",            "beta",            "ratio"),
    ("market_cap",      "marketCap",       "usd"),
)


def _clean_number(raw: Any) -> float | None:
    """
    Coerce a provider value to a finite float, or None.

    yfinance returns a mix of ints, floats, numpy scalars, None, and
    occasionally NaN or the string "Infinity" for ratios that don't apply
    (a loss-making company has no meaningful trailing P/E). All of those
    must land as NULL rather than as a number: NaN would poison every
    downstream average, and inf would make a valuation screen rank a
    lossmaker as infinitely expensive instead of skipping it.
    """
    if raw is None or isinstance(raw, bool):
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def fetch_fundamentals(symbol: str) -> list[Fundamental]:
    """
    Current fundamental ratios for `symbol`.

    IMPORTANT -- this is a SNAPSHOT, not history. yfinance's `.info` has no
    as-of parameter and carries no reporting timestamps, so the only honest
    statement about the result is "this is what the provider reported when
    called". The caller is responsible for stamping `retrieved_at`; see the
    fundamentals block in schema.sql for why that timestamp, and not the
    fiscal period, is the one an as-of query may filter on.

    Metrics the provider omits are returned with `value=None` rather than
    dropped, so the archive records "we asked and there was nothing" as
    distinct from "we never asked".
    """
    info = yf.Ticker(symbol).info or {}
    return [
        Fundamental(metric=name, value=_clean_number(info.get(key)), unit=unit)
        for name, key, unit in _INFO_METRICS
    ]


# ── news ────────────────────────────────────────────────────────────────

def fetch_news(symbol: str) -> list[NewsItem]:
    """
    Recent news headlines for `symbol` (yfinance returns roughly 10).

    Also a snapshot with no archive: there is no way to ask for the news as
    it stood on a past date, so a point-in-time news history only
    accumulates from the first ingest onward.

    yfinance has moved this payload's shape more than once (the fields now
    sit under a nested `content` key, with the flat pre-2025 layout still
    appearing from some code paths), so both layouts are handled and an
    item that fits neither is skipped rather than allowed to throw -- one
    malformed headline must not abort a 20-symbol ingest.
    """
    try:
        raw_items = yf.Ticker(symbol).news or []
    except Exception:
        # A news outage must not take price/fundamentals ingestion down.
        return []

    out: list[NewsItem] = []
    for raw in raw_items:
        if not isinstance(raw, dict):
            continue
        body = raw.get("content") if isinstance(raw.get("content"), dict) else raw

        item_id = str(raw.get("id") or body.get("id") or "").strip()
        title = str(body.get("title") or "").strip()
        published = _news_published_at(body)
        # An item with no id, no title, or no timestamp can't be deduped,
        # displayed, or point-in-time gated. Skip it.
        if not item_id or not title or published is None:
            continue

        out.append(
            NewsItem(
                id=item_id,
                published_at=published,
                title=title,
                publisher=_news_publisher(body),
                url=_news_url(body),
                summary=(body.get("summary") or body.get("description") or None),
                content_type=(body.get("contentType") or None),
            )
        )
    return out


def _news_published_at(body: dict[str, Any]) -> str | None:
    """Normalize either payload layout's timestamp to ISO-8601 UTC."""
    # Current layout: an ISO string under pubDate / displayTime.
    for key in ("pubDate", "displayTime"):
        raw = body.get(key)
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
            except ValueError:
                continue
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc).isoformat()

    # Legacy layout: a unix epoch under providerPublishTime.
    epoch = body.get("providerPublishTime")
    if isinstance(epoch, (int, float)) and math.isfinite(float(epoch)):
        return datetime.fromtimestamp(float(epoch), tz=timezone.utc).isoformat()
    return None


def _news_publisher(body: dict[str, Any]) -> str | None:
    provider = body.get("provider")
    if isinstance(provider, dict):
        name = provider.get("displayName") or provider.get("name")
        if name:
            return str(name)
    legacy = body.get("publisher")
    return str(legacy) if legacy else None


def _news_url(body: dict[str, Any]) -> str | None:
    for key in ("canonicalUrl", "clickThroughUrl"):
        value = body.get(key)
        if isinstance(value, dict) and value.get("url"):
            return str(value["url"])
    legacy = body.get("link")
    return str(legacy) if legacy else None
