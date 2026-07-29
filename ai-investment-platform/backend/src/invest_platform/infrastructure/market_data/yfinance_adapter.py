"""
yfinance market data adapter.

ARCHITECTURE.md (section 3.3 and section 9 decision 4) is blunt about
yfinance: it's fine for prototyping, but it has no point-in-time
fundamentals, so it can never back an honest backtest of anything beyond
raw price history. That's exactly why Phase 0 asks it for OHLCV price bars
and nothing else, and why that request lives behind this one narrow
function. A future `polygon_adapter.py` or `sharadar_adapter.py` can
implement the same shape, and nothing above this file -- the ingestion
script, eventually a repository class -- needs to know which provider is
behind it.
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import TypedDict

import pandas as pd
import yfinance as yf


class Bar(TypedDict):
    ts: str  # ISO-8601, UTC
    open: float
    high: float
    low: float
    close: float
    adj_close: float | None
    volume: int | None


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
    start = _months_before(today, months)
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


def _months_before(anchor: date, months: int) -> date:
    """
    `anchor` shifted back by whole calendar months, clamped to the target
    month's last day (so 23 months before 2026-07-31 is 2024-08-31, and 1
    month before 2026-03-31 is 2026-02-28 rather than an invalid date).
    """
    total = (anchor.year * 12 + anchor.month - 1) - months
    year, month = divmod(total, 12)
    month += 1
    # Day 1 of the following month, minus a day, is the last day of `month`.
    next_month_first = date(year + month // 12, month % 12 + 1, 1)
    last_day = (next_month_first - timedelta(days=1)).day
    return date(year, month, min(anchor.day, last_day))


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
