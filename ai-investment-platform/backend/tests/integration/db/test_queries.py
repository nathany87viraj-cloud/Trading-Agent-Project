"""
Tests for infrastructure/db/queries.py -- the read side the dashboard uses.

These live under tests/integration/ rather than tests/unit/ on purpose. The
unit suite's defining property is zero I/O and no fixtures; these open a real
SQLite database and run real SQL, because the thing under test *is* the SQL.
Mocking a cursor here would test nothing. The database is `:memory:` built
from the real schema.sql, so the tests are still hermetic and still run in
milliseconds -- they just aren't "unit" tests, and mixing them in would erode
what that word promises about the other suite.
"""
from __future__ import annotations

import sqlite3
from datetime import date, timedelta
from pathlib import Path

import pytest

from invest_platform.infrastructure.db import queries
from invest_platform.utils.dates import months_before

SCHEMA = (
    Path(__file__).resolve().parents[3]
    / "src/invest_platform/infrastructure/db/schema.sql"
)


@pytest.fixture()
def conn() -> sqlite3.Connection:
    c = sqlite3.connect(":memory:")
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA.read_text())
    yield c
    c.close()


def _add_instrument(conn: sqlite3.Connection, iid: str, symbol: str, sector: str) -> None:
    conn.execute(
        "INSERT INTO instruments (id, symbol, exchange, sector) VALUES (?, ?, 'NASDAQ', ?)",
        (iid, symbol, sector),
    )


def _add_bar(conn: sqlite3.Connection, iid: str, day: date, close: float, volume: int = 1000) -> None:
    conn.execute(
        """
        INSERT INTO price_bars
            (instrument_id, ts, interval, open, high, low, close, adj_close, volume, source, ingested_at)
        VALUES (?, ?, '1d', ?, ?, ?, ?, ?, ?, 'test', '2026-01-01T00:00:00+00:00')
        """,
        (iid, f"{day.isoformat()}T04:00:00+00:00", close, close, close, close, close, volume),
    )


class TestWindowStart:
    def test_shifts_whole_calendar_months(self) -> None:
        assert queries._window_start(0) == date.today().isoformat()

    def test_twentythree_months_is_not_two_years(self) -> None:
        """The whole point of the 23-month window: it is one month short of 2y."""
        today = date.today()
        start = date.fromisoformat(queries._window_start(23))
        months = (today.year - start.year) * 12 + (today.month - start.month)
        assert months == 23

    def test_matches_the_shared_helper(self) -> None:
        """
        The window the dashboard filters on must be the same one the
        ingestion path fetched. Calendar-clamping edge cases are covered
        against an injected anchor in tests/unit/utils/test_dates.py; this
        only pins that both sides go through that one helper.
        """
        assert queries._window_start(23) == months_before(date.today(), 23).isoformat()


class TestListSymbols:
    def test_first_close_is_earliest_not_lowest(self, conn: sqlite3.Connection) -> None:
        """
        The bug worth a test: MIN(close) returns the *lowest* close, not the
        *earliest* one. Here the earliest bar is also the highest, so an
        aggregate-based implementation would report a positive return where
        the real one is negative.
        """
        _add_instrument(conn, "i1", "AAA", "Technology")
        today = date.today()
        _add_bar(conn, "i1", today - timedelta(days=20), close=100.0)  # earliest, highest
        _add_bar(conn, "i1", today - timedelta(days=10), close=50.0)   # lowest
        _add_bar(conn, "i1", today - timedelta(days=1), close=80.0)    # latest

        (row,) = queries.list_symbols(conn, months=6)
        assert row["first_close"] == 100.0
        assert row["last_close"] == 80.0
        assert row["pct_change"] == -20.0

    def test_excludes_bars_outside_the_window(self, conn: sqlite3.Connection) -> None:
        _add_instrument(conn, "i1", "AAA", "Technology")
        today = date.today()
        _add_bar(conn, "i1", today - timedelta(days=400), close=10.0)  # outside 3mo
        _add_bar(conn, "i1", today - timedelta(days=5), close=20.0)

        (row,) = queries.list_symbols(conn, months=3)
        assert row["bars"] == 1
        assert row["first_close"] == 20.0

    def test_omits_instruments_with_no_bars_in_window(self, conn: sqlite3.Connection) -> None:
        _add_instrument(conn, "i1", "AAA", "Technology")
        _add_instrument(conn, "i2", "BBB", "Energy")
        _add_bar(conn, "i1", date.today() - timedelta(days=2), close=10.0)

        rows = queries.list_symbols(conn, months=3)
        assert [r["symbol"] for r in rows] == ["AAA"]

    def test_survives_a_single_bar_without_dividing_by_zero(self, conn: sqlite3.Connection) -> None:
        _add_instrument(conn, "i1", "AAA", "Technology")
        _add_bar(conn, "i1", date.today() - timedelta(days=1), close=42.0)

        (row,) = queries.list_symbols(conn, months=3)
        assert row["pct_change"] == 0.0

    def test_unclassified_sector_is_labelled_not_null(self, conn: sqlite3.Connection) -> None:
        conn.execute("INSERT INTO instruments (id, symbol, exchange) VALUES ('i1', 'AAA', 'NASDAQ')")
        _add_bar(conn, "i1", date.today() - timedelta(days=1), close=1.0)

        (row,) = queries.list_symbols(conn, months=3)
        assert row["sector"] == "Unclassified"


class TestGetBars:
    def test_returns_oldest_first(self, conn: sqlite3.Connection) -> None:
        _add_instrument(conn, "i1", "AAA", "Technology")
        today = date.today()
        for offset, close in [(3, 30.0), (1, 10.0), (2, 20.0)]:
            _add_bar(conn, "i1", today - timedelta(days=offset), close=close)

        bars = queries.get_bars(conn, "AAA", months=3)
        assert [b["close"] for b in bars] == [30.0, 20.0, 10.0]
        assert bars[0]["date"] < bars[-1]["date"]

    def test_dates_are_plain_iso_days(self, conn: sqlite3.Connection) -> None:
        """The API contract is a date, not the stored UTC timestamp."""
        _add_instrument(conn, "i1", "AAA", "Technology")
        day = date.today() - timedelta(days=1)
        _add_bar(conn, "i1", day, close=1.0)

        (bar,) = queries.get_bars(conn, "AAA", months=3)
        assert bar["date"] == day.isoformat()

    def test_unknown_symbol_is_empty_not_an_error(self, conn: sqlite3.Connection) -> None:
        assert queries.get_bars(conn, "NOPE", months=3) == []


class TestCoverage:
    def test_counts_only_the_window(self, conn: sqlite3.Connection) -> None:
        _add_instrument(conn, "i1", "AAA", "Technology")
        _add_instrument(conn, "i2", "BBB", "Energy")
        today = date.today()
        _add_bar(conn, "i1", today - timedelta(days=400), close=1.0)  # outside
        _add_bar(conn, "i1", today - timedelta(days=2), close=2.0)
        _add_bar(conn, "i2", today - timedelta(days=2), close=3.0)

        cov = queries.coverage(conn, months=3)
        assert cov["bars"] == 2
        assert cov["instruments"] == 2
        assert cov["window_months"] == 3

    def test_empty_database_reports_no_dates(self, conn: sqlite3.Connection) -> None:
        cov = queries.coverage(conn, months=3)
        assert cov["bars"] == 0
        assert cov["first_date"] is None
        assert cov["last_date"] is None
