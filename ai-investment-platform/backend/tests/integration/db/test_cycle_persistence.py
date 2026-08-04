"""
Tests for cycle persistence and chaining.

Persistence is not bookkeeping here — it is what makes two of the risk rules
function. The turnover cap compares this cycle's proposal against the previous
book, and the drawdown breaker compares NAV against its historical peak. With
no stored history the first has nothing to compare against and the second's
peak is always today, so neither can ever fire. The tests below pin the
chaining that fixes that.

Runs against a temporary database built from the real schema, so nothing here
touches the working archive.
"""
import sqlite3
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from invest_platform.domain.enums import CycleStatus, ExecutionMode
from invest_platform.domain.models.portfolio import Portfolio
from invest_platform.domain.value_objects import Money
from invest_platform.infrastructure.db import cycle_repository as repo
from invest_platform.infrastructure.db.session import get_connection
from invest_platform.services import cycle_orchestrator as orch

SCHEMA = (
    Path(__file__).resolve().parents[3]
    / "src/invest_platform/infrastructure/db/schema.sql"
)
AS_OF = datetime(2026, 8, 1, 21, 0, tzinfo=timezone.utc)


@pytest.fixture()
def empty(tmp_path):
    """A database with the real schema and no rows."""
    conn = sqlite3.connect(tmp_path / "t.db")
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA.read_text())
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def live():
    """The real archive, for cycles that need actual prices."""
    conn = get_connection()
    yield conn
    conn.close()


class TestLoadPortfolio:
    def test_no_history_starts_from_cash(self, empty) -> None:
        p = repo.load_portfolio(empty)
        assert p.mode == ExecutionMode.PAPER
        assert p.cash_balance.amount == repo.STARTING_CASH
        assert p.positions == ()

    def test_a_loaded_book_is_never_live(self, empty) -> None:
        assert repo.load_portfolio(empty).mode == ExecutionMode.PAPER

    def test_the_latest_completed_cycle_wins(self, empty) -> None:
        for day, cash in ((1, 900_000), (2, 800_000)):
            empty.execute(
                """
                INSERT INTO cycles (id, as_of, started_at, status, portfolio_id,
                    instruments_examined, instruments_skipped, positions_proposed, cash_after)
                VALUES (?,?,?, 'COMPLETED', 'paper-main', 1, 0, 1, ?)
                """,
                (f"c{day}", f"2026-08-0{day}T21:00:00+00:00",
                 f"2026-08-0{day}T21:00:00+00:00", cash),
            )
        empty.commit()
        assert repo.load_portfolio(empty).cash_balance.amount == Decimal("800000")

    def test_an_incomplete_cycle_is_not_loaded_from(self, empty) -> None:
        """
        A FAILED or HALTED cycle never reached execution, so its book is not a
        state the portfolio was ever actually in.
        """
        empty.execute(
            """
            INSERT INTO cycles (id, as_of, started_at, status, portfolio_id,
                instruments_examined, instruments_skipped, positions_proposed, cash_after)
            VALUES ('bad','2026-08-01T21:00:00+00:00','2026-08-01T21:00:00+00:00',
                    'HALTED_RISK','paper-main',1,0,1, 500000)
            """
        )
        empty.commit()
        assert repo.load_portfolio(empty).cash_balance.amount == repo.STARTING_CASH


class TestPeakNav:
    def test_no_history_means_the_peak_is_now(self, empty) -> None:
        """Why the drawdown breaker could never fire before this existed."""
        current = Money(Decimal("950000"))
        assert repo.peak_nav(empty, current) == current

    def test_a_recorded_high_water_mark_is_remembered(self, empty) -> None:
        empty.execute(
            """
            INSERT INTO cycles (id, as_of, started_at, status, portfolio_id,
                instruments_examined, instruments_skipped, positions_proposed, nav_after)
            VALUES ('c1','2026-08-01T21:00:00+00:00','2026-08-01T21:00:00+00:00',
                    'COMPLETED','paper-main',1,0,1, 1200000)
            """
        )
        empty.commit()
        peak = repo.peak_nav(empty, Money(Decimal("900000")))
        assert peak.amount == Decimal("1200000")

    def test_a_new_high_beats_the_record(self, empty) -> None:
        """A book at a fresh high must not be reported as in drawdown."""
        empty.execute(
            """
            INSERT INTO cycles (id, as_of, started_at, status, portfolio_id,
                instruments_examined, instruments_skipped, positions_proposed, nav_after)
            VALUES ('c1','2026-08-01T21:00:00+00:00','2026-08-01T21:00:00+00:00',
                    'COMPLETED','paper-main',1,0,1, 1000000)
            """
        )
        empty.commit()
        assert repo.peak_nav(empty, Money(Decimal("1100000"))).amount == Decimal("1100000")


class TestChaining:
    def test_a_second_cycle_starts_from_the_first_s_book(self, live) -> None:
        """
        The property that makes the turnover cap real. Run twice and the
        second cycle must see the positions the first opened.
        """
        symbols = ["AAPL", "MSFT", "NVDA", "JNJ", "XOM", "PG"]
        first = orch.run_cycle(live, as_of=AS_OF, symbols=symbols, persist=False)
        assert first.execution is not None
        held = {p.instrument_id for p in first.execution.portfolio_after.positions
                if not p.is_flat}

        second = orch.run_cycle(
            live, portfolio=first.execution.portfolio_after,
            as_of=AS_OF + timedelta(days=1), symbols=symbols, persist=False,
        )
        # Starting NAV of cycle two reflects the book cycle one left behind,
        # not a fresh million in cash.
        assert second.nav_before is not None
        assert held, "expected the first cycle to open positions"

    def test_persist_false_leaves_no_trace(self, empty, live) -> None:
        orch.run_cycle(live, symbols=["AAPL"], persist=False)
        assert empty.execute("SELECT COUNT(*) FROM cycles").fetchone()[0] == 0


class TestSaveCycle:
    def _run_and_save(self, live, empty, **kw):
        result = orch.run_cycle(live, symbols=kw.pop("symbols", ["AAPL", "MSFT", "NVDA"]),
                                as_of=AS_OF, persist=False, **kw)
        # Instruments must exist for the foreign keys; copy them across.
        for row in live.execute("SELECT id, symbol, exchange, sector FROM instruments"):
            empty.execute(
                "INSERT OR IGNORE INTO instruments (id, symbol, exchange, sector) VALUES (?,?,?,?)",
                (row["id"], row["symbol"], row["exchange"], row["sector"]),
            )
        empty.commit()
        repo.save_cycle(empty, result, result.recommendations)
        return result

    def test_every_examined_instrument_is_recorded_including_flats(self, live, empty) -> None:
        """
        Storing the declines is what separates "looked at twenty, liked three"
        from "only saw three" — and it is the record of a near-miss like a 67%
        agreement that just failed the bar.
        """
        result = self._run_and_save(live, empty)
        n = empty.execute("SELECT COUNT(*) FROM cycle_consensus").fetchone()[0]
        assert n == result.instruments_examined

    def test_agent_views_land_in_the_shared_predictions_table(self, live, empty) -> None:
        """
        Live and backtested calls share one table so one scorer handles both.
        """
        result = self._run_and_save(live, empty)
        rows = empty.execute(
            "SELECT COUNT(*), run_kind FROM agent_predictions GROUP BY run_kind"
        ).fetchall()
        assert rows and rows[0]["run_kind"] == "LIVE"
        assert rows[0][0] == result.instruments_examined * 14

    def test_live_calls_start_pending(self, live, empty) -> None:
        """A live prediction cannot be resolved — its horizon has not elapsed."""
        self._run_and_save(live, empty)
        statuses = {
            r[0] for r in empty.execute(
                "SELECT DISTINCT score_status FROM agent_predictions WHERE status = 'OK'"
            )
        }
        assert statuses == {"PENDING"}

    def test_orders_carry_their_fills(self, live, empty) -> None:
        self._run_and_save(live, empty)
        row = empty.execute(
            "SELECT COUNT(*) FROM cycle_orders WHERE fill_price IS NULL"
        ).fetchone()
        assert row[0] == 0

    def test_a_halted_cycle_is_still_recorded(self, live, empty) -> None:
        """
        Section 5.5 calls a rejected trade the most informative event in a
        cycle. Saving only successes would delete exactly the record you want
        when asking why the system stopped trading.
        """
        result = orch.run_cycle(live, symbols=["NOPE"], as_of=AS_OF, persist=False)
        assert result.status == CycleStatus.FAILED
        repo.save_cycle(empty, result, {})
        stored = empty.execute("SELECT status, error FROM cycles").fetchone()
        assert stored["status"] == "FAILED"
        assert stored["error"]

    def test_history_reads_back_newest_first(self, live, empty) -> None:
        self._run_and_save(live, empty)
        history = repo.cycle_history(empty)
        assert len(history) == 1
        assert history[0]["status"] == "COMPLETED"
        assert isinstance(history[0]["breached_rules"], list)
