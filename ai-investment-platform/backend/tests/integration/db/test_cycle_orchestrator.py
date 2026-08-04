"""
Tests for the cycle orchestrator.

The orchestrator's job is sequencing, so the tests are about order and safety
rather than arithmetic: the risk gate must run before execution and must be
impossible to bypass, LIVE mode must be refused, and one bad symbol must not
take down the cycle.

These run against the real database because the orchestrator's whole purpose is
wiring real components together; a version with every dependency mocked would
pass while the wiring was wrong.
"""
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from invest_platform.domain.enums import CycleStatus, ExecutionMode, RiskVerdict
from invest_platform.domain.models.portfolio import Portfolio
from invest_platform.domain.value_objects import Money
from invest_platform.infrastructure.db.session import get_connection
from invest_platform.services import cycle_orchestrator as orch


@pytest.fixture(scope="module")
def conn():
    c = get_connection()
    yield c
    c.close()


@pytest.fixture(scope="module")
def cycle(conn):
    """One full cycle, shared — it is read-only with respect to the database."""
    return orch.run_cycle(
        conn, symbols=["AAPL", "MSFT", "NVDA", "TSLA", "XOM", "JNJ"], persist=False
    )


class TestPipeline:
    def test_a_cycle_completes(self, cycle) -> None:
        assert cycle.status == CycleStatus.COMPLETED
        assert cycle.error is None

    def test_every_examined_instrument_appears_in_the_book(self, cycle) -> None:
        """Including the ones that got no position — silence is not a result."""
        assert len(cycle.book) == cycle.instruments_examined

    def test_the_risk_gate_ran(self, cycle) -> None:
        assert cycle.risk is not None
        assert cycle.risk.verdict in set(RiskVerdict)

    def test_execution_used_the_gate_output_not_the_raw_proposal(self, cycle) -> None:
        """
        The non-negotiable ordering. If execution ever read `proposals`
        directly it would bypass every clip the gate applied, and on a first
        cycle from an empty book that is the difference between deploying 20%
        and 58% of NAV.
        """
        assert cycle.execution is not None
        approved = cycle.risk.target_weights_after_risk
        held = {
            p.instrument_id for p in cycle.execution.portfolio_after.positions
            if not p.is_flat
        }
        assert held <= set(approved)

    def test_orders_are_backed_by_fills(self, cycle) -> None:
        assert len(cycle.execution.fills) == len(cycle.execution.orders)

    def test_cash_falls_by_what_was_deployed(self, cycle) -> None:
        after = cycle.execution.portfolio_after
        assert after.cash_balance.amount < Decimal("1000000")


class TestSafety:
    def test_live_mode_is_refused(self, conn) -> None:
        """
        Paper only, checked before any work happens. execute_target_weights
        also refuses LIVE, but relying on that alone would mean the refusal
        arrived after a full council run.
        """
        live = Portfolio(
            id="p1", name="live", mode=ExecutionMode.LIVE,
            cash_balance=Money(Decimal("1000")),
        )
        with pytest.raises(NotImplementedError, match="paper trading only"):
            orch.run_cycle(conn, portfolio=live, symbols=["AAPL"], persist=False)

    def test_paper_portfolio_helper_is_always_paper(self) -> None:
        assert orch.paper_portfolio().mode == ExecutionMode.PAPER

    def test_naive_as_of_is_refused(self, conn) -> None:
        with pytest.raises(ValueError, match="timezone-aware"):
            orch.run_cycle(conn, as_of=datetime(2026, 1, 1), symbols=["AAPL"], persist=False)

    def test_execute_false_stops_before_the_broker(self, conn) -> None:
        result = orch.run_cycle(conn, symbols=["AAPL", "MSFT", "NVDA"], execute=False, persist=False)
        assert result.status == CycleStatus.COMPLETED
        assert result.risk is not None
        assert result.execution is None


class TestResilience:
    def test_an_unknown_symbol_is_skipped_not_fatal(self, conn) -> None:
        """Section 5.2's abstention rule, applied at the instrument level."""
        result = orch.run_cycle(conn, symbols=["AAPL", "NOT_A_TICKER", "MSFT"], persist=False)
        assert result.status == CycleStatus.COMPLETED
        assert "NOT_A_TICKER" in result.skipped
        assert result.instruments_examined == 2

    def test_a_cycle_with_no_usable_instrument_fails_loudly(self, conn) -> None:
        result = orch.run_cycle(conn, symbols=["NOPE", "ALSO_NOPE"], persist=False)
        assert result.status == CycleStatus.FAILED
        assert "no instrument produced a context" in result.error


class TestPointInTime:
    def test_a_past_cycle_fills_at_that_date_s_prices(self, conn) -> None:
        """
        Executing a historical decision at today's price would be look-ahead
        applied to the P&L rather than to the signal — harder to notice and
        just as wrong.
        """
        past = datetime(2024, 6, 3, tzinfo=timezone.utc)
        prices = orch._latest_prices(
            conn,
            [conn.execute("SELECT id FROM instruments WHERE symbol='AAPL'").fetchone()[0]],
            past,
        )
        latest_at_date = conn.execute(
            """
            SELECT close FROM price_bars pb JOIN instruments i ON i.id = pb.instrument_id
            WHERE i.symbol = 'AAPL' AND pb.ts <= ? ORDER BY pb.ts DESC LIMIT 1
            """,
            (past.isoformat(),),
        ).fetchone()[0]
        assert float(list(prices.values())[0].amount) == pytest.approx(latest_at_date)

    def test_a_historical_cycle_runs(self, conn) -> None:
        result = orch.run_cycle(
            conn, as_of=datetime(2024, 6, 3, tzinfo=timezone.utc),
            symbols=["AAPL", "MSFT", "NVDA", "JNJ"], persist=False,
        )
        assert result.status in {CycleStatus.COMPLETED, CycleStatus.HALTED_RISK}


class TestSummary:
    def test_summary_reports_the_structural_long_tilt(self, cycle) -> None:
        """
        `unanimous` counts positions where only one side voted. On this roster
        that is common and worth surfacing: it distinguishes a debated verdict
        from the roster's own bull tilt.
        """
        s = cycle.summary()
        assert s["examined"] == cycle.instruments_examined
        assert 0 <= s["unanimous"] <= s["positions_proposed"]

    def test_summary_is_json_safe(self, cycle) -> None:
        import json
        json.dumps(cycle.summary())
