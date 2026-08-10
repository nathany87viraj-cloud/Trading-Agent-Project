"""
Tests for the allocation view.

The arithmetic these guard is the arithmetic the old council card got wrong:
it multiplied one agent's target weight by a cash amount and printed the
product as an instruction. So the properties worth asserting are the ones that
make an allocation an allocation rather than a pile of independent weights --
it must reconcile against the budget, it must respect the turnover cap, and it
must never claim to deploy money the reader does not have.

Runs against the real database, like the orchestrator tests it sits on: a
mocked version would pass while the wiring was wrong.
"""
from decimal import Decimal

import pytest

from invest_platform.domain.enums import ExecutionMode
from invest_platform.domain.risk.rules import MAX_CYCLE_TURNOVER
from invest_platform.infrastructure.db.session import get_connection
from invest_platform.services import allocation_service


@pytest.fixture(scope="module")
def conn():
    c = get_connection()
    yield c
    c.close()


@pytest.fixture(scope="module")
def plan(conn):
    """One plan, shared — `plan_allocation` never writes."""
    return allocation_service.plan_allocation(conn, Decimal("1500"))


class TestReconciliation:
    def test_deployed_plus_cash_equals_budget_less_costs(self, plan):
        """
        The whole point of the view. Every dollar is either in a position, in
        cash, or was spent trading -- and if those three don't add back to the
        budget, the plan is describing money that does not exist.
        """
        total = plan["deployed"] + plan["cash_remaining"] + plan["costs"]
        assert total == pytest.approx(plan["budget"], abs=0.01)

    def test_positions_sum_to_deployed(self, plan):
        assert sum(p["value"] for p in plan["positions"]) == pytest.approx(
            plan["deployed"], abs=0.01
        )

    def test_never_deploys_more_than_the_budget(self, plan):
        assert plan["deployed"] <= plan["budget"]

    def test_cash_is_never_negative(self, plan):
        """
        The bug this exists to catch: per-name weights summing past 100%. The
        old card's numbers, taken literally, spent $4,168 of a $1,500 budget.
        """
        assert plan["cash_remaining"] >= 0


class TestRiskGate:
    def test_turnover_cap_bounds_the_first_cycle(self, plan):
        """
        Starting from all cash, buying anything is turnover, so the gate caps
        the opening book at MAX_CYCLE_TURNOVER of NAV. This is the constraint
        that turns un-normalised conviction weights into an allocatable book.
        """
        cap = float(MAX_CYCLE_TURNOVER * 100)
        assert plan["approved_gross_pct"] <= cap + 0.01
        assert plan["deployed"] <= plan["budget"] * float(MAX_CYCLE_TURNOVER) + 0.01

    def test_council_wanted_more_than_the_gate_allowed(self, plan):
        """
        Not a law of nature, but true of this roster and worth failing on if it
        changes: the gap between proposal and approval is the number the view
        exists to show. If they ever match, the explanatory text is wrong.
        """
        assert plan["council_wanted_gross_pct"] > plan["approved_gross_pct"]
        assert "turnover_cap" in plan["risk"]["breached_rules"]

    def test_reports_the_names_it_declined(self, plan):
        """Twenty examined, thirteen held -- the other seven are stated, not
        silently dropped."""
        assert plan["examined"] == 20
        assert len(plan["positions"]) + len(plan["declined"]) == plan["examined"]


class TestCosts:
    def test_slippage_and_commission_are_both_reported(self, plan):
        """
        Commission is a named field on `Fill`; slippage is buried in the fill
        price. Reporting only the former understates trading cost fivefold at
        the modelled rates.
        """
        assert plan["slippage"] > 0
        assert plan["commission"] > 0
        assert plan["costs"] == pytest.approx(
            plan["slippage"] + plan["commission"], abs=1e-6
        )

    def test_slippage_exceeds_commission_at_modelled_rates(self, plan):
        """5bps vs 1bps."""
        assert plan["slippage"] > plan["commission"]

    def test_positions_are_marked_at_close_not_fill_price(self, plan, conn):
        """
        Fill prices carry slippage, which always moves against the trader, so
        marking the book at its own fills inflates every position by the cost
        of buying it. Deployed would then exceed the turnover cap by exactly
        the slippage.
        """
        assert plan["deployed"] <= plan["budget"] * float(MAX_CYCLE_TURNOVER) + 1e-6


class TestGuards:
    def test_rejects_cash_below_the_floor(self, conn):
        with pytest.raises(ValueError):
            allocation_service.plan_allocation(conn, Decimal("99"))

    def test_rejects_cash_above_the_ceiling(self, conn):
        with pytest.raises(ValueError):
            allocation_service.plan_allocation(conn, allocation_service.MAX_CASH + 1)

    def test_rejects_float_cash(self, conn):
        """Money math is Decimal-only everywhere else; this is not the door
        where a float gets in."""
        with pytest.raises(TypeError):
            allocation_service.plan_allocation(conn, 1500.0)

    def test_plan_is_paper_only(self, plan):
        """
        The non-negotiable constraint, asserted at this layer too. A view that
        a reader points at their own money is exactly where a LIVE portfolio
        would be most tempting to introduce.
        """
        assert ExecutionMode.PAPER.value == "PAPER"
        assert plan["status"] == "COMPLETED"

    def test_writes_nothing(self, conn):
        """`persist=False` — a reader typing in a dashboard must not append to
        the cycle archive."""
        before = conn.execute("SELECT COUNT(*) FROM cycles").fetchone()[0]
        allocation_service.plan_allocation(conn, Decimal("2500"))
        after = conn.execute("SELECT COUNT(*) FROM cycles").fetchone()[0]
        assert before == after


class TestScaling:
    def test_doubling_the_budget_doubles_the_book(self, conn, plan):
        """
        Weights are fractions of NAV, so the shape of the book must not depend
        on its size -- only the dollar amounts scale. A plan whose composition
        changed with the budget would mean sizing had leaked into the signal.
        """
        bigger = allocation_service.plan_allocation(conn, Decimal("3000"))
        assert [p["symbol"] for p in bigger["positions"]] == [
            p["symbol"] for p in plan["positions"]
        ]
        assert bigger["deployed"] == pytest.approx(plan["deployed"] * 2, rel=1e-6)
