"""
Tests for domain/risk/rules.py and gate.py.

The gate tests matter most: they're checking the "never bypassable"
property ARCHITECTURE.md section 2 demands -- no matter what's proposed,
`RiskGate.evaluate()` must return a book that fits within every limit
(or, for the drawdown breaker, no new risk at all).

Most scenarios below seed the portfolio's *current* positions to already
match the weights under test, rather than starting from all-cash. That's
deliberate: starting from all-cash and asking for, say, a fresh 30%
allocation in one cycle also trips the 20%-of-NAV turnover cap (section
5.5) -- correctly, since deploying that much new capital in a single
cycle really is a turnover-cap violation, not just a sector-concentration
one. Seeding positions that already match the target isolates the rule
actually under test by making this cycle's turnover ~0. The dedicated
turnover tests below are the ones that deliberately create a current-vs-
target gap.
"""
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from invest_platform.domain.enums import ExecutionMode, RiskVerdict
from invest_platform.domain.models.portfolio import Portfolio
from invest_platform.domain.models.position import Position
from invest_platform.domain.risk.gate import RiskGate
from invest_platform.domain.risk.rules import (
    MAX_CYCLE_TURNOVER,
    MAX_GROSS_EXPOSURE,
    MAX_NET_EXPOSURE,
    MAX_SECTOR_CONCENTRATION,
    MAX_SHORT_BOOK,
    MAX_SINGLE_POSITION,
    RiskCheckInput,
)
from invest_platform.domain.value_objects import Money, Weight

NAV = Decimal("100000")
PRICE = Decimal("100")


def _portfolio_at_weights(weights: dict[str, str]) -> Portfolio:
    """
    A portfolio whose current holdings already sit at exactly `weights`
    (as a fraction of a $100,000 NAV, all priced at $100/share), so that
    proposing the same weights again this cycle produces ~0 turnover.
    """
    positions = tuple(
        Position(
            instrument_id=instrument_id,
            quantity=(Decimal(weight) * NAV) / PRICE,
            avg_cost=Money(PRICE),
        )
        for instrument_id, weight in weights.items()
    )
    committed = sum((Decimal(w) for w in weights.values()), Decimal("0"))
    cash = NAV * (Decimal("1") - committed)
    return Portfolio(
        id="p1", name="paper", mode=ExecutionMode.PAPER,
        cash_balance=Money(cash), positions=positions,
    )


def _input(weights: dict[str, str], *, sectors: dict[str, str] | None = None, **overrides) -> RiskCheckInput:
    portfolio = _portfolio_at_weights(weights)
    proposed = {i: Weight(Decimal(w)) for i, w in weights.items()}
    base = dict(
        portfolio=portfolio,
        prices={i: Money(PRICE) for i in weights},
        sectors=sectors or {i: "Technology" for i in weights},
        average_daily_volume={i: Decimal("1000000") for i in weights},
        peak_nav=Money(NAV),
        proposed_target_weights=proposed,
    )
    base.update(overrides)
    return RiskCheckInput(**base)


class TestIndividualRules:
    def test_within_all_limits_is_approved(self) -> None:
        result = RiskGate.evaluate(_input({"AAPL": "0.05"}))
        assert result.verdict == RiskVerdict.APPROVED
        assert result.breached_rules == ()
        assert result.target_weights_after_risk["AAPL"].value == Decimal("0.05")

    def test_single_position_over_cap_is_clipped(self) -> None:
        result = RiskGate.evaluate(_input({"AAPL": "0.20"}))
        assert result.verdict == RiskVerdict.CLIPPED
        assert "max_single_position" in result.breached_rules
        assert result.target_weights_after_risk["AAPL"].value == MAX_SINGLE_POSITION

    def test_sector_concentration_at_exactly_the_limit_is_approved(self) -> None:
        result = RiskGate.evaluate(_input({"A": "0.10", "B": "0.10", "C": "0.10"}))
        assert result.verdict == RiskVerdict.APPROVED
        for w in result.target_weights_after_risk.values():
            assert w.value == Decimal("0.10")

    def test_sector_concentration_over_cap_is_scaled_down(self) -> None:
        result = RiskGate.evaluate(_input({"A": "0.10", "B": "0.10", "C": "0.10", "D": "0.10"}))
        assert result.verdict == RiskVerdict.CLIPPED
        assert "max_sector_concentration" in result.breached_rules
        total_after = sum(abs(w.value) for w in result.target_weights_after_risk.values())
        assert total_after == MAX_SECTOR_CONCENTRATION

    def test_gross_exposure_over_cap_scales_whole_book(self) -> None:
        weights = {f"i{n}": "0.10" for n in range(20)}  # 20 x 10% = 200% gross
        sectors = {f"i{n}": f"sector{n}" for n in range(20)}
        result = RiskGate.evaluate(_input(weights, sectors=sectors))
        assert result.verdict == RiskVerdict.CLIPPED
        assert "max_gross_exposure" in result.breached_rules
        total_after = sum(abs(w.value) for w in result.target_weights_after_risk.values())
        assert total_after <= MAX_GROSS_EXPOSURE

    def test_net_exposure_over_cap_scales_whole_book(self) -> None:
        weights = {f"i{n}": "0.10" for n in range(15)}  # all long, 150% net
        sectors = {f"i{n}": f"sector{n}" for n in range(15)}
        result = RiskGate.evaluate(_input(weights, sectors=sectors))
        assert result.verdict == RiskVerdict.CLIPPED
        assert "max_net_exposure" in result.breached_rules
        net_after = sum(w.value for w in result.target_weights_after_risk.values())
        assert net_after <= MAX_NET_EXPOSURE

    def test_short_book_over_cap_scales_only_shorts(self) -> None:
        weights = {"long1": "0.10", "short1": "-0.10", "short2": "-0.10", "short3": "-0.10", "short4": "-0.10"}
        sectors = {"long1": "A", "short1": "B", "short2": "C", "short3": "D", "short4": "E"}
        result = RiskGate.evaluate(_input(weights, sectors=sectors))
        assert result.verdict == RiskVerdict.CLIPPED
        assert "max_short_book" in result.breached_rules
        assert result.target_weights_after_risk["long1"].value == Decimal("0.10")  # untouched
        short_total_after = sum(
            abs(w.value) for i, w in result.target_weights_after_risk.items() if w.value < 0
        )
        assert short_total_after == MAX_SHORT_BOOK

    def test_liquidity_missing_adv_clips_to_flat(self) -> None:
        result = RiskGate.evaluate(_input({"AAPL": "0.05"}, average_daily_volume={}))
        assert result.verdict == RiskVerdict.CLIPPED
        assert "liquidity" in result.breached_rules
        assert "AAPL" not in result.target_weights_after_risk

    def test_liquidity_thin_adv_clips_position(self) -> None:
        # 5% of ADV(=100 shares) x $100 price = $500 max notional out of a
        # $100,000 NAV -> max weight 0.005, far below the current 5%.
        result = RiskGate.evaluate(_input({"AAPL": "0.05"}, average_daily_volume={"AAPL": Decimal("100")}))
        assert result.verdict == RiskVerdict.CLIPPED
        assert "liquidity" in result.breached_rules
        assert result.target_weights_after_risk["AAPL"].value == Decimal("0.005")

    def test_drawdown_breach_halts_and_rejects(self) -> None:
        pos = Position(instrument_id="AAPL", quantity=Decimal("100"), avg_cost=Money(Decimal("100")))
        portfolio = Portfolio(
            id="p1", name="paper", mode=ExecutionMode.PAPER,
            cash_balance=Money(Decimal("0")), positions=(pos,),
        )
        prices = {"AAPL": Money(Decimal("80"))}  # NAV now 8000, was peak 10000 -> -20% drawdown
        inp = RiskCheckInput(
            portfolio=portfolio,
            prices=prices,
            sectors={"AAPL": "Technology"},
            average_daily_volume={"AAPL": Decimal("1000000")},
            peak_nav=Money(Decimal("10000")),
            proposed_target_weights={"AAPL": Weight(Decimal("0.5"))},
        )
        result = RiskGate.evaluate(inp)
        assert result.verdict == RiskVerdict.REJECTED
        assert "drawdown_circuit_breaker" in result.breached_rules
        # Book unchanged: still just the existing AAPL position's current weight (100%).
        assert result.target_weights_after_risk["AAPL"].value == Decimal("1")

    def test_turnover_cap_scales_the_trade_proportionally(self) -> None:
        """
        Four positions, each at 10% of NAV (right at, but not over, the
        single-position cap) in four different sectors, all *explicitly*
        proposed to close to flat (`Weight.zero()`, not simply omitted --
        an omitted instrument means "not touched this cycle, keep as is,"
        a different thing from "close it"; see `_full_book_weights`).
        Total requested turnover is 4 x 10% = 40%, double the 20%-of-NAV
        cap, so only half of each closure should be allowed through:
        0.10 -> 0.05, not 0.10 -> 0.
        """
        positions = tuple(
            Position(instrument_id=f"i{n}", quantity=Decimal("100"), avg_cost=Money(Decimal("100")))
            for n in range(4)
        )
        portfolio = Portfolio(
            id="p1", name="paper", mode=ExecutionMode.PAPER,
            cash_balance=Money(Decimal("60000")), positions=positions,
        )
        prices = {f"i{n}": Money(Decimal("100")) for n in range(4)}
        inp = RiskCheckInput(
            portfolio=portfolio,
            prices=prices,
            sectors={f"i{n}": f"sector{n}" for n in range(4)},
            average_daily_volume={f"i{n}": Decimal("1000000") for n in range(4)},
            peak_nav=Money(Decimal("100000")),
            proposed_target_weights={f"i{n}": Weight.zero() for n in range(4)},
        )
        result = RiskGate.evaluate(inp)
        assert result.verdict == RiskVerdict.CLIPPED
        assert "turnover_cap" in result.breached_rules
        for n in range(4):
            assert result.target_weights_after_risk[f"i{n}"].value == Decimal("0.05")

    def test_an_instrument_not_mentioned_in_the_proposal_is_left_alone(self) -> None:
        """The flip side of the test above: an instrument simply absent
        from `proposed_target_weights` means "the council didn't cover it
        this cycle," not "close it" -- its current weight carries forward
        unchanged and costs no turnover budget at all."""
        pos = Position(instrument_id="AAPL", quantity=Decimal("100"), avg_cost=Money(Decimal("100")))
        portfolio = Portfolio(
            id="p1", name="paper", mode=ExecutionMode.PAPER,
            cash_balance=Money(Decimal("90000")), positions=(pos,),
        )
        inp = RiskCheckInput(
            portfolio=portfolio,
            prices={"AAPL": Money(Decimal("100"))},
            sectors={"AAPL": "Technology"},
            average_daily_volume={"AAPL": Decimal("1000000")},
            peak_nav=Money(Decimal("100000")),
            proposed_target_weights={},
        )
        result = RiskGate.evaluate(inp)
        assert result.verdict == RiskVerdict.APPROVED
        assert result.target_weights_after_risk["AAPL"].value == Decimal("0.10")

    def test_turnover_so_far_today_reduces_the_remaining_budget(self) -> None:
        positions = (Position(instrument_id="i0", quantity=Decimal("100"), avg_cost=Money(Decimal("100"))),)
        portfolio = Portfolio(
            id="p1", name="paper", mode=ExecutionMode.PAPER,
            cash_balance=Money(Decimal("90000")), positions=positions,
        )
        prices = {"i0": Money(Decimal("100"))}
        inp = RiskCheckInput(
            portfolio=portfolio,
            prices=prices,
            sectors={"i0": "Technology"},
            average_daily_volume={"i0": Decimal("1000000")},
            peak_nav=Money(Decimal("100000")),
            proposed_target_weights={"i0": Weight.zero()},  # explicit close request
            turnover_so_far_today=Decimal("0.20"),  # budget already fully spent this cycle
        )
        result = RiskGate.evaluate(inp)
        assert result.verdict == RiskVerdict.CLIPPED
        # No budget left at all -> position is left exactly where it was.
        assert result.target_weights_after_risk["i0"].value == Decimal("0.10")


def test_evaluate_is_a_pure_function_no_shared_state() -> None:
    inp = _input({"AAPL": "0.05"})
    result1 = RiskGate.evaluate(inp)
    result2 = RiskGate.evaluate(inp)
    assert result1.target_weights_after_risk == result2.target_weights_after_risk
    assert result1.verdict == result2.verdict
