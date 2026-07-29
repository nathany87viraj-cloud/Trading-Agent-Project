"""
Tests for services/execution_service.py.

The reconciliation tests are the ones that matter most for M3's exit
criterion (ARCHITECTURE.md section 8): "NAV and positions reconcile to
the cent." Because every number here is `Decimal`, "to the cent" is
checked with plain `==`, not an approximate comparison.
"""
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from invest_platform.domain.enums import ExecutionMode, OrderSide
from invest_platform.domain.models.portfolio import Portfolio
from invest_platform.domain.models.position import Position
from invest_platform.domain.value_objects import Bps, Money, Weight
from invest_platform.services.execution_service import execute_target_weights

AS_OF = datetime(2026, 7, 30, 13, 30, tzinfo=timezone.utc)
ZERO_COST = dict(slippage_bps=Bps(Decimal("0")), commission_bps=Bps(Decimal("0")))


def _flat_portfolio(cash: str = "100000") -> Portfolio:
    return Portfolio(id="p1", name="paper", mode=ExecutionMode.PAPER, cash_balance=Money(Decimal(cash)))


class TestZeroCostReconciliation:
    def test_opening_a_long_position_conserves_nav_exactly(self) -> None:
        portfolio = _flat_portfolio("100000")
        prices = {"AAPL": Money(Decimal("100"))}
        result = execute_target_weights(
            portfolio, {"AAPL": Weight(Decimal("0.5"))}, prices, AS_OF, **ZERO_COST
        )
        assert len(result.orders) == 1
        assert result.orders[0].side == OrderSide.BUY
        assert result.orders[0].quantity == Decimal("500")
        assert result.portfolio_after.cash_balance == Money(Decimal("50000"))
        assert result.portfolio_after.position_for("AAPL").quantity == Decimal("500")
        # Zero transaction cost -> NAV is bit-for-bit unchanged.
        assert result.portfolio_after.nav(prices) == portfolio.nav(prices)

    def test_closing_a_long_position_conserves_nav_exactly(self) -> None:
        pos = Position(instrument_id="AAPL", quantity=Decimal("500"), avg_cost=Money(Decimal("100")))
        portfolio = Portfolio(
            id="p1", name="paper", mode=ExecutionMode.PAPER,
            cash_balance=Money(Decimal("50000")), positions=(pos,),
        )
        prices = {"AAPL": Money(Decimal("100"))}
        result = execute_target_weights(portfolio, {}, prices, AS_OF, **ZERO_COST)
        assert result.orders[0].side == OrderSide.SELL
        assert result.portfolio_after.position_for("AAPL") is None
        assert result.portfolio_after.cash_balance == Money(Decimal("100000"))
        assert result.portfolio_after.nav(prices) == portfolio.nav(prices)


class TestRealisticCostsReduceNavByExactlyTheCost:
    def test_slippage_and_commission_reduce_nav_by_the_exact_amount(self) -> None:
        portfolio = _flat_portfolio("100000")
        prices = {"AAPL": Money(Decimal("100"))}
        slippage = Bps(Decimal("5"))  # 0.05%
        commission = Bps(Decimal("1"))  # 0.01%
        result = execute_target_weights(
            portfolio,
            {"AAPL": Weight(Decimal("0.5"))},
            prices,
            AS_OF,
            slippage_bps=slippage,
            commission_bps=commission,
        )
        fill = result.fills[0]
        # fill price = 100 * 1.0005 = 100.05
        assert fill.price == Money(Decimal("100.05"))
        # gross = 500 * 100.05 = 50025; commission = 50025 * 0.0001 = 5.0025
        assert fill.gross_amount == Money(Decimal("50025.00"))
        assert fill.commission == Money(Decimal("5.0025"))

        nav_before = portfolio.nav(prices)
        nav_after = result.portfolio_after.nav(prices)
        # Position is marked at the *unslipped* market price (100), so the
        # entire NAV delta is exactly the slippage + commission paid:
        # 500 shares x $100 x 0.05% slippage = $25, plus $5.0025 commission.
        slippage_cost = prices["AAPL"] * Decimal("500") * Decimal("0.0005")
        expected_cost = slippage_cost + fill.commission
        assert nav_before - nav_after == expected_cost


class TestSellVsShortResolution:
    def test_crossing_from_long_to_short_produces_two_orders(self) -> None:
        pos = Position(instrument_id="AAPL", quantity=Decimal("100"), avg_cost=Money(Decimal("100")))
        portfolio = Portfolio(
            id="p1", name="paper", mode=ExecutionMode.PAPER,
            cash_balance=Money(Decimal("0")), positions=(pos,),
        )
        prices = {"AAPL": Money(Decimal("100"))}
        # Target -50 shares: close 100 long, open 50 short.
        result = execute_target_weights(
            portfolio, {"AAPL": Weight(Decimal("-0.5"))}, prices, AS_OF, **ZERO_COST
        )
        sides = [o.side for o in result.orders]
        assert sides == [OrderSide.SELL, OrderSide.SELL_SHORT]
        assert result.orders[0].quantity == Decimal("100")
        final_position = result.portfolio_after.position_for("AAPL")
        assert final_position.quantity == Decimal("-50")
        # New short leg's cost basis resets to the fill price, not the old long's.
        assert final_position.avg_cost == Money(Decimal("100"))

    def test_crossing_from_short_to_long_produces_two_orders(self) -> None:
        pos = Position(instrument_id="AAPL", quantity=Decimal("-100"), avg_cost=Money(Decimal("100")))
        portfolio = Portfolio(
            id="p1", name="paper", mode=ExecutionMode.PAPER,
            cash_balance=Money(Decimal("20000")), positions=(pos,),
        )
        prices = {"AAPL": Money(Decimal("100"))}
        result = execute_target_weights(
            portfolio, {"AAPL": Weight(Decimal("0.5"))}, prices, AS_OF, **ZERO_COST
        )
        sides = [o.side for o in result.orders]
        assert sides == [OrderSide.BUY_TO_COVER, OrderSide.BUY]
        assert result.portfolio_after.position_for("AAPL").is_long

    def test_adding_to_an_existing_long_averages_cost(self) -> None:
        pos = Position(instrument_id="AAPL", quantity=Decimal("100"), avg_cost=Money(Decimal("100")))
        portfolio = Portfolio(
            id="p1", name="paper", mode=ExecutionMode.PAPER,
            cash_balance=Money(Decimal("20000")), positions=(pos,),
        )
        prices = {"AAPL": Money(Decimal("120"))}
        # Target weight implies buying more at the current $120 price.
        nav = portfolio.nav(prices)  # 20000 + 100*120 = 32000
        target_weight = Weight(Decimal("30000") / nav.amount)  # ~93.75% -> 250 shares total
        result = execute_target_weights(portfolio, {"AAPL": target_weight}, prices, AS_OF, **ZERO_COST)
        final = result.portfolio_after.position_for("AAPL")
        assert final.quantity == Decimal("250")
        # weighted avg: (100*100 + 150*120) / 250 = (10000+18000)/250 = 112
        assert final.avg_cost == Money(Decimal("112"))

    def test_partial_reduction_keeps_original_cost_basis(self) -> None:
        pos = Position(instrument_id="AAPL", quantity=Decimal("100"), avg_cost=Money(Decimal("100")))
        portfolio = Portfolio(
            id="p1", name="paper", mode=ExecutionMode.PAPER,
            cash_balance=Money(Decimal("0")), positions=(pos,),
        )
        prices = {"AAPL": Money(Decimal("150"))}
        result = execute_target_weights(
            portfolio, {"AAPL": Weight(Decimal("0.5"))}, prices, AS_OF, **ZERO_COST
        )
        final = result.portfolio_after.position_for("AAPL")
        assert final.quantity == Decimal("50")
        assert final.avg_cost == Money(Decimal("100"))  # unchanged by the partial sale


def test_no_op_when_already_at_target() -> None:
    pos = Position(instrument_id="AAPL", quantity=Decimal("500"), avg_cost=Money(Decimal("100")))
    portfolio = Portfolio(
        id="p1", name="paper", mode=ExecutionMode.PAPER,
        cash_balance=Money(Decimal("50000")), positions=(pos,),
    )
    prices = {"AAPL": Money(Decimal("100"))}
    result = execute_target_weights(portfolio, {"AAPL": Weight(Decimal("0.5"))}, prices, AS_OF, **ZERO_COST)
    assert result.orders == ()
    assert result.fills == ()
    assert result.portfolio_after == portfolio


def test_live_mode_raises_not_implemented() -> None:
    portfolio = Portfolio(
        id="p1", name="live", mode=ExecutionMode.LIVE, cash_balance=Money(Decimal("1000"))
    )
    with pytest.raises(NotImplementedError, match="paper trading only"):
        execute_target_weights(portfolio, {}, {}, AS_OF)


def test_naive_as_of_rejected() -> None:
    portfolio = _flat_portfolio()
    with pytest.raises(ValueError, match="timezone-aware"):
        execute_target_weights(portfolio, {}, {}, datetime(2026, 7, 30))


def test_missing_price_for_nonzero_target_raises() -> None:
    portfolio = _flat_portfolio()
    with pytest.raises(KeyError):
        execute_target_weights(portfolio, {"AAPL": Weight(Decimal("0.1"))}, {}, AS_OF)
