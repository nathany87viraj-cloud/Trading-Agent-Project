from datetime import datetime, timezone
from decimal import Decimal

import pytest

from invest_platform.domain.enums import OrderSide, OrderStatus, OrderType
from invest_platform.domain.models.order import Fill, Order
from invest_platform.domain.value_objects import Bps, Money

AS_OF = datetime(2026, 7, 29, 14, 30, tzinfo=timezone.utc)


class TestOrder:
    def test_valid_market_order(self) -> None:
        order = Order(instrument_id="i1", side=OrderSide.BUY, quantity=Decimal("10"))
        assert order.status == OrderStatus.PENDING
        assert order.order_type == OrderType.MARKET

    def test_rejects_non_positive_quantity(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            Order(instrument_id="i1", side=OrderSide.BUY, quantity=Decimal("0"))
        with pytest.raises(ValueError, match="positive"):
            Order(instrument_id="i1", side=OrderSide.BUY, quantity=Decimal("-5"))

    def test_limit_order_requires_limit_price(self) -> None:
        with pytest.raises(ValueError, match="limit_price"):
            Order(instrument_id="i1", side=OrderSide.BUY, quantity=Decimal("1"), order_type=OrderType.LIMIT)

    def test_market_order_rejects_limit_price(self) -> None:
        with pytest.raises(ValueError, match="limit_price"):
            Order(
                instrument_id="i1",
                side=OrderSide.BUY,
                quantity=Decimal("1"),
                order_type=OrderType.MARKET,
                limit_price=Money(Decimal("10")),
            )


class TestFill:
    def _order(self, side: OrderSide = OrderSide.BUY, qty: str = "10") -> Order:
        return Order(instrument_id="i1", side=side, quantity=Decimal(qty))

    def test_fill_cannot_exceed_order_quantity(self) -> None:
        order = self._order(qty="10")
        with pytest.raises(ValueError, match="cannot exceed"):
            Fill(
                order=order,
                quantity=Decimal("11"),
                price=Money(Decimal("100")),
                commission=Money(Decimal("1")),
                filled_at=AS_OF,
            )

    def test_naive_filled_at_rejected(self) -> None:
        order = self._order()
        with pytest.raises(ValueError, match="timezone-aware"):
            Fill(
                order=order,
                quantity=Decimal("10"),
                price=Money(Decimal("100")),
                commission=Money(Decimal("1")),
                filled_at=datetime(2026, 7, 29),
            )

    def test_buy_net_amount_adds_commission(self) -> None:
        order = self._order(side=OrderSide.BUY, qty="10")
        fill = Fill(
            order=order,
            quantity=Decimal("10"),
            price=Money(Decimal("100")),
            commission=Money(Decimal("5")),
            filled_at=AS_OF,
        )
        assert fill.gross_amount == Money(Decimal("1000"))
        assert fill.net_amount == Money(Decimal("1005"))
        assert fill.cash_delta == Money(Decimal("-1005"))

    def test_sell_net_amount_subtracts_commission(self) -> None:
        order = self._order(side=OrderSide.SELL, qty="10")
        fill = Fill(
            order=order,
            quantity=Decimal("10"),
            price=Money(Decimal("100")),
            commission=Money(Decimal("5")),
            filled_at=AS_OF,
        )
        assert fill.net_amount == Money(Decimal("995"))
        assert fill.cash_delta == Money(Decimal("995"))

    def test_negative_commission_rejected(self) -> None:
        order = self._order()
        with pytest.raises(ValueError, match="commission"):
            Fill(
                order=order,
                quantity=Decimal("10"),
                price=Money(Decimal("100")),
                commission=Money(Decimal("-1")),
                filled_at=AS_OF,
            )
