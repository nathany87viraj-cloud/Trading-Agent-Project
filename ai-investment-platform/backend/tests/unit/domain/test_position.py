from decimal import Decimal

import pytest

from invest_platform.domain.models.position import Position
from invest_platform.domain.value_objects import Money


def test_long_position_market_value_and_pnl() -> None:
    pos = Position(instrument_id="i1", quantity=Decimal("10"), avg_cost=Money(Decimal("100")))
    assert pos.is_long and not pos.is_short and not pos.is_flat
    assert pos.market_value(Money(Decimal("110"))) == Money(Decimal("1100"))
    assert pos.unrealized_pnl(Money(Decimal("110"))) == Money(Decimal("100"))


def test_short_position_market_value_and_pnl() -> None:
    pos = Position(instrument_id="i1", quantity=Decimal("-10"), avg_cost=Money(Decimal("100")))
    assert pos.is_short and not pos.is_long
    assert pos.market_value(Money(Decimal("110"))) == Money(Decimal("-1100"))
    # price rose above cost -> short loses money
    assert pos.unrealized_pnl(Money(Decimal("110"))) == Money(Decimal("-100"))
    # price fell below cost -> short makes money
    assert pos.unrealized_pnl(Money(Decimal("90"))) == Money(Decimal("100"))


def test_flat_position() -> None:
    pos = Position(instrument_id="i1", quantity=Decimal("0"), avg_cost=Money(Decimal("100")))
    assert pos.is_flat


def test_rejects_negative_avg_cost() -> None:
    with pytest.raises(ValueError, match="avg_cost"):
        Position(instrument_id="i1", quantity=Decimal("1"), avg_cost=Money(Decimal("-1")))


def test_rejects_non_money_avg_cost() -> None:
    with pytest.raises(TypeError, match="Money"):
        Position(instrument_id="i1", quantity=Decimal("1"), avg_cost=Decimal("100"))


def test_rejects_empty_instrument_id() -> None:
    with pytest.raises(ValueError, match="instrument_id"):
        Position(instrument_id="", quantity=Decimal("1"), avg_cost=Money(Decimal("1")))


def test_currency_mismatch_raises() -> None:
    pos = Position(instrument_id="i1", quantity=Decimal("1"), avg_cost=Money(Decimal("100"), "USD"))
    with pytest.raises(ValueError, match="currency"):
        pos.market_value(Money(Decimal("100"), "EUR"))
