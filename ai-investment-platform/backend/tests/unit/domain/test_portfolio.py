from decimal import Decimal

import pytest

from invest_platform.domain.enums import ExecutionMode
from invest_platform.domain.models.portfolio import Portfolio
from invest_platform.domain.models.position import Position
from invest_platform.domain.value_objects import Money


def _portfolio(**overrides) -> Portfolio:
    base = dict(
        id="p1",
        name="paper",
        mode=ExecutionMode.PAPER,
        cash_balance=Money(Decimal("10000")),
        positions=(),
    )
    base.update(overrides)
    return Portfolio(**base)


class TestConstruction:
    def test_rejects_cash_currency_mismatch(self) -> None:
        with pytest.raises(ValueError, match="currency"):
            _portfolio(cash_balance=Money(Decimal("1"), "EUR"), base_currency="USD")

    def test_rejects_duplicate_positions(self) -> None:
        pos = Position(instrument_id="i1", quantity=Decimal("1"), avg_cost=Money(Decimal("10")))
        with pytest.raises(ValueError, match="duplicate"):
            _portfolio(positions=(pos, pos))

    def test_rejects_position_currency_mismatch(self) -> None:
        pos = Position(instrument_id="i1", quantity=Decimal("1"), avg_cost=Money(Decimal("10"), "EUR"))
        with pytest.raises(ValueError, match="currency"):
            _portfolio(positions=(pos,))


class TestValuation:
    def test_nav_with_no_positions_is_cash(self) -> None:
        p = _portfolio()
        assert p.nav({}) == Money(Decimal("10000"))

    def test_nav_with_long_position(self) -> None:
        pos = Position(instrument_id="i1", quantity=Decimal("10"), avg_cost=Money(Decimal("50")))
        p = _portfolio(cash_balance=Money(Decimal("5000")), positions=(pos,))
        prices = {"i1": Money(Decimal("60"))}
        assert p.net_market_value(prices) == Money(Decimal("600"))
        assert p.nav(prices) == Money(Decimal("5600"))

    def test_gross_vs_net_with_long_and_short(self) -> None:
        long_pos = Position(instrument_id="long", quantity=Decimal("10"), avg_cost=Money(Decimal("50")))
        short_pos = Position(instrument_id="short", quantity=Decimal("-5"), avg_cost=Money(Decimal("20")))
        p = _portfolio(cash_balance=Money(Decimal("1000")), positions=(long_pos, short_pos))
        prices = {"long": Money(Decimal("50")), "short": Money(Decimal("20"))}
        # long: +500, short: -100 -> net = 400, gross = 500 + 100 = 600
        assert p.net_market_value(prices) == Money(Decimal("400"))
        assert p.gross_market_value(prices) == Money(Decimal("600"))

    def test_missing_price_raises(self) -> None:
        pos = Position(instrument_id="i1", quantity=Decimal("10"), avg_cost=Money(Decimal("50")))
        p = _portfolio(positions=(pos,))
        with pytest.raises(KeyError):
            p.nav({})


class TestFunctionalUpdates:
    def test_with_position_adds_new_position(self) -> None:
        p = _portfolio()
        pos = Position(instrument_id="i1", quantity=Decimal("10"), avg_cost=Money(Decimal("50")))
        p2 = p.with_position(pos)
        assert p.positions == ()  # original untouched
        assert p2.position_for("i1") == pos

    def test_with_position_replaces_existing(self) -> None:
        pos1 = Position(instrument_id="i1", quantity=Decimal("10"), avg_cost=Money(Decimal("50")))
        pos2 = Position(instrument_id="i1", quantity=Decimal("20"), avg_cost=Money(Decimal("55")))
        p = _portfolio(positions=(pos1,)).with_position(pos2)
        assert len(p.positions) == 1
        assert p.position_for("i1") == pos2

    def test_with_position_flat_removes_it(self) -> None:
        pos = Position(instrument_id="i1", quantity=Decimal("10"), avg_cost=Money(Decimal("50")))
        flat = Position(instrument_id="i1", quantity=Decimal("0"), avg_cost=Money(Decimal("50")))
        p = _portfolio(positions=(pos,)).with_position(flat)
        assert p.position_for("i1") is None

    def test_with_cash(self) -> None:
        p = _portfolio().with_cash(Money(Decimal("5000")))
        assert p.cash_balance == Money(Decimal("5000"))
