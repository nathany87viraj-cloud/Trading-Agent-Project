"""
Tests for value_objects.py.

Two things matter most here, because they're the two guarantees these
types exist to provide: (1) `float` is rejected outright wherever money-
or weight-like precision matters, and (2) invalid ranges/currency mixes
raise immediately at construction rather than producing a silently wrong
number three layers downstream.
"""
from decimal import Decimal

import pytest

from invest_platform.domain.value_objects import Bps, Money, Ticker, Weight


class TestMoney:
    def test_accepts_decimal_int_and_str(self) -> None:
        assert Money(Decimal("10.50")).amount == Decimal("10.50")
        assert Money(10).amount == Decimal("10")
        assert Money("10.50").amount == Decimal("10.50")

    def test_rejects_float(self) -> None:
        with pytest.raises(TypeError, match="float"):
            Money(10.5)

    def test_normalizes_currency_case(self) -> None:
        assert Money(Decimal("1"), "usd").currency == "USD"

    def test_rejects_invalid_currency_code(self) -> None:
        with pytest.raises(ValueError, match="3-letter"):
            Money(Decimal("1"), "US")

    def test_addition_and_subtraction_same_currency(self) -> None:
        a = Money(Decimal("10"), "USD")
        b = Money(Decimal("3"), "USD")
        assert (a + b).amount == Decimal("13")
        assert (a - b).amount == Decimal("7")

    def test_addition_across_currencies_raises(self) -> None:
        with pytest.raises(ValueError, match="USD"):
            Money(Decimal("10"), "USD") + Money(Decimal("10"), "EUR")

    def test_comparison_across_currencies_raises(self) -> None:
        with pytest.raises(ValueError):
            _ = Money(Decimal("10"), "USD") < Money(Decimal("10"), "EUR")

    def test_ordering_within_same_currency(self) -> None:
        assert Money(Decimal("5"), "USD") < Money(Decimal("10"), "USD")
        assert Money(Decimal("10"), "USD") >= Money(Decimal("10"), "USD")

    def test_equality_across_currencies_is_false_not_an_error(self) -> None:
        assert Money(Decimal("10"), "USD") != Money(Decimal("10"), "EUR")

    def test_multiplication_by_scalar(self) -> None:
        assert (Money(Decimal("2.50")) * 4).amount == Decimal("10.00")

    def test_negation_and_is_negative(self) -> None:
        m = Money(Decimal("5"))
        assert (-m).amount == Decimal("-5")
        assert (-m).is_negative
        assert not m.is_negative

    def test_zero_factory(self) -> None:
        assert Money.zero("EUR") == Money(Decimal("0"), "EUR")
        assert Money.zero().is_zero


class TestWeight:
    def test_accepts_values_within_bounds(self) -> None:
        assert Weight(Decimal("0.05")).value == Decimal("0.05")
        assert Weight(Decimal("-1")).value == Decimal("-1")
        assert Weight(Decimal("1")).value == Decimal("1")

    def test_rejects_out_of_bounds(self) -> None:
        with pytest.raises(ValueError, match=r"\[-1, 1\]"):
            Weight(Decimal("1.01"))
        with pytest.raises(ValueError, match=r"\[-1, 1\]"):
            Weight(Decimal("-1.01"))

    def test_rejects_float(self) -> None:
        with pytest.raises(TypeError, match="float"):
            Weight(0.05)

    def test_direction_helpers(self) -> None:
        assert Weight(Decimal("0.1")).is_long
        assert Weight(Decimal("-0.1")).is_short
        assert Weight.zero().is_zero
        assert not Weight(Decimal("0.1")).is_short

    def test_arithmetic(self) -> None:
        a = Weight(Decimal("0.3"))
        b = Weight(Decimal("0.2"))
        assert (a + b).value == Decimal("0.5")
        assert (a - b).value == Decimal("0.1")
        assert (-a).value == Decimal("-0.3")
        assert abs(Weight(Decimal("-0.4"))).value == Decimal("0.4")

    def test_as_percent(self) -> None:
        assert Weight(Decimal("0.05")).as_percent == Decimal("5.00")


class TestBps:
    def test_as_fraction(self) -> None:
        assert Bps(Decimal("100")).as_fraction == Decimal("0.01")

    def test_from_fraction(self) -> None:
        assert Bps.from_fraction(Decimal("0.02")).value == Decimal("200")

    def test_rejects_float(self) -> None:
        with pytest.raises(TypeError, match="float"):
            Bps(5.0)

    def test_ordering(self) -> None:
        assert Bps(Decimal("50")) < Bps(Decimal("100"))


class TestTicker:
    def test_normalizes_case_and_whitespace(self) -> None:
        t = Ticker(" aapl ", " nasdaq ")
        assert t.symbol == "AAPL"
        assert t.exchange == "NASDAQ"

    def test_canonical_form(self) -> None:
        assert Ticker("AAPL", "NASDAQ").canonical == "AAPL:NASDAQ"
        assert str(Ticker("AAPL", "NASDAQ")) == "AAPL:NASDAQ"

    def test_equality_is_case_insensitive(self) -> None:
        assert Ticker("aapl", "nasdaq") == Ticker("AAPL", "NASDAQ")

    def test_rejects_empty_symbol_or_exchange(self) -> None:
        with pytest.raises(ValueError, match="symbol"):
            Ticker("  ", "NASDAQ")
        with pytest.raises(ValueError, match="exchange"):
            Ticker("AAPL", "  ")
