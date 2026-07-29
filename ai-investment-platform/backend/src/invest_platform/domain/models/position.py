"""
Position -- one instrument's current holding within a portfolio.

Mirrors ARCHITECTURE.md section 7.4's `positions` table: `quantity` is
signed (negative = short), and `avg_cost` is the average price paid per
unit, not the current market value. Getting the current value or P&L out
of a `Position` requires a current market price, which this object does
not carry -- prices are a live, external fact, not part of "what this
holding is," so `market_value()` and `unrealized_pnl()` take a `Money`
argument rather than fetching one.

Zero I/O, zero external imports beyond sibling `domain/` modules
(`value_objects.Money`), per `domain/`'s one rule (ARCHITECTURE.md
section 4).
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from invest_platform.domain.value_objects import Money, to_decimal


@dataclass(frozen=True)
class Position:
    """
    `quantity` is a share/unit count, not a currency amount, and can be
    negative to represent a short. `avg_cost` is always non-negative --
    it's a per-unit price, and a negative price paid per share isn't a
    sensible cost basis regardless of whether the position itself is long
    or short.
    """

    instrument_id: str
    quantity: Decimal
    avg_cost: Money

    def __post_init__(self) -> None:
        if not self.instrument_id:
            raise ValueError("instrument_id must not be empty")
        object.__setattr__(self, "quantity", to_decimal(self.quantity, field_name="Position.quantity"))
        if not isinstance(self.avg_cost, Money):
            raise TypeError(f"Position.avg_cost must be a Money, got {type(self.avg_cost).__name__}")
        if self.avg_cost.is_negative:
            raise ValueError(f"avg_cost must not be negative, got {self.avg_cost}")

    @property
    def is_long(self) -> bool:
        return self.quantity > 0

    @property
    def is_short(self) -> bool:
        return self.quantity < 0

    @property
    def is_flat(self) -> bool:
        return self.quantity == 0

    def market_value(self, price: Money) -> Money:
        """
        Signed current value of this holding at `price`: positive for a
        long, negative for a short (a short is a liability, and summing
        signed market values across a book is exactly how
        `Portfolio.net_exposure` (a later milestone's math) is meant to
        work).
        """
        if price.currency != self.avg_cost.currency:
            raise ValueError(
                f"price currency {price.currency} does not match "
                f"avg_cost currency {self.avg_cost.currency}"
            )
        return price * self.quantity

    def unrealized_pnl(self, price: Money) -> Money:
        """(current price - avg cost) x quantity. Correctly comes out
        negative for a short position when price has risen above cost,
        because `quantity` is negative for a short."""
        if price.currency != self.avg_cost.currency:
            raise ValueError(
                f"price currency {price.currency} does not match "
                f"avg_cost currency {self.avg_cost.currency}"
            )
        return (price - self.avg_cost) * self.quantity
