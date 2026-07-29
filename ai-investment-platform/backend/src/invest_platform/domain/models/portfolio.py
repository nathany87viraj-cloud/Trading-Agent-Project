"""
Portfolio -- the current book: cash plus a set of open positions, all in
one base currency (ARCHITECTURE.md section 7.4's `portfolios` +
`positions` tables).

Like `Position`, a `Portfolio` doesn't carry live market prices -- NAV and
exposure are functions of a portfolio *and* a price map, not properties of
the portfolio alone, since prices change continuously and a portfolio's
holdings don't. Every method that needs "what is this worth right now"
takes `prices: dict[str, Money]` rather than reaching for a market data
call itself (there is no such call available to make -- `domain/` has no
I/O).

`with_position()` and `with_cash()` are the only way to change a
`Portfolio` -- it's frozen, so applying a fill means building a new
`Portfolio`, not mutating this one. That immutability is what makes a
`DecisionCycle`'s full-cycle replay (a later milestone) trustworthy: the
`Portfolio` as it existed before a cycle's execution step is still sitting
there, unchanged, for as long as anything holds a reference to it.

Zero I/O, zero external imports beyond sibling `domain/` modules, per
`domain/`'s one rule (ARCHITECTURE.md section 4).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from invest_platform.domain.enums import ExecutionMode
from invest_platform.domain.models.position import Position
from invest_platform.domain.value_objects import Money


@dataclass(frozen=True)
class Portfolio:
    id: str
    name: str
    mode: ExecutionMode
    cash_balance: Money
    base_currency: str = "USD"
    positions: tuple[Position, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("id must not be empty")
        if not self.name:
            raise ValueError("name must not be empty")

        base_currency = self.base_currency.strip().upper()
        if len(base_currency) != 3 or not base_currency.isalpha():
            raise ValueError(f"base_currency must be a 3-letter ISO 4217 code, got {self.base_currency!r}")
        object.__setattr__(self, "base_currency", base_currency)

        if self.cash_balance.currency != base_currency:
            raise ValueError(
                f"cash_balance currency {self.cash_balance.currency} does not match "
                f"base_currency {base_currency}"
            )

        seen: set[str] = set()
        for position in self.positions:
            if position.instrument_id in seen:
                raise ValueError(
                    f"duplicate position for instrument_id={position.instrument_id!r} -- "
                    f"a portfolio may hold at most one Position per instrument"
                )
            seen.add(position.instrument_id)
            if position.avg_cost.currency != base_currency:
                raise ValueError(
                    f"position {position.instrument_id!r} avg_cost currency "
                    f"{position.avg_cost.currency} does not match base_currency {base_currency}"
                )

    def position_for(self, instrument_id: str) -> Position | None:
        for position in self.positions:
            if position.instrument_id == instrument_id:
                return position
        return None

    def _price_for(self, instrument_id: str, prices: dict[str, Money]) -> Money:
        price = prices.get(instrument_id)
        if price is None:
            raise KeyError(f"no price supplied for instrument_id={instrument_id!r}")
        return price

    def net_market_value(self, prices: dict[str, Money]) -> Money:
        """
        Signed sum of every position's market value -- longs add,
        shorts subtract. This *is* net exposure in currency terms; the
        risk gate (a later milestone) divides it by NAV to get the
        net-exposure fraction that section 5.5's +/-100% rule checks.
        """
        total = Money.zero(self.base_currency)
        for position in self.positions:
            if position.is_flat:
                continue
            price = self._price_for(position.instrument_id, prices)
            total = total + position.market_value(price)
        return total

    def gross_market_value(self, prices: dict[str, Money]) -> Money:
        """Sum of the *absolute* value of every position -- a long and an
        equally-sized short both add to gross exposure instead of
        canceling out, unlike `net_market_value`."""
        total = Money.zero(self.base_currency)
        for position in self.positions:
            if position.is_flat:
                continue
            price = self._price_for(position.instrument_id, prices)
            market_value = position.market_value(price)
            total = total + Money(abs(market_value.amount), market_value.currency)
        return total

    def nav(self, prices: dict[str, Money]) -> Money:
        """Net asset value: cash plus the signed value of every position."""
        return self.cash_balance + self.net_market_value(prices)

    def with_position(self, position: Position) -> Portfolio:
        """
        A new `Portfolio` with `position` inserted, or replacing the
        existing position for the same instrument. A flat (zero-quantity)
        position is treated as closed and dropped rather than stored --
        `positions` only ever holds genuinely open positions, matching
        the table's real-world contents (a closed position isn't a row).
        """
        others = tuple(p for p in self.positions if p.instrument_id != position.instrument_id)
        new_positions = others if position.is_flat else others + (position,)
        return Portfolio(
            id=self.id,
            name=self.name,
            mode=self.mode,
            cash_balance=self.cash_balance,
            base_currency=self.base_currency,
            positions=new_positions,
        )

    def with_cash(self, new_cash: Money) -> Portfolio:
        return Portfolio(
            id=self.id,
            name=self.name,
            mode=self.mode,
            cash_balance=new_cash,
            base_currency=self.base_currency,
            positions=self.positions,
        )
