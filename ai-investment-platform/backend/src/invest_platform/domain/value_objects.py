"""
Value objects -- small, immutable, self-validating wrappers around raw
numbers that would otherwise be easy to misuse.

ARCHITECTURE.md section 3.3 has exactly one line item marked "this is not
a trade-off": money is `Decimal`, never `float`, because float arithmetic
on currency silently loses cents. That rule is easy to state and easy to
violate by accident the moment a `float` from some library sneaks into an
otherwise-careful codebase. `Money` below enforces it at construction time
-- passing a `float` raises immediately, with a message that says what to
do instead -- so the rule is a runtime guarantee, not just a convention
someone has to remember. `Weight` and `Bps` apply the same discipline to
the other two numeric quantities that flow through this system
(portfolio fractions and basis points), because both are just as capable
of silently corrupting a P&L calculation if a float sneaks in.

`Ticker` is a different kind of value object -- not a validated number but
a validated *identity* (symbol + exchange). It exists separately from the
`Instrument` entity in `models/instrument.py`: `Instrument` is a full
described thing with a database identity and descriptive fields (sector,
listing dates, ...); `Ticker` is just "which instrument," used as a
lightweight key wherever code needs to refer to an instrument without
carrying the rest of its data around.

Zero I/O, zero external imports -- everything here is standard library
only, per `domain/`'s one rule (ARCHITECTURE.md section 4).
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

Numeric = Decimal | int | str


def to_decimal(value: Numeric, *, field_name: str) -> Decimal:
    """
    Convert an int/str/Decimal to Decimal, rejecting float outright.

    `isinstance(value, float)` has to be checked before anything else --
    `Decimal(str(some_float))` would "work" but silently launders a value
    that may already have lost precision the moment it became a float in
    the first place. Refusing at the door is the whole point.

    Public (not `_`-prefixed) because other domain modules -- e.g.
    `models.recommendation` for `conviction`/`confidence` -- need the same
    guarantee for their own Decimal-backed fields, without duplicating the
    check.
    """
    if isinstance(value, float):
        raise TypeError(
            f"{field_name} must never be constructed from a float "
            f"(got {value!r}) -- float arithmetic on money/weights loses "
            f"precision silently. Use a Decimal or a str/int literal "
            f"instead, e.g. Decimal('19.99') or '19.99'."
        )
    if isinstance(value, Decimal):
        return value
    # int or str at this point -- both convert exactly.
    return Decimal(str(value))


@dataclass(frozen=True)
class Money:
    """
    An exact monetary amount in a specific currency.

    Deliberately refuses to mix currencies in arithmetic or comparisons --
    `Money(Decimal(10), "USD") + Money(Decimal(10), "EUR")` raises rather
    than silently adding two unrelated numbers together.
    """

    amount: Decimal
    currency: str = "USD"

    def __post_init__(self) -> None:
        object.__setattr__(self, "amount", to_decimal(self.amount, field_name="Money.amount"))
        currency = self.currency.strip().upper()
        if len(currency) != 3 or not currency.isalpha():
            raise ValueError(f"currency must be a 3-letter ISO 4217 code, got {self.currency!r}")
        object.__setattr__(self, "currency", currency)

    @classmethod
    def zero(cls, currency: str = "USD") -> Money:
        return cls(Decimal("0"), currency)

    def _check_same_currency(self, other: Money) -> None:
        if self.currency != other.currency:
            raise ValueError(f"cannot combine {self.currency} and {other.currency} amounts")

    def __add__(self, other: Money) -> Money:
        self._check_same_currency(other)
        return Money(self.amount + other.amount, self.currency)

    def __sub__(self, other: Money) -> Money:
        self._check_same_currency(other)
        return Money(self.amount - other.amount, self.currency)

    def __neg__(self) -> Money:
        return Money(-self.amount, self.currency)

    def __mul__(self, scalar: Numeric) -> Money:
        factor = to_decimal(scalar, field_name="scalar")
        return Money(self.amount * factor, self.currency)

    __rmul__ = __mul__

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Money):
            return NotImplemented
        return self.currency == other.currency and self.amount == other.amount

    def __hash__(self) -> int:
        return hash((self.amount, self.currency))

    def __lt__(self, other: Money) -> bool:
        self._check_same_currency(other)
        return self.amount < other.amount

    def __le__(self, other: Money) -> bool:
        self._check_same_currency(other)
        return self.amount <= other.amount

    def __gt__(self, other: Money) -> bool:
        self._check_same_currency(other)
        return self.amount > other.amount

    def __ge__(self, other: Money) -> bool:
        self._check_same_currency(other)
        return self.amount >= other.amount

    @property
    def is_zero(self) -> bool:
        return self.amount == 0

    @property
    def is_negative(self) -> bool:
        return self.amount < 0

    def __str__(self) -> str:
        return f"{self.amount} {self.currency}"


@dataclass(frozen=True)
class Weight:
    """
    A signed fraction of portfolio NAV, e.g. `Weight("0.05")` = 5% of NAV
    long, `Weight("-0.03")` = 3% of NAV short.

    Bounded to [-1, 1] -- +/-100% of NAV -- which is the widest a *net*
    exposure figure can sensibly be in this system (the actual, tighter
    per-position and per-sector caps in ARCHITECTURE.md section 5.5 are
    business rules enforced by the risk gate in a later milestone, not a
    property of the type itself). A single agent's `target_weight` is
    additionally constrained to 0.0-0.10 by
    `models.recommendation.AgentRecommendation`, which is a narrower,
    context-specific rule layered on top of this general-purpose type.
    """

    value: Decimal

    def __post_init__(self) -> None:
        value = to_decimal(self.value, field_name="Weight.value")
        if not (Decimal("-1") <= value <= Decimal("1")):
            raise ValueError(f"Weight must be within [-1, 1] (fraction of NAV), got {value}")
        object.__setattr__(self, "value", value)

    @classmethod
    def zero(cls) -> Weight:
        return cls(Decimal("0"))

    @property
    def as_percent(self) -> Decimal:
        return self.value * Decimal("100")

    @property
    def is_zero(self) -> bool:
        return self.value == 0

    @property
    def is_long(self) -> bool:
        return self.value > 0

    @property
    def is_short(self) -> bool:
        return self.value < 0

    def __add__(self, other: Weight) -> Weight:
        return Weight(self.value + other.value)

    def __sub__(self, other: Weight) -> Weight:
        return Weight(self.value - other.value)

    def __neg__(self) -> Weight:
        return Weight(-self.value)

    def __abs__(self) -> Weight:
        return Weight(abs(self.value))

    def __lt__(self, other: Weight) -> bool:
        return self.value < other.value

    def __le__(self, other: Weight) -> bool:
        return self.value <= other.value

    def __gt__(self, other: Weight) -> bool:
        return self.value > other.value

    def __ge__(self, other: Weight) -> bool:
        return self.value >= other.value

    def __str__(self) -> str:
        return f"{self.as_percent}%"


@dataclass(frozen=True)
class Bps:
    """
    A quantity expressed in basis points (1 bps = 0.01% = 0.0001 as a
    fraction). Used for things like modeled slippage and the per-cycle
    turnover cap (ARCHITECTURE.md section 5.5), which are conventionally
    quoted in bps rather than raw fractions.
    """

    value: Decimal

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", to_decimal(self.value, field_name="Bps.value"))

    @classmethod
    def from_fraction(cls, fraction: Numeric) -> Bps:
        return cls(to_decimal(fraction, field_name="fraction") * Decimal("10000"))

    @property
    def as_fraction(self) -> Decimal:
        return self.value / Decimal("10000")

    def __add__(self, other: Bps) -> Bps:
        return Bps(self.value + other.value)

    def __neg__(self) -> Bps:
        return Bps(-self.value)

    def __lt__(self, other: Bps) -> bool:
        return self.value < other.value

    def __le__(self, other: Bps) -> bool:
        return self.value <= other.value

    def __gt__(self, other: Bps) -> bool:
        return self.value > other.value

    def __ge__(self, other: Bps) -> bool:
        return self.value >= other.value

    def __str__(self) -> str:
        return f"{self.value} bps"


@dataclass(frozen=True)
class Ticker:
    """
    The identity of an instrument -- symbol + exchange -- normalized so
    `Ticker("aapl", "nasdaq")` and `Ticker("AAPL", "NASDAQ")` are equal.
    Mirrors the `UNIQUE (symbol, exchange)` constraint on the `instruments`
    table (ARCHITECTURE.md section 7.1) at the domain layer, so code can
    use a `Ticker` as a dict key or set member without every caller
    remembering to `.upper()` first.
    """

    symbol: str
    exchange: str

    def __post_init__(self) -> None:
        symbol = self.symbol.strip().upper()
        exchange = self.exchange.strip().upper()
        if not symbol:
            raise ValueError("Ticker.symbol must not be empty")
        if not exchange:
            raise ValueError("Ticker.exchange must not be empty")
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "exchange", exchange)

    @property
    def canonical(self) -> str:
        return f"{self.symbol}:{self.exchange}"

    def __str__(self) -> str:
        return self.canonical
