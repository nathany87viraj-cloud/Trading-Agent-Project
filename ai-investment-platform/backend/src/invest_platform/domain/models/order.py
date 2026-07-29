"""
Order and Fill -- the two objects that make up ARCHITECTURE.md section
7.4's order/fill lifecycle. `ExecutionService` (M3) diffs a target
portfolio against the current one to produce `Order`s, then models each
one filling into a `Fill` with slippage and commission (section 5.6).

Both are kept as separate types, matching the separate `orders` and
`fills` tables in section 7.4 rather than folding fill data onto the
order: an order can in principle receive more than one fill (a
`PARTIALLY_FILLED` order), and keeping them apart means adding that later
doesn't require redesigning either shape.

Zero I/O, zero external imports beyond sibling `domain/` modules
(`enums`, `value_objects`), per `domain/`'s one rule (ARCHITECTURE.md
section 4).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from invest_platform.domain.enums import OrderSide, OrderStatus, OrderType
from invest_platform.domain.value_objects import Bps, Money, to_decimal


@dataclass(frozen=True)
class Order:
    """
    `quantity` is always a positive magnitude -- `side` is what carries
    direction (BUY vs. SELL_SHORT vs. ...), so a negative quantity would
    be double-encoding the same fact two different, potentially
    contradictory ways.
    """

    instrument_id: str
    side: OrderSide
    quantity: Decimal
    order_type: OrderType = OrderType.MARKET
    limit_price: Money | None = None
    status: OrderStatus = OrderStatus.PENDING

    def __post_init__(self) -> None:
        if not self.instrument_id:
            raise ValueError("instrument_id must not be empty")
        quantity = to_decimal(self.quantity, field_name="Order.quantity")
        if quantity <= 0:
            raise ValueError(f"Order.quantity must be positive (side carries direction), got {quantity}")
        object.__setattr__(self, "quantity", quantity)

        if self.order_type == OrderType.LIMIT and self.limit_price is None:
            raise ValueError("order_type=LIMIT requires a limit_price")
        if self.order_type == OrderType.MARKET and self.limit_price is not None:
            raise ValueError("order_type=MARKET must not carry a limit_price")


@dataclass(frozen=True)
class Fill:
    """
    One execution of (all or part of) an `Order`.

    ARCHITECTURE.md section 5.6 is explicit that a paper broker must not
    fill at the closing price a decision was made on -- that's a subtle
    look-ahead that flatters every backtest, the same category of mistake
    section 1.4 warns about for market data. This type doesn't enforce
    that rule itself (it just records whatever price it's given), but the
    modeled-fill logic that constructs `Fill`s (`ExecutionService`) is
    where that rule has to be honored.
    """

    order: Order
    quantity: Decimal
    price: Money
    commission: Money
    filled_at: datetime
    slippage_bps: Bps | None = None

    def __post_init__(self) -> None:
        quantity = to_decimal(self.quantity, field_name="Fill.quantity")
        if quantity <= 0:
            raise ValueError(f"Fill.quantity must be positive, got {quantity}")
        if quantity > self.order.quantity:
            raise ValueError(
                f"Fill.quantity ({quantity}) cannot exceed its order's quantity "
                f"({self.order.quantity})"
            )
        object.__setattr__(self, "quantity", quantity)

        if not isinstance(self.commission, Money):
            raise TypeError(f"Fill.commission must be a Money, got {type(self.commission).__name__}")
        if self.commission.is_negative:
            raise ValueError(f"Fill.commission must not be negative, got {self.commission}")
        if self.commission.currency != self.price.currency:
            raise ValueError(
                f"commission currency {self.commission.currency} does not match "
                f"price currency {self.price.currency}"
            )

        if self.filled_at.tzinfo is None:
            raise ValueError("Fill.filled_at must be timezone-aware")

    @property
    def gross_amount(self) -> Money:
        """Quantity x price, before commission."""
        return self.price * self.quantity

    @property
    def net_amount(self) -> Money:
        """
        Total cash impact of this fill, commission included. For a BUY or
        BUY_TO_COVER (cash leaves the account), this is what gets
        subtracted from `Portfolio.cash_balance`; for a SELL or
        SELL_SHORT (cash comes in), it's what gets added, less
        commission either way -- commission always makes the trade
        marginally worse for the trader, on both sides.
        """
        if self.order.side in (OrderSide.BUY, OrderSide.BUY_TO_COVER):
            return self.gross_amount + self.commission
        return self.gross_amount - self.commission

    @property
    def cash_delta(self) -> Money:
        """
        Signed version of `net_amount`: negative for a BUY/BUY_TO_COVER
        (cash leaves the account), positive for a SELL/SELL_SHORT (cash
        comes in). Adding every fill's `cash_delta` to a starting cash
        balance is the entire cash-accounting rule -- no separate
        "which way does this go" logic needed at the call site.
        """
        if self.order.side in (OrderSide.BUY, OrderSide.BUY_TO_COVER):
            return -self.net_amount
        return self.net_amount
