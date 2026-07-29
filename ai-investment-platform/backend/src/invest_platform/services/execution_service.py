"""
ExecutionService -- the paper broker (ARCHITECTURE.md section 5.6).

Diffs a target book (post-risk-gate weights) against the portfolio's
current holdings, resolves the "sell vs. short" ambiguity
`PortfolioService`/agents were deliberately kept out of (section 1.2,
section 5.4), produces `Order`s, models each one filling with slippage
and commission, and returns the resulting `Portfolio`.

This is `services/`, not `domain/`, because it's the first piece of this
codebase that *orchestrates* domain objects into a result rather than
just describing a shape -- but it is still, deliberately, pure and
I/O-free for now: it takes `prices` and `as_of` as plain arguments instead
of fetching them, and it returns a new `Portfolio` instead of persisting
one anywhere. That's intentional, matching M1/M3's "hand-written list of
target weights through risk + execution" exit criterion (ARCHITECTURE.md
section 8): this function can be exercised completely in a unit test,
with no database, no broker, no clock. Wiring it into a `CycleOrchestrator`
that persists `Order`/`Fill` rows and reads live prices is a later
milestone's job, and it's additive on top of this, not a rewrite --
exactly the same relationship `MarketContext` has to the point-in-time
repository that will eventually build one.

**Caller's responsibility, not this function's:** ARCHITECTURE.md section
5.6 warns that filling at the close price a decision was made on is a
subtle look-ahead bias that flatters every backtest. This function has no
notion of "which price was the decision price" -- it fills every order at
whatever `Money` the caller supplies in `prices`. Supplying the next
session's open (not the as_of cycle's close) is the caller's job.

Only `domain/` and `enums`/`value_objects` are imported here -- this file
is *allowed* to import from `domain/` (only `domain/` itself may not
import from `services/`, per ARCHITECTURE.md section 4's one rule).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from invest_platform.domain.enums import ExecutionMode, OrderSide
from invest_platform.domain.models.order import Fill, Order
from invest_platform.domain.models.portfolio import Portfolio
from invest_platform.domain.models.position import Position
from invest_platform.domain.value_objects import Bps, Money, Weight

# Flat-rate v1 assumptions. ARCHITECTURE.md section 5.6 describes slippage
# "scaled by size/ADV" as the more realistic model; that requires the
# same average-daily-volume data the risk gate's liquidity rule uses, and
# is a natural upgrade once this function is wired to real market data
# rather than a hand-written price map.
DEFAULT_SLIPPAGE_BPS = Bps(Decimal("5"))
DEFAULT_COMMISSION_BPS = Bps(Decimal("1"))


@dataclass(frozen=True)
class ExecutionResult:
    orders: tuple[Order, ...]
    fills: tuple[Fill, ...]
    portfolio_after: Portfolio


def _orders_for_delta(instrument_id: str, current_qty: Decimal, target_qty: Decimal) -> list[Order]:
    """
    Resolve one instrument's quantity change into one or two `Order`s,
    picking the unambiguous `OrderSide` a `Direction` deliberately cannot
    express (ARCHITECTURE.md section 1.2). A change that crosses through
    zero -- covering a short and going long in the same rebalance, or the
    mirror image -- becomes two orders: one that exactly closes the old
    position, one that opens the new one. That split is what makes each
    individual `Fill` unambiguous: it's always either "adding to a
    position," "reducing a position," or "opening from flat," never a
    blend of two of those at once.
    """
    delta = target_qty - current_qty
    if delta == 0:
        return []

    orders: list[Order] = []
    if delta > 0:
        cover_qty = min(delta, -current_qty) if current_qty < 0 else Decimal("0")
        if cover_qty > 0:
            orders.append(Order(instrument_id=instrument_id, side=OrderSide.BUY_TO_COVER, quantity=cover_qty))
        remainder = delta - cover_qty
        if remainder > 0:
            orders.append(Order(instrument_id=instrument_id, side=OrderSide.BUY, quantity=remainder))
    else:
        sell_qty = -delta
        close_qty = min(sell_qty, current_qty) if current_qty > 0 else Decimal("0")
        if close_qty > 0:
            orders.append(Order(instrument_id=instrument_id, side=OrderSide.SELL, quantity=close_qty))
        remainder = sell_qty - close_qty
        if remainder > 0:
            orders.append(Order(instrument_id=instrument_id, side=OrderSide.SELL_SHORT, quantity=remainder))
    return orders


def _fill_price(side: OrderSide, base_price: Money, slippage_bps: Bps) -> Money:
    """Slippage always moves the fill price against the trader: buying
    costs slightly more than the quoted price, selling receives slightly
    less."""
    slip = slippage_bps.as_fraction
    if side in (OrderSide.BUY, OrderSide.BUY_TO_COVER):
        return base_price * (Decimal("1") + slip)
    return base_price * (Decimal("1") - slip)


def _new_avg_cost(existing_qty: Decimal, existing_cost: Money, signed_fill_qty: Decimal, fill_price: Money) -> Money:
    """
    Weighted-average cost accounting for one fill against one existing
    position:

    - Opening from flat: the new cost basis is just the fill price.
    - Adding to a position in the same direction (long+long or
      short+short): the size-weighted average of old and new cost.
    - Reducing a position without fully closing it: the cost basis is
      unchanged -- you're realizing P&L on the reduced portion, not
      re-basing what's left (realized P&L itself isn't tracked by this
      milestone; it would be a `Portfolio`-level or ledger-level concern
      layered on top).
    - Fully closing, or crossing through zero: `_orders_for_delta` never
      actually asks this function to cross zero within a single fill (the
      covering fill and the opening fill are separate orders), but the
      fallback here re-bases to the fill price if it ever is asked to,
      which is the only sensible answer for a position that starts this
      fill at exactly zero.
    """
    if existing_qty == 0:
        return fill_price
    same_direction = (existing_qty > 0 and signed_fill_qty > 0) or (
        existing_qty < 0 and signed_fill_qty < 0
    )
    if same_direction:
        total_cost = existing_cost.amount * abs(existing_qty) + fill_price.amount * abs(signed_fill_qty)
        total_qty = abs(existing_qty) + abs(signed_fill_qty)
        return Money(total_cost / total_qty, existing_cost.currency)
    new_qty = existing_qty + signed_fill_qty
    still_same_sign = new_qty == 0 or (existing_qty > 0) == (new_qty > 0)
    if still_same_sign:
        return existing_cost
    return fill_price


def execute_target_weights(
    portfolio: Portfolio,
    target_weights: dict[str, Weight],
    prices: dict[str, Money],
    as_of: datetime,
    *,
    slippage_bps: Bps = DEFAULT_SLIPPAGE_BPS,
    commission_bps: Bps = DEFAULT_COMMISSION_BPS,
) -> ExecutionResult:
    """
    Diff `target_weights` (normally `RiskEvaluation.target_weights_after_risk`)
    against `portfolio`'s current holdings and simulate filling whatever
    trades that implies.

    `target_weights` is treated as the *complete* target book, matching
    `RiskEvaluation`'s convention: an instrument absent from it is an
    implicit target of zero (flat), not "leave unchanged." Passing a
    partial dict will close every position not mentioned in it.
    """
    if portfolio.mode == ExecutionMode.LIVE:
        raise NotImplementedError(
            "ExecutionMode.LIVE is not implemented -- paper trading only "
            "(ARCHITECTURE.md non-negotiable constraint #1)."
        )
    if as_of.tzinfo is None:
        raise ValueError("as_of must be timezone-aware")

    nav = portfolio.nav(prices)
    instrument_ids = sorted(set(target_weights) | {p.instrument_id for p in portfolio.positions})

    orders: list[Order] = []
    fills: list[Fill] = []
    running_portfolio = portfolio

    for instrument_id in instrument_ids:
        weight = target_weights.get(instrument_id, Weight.zero())
        position = running_portfolio.position_for(instrument_id)
        current_qty = position.quantity if position is not None else Decimal("0")

        price = prices.get(instrument_id)
        if not weight.is_zero and price is None:
            raise KeyError(f"no price supplied for instrument_id={instrument_id!r}")

        if price is not None and not nav.is_zero and price.amount > 0:
            target_qty = (weight.value * nav.amount) / price.amount
        else:
            target_qty = Decimal("0")

        for order in _orders_for_delta(instrument_id, current_qty, target_qty):
            orders.append(order)
            fill_price = _fill_price(order.side, price, slippage_bps)
            gross = fill_price * order.quantity
            commission = gross * commission_bps.as_fraction
            fill = Fill(
                order=order,
                quantity=order.quantity,
                price=fill_price,
                commission=commission,
                filled_at=as_of,
                slippage_bps=slippage_bps,
            )
            fills.append(fill)

            existing = running_portfolio.position_for(instrument_id)
            existing_qty = existing.quantity if existing is not None else Decimal("0")
            existing_cost = existing.avg_cost if existing is not None else Money.zero(portfolio.base_currency)
            signed_fill_qty = (
                fill.quantity if order.side in (OrderSide.BUY, OrderSide.BUY_TO_COVER) else -fill.quantity
            )
            new_qty = existing_qty + signed_fill_qty
            new_avg_cost = _new_avg_cost(existing_qty, existing_cost, signed_fill_qty, fill.price)
            new_position = Position(instrument_id=instrument_id, quantity=new_qty, avg_cost=new_avg_cost)

            running_portfolio = running_portfolio.with_position(new_position)
            running_portfolio = running_portfolio.with_cash(running_portfolio.cash_balance + fill.cash_delta)

    return ExecutionResult(orders=tuple(orders), fills=tuple(fills), portfolio_after=running_portfolio)
