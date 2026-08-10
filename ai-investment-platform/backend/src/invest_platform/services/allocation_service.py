"""
Turning "I have $X" into a book the council would actually hold.

Why this exists
───────────────
The dashboard used to answer "what should I do about AAPL?" by taking one
agent's `target_weight_pct` and multiplying it by a cash amount. That number
was meaningless. `target_weight_pct` is each agent's answer to "how big
relative to a book?", computed per-name with no cross-sectional
normalisation -- summed across the twenty-name universe the long weights come
to roughly 278% of a portfolio. Multiplying one of them by a budget produced a
slice of nothing.

The normalisation those weights need already exists, and it lives in the risk
gate: `RiskGate.evaluate` overlays the proposal on the current book, applies
the 20%-per-cycle turnover cap, then enforces single-position, sector,
exposure, short-book and liquidity limits on top. `CycleOrchestrator.run_cycle`
is the thing that runs council -> aggregate -> gate -> execute in that order.

So this module computes nothing. It runs a real cycle against a paper
portfolio seeded with the reader's cash and reports what came out the other
end. That is deliberate: an allocation view that did its own friendlier
arithmetic would be a second opinion competing with the system's actual
behaviour, and the two would drift apart the first time either changed.

Three properties worth stating
──────────────────────────────
`persist=False`, always. A reader typing numbers into a dashboard must not
write cycles into the archive -- and on the deployed build the database is
opened read-only, so an attempt would fail anyway.

`execute=True`, deliberately. Stopping at the gate would give idealised
weights; executing gives real share quantities at fill prices that include
the modelled 5bps slippage and 1bps commission. The costs are small at this
horizon but they are the difference between a plan and a picture of a plan.

The book starts as **all cash**. This is "if you began today with $X", not
"rebalance what you hold", because nothing in this system has ever seen what
the reader holds. That framing is also what makes the turnover cap bite: going
from nothing to something is 100% turnover, so the gate throttles the first
cycle to 20% of NAV. That is not a bug to route around -- it is the system
declining to put everything to work on one signal, and the response says so
rather than quietly grossing the numbers back up.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime
from decimal import Decimal
from typing import Any

from invest_platform.domain.enums import Direction
from invest_platform.domain.risk.rules import MAX_CYCLE_TURNOVER
from invest_platform.services.cycle_orchestrator import (
    latest_prices,
    paper_portfolio,
    run_cycle,
)

# Bounds on the requested budget. The lower bound is where the arithmetic stops
# meaning anything -- a 1% weight of $10 is ten cents, and no honest plan comes
# out of that. The upper bound keeps a query string from asking the Decimal
# layer to format a number with sixty digits in it.
MIN_CASH = Decimal("100")
MAX_CASH = Decimal("100000000")


def _pct(value: Decimal) -> float:
    return float(value * 100)


def plan_allocation(
    conn: sqlite3.Connection,
    cash: Decimal,
    *,
    as_of: datetime | None = None,
) -> dict[str, Any]:
    """
    Run one paper cycle from `cash` and describe the resulting book.

    Raises ValueError if `cash` is outside [MIN_CASH, MAX_CASH].
    """
    if not isinstance(cash, Decimal):
        raise TypeError(f"cash must be a Decimal, got {type(cash).__name__}")
    if not MIN_CASH <= cash <= MAX_CASH:
        raise ValueError(
            f"cash must be between {MIN_CASH} and {MAX_CASH}, got {cash}"
        )

    result = run_cycle(
        conn,
        portfolio=paper_portfolio(starting_cash=cash, name="Allocation preview"),
        as_of=as_of,
        execute=True,
        persist=False,
    )

    symbols = {
        row["id"]: row["symbol"]
        for row in conn.execute("SELECT id, symbol FROM instruments")
    }
    sectors = {
        row["id"]: (row["sector"] or "Unclassified")
        for row in conn.execute("SELECT id, sector FROM instruments")
    }

    payload: dict[str, Any] = {
        "as_of": result.as_of.isoformat(),
        "status": result.status.value,
        "budget": float(cash),
        "examined": result.instruments_examined,
        "error": result.error,
        "positions": [],
        "deployed": 0.0,
        "cash_remaining": float(cash),
        "costs": 0.0,
        "turnover_cap_pct": _pct(MAX_CYCLE_TURNOVER),
        "council_wanted_gross_pct": None,
        "approved_gross_pct": None,
        "risk": None,
        "declined": [],
    }

    # What the council asked for, before the gate touched it. Reported beside
    # the approved figure because the gap between them is the single most
    # informative number here: it is the difference between what twenty
    # independent conviction scores add up to and what a portfolio may hold.
    wanted_gross = sum((abs(w.value) for w in result.proposals.values()), Decimal("0"))
    payload["council_wanted_gross_pct"] = _pct(wanted_gross)

    # Names the council looked at and declined -- surfaced so a twenty-name
    # sweep that produces three positions doesn't look like a seventeen-name
    # failure. `flats` here means "voted, but no supermajority".
    payload["declined"] = sorted(
        symbols.get(iid, iid)
        for iid, consensus in result.book.items()
        if not consensus.acted
    )

    if result.risk is not None:
        approved = result.risk.target_weights_after_risk
        payload["approved_gross_pct"] = _pct(
            sum((abs(w.value) for w in approved.values()), Decimal("0"))
        )
        payload["risk"] = {
            "verdict": result.risk.verdict.value,
            "breached_rules": list(result.risk.breached_rules),
        }

    execution = result.execution
    if execution is None:
        return payload

    after = execution.portfolio_after
    # Marks are the settled closes, NOT the fill prices. A fill price has
    # slippage baked into it and slippage always moves against the trader, so
    # valuing the book at its own fills would mark every position up by the
    # cost of acquiring it -- reporting $300.15 deployed from a $300.00 budget,
    # with the excess being the loss.
    held = [p.instrument_id for p in after.positions if not p.is_flat]
    marks = latest_prices(conn, held, result.as_of) if held else {}

    nav = after.nav(marks) if marks else after.cash_balance
    for position in sorted(after.positions, key=lambda p: symbols.get(p.instrument_id, "")):
        if position.is_flat:
            continue
        mark = marks.get(position.instrument_id)
        if mark is None:
            continue
        value = position.market_value(mark)
        consensus = result.book.get(position.instrument_id)
        payload["positions"].append(
            {
                "symbol": symbols.get(position.instrument_id, position.instrument_id),
                "sector": sectors.get(position.instrument_id, "Unclassified"),
                "direction": (
                    Direction.LONG.value if position.is_long else Direction.SHORT.value
                ),
                "shares": float(position.quantity),
                "price": float(mark.amount),
                "value": float(value.amount),
                "weight_pct": float(value.amount / nav.amount * 100) if nav.amount else 0.0,
                "agreement_pct": (
                    float(consensus.agreement * 100) if consensus is not None else None
                ),
                "voters": consensus.voters if consensus is not None else None,
                # Unanimity on a roster whose long views outnumber short 2.3 to
                # 1 is as much a property of the mandates as of the evidence.
                "one_sided": consensus.one_sided_roster if consensus is not None else None,
            }
        )

    deployed = sum(p["value"] for p in payload["positions"])
    payload["deployed"] = deployed
    payload["cash_remaining"] = float(after.cash_balance.amount)

    # Both halves of the cost, separately. Commission is an explicit line item;
    # slippage is hidden inside the fill price and is the larger of the two at
    # the modelled rates (5bps vs 1bps), so reporting only the commission --
    # the number that happens to be a named field on `Fill` -- would understate
    # what trading actually cost by a factor of five.
    commission = sum((f.commission.amount for f in execution.fills), Decimal("0"))
    slippage = Decimal("0")
    for fill in execution.fills:
        if fill.slippage_bps is None:
            continue
        mid = marks.get(fill.order.instrument_id)
        if mid is None:
            continue
        slippage += abs(fill.price.amount - mid.amount) * fill.quantity

    payload["commission"] = float(commission)
    payload["slippage"] = float(slippage)
    payload["costs"] = float(commission + slippage)
    payload["orders"] = len(execution.orders)
    return payload
