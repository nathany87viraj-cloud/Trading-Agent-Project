"""
CycleOrchestrator -- the spine that runs one decision cycle end to end.

Every component below this already existed and was tested; none of them were
connected. `RiskGate.evaluate` and `execute_target_weights` were referenced by
nothing outside their own modules. This is the sequencing that turns a pile of
working parts into a system, and it implements the state machine
`domain/enums.CycleStatus` has described in words since Phase 1:

    PENDING -> CONTEXT_BUILDING -> COUNCIL_RUNNING -> AGGREGATING
            -> RISK_CHECK -> EXECUTING -> COMPLETED
                          \\-> FAILED / HALTED_RISK

Two ordering rules are not negotiable
─────────────────────────────────────
1. The risk gate runs strictly after aggregation and strictly before
   execution. Nothing reaches the broker without passing through it
   (ARCHITECTURE.md non-negotiable constraint #2).
2. Execution is paper only. `execute_target_weights` raises on
   ExecutionMode.LIVE, and this file never constructs a LIVE portfolio.

One agent's failure must not fail the cycle
───────────────────────────────────────────
Section 5.2's abstention rule is honoured at the instrument level too: an
instrument whose context cannot be built is recorded and skipped, and the cycle
proceeds with the rest. A thin database or one bad symbol should cost you that
name, not the run.
"""
from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from invest_platform.agents.deterministic import build_all
from invest_platform.config.universe import PHASE0_UNIVERSE
from invest_platform.domain import aggregation
from invest_platform.domain.enums import CycleStatus, ExecutionMode, RiskVerdict
from invest_platform.domain.models.portfolio import Portfolio
from invest_platform.domain.models.recommendation import AgentRecommendation
from invest_platform.domain.risk.gate import RiskEvaluation, RiskGate
from invest_platform.domain.risk.rules import RiskCheckInput
from invest_platform.domain.value_objects import Money, Weight
from invest_platform.infrastructure.db import cycle_repository
from invest_platform.services.context_service import build_context
from invest_platform.services.execution_service import (
    ExecutionResult,
    execute_target_weights,
)

_AGENTS = build_all()


@dataclass
class CycleResult:
    """Everything one cycle did, in the order it did it."""

    cycle_id: str
    as_of: datetime
    status: CycleStatus
    instruments_examined: int = 0
    skipped: dict[str, str] = field(default_factory=dict)
    book: dict[str, aggregation.Consensus] = field(default_factory=dict)
    risk: RiskEvaluation | None = None
    execution: ExecutionResult | None = None
    error: str | None = None
    # Recorded so a persisted cycle carries its own P&L rather than requiring a
    # replay of every fill to reconstruct it.
    nav_before: Decimal | None = None
    nav_after: Decimal | None = None
    # The council's raw output, kept for persistence. Not part of the summary:
    # it is 14 recommendations per instrument and belongs in the database, not
    # in a status line.
    recommendations: dict[str, list[AgentRecommendation]] = field(default_factory=dict)

    @property
    def proposals(self) -> dict[str, Weight]:
        return aggregation.proposed_weights(self.book)

    def summary(self) -> dict[str, Any]:
        acted = [c for c in self.book.values() if c.acted]
        return {
            "cycle_id": self.cycle_id,
            "as_of": self.as_of.isoformat(),
            "status": self.status.value,
            "examined": self.instruments_examined,
            "skipped": len(self.skipped),
            "positions_proposed": len(acted),
            "unanimous": sum(1 for c in acted if c.one_sided_roster),
            "verdict": self.risk.verdict.value if self.risk else None,
            "breached_rules": list(self.risk.breached_rules) if self.risk else [],
            "orders": len(self.execution.orders) if self.execution else 0,
            "nav_before": float(self.nav_before) if self.nav_before is not None else None,
            "nav_after": float(self.nav_after) if self.nav_after is not None else None,
            "error": self.error,
        }


def paper_portfolio(
    starting_cash: Decimal = Decimal("1000000"), name: str = "Paper book"
) -> Portfolio:
    """
    An empty paper portfolio.

    `ExecutionMode.PAPER` is hardcoded rather than a parameter. The execution
    service already refuses LIVE, but a mode argument here would be one
    careless call site away from asking it to try.
    """
    return Portfolio(
        id=str(uuid.uuid4()),
        name=name,
        mode=ExecutionMode.PAPER,
        cash_balance=Money(starting_cash),
    )


def _latest_prices(
    conn: sqlite3.Connection, instrument_ids: list[str], as_of: datetime
) -> dict[str, Money]:
    """
    Each instrument's most recent close at or before `as_of`.

    Gated on `as_of` like everything else: a cycle dated in the past must fill
    at the price of that day, not today's. Executing a historical decision at
    today's price would be look-ahead applied to the P&L rather than the
    signal, which is harder to spot and just as wrong.
    """
    prices: dict[str, Money] = {}
    for instrument_id in instrument_ids:
        row = conn.execute(
            """
            SELECT close FROM price_bars
            WHERE instrument_id = ? AND interval = '1d' AND ts <= ?
            ORDER BY ts DESC LIMIT 1
            """,
            (instrument_id, as_of.isoformat()),
        ).fetchone()
        if row and row["close"] is not None:
            prices[instrument_id] = Money(Decimal(str(row["close"])))
    return prices


def _average_daily_volume(
    conn: sqlite3.Connection, instrument_ids: list[str], as_of: datetime, sessions: int = 21
) -> dict[str, Decimal]:
    """Mean daily volume over the trailing month, for the liquidity rule."""
    out: dict[str, Decimal] = {}
    for instrument_id in instrument_ids:
        row = conn.execute(
            """
            SELECT AVG(volume) FROM (
                SELECT volume FROM price_bars
                WHERE instrument_id = ? AND interval = '1d' AND ts <= ?
                  AND volume IS NOT NULL
                ORDER BY ts DESC LIMIT ?
            )
            """,
            (instrument_id, as_of.isoformat(), sessions),
        ).fetchone()
        if row and row[0]:
            out[instrument_id] = Decimal(str(row[0]))
    return out


def run_cycle(
    conn: sqlite3.Connection,
    *,
    portfolio: Portfolio | None = None,
    as_of: datetime | None = None,
    symbols: list[str] | None = None,
    consensus_threshold: Decimal = aggregation.DEFAULT_CONSENSUS_THRESHOLD,
    min_voters: int = aggregation.DEFAULT_MIN_VOTERS,
    execute: bool = True,
    persist: bool = True,
) -> CycleResult:
    """
    Run one decision cycle: context -> council -> aggregate -> risk -> execute.

    `execute=False` stops after the risk gate, which is how you inspect what
    the gate would approve without touching the book.

    With `persist=True` (the default) the cycle CHAINS: the book is loaded from
    the last completed cycle rather than starting from cash, and the result is
    written back. That chaining is what makes two of the risk rules real --
    the turnover cap needs a previous book to compare against, and the drawdown
    breaker needs a NAV history to find a peak in.
    """
    as_of = as_of or datetime.now(timezone.utc)
    if as_of.tzinfo is None:
        raise ValueError("as_of must be timezone-aware")

    if portfolio is None:
        portfolio = cycle_repository.load_portfolio(conn) if persist else paper_portfolio()
    if portfolio.mode == ExecutionMode.LIVE:
        raise NotImplementedError(
            "ExecutionMode.LIVE is not implemented — paper trading only "
            "(ARCHITECTURE.md non-negotiable constraint #1)."
        )

    result = CycleResult(
        cycle_id=f"cyc-{uuid.uuid4().hex[:12]}", as_of=as_of, status=CycleStatus.PENDING
    )
    wanted = symbols or [s for s, _, _ in PHASE0_UNIVERSE]

    # ── CONTEXT_BUILDING + COUNCIL_RUNNING ──────────────────────────────
    result.status = CycleStatus.CONTEXT_BUILDING
    by_instrument: dict[str, list[AgentRecommendation]] = {}

    for symbol in wanted:
        try:
            context = build_context(conn, symbol, as_of)
        except KeyError as exc:
            # One unknown symbol costs that name, not the cycle.
            result.skipped[symbol] = str(exc)
            continue

        result.status = CycleStatus.COUNCIL_RUNNING
        by_instrument[context.instrument_id] = [
            agent.evaluate(context).recommendation for agent in _AGENTS
        ]

    result.instruments_examined = len(by_instrument)
    result.recommendations = by_instrument
    if not by_instrument:
        result.status = CycleStatus.FAILED
        result.error = "no instrument produced a context"
        return _finish(conn, result, persist)

    # ── AGGREGATING ─────────────────────────────────────────────────────
    result.status = CycleStatus.AGGREGATING
    result.book = aggregation.aggregate_book(
        by_instrument, threshold=consensus_threshold, min_voters=min_voters
    )

    # ── RISK_CHECK ──────────────────────────────────────────────────────
    result.status = CycleStatus.RISK_CHECK
    # Prices are needed for every instrument in the BOOK, not just the ones the
    # council examined. Once cycles chain, a run scoped to a few symbols can
    # still hold positions in others, and NAV -- which every weight is a
    # fraction of -- depends on all of them. Pricing only the examined subset
    # made `portfolio.nav()` raise the moment a held name fell outside it.
    instrument_ids = sorted(
        set(by_instrument) | {p.instrument_id for p in portfolio.positions if not p.is_flat}
    )
    prices = _latest_prices(conn, instrument_ids, as_of)
    # Sectors likewise cover the whole book: the concentration rule is checked
    # on the resulting portfolio, so a held position missing a sector would be
    # silently excluded from its sector's total.
    sectors = {
        row["id"]: (row["sector"] or "Unclassified")
        for row in conn.execute(
            f"SELECT id, sector FROM instruments WHERE id IN "
            f"({','.join('?' * len(instrument_ids))})",
            instrument_ids,
        )
    }

    missing = [i for i in result.proposals if i not in prices]
    if missing:
        result.status = CycleStatus.FAILED
        result.error = f"no price at {as_of.date()} for {len(missing)} proposed instruments"
        return _finish(conn, result, persist)

    nav = portfolio.nav(prices)
    result.nav_before = nav.amount
    result.nav_after = nav.amount  # unchanged unless execution moves it

    risk_input = RiskCheckInput(
        portfolio=portfolio,
        prices=prices,
        sectors=sectors,
        average_daily_volume=_average_daily_volume(conn, instrument_ids, as_of),
        # The running high-water mark across every recorded cycle. Before
        # persistence existed this was just `nav`, which made the drawdown
        # circuit breaker structurally unable to fire.
        peak_nav=cycle_repository.peak_nav(conn, nav) if persist else nav,
        proposed_target_weights=result.proposals,
    )
    result.risk = RiskGate.evaluate(risk_input)

    if result.risk.verdict == RiskVerdict.REJECTED:
        # The gate refused the book outright. Stopping here IS the correct
        # outcome, not an error -- section 5.5 calls a rejected trade "often
        # the most informative event in a cycle".
        result.status = CycleStatus.HALTED_RISK
        return _finish(conn, result, persist)

    if not execute:
        result.status = CycleStatus.COMPLETED
        return _finish(conn, result, persist)

    # ── EXECUTING ───────────────────────────────────────────────────────
    result.status = CycleStatus.EXECUTING
    approved = result.risk.target_weights_after_risk
    # The gate returns the complete resulting book, and execute_target_weights
    # treats its input the same way -- so an instrument absent from `approved`
    # is an explicit target of zero. Passing it straight through is what makes
    # "the gate clipped this to nothing" actually close the position.
    try:
        result.execution = execute_target_weights(
            portfolio, approved, prices, as_of
        )
    except (KeyError, ValueError, NotImplementedError) as exc:
        result.status = CycleStatus.FAILED
        result.error = f"execution failed: {exc}"
        return _finish(conn, result, persist)

    result.nav_after = result.execution.portfolio_after.nav(prices).amount
    result.status = CycleStatus.COMPLETED
    return _finish(conn, result, persist)


def _finish(conn: sqlite3.Connection, result: CycleResult, persist: bool) -> CycleResult:
    """
    Record the cycle, whatever its outcome.

    Failed and risk-halted cycles are persisted too. A gate that rejects a book
    is, per section 5.5, "often the most informative event in a cycle" -- saving
    only successes would delete exactly the record you would want when asking
    why the system stopped trading.
    """
    if persist:
        cycle_repository.save_cycle(conn, result, result.recommendations)
    return result
