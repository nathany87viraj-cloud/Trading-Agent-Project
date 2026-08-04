"""
Reading and writing decision cycles.

The write side records what a cycle did; the read side is what makes cycles
*chain* -- `load_portfolio` reconstructs the book from the last snapshot so the
next cycle starts from real holdings rather than from cash, and `peak_nav`
supplies the high-water mark the drawdown circuit breaker compares against.
Both risk rules were inert until this existed.

Everything is written in one transaction. A cycle that recorded its orders but
not its resulting portfolio would leave the next cycle trading against a book
that never existed, which is worse than having no record at all.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from invest_platform.domain.enums import (
    ExecutionMode,
    OrderStatus,
    OrderType,
    OrderSide,
    RecommendationStatus,
)
from invest_platform.domain.models.portfolio import Portfolio
from invest_platform.domain.models.position import Position
from invest_platform.domain.value_objects import Money

PAPER_PORTFOLIO_ID = "paper-main"
STARTING_CASH = Decimal("1000000")


def _f(value) -> float | None:
    return None if value is None else float(value)


def save_cycle(conn: sqlite3.Connection, result, recommendations: dict) -> None:
    """
    Persist one cycle: metadata, per-instrument consensus, orders, the book
    after, and every agent view.

    `recommendations` maps instrument_id -> list[AgentRecommendation], written
    to `agent_predictions` with run_kind='LIVE' so live and backtested calls
    share one table and one scorer.
    """
    execution = result.execution
    portfolio_after = execution.portfolio_after if execution else None

    with conn:  # one transaction; a partial cycle is worse than none
        conn.execute(
            """
            INSERT OR REPLACE INTO cycles
                (id, as_of, started_at, status, portfolio_id, instruments_examined,
                 instruments_skipped, positions_proposed, risk_verdict, breached_rules,
                 nav_before, nav_after, cash_after, error)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                result.cycle_id,
                result.as_of.isoformat(),
                datetime.now(timezone.utc).isoformat(),
                result.status.value,
                PAPER_PORTFOLIO_ID,
                result.instruments_examined,
                len(result.skipped),
                sum(1 for c in result.book.values() if c.acted),
                result.risk.verdict.value if result.risk else None,
                json.dumps(list(result.risk.breached_rules)) if result.risk else None,
                _f(getattr(result, "nav_before", None)),
                _f(getattr(result, "nav_after", None)),
                _f(portfolio_after.cash_balance.amount) if portfolio_after else None,
                result.error,
            ),
        )

        after_risk = (
            result.risk.target_weights_after_risk if result.risk else {}
        )
        conn.executemany(
            """
            INSERT OR REPLACE INTO cycle_consensus
                (cycle_id, instrument_id, direction, target_weight, longs, shorts,
                 flats, abstained, agreement, threshold, one_sided, reason,
                 weight_after_risk)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            [
                (
                    result.cycle_id, instrument_id, c.direction.value,
                    _f(c.target_weight.value), c.longs, c.shorts, c.flats,
                    c.abstained, _f(c.agreement), _f(c.threshold),
                    int(c.one_sided_roster), c.reason,
                    _f(after_risk[instrument_id].value)
                    if instrument_id in after_risk else None,
                )
                for instrument_id, c in result.book.items()
            ],
        )

        if execution:
            # Orders and fills are zipped by position: execute_target_weights
            # appends exactly one fill per order, in order.
            conn.executemany(
                """
                INSERT OR REPLACE INTO cycle_orders
                    (id, cycle_id, instrument_id, side, quantity, order_type,
                     status, fill_quantity, fill_price, commission)
                VALUES (?,?,?,?,?,?,?,?,?,?)
                """,
                [
                    (
                        f"{result.cycle_id}:{i}", result.cycle_id,
                        order.instrument_id, order.side.value, _f(order.quantity),
                        order.order_type.value, order.status.value,
                        _f(fill.quantity), _f(fill.price.amount),
                        _f(fill.commission.amount),
                    )
                    for i, (order, fill) in enumerate(zip(execution.orders, execution.fills))
                ],
            )
            conn.executemany(
                """
                INSERT OR REPLACE INTO portfolio_snapshots
                    (cycle_id, instrument_id, quantity, avg_cost)
                VALUES (?,?,?,?)
                """,
                [
                    (result.cycle_id, p.instrument_id, _f(p.quantity),
                     _f(p.avg_cost.amount))
                    for p in portfolio_after.positions if not p.is_flat
                ],
            )

        conn.executemany(
            """
            INSERT OR REPLACE INTO agent_predictions
                (id, run_id, run_kind, agent_key, instrument_id, as_of, status,
                 direction, conviction, confidence, horizon_days, target_weight_pct,
                 score_status)
            VALUES (?,?,'LIVE',?,?,?,?,?,?,?,?,?,?)
            """,
            [
                (
                    f"{result.cycle_id}:{rec.agent_key}:{instrument_id}",
                    result.cycle_id, rec.agent_key, instrument_id,
                    result.as_of.isoformat(), rec.status.value,
                    rec.direction.value if rec.direction else None,
                    _f(rec.conviction), _f(rec.confidence), rec.horizon_days,
                    _f(rec.target_weight.as_percent) if rec.target_weight else None,
                    # Live calls start unresolved by definition -- the horizon
                    # has not elapsed. A later resolver fills these in.
                    "PENDING" if rec.status == RecommendationStatus.OK else None,
                )
                for instrument_id, recs in recommendations.items()
                for rec in recs
            ],
        )


def load_portfolio(conn: sqlite3.Connection) -> Portfolio:
    """
    Rebuild the paper book from the most recent completed cycle.

    Returns a fresh, all-cash portfolio when there is no history — which is the
    correct starting state, not an error.
    """
    row = conn.execute(
        """
        SELECT id, cash_after FROM cycles
        WHERE cash_after IS NOT NULL AND status = 'COMPLETED'
        ORDER BY as_of DESC, started_at DESC LIMIT 1
        """
    ).fetchone()

    if row is None:
        return Portfolio(
            id=PAPER_PORTFOLIO_ID, name="Paper book",
            mode=ExecutionMode.PAPER, cash_balance=Money(STARTING_CASH),
        )

    positions = conn.execute(
        "SELECT instrument_id, quantity, avg_cost FROM portfolio_snapshots WHERE cycle_id = ?",
        (row["id"],),
    ).fetchall()

    return Portfolio(
        id=PAPER_PORTFOLIO_ID, name="Paper book", mode=ExecutionMode.PAPER,
        cash_balance=Money(Decimal(str(row["cash_after"]))),
        positions=tuple(
            Position(
                instrument_id=p["instrument_id"],
                quantity=Decimal(str(p["quantity"])),
                avg_cost=Money(Decimal(str(p["avg_cost"]))),
            )
            for p in positions
        ),
    )


def peak_nav(conn: sqlite3.Connection, current: Money) -> Money:
    """
    The high-water mark for the drawdown circuit breaker.

    Includes `current` in the comparison so a brand-new book cannot start in
    drawdown against a peak it never reached. Without cycle history this simply
    returns `current`, which is why the breaker was inert before now.
    """
    row = conn.execute(
        "SELECT MAX(nav_after) FROM cycles WHERE nav_after IS NOT NULL"
    ).fetchone()
    if row is None or row[0] is None:
        return current
    recorded = Money(Decimal(str(row[0])))
    return recorded if recorded.amount > current.amount else current


def cycle_history(conn: sqlite3.Connection, limit: int = 20) -> list[dict[str, Any]]:
    """Recent cycles, newest first."""
    rows = conn.execute(
        """
        SELECT id, as_of, status, instruments_examined, positions_proposed,
               risk_verdict, breached_rules, nav_before, nav_after, cash_after, error
        FROM cycles ORDER BY as_of DESC, started_at DESC LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [
        {
            "cycle_id": r["id"],
            "as_of": r["as_of"],
            "status": r["status"],
            "examined": r["instruments_examined"],
            "positions_proposed": r["positions_proposed"],
            "risk_verdict": r["risk_verdict"],
            "breached_rules": json.loads(r["breached_rules"]) if r["breached_rules"] else [],
            "nav_before": r["nav_before"],
            "nav_after": r["nav_after"],
            "cash_after": r["cash_after"],
            "error": r["error"],
        }
        for r in rows
    ]
