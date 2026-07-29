"""
Enums shared across the domain layer.

ARCHITECTURE.md section 4's folder tree names this file `enums.py` and
lists it flat, one level under `domain/`, next to `value_objects.py` --
these are vocabulary, not behavior, and every other domain model (and
later, every service and repository) imports from here rather than
re-declaring the same strings. Keeping them as `str, Enum` subclasses
(rather than plain `Enum`) means a value serializes to and compares
against plain strings without an extra `.value` everywhere -- handy for
JSONB columns, API responses, and log lines, and it costs nothing since
these are pure vocabulary with no behavior of their own.

Zero I/O, zero external imports -- this file only depends on the standard
library, per the one rule in ARCHITECTURE.md section 4: `domain/` may not
import from `infrastructure/`, `api/`, or `services/`.
"""
from __future__ import annotations

from enum import Enum


class Direction(str, Enum):
    """
    What an agent believes about an instrument -- not what to *do* about
    it. ARCHITECTURE.md section 1.2 is explicit that agents must not emit
    "buy/sell/short/hedge" actions, because "sell" is ambiguous without
    knowing the current position (close a long? open a short?). Agents
    emit a `Direction` plus a `target_weight` (see `value_objects.Weight`)
    instead; translating that into an actual order is a later milestone's
    job (`PortfolioService`, M3), which is the only thing that knows the
    current book.
    """

    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"
    HEDGE = "HEDGE"


class RecommendationStatus(str, Enum):
    """
    The outcome of one agent's turn in one cycle (ARCHITECTURE.md section
    5.2, `CouncilService`). A crashing, timing-out, or malformed-output
    agent must never fail the whole cycle -- it abstains instead, and the
    cycle proceeds with whatever the other agents produced. `OK` is the
    only status that carries an actual view; see the validation in
    `models.recommendation.AgentRecommendation`.
    """

    OK = "OK"
    ABSTAINED = "ABSTAINED"
    FAILED = "FAILED"
    TIMEOUT = "TIMEOUT"


class AgentFamily(str, Enum):
    """
    Which of the three council tiers an agent belongs to
    (ARCHITECTURE.md section 1.1's "hybrid council of 20" and section
    7.2's `agents.family` column). This matters for correlation: the
    whole point of the hybrid council is that QUANT and LLM agents fail
    in different, decorrelated ways, and ADVERSARIAL agents exist
    specifically to fight groupthink in whatever the other two produce.
    """

    QUANT = "QUANT"
    LLM = "LLM"
    ADVERSARIAL = "ADVERSARIAL"


class RiskProfile(str, Enum):
    """An agent's stated risk posture (ARCHITECTURE.md section 6.3's
    roster tables). Informational metadata on the agent, not a control --
    the actual position limits live in the deterministic risk gate
    (`RiskService`, M3), which every agent is subject to regardless of its
    stated profile."""

    AVERSE = "AVERSE"
    NEUTRAL = "NEUTRAL"
    SEEKING = "SEEKING"


class ExecutionMode(str, Enum):
    """
    ARCHITECTURE.md's non-negotiable constraint #1: paper trading only in
    v1. `LIVE` exists as a named value so the type system already has a
    place for it when that day comes, but nothing in this codebase may
    actually reach it -- every code path that would act on
    `ExecutionMode.LIVE` (built in later milestones, e.g. `ExecutionService`)
    must raise `NotImplementedError`. Declaring the value here, in a file
    with zero I/O, doesn't grant any capability; it's just vocabulary.
    """

    PAPER = "PAPER"
    BACKTEST = "BACKTEST"
    LIVE = "LIVE"


class CycleStatus(str, Enum):
    """
    The `DecisionCycle` state machine (ARCHITECTURE.md section 5.9):

        PENDING -> CONTEXT_BUILDING -> COUNCIL_RUNNING -> AGGREGATING
                -> RISK_CHECK -> EXECUTING -> COMPLETED
                            \\-> FAILED / ABORTED_BUDGET / HALTED_RISK

    Owned by `CycleOrchestrator` (M4), which isn't built yet -- this enum
    just reserves the vocabulary so later domain models (e.g. a future
    `DecisionCycle`) and the orchestrator agree on the same states from
    day one.
    """

    PENDING = "PENDING"
    CONTEXT_BUILDING = "CONTEXT_BUILDING"
    COUNCIL_RUNNING = "COUNCIL_RUNNING"
    AGGREGATING = "AGGREGATING"
    RISK_CHECK = "RISK_CHECK"
    EXECUTING = "EXECUTING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    ABORTED_BUDGET = "ABORTED_BUDGET"
    HALTED_RISK = "HALTED_RISK"


class OrderSide(str, Enum):
    """
    Which of the four order actions this is (ARCHITECTURE.md section 7.4's
    `orders.side` column). This is exactly the vocabulary `Direction` was
    deliberately kept away from (section 1.2): an agent's `Direction` is a
    belief, not an instruction, precisely because "sell" is ambiguous
    without the current position. `OrderSide` is the unambiguous output of
    that translation, produced once `PortfolioService` (M3) knows the
    current book -- BUY/SELL close or open a long; SELL_SHORT/BUY_TO_COVER
    open or close a short.
    """

    BUY = "BUY"
    SELL = "SELL"
    SELL_SHORT = "SELL_SHORT"
    BUY_TO_COVER = "BUY_TO_COVER"


class OrderType(str, Enum):
    """ARCHITECTURE.md section 7.4's `orders.order_type`. Only `MARKET`
    orders are meaningful in a paper-trading simulation with modeled
    slippage (section 5.6) -- `LIMIT` is declared for schema completeness
    and future execution-realism work, not because the paper broker fills
    limit orders differently yet."""

    MARKET = "MARKET"
    LIMIT = "LIMIT"


class OrderStatus(str, Enum):
    """Lifecycle of one `Order` (ARCHITECTURE.md section 7.4)."""

    PENDING = "PENDING"
    FILLED = "FILLED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class RiskVerdict(str, Enum):
    """
    The outcome of running a proposed set of target weights through the
    deterministic risk gate (ARCHITECTURE.md section 5.5 / section 7.3's
    `risk_evaluations.verdict`). `CLIPPED` is deliberately distinct from
    `REJECTED`: a clip means the gate reduced a position to the largest
    size it will allow and everything proceeds at that smaller size; a
    rejection means nothing about that instrument executes this cycle.
    Both outcomes get surfaced on the dashboard (a later milestone) --
    section 5.5 calls a rejected trade "often the most informative event
    in a cycle."
    """

    APPROVED = "APPROVED"
    CLIPPED = "CLIPPED"
    REJECTED = "REJECTED"
