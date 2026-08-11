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


class DebateStance(str, Enum):
    """
    Which side of the council an agent argues from.

    A stance is ASSIGNED, not discovered: a BULL agent's job is to build the
    strongest honest long case and a BEAR's the strongest honest short case,
    which is what makes the debate adversarial by construction rather than
    by luck. This is the mechanism behind `AgentFamily.ADVERSARIAL`'s reason
    for existing (fighting groupthink), generalized to the whole roster.

    Note what a stance is NOT: it is not a prediction, and it does not
    exempt an agent from being scored. A BULL that argues a weak long case
    on hallucinated numbers scores badly on grounding, and a BULL whose long
    case turns out wrong scores badly on prediction. Assigning the side
    removes the agent's freedom to hedge, not its accountability.
    """

    BULL = "BULL"
    BEAR = "BEAR"


class DebateRound(str, Enum):
    """
    Which pass of the debate produced an argument.

    `OPENING` is written in total isolation -- the agent sees the market
    context and nothing else, no peer output of any kind. `REBUTTAL` is the
    only round where an agent sees the opposing side's openings.

    This two-round split exists because "the agents run independently" and
    "the agents debate each other" are contradictory taken literally: a
    debate requires seeing the opposing case. Splitting them preserves both
    properties honestly -- round 1 gives genuinely uncontaminated reasoning
    (20 independent reads of the same evidence), round 2 gives real
    argument. Scoring keeps them apart for the same reason: an opening is
    evidence of independent skill, a rebuttal is evidence of responsiveness,
    and averaging the two would hide which one an agent is good at.
    """

    OPENING = "OPENING"
    REBUTTAL = "REBUTTAL"


class Signal(str, Enum):
    """
    The evidence categories an argument may be built on, and the axes agent
    accuracy is attributed across.

    This is the list the council is held to: every mandate declares which of
    these it is allowed to lean on (see `config/roster.py`), and every claim
    an agent makes is tagged with one. That tagging is what turns a
    leaderboard into something diagnostic -- not just "agent 7 was right"
    but "arguments grounded in PRICE_TREND beat arguments grounded in
    PE_RATIO this quarter", which is the finding that actually changes how
    the council is weighted.
    """

    NEWS = "NEWS"
    PRICE_TREND = "PRICE_TREND"
    PE_RATIO = "PE_RATIO"
    DEBT_TO_EQUITY = "DEBT_TO_EQUITY"
    ROE = "ROE"
    DIVIDEND = "DIVIDEND"
    SECTOR_TREND = "SECTOR_TREND"

    # Intraday signals. Separate values rather than reusing PRICE_TREND
    # because the roster forbids two agents on the same side from sharing a
    # signal set -- and because a claim about a 2-hour VWAP and one about a
    # 200-day average are not the same kind of evidence, however similar the
    # arithmetic looks.
    INTRADAY_VWAP = "INTRADAY_VWAP"
    INTRADAY_RANGE = "INTRADAY_RANGE"
    INTRADAY_TREND = "INTRADAY_TREND"
    INTRADAY_GAP = "INTRADAY_GAP"


class ClaimVerdict(str, Enum):
    """
    The outcome of checking one numeric claim against the archive.

    `UNVERIFIABLE` is deliberately not a failure. An agent citing a metric
    the database has no observation for has not lied -- it has cited
    something we cannot check -- and lumping that in with `CONTRADICTED`
    would punish honest citation of thin coverage exactly as hard as
    fabrication. The grounding score keeps them in separate buckets for
    that reason (see `domain/scoring/grounding.py`).
    """

    VERIFIED = "VERIFIED"
    CONTRADICTED = "CONTRADICTED"
    UNVERIFIABLE = "UNVERIFIABLE"


class ScoreStatus(str, Enum):
    """
    Whether a score can be computed yet.

    Grounding is always available the moment an argument exists -- the
    claims can be checked immediately. Prediction cannot: an agent with a
    30-day horizon has no predictive score for 30 days, and reporting a
    provisional one from partial elapsed time would reward whichever side
    the first few sessions happened to favour. `PENDING` is that honest
    "not yet", and it is a first-class state rather than a null.
    """

    AVAILABLE = "AVAILABLE"
    PENDING = "PENDING"
    NOT_APPLICABLE = "NOT_APPLICABLE"
