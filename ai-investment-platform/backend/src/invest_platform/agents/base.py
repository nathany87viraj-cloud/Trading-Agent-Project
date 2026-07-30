"""
The deterministic agent base class.

ARCHITECTURE.md section 3.3 describes one `Agent` protocol that "the council
doesn't know or care" the implementation of -- a 50-line quant screen and an
LLM analyst produce the same `AgentRecommendation`. This is the quant half of
that protocol: an agent reads named values out of a `MarketContext`, maps them
through a threshold ramp, and emits a view plus the claims it rests on.

Why the quant agents are worth having alongside the LLM ones
────────────────────────────────────────────────────────────
They cannot hallucinate. A deterministic agent's claims are the values it
actually read, so its grounding score is 1.0 by construction -- and that makes
the 14 of them a *control group*: their predictive scores measure whether the
lens works with zero model noise mixed in. If the LLM agents can't beat them,
the LLM is contributing nothing, which is the single most useful thing this
council can report.

The three-way outcome, which is the honesty rule of this file
────────────────────────────────────────────────────────────
    data missing            -> ABSTAINED  (no view; nothing to score)
    data present, no case   -> OK + FLAT  (a real view: "not here")
    data present, case      -> OK + LONG/SHORT

Collapsing the first two would be the easy mistake and it corrupts the
leaderboard in opposite directions: scoring a missing-data abstention as FLAT
credits an agent with correct caution it never exercised, and scoring a
genuine "this is too expensive to be long" as an abstention throws away the
agent's most common correct call. `AgentRecommendation` already refuses to let
a non-OK status carry a view, so the distinction is enforced downstream too.

Zero I/O. `domain/` and `agents.features` are the only imports; the caller
supplies the assembled `MarketContext`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from decimal import Decimal

from invest_platform.domain.enums import (
    DebateRound,
    DebateStance,
    Direction,
    RecommendationStatus,
    Signal,
)
from invest_platform.domain.models.debate import Claim, DebateArgument
from invest_platform.domain.models.mandate import AgentMandate
from invest_platform.domain.models.market_context import MarketContext
from invest_platform.domain.models.recommendation import AgentRecommendation
from invest_platform.domain.value_objects import Weight

# The most a single agent may propose (AgentRecommendation enforces the same
# ceiling; mirrored here so the scaling math can't produce a value that gets
# rejected at construction).
MAX_TARGET_WEIGHT = Decimal("0.10")

# Below this, a signal isn't worth a position. An agent whose ramp lands under
# it returns FLAT -- it looked, and its lens says nothing here.
MIN_ACTIONABLE_CONVICTION = Decimal("0.15")


def ramp(value: Decimal, *, weak: Decimal, strong: Decimal) -> Decimal:
    """
    Map `value` onto [0, 1] by linear interpolation, clamped at both ends.

    `weak` is the level worth zero conviction and `strong` the level worth
    full conviction. Passing `weak > strong` inverts the ramp, which is how
    lower-is-better metrics work: a value agent uses `weak=30, strong=10` so a
    P/E of 10 scores 1.0 and a P/E of 30 scores 0.

    A ramp rather than a threshold on purpose. A boolean "is P/E < 15" throws
    away the difference between 14.9 and 6, and it makes conviction a step
    function -- which the Brier score in `domain/scoring/predictive.py` would
    then punish, since it rewards calibration and a step function is not
    calibrated.
    """
    if weak == strong:
        raise ValueError(f"ramp needs distinct endpoints, got weak == strong == {weak}")
    fraction = (value - weak) / (strong - weak)
    return min(Decimal("1"), max(Decimal("0"), fraction))


# How much a fully-failing qualifier can cut conviction. At 0.5, a qualifier
# scoring 0 halves the thesis and one scoring 1 leaves it intact -- it can
# weaken a case but never create or destroy one outright.
QUALIFIER_FLOOR = Decimal("0.5")


def gated_blend(primary: Decimal, *qualifiers: Decimal) -> Decimal:
    """
    Combine a thesis-defining signal with signals that only qualify it.

    Every mandate on this roster has one signal that decides whether its thesis
    exists at all, plus others that make the case stronger or weaker. A value
    agent's P/E is the thesis; its ROE is a qualifier. An income agent's yield
    is the thesis; the payout ratio is coverage.

    A plain average gets this catastrophically wrong, and it is worth stating
    the failure concretely because it looks reasonable until you run it. AAPL
    at 40.9x earnings scores 0 on cheapness -- there is no value case at any
    threshold. Its 141% ROE clamps to 1. Averaged, that is 0.5, and the *value*
    agent takes a 5%-of-NAV long position in the most expensive name it can
    see, on the strength of a signal that was only ever meant to qualify. The
    income agent did the same thing on a 0.32% dividend yield because the
    payout ratio was safe -- a yield that low is not an income thesis, it is
    the absence of one.

    So the primary gates the result: `primary * (FLOOR + (1-FLOOR) * mean(q))`.
    A vetoed primary stays vetoed no matter how good the qualifiers look, and a
    weak qualifier still costs real conviction rather than being averaged away.

    This is deliberately NOT a plain product either. A product lets any single
    weak qualifier zero out an otherwise sound thesis, turning every
    multi-signal agent into an AND gate that abstains far more often than its
    mandate intends -- a quality name with unremarkable leverage still has a
    case, just a smaller one.
    """
    if not (Decimal("0") <= primary <= Decimal("1")):
        raise ValueError(f"primary score must be within [0, 1], got {primary}")
    if not qualifiers:
        return primary
    mean_q = sum(qualifiers) / Decimal(len(qualifiers))
    return primary * (QUALIFIER_FLOOR + (Decimal("1") - QUALIFIER_FLOOR) * mean_q)


@dataclass(frozen=True)
class Reading:
    """
    One value an agent looked up, kept together with the claim it supports.

    Bundling them is what guarantees the claims an agent publishes are the
    same numbers its conviction was computed from. If claims were assembled
    separately -- re-read, re-rounded, re-derived -- an agent could score a
    perfect 1.0 on grounding while its actual reasoning used something else,
    and the grounding score would be measuring the wrong thing entirely.
    """

    signal: Signal
    metric: str
    value: Decimal
    # A plain statement of what the number IS -- never an assertion that the
    # agent's thesis holds. The distinction matters because a claim is meant to
    # be checkable, and while the grounding scorer verifies `value`, nothing
    # verifies this prose. The first draft got it wrong: the valuation bear
    # rendered "return on equity of only 48.7% to justify it" for GOOGL, where
    # 48.7% is excellent and the "only" was pure editorial, written on the
    # assumption the short case held. Directional argument belongs in the
    # mandate's thesis and in the rationale's verdict, both of which are clearly
    # the agent's opinion; a claim is where the reader should find facts.
    interpretation: str

    def to_claim(self) -> Claim:
        # float() only at the Claim boundary: Claim.value is deliberately a
        # plain float because claims are assertions to be checked, not trusted
        # money values (see domain/models/debate.py).
        return Claim(
            signal=self.signal,
            metric=self.metric,
            value=float(self.value),
            interpretation=self.interpretation,
        )


class DeterministicAgent(ABC):
    """
    Base for the 14 computable mandates.

    Subclasses implement `_assess`, returning either None (this lens has
    nothing to say because the data it needs is absent) or a conviction plus
    the readings behind it. Everything else -- direction from stance, weight
    from conviction, the abstain/flat/view split, claim assembly -- is handled
    once, here, so 14 agents can't drift into 14 slightly different
    interpretations of what abstaining means.
    """

    def __init__(self, mandate: AgentMandate) -> None:
        self.mandate = mandate

    @property
    def key(self) -> str:
        return self.mandate.key

    @abstractmethod
    def _assess(
        self, context: MarketContext
    ) -> tuple[Decimal, tuple[Reading, ...]] | None:
        """
        Score this instrument through the agent's lens.

        Return None when a required input is missing -- that becomes an
        abstention. Return (conviction in [0,1], readings) otherwise; a
        conviction below MIN_ACTIONABLE_CONVICTION becomes a FLAT view.
        """

    # The horizon each agent's thesis is stated over. Declared per-agent
    # because it is what the predictive scorer measures against: a momentum
    # call and a valuation call are both "right" on completely different
    # clocks, and scoring them over a shared window would just measure which
    # lens happens to match the chosen window.
    horizon_days: int = 30

    # How much the agent trusts its own inputs, independent of how strong the
    # signal is (ARCHITECTURE.md 1.2's two-axis split). Deterministic agents
    # sit high but not at 1.0: the arithmetic is exact, the fundamentals
    # underneath it are a yfinance snapshot with no restatement history.
    confidence: Decimal = Decimal("0.75")

    def evaluate(
        self, context: MarketContext, *, round: DebateRound = DebateRound.OPENING
    ) -> DebateArgument:
        """Run the lens over one instrument and package the result."""
        assessment = self._assess(context)

        if assessment is None:
            return self._abstain(
                context,
                round,
                rationale=(
                    f"{self.mandate.display_name}: required inputs "
                    f"({', '.join(s.value for s in self.mandate.primary_signals)}) "
                    f"are not available for {context.symbol} as of "
                    f"{context.as_of.date().isoformat()}."
                ),
            )

        conviction, readings = assessment
        claims = tuple(r.to_claim() for r in readings)

        if conviction < MIN_ACTIONABLE_CONVICTION:
            direction, weight = Direction.FLAT, Weight.zero()
            verdict = "no position"
        else:
            direction = (
                Direction.LONG if self.mandate.is_bull else Direction.SHORT
            )
            # Scale the bet with conviction, then quantise to basis points --
            # a target weight of 0.0637291... implies a precision this screen
            # does not have.
            weight = Weight(
                (MAX_TARGET_WEIGHT * conviction).quantize(Decimal("0.0001"))
            )
            verdict = f"{direction.value.lower()} at {weight.as_percent:.2f}% of NAV"

        recommendation = AgentRecommendation(
            agent_key=self.key,
            instrument_id=context.instrument_id,
            status=RecommendationStatus.OK,
            direction=direction,
            target_weight=weight,
            conviction=conviction.quantize(Decimal("0.0001")),
            confidence=self.confidence,
            horizon_days=self.horizon_days,
            rationale=self._rationale(context, readings, verdict),
            key_factors=tuple(r.interpretation for r in readings),
            evidence_refs=tuple(f"{r.metric}={r.value}" for r in readings),
        )
        return DebateArgument(
            agent_key=self.key,
            stance=self.mandate.stance,
            round=round,
            recommendation=recommendation,
            claims=claims,
            created_at=context.as_of,
        )

    def _abstain(
        self, context: MarketContext, round: DebateRound, *, rationale: str
    ) -> DebateArgument:
        return DebateArgument(
            agent_key=self.key,
            stance=self.mandate.stance,
            round=round,
            recommendation=AgentRecommendation.abstain(
                self.key, context.instrument_id, rationale=rationale
            ),
            created_at=context.as_of,
        )

    def _rationale(
        self, context: MarketContext, readings: tuple[Reading, ...], verdict: str
    ) -> str:
        facts = "; ".join(r.interpretation for r in readings)
        return (
            f"{self.mandate.display_name} on {context.symbol}: {facts}. "
            f"Verdict: {verdict}."
        )

    # ── lookup helpers ──────────────────────────────────────────────────
    #
    # Both return None on a missing key rather than raising or defaulting,
    # because "absent" is a first-class outcome here (it becomes an
    # abstention) and a KeyError inside an agent would take down a cycle that
    # ARCHITECTURE.md 5.2 says must survive one agent's failure.

    @staticmethod
    def feature(context: MarketContext, key: str) -> Decimal | None:
        return context.technical_features.get(key)

    @staticmethod
    def fundamental(context: MarketContext, key: str) -> Decimal | None:
        if not context.fundamentals:
            return None
        value = context.fundamentals.get(key)
        # The context builder stores Decimals; anything else means a caller
        # bypassed it, and silently coercing would hide that.
        return value if isinstance(value, Decimal) else None

    @staticmethod
    def peer(context: MarketContext, key: str) -> Decimal | None:
        return context.peer_stats.get(key)
