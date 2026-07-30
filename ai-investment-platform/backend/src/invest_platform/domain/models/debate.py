"""
Claim and DebateArgument -- the structured half of what an agent says.

An LLM asked to argue a case will happily write "AAPL trades at a modest 22x
while earning a 31% return on equity" when the real figures are 41x and 141%.
Prose is unscoreable: to catch that, the numbers have to come out of the
argument as data, not be recovered from it by regex afterwards.

So an agent emits two things. `rationale` on the underlying
`AgentRecommendation` is the prose a human reads. `claims` here is the list
of specific, checkable assertions that prose rests on -- each one tagged with
the `Signal` it draws on and carrying the value the agent believes. Every
claim is then checked against the archive
(`domain/scoring/grounding.py`), which makes hallucinated figures a measured
quantity per agent rather than something a reader might happen to notice.

This is also what makes `AgentMandate.primary_signals` enforceable: a claim
tagged with a signal outside the agent's mandate is flagged, because an agent
straying outside its lens collapses back toward every other agent.

Zero I/O; `enums` and `recommendation` are the only imports, both zero-I/O
siblings inside `domain/`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from invest_platform.domain.enums import (
    DebateRound,
    DebateStance,
    RecommendationStatus,
    Signal,
)
from invest_platform.domain.models.recommendation import AgentRecommendation


@dataclass(frozen=True)
class Claim:
    """
    One checkable assertion inside an argument.

    `metric` is the archive's own metric name (`trailing_pe`, `roe`,
    `debt_to_equity`, ...) rather than free text, because a claim that cannot
    be looked up cannot be scored, and silently un-scoreable claims are how a
    grounding score drifts toward flattering.

    `value` is what the agent asserts. It is deliberately a plain float and
    not `Money`/`Weight`: these are the agent's *claims*, possibly wrong or
    fabricated, and coercing them through the money value objects would imply
    a validity they have not earned yet. They are compared against the
    archive and only then trusted.
    """

    signal: Signal
    metric: str
    value: float | None
    # What the agent concluded FROM the number, in its own words. Kept beside
    # the number because a correct figure can still support a nonsense
    # inference, and a reader reviewing a low-scoring agent needs to see
    # which of the two failed.
    interpretation: str = ""

    def __post_init__(self) -> None:
        if not self.metric or not self.metric.strip():
            raise ValueError("claim metric must not be empty")
        if self.metric != self.metric.strip().lower():
            raise ValueError(
                f"claim metric must match the archive's lowercase metric names, "
                f"got {self.metric!r}"
            )


@dataclass(frozen=True)
class DebateArgument:
    """
    One agent's contribution to one round of one debate.

    Wraps rather than replaces `AgentRecommendation`: the recommendation is
    still the single contract everything downstream consumes (the risk gate,
    the aggregator, the paper broker), and it already enforces views-not-
    orders and abstain-don't-crash. This adds only what a *debate* needs on
    top of a view -- which side, which round, and the checkable claims.
    """

    agent_key: str
    stance: DebateStance
    round: DebateRound
    recommendation: AgentRecommendation
    claims: tuple[Claim, ...] = field(default_factory=tuple)
    created_at: datetime | None = None
    # Set only on REBUTTAL rounds: the opening arguments this one is
    # answering. Recorded so that "did seeing the other side change its
    # mind?" is answerable after the fact, and so an OPENING can be proven
    # to have been written without any peer input.
    responds_to: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.agent_key:
            raise ValueError("agent_key must not be empty")
        if self.recommendation.agent_key != self.agent_key:
            raise ValueError(
                f"agent_key mismatch: argument says {self.agent_key!r} but its "
                f"recommendation says {self.recommendation.agent_key!r}"
            )

        # The independence guarantee, enforced rather than documented. An
        # OPENING that names peers it responded to was not written blind, and
        # scoring it as independent reasoning would be a lie about how it was
        # produced.
        if self.round == DebateRound.OPENING and self.responds_to:
            raise ValueError(
                f"{self.agent_key}: an OPENING argument must be written with no "
                f"peer input, but responds_to names "
                f"{list(self.responds_to)} -- only REBUTTAL rounds may see other "
                f"agents' arguments"
            )

        # An agent that abstained has no view, so it has nothing to ground.
        # Claims attached to an abstention would be scored as if the agent
        # had argued, inflating (or tanking) a score it never earned.
        if self.recommendation.status != RecommendationStatus.OK and self.claims:
            raise ValueError(
                f"{self.agent_key}: status={self.recommendation.status} carries no "
                f"view, so it must carry no claims either, got {len(self.claims)}"
            )

    @property
    def has_view(self) -> bool:
        return self.recommendation.has_view

    def claims_outside_mandate(self, permitted: tuple[Signal, ...]) -> tuple[Claim, ...]:
        """Claims drawing on evidence this agent's mandate does not cover."""
        allowed = set(permitted)
        return tuple(c for c in self.claims if c.signal not in allowed)
