"""
AgentMandate -- the fixed identity of one council member.

A mandate is what makes 20 agents worth running instead of 1 agent run 20
times. Twenty LLM calls over identical evidence with identical instructions
produce twenty rewordings of the same argument: the outputs correlate hard,
the "debate" becomes theatre, and the accuracy leaderboard measures sampling
noise. What breaks the correlation is giving each agent a genuinely
different *lens* -- a different subset of the evidence it is allowed to lean
on, and a different question it is asking of that evidence.

That is this class's whole job, and it is why `primary_signals` is a
required field rather than documentation. Because every mandate declares its
signals up front, and every claim is tagged with a signal, scores can be
attributed to the lens rather than to the agent: the useful output of a
quarter of debates is not "agent 14 has a 61% hit rate", it is "leverage
arguments beat valuation arguments in this regime". That finding is what
re-weights the council.

Zero I/O, standard library only, per `domain/`'s one rule
(ARCHITECTURE.md section 4).
"""
from __future__ import annotations

from dataclasses import dataclass

from invest_platform.domain.enums import AgentFamily, DebateStance, RiskProfile, Signal


@dataclass(frozen=True)
class AgentMandate:
    """
    One council member's assigned lens. Immutable: a mandate that drifted
    between debates would make its own score history meaningless, because
    two debates would no longer be measuring the same agent.
    """

    key: str
    display_name: str
    stance: DebateStance
    family: AgentFamily
    risk_profile: RiskProfile
    # One line, in plain language, of what this agent is looking for. This
    # is the seed of its system prompt, and it is also what gets shown on
    # the dashboard next to its score -- a leaderboard of opaque keys tells
    # a reader nothing about *why* one lens beat another.
    thesis: str
    # The evidence this agent may build on. Enforced, not advisory: a claim
    # tagged with a signal outside this set means the agent argued outside
    # its mandate, which collapses it back toward every other agent and is
    # the exact failure this field exists to prevent.
    primary_signals: tuple[Signal, ...]

    def __post_init__(self) -> None:
        if not self.key or not self.key.strip():
            raise ValueError("key must not be empty")
        if self.key != self.key.strip().lower():
            raise ValueError(
                f"key must be lowercase and unpadded (it appears in URLs, "
                f"table rows, and score history), got {self.key!r}"
            )
        if not self.display_name.strip():
            raise ValueError(f"{self.key}: display_name must not be empty")
        if not self.thesis.strip():
            raise ValueError(f"{self.key}: thesis must not be empty")
        if not self.primary_signals:
            raise ValueError(
                f"{self.key}: primary_signals must not be empty -- an agent with no "
                f"declared lens is indistinguishable from every other agent, which "
                f"defeats the point of running a roster"
            )
        if len(set(self.primary_signals)) != len(self.primary_signals):
            raise ValueError(f"{self.key}: primary_signals contains duplicates")

    def permits(self, signal: Signal) -> bool:
        """Whether this agent is allowed to build on `signal`."""
        return signal in self.primary_signals

    @property
    def is_bull(self) -> bool:
        return self.stance == DebateStance.BULL
