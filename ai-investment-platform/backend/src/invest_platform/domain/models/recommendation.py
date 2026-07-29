"""
AgentRecommendation -- the one thing every agent produces, whether it's a
50-line quant screen or an LLM analyst reading a 10-K (ARCHITECTURE.md
section 3.3's `Agent` protocol: "The council doesn't know or care which is
which"). This shape is the entire contract between an agent and everything
downstream of it.

Two structural decisions carried over directly from ARCHITECTURE.md:

- **Views, not orders** (section 1.2). `direction` + `target_weight` say
  what the agent believes and how strongly; there is no `action` field,
  because "sell" is ambiguous without knowing the current position.
  Turning a view into an order is `PortfolioService`'s job (M3), which
  hasn't been built yet -- this class doesn't reach for it.
- **Abstention over failure** (section 5.2). A crashing, timed-out, or
  malformed agent must never fail the whole cycle. `status` carries that
  outcome, and `__post_init__` enforces the corresponding shape: an `OK`
  recommendation must carry a complete view; anything else must carry
  none of it. A `FAILED` agent that also smuggles in a `direction` would
  be silently trusted by a naive aggregator, so that combination is
  rejected here, at construction, rather than left for the aggregation
  layer to notice (or not) later.

Zero I/O, zero external imports -- `enums` and `value_objects` are the
only imports, and both are themselves zero-I/O siblings within `domain/`,
per `domain/`'s one rule (ARCHITECTURE.md section 4).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

from invest_platform.domain.enums import Direction, RecommendationStatus
from invest_platform.domain.value_objects import Weight, to_decimal

# ARCHITECTURE.md section 1.2's field spec: "target_weight: 0.0 - 0.10
# (fraction of NAV it would allocate)". This is a single agent's own bet
# size, not a portfolio-level net exposure figure -- much narrower than
# the +/-100% range `Weight` itself allows.
_MAX_AGENT_TARGET_WEIGHT = Decimal("0.10")


@dataclass(frozen=True)
class AgentRecommendation:
    """
    One agent's output for one instrument in one cycle.

    `conviction` and `confidence` are deliberately separate axes
    (ARCHITECTURE.md section 1.2): "I strongly believe this stock goes up,
    but my analysis is thin" is a real, useful, and different state from
    "I'm not sure, but if I'm right about direction I'm quite sure of the
    magnitude." Conflating them into one score would throw that
    distinction away before the aggregation layer ever gets to use it.
    """

    agent_key: str
    instrument_id: str
    status: RecommendationStatus
    direction: Direction | None = None
    target_weight: Weight | None = None
    conviction: Decimal | None = None
    confidence: Decimal | None = None
    horizon_days: int | None = None
    rationale: str | None = None
    key_factors: tuple[str, ...] = field(default_factory=tuple)
    risks: tuple[str, ...] = field(default_factory=tuple)
    evidence_refs: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.agent_key:
            raise ValueError("agent_key must not be empty")
        if not self.instrument_id:
            raise ValueError("instrument_id must not be empty")

        if self.status == RecommendationStatus.OK:
            self._validate_ok_view()
        else:
            self._validate_no_view()

    def _validate_ok_view(self) -> None:
        status = self.status
        if self.direction is None:
            raise ValueError(f"status={status} requires a direction, got None")
        if self.target_weight is None:
            raise ValueError(f"status={status} requires a target_weight, got None")
        if self.conviction is None:
            raise ValueError(f"status={status} requires conviction, got None")
        if self.confidence is None:
            raise ValueError(f"status={status} requires confidence, got None")
        if self.horizon_days is None:
            raise ValueError(f"status={status} requires horizon_days, got None")

        conviction = to_decimal(self.conviction, field_name="conviction")
        object.__setattr__(self, "conviction", conviction)
        if not (Decimal("0") <= conviction <= Decimal("1")):
            raise ValueError(f"conviction must be within [0, 1], got {conviction}")

        confidence = to_decimal(self.confidence, field_name="confidence")
        object.__setattr__(self, "confidence", confidence)
        if not (Decimal("0") <= confidence <= Decimal("1")):
            raise ValueError(f"confidence must be within [0, 1], got {confidence}")

        if self.horizon_days <= 0:
            raise ValueError(f"horizon_days must be positive, got {self.horizon_days}")

        target_magnitude = abs(self.target_weight.value)
        if target_magnitude > _MAX_AGENT_TARGET_WEIGHT:
            raise ValueError(
                f"target_weight magnitude must be within [0, {_MAX_AGENT_TARGET_WEIGHT}] "
                f"(ARCHITECTURE.md 1.2 -- a single agent's own bet size), "
                f"got {self.target_weight.value}"
            )

        if self.direction == Direction.FLAT and not self.target_weight.is_zero:
            raise ValueError(
                f"direction=FLAT requires target_weight=0, got {self.target_weight.value} "
                f"-- a flat view that also carries a nonzero position size is contradictory"
            )

    def _validate_no_view(self) -> None:
        status = self.status
        carried_fields = {
            "direction": self.direction,
            "target_weight": self.target_weight,
            "conviction": self.conviction,
            "confidence": self.confidence,
            "horizon_days": self.horizon_days,
        }
        populated = [name for name, value in carried_fields.items() if value is not None]
        if populated:
            raise ValueError(
                f"status={status} must not carry a view, but found: {', '.join(populated)} "
                f"-- an agent that abstained, failed, or timed out must not smuggle in "
                f"direction/target_weight/conviction/confidence/horizon_days "
                f"(ARCHITECTURE.md 5.2)"
            )

    @classmethod
    def abstain(
        cls,
        agent_key: str,
        instrument_id: str,
        *,
        status: RecommendationStatus = RecommendationStatus.ABSTAINED,
        rationale: str | None = None,
    ) -> AgentRecommendation:
        """
        Convenience factory for the "one repair attempt, then abstain" flow
        (ARCHITECTURE.md section 5.2/6.2): malformed LLM output, a timeout,
        or an unhandled exception all collapse to a recommendation that
        carries no view, so the cycle can proceed without this agent.
        """
        if status == RecommendationStatus.OK:
            raise ValueError("abstain() cannot be used to construct an OK recommendation")
        return cls(
            agent_key=agent_key,
            instrument_id=instrument_id,
            status=status,
            rationale=rationale,
        )

    @property
    def has_view(self) -> bool:
        return self.status == RecommendationStatus.OK
