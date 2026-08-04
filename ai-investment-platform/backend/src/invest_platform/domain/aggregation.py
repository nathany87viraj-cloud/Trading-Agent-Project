"""
Turning a council's views into one target weight per instrument.

ARCHITECTURE.md section 5.4 puts aggregation between the council and the risk
gate: agents emit beliefs, this converts them into a proposed book, and the
gate then decides whether that book is allowed. Nothing here knows about
orders, cash, or the current portfolio -- it answers only "what does the
council collectively think we should hold?"

Consensus gating, and why it is not conviction-weighted
──────────────────────────────────────────────────────
The obvious design weights each agent's target by its conviction. The backtest
says that would be a mistake: across 41,091 resolved calls, conviction does not
predict whether an agent is right. `bull-momentum` is correct 61% of the time
when barely confident and 59% when maximally confident. Weighting by a number
with no predictive content adds variance to position sizing and nothing else.

So conviction is used for exactly one thing -- deciding whether an agent votes
at all, via the FLAT threshold it already crosses upstream -- and the weight
comes from AGREEMENT instead. A position is taken only when a supermajority of
voting agents fall on the same side, and it is sized from the mean target of
that winning side.

The bias this cannot fix, stated rather than hidden
──────────────────────────────────────────────────
The roster's bull and bear thresholds are not symmetric in practice: across the
universe, long views outnumber short roughly 2.3 to 1. Consensus gating
inherits that -- it will reach a long supermajority far more often than a short
one. That is a property of the mandates, not of this file, and the honest fix
is calibrating the thresholds rather than compensating here. `Consensus.
one_sided_roster` surfaces it so a caller can see when a "consensus" is really
just the roster's tilt.

Zero I/O; `domain/` may only import its own siblings.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from invest_platform.domain.enums import Direction, RecommendationStatus
from invest_platform.domain.models.recommendation import AgentRecommendation
from invest_platform.domain.value_objects import Weight

# Share of voting agents that must agree before a position is taken. 0.70 means
# roughly two-to-one: a 4-2 split acts, a 3-2 split does not.
DEFAULT_CONSENSUS_THRESHOLD = Decimal("0.70")

# Below this many voters, agreement is not evidence. Two agents both long is
# 100% consensus and almost no information -- and with 14 agents on the roster,
# a 2-0 vote means twelve lenses looked and declined to speak.
DEFAULT_MIN_VOTERS = 3


@dataclass(frozen=True)
class Consensus:
    """One instrument's aggregated verdict, with the arithmetic behind it."""

    instrument_id: str
    direction: Direction
    target_weight: Weight
    longs: int
    shorts: int
    flats: int
    abstained: int
    agreement: Decimal          # share of voters on the winning side
    threshold: Decimal
    reason: str

    @property
    def voters(self) -> int:
        """Agents expressing a DIRECTION. FLAT is a view, not a vote."""
        return self.longs + self.shorts

    @property
    def acted(self) -> bool:
        return self.direction != Direction.FLAT

    @property
    def one_sided_roster(self) -> bool:
        """
        True when every voter fell on the same side.

        Worth surfacing separately from `agreement`: unanimity reads as maximum
        confidence, but on a roster whose long views outnumber short 2.3 to 1
        it is also the most likely outcome of structural tilt. A caller
        reviewing why a position was taken should be able to see the
        difference between "the council debated and agreed" and "only one side
        ever spoke".
        """
        return self.voters > 0 and (self.longs == 0 or self.shorts == 0)


def aggregate(
    recommendations: list[AgentRecommendation],
    *,
    threshold: Decimal = DEFAULT_CONSENSUS_THRESHOLD,
    min_voters: int = DEFAULT_MIN_VOTERS,
) -> Consensus:
    """
    Collapse one instrument's council into a single proposed weight.

    Returns a FLAT `Consensus` rather than None when no position is warranted,
    because "the council looked and declined" is a result the caller should
    record. Silently omitting those instruments would make a cycle that
    examined twenty names indistinguishable from one that examined three.
    """
    if not recommendations:
        raise ValueError("aggregate() needs at least one recommendation")

    instrument_ids = {r.instrument_id for r in recommendations}
    if len(instrument_ids) != 1:
        raise ValueError(
            f"aggregate() takes one instrument's views, got {sorted(instrument_ids)}"
        )
    instrument_id = instrument_ids.pop()

    abstained = [r for r in recommendations if r.status != RecommendationStatus.OK]
    with_view = [r for r in recommendations if r.status == RecommendationStatus.OK]
    longs = [r for r in with_view if r.direction == Direction.LONG]
    shorts = [r for r in with_view if r.direction == Direction.SHORT]
    flats = [r for r in with_view if r.direction == Direction.FLAT]

    def flat(reason: str, agreement: Decimal = Decimal("0")) -> Consensus:
        return Consensus(
            instrument_id=instrument_id, direction=Direction.FLAT,
            target_weight=Weight.zero(), longs=len(longs), shorts=len(shorts),
            flats=len(flats), abstained=len(abstained), agreement=agreement,
            threshold=threshold, reason=reason,
        )

    voters = len(longs) + len(shorts)
    if voters == 0:
        return flat("no agent expressed a direction")
    if voters < min_voters:
        return flat(
            f"only {voters} of {len(recommendations)} agents voted "
            f"(minimum {min_voters}) — too few to call it agreement",
        )

    winners = longs if len(longs) >= len(shorts) else shorts
    agreement = Decimal(len(winners)) / Decimal(voters)
    if agreement < threshold:
        return flat(
            f"{len(longs)} long vs {len(shorts)} short — {agreement:.0%} agreement "
            f"is below the {threshold:.0%} bar",
            agreement,
        )

    # Sized from the MEAN of the winning side, not the sum. A sum makes the
    # position depend on how many agents happen to cover this lens, so adding a
    # mandate would silently increase every position it agrees with.
    mean_magnitude = sum(abs(r.target_weight.value) for r in winners) / Decimal(len(winners))
    direction = Direction.LONG if winners is longs else Direction.SHORT
    signed = mean_magnitude if direction == Direction.LONG else -mean_magnitude

    return Consensus(
        instrument_id=instrument_id,
        direction=direction,
        target_weight=Weight(signed.quantize(Decimal("0.0001"))),
        longs=len(longs), shorts=len(shorts), flats=len(flats),
        abstained=len(abstained),
        agreement=agreement, threshold=threshold,
        reason=(
            f"{len(winners)} of {voters} voting agents agree "
            f"({agreement:.0%} ≥ {threshold:.0%})"
        ),
    )


def aggregate_book(
    by_instrument: dict[str, list[AgentRecommendation]],
    *,
    threshold: Decimal = DEFAULT_CONSENSUS_THRESHOLD,
    min_voters: int = DEFAULT_MIN_VOTERS,
) -> dict[str, Consensus]:
    """Aggregate every instrument the cycle looked at, flats included."""
    return {
        instrument_id: aggregate(recs, threshold=threshold, min_voters=min_voters)
        for instrument_id, recs in by_instrument.items()
    }


def proposed_weights(book: dict[str, Consensus]) -> dict[str, Weight]:
    """
    The subset of a book that proposes an actual position.

    Flats are dropped here rather than earlier because `RiskCheckInput.
    proposed_target_weights` means "what this cycle wants to hold", and an
    explicit zero would read as "close this position" for a name the council
    simply had no opinion on. The distinction matters: the gate overlays this
    on the *current* book, so a spurious zero would liquidate a holding the
    council never discussed.
    """
    return {
        instrument_id: c.target_weight
        for instrument_id, c in book.items()
        if c.acted
    }
