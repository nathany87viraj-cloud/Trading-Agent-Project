"""
Predictive score: was the agent's call right, and was it right for the
confidence it claimed?

This is the other half of accuracy, and unlike grounding it CANNOT be
computed when the argument is written. An agent with a 30-day horizon has no
predictive score for 30 days, and there is no honest shortcut: scoring it
early from partial elapsed time would reward whichever side the first few
sessions happened to favour, which is noise dressed as skill. `ScoreStatus.
PENDING` is that "not yet", and it is a real state rather than a null.

Why a Brier score rather than a hit rate
────────────────────────────────────────
A hit rate treats "LONG at conviction 0.51" and "LONG at conviction 0.99" as
the same call, so the cheapest way to top a hit-rate leaderboard is to claim
maximum conviction on everything -- exactly the behaviour a council must not
reward, because conviction is what the aggregator weights positions by.

The Brier score is the standard proper scoring rule for this: with the
agent's conviction read as its stated probability of being directionally
right, `brier = (conviction - outcome)^2`, lower is better. A hedged wrong
call at 0.5 costs 0.25; a strident wrong call at 0.95 costs 0.90. It is
*proper*, meaning an agent minimises its expected score only by reporting its
true belief -- there is no conviction-inflation strategy that beats honesty.

`skill` then reports `1 - 4 * brier`, which rescales so that:
    +1.0  = perfectly confident and right
     0.0  = no better than a 0.5 coin flip (brier 0.25)
    -3.0  = perfectly confident and wrong
Zero means "added nothing", which is the number worth comparing against, and
a negative skill correctly reads as worse than not having spoken.

Pure computation. Takes the forward return already measured and passes back a
report; the price lookup belongs to `infrastructure/`.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from invest_platform.domain.enums import Direction, ScoreStatus

# A move smaller than this is treated as no move at all, so a stock that
# closes 0.02% up does not count as a win for every bull in the room. Set at
# 50bps: below that, transaction costs and the bid-ask spread dominate, so
# calling it a directional success would be scoring noise.
FLAT_BAND_PCT = 0.5


@dataclass(frozen=True)
class PredictiveReport:
    """One agent's predictive result for one argument, once resolvable."""

    status: ScoreStatus
    direction: Direction | None = None
    conviction: float | None = None
    forward_return_pct: float | None = None
    directional_hit: bool | None = None
    brier: float | None = None
    horizon_days: int | None = None
    sessions_elapsed: int | None = None
    note: str = ""

    @property
    def skill(self) -> float | None:
        """
        Brier rescaled so 0.0 is a coin flip and +1.0 is confident and right.
        None whenever the score is not yet available.
        """
        if self.brier is None:
            return None
        return 1.0 - 4.0 * self.brier

    @property
    def is_resolved(self) -> bool:
        return self.status == ScoreStatus.AVAILABLE


def score_prediction(
    *,
    direction: Direction | None,
    conviction: Decimal | float | None,
    horizon_days: int | None,
    forward_return_pct: float | None,
    sessions_elapsed: int | None,
    flat_band_pct: float = FLAT_BAND_PCT,
) -> PredictiveReport:
    """
    Score one directional call against what actually happened.

    `forward_return_pct` is the percent change from the debate's as-of close
    to the close `horizon_days` later. `sessions_elapsed` is how many trading
    sessions the archive actually has since the debate -- the caller measures
    it, and it is what decides PENDING vs AVAILABLE. Passing a
    `forward_return_pct` computed over a shorter span than the horizon would
    silently score a 30-day call on 3 days of evidence, so the two are
    checked against each other here rather than trusted.
    """
    # No directional bet was made, so there is nothing to be right about.
    # FLAT is a legitimate view (see AgentRecommendation), just not a scoreable
    # prediction, and folding it in as a "miss" would penalise correct caution.
    if direction is None or direction == Direction.FLAT:
        return PredictiveReport(
            status=ScoreStatus.NOT_APPLICABLE,
            direction=direction,
            horizon_days=horizon_days,
            note="no directional view to score",
        )
    if direction not in (Direction.LONG, Direction.SHORT):
        return PredictiveReport(
            status=ScoreStatus.NOT_APPLICABLE,
            direction=direction,
            horizon_days=horizon_days,
            note=f"{direction.value} is not a directional bet this scorer resolves",
        )

    if horizon_days is None or conviction is None:
        return PredictiveReport(
            status=ScoreStatus.NOT_APPLICABLE,
            direction=direction,
            note="prediction lacks a horizon or conviction, so it cannot be scored",
        )

    conviction_f = float(conviction)

    # Not enough time has passed. Report PENDING with how far along it is,
    # rather than a provisional number that would be read as a result.
    if (
        forward_return_pct is None
        or sessions_elapsed is None
        or sessions_elapsed < horizon_days
    ):
        return PredictiveReport(
            status=ScoreStatus.PENDING,
            direction=direction,
            conviction=conviction_f,
            horizon_days=horizon_days,
            sessions_elapsed=sessions_elapsed,
            note=(
                f"{sessions_elapsed if sessions_elapsed is not None else 0}"
                f"/{horizon_days} sessions elapsed"
            ),
        )

    # Inside the flat band the move is indistinguishable from noise, so
    # neither side gets credit for it.
    if abs(forward_return_pct) < flat_band_pct:
        return PredictiveReport(
            status=ScoreStatus.NOT_APPLICABLE,
            direction=direction,
            conviction=conviction_f,
            forward_return_pct=forward_return_pct,
            horizon_days=horizon_days,
            sessions_elapsed=sessions_elapsed,
            note=(
                f"move of {forward_return_pct:+.2f}% is inside the "
                f"±{flat_band_pct}% flat band; not scored either way"
            ),
        )

    hit = (
        forward_return_pct > 0
        if direction == Direction.LONG
        else forward_return_pct < 0
    )
    outcome = 1.0 if hit else 0.0
    brier = (conviction_f - outcome) ** 2

    return PredictiveReport(
        status=ScoreStatus.AVAILABLE,
        direction=direction,
        conviction=conviction_f,
        forward_return_pct=forward_return_pct,
        directional_hit=hit,
        brier=brier,
        horizon_days=horizon_days,
        sessions_elapsed=sessions_elapsed,
    )
