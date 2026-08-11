"""
Turning a direction into a trade: entry, target, stop.

The council says "LONG NVDA, conviction 0.6" and stops. That is a view, not
something anyone can act on. This adds the two prices that make it actionable
and, more importantly, make it *falsifiable*: with a target and a stop, "was
this call right" has a definite answer that does not depend on when somebody
felt like closing.

Scaled by volatility, never fixed
─────────────────────────────────
Both distances are multiples of the stock's own ATR rather than a percentage
or a dollar amount. A $0.50 target is a rounding error on NVDA and an
ambitious afternoon on PG; a fixed 1% target is hit constantly by one and
almost never by the other. Expressed in ATR units, "one average range" means
the same thing everywhere, which is the only way one rule can govern twenty
instruments.

The reward-to-risk ratio is a hypothesis, not a detail
──────────────────────────────────────────────────────
Target and stop multiples decide the hit rate you need to break even, and the
relationship is unforgiving:

    target 1.0 / stop 1.0  ->  need 50.0% of calls right
    target 1.0 / stop 0.7  ->  need 41.2%
    target 2.0 / stop 1.0  ->  need 33.3%

Wider targets need a lower hit rate but are reached less often, and the two
effects very nearly cancel. Nothing here assumes they do not: the defaults
below are a starting hypothesis, and `intraday_resolver.py` measures what the
hit rate actually is at these multiples. Changing them changes the question,
so they are stated once, here, rather than passed around as magic numbers.

Zero I/O; `domain/` may only import its own siblings.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from invest_platform.domain.enums import Direction

# One average range up, seven tenths down. Slightly better than even money, so
# a coin-flip signal loses slowly rather than breaking even -- which is the
# honest default for a system with no demonstrated edge. Breakeven hit rate is
# 0.7 / (1.0 + 0.7) = 41.2%.
TARGET_ATR_MULTIPLE = Decimal("1.0")
STOP_ATR_MULTIPLE = Decimal("0.7")

# Below this, ATR is either a data artefact or a stock that has not traded, and
# the resulting levels would sit inside the spread -- a "target" a single tick
# would reach.
MIN_ATR_PCT = Decimal("0.02")


@dataclass(frozen=True)
class ExitLevels:
    """Where to get in, where to take profit, where to admit it is wrong."""

    direction: Direction
    entry: Decimal
    target: Decimal
    stop: Decimal
    atr_pct: Decimal
    target_atr_multiple: Decimal
    stop_atr_multiple: Decimal

    @property
    def reward_risk(self) -> Decimal:
        """Distance to target over distance to stop."""
        risk = abs(self.entry - self.stop)
        if risk == 0:
            return Decimal("0")
        return abs(self.target - self.entry) / risk

    @property
    def breakeven_hit_rate(self) -> Decimal:
        """
        The share of calls that must reach target for this to break even.

        Reported alongside the levels because it is the number that decides
        whether a hit rate is good news. 55% sounds strong until you notice
        the geometry needed 60%.
        """
        reward = abs(self.target - self.entry)
        risk = abs(self.entry - self.stop)
        total = reward + risk
        if total == 0:
            return Decimal("0")
        return risk / total

    def as_dict(self) -> dict[str, float | str]:
        return {
            "direction": self.direction.value,
            "entry": float(self.entry),
            "target": float(self.target),
            "stop": float(self.stop),
            "atr_pct": float(self.atr_pct),
            "reward_risk": float(self.reward_risk),
            "breakeven_hit_rate": float(self.breakeven_hit_rate),
        }


def exit_levels(
    *,
    direction: Direction,
    entry: Decimal,
    atr_pct: Decimal,
    target_multiple: Decimal = TARGET_ATR_MULTIPLE,
    stop_multiple: Decimal = STOP_ATR_MULTIPLE,
) -> ExitLevels | None:
    """
    Target and stop for one directional call.

    None rather than an exception for an unusable input: a FLAT view has
    nothing to exit, and a stock with no measurable range has no scale to
    place levels on. Both are ordinary situations the caller should skip, not
    errors it should handle.
    """
    if direction not in (Direction.LONG, Direction.SHORT):
        return None
    if entry <= 0 or atr_pct < MIN_ATR_PCT:
        return None

    # ATR is a percent of price, so convert to a distance in price terms once
    # and apply it both ways.
    unit = entry * atr_pct / Decimal("100")
    reward = unit * target_multiple
    risk = unit * stop_multiple

    if direction == Direction.LONG:
        target, stop = entry + reward, entry - risk
    else:
        target, stop = entry - reward, entry + risk

    # A short whose stop is below zero is not a trade, it is arithmetic that
    # ran out of room. Only reachable on a near-worthless instrument.
    if target <= 0 or stop <= 0:
        return None

    return ExitLevels(
        direction=direction,
        entry=entry,
        target=target,
        stop=stop,
        atr_pct=atr_pct,
        target_atr_multiple=target_multiple,
        stop_atr_multiple=stop_multiple,
    )
