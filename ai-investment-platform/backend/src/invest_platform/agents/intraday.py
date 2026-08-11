"""
The eight intraday agents.

Each reads one feature from `intraday_features.py`, converts it to a stance in
[0, 1] with the same `ramp` the daily roster uses, and cites the number it
argued from. Identical machinery to `deterministic.py` — the difference is
entirely which features they read and how fast their theses resolve.

Where the thresholds come from
──────────────────────────────
Measured, not chosen. `backend/scripts/calibrate_intraday.py` samples what
each ramp actually receives across 20 symbols and 539 sessions, and places
`weak` at the median and `strong` at the 95th percentile — so "decisive" means
"rarer than nineteen observations in twenty" rather than "bigger than a number
that felt right".

That distinction is not academic. The first pass here was guessed from the
scale of the features and put 36% of the VWAP pair's readings at maximum
conviction, and 20% of the opening range's — repeating the daily roster's
original mistake, which saturated 47% of the time. The guessed VWAP endpoint
was 0.8 ATR units against a measured p95 of 4.4: wrong by five and a half
times, in the direction that makes an agent look confident.

Re-run the script when the universe or the interval changes. A threshold
calibrated on 5-minute bars for twenty mega-caps is not a law of nature.

Volatility-scaled, not absolute
───────────────────────────────
Where a threshold is a price move, it is expressed in units of the stock's own
ATR rather than in percent. A 0.5% move is a normal ten minutes for NVDA and a
notable session for PG; a fixed percentage threshold would make one agent
permanently excited and the other permanently silent.
"""
from __future__ import annotations

from decimal import Decimal

from invest_platform.agents import intraday_features as IF
from invest_platform.agents.base import DeterministicAgent, Reading, gated_blend, ramp
from invest_platform.config.intraday_roster import INTRADAY_MANDATES
from invest_platform.domain.enums import Signal
from invest_platform.domain.models.market_context import MarketContext

# ── VWAP ─────────────────────────────────────────────────────────────────
# In ATR units: being a full ATR above the session VWAP is a stretched tape,
# not a strong one, so the bull's ramp tops out well before that.
VWAP_FLAT = Decimal("1.7")
VWAP_DECISIVE = Decimal("4.4")   # multiples of ATR

# ── opening range ────────────────────────────────────────────────────────
# Position within the first half-hour's range: 0 is the low, 1 the high.
# A break is anything past those, and the ramp only starts near the edge --
# sitting mid-range is the absence of a signal, not a weak one.
RANGE_EDGE = Decimal("1.03")
RANGE_BROKEN = Decimal("2.39")

# ── intraday trend ───────────────────────────────────────────────────────
# One-hour vs three-hour average, in ATR units.
TREND_FLAT = Decimal("0.7")
TREND_DECISIVE = Decimal("2.2")

# ── gap ──────────────────────────────────────────────────────────────────
GAP_FLAT = Decimal("2.4")        # multiples of ATR
GAP_DECISIVE = Decimal("8.0")
# A gap with no volume behind it is an overnight imbalance, not news. Used as
# a qualifier via gated_blend, so it damps conviction rather than vetoing:
# the gap is still evidence, just weaker evidence.
RVOL_THIN = Decimal("0.94")
RVOL_HEAVY = Decimal("1.86")


def _atr_units(context: MarketContext, key: str) -> Decimal | None:
    """
    A percent feature expressed in multiples of the stock's own ATR.

    None when either input is missing, or when ATR is zero -- dividing by it
    would produce an infinity that ramps to maximum conviction, which is the
    most confident possible statement derived from the least information.
    """
    value = context.technical_features.get(key)
    atr = context.technical_features.get(IF.ATR_PCT)
    if value is None or atr is None or atr <= 0:
        return None
    return value / atr


class _IntradayAgent(DeterministicAgent):
    """Every thesis here resolves within the session."""

    horizon_days = 1


class VwapSupportBull(_IntradayAgent):
    """Holding above the session's volume-weighted average."""

    def _assess(self, context: MarketContext):
        distance = _atr_units(context, IF.VWAP_DISTANCE_PCT)
        if distance is None:
            return None
        raw = context.technical_features[IF.VWAP_DISTANCE_PCT]
        vwap = context.technical_features.get(IF.VWAP)
        return (
            ramp(distance, weak=VWAP_FLAT, strong=VWAP_DECISIVE),
            (
                Reading(Signal.INTRADAY_VWAP, IF.VWAP_DISTANCE_PCT, raw,
                        f"trading {raw:+.2f}% against a session VWAP of "
                        f"{vwap:.2f}" if vwap is not None
                        else f"trading {raw:+.2f}% against the session VWAP"),
            ),
        )


class VwapRejectionBear(_IntradayAgent):
    """Failing below the session's volume-weighted average."""

    def _assess(self, context: MarketContext):
        distance = _atr_units(context, IF.VWAP_DISTANCE_PCT)
        if distance is None:
            return None
        raw = context.technical_features[IF.VWAP_DISTANCE_PCT]
        return (
            ramp(-distance, weak=VWAP_FLAT, strong=VWAP_DECISIVE),
            (
                Reading(Signal.INTRADAY_VWAP, IF.VWAP_DISTANCE_PCT, raw,
                        f"trading {raw:+.2f}% against the session VWAP"),
            ),
        )


class OpeningRangeBreakoutBull(_IntradayAgent):
    """Broken above the first half-hour's high."""

    def _assess(self, context: MarketContext):
        position = context.technical_features.get(IF.OPENING_RANGE_POSITION)
        if position is None:
            return None
        high = context.technical_features.get(IF.OPENING_RANGE_HIGH)
        return (
            ramp(position, weak=RANGE_EDGE, strong=RANGE_BROKEN),
            (
                Reading(Signal.INTRADAY_RANGE, IF.OPENING_RANGE_POSITION, position,
                        f"sits at {position:.2f} of the opening range"
                        + (f", whose high was {high:.2f}" if high is not None else "")),
            ),
        )


class OpeningRangeBreakdownBear(_IntradayAgent):
    """Broken below the first half-hour's low."""

    def _assess(self, context: MarketContext):
        position = context.technical_features.get(IF.OPENING_RANGE_POSITION)
        if position is None:
            return None
        low = context.technical_features.get(IF.OPENING_RANGE_LOW)
        # Mirrored about the range: 0 is the low, so 1 - position measures the
        # break downward on the same scale the bull uses upward.
        return (
            ramp(Decimal("1") - position, weak=RANGE_EDGE, strong=RANGE_BROKEN),
            (
                Reading(Signal.INTRADAY_RANGE, IF.OPENING_RANGE_POSITION, position,
                        f"sits at {position:.2f} of the opening range"
                        + (f", whose low was {low:.2f}" if low is not None else "")),
            ),
        )


class IntradayUptrendBull(_IntradayAgent):
    """One-hour average above the three-hour, by more than the noise."""

    def _assess(self, context: MarketContext):
        trend = _atr_units(context, IF.INTRADAY_TREND_PCT)
        if trend is None:
            return None
        raw = context.technical_features[IF.INTRADAY_TREND_PCT]
        return (
            ramp(trend, weak=TREND_FLAT, strong=TREND_DECISIVE),
            (
                Reading(Signal.INTRADAY_TREND, IF.INTRADAY_TREND_PCT, raw,
                        f"one-hour average {raw:+.2f}% against the three-hour"),
            ),
        )


class IntradayDowntrendBear(_IntradayAgent):
    """One-hour average below the three-hour, by more than the noise."""

    def _assess(self, context: MarketContext):
        trend = _atr_units(context, IF.INTRADAY_TREND_PCT)
        if trend is None:
            return None
        raw = context.technical_features[IF.INTRADAY_TREND_PCT]
        return (
            ramp(-trend, weak=TREND_FLAT, strong=TREND_DECISIVE),
            (
                Reading(Signal.INTRADAY_TREND, IF.INTRADAY_TREND_PCT, raw,
                        f"one-hour average {raw:+.2f}% against the three-hour"),
            ),
        )


class GapContinuationBull(_IntradayAgent):
    """Gapped up on real volume — repricing, not an imbalance."""

    def _assess(self, context: MarketContext):
        gap = _atr_units(context, IF.GAP_FROM_PRIOR_CLOSE_PCT)
        if gap is None:
            return None
        raw = context.technical_features[IF.GAP_FROM_PRIOR_CLOSE_PCT]
        readings = [
            Reading(Signal.INTRADAY_GAP, IF.GAP_FROM_PRIOR_CLOSE_PCT, raw,
                    f"opened {raw:+.2f}% from the prior close"),
        ]
        scores = [ramp(gap, weak=GAP_FLAT, strong=GAP_DECISIVE)]

        rvol = context.technical_features.get(IF.RELATIVE_VOLUME)
        if rvol is not None:
            # Qualifier, not a veto: a thin gap is weaker evidence of news,
            # not proof of its absence.
            scores.append(ramp(rvol, weak=RVOL_THIN, strong=RVOL_HEAVY))
            readings.append(
                Reading(Signal.INTRADAY_GAP, IF.RELATIVE_VOLUME, rvol,
                        f"on {rvol:.2f}x the usual volume for this point in the day")
            )
        return gated_blend(*scores), tuple(readings)


class GapBreakdownBear(_IntradayAgent):
    """Gapped down on real volume — informed selling, not thin-market noise."""

    def _assess(self, context: MarketContext):
        gap = _atr_units(context, IF.GAP_FROM_PRIOR_CLOSE_PCT)
        if gap is None:
            return None
        raw = context.technical_features[IF.GAP_FROM_PRIOR_CLOSE_PCT]
        readings = [
            Reading(Signal.INTRADAY_GAP, IF.GAP_FROM_PRIOR_CLOSE_PCT, raw,
                    f"opened {raw:+.2f}% from the prior close"),
        ]
        scores = [ramp(-gap, weak=GAP_FLAT, strong=GAP_DECISIVE)]

        rvol = context.technical_features.get(IF.RELATIVE_VOLUME)
        if rvol is not None:
            scores.append(ramp(rvol, weak=RVOL_THIN, strong=RVOL_HEAVY))
            readings.append(
                Reading(Signal.INTRADAY_GAP, IF.RELATIVE_VOLUME, rvol,
                        f"on {rvol:.2f}x the usual volume for this point in the day")
            )
        return gated_blend(*scores), tuple(readings)


_BY_KEY: dict[str, type[_IntradayAgent]] = {
    "intraday-bull-vwap": VwapSupportBull,
    "intraday-bear-vwap": VwapRejectionBear,
    "intraday-bull-range": OpeningRangeBreakoutBull,
    "intraday-bear-range": OpeningRangeBreakdownBear,
    "intraday-bull-trend": IntradayUptrendBull,
    "intraday-bear-trend": IntradayDowntrendBear,
    "intraday-bull-gap": GapContinuationBull,
    "intraday-bear-gap": GapBreakdownBear,
}


def build_all() -> tuple[_IntradayAgent, ...]:
    """Every intraday agent, in roster order."""
    missing = {m.key for m in INTRADAY_MANDATES} - set(_BY_KEY)
    if missing:
        raise RuntimeError(
            f"intraday mandates with no implementation: {sorted(missing)}. "
            f"A mandate that silently never runs is worse than one that fails "
            f"loudly -- the council would report a roster it does not have."
        )
    return tuple(_BY_KEY[m.key](m) for m in INTRADAY_MANDATES)
