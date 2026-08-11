"""
The intraday roster: four mirror pairs, eight agents.

Separate from `roster.py` rather than folded into it, because mixing horizons
inside one council would be an aggregation bug wearing a feature's clothes.
The daily agents state theses over 30 to 180 days; these state them over
hours. Averaging a "buy, 90-day view" with a "sell, two-hour view" produces a
number that is not a view about anything.

Mirror pairs, same rule as the daily roster
───────────────────────────────────────────
Each pair reads the SAME feature and asks the opposite question, so either
conclusion stays reachable from the same evidence. No two agents on the same
side share a signal set -- eight agents all reading VWAP would not decorrelate,
they would fail together, and their unanimity would look like confirmation
rather than redundancy.

Horizons are stated in the same `horizon_days` field the daily agents use,
because the scorer and the submission ledger both key on it. An intraday
horizon is a fraction of a day, so these carry 1 -- resolved against the next
daily close. That is a real limitation and it is the honest one available:
the archive holds 5-minute bars, so a same-session exit could be scored
precisely, but the resolution path in `predictive.py` works in daily sessions.
Scoring these properly needs an intraday resolver, which is the next thing to
build, not something to fake with a fractional day here.
"""
from __future__ import annotations

from invest_platform.domain.enums import (
    AgentFamily as _F,
    DebateStance as _St,
    RiskProfile as _R,
    Signal as _S,
)
from invest_platform.domain.models.mandate import AgentMandate

_BULL, _BEAR = _St.BULL, _St.BEAR
_QUANT = _F.QUANT

INTRADAY_MANDATES: tuple[AgentMandate, ...] = (
    # ── VWAP ─────────────────────────────────────────────────────────────
    # The session's volume-weighted average is where the day's business
    # actually happened, which is why desks measure execution against it.
    AgentMandate(
        key="intraday-bull-vwap",
        display_name="VWAP support (bull)",
        stance=_BULL, family=_QUANT, risk_profile=_R.NEUTRAL,
        thesis="Price is holding above the volume-weighted average, so the "
               "session's buyers are the ones setting the level.",
        primary_signals=(_S.INTRADAY_VWAP,),
    ),
    AgentMandate(
        key="intraday-bear-vwap",
        display_name="VWAP rejection (bear)",
        stance=_BEAR, family=_QUANT, risk_profile=_R.NEUTRAL,
        thesis="Price is failing below the volume-weighted average, so rallies "
               "are being sold into where the volume actually sits.",
        primary_signals=(_S.INTRADAY_VWAP,),
    ),

    # ── opening range ────────────────────────────────────────────────────
    # The first 30 minutes clear the overnight imbalance; a break of that
    # range is the session choosing a direction.
    AgentMandate(
        key="intraday-bull-range",
        display_name="Opening range breakout (bull)",
        stance=_BULL, family=_QUANT, risk_profile=_R.SEEKING,
        thesis="Price has broken above the first half-hour's range, and a "
               "session that establishes a high tends to keep testing it.",
        primary_signals=(_S.INTRADAY_RANGE,),
    ),
    AgentMandate(
        key="intraday-bear-range",
        display_name="Opening range breakdown (bear)",
        stance=_BEAR, family=_QUANT, risk_profile=_R.SEEKING,
        thesis="Price has broken below the first half-hour's range, and the "
               "buyers who defended it have stopped.",
        primary_signals=(_S.INTRADAY_RANGE,),
    ),

    # ── intraday trend ───────────────────────────────────────────────────
    # One hour against three: the intraday analogue of the daily 50/200 pair,
    # qualified by volatility so a trend inside the noise does not count.
    AgentMandate(
        key="intraday-bull-trend",
        display_name="Intraday uptrend (bull)",
        stance=_BULL, family=_QUANT, risk_profile=_R.NEUTRAL,
        thesis="The one-hour average is above the three-hour and the spread is "
               "wide relative to the stock's own range, so the drift is real.",
        primary_signals=(_S.INTRADAY_TREND,),
    ),
    AgentMandate(
        key="intraday-bear-trend",
        display_name="Intraday downtrend (bear)",
        stance=_BEAR, family=_QUANT, risk_profile=_R.NEUTRAL,
        thesis="The one-hour average is below the three-hour by more than the "
               "stock's usual range, so the slide is not noise.",
        primary_signals=(_S.INTRADAY_TREND,),
    ),

    # ── gap ──────────────────────────────────────────────────────────────
    # An overnight gap on heavy volume is news being priced; on light volume
    # it is an imbalance that tends to fill.
    AgentMandate(
        key="intraday-bull-gap",
        display_name="Gap continuation (bull)",
        stance=_BULL, family=_QUANT, risk_profile=_R.SEEKING,
        thesis="The stock gapped up on heavier-than-usual volume, which is "
               "repricing rather than an overnight imbalance.",
        primary_signals=(_S.INTRADAY_GAP,),
    ),
    AgentMandate(
        key="intraday-bear-gap",
        display_name="Gap breakdown (bear)",
        stance=_BEAR, family=_QUANT, risk_profile=_R.SEEKING,
        thesis="The stock gapped down on heavier-than-usual volume, so the "
               "selling is informed rather than thin-market noise.",
        primary_signals=(_S.INTRADAY_GAP,),
    ),
)


def _validate() -> None:
    """
    Enforced at import, like the daily roster's.

    A roster that is unbalanced or duplicated is not a bug you want to find
    from a suspiciously one-sided backtest three weeks later.
    """
    keys = [m.key for m in INTRADAY_MANDATES]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate mandate keys in the intraday roster")

    bulls = [m for m in INTRADAY_MANDATES if m.stance is _BULL]
    bears = [m for m in INTRADAY_MANDATES if m.stance is _BEAR]
    if len(bulls) != len(bears):
        raise ValueError(
            f"intraday roster is unbalanced: {len(bulls)} bull, {len(bears)} bear. "
            f"A council that cannot reach one conclusion is not measuring anything."
        )

    for side, label in ((bulls, "bull"), (bears, "bear")):
        seen: dict[frozenset, str] = {}
        for mandate in side:
            signals = frozenset(mandate.primary_signals)
            if signals in seen:
                raise ValueError(
                    f"{label}s {seen[signals]!r} and {mandate.key!r} read the same "
                    f"signals; duplicated lenses fail together and their agreement "
                    f"looks like confirmation"
                )
            seen[signals] = mandate.key


_validate()


def mirror_pairs() -> tuple[tuple[str, str], ...]:
    """(bull key, bear key) for each shared signal set."""
    by_signals: dict[frozenset, dict[str, str]] = {}
    for mandate in INTRADAY_MANDATES:
        signals = frozenset(mandate.primary_signals)
        by_signals.setdefault(signals, {})[mandate.stance.value] = mandate.key
    return tuple(
        (pair["BULL"], pair["BEAR"])
        for pair in by_signals.values()
        if "BULL" in pair and "BEAR" in pair
    )
