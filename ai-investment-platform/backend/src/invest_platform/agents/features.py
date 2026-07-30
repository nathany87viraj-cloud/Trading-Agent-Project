"""
Technical features computed from price history.

These are the `PRICE_TREND` and `SECTOR_TREND` signals the roster's mandates
argue from, and they are deliberately plain arithmetic over the bars already
in `MarketContext` -- no indicator library, no hidden state. Every deterministic
agent that cites a trend figure gets it from here, which is what makes two
agents' claims about the same trend comparable: they are literally the same
number, not two implementations that agree to three decimal places.

All math is `Decimal`. `PriceBar` stores `Decimal` and `value_objects.to_decimal`
refuses floats outright, for the reason spelled out there -- float arithmetic on
prices loses precision silently, and a feature that feeds a conviction score is
exactly where that would go unnoticed. The one place a float is tolerated is at
the database boundary (`from_db_float` below), which converts via `str` and says
so.

Zero I/O; `domain/` models are the only imports.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation

from invest_platform.domain.models.market_context import PriceBar

# Feature keys, named once here so agents and the context builder can't drift
# apart on spelling. These are also the `metric` values that appear in a
# Claim, so they must match what the grounding scorer looks up.
SMA_50 = "sma_50"
SMA_200 = "sma_200"
CLOSE = "close"
RETURN_1M_PCT = "return_1m_pct"
RETURN_3M_PCT = "return_3m_pct"
RETURN_12M_PCT = "return_12m_pct"
DRAWDOWN_FROM_HIGH_PCT = "drawdown_from_high_pct"
EXTENSION_ABOVE_SMA200_PCT = "extension_above_sma200_pct"
TREND_SPREAD_PCT = "trend_spread_pct"

# Peer/sector keys (populated from sector aggregates, not from one instrument).
SECTOR_RETURN_3M_PCT = "sector_return_3m_pct"
RELATIVE_STRENGTH_3M_PCT = "relative_strength_3m_pct"
SECTOR_MEDIAN_ROE = "sector_median_roe"

# Roughly one month, one quarter, and one year of US trading sessions. Named
# because a bare `21` in a slice is the kind of constant that gets "fixed" to
# 30 by someone thinking in calendar days.
SESSIONS_1M = 21
SESSIONS_3M = 63
SESSIONS_12M = 252


def from_db_float(value: float | int | None) -> Decimal | None:
    """
    Convert a SQLite REAL to Decimal at the database boundary.

    This is the one sanctioned float -> Decimal conversion in the codebase.
    It goes through `str` so the Decimal matches the shortest representation
    that round-trips the float, rather than the float's exact binary value
    (`Decimal(0.1)` is 0.1000000000000000055511151231257827, which is true and
    useless). Precision was already lost when the number became a REAL in
    schema.sql -- documented there as a Phase 0 shortcut -- so this converts
    honestly rather than pretending to recover it.
    """
    if value is None:
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def _sorted_closes(bars: tuple[PriceBar, ...]) -> list[Decimal]:
    return [bar.close for bar in sorted(bars, key=lambda b: b.ts)]


def sma(bars: tuple[PriceBar, ...], window: int) -> Decimal | None:
    """
    Simple moving average of the last `window` closes.

    Returns None -- not a partial average -- when there is less history than
    the window. A "200-day average" computed from 40 bars is a different
    statistic wearing the same name, and an agent that acted on it would be
    making a trend call on a fifth of the evidence it claims.
    """
    if window <= 0:
        raise ValueError(f"window must be positive, got {window}")
    closes = _sorted_closes(bars)
    if len(closes) < window:
        return None
    recent = closes[-window:]
    return sum(recent) / Decimal(len(recent))


def return_pct(bars: tuple[PriceBar, ...], sessions: int) -> Decimal | None:
    """Percent change over the last `sessions` sessions."""
    closes = _sorted_closes(bars)
    # sessions+1 closes bound `sessions` intervals.
    if len(closes) < sessions + 1:
        return None
    start, end = closes[-(sessions + 1)], closes[-1]
    if start == 0:
        return None
    return ((end / start) - Decimal("1")) * Decimal("100")


def drawdown_from_high_pct(bars: tuple[PriceBar, ...], sessions: int = SESSIONS_12M) -> Decimal | None:
    """
    How far below its trailing high the latest close sits, as a negative
    percent (0 means at the high).

    Uses intraday highs rather than closes: the peak an instrument actually
    traded at is the level a drawdown is measured from, and using closes
    understates every drawdown by the size of the peak session's upper wick.
    """
    ordered = sorted(bars, key=lambda b: b.ts)
    if not ordered:
        return None
    window = ordered[-sessions:] if len(ordered) > sessions else ordered
    peak = max(bar.high for bar in window)
    if peak == 0:
        return None
    last = window[-1].close
    return ((last / peak) - Decimal("1")) * Decimal("100")


def spread_pct(value: Decimal | None, baseline: Decimal | None) -> Decimal | None:
    """`value` relative to `baseline`, as a percent. None if either is missing."""
    if value is None or baseline is None or baseline == 0:
        return None
    return ((value / baseline) - Decimal("1")) * Decimal("100")


def compute_technical_features(bars: tuple[PriceBar, ...]) -> dict[str, Decimal]:
    """
    Every price-derived feature the deterministic roster can argue from.

    Features that can't be computed from the available history are OMITTED
    rather than defaulted to zero. This is load-bearing: an agent looks up its
    feature and abstains when it is absent, so a missing key becomes an honest
    "no view" instead of a confident view built on a zero that means "no data".
    """
    features: dict[str, Decimal] = {}
    if not bars:
        return features

    ordered = sorted(bars, key=lambda b: b.ts)
    features[CLOSE] = ordered[-1].close

    for key, window in ((SMA_50, 50), (SMA_200, 200)):
        value = sma(bars, window)
        if value is not None:
            features[key] = value

    for key, sessions in (
        (RETURN_1M_PCT, SESSIONS_1M),
        (RETURN_3M_PCT, SESSIONS_3M),
        (RETURN_12M_PCT, SESSIONS_12M),
    ):
        value = return_pct(bars, sessions)
        if value is not None:
            features[key] = value

    dd = drawdown_from_high_pct(bars)
    if dd is not None:
        features[DRAWDOWN_FROM_HIGH_PCT] = dd

    extension = spread_pct(features.get(CLOSE), features.get(SMA_200))
    if extension is not None:
        features[EXTENSION_ABOVE_SMA200_PCT] = extension

    # 50-day vs 200-day: positive means the classic "golden cross" trend-up
    # configuration, negative the "death cross". Expressed as a percentage
    # spread rather than a boolean so conviction can scale with how decisive
    # the cross is -- a 0.1% gap and a 15% gap are not the same signal.
    trend = spread_pct(features.get(SMA_50), features.get(SMA_200))
    if trend is not None:
        features[TREND_SPREAD_PCT] = trend

    return features
