"""
Features computed from intraday bars.

The daily roster reads 50- and 200-day averages, which at 2pm hold exactly the
values they held at 9:31 and will hold at 15:59. Ask those agents a question
mid-session and they answer about yesterday. So an intraday council needs its
own features, and this is them.

Same discipline as `features.py`: plain Decimal arithmetic over bars already in
hand, no indicator library, no hidden state, and features that cannot be
computed are OMITTED rather than defaulted. A missing key becomes an honest
abstention downstream; a zero would become a confident view built on nothing.

Regular hours only, and why that is not a detail
────────────────────────────────────────────────
Every function here filters to the regular session first. Extended-hours bars
are 59% of what the provider returns at a median volume 86x thinner -- 2,863
shares against 246,949. A VWAP computed across them is dragged around by
prints nobody could have traded, and an opening range that begins at 4am is
not an opening range. The filter is applied here, once, rather than trusted to
every caller.

Point-in-time
─────────────
`as_of` truncates the series before anything is computed. An intraday feature
is trivially easy to contaminate -- the session's high is not knowable at 2pm,
only the high *so far* -- and that mistake produces a backtest that looks
extraordinary for reasons that have nothing to do with the signal.
"""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from invest_platform.domain.models.market_context import PriceBar
from invest_platform.utils.sessions import is_regular_session, session_date

# Feature keys. Named once so agents, claims, and the grounding scorer cannot
# drift apart on spelling.
VWAP = "vwap"
VWAP_DISTANCE_PCT = "vwap_distance_pct"
SESSION_RETURN_PCT = "session_return_pct"
OPENING_RANGE_HIGH = "opening_range_high"
OPENING_RANGE_LOW = "opening_range_low"
OPENING_RANGE_POSITION = "opening_range_position"
INTRADAY_TREND_PCT = "intraday_trend_pct"
ATR_PCT = "atr_pct"
GAP_FROM_PRIOR_CLOSE_PCT = "gap_from_prior_close_pct"
RELATIVE_VOLUME = "relative_volume"
BARS_ELAPSED = "bars_elapsed"

# The opening range is the first 30 minutes -- six 5-minute bars. Long enough
# for the overnight order imbalance to clear, short enough to leave most of the
# session for a break of it to mean something.
OPENING_RANGE_MINUTES = 30

# Short and long intraday windows, in bars. At 5 minutes these are one hour
# against three, the intraday analogue of the daily 50/200 pair: long enough to
# be more than noise, short enough to move during a session.
TREND_SHORT_BARS = 12
TREND_LONG_BARS = 36

# Bars for the volatility estimate the exit price is scaled from. 78 five-minute
# bars is one full regular session.
ATR_BARS = 78

# Below this many bars into the session, intraday features are noise: a VWAP
# over three prints is just the price, and an opening range is not yet formed.
MIN_BARS_FOR_FEATURES = 6


def regular_session_bars(
    bars: tuple[PriceBar, ...], as_of: datetime | None = None
) -> tuple[PriceBar, ...]:
    """Regular-hours bars at or before `as_of`, chronological."""
    out = [b for b in bars if is_regular_session(b.ts)]
    if as_of is not None:
        out = [b for b in out if b.ts <= as_of]
    return tuple(sorted(out, key=lambda b: b.ts))


def current_session_bars(
    bars: tuple[PriceBar, ...], as_of: datetime | None = None
) -> tuple[PriceBar, ...]:
    """
    Just today's regular-hours bars, up to `as_of`.

    Session date comes from exchange-local time, not UTC: a 20:30 UTC bar in
    winter belongs to the previous New York afternoon, so grouping on the UTC
    date would split one session in two.
    """
    session = regular_session_bars(bars, as_of)
    if not session:
        return ()
    today = session_date(session[-1].ts)
    return tuple(b for b in session if session_date(b.ts) == today)


def _typical_price(bar: PriceBar) -> Decimal:
    """(high + low + close) / 3 — the standard VWAP input."""
    return (bar.high + bar.low + bar.close) / Decimal("3")


def vwap(bars: tuple[PriceBar, ...]) -> Decimal | None:
    """
    Volume-weighted average price across `bars`.

    None when volume is missing or zero throughout: an unweighted mean would
    be a different statistic wearing this one's name, and the agents that
    reference VWAP mean the volume-weighted one specifically.
    """
    total_value = Decimal("0")
    total_volume = Decimal("0")
    for bar in bars:
        if bar.volume is None or bar.volume <= 0:
            continue
        volume = Decimal(bar.volume)
        total_value += _typical_price(bar) * volume
        total_volume += volume
    if total_volume == 0:
        return None
    return total_value / total_volume


def atr_pct(bars: tuple[PriceBar, ...], periods: int = ATR_BARS) -> Decimal | None:
    """
    Average true range over `periods` bars, as a percent of the last close.

    True range rather than high-minus-low, so a bar that gaps away from the
    previous close reports the whole move rather than only the part after the
    open. Expressed as a percent so a $600 stock and a $30 stock are on the
    same scale -- this number sizes the exit target, and an absolute range
    would make every target a function of share price.
    """
    if len(bars) < 2:
        return None
    window = bars[-(periods + 1):]
    ranges: list[Decimal] = []
    for prev, cur in zip(window, window[1:]):
        ranges.append(max(
            cur.high - cur.low,
            abs(cur.high - prev.close),
            abs(cur.low - prev.close),
        ))
    if not ranges:
        return None
    last_close = bars[-1].close
    if last_close <= 0:
        return None
    return (sum(ranges) / Decimal(len(ranges))) / last_close * Decimal("100")


def _sma_close(bars: tuple[PriceBar, ...], window: int) -> Decimal | None:
    if len(bars) < window:
        return None
    closes = [b.close for b in bars[-window:]]
    return sum(closes) / Decimal(len(closes))


def compute_intraday_features(
    bars: tuple[PriceBar, ...],
    as_of: datetime | None = None,
    prior_close: Decimal | None = None,
) -> dict[str, Decimal]:
    """
    Every intraday feature the intraday roster can argue from.

    `bars` is the 5-minute series; `prior_close` is the previous session's
    daily close, supplied by the caller because it comes from a different
    interval and this module does no I/O.
    """
    features: dict[str, Decimal] = {}

    session = current_session_bars(bars, as_of)
    if len(session) < MIN_BARS_FOR_FEATURES:
        # Early in the session there is not enough to say anything. Returning
        # nothing makes every agent abstain, which is the honest answer at
        # 09:35 rather than a view derived from three prints.
        return features

    last = session[-1]
    features[BARS_ELAPSED] = Decimal(len(session))

    session_vwap = vwap(session)
    if session_vwap is not None and session_vwap > 0:
        features[VWAP] = session_vwap
        features[VWAP_DISTANCE_PCT] = (
            (last.close - session_vwap) / session_vwap * Decimal("100")
        )

    session_open = session[0].open
    if session_open > 0:
        features[SESSION_RETURN_PCT] = (
            (last.close - session_open) / session_open * Decimal("100")
        )

    # Opening range: the first 30 minutes, and where price sits within it now.
    # 0 is the low, 1 the high, and values outside [0,1] are a break of it --
    # which is the whole point of measuring it.
    or_bars = session[:max(1, OPENING_RANGE_MINUTES // 5)]
    or_high = max(b.high for b in or_bars)
    or_low = min(b.low for b in or_bars)
    features[OPENING_RANGE_HIGH] = or_high
    features[OPENING_RANGE_LOW] = or_low
    if or_high > or_low:
        features[OPENING_RANGE_POSITION] = (last.close - or_low) / (or_high - or_low)

    # Intraday trend uses the full regular-hours series, not just today: at
    # 09:45 the current session holds nine bars, too few for a 36-bar average,
    # and a trend that only exists after lunch is not much use.
    full = regular_session_bars(bars, as_of)
    short = _sma_close(full, TREND_SHORT_BARS)
    long_ = _sma_close(full, TREND_LONG_BARS)
    if short is not None and long_ is not None and long_ > 0:
        features[INTRADAY_TREND_PCT] = (short - long_) / long_ * Decimal("100")

    atr = atr_pct(full)
    if atr is not None:
        features[ATR_PCT] = atr

    if prior_close is not None and prior_close > 0:
        features[GAP_FROM_PRIOR_CLOSE_PCT] = (
            (session_open - prior_close) / prior_close * Decimal("100")
        )

    # Volume so far today against the same number of bars on prior sessions.
    # Compared at the same point in the session rather than against a daily
    # average, since volume is U-shaped across a session and a flat comparison
    # would call every morning heavy and every lunchtime light.
    rel = _relative_volume(full, len(session))
    if rel is not None:
        features[RELATIVE_VOLUME] = rel

    return features


def _relative_volume(
    full: tuple[PriceBar, ...], bars_today: int, lookback_sessions: int = 10
) -> Decimal | None:
    """Today's volume so far, over the median of the same window on prior days."""
    by_session: dict[str, list[PriceBar]] = {}
    for bar in full:
        by_session.setdefault(session_date(bar.ts), []).append(bar)

    dates = sorted(by_session)
    if len(dates) < 2:
        return None

    today_volume = sum(
        Decimal(b.volume) for b in by_session[dates[-1]][:bars_today]
        if b.volume is not None
    )
    if today_volume <= 0:
        return None

    priors: list[Decimal] = []
    for day in dates[-(lookback_sessions + 1):-1]:
        volume = sum(
            Decimal(b.volume) for b in by_session[day][:bars_today]
            if b.volume is not None
        )
        if volume > 0:
            priors.append(volume)
    if not priors:
        return None

    priors.sort()
    median = priors[len(priors) // 2]
    return today_volume / median if median > 0 else None
