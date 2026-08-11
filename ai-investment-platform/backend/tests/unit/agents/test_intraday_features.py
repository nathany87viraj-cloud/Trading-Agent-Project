"""
Tests for intraday features.

Two classes of bug matter here and neither raises an exception:

Look-ahead. An intraday feature is trivially easy to contaminate — the
session's high is not knowable at 2pm, only the high *so far* — and a leak
produces a backtest that looks extraordinary for reasons unrelated to the
signal.

Session contamination. Extended-hours bars are 45% of what the provider
returns at a fraction of the volume. Including them silently drags VWAP toward
prints nobody could trade and starts the "opening range" at 4am.
"""
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from invest_platform.agents import intraday_features as IF
from invest_platform.domain.models.market_context import PriceBar

ET_OPEN_UTC = 13  # 09:30 ET in August is 13:30 UTC


def _bar(ts: datetime, close: float, *, high=None, low=None,
         open_=None, volume=10_000) -> PriceBar:
    c = Decimal(str(close))
    return PriceBar(
        ts=ts,
        open=Decimal(str(open_)) if open_ is not None else c,
        high=Decimal(str(high)) if high is not None else c + Decimal("0.5"),
        low=Decimal(str(low)) if low is not None else c - Decimal("0.5"),
        close=c,
        volume=volume,
    )


def _session(day="2026-08-10", n=78, start_price=100.0, step=0.1, volume=10_000):
    """One regular session of 5-minute bars, 09:30 ET onward."""
    base = datetime.fromisoformat(f"{day}T{ET_OPEN_UTC}:30:00+00:00")
    return tuple(
        _bar(base + timedelta(minutes=5 * i), start_price + step * i, volume=volume)
        for i in range(n)
    )


class TestSessionFiltering:
    def test_extended_hours_bars_are_excluded(self):
        """
        45% of provider output is extended-hours at ~1% of regular volume.
        Letting them in drags VWAP toward prints nobody could trade.
        """
        pre = _bar(datetime.fromisoformat("2026-08-10T09:00:00+00:00"), 50.0)
        post = _bar(datetime.fromisoformat("2026-08-10T22:00:00+00:00"), 200.0)
        bars = (pre,) + _session() + (post,)

        kept = IF.regular_session_bars(bars)
        assert len(kept) == 78
        assert all(Decimal("99") < b.close < Decimal("110") for b in kept)

    def test_a_full_session_is_exactly_78_five_minute_bars(self):
        """09:30–16:00 is 6.5 hours: the arithmetic check on the whole filter."""
        assert len(IF.regular_session_bars(_session())) == 78

    def test_current_session_uses_exchange_local_date(self):
        """
        A UTC-date grouping would split one session across two buckets in
        winter, when the New York afternoon runs past midnight UTC.
        """
        yesterday = _session("2026-08-07")
        today = _session("2026-08-10")
        assert len(IF.current_session_bars(yesterday + today)) == 78


class TestPointInTime:
    def test_as_of_truncates_the_series(self):
        bars = _session()
        noon = datetime.fromisoformat("2026-08-10T16:00:00+00:00")
        seen = IF.current_session_bars(bars, as_of=noon)
        assert seen
        assert all(b.ts <= noon for b in seen)
        assert len(seen) < len(bars)

    def test_features_at_noon_cannot_see_the_afternoon(self):
        """
        The load-bearing test. An afternoon spike must not move a feature
        computed at noon.
        """
        morning = _session(n=30)
        spike = tuple(
            _bar(datetime.fromisoformat("2026-08-10T18:00:00+00:00") + timedelta(minutes=5 * i),
                 500.0)
            for i in range(20)
        )
        noon = datetime.fromisoformat("2026-08-10T16:00:00+00:00")

        without = IF.compute_intraday_features(morning, as_of=noon)
        with_future = IF.compute_intraday_features(morning + spike, as_of=noon)
        assert without == with_future


class TestAbstentionOverGuessing:
    def test_too_few_bars_yields_no_features_at_all(self):
        """
        At 09:35 a VWAP over one print is just the price and the opening range
        does not exist. Returning nothing makes every agent abstain, which is
        the honest answer.
        """
        assert IF.compute_intraday_features(_session(n=3)) == {}

    def test_vwap_is_none_without_volume(self):
        """
        An unweighted mean is a different statistic wearing this one's name,
        and the agents citing VWAP mean the volume-weighted one.
        """
        novol = tuple(
            PriceBar(ts=b.ts, open=b.open, high=b.high, low=b.low,
                     close=b.close, volume=None)
            for b in _session()
        )
        assert IF.vwap(novol) is None

    def test_atr_needs_at_least_two_bars(self):
        assert IF.atr_pct(_session(n=1)) is None


class TestFeatureArithmetic:
    def test_vwap_weights_by_volume(self):
        """A heavy print near the end should pull VWAP toward it."""
        base = datetime.fromisoformat("2026-08-10T13:30:00+00:00")
        light = [_bar(base + timedelta(minutes=5 * i), 100.0, high=100.0, low=100.0,
                      volume=100) for i in range(5)]
        heavy = [_bar(base + timedelta(minutes=30), 200.0, high=200.0, low=200.0,
                      volume=10_000)]
        value = IF.vwap(tuple(light + heavy))
        assert value > Decimal("190")  # dominated by the heavy bar

    def test_opening_range_position_marks_a_breakout(self):
        """>1 means price is above the first half-hour's high — the signal."""
        base = datetime.fromisoformat("2026-08-10T13:30:00+00:00")
        opening = [_bar(base + timedelta(minutes=5 * i), 100.0, high=101.0, low=99.0)
                   for i in range(6)]
        after = [_bar(base + timedelta(minutes=30 + 5 * i), 105.0, high=105.5, low=104.5)
                 for i in range(10)]
        f = IF.compute_intraday_features(tuple(opening + after))
        assert f[IF.OPENING_RANGE_POSITION] > 1

    def test_atr_is_scaled_to_price(self):
        """
        Percent, not dollars: this number sizes the exit target, and an
        absolute range would make every target a function of share price.

        Both series move 1% a bar with a 1% intrabar range, so a $10 stock and
        a $1000 stock must report the same ATR% despite a 100x price gap.
        """
        def proportional(start: float) -> tuple:
            base = datetime.fromisoformat("2026-08-10T13:30:00+00:00")
            bars = []
            price = Decimal(str(start))
            for i in range(30):
                half = price * Decimal("0.005")   # 1% range, centred
                bars.append(PriceBar(
                    ts=base + timedelta(minutes=5 * i),
                    open=price, high=price + half, low=price - half, close=price,
                    volume=10_000,
                ))
                price *= Decimal("1.01")          # 1% step
            return tuple(bars)

        cheap = IF.atr_pct(proportional(10.0))
        rich = IF.atr_pct(proportional(1000.0))
        assert cheap is not None and rich is not None
        assert abs(cheap - rich) < Decimal("0.01")

    def test_gap_is_measured_against_the_prior_close(self):
        f = IF.compute_intraday_features(
            _session(start_price=105.0), prior_close=Decimal("100"))
        assert f[IF.GAP_FROM_PRIOR_CLOSE_PCT] == pytest.approx(Decimal("5"), abs=0.01)

    def test_relative_volume_compares_the_same_point_in_the_session(self):
        """
        Volume is U-shaped across a session, so comparing today's first hour
        to a whole-day average would call every morning heavy.
        """
        quiet = _session("2026-08-06", volume=1_000)
        quiet2 = _session("2026-08-07", volume=1_000)
        busy = _session("2026-08-10", volume=5_000)
        f = IF.compute_intraday_features(quiet + quiet2 + busy)
        assert f[IF.RELATIVE_VOLUME] == pytest.approx(Decimal("5"), abs=0.1)
