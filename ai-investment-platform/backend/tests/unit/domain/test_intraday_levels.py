"""
Tests for exit levels and intraday resolution.

The resolver's intrabar rule is the one that decides whether the eventual
accuracy number means anything, so it gets the most attention here. Assuming
the favourable side of an ambiguous bar turns every violent session into a win
and is how backtests lie.
"""
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from invest_platform.domain.enums import Direction
from invest_platform.domain.intraday_levels import (
    ExitLevels,
    MIN_ATR_PCT,
    exit_levels,
)
from invest_platform.domain.models.market_context import PriceBar
from invest_platform.services.intraday_resolver import Outcome, resolve

OPEN = datetime.fromisoformat("2026-08-10T13:30:00+00:00")  # 09:30 ET


def _bar(minute: int, *, high: float, low: float, close: float | None = None) -> PriceBar:
    c = Decimal(str(close if close is not None else (high + low) / 2))
    return PriceBar(
        ts=OPEN + timedelta(minutes=minute),
        open=c, high=Decimal(str(high)), low=Decimal(str(low)), close=c,
        volume=10_000,
    )


def _long(entry=100.0, atr=1.0) -> ExitLevels:
    """entry 100, ATR 1% -> target 101.0, stop 99.3."""
    return exit_levels(direction=Direction.LONG,
                       entry=Decimal(str(entry)), atr_pct=Decimal(str(atr)))


class TestExitLevels:
    def test_target_and_stop_are_atr_multiples_of_entry(self):
        lv = _long()
        assert lv.target == Decimal("101.0")   # +1.0 ATR
        assert lv.stop == Decimal("99.3")      # -0.7 ATR

    def test_a_short_inverts_both_levels(self):
        lv = exit_levels(direction=Direction.SHORT,
                         entry=Decimal("100"), atr_pct=Decimal("1"))
        assert lv.target == Decimal("99.0")
        assert lv.stop == Decimal("100.7")

    def test_levels_scale_with_the_stock_not_the_price(self):
        """
        A fixed target is a rounding error on a volatile name and unreachable
        on a calm one. In ATR units, "one average range" means the same thing
        for both.
        """
        calm = exit_levels(direction=Direction.LONG,
                           entry=Decimal("100"), atr_pct=Decimal("0.2"))
        wild = exit_levels(direction=Direction.LONG,
                           entry=Decimal("100"), atr_pct=Decimal("3.0"))
        assert (wild.target - wild.entry) > (calm.target - calm.entry) * 10

    def test_breakeven_hit_rate_is_reported(self):
        """
        The number that decides whether a hit rate is good news. 55% sounds
        strong until you notice the geometry needed 60%.
        """
        lv = _long()
        assert lv.breakeven_hit_rate == pytest.approx(Decimal("0.4118"), abs=0.001)
        assert lv.reward_risk == pytest.approx(Decimal("1.4286"), abs=0.001)

    def test_a_flat_view_has_nothing_to_exit(self):
        assert exit_levels(direction=Direction.FLAT,
                          entry=Decimal("100"), atr_pct=Decimal("1")) is None

    def test_an_immeasurable_range_yields_no_levels(self):
        """
        Levels placed on a near-zero ATR sit inside the spread — a "target" a
        single tick would reach.
        """
        assert exit_levels(direction=Direction.LONG, entry=Decimal("100"),
                          atr_pct=MIN_ATR_PCT / 2) is None


class TestResolution:
    def test_reaching_the_target_is_a_win(self):
        lv = _long()
        bars = (_bar(5, high=100.5, low=100.0), _bar(10, high=101.5, low=100.8))
        r = resolve(lv, bars, OPEN)
        assert r.outcome is Outcome.TARGET
        assert r.is_win is True
        assert r.return_pct == pytest.approx(Decimal("1.0"), abs=0.01)

    def test_hitting_the_stop_is_a_loss(self):
        lv = _long()
        bars = (_bar(5, high=100.2, low=99.8), _bar(10, high=99.9, low=99.0))
        r = resolve(lv, bars, OPEN)
        assert r.outcome is Outcome.STOP
        assert r.is_win is False
        assert r.return_pct == pytest.approx(Decimal("-0.7"), abs=0.01)

    def test_a_short_profits_when_price_falls(self):
        """Signed against the position, so a winning short is positive."""
        lv = exit_levels(direction=Direction.SHORT,
                         entry=Decimal("100"), atr_pct=Decimal("1"))
        bars = (_bar(5, high=100.1, low=98.5),)
        r = resolve(lv, bars, OPEN)
        assert r.outcome is Outcome.TARGET
        assert r.return_pct > 0

    def test_neither_level_means_flat_at_the_bell(self):
        """
        Not a win and not a loss. Folding an unresolved call into either
        bucket rewards or punishes the agent for the clock running out.
        """
        lv = _long()
        bars = tuple(_bar(5 * i, high=100.4, low=99.7, close=100.2)
                     for i in range(1, 12))
        r = resolve(lv, bars, OPEN)
        assert r.outcome is Outcome.SESSION_CLOSE
        assert r.is_win is None
        assert r.exit_price == Decimal("100.2")   # the close, not the target


class TestIntrabarAmbiguity:
    """
    The rule that decides whether the accuracy number is honest.
    """

    def test_a_bar_spanning_both_levels_resolves_against_the_position(self):
        """
        A 5-minute bar records a high and a low, not their order. Assuming the
        favourable one turns every violent bar into a win — the single easiest
        way to make a backtest lie.
        """
        lv = _long()
        both = (_bar(5, high=101.5, low=99.0),)   # spans target AND stop
        r = resolve(lv, both, OPEN)
        assert r.outcome is Outcome.STOP
        assert r.ambiguous_bars == 1

    def test_ambiguity_is_counted_so_the_assumption_stays_visible(self):
        lv = _long()
        clean = (_bar(5, high=101.5, low=100.5),)
        assert resolve(lv, clean, OPEN).ambiguous_bars == 0


class TestPointInTime:
    def test_the_decision_bar_is_excluded(self):
        """
        Part of the bar containing the call had already happened when it was
        made. Using its full range lets the trade exit on a price in the past.
        """
        lv = _long()
        as_of = OPEN + timedelta(minutes=10)
        # This bar STARTS at the decision moment and would have hit target.
        decision_bar = _bar(10, high=102.0, low=99.9)
        later = _bar(15, high=100.3, low=100.0, close=100.1)
        r = resolve(lv, (decision_bar, later), as_of)
        assert r.outcome is Outcome.SESSION_CLOSE  # not TARGET

    def test_bars_before_the_call_are_ignored(self):
        lv = _long()
        as_of = OPEN + timedelta(minutes=30)
        earlier = _bar(5, high=105.0, low=95.0)   # would have hit everything
        after = _bar(35, high=100.2, low=100.0, close=100.1)
        r = resolve(lv, (earlier, after), as_of)
        assert r.outcome is Outcome.SESSION_CLOSE
        assert r.bars_held == 1

    def test_the_next_session_is_not_pulled_in(self):
        """
        A call near the close must not resolve against tomorrow morning. An
        intraday claim ends at the bell.
        """
        lv = _long()
        as_of = OPEN + timedelta(hours=6)
        tomorrow = PriceBar(
            ts=datetime.fromisoformat("2026-08-11T14:00:00+00:00"),
            open=Decimal("102"), high=Decimal("103"), low=Decimal("102"),
            close=Decimal("102"), volume=10_000,
        )
        r = resolve(lv, (tomorrow,), as_of)
        assert r.outcome is Outcome.NO_DATA

    def test_extended_hours_bars_do_not_resolve_a_call(self):
        """An after-hours print on 200 shares should not stop you out."""
        lv = _long()
        after_hours = PriceBar(
            ts=datetime.fromisoformat("2026-08-10T22:00:00+00:00"),
            open=Decimal("99"), high=Decimal("99"), low=Decimal("98"),
            close=Decimal("98"), volume=200,
        )
        assert resolve(lv, (after_hours,), OPEN).outcome is Outcome.NO_DATA
