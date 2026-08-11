"""
Tests for the intraday agents.

The roster invariants are enforced at import, so most of what matters here is
behavioural: does each mirror pair actually disagree, does an agent abstain
when its feature is missing rather than inventing a view, and is conviction
scaled by the stock's own volatility rather than by a fixed percentage.

Calibration is checked as a property, not a value. Asserting the constant
equals 4.4 would just restate the source; asserting that a p95-scale input
does not saturate catches the class of error that put 36% of readings at
maximum conviction.
"""
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from invest_platform.agents import intraday as IA
from invest_platform.agents import intraday_features as IF
from invest_platform.agents.intraday import build_all
from invest_platform.config.intraday_roster import INTRADAY_MANDATES, mirror_pairs
from invest_platform.domain.models.market_context import MarketContext

AGENTS = {a.key: a for a in build_all()}


def _context(**features) -> MarketContext:
    """A context carrying only the named features — everything else absent."""
    return MarketContext(
        as_of=datetime(2026, 8, 10, 18, 0, tzinfo=timezone.utc),
        instrument_id="inst-1", symbol="TEST", price_bars=(),
        technical_features={k: Decimal(str(v)) for k, v in features.items()},
    )


def _rec(key: str, **features):
    return AGENTS[key].evaluate(_context(**features)).recommendation


class TestRoster:
    def test_eight_agents_in_four_mirror_pairs(self):
        assert len(AGENTS) == 8
        assert len(mirror_pairs()) == 4

    def test_every_mandate_has_an_implementation(self):
        """
        A mandate with no agent would make the council report a roster it does
        not have — the tally would count a voice that never speaks.
        """
        assert {m.key for m in INTRADAY_MANDATES} == set(AGENTS)

    def test_all_theses_resolve_within_the_session(self):
        assert all(a.horizon_days == 1 for a in AGENTS.values())


class TestMirrorPairsDisagree:
    """
    The point of the structure: the same evidence must be able to produce
    either conclusion, or the council is not measuring anything.
    """

    @pytest.mark.parametrize("bull,bear,bullish,bearish", [
        ("intraday-bull-vwap", "intraday-bear-vwap",
         {IF.VWAP_DISTANCE_PCT: 2.0, IF.ATR_PCT: 0.2},
         {IF.VWAP_DISTANCE_PCT: -2.0, IF.ATR_PCT: 0.2}),
        ("intraday-bull-trend", "intraday-bear-trend",
         {IF.INTRADAY_TREND_PCT: 1.0, IF.ATR_PCT: 0.2},
         {IF.INTRADAY_TREND_PCT: -1.0, IF.ATR_PCT: 0.2}),
        ("intraday-bull-range", "intraday-bear-range",
         {IF.OPENING_RANGE_POSITION: 2.5},
         {IF.OPENING_RANGE_POSITION: -1.5}),
        ("intraday-bull-gap", "intraday-bear-gap",
         {IF.GAP_FROM_PRIOR_CLOSE_PCT: 3.0, IF.ATR_PCT: 0.2, IF.RELATIVE_VOLUME: 2.0},
         {IF.GAP_FROM_PRIOR_CLOSE_PCT: -3.0, IF.ATR_PCT: 0.2, IF.RELATIVE_VOLUME: 2.0}),
    ])
    def test_each_side_speaks_only_for_its_own_case(self, bull, bear, bullish, bearish):
        assert _rec(bull, **bullish).direction.value == "LONG"
        assert _rec(bear, **bullish).direction.value == "FLAT"

        assert _rec(bear, **bearish).direction.value == "SHORT"
        assert _rec(bull, **bearish).direction.value == "FLAT"


class TestAbstention:
    @pytest.mark.parametrize("key", sorted(AGENTS))
    def test_an_agent_with_no_features_abstains(self, key):
        """
        A missing feature is "no data", not "no signal". Returning FLAT here
        would put a confident neutral vote into the tally built on nothing.
        """
        assert _rec(key).status.value == "ABSTAINED"

    @pytest.mark.parametrize("key", [
        "intraday-bull-vwap", "intraday-bear-vwap",
        "intraday-bull-trend", "intraday-bear-trend",
        "intraday-bull-gap", "intraday-bear-gap",
    ])
    def test_atr_scaled_agents_abstain_without_volatility(self, key):
        """Without ATR there is no scale, and an unscaled percent is a
        different quantity than the one these ramps were calibrated on."""
        assert _rec(key, **{IF.VWAP_DISTANCE_PCT: 2.0,
                            IF.INTRADAY_TREND_PCT: 2.0,
                            IF.GAP_FROM_PRIOR_CLOSE_PCT: 2.0}).status.value == "ABSTAINED"

    def test_zero_volatility_abstains_rather_than_dividing(self):
        """
        Dividing by a zero ATR yields an infinity that ramps to maximum
        conviction — the most confident possible claim from the least
        information.
        """
        rec = _rec("intraday-bull-vwap",
                   **{IF.VWAP_DISTANCE_PCT: 1.0, IF.ATR_PCT: 0.0})
        assert rec.status.value == "ABSTAINED"


class TestVolatilityScaling:
    def test_the_same_percent_move_means_more_on_a_calm_stock(self):
        """
        A 0.5% move is ten minutes for NVDA and a notable session for PG. A
        fixed percentage threshold would leave one agent permanently excited
        and the other permanently silent.
        """
        calm = _rec("intraday-bull-vwap",
                    **{IF.VWAP_DISTANCE_PCT: 1.0, IF.ATR_PCT: 0.1})
        volatile = _rec("intraday-bull-vwap",
                        **{IF.VWAP_DISTANCE_PCT: 1.0, IF.ATR_PCT: 0.6})
        assert calm.conviction > volatile.conviction


class TestCalibration:
    """
    Properties of the thresholds, not their values. Asserting the constant
    equals 4.4 would restate the source; these catch the error class that put
    36% of readings at the ceiling.
    """

    @pytest.mark.parametrize("weak,strong", [
        (IA.VWAP_FLAT, IA.VWAP_DECISIVE),
        (IA.TREND_FLAT, IA.TREND_DECISIVE),
        (IA.GAP_FLAT, IA.GAP_DECISIVE),
        (IA.RANGE_EDGE, IA.RANGE_BROKEN),
        (IA.RVOL_THIN, IA.RVOL_HEAVY),
    ])
    def test_strong_is_meaningfully_beyond_weak(self, weak, strong):
        """
        A ramp whose endpoints are close is a step function: everything is
        either silent or maximally certain, with no gradation in between.
        """
        assert strong > weak
        assert strong >= weak * Decimal("1.2")

    def test_a_median_reading_does_not_saturate(self):
        """
        The measured p50 of the VWAP ramp input is ~1.7 ATR units. If a
        median observation reached full conviction, the agent would be
        maximally certain half the time — the original bug.
        """
        rec = _rec("intraday-bull-vwap",
                   **{IF.VWAP_DISTANCE_PCT: 0.34, IF.ATR_PCT: 0.2})  # 1.7 ATR
        assert rec.conviction < Decimal("0.5")

    def test_a_p99_reading_does_saturate(self):
        """The ceiling must still be reachable, or conviction is never full."""
        rec = _rec("intraday-bull-vwap",
                   **{IF.VWAP_DISTANCE_PCT: 1.21, IF.ATR_PCT: 0.2})  # ~6 ATR
        assert rec.conviction == Decimal("1")


class TestClaims:
    def test_every_reading_cites_the_number_it_argued_from(self):
        """
        Grounding depends on it: a claim with no traceable value cannot be
        checked against the archive.
        """
        rec = _rec("intraday-bull-vwap",
                   **{IF.VWAP_DISTANCE_PCT: 2.0, IF.ATR_PCT: 0.2, IF.VWAP: 306.5})
        assert rec.key_factors
        assert any("306.5" in f or "%" in f for f in rec.key_factors)

    def test_the_gap_agent_reports_both_its_inputs(self):
        """Volume qualifies the gap, so the claim has to show both."""
        rec = _rec("intraday-bull-gap",
                   **{IF.GAP_FROM_PRIOR_CLOSE_PCT: 3.0, IF.ATR_PCT: 0.2,
                      IF.RELATIVE_VOLUME: 2.0})
        assert len(rec.key_factors) == 2
