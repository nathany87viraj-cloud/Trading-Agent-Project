"""
Tests for the deterministic council.

Zero I/O: every test builds a MarketContext by hand, so the whole suite runs
without a database. That is the point of keeping the agents pure — the SQL that
assembles a real context is tested separately, under tests/integration/.

The headline test here is `test_strong_qualifier_cannot_manufacture_a_thesis`,
which pins the bug that shipped in the first draft: a plain average let AAPL's
141% ROE drag the *value* agent into a 5%-of-NAV long at 40.9x earnings, and let
a 0.32% dividend yield become an income thesis because the payout ratio was
safe. Both are exactly the kind of wrong that looks reasonable in a leaderboard.
"""
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from invest_platform.agents import features as F
from invest_platform.agents.base import (
    MIN_ACTIONABLE_CONVICTION,
    QUALIFIER_FLOOR,
    gated_blend,
    ramp,
)
from invest_platform.agents.deterministic import LLM_MANDATE_KEYS, build, build_all
from invest_platform.config import roster
from invest_platform.domain.enums import Direction, RecommendationStatus
from invest_platform.domain.models.market_context import MarketContext, PriceBar

_D = Decimal
NOW = datetime(2026, 7, 30, tzinfo=timezone.utc)


def bars(closes: list[str], *, highs: list[str] | None = None) -> tuple[PriceBar, ...]:
    """Synthetic daily bars, oldest first, one session apart."""
    highs = highs or closes
    start = NOW - timedelta(days=len(closes))
    return tuple(
        PriceBar(
            ts=start + timedelta(days=i),
            open=_D(c), high=_D(h), low=_D(c), close=_D(c),
        )
        for i, (c, h) in enumerate(zip(closes, highs))
    )


def context(**kw) -> MarketContext:
    defaults = dict(as_of=NOW, instrument_id="i1", symbol="TEST")
    defaults.update(kw)
    return MarketContext(**defaults)


class TestRamp:
    def test_maps_endpoints_to_zero_and_one(self) -> None:
        assert ramp(_D("10"), weak=_D("10"), strong=_D("30")) == 0
        assert ramp(_D("30"), weak=_D("10"), strong=_D("30")) == 1

    def test_midpoint(self) -> None:
        assert ramp(_D("20"), weak=_D("10"), strong=_D("30")) == _D("0.5")

    def test_clamps_outside_the_range(self) -> None:
        assert ramp(_D("-99"), weak=_D("10"), strong=_D("30")) == 0
        assert ramp(_D("999"), weak=_D("10"), strong=_D("30")) == 1

    def test_inverts_for_lower_is_better_metrics(self) -> None:
        """weak > strong is how P/E works: a low multiple scores high."""
        cheap = ramp(_D("10"), weak=_D("30"), strong=_D("10"))
        rich = ramp(_D("30"), weak=_D("30"), strong=_D("10"))
        assert cheap == 1 and rich == 0

    def test_rejects_degenerate_endpoints(self) -> None:
        with pytest.raises(ValueError, match="distinct endpoints"):
            ramp(_D("5"), weak=_D("10"), strong=_D("10"))


class TestGatedBlend:
    def test_strong_qualifier_cannot_manufacture_a_thesis(self) -> None:
        """
        THE regression test. Real AAPL numbers: cheapness scores 0 at 40.9x
        earnings, ROE clamps to 1. A plain average returns 0.5, which crosses
        MIN_ACTIONABLE_CONVICTION and puts the value agent long the most
        expensive name it can see. The gate must return 0.
        """
        assert gated_blend(_D("0"), _D("1")) == 0
        # And prove the averaging alternative would have been actionable, so
        # this test fails loudly if someone swaps the combiner back.
        naive_average = (_D("0") + _D("1")) / _D("2")
        assert naive_average > MIN_ACTIONABLE_CONVICTION

    def test_failing_qualifier_costs_conviction_but_does_not_veto(self) -> None:
        """
        Not a product either: a weak qualifier should weaken a sound thesis,
        not erase it. A product would return 0 here.
        """
        assert gated_blend(_D("1"), _D("0")) == QUALIFIER_FLOOR

    def test_perfect_qualifier_preserves_the_thesis(self) -> None:
        assert gated_blend(_D("0.8"), _D("1")) == _D("0.8")

    def test_primary_alone_passes_through(self) -> None:
        assert gated_blend(_D("0.62")) == _D("0.62")

    def test_averages_multiple_qualifiers(self) -> None:
        # mean(1, 0) = 0.5 -> multiplier 0.75
        assert gated_blend(_D("1"), _D("1"), _D("0")) == _D("0.75")

    def test_rejects_out_of_range_primary(self) -> None:
        with pytest.raises(ValueError, match=r"within \[0, 1\]"):
            gated_blend(_D("1.5"))

    def test_result_never_exceeds_the_primary(self) -> None:
        """A qualifier can only hold a thesis back, never amplify it."""
        for primary in ("0", "0.3", "0.75", "1"):
            for q in ("0", "0.5", "1"):
                assert gated_blend(_D(primary), _D(q)) <= _D(primary)


class TestFeatures:
    def test_sma_needs_a_full_window(self) -> None:
        """A '200-day average' from 40 bars is a different statistic."""
        assert F.sma(bars(["10"] * 40), 200) is None
        assert F.sma(bars(["10"] * 200), 200) == _D("10")

    def test_sma_averages_the_most_recent_window(self) -> None:
        # last 3 of [1,2,3,4,5] -> mean(3,4,5) = 4
        assert F.sma(bars(["1", "2", "3", "4", "5"]), 3) == _D("4")

    def test_return_pct(self) -> None:
        # 2 sessions needs 3 closes: 100 -> 110 is +10%
        assert F.return_pct(bars(["100", "105", "110"]), 2) == _D("10")

    def test_return_pct_none_on_short_history(self) -> None:
        assert F.return_pct(bars(["100", "110"]), 5) is None

    def test_drawdown_measures_from_intraday_high_not_close(self) -> None:
        """
        Closes peak at 100 but the session traded to 120. The drawdown is from
        120 — using closes would understate it by the peak session's wick.
        """
        dd = F.drawdown_from_high_pct(
            bars(["90", "100", "90"], highs=["90", "120", "90"])
        )
        assert dd == _D("-25")

    def test_missing_features_are_omitted_not_zeroed(self) -> None:
        """
        The load-bearing property: an absent key makes an agent abstain. A
        zero would make it argue from a number that means "no data".
        """
        computed = F.compute_technical_features(bars(["10"] * 30))
        # 30 bars is short of every window except the 1-month return.
        assert F.SMA_50 not in computed
        assert F.SMA_200 not in computed
        assert F.RETURN_3M_PCT not in computed
        assert F.RETURN_12M_PCT not in computed
        # Derived features are omitted too when their inputs are missing —
        # a trend spread needs both averages, so no partial answer is invented.
        assert F.TREND_SPREAD_PCT not in computed
        assert F.EXTENSION_ABOVE_SMA200_PCT not in computed
        # What 30 bars does support:
        assert F.CLOSE in computed
        assert F.RETURN_1M_PCT in computed

    def test_no_bars_yields_no_features(self) -> None:
        assert F.compute_technical_features(()) == {}

    def test_from_db_float_goes_through_str(self) -> None:
        """Decimal(0.1) is 0.1000000000000000055...; Decimal('0.1') is not."""
        assert F.from_db_float(0.1) == _D("0.1")
        assert F.from_db_float(None) is None


class TestRegistry:
    def test_fourteen_deterministic_agents(self) -> None:
        assert len(build_all()) == 14

    def test_deterministic_and_llm_halves_partition_the_roster(self) -> None:
        keys = {a.key for a in build_all()}
        assert keys | LLM_MANDATE_KEYS == {m.key for m in roster.COUNCIL}
        assert not (keys & LLM_MANDATE_KEYS)

    def test_six_mandates_are_reserved_for_an_llm(self) -> None:
        assert len(LLM_MANDATE_KEYS) == 6

    def test_build_rejects_an_llm_mandate_with_a_useful_message(self) -> None:
        with pytest.raises(KeyError, match="LLM mandate"):
            build("bear-devil")

    def test_every_agent_carries_its_roster_mandate(self) -> None:
        for agent in build_all():
            assert agent.mandate is roster.by_key(agent.key)


class TestAbstainVersusFlat:
    def test_empty_context_makes_every_agent_abstain(self) -> None:
        """
        No prices, no fundamentals, no peers: nobody may form a view. This is
        the property that keeps a leaderboard honest on a thinly-covered name.
        """
        ctx = context()
        for agent in build_all():
            rec = agent.evaluate(ctx).recommendation
            assert rec.status == RecommendationStatus.ABSTAINED, agent.key
            assert rec.direction is None

    def test_abstention_carries_no_claims(self) -> None:
        arg = build("bull-value").evaluate(context())
        assert arg.claims == ()
        assert arg.has_view is False

    def test_data_present_but_no_case_is_flat_not_abstain(self) -> None:
        """
        A value agent looking at a 60x stock has genuinely concluded "not
        here" — that is a view, and scoring it as an abstention would discard
        the agent's most common correct call.
        """
        ctx = context(
            fundamentals={"trailing_pe": _D("60")},
            fundamentals_reported_at=NOW,
        )
        rec = build("bull-value").evaluate(ctx).recommendation
        assert rec.status == RecommendationStatus.OK
        assert rec.direction == Direction.FLAT
        assert rec.target_weight.is_zero

    def test_loss_making_company_abstains_rather_than_screening_as_cheap(self) -> None:
        """A negative P/E is not 'infinitely cheap' — the ratio doesn't apply."""
        ctx = context(
            fundamentals={"trailing_pe": _D("-12")},
            fundamentals_reported_at=NOW,
        )
        rec = build("bull-value").evaluate(ctx).recommendation
        assert rec.status == RecommendationStatus.ABSTAINED


class TestDirectionsAndWeights:
    def test_bulls_never_go_short_and_bears_never_go_long(self) -> None:
        """A mandate argues its assigned side or stands aside — never flips."""
        ctx = context(
            price_bars=bars([str(100 + i) for i in range(260)]),
            technical_features=F.compute_technical_features(
                bars([str(100 + i) for i in range(260)])
            ),
            fundamentals={
                "trailing_pe": _D("8"), "roe": _D("0.40"),
                "debt_to_equity": _D("400"), "dividend_yield": _D("8.0"),
                "payout_ratio": _D("0.99"),
            },
            fundamentals_reported_at=NOW,
            peer_stats={F.RELATIVE_STRENGTH_3M_PCT: _D("25"),
                        F.SECTOR_MEDIAN_ROE: _D("0.05")},
        )
        for agent in build_all():
            rec = agent.evaluate(ctx).recommendation
            if rec.direction in (None, Direction.FLAT):
                continue
            expected = Direction.LONG if agent.mandate.is_bull else Direction.SHORT
            assert rec.direction == expected, agent.key

    def test_weight_respects_the_per_agent_ceiling(self) -> None:
        """AgentRecommendation caps a single agent at 10% of NAV."""
        trend = bars([str(100 + i * 3) for i in range(260)])
        ctx = context(
            price_bars=trend,
            technical_features=F.compute_technical_features(trend),
        )
        rec = build("bull-momentum").evaluate(ctx).recommendation
        assert rec.conviction == _D("1.0000")
        assert rec.target_weight.value == _D("0.1000")

    def test_conviction_scales_the_weight(self) -> None:
        # A gentle slope leaves the trend spread (~6.5%) below TREND_DECISIVE,
        # so conviction lands partway up the ramp instead of clamping to 1.
        gentle = bars([f"{100 + i * 0.1:.2f}" for i in range(260)])
        rec = build("bull-momentum").evaluate(
            context(technical_features=F.compute_technical_features(gentle))
        ).recommendation
        assert 0 < rec.conviction < 1
        # weight = 10% * conviction, quantised to basis points
        assert rec.target_weight.value == (_D("0.10") * rec.conviction).quantize(_D("0.0001"))


class TestClaimsAreGroundedByConstruction:
    def test_claims_carry_the_values_the_agent_actually_read(self) -> None:
        """
        The reason these agents are a clean control group: their claims are the
        archive's own numbers, so grounding is 1.0 and any predictive signal is
        the lens rather than model noise.
        """
        fundamentals = {
            "trailing_pe": _D("12.5"),
            "roe": _D("0.22"),
        }
        ctx = context(fundamentals=fundamentals, fundamentals_reported_at=NOW)
        arg = build("bull-value").evaluate(ctx)

        assert arg.claims, "expected the value agent to cite its inputs"
        for claim in arg.claims:
            assert claim.value == pytest.approx(float(fundamentals[claim.metric]))

    def test_claims_stay_inside_the_agents_mandate(self) -> None:
        """
        An agent arguing outside its declared signals collapses back toward
        every other agent, which is what the roster's lens split prevents.
        """
        trend = bars([str(100 + i) for i in range(260)])
        ctx = context(
            price_bars=trend,
            technical_features=F.compute_technical_features(trend),
            fundamentals={
                "trailing_pe": _D("18"), "roe": _D("0.25"),
                "debt_to_equity": _D("45"), "dividend_yield": _D("3.1"),
                "payout_ratio": _D("0.4"),
            },
            fundamentals_reported_at=NOW,
            peer_stats={F.RELATIVE_STRENGTH_3M_PCT: _D("6"),
                        F.SECTOR_MEDIAN_ROE: _D("0.15")},
        )
        for agent in build_all():
            arg = agent.evaluate(ctx)
            outside = arg.claims_outside_mandate(agent.mandate.primary_signals)
            assert outside == (), f"{agent.key} argued outside its lens: {outside}"


class TestHorizons:
    def test_horizons_differ_across_lenses(self) -> None:
        """
        A momentum call and a valuation call resolve on different clocks;
        scoring both over one shared window would just measure which lens
        happened to match the window.
        """
        horizons = {a.key: a.horizon_days for a in build_all()}
        assert horizons["bull-momentum"] < horizons["bull-value"]
        assert horizons["bull-value"] < horizons["bull-quality"]
        assert len(set(horizons.values())) >= 4

    def test_every_horizon_is_positive(self) -> None:
        for agent in build_all():
            assert agent.horizon_days > 0, agent.key
