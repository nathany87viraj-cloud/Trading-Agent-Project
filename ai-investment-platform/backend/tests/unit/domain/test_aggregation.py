"""
Tests for consensus aggregation.

The design choice under test is that agreement, not conviction, sets the
position. That is a deliberate response to the backtest: across 41,091 resolved
calls conviction did not predict accuracy, so weighting by it would add variance
and no information. These tests pin the consequences — most importantly that
adding agents who agree does NOT inflate a position, and that a near-miss on the
threshold produces a flat with its arithmetic recorded rather than silence.
"""
from decimal import Decimal

import pytest

from invest_platform.domain import aggregation as agg
from invest_platform.domain.enums import Direction, RecommendationStatus
from invest_platform.domain.models.recommendation import AgentRecommendation
from invest_platform.domain.value_objects import Weight

_D = Decimal


def rec(key, direction, weight="0.05", *, conviction="0.5", instrument="i1"):
    if direction is None:
        return AgentRecommendation.abstain(key, instrument)
    return AgentRecommendation(
        agent_key=key, instrument_id=instrument,
        status=RecommendationStatus.OK, direction=direction,
        target_weight=Weight(_D(weight) if direction != Direction.FLAT else _D("0")),
        conviction=conviction, confidence="0.75", horizon_days=30,
    )


def longs(n, weight="0.05"):
    return [rec(f"bull-{i}", Direction.LONG, weight) for i in range(n)]


def shorts(n, weight="0.05"):
    return [rec(f"bear-{i}", Direction.SHORT, weight) for i in range(n)]


class TestConsensusThreshold:
    def test_unanimous_vote_takes_the_position(self) -> None:
        c = agg.aggregate(longs(4))
        assert c.direction == Direction.LONG
        assert c.agreement == 1
        assert c.one_sided_roster

    def test_supermajority_clears_the_bar(self) -> None:
        c = agg.aggregate(longs(4) + shorts(1))  # 80%
        assert c.direction == Direction.LONG
        assert not c.one_sided_roster

    def test_a_near_miss_is_flat(self) -> None:
        """
        The real case from the first live cycle: TSLA came in 2 long / 4 short
        — the only instrument where bears won the vote — and was rejected at
        67% against a 70% bar.
        """
        c = agg.aggregate(longs(2) + shorts(4))
        assert c.direction == Direction.FLAT
        assert c.agreement == pytest.approx(_D("0.6667"), abs=0.001)
        assert "below the 70% bar" in c.reason

    def test_an_even_split_is_flat(self) -> None:
        c = agg.aggregate(longs(3) + shorts(3))
        assert c.direction == Direction.FLAT

    def test_threshold_is_configurable(self) -> None:
        views = longs(2) + shorts(4)
        assert agg.aggregate(views).direction == Direction.FLAT
        loose = agg.aggregate(views, threshold=_D("0.60"))
        assert loose.direction == Direction.SHORT


class TestMinimumVoters:
    def test_two_agreeing_agents_are_not_consensus(self) -> None:
        """
        100% agreement on 2 votes is almost no information — and with 14
        mandates on the roster, a 2-0 vote means twelve lenses declined to
        speak.
        """
        c = agg.aggregate(longs(2))
        assert c.direction == Direction.FLAT
        assert "too few" in c.reason

    def test_the_minimum_is_configurable(self) -> None:
        assert agg.aggregate(longs(2), min_voters=2).direction == Direction.LONG

    def test_flats_and_abstentions_do_not_count_as_voters(self) -> None:
        """FLAT is a view ('not here'), not a vote for a direction."""
        views = longs(3) + [rec("f", Direction.FLAT), rec("a", None)]
        c = agg.aggregate(views)
        assert c.voters == 3
        assert c.flats == 1 and c.abstained == 1
        assert c.direction == Direction.LONG


class TestSizing:
    def test_sized_from_the_mean_of_the_winning_side(self) -> None:
        c = agg.aggregate([
            rec("a", Direction.LONG, "0.02"),
            rec("b", Direction.LONG, "0.04"),
            rec("c", Direction.LONG, "0.06"),
        ])
        assert c.target_weight.value == _D("0.0400")

    def test_more_agreeing_agents_do_not_inflate_the_position(self) -> None:
        """
        The reason for a mean rather than a sum. Under a sum, adding a mandate
        that happens to agree would silently increase every position it touches
        — so roster size would become position size.
        """
        three = agg.aggregate(longs(3, "0.05")).target_weight.value
        seven = agg.aggregate(longs(7, "0.05")).target_weight.value
        assert three == seven == _D("0.0500")

    def test_the_losing_side_does_not_affect_size(self) -> None:
        """
        Consensus decides direction; the winning side alone decides size. A
        dissenting bear should not shrink a long the council agreed on.
        """
        clean = agg.aggregate(longs(4, "0.05"))
        contested = agg.aggregate(longs(4, "0.05") + shorts(1, "0.09"))
        assert clean.target_weight == contested.target_weight

    def test_shorts_produce_a_negative_weight(self) -> None:
        c = agg.aggregate(shorts(4, "0.06"))
        assert c.direction == Direction.SHORT
        assert c.target_weight.value == _D("-0.0600")

    def test_a_flat_consensus_has_zero_weight(self) -> None:
        assert agg.aggregate(longs(3) + shorts(3)).target_weight.is_zero


class TestBookAndProposals:
    def test_flat_instruments_are_kept_in_the_book(self) -> None:
        """
        "The council looked and declined" is a result. Dropping it would make a
        cycle that examined twenty names look like one that examined three.
        """
        book = agg.aggregate_book({
            "i1": longs(4),
            "i2": [rec("a", Direction.LONG, instrument="i2"),
                   rec("b", Direction.SHORT, instrument="i2")],
        })
        assert set(book) == {"i1", "i2"}
        assert not book["i2"].acted

    def test_proposed_weights_drops_flats_rather_than_zeroing_them(self) -> None:
        """
        An explicit zero would read as "close this position" to the risk gate,
        which overlays proposals on the CURRENT book — liquidating a holding
        the council never discussed.
        """
        book = agg.aggregate_book({
            "i1": longs(4),
            "i2": [rec("a", Direction.LONG, instrument="i2"),
                   rec("b", Direction.SHORT, instrument="i2")],
        })
        weights = agg.proposed_weights(book)
        assert set(weights) == {"i1"}


class TestGuards:
    def test_empty_input_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one"):
            agg.aggregate([])

    def test_mixing_instruments_raises(self) -> None:
        with pytest.raises(ValueError, match="one instrument"):
            agg.aggregate([
                rec("a", Direction.LONG, instrument="i1"),
                rec("b", Direction.LONG, instrument="i2"),
            ])

    def test_all_abstained_is_flat_not_an_error(self) -> None:
        c = agg.aggregate([rec("a", None), rec("b", None)])
        assert c.direction == Direction.FLAT
        assert c.abstained == 2
        assert "no agent expressed a direction" in c.reason

    def test_unanimity_flag_distinguishes_agreement_from_one_sided_rosters(self) -> None:
        """
        On a roster whose long views outnumber short 2.3 to 1, unanimity is the
        most likely outcome of structural tilt rather than of debate. The flag
        lets a reader tell "both sides spoke and one won" from "only one side
        ever spoke".
        """
        assert agg.aggregate(longs(4)).one_sided_roster
        assert not agg.aggregate(longs(4) + shorts(1)).one_sided_roster
