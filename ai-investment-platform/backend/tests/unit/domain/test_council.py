"""
Tests for the council roster and the debate models.

The invariants here are the ones that keep 20 agents from collapsing into
one: a balanced roster, distinct lenses within a side, and an OPENING round
that provably saw no peer output.
"""
import pytest

from invest_platform.config import intraday_roster, roster
from invest_platform.domain.enums import (
    AgentFamily,
    DebateRound,
    DebateStance,
    Direction,
    RecommendationStatus,
    RiskProfile,
    Signal,
)
from invest_platform.domain.models.debate import Claim, DebateArgument
from invest_platform.domain.models.mandate import AgentMandate
from invest_platform.domain.models.recommendation import AgentRecommendation
from invest_platform.domain.value_objects import Weight


def _rec(agent_key: str = "bull-value", **kw) -> AgentRecommendation:
    defaults = dict(
        agent_key=agent_key,
        instrument_id="i1",
        status=RecommendationStatus.OK,
        direction=Direction.LONG,
        target_weight=Weight("0.05"),
        conviction="0.7",
        confidence="0.6",
        horizon_days=30,
    )
    defaults.update(kw)
    return AgentRecommendation(**defaults)


class TestRoster:
    def test_twenty_agents_ten_per_side(self) -> None:
        assert len(roster.COUNCIL) == 20
        bulls = [m for m in roster.COUNCIL if m.stance == DebateStance.BULL]
        assert len(bulls) == 10
        assert len(roster.COUNCIL) - len(bulls) == 10

    def test_keys_are_unique(self) -> None:
        keys = [m.key for m in roster.COUNCIL]
        assert len(set(keys)) == len(keys)

    def test_every_signal_is_covered_by_someone(self) -> None:
        """
        Every scoring axis must be argued by at least one agent, or that axis
        produces no attribution data at all.

        Checked across BOTH rosters. Signals now span two councils — the daily
        one reasons over 30-180 day horizons, the intraday one over hours, and
        they are deliberately separate because averaging a 90-day thesis with a
        two-hour one produces a number that is not a view about anything. The
        guarantee this test exists for is unchanged: no signal exists that
        nobody argues from.
        """
        covered = {s for m in roster.COUNCIL for s in m.primary_signals}
        covered |= {
            s for m in intraday_roster.INTRADAY_MANDATES for s in m.primary_signals
        }
        assert covered == set(Signal)

    def test_the_two_rosters_share_no_signals(self) -> None:
        """
        A signal argued by both councils would make an intraday claim and a
        multi-month claim look like corroboration of each other when they are
        answers to different questions.
        """
        daily = {s for m in roster.COUNCIL for s in m.primary_signals}
        intraday = {
            s for m in intraday_roster.INTRADAY_MANDATES for s in m.primary_signals
        }
        assert not (daily & intraday)

    def test_no_two_same_side_agents_share_a_lens(self) -> None:
        """The decorrelation property the roster exists to provide."""
        for stance in (DebateStance.BULL, DebateStance.BEAR):
            fingerprints = [
                frozenset(m.primary_signals) for m in roster.COUNCIL if m.stance == stance
            ]
            assert len(set(fingerprints)) == len(fingerprints)

    def test_mirror_pairs_may_share_a_lens_across_sides(self) -> None:
        """
        The inverse of the rule above: a bull and a bear reading the same
        number and disagreeing is the point, so this must NOT be forbidden.
        """
        bull_sets = {frozenset(m.primary_signals) for m in roster.BULL_MANDATES}
        bear_sets = {frozenset(m.primary_signals) for m in roster.BEAR_MANDATES}
        assert bull_sets & bear_sets, "expected at least one bull/bear mirror pair"

    def test_families_are_mixed(self) -> None:
        """Decorrelation needs more than one kind of reasoning in the room."""
        families = {m.family for m in roster.COUNCIL}
        assert AgentFamily.QUANT in families
        assert AgentFamily.LLM in families
        assert AgentFamily.ADVERSARIAL in families

    def test_by_key_round_trips(self) -> None:
        for mandate in roster.COUNCIL:
            assert roster.by_key(mandate.key) is mandate

    def test_by_key_rejects_unknown(self) -> None:
        with pytest.raises(KeyError):
            roster.by_key("bull-nonexistent")


class TestAgentMandate:
    def _mandate(self, **kw) -> AgentMandate:
        defaults = dict(
            key="test-agent",
            display_name="Test",
            stance=DebateStance.BULL,
            family=AgentFamily.QUANT,
            risk_profile=RiskProfile.NEUTRAL,
            thesis="A thesis.",
            primary_signals=(Signal.PE_RATIO,),
        )
        defaults.update(kw)
        return AgentMandate(**defaults)

    def test_rejects_empty_signals(self) -> None:
        with pytest.raises(ValueError, match="primary_signals must not be empty"):
            self._mandate(primary_signals=())

    def test_rejects_duplicate_signals(self) -> None:
        with pytest.raises(ValueError, match="duplicates"):
            self._mandate(primary_signals=(Signal.ROE, Signal.ROE))

    def test_rejects_uppercase_key(self) -> None:
        with pytest.raises(ValueError, match="lowercase"):
            self._mandate(key="Bull-Value")

    def test_permits_only_declared_signals(self) -> None:
        m = self._mandate(primary_signals=(Signal.PE_RATIO,))
        assert m.permits(Signal.PE_RATIO)
        assert not m.permits(Signal.NEWS)


class TestDebateArgument:
    def test_opening_round_may_not_reference_peers(self) -> None:
        """
        The independence guarantee. An OPENING that responded to peers was not
        written blind, and must not be storable as though it had been.
        """
        with pytest.raises(ValueError, match="must be written with no peer input"):
            DebateArgument(
                agent_key="bull-value",
                stance=DebateStance.BULL,
                round=DebateRound.OPENING,
                recommendation=_rec(),
                responds_to=("bear-leverage",),
            )

    def test_rebuttal_may_reference_peers(self) -> None:
        arg = DebateArgument(
            agent_key="bull-value",
            stance=DebateStance.BULL,
            round=DebateRound.REBUTTAL,
            recommendation=_rec(),
            responds_to=("bear-leverage",),
        )
        assert arg.responds_to == ("bear-leverage",)

    def test_agent_key_must_match_its_recommendation(self) -> None:
        with pytest.raises(ValueError, match="agent_key mismatch"):
            DebateArgument(
                agent_key="bull-value",
                stance=DebateStance.BULL,
                round=DebateRound.OPENING,
                recommendation=_rec(agent_key="bear-leverage"),
            )

    def test_abstention_may_not_carry_claims(self) -> None:
        """
        An agent with no view has nothing to ground, so claims attached to an
        abstention would be scored against an argument it never made.
        """
        abstained = AgentRecommendation.abstain("bull-value", "i1")
        with pytest.raises(ValueError, match="must carry no claims"):
            DebateArgument(
                agent_key="bull-value",
                stance=DebateStance.BULL,
                round=DebateRound.OPENING,
                recommendation=abstained,
                claims=(Claim(Signal.PE_RATIO, "trailing_pe", 41.0),),
            )

    def test_abstention_without_claims_is_fine(self) -> None:
        arg = DebateArgument(
            agent_key="bull-value",
            stance=DebateStance.BULL,
            round=DebateRound.OPENING,
            recommendation=AgentRecommendation.abstain("bull-value", "i1"),
        )
        assert arg.has_view is False

    def test_claims_outside_mandate_are_reported(self) -> None:
        arg = DebateArgument(
            agent_key="bull-value",
            stance=DebateStance.BULL,
            round=DebateRound.OPENING,
            recommendation=_rec(),
            claims=(
                Claim(Signal.PE_RATIO, "trailing_pe", 41.0),
                Claim(Signal.NEWS, "headline_count", 10.0),
            ),
        )
        outside = arg.claims_outside_mandate((Signal.PE_RATIO,))
        assert [c.metric for c in outside] == ["headline_count"]


class TestClaim:
    def test_metric_must_be_lowercase(self) -> None:
        with pytest.raises(ValueError, match="lowercase"):
            Claim(Signal.PE_RATIO, "TrailingPE", 41.0)

    def test_metric_must_not_be_empty(self) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            Claim(Signal.PE_RATIO, "  ", 41.0)
