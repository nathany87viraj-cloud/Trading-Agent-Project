"""
Tests for recommendation.py -- mainly the OK-vs-abstained shape rules,
since that's where a bug would let a failed/timed-out/abstained agent
smuggle a view past the aggregation layer, or silently drop a real view
from an agent that returned OK.
"""
from decimal import Decimal

import pytest

from invest_platform.domain.enums import Direction, RecommendationStatus
from invest_platform.domain.models.recommendation import AgentRecommendation
from invest_platform.domain.value_objects import Weight


def _ok_kwargs(**overrides: object) -> dict:
    base = dict(
        agent_key="momentum",
        instrument_id="i1",
        status=RecommendationStatus.OK,
        direction=Direction.LONG,
        target_weight=Weight(Decimal("0.05")),
        conviction=Decimal("0.7"),
        confidence=Decimal("0.6"),
        horizon_days=10,
    )
    base.update(overrides)
    return base


class TestOkRecommendation:
    def test_valid_ok_recommendation_constructs(self) -> None:
        rec = AgentRecommendation(**_ok_kwargs())
        assert rec.has_view
        assert rec.direction == Direction.LONG
        assert rec.conviction == Decimal("0.7")

    def test_missing_direction_raises(self) -> None:
        with pytest.raises(ValueError, match="direction"):
            AgentRecommendation(**_ok_kwargs(direction=None))

    def test_missing_target_weight_raises(self) -> None:
        with pytest.raises(ValueError, match="target_weight"):
            AgentRecommendation(**_ok_kwargs(target_weight=None))

    def test_missing_conviction_raises(self) -> None:
        with pytest.raises(ValueError, match="conviction"):
            AgentRecommendation(**_ok_kwargs(conviction=None))

    def test_missing_confidence_raises(self) -> None:
        with pytest.raises(ValueError, match="confidence"):
            AgentRecommendation(**_ok_kwargs(confidence=None))

    def test_missing_horizon_days_raises(self) -> None:
        with pytest.raises(ValueError, match="horizon_days"):
            AgentRecommendation(**_ok_kwargs(horizon_days=None))

    def test_conviction_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="conviction"):
            AgentRecommendation(**_ok_kwargs(conviction=Decimal("1.5")))

    def test_confidence_out_of_range_raises(self) -> None:
        with pytest.raises(ValueError, match="confidence"):
            AgentRecommendation(**_ok_kwargs(confidence=Decimal("-0.1")))

    def test_conviction_rejects_float(self) -> None:
        with pytest.raises(TypeError, match="float"):
            AgentRecommendation(**_ok_kwargs(conviction=0.7))

    def test_non_positive_horizon_days_raises(self) -> None:
        with pytest.raises(ValueError, match="horizon_days"):
            AgentRecommendation(**_ok_kwargs(horizon_days=0))

    def test_target_weight_over_agent_cap_raises(self) -> None:
        with pytest.raises(ValueError, match="target_weight magnitude"):
            AgentRecommendation(**_ok_kwargs(target_weight=Weight(Decimal("0.11"))))

    def test_target_weight_at_agent_cap_is_allowed(self) -> None:
        rec = AgentRecommendation(**_ok_kwargs(target_weight=Weight(Decimal("0.10"))))
        assert rec.target_weight.value == Decimal("0.10")

    def test_flat_direction_requires_zero_weight(self) -> None:
        with pytest.raises(ValueError, match="direction=FLAT"):
            AgentRecommendation(
                **_ok_kwargs(direction=Direction.FLAT, target_weight=Weight(Decimal("0.05")))
            )

    def test_flat_direction_with_zero_weight_is_allowed(self) -> None:
        rec = AgentRecommendation(
            **_ok_kwargs(direction=Direction.FLAT, target_weight=Weight.zero())
        )
        assert rec.direction == Direction.FLAT


class TestNoViewRecommendation:
    @pytest.mark.parametrize(
        "status",
        [
            RecommendationStatus.ABSTAINED,
            RecommendationStatus.FAILED,
            RecommendationStatus.TIMEOUT,
        ],
    )
    def test_bare_no_view_recommendation_constructs(self, status: RecommendationStatus) -> None:
        rec = AgentRecommendation(agent_key="momentum", instrument_id="i1", status=status)
        assert not rec.has_view

    def test_abstained_with_a_direction_raises(self) -> None:
        with pytest.raises(ValueError, match="must not carry a view"):
            AgentRecommendation(
                agent_key="momentum",
                instrument_id="i1",
                status=RecommendationStatus.ABSTAINED,
                direction=Direction.LONG,
            )

    def test_failed_with_conviction_raises(self) -> None:
        with pytest.raises(ValueError, match="must not carry a view"):
            AgentRecommendation(
                agent_key="momentum",
                instrument_id="i1",
                status=RecommendationStatus.FAILED,
                conviction=Decimal("0.5"),
            )

    def test_rationale_is_allowed_without_a_view(self) -> None:
        rec = AgentRecommendation(
            agent_key="momentum",
            instrument_id="i1",
            status=RecommendationStatus.TIMEOUT,
            rationale="exceeded 60s budget",
        )
        assert rec.rationale == "exceeded 60s budget"


class TestAbstainFactory:
    def test_abstain_factory_produces_abstained_status_by_default(self) -> None:
        rec = AgentRecommendation.abstain("momentum", "i1")
        assert rec.status == RecommendationStatus.ABSTAINED
        assert not rec.has_view

    def test_abstain_factory_can_produce_failed_or_timeout(self) -> None:
        rec = AgentRecommendation.abstain(
            "momentum", "i1", status=RecommendationStatus.TIMEOUT, rationale="60s exceeded"
        )
        assert rec.status == RecommendationStatus.TIMEOUT
        assert rec.rationale == "60s exceeded"

    def test_abstain_factory_rejects_ok_status(self) -> None:
        with pytest.raises(ValueError, match="cannot be used"):
            AgentRecommendation.abstain("momentum", "i1", status=RecommendationStatus.OK)


def test_empty_agent_key_or_instrument_id_raises() -> None:
    with pytest.raises(ValueError, match="agent_key"):
        AgentRecommendation(agent_key="", instrument_id="i1", status=RecommendationStatus.ABSTAINED)
    with pytest.raises(ValueError, match="instrument_id"):
        AgentRecommendation(agent_key="momentum", instrument_id="", status=RecommendationStatus.ABSTAINED)
