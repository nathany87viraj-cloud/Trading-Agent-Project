"""
Enums are pure vocabulary, so there isn't much to test beyond "the values
are what everything else in the domain layer expects" and "they behave
like strings," which is what lets them serialize cleanly into JSONB
columns, API responses, and log lines without a manual `.value` call.
"""
from invest_platform.domain.enums import (
    AgentFamily,
    CycleStatus,
    Direction,
    ExecutionMode,
    RecommendationStatus,
    RiskProfile,
)


def test_direction_values_and_str_behavior() -> None:
    assert set(Direction) == {Direction.LONG, Direction.SHORT, Direction.FLAT, Direction.HEDGE}
    assert Direction.LONG == "LONG"
    assert Direction.LONG.value == "LONG"


def test_recommendation_status_values() -> None:
    assert set(RecommendationStatus) == {
        RecommendationStatus.OK,
        RecommendationStatus.ABSTAINED,
        RecommendationStatus.FAILED,
        RecommendationStatus.TIMEOUT,
    }


def test_agent_family_values() -> None:
    assert set(AgentFamily) == {AgentFamily.QUANT, AgentFamily.LLM, AgentFamily.ADVERSARIAL}


def test_risk_profile_values() -> None:
    assert set(RiskProfile) == {RiskProfile.AVERSE, RiskProfile.NEUTRAL, RiskProfile.SEEKING}


def test_execution_mode_includes_live_but_it_is_just_a_label() -> None:
    # LIVE exists as a named value (ARCHITECTURE.md's non-negotiable
    # constraint #1) but this enum grants no capability by itself --
    # nothing here executes anything. That enforcement belongs to
    # ExecutionService (a later milestone), not this test.
    assert set(ExecutionMode) == {ExecutionMode.PAPER, ExecutionMode.BACKTEST, ExecutionMode.LIVE}


def test_cycle_status_state_machine_values() -> None:
    assert set(CycleStatus) == {
        CycleStatus.PENDING,
        CycleStatus.CONTEXT_BUILDING,
        CycleStatus.COUNCIL_RUNNING,
        CycleStatus.AGGREGATING,
        CycleStatus.RISK_CHECK,
        CycleStatus.EXECUTING,
        CycleStatus.COMPLETED,
        CycleStatus.FAILED,
        CycleStatus.ABORTED_BUDGET,
        CycleStatus.HALTED_RISK,
    }
