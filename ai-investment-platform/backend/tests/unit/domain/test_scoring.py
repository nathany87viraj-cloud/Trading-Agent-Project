"""
Tests for domain/scoring/.

The properties worth pinning down are the ones that keep a leaderboard
honest, because every one of them has an obvious "simpler" implementation
that quietly flatters the agents:

  - an unverifiable claim must not read as either a pass or a fail
  - a rounded-but-correct figure must pass; a fabricated one must not
  - conviction must be penalised, so max-conviction-always cannot win
  - a prediction must be PENDING until its horizon has actually elapsed
  - a move inside the noise band must score for neither side
"""
from decimal import Decimal

import pytest

from invest_platform.domain.enums import (
    ClaimVerdict,
    Direction,
    ScoreStatus,
    Signal,
)
from invest_platform.domain.models.debate import Claim
from invest_platform.domain.scoring.grounding import (
    DEFAULT_TOLERANCE,
    check_claim,
    score_grounding,
)
from invest_platform.domain.scoring.predictive import FLAT_BAND_PCT, score_prediction


def _claim(metric: str, value: float | None, signal: Signal = Signal.PE_RATIO) -> Claim:
    return Claim(signal=signal, metric=metric, value=value)


class TestClaimChecking:
    def test_rounded_figure_passes(self) -> None:
        """An agent saying "about 41x" for 40.9431 is being accurate, not wrong."""
        check = check_claim(_claim("trailing_pe", 41.0), 40.9431)
        assert check.verdict == ClaimVerdict.VERIFIED

    def test_fabricated_figure_is_contradicted(self) -> None:
        check = check_claim(_claim("trailing_pe", 22.0), 40.9431)
        assert check.verdict == ClaimVerdict.CONTRADICTED
        assert "22.0" in check.note and "40.9431" in check.note

    def test_missing_archive_value_is_unverifiable_not_wrong(self) -> None:
        check = check_claim(_claim("news_sentiment", 0.8), None)
        assert check.verdict == ClaimVerdict.UNVERIFIABLE

    def test_claim_without_a_value_is_unverifiable(self) -> None:
        """A qualitative point tagged with a signal asserts no number."""
        check = check_claim(_claim("debt_to_equity", None), 79.548)
        assert check.verdict == ClaimVerdict.UNVERIFIABLE

    def test_sign_disagreement_always_fails(self) -> None:
        """
        A claimed positive ROE against an actual negative one is a different
        company. No tolerance may absorb that, even a huge one.
        """
        check = check_claim(_claim("roe", 0.14), -0.14, tolerance=10.0)
        assert check.verdict == ClaimVerdict.CONTRADICTED
        assert "sign disagreement" in check.note

    def test_percent_vs_fraction_error_is_flagged_as_a_unit_bug(self) -> None:
        """
        141 against 1.41 is the units confusion the archive's `unit` column
        exists to prevent; the note should say so, because the fix differs
        from the fix for a hallucination.
        """
        check = check_claim(_claim("roe", 141.0), 1.4147099)
        assert check.verdict == ClaimVerdict.CONTRADICTED
        assert "unit error" in check.note

    def test_tolerance_boundary(self) -> None:
        actual = 100.0
        just_inside = actual * (1 + DEFAULT_TOLERANCE)
        just_outside = actual * (1 + DEFAULT_TOLERANCE * 1.5)
        assert check_claim(_claim("x", just_inside), actual).verdict == ClaimVerdict.VERIFIED
        assert check_claim(_claim("x", just_outside), actual).verdict == ClaimVerdict.CONTRADICTED

    def test_zero_actual_compares_exactly(self) -> None:
        """Relative error is undefined against zero, so it must not divide."""
        assert check_claim(_claim("x", 0.0), 0.0).verdict == ClaimVerdict.VERIFIED
        assert check_claim(_claim("x", 0.5), 0.0).verdict == ClaimVerdict.CONTRADICTED

    def test_large_magnitudes_use_relative_error(self) -> None:
        """A market cap off by $1bn out of $5tn is a rounding difference."""
        check = check_claim(_claim("market_cap", 4.966e12), 4.967117094912e12)
        assert check.verdict == ClaimVerdict.VERIFIED


class TestGroundingReport:
    def test_unverifiable_claims_leave_the_score_untouched(self) -> None:
        """
        The central anti-flattery property: adding uncheckable claims must
        not move the score in either direction.
        """
        actuals = {"trailing_pe": 40.9431}
        one_good = score_grounding((_claim("trailing_pe", 41.0),), actuals)
        plus_noise = score_grounding(
            (_claim("trailing_pe", 41.0), _claim("mystery_metric", 1.0)), actuals
        )
        assert one_good.score == plus_noise.score == 1.0
        assert plus_noise.coverage == 0.5
        assert plus_noise.unverifiable == 1

    def test_score_is_none_when_nothing_is_checkable(self) -> None:
        """
        Not 0.0 (which reads as "all wrong") and not 1.0 (which reads as
        "all right") -- there is genuinely no result.
        """
        report = score_grounding((_claim("unknown", 1.0),), {})
        assert report.score is None
        assert report.coverage == 0.0

    def test_score_is_share_of_checkable_claims(self) -> None:
        report = score_grounding(
            (
                _claim("trailing_pe", 41.0),      # verified
                _claim("roe", 99.0),              # contradicted
                _claim("nope", 1.0),              # unverifiable
            ),
            {"trailing_pe": 40.9431, "roe": 1.4147099},
        )
        assert (report.verified, report.contradicted, report.unverifiable) == (1, 1, 1)
        assert report.score == 0.5
        assert report.coverage == pytest.approx(2 / 3)
        assert report.fabricated_any is True

    def test_empty_argument_has_no_score(self) -> None:
        report = score_grounding((), {})
        assert report.score is None and report.coverage is None

    def test_off_mandate_claims_are_flagged(self) -> None:
        report = score_grounding(
            (
                _claim("trailing_pe", 41.0, Signal.PE_RATIO),
                _claim("debt_to_equity", 79.5, Signal.DEBT_TO_EQUITY),
            ),
            {"trailing_pe": 40.9431, "debt_to_equity": 79.548},
            permitted_signals=(Signal.PE_RATIO,),
        )
        # Both are factually right; one is outside the agent's lens. Being
        # off-mandate is a separate finding from being wrong.
        assert report.score == 1.0
        assert [c.metric for c in report.off_mandate] == ["debt_to_equity"]


class TestPredictiveScoring:
    def _score(self, direction, conviction, forward, elapsed=30, horizon=30):
        return score_prediction(
            direction=direction,
            conviction=conviction,
            horizon_days=horizon,
            forward_return_pct=forward,
            sessions_elapsed=elapsed,
        )

    def test_confident_and_right_scores_near_one(self) -> None:
        r = self._score(Direction.LONG, 0.95, 8.0)
        assert r.status == ScoreStatus.AVAILABLE
        assert r.directional_hit is True
        assert r.skill == pytest.approx(0.99, abs=0.01)

    def test_confident_and_wrong_scores_worse_than_silence(self) -> None:
        r = self._score(Direction.LONG, 0.95, -8.0)
        assert r.directional_hit is False
        assert r.skill is not None and r.skill < 0

    def test_hedged_wrong_call_sits_at_the_coin_flip_baseline(self) -> None:
        """conviction 0.5 is a coin flip, so being wrong costs exactly zero skill."""
        r = self._score(Direction.LONG, 0.5, -8.0)
        assert r.brier == pytest.approx(0.25)
        assert r.skill == pytest.approx(0.0)

    def test_conviction_inflation_is_punished(self) -> None:
        """
        The property that makes the rule proper: overstating conviction must
        lose more when wrong than it gains when right, so "always claim 0.99"
        cannot beat honest reporting.
        """
        honest_right = self._score(Direction.LONG, 0.60, 5.0).skill
        inflated_right = self._score(Direction.LONG, 0.99, 5.0).skill
        honest_wrong = self._score(Direction.LONG, 0.60, -5.0).skill
        inflated_wrong = self._score(Direction.LONG, 0.99, -5.0).skill

        gain = inflated_right - honest_right
        loss = honest_wrong - inflated_wrong
        assert loss > gain

    def test_short_is_right_when_price_falls(self) -> None:
        r = self._score(Direction.SHORT, 0.8, -6.0)
        assert r.directional_hit is True and r.skill is not None and r.skill > 0

    def test_short_is_wrong_when_price_rises(self) -> None:
        assert self._score(Direction.SHORT, 0.8, 6.0).directional_hit is False

    def test_pending_until_the_horizon_has_elapsed(self) -> None:
        r = self._score(Direction.LONG, 0.9, None, elapsed=3, horizon=30)
        assert r.status == ScoreStatus.PENDING
        assert r.skill is None
        assert "3/30" in r.note

    def test_a_return_measured_too_early_is_not_scored(self) -> None:
        """
        Guards the subtle version of the same bug: a caller that supplies a
        forward return but too few elapsed sessions must still get PENDING,
        not a score over the wrong span.
        """
        r = self._score(Direction.LONG, 0.9, 8.0, elapsed=3, horizon=30)
        assert r.status == ScoreStatus.PENDING
        assert r.brier is None

    def test_exactly_at_the_horizon_resolves(self) -> None:
        assert self._score(Direction.LONG, 0.9, 8.0, elapsed=30, horizon=30).is_resolved

    @pytest.mark.parametrize("move", [0.0, 0.1, -0.4, FLAT_BAND_PCT - 0.01])
    def test_noise_sized_moves_score_for_neither_side(self, move: float) -> None:
        r = self._score(Direction.LONG, 0.9, move)
        assert r.status == ScoreStatus.NOT_APPLICABLE
        assert r.skill is None

    def test_flat_view_is_not_a_missed_prediction(self) -> None:
        r = self._score(Direction.FLAT, None, 5.0)
        assert r.status == ScoreStatus.NOT_APPLICABLE
        assert r.directional_hit is None

    def test_missing_conviction_cannot_be_scored(self) -> None:
        r = self._score(Direction.LONG, None, 5.0)
        assert r.status == ScoreStatus.NOT_APPLICABLE

    def test_accepts_decimal_conviction(self) -> None:
        """AgentRecommendation stores conviction as Decimal."""
        r = self._score(Direction.LONG, Decimal("0.95"), 8.0)
        assert r.status == ScoreStatus.AVAILABLE
