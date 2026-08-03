"""
Tests for conviction calibration.

The load-bearing property is that `is_informative` can return False. A fitting
routine that always produces a plausible curve would hide the finding this
exists to surface — that on real data, none of the four backtested agents'
conviction predicts whether they are right.

So the tests below check the negative cases as hard as the positive ones:
noise must not look calibrated, an inverted signal must not be smoothed into a
rising curve, and a three-sample bin must never become a probability of 1.0.
"""
import pytest

from invest_platform.domain.scoring import calibration as cal


def obs(pairs):
    """Expand [(conviction, hit_rate, n), ...] into individual observations."""
    out = []
    for conviction, rate, n in pairs:
        hits = round(rate * n)
        out += [(conviction, True)] * hits + [(conviction, False)] * (n - hits)
    return out


class TestFit:
    def test_returns_none_without_observations(self) -> None:
        assert cal.fit("a", []) is None

    def test_recovers_the_hit_rate_of_a_bin(self) -> None:
        curve = cal.fit("a", obs([(0.9, 0.7, 200)]))
        assert curve.bins[-1].hit_rate == pytest.approx(0.7, abs=0.01)

    def test_base_rate_spans_every_call(self) -> None:
        curve = cal.fit("a", obs([(0.1, 0.4, 100), (0.9, 0.8, 100)]))
        assert curve.base_rate == pytest.approx(0.6, abs=0.01)

    def test_conviction_of_exactly_one_is_binned_not_dropped(self) -> None:
        """
        The ramp clamps at 1.0 and agents emit it constantly — on the real
        backtest almost half of momentum's calls sit in the top bin. An
        off-by-one on the upper edge would silently discard them.
        """
        curve = cal.fit("a", obs([(1.0, 0.6, 200)]))
        assert sum(b.samples for b in curve.bins) == 200

    def test_undersized_bins_are_merged_not_reported(self) -> None:
        """
        A 3-sample bin reading 100% would otherwise become a calibrated
        probability of 1.0 on the strength of three calls.
        """
        curve = cal.fit("a", obs([(0.1, 1.0, 3), (0.3, 0.5, 200)]), min_samples=50)
        assert all(b.samples >= 50 for b in curve.bins)
        assert all(b.hit_rate < 1.0 for b in curve.bins)

    def test_all_bins_undersized_still_returns_one_merged_bin(self) -> None:
        curve = cal.fit("a", obs([(0.1, 0.5, 10), (0.9, 0.5, 10)]), min_samples=50)
        assert curve is not None and len(curve.bins) == 1


class TestApply:
    def test_maps_conviction_to_its_bin_hit_rate(self) -> None:
        curve = cal.fit("a", obs([(0.1, 0.30, 200), (0.9, 0.80, 200)]))
        assert curve.apply(0.1) == pytest.approx(0.30, abs=0.02)
        assert curve.apply(0.9) == pytest.approx(0.80, abs=0.02)

    def test_falls_back_to_the_base_rate_outside_the_fitted_range(self) -> None:
        """
        "No resolved evidence at this level, so my best estimate is how often
        I'm right in general" — an honest answer rather than a degenerate one.
        """
        curve = cal.fit("a", obs([(0.5, 0.6, 200)]))
        assert curve.apply(-1.0) == pytest.approx(curve.base_rate)


class TestIsInformative:
    def test_a_genuinely_discriminating_agent_is_informative(self) -> None:
        curve = cal.fit("a", obs([
            (0.1, 0.35, 200), (0.3, 0.45, 200), (0.5, 0.55, 200),
            (0.7, 0.65, 200), (0.9, 0.75, 200),
        ]))
        assert curve.is_informative
        assert curve.spread == pytest.approx(0.40, abs=0.02)
        assert curve.monotonicity == 1.0

    def test_pure_noise_is_not_informative(self) -> None:
        """
        Identical accuracy at every conviction level. This is the case the real
        agents land in, and a fit that called it informative would be worse
        than no fit at all.
        """
        curve = cal.fit("a", obs([
            (0.1, 0.60, 200), (0.3, 0.60, 200), (0.5, 0.60, 200),
            (0.7, 0.60, 200), (0.9, 0.60, 200),
        ]))
        assert not curve.is_informative
        assert curve.spread == pytest.approx(0.0, abs=0.01)

    def test_an_inverted_signal_is_not_smoothed_into_a_rising_curve(self) -> None:
        """
        Monotonicity is measured, never enforced. Forcing the fitted rates to
        rise would manufacture the relationship the fit is meant to test.
        """
        curve = cal.fit("a", obs([
            (0.1, 0.80, 200), (0.5, 0.60, 200), (0.9, 0.40, 200),
        ]))
        assert curve.spread < 0
        assert curve.monotonicity == 0.0
        assert not curve.is_informative

    def test_a_single_bin_cannot_be_judged(self) -> None:
        curve = cal.fit("a", obs([(0.5, 0.6, 200)]))
        assert curve.monotonicity is None
        assert not curve.is_informative


class TestOverconfidence:
    def test_positive_when_stated_confidence_exceeds_accuracy(self) -> None:
        """The real pattern: ~97% stated in the top bin against ~60% actual."""
        curve = cal.fit("a", obs([(0.95, 0.60, 400)]))
        assert curve.mean_overconfidence == pytest.approx(0.35, abs=0.02)

    def test_negative_when_an_agent_understates_itself(self) -> None:
        curve = cal.fit("a", obs([(0.20, 0.60, 400)]))
        assert curve.mean_overconfidence < 0

    def test_near_zero_when_well_calibrated(self) -> None:
        curve = cal.fit("a", obs([(0.6, 0.6, 400)]))
        assert curve.mean_overconfidence == pytest.approx(0.0, abs=0.02)


class TestScoring:
    def test_calibration_improves_brier_on_an_overconfident_agent(self) -> None:
        observations = obs([(0.95, 0.60, 500)])
        curve = cal.fit("a", observations)
        raw = sum(cal.brier(c, h) for c, h in observations) / len(observations)
        fitted = sum(cal.brier(curve.apply(c), h) for c, h in observations) / len(observations)
        assert fitted < raw

    def test_calibration_cannot_manufacture_skill(self) -> None:
        """
        The honesty bound. A lens with no edge lands near a coin flip once
        calibrated — calibration removes the confidence penalty, it does not
        create predictive power.
        """
        observations = obs([
            (0.2, 0.5, 300), (0.5, 0.5, 300), (0.9, 0.5, 300),
        ])
        curve = cal.fit("a", observations)
        fitted = sum(cal.brier(curve.apply(c), h) for c, h in observations) / len(observations)
        assert cal.skill(fitted) == pytest.approx(0.0, abs=0.02)

    def test_skill_convention_matches_the_predictive_scorer(self) -> None:
        assert cal.skill(0.25) == pytest.approx(0.0)   # coin flip
        assert cal.skill(0.0) == pytest.approx(1.0)    # perfect
