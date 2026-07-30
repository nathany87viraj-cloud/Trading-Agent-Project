"""
Grounding score: did the agent's numbers match reality?

This is the half of accuracy that is available *immediately* -- the moment an
argument exists, every claim in it can be checked against the archive, with
no waiting for the market to resolve anything. For LLM agents it is also the
more urgent half, because a fabricated figure is the failure mode that both
happens most often and is hardest for a reader to catch: "trades at a modest
22x" reads exactly as fluently when the real number is 41x.

Three deliberate design decisions, each of which is a way of NOT flattering
the agents:

1. **UNVERIFIABLE is not a failure, and is not free either.** A claim about a
   metric the archive has no observation for has not been shown false, so it
   cannot count against accuracy. But it cannot count *for* it either, so it
   stays out of the numerator and the denominator both, and is reported as
   its own count. An agent whose every claim is unverifiable gets no score,
   not a perfect one -- see `coverage`.

2. **Tolerance is relative, not absolute.** Agents quote rounded figures
   ("about 41x"), and a fixed epsilon that is generous for a P/E of 40 is
   meaningless for a market cap of 5e12. Comparison is on relative error.

3. **Sign and magnitude errors are never tolerated into a pass.** A claimed
   ROE of -0.14 against an actual +0.14 is a different company; a claimed
   1.41 against 141 is the percent-vs-fraction confusion that unit
   labelling exists to prevent. Both fail regardless of tolerance.

Pure computation: takes the claims and a plain mapping of actual values, and
returns a report. No database, no network -- the caller does the lookup and
passes the result in, which is what keeps this file inside `domain/` and
unit-testable with no fixtures.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from invest_platform.domain.enums import ClaimVerdict, Signal
from invest_platform.domain.models.debate import Claim

# 2% relative tolerance. Wide enough for an agent that rounds 40.94 to "41x"
# (0.15% error) or says "about 80%" for 79.548 (0.57%), tight enough that
# 22x-against-41x (46% error) can never slip through.
DEFAULT_TOLERANCE = 0.02


@dataclass(frozen=True)
class ClaimCheck:
    """The outcome of checking one claim."""

    claim: Claim
    verdict: ClaimVerdict
    actual: float | None
    relative_error: float | None = None
    note: str = ""


@dataclass(frozen=True)
class GroundingReport:
    """
    An agent's grounding result for one argument.

    `score` is `verified / (verified + contradicted)` -- the share of
    *checkable* claims that held up. `coverage` is the share of claims that
    were checkable at all. Both are needed to read the result honestly: a
    score of 1.0 on coverage of 0.1 means one claim checked out and nine
    could not be checked, which is not the same as a well-grounded argument,
    and a single blended number would hide the difference.
    """

    checks: tuple[ClaimCheck, ...]
    off_mandate: tuple[Claim, ...] = field(default_factory=tuple)

    @property
    def verified(self) -> int:
        return sum(1 for c in self.checks if c.verdict == ClaimVerdict.VERIFIED)

    @property
    def contradicted(self) -> int:
        return sum(1 for c in self.checks if c.verdict == ClaimVerdict.CONTRADICTED)

    @property
    def unverifiable(self) -> int:
        return sum(1 for c in self.checks if c.verdict == ClaimVerdict.UNVERIFIABLE)

    @property
    def checkable(self) -> int:
        return self.verified + self.contradicted

    @property
    def score(self) -> float | None:
        """
        Share of checkable claims that were correct, or None when nothing was
        checkable. None rather than 0.0 or 1.0 on purpose: an agent whose
        claims could not be checked has not scored badly and has not scored
        well, and forcing a number here would invent a result. The caller
        surfaces it as "no score" and `coverage` says why.
        """
        if self.checkable == 0:
            return None
        return self.verified / self.checkable

    @property
    def coverage(self) -> float | None:
        """Share of claims that could be checked at all."""
        if not self.checks:
            return None
        return self.checkable / len(self.checks)

    @property
    def fabricated_any(self) -> bool:
        """Whether any claim was flatly contradicted by the archive."""
        return self.contradicted > 0


def check_claim(
    claim: Claim,
    actual: float | None,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
) -> ClaimCheck:
    """Check one claim against the archive's value for its metric."""
    if actual is None:
        return ClaimCheck(
            claim=claim,
            verdict=ClaimVerdict.UNVERIFIABLE,
            actual=None,
            note=f"no archived observation for {claim.metric!r}",
        )

    if claim.value is None:
        # The agent tagged a signal but asserted no number. Nothing to check;
        # it is a qualitative point, not a false one.
        return ClaimCheck(
            claim=claim,
            verdict=ClaimVerdict.UNVERIFIABLE,
            actual=actual,
            note="claim carries no value to compare",
        )

    claimed = float(claim.value)

    # Sign disagreement is categorical, not a matter of degree: a claimed
    # positive ROE against an actual negative one is a different company, and
    # no tolerance should ever absorb it. Checked before relative error
    # because relative error on opposite signs is a meaningless number.
    if (claimed < 0) != (actual < 0) and claimed != 0 and actual != 0:
        return ClaimCheck(
            claim=claim,
            verdict=ClaimVerdict.CONTRADICTED,
            actual=actual,
            relative_error=None,
            note=f"sign disagreement: claimed {claimed}, actual {actual}",
        )

    if actual == 0:
        # Relative error is undefined against zero, so fall back to exactness.
        verdict = ClaimVerdict.VERIFIED if claimed == 0 else ClaimVerdict.CONTRADICTED
        return ClaimCheck(
            claim=claim, verdict=verdict, actual=actual, relative_error=None,
            note="actual is zero; compared exactly",
        )

    relative_error = abs(claimed - actual) / abs(actual)
    verdict = (
        ClaimVerdict.VERIFIED if relative_error <= tolerance else ClaimVerdict.CONTRADICTED
    )
    note = ""
    if verdict == ClaimVerdict.CONTRADICTED:
        note = f"claimed {claimed}, actual {actual} ({relative_error:.1%} off)"
        # Flag the specific error that unit labelling exists to catch, because
        # "141 vs 1.41" is a units bug in the agent's reading of the archive
        # rather than a hallucination, and the fix is different.
        for factor, label in ((100.0, "x100"), (0.01, "/100")):
            if abs(claimed - actual * factor) / abs(actual * factor) <= tolerance:
                note += f" -- looks like a unit error ({label}); check the metric's unit"
                break
    return ClaimCheck(
        claim=claim,
        verdict=verdict,
        actual=actual,
        relative_error=relative_error,
        note=note,
    )


def score_grounding(
    claims: tuple[Claim, ...],
    actuals: dict[str, float | None],
    *,
    permitted_signals: tuple[Signal, ...] | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
) -> GroundingReport:
    """
    Check every claim in an argument.

    `actuals` maps metric name -> the archive's value as known at the debate's
    `as_of`. A metric absent from the mapping is treated the same as one
    present with a None value: unverifiable. The CALLER is responsible for
    building that mapping with point-in-time gating -- passing today's
    fundamentals in to score a debate dated last year would make every agent
    look well grounded against data it could not have seen.
    """
    checks = tuple(
        check_claim(claim, actuals.get(claim.metric), tolerance=tolerance)
        for claim in claims
    )
    off_mandate: tuple[Claim, ...] = ()
    if permitted_signals is not None:
        allowed = set(permitted_signals)
        off_mandate = tuple(c for c in claims if c.signal not in allowed)
    return GroundingReport(checks=checks, off_mandate=off_mandate)
