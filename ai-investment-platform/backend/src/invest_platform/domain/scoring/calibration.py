"""
Turning an agent's conviction into a probability it is actually right.

The backtest exposed a mismatch that no amount of tuning thresholds would fix.
`domain/scoring/predictive.py` scores with a Brier score, which reads conviction
as "the probability I am directionally correct". The agents produce conviction
as *signal strength* -- how far a metric sits along its ramp. Those are
different quantities, and treating one as the other is why every agent posted a
large negative skill while its outcomes were near a coin flip: `bull-momentum`
announced 0.71 confidence and was right 61% of the time.

Calibration is the map between them, fitted from resolved predictions rather
than assumed.

The diagnostic that matters more than the mapping
─────────────────────────────────────────────────
Fitting a curve always produces a curve. The question worth asking first is
whether conviction carries information *at all* -- does a 0.9 call actually
land more often than a 0.3 call from the same agent? `CalibrationCurve.is_
informative` answers that, and `monotonicity` reports how consistently accuracy
rises with conviction.

Monotonicity is deliberately NOT enforced. Forcing the fitted rates to increase
would manufacture the very relationship this is meant to test, and an agent
whose conviction is pure noise would come back looking calibrated instead of
looking useless. A flat or jagged curve is a finding, not a fitting problem.

Zero I/O: fitting takes a list of (conviction, hit) pairs and the caller
supplies them from wherever they live.
"""
from __future__ import annotations

from dataclasses import dataclass

# Below this many resolved calls a bin's hit rate is noise. Bins that fall short
# are merged into their neighbour rather than reported, because a 3-sample bin
# reading 100% would otherwise become a calibrated probability of 1.0.
MIN_BIN_SAMPLES = 50


@dataclass(frozen=True)
class Bin:
    lo: float
    hi: float
    hit_rate: float
    samples: int
    mean_conviction: float

    @property
    def gap(self) -> float:
        """How far the agent's stated conviction sat from reality in this bin."""
        return self.mean_conviction - self.hit_rate


@dataclass(frozen=True)
class CalibrationCurve:
    agent_key: str
    bins: tuple[Bin, ...]
    base_rate: float          # hit rate across every call, the fallback
    samples: int

    def apply(self, conviction: float) -> float:
        """
        Map raw conviction to a calibrated probability.

        Falls back to the agent's overall hit rate outside the fitted range or
        when no bin qualified. That fallback is the honest answer rather than a
        degenerate one: "I have no resolved evidence at this conviction level,
        so my best estimate is how often I'm right in general."
        """
        for b in self.bins:
            if b.lo <= conviction <= b.hi:
                return b.hit_rate
        return self.base_rate

    @property
    def monotonicity(self) -> float | None:
        """
        Share of adjacent bin pairs where accuracy rises with conviction.

        1.0 means conviction orders outcomes perfectly; 0.5 is what you would
        expect if conviction were noise. None when there are too few bins to
        say anything.
        """
        if len(self.bins) < 2:
            return None
        pairs = list(zip(self.bins, self.bins[1:]))
        rising = sum(1 for a, b in pairs if b.hit_rate >= a.hit_rate)
        return rising / len(pairs)

    @property
    def spread(self) -> float | None:
        """Hit-rate difference between the most and least confident bins."""
        if len(self.bins) < 2:
            return None
        return self.bins[-1].hit_rate - self.bins[0].hit_rate

    @property
    def is_informative(self) -> bool:
        """
        Whether conviction is worth keeping as a variable.

        Requires the most-confident bin to beat the least-confident by a real
        margin AND accuracy to rise more often than not. An agent failing this
        is not broken -- its lens may still beat the baseline -- but its
        conviction should be replaced by a flat constant, because varying it is
        adding noise to position sizing rather than information.
        """
        spread, mono = self.spread, self.monotonicity
        return spread is not None and mono is not None and spread >= 0.05 and mono >= 0.6

    @property
    def mean_overconfidence(self) -> float:
        """
        Sample-weighted gap between stated conviction and observed accuracy.
        Positive means the agent claims more certainty than it earns.
        """
        if not self.samples:
            return 0.0
        return sum(b.gap * b.samples for b in self.bins) / sum(b.samples for b in self.bins)


def fit(
    agent_key: str,
    observations: list[tuple[float, bool]],
    *,
    n_bins: int = 5,
    min_samples: int = MIN_BIN_SAMPLES,
) -> CalibrationCurve | None:
    """
    Fit a binned calibration curve from (conviction, hit) pairs.

    Equal-width bins over [0, 1] rather than equal-count quantiles: the
    question being asked is "what does a conviction of 0.8 mean?", and that has
    to be answerable at a fixed conviction level regardless of how often this
    agent happens to emit one. Quantile bins would move the boundaries per
    agent and make two agents' curves incomparable.

    Returns None when there is not enough resolved history to say anything,
    which the caller should treat as "keep the raw conviction" rather than as
    an error.
    """
    if not observations:
        return None
    base = sum(1 for _, hit in observations if hit) / len(observations)

    raw: list[Bin] = []
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        # Closed upper edge on the last bin so a conviction of exactly 1.0
        # lands somewhere instead of falling through to the base rate.
        members = [
            (c, h) for c, h in observations
            if (lo <= c < hi) or (i == n_bins - 1 and c == 1.0)
        ]
        if not members:
            continue
        raw.append(
            Bin(
                lo=lo, hi=hi,
                hit_rate=sum(1 for _, h in members if h) / len(members),
                samples=len(members),
                mean_conviction=sum(c for c, _ in members) / len(members),
            )
        )

    if not raw:
        return None

    # Merge undersized bins into the neighbour above, then the one below for a
    # trailing remainder. A bin of 3 observations reading 100% would otherwise
    # become a calibrated probability of 1.0 on the strength of three calls.
    merged: list[Bin] = []
    carry: list[Bin] = []
    for b in raw:
        carry.append(b)
        if sum(x.samples for x in carry) >= min_samples:
            merged.append(_combine(carry))
            carry = []
    if carry:
        if merged:
            merged[-1] = _combine([merged[-1], *carry])
        else:
            merged.append(_combine(carry))

    return CalibrationCurve(
        agent_key=agent_key,
        bins=tuple(merged),
        base_rate=base,
        samples=len(observations),
    )


def _combine(bins: list[Bin]) -> Bin:
    total = sum(b.samples for b in bins)
    return Bin(
        lo=bins[0].lo,
        hi=bins[-1].hi,
        hit_rate=sum(b.hit_rate * b.samples for b in bins) / total,
        samples=total,
        mean_conviction=sum(b.mean_conviction * b.samples for b in bins) / total,
    )


def brier(probability: float, hit: bool) -> float:
    """The Brier contribution of one call. Lower is better."""
    return (probability - (1.0 if hit else 0.0)) ** 2


def skill(mean_brier: float) -> float:
    """Rescaled so 0.0 is a coin flip — same convention as predictive.py."""
    return 1.0 - 4.0 * mean_brier
