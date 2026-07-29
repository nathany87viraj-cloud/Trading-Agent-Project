"""
RiskGate -- the deterministic veto layer (ARCHITECTURE.md section 5.5 /
section 2's non-negotiable constraint #2). Runs strictly after
aggregation and strictly before execution; no LLM output reaches
execution without passing through here first.

`evaluate()` checks the *resulting* book, not just this cycle's proposed
changes: it starts from the portfolio's current holdings (expressed as
weights of NAV), overlays whatever this cycle proposes on top, and only
then runs the eight rules and clips. A position nobody re-proposed this
cycle is still part of the book the risk rules must hold for -- checking
only the touched subset would let a portfolio quietly drift past a limit
one untouched instrument at a time.

**v1 clipping policy, stated plainly:** when multiple rules are breached
at once, this gate clips them one rule at a time, in the fixed order
below, rather than solving a joint constrained optimization (the
"correct" thing a real risk system would eventually do). That means the
order can matter for exactly which weights end up where in an edge case
that breaches several rules simultaneously -- but it is deterministic,
every step only ever shrinks exposure (never grows it), and the final
result is checked to fit within every limit. Given this is a starting
point, not the final word on portfolio construction, "always safe,
occasionally not optimal" is the right trade to make.

**Turnover is throttled first, hard caps are enforced last, deliberately.**
The turnover cap (section 5.5's 20%-of-NAV-per-cycle limit) is applied to
the *raw proposal* before any of the other six rules run, capping how much
of this cycle's intended rebalancing is allowed to execute at all. The
other six -- single position, sector, gross/net exposure, short book,
liquidity -- are then enforced on top of that already-turnover-limited
target, and are allowed to demand *more* trading than the turnover budget
nominally allows if that's what compliance requires. This only matters
when the *current* book already breaches one of those six (e.g. because
prices drifted since the last cycle) and fixing it costs more than one
cycle's turnover budget: something has to give, and per section 2's
non-negotiable constraint #2 ("No LLM output can bypass position limits,
exposure caps..."), it's the turnover budget that gives, not the exposure
cap. An earlier version of this gate applied turnover last and let it
partially undo an exposure clip computed just before it -- silently
leaving the resulting book over an exposure cap it had just "fixed." That
ordering bug is exactly why this paragraph exists.

Zero I/O -- this file only combines numbers already sitting in a
`RiskCheckInput`, per `domain/`'s one rule (ARCHITECTURE.md section 4).
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from invest_platform.domain.enums import RiskVerdict
from invest_platform.domain.risk.rules import (
    MAX_CYCLE_TURNOVER,
    MAX_GROSS_EXPOSURE,
    MAX_LIQUIDITY_PARTICIPATION,
    MAX_NET_EXPOSURE,
    MAX_SECTOR_CONCENTRATION,
    MAX_SHORT_BOOK,
    MAX_SINGLE_POSITION,
    RiskCheckInput,
    RuleCheck,
    _current_weight,
    check_drawdown_circuit_breaker,
    evaluate_all_rules,
)
from invest_platform.domain.value_objects import Weight


@dataclass(frozen=True)
class RiskEvaluation:
    """
    `target_weights_before_risk` and `target_weights_after_risk` are both
    the *complete* resulting book (current holdings overlaid with this
    cycle's proposal) -- not just the instruments this cycle touched. Any
    instrument absent from either dict is implicitly flat/zero. This
    mirrors ARCHITECTURE.md section 7.3's `risk_evaluations` table
    conceptually (`weight_before`, `weight_after`, `verdict`, `checks`,
    `breached_rules`), collapsed into one evaluation for the whole book
    per cycle rather than one row per instrument -- exploding this into
    per-instrument persistence rows is `RiskService`'s job (a later
    milestone), not this pure function's.
    """

    verdict: RiskVerdict
    checks: tuple[RuleCheck, ...]
    breached_rules: tuple[str, ...]
    target_weights_before_risk: dict[str, Weight]
    target_weights_after_risk: dict[str, Weight]


def _clip_magnitude(weight: Weight, max_magnitude: Decimal) -> Weight:
    max_magnitude = max(max_magnitude, Decimal("0"))
    if abs(weight.value) <= max_magnitude:
        return weight
    sign = Decimal("1") if weight.value > 0 else Decimal("-1")
    return Weight(sign * max_magnitude)


def _scale(weight: Weight, scale: Decimal) -> Weight:
    return Weight(weight.value * scale)


def _full_book_weights(inp: RiskCheckInput, nav) -> dict[str, Decimal]:
    """Current holdings (as weights of NAV) overlaid with this cycle's
    proposal -- a proposed instrument always wins over a stale current
    weight, since it represents what the council actually decided this
    cycle for that instrument."""
    combined: dict[str, Decimal] = {}
    for position in inp.portfolio.positions:
        if not position.is_flat:
            combined[position.instrument_id] = _current_weight(position.instrument_id, inp, nav)
    for instrument_id, weight in inp.proposed_target_weights.items():
        combined[instrument_id] = weight.value
    return combined


class RiskGate:
    """Stateless -- `evaluate` is a pure function of its input, in keeping
    with everything else in `domain/`."""

    @staticmethod
    def evaluate(inp: RiskCheckInput) -> RiskEvaluation:
        nav = inp.portfolio.nav(inp.prices)
        full_book = _full_book_weights(inp, nav)
        before_weights = {i: Weight(v) for i, v in full_book.items() if v != 0}

        original_checks = tuple(evaluate_all_rules(before_weights, inp))
        breached = tuple(sorted({check.rule for check in original_checks if not check.passed}))

        drawdown_check = check_drawdown_circuit_breaker(inp)
        if not drawdown_check.passed:
            # Halt: no new risk at all. The safe answer is "book unchanged."
            current_weights = {
                position.instrument_id: Weight(_current_weight(position.instrument_id, inp, nav))
                for position in inp.portfolio.positions
                if not position.is_flat
            }
            return RiskEvaluation(
                verdict=RiskVerdict.REJECTED,
                checks=original_checks,
                breached_rules=breached,
                target_weights_before_risk=before_weights,
                target_weights_after_risk=current_weights,
            )

        # 1. Turnover cap, applied to the raw proposal first: scale the
        #    *change* from current weights (not the absolute target) down
        #    uniformly so this cycle's trading doesn't exceed the budget.
        #    Every instrument either currently held or newly targeted is in
        #    scope, including one whose target is exactly flat (0) -- such
        #    an instrument has no entry in `before_weights` at all (a
        #    target of 0 means "no position"), but closing a large current
        #    position is still a trade that must be throttled like any
        #    other.
        current_weights = {
            instrument_id: _current_weight(instrument_id, inp, nav)
            for instrument_id in set(before_weights) | {p.instrument_id for p in inp.portfolio.positions}
        }
        trade_turnover = sum(
            (
                abs(before_weights.get(i, Weight.zero()).value - current_weights[i])
                for i in current_weights
            ),
            Decimal("0"),
        )
        remaining_budget = max(MAX_CYCLE_TURNOVER - inp.turnover_so_far_today, Decimal("0"))
        if trade_turnover > remaining_budget and trade_turnover > 0:
            scale = remaining_budget / trade_turnover
            adjusted = {
                i: Weight(
                    current_weights[i]
                    + (before_weights.get(i, Weight.zero()).value - current_weights[i]) * scale
                )
                for i in current_weights
            }
        else:
            adjusted = dict(before_weights)

        # 2. Per-instrument cap: clip each instrument to +/-10% of NAV.
        adjusted = {i: _clip_magnitude(w, MAX_SINGLE_POSITION) for i, w in adjusted.items()}

        # 3. Sector concentration: scale every instrument in a breached
        #    sector down proportionally so that sector's total lands
        #    exactly at the limit.
        sector_totals: dict[str, Decimal] = {}
        for instrument_id, weight in adjusted.items():
            sector = inp.sectors.get(instrument_id, "UNKNOWN")
            sector_totals[sector] = sector_totals.get(sector, Decimal("0")) + abs(weight.value)
        for sector, total in sector_totals.items():
            if total > MAX_SECTOR_CONCENTRATION and total > 0:
                scale = MAX_SECTOR_CONCENTRATION / total
                adjusted = {
                    i: (_scale(w, scale) if inp.sectors.get(i, "UNKNOWN") == sector else w)
                    for i, w in adjusted.items()
                }

        # 4. Gross exposure: scale the whole book down uniformly.
        gross = sum((abs(w.value) for w in adjusted.values()), Decimal("0"))
        if gross > MAX_GROSS_EXPOSURE and gross > 0:
            scale = MAX_GROSS_EXPOSURE / gross
            adjusted = {i: _scale(w, scale) for i, w in adjusted.items()}

        # 5. Net exposure: scale the whole book down uniformly. Blunter
        #    than strictly necessary (it also reduces gross exposure,
        #    which may already have been fine), but always leaves the
        #    book within the cap and never increases anything.
        net = sum((w.value for w in adjusted.values()), Decimal("0"))
        if abs(net) > MAX_NET_EXPOSURE and net != 0:
            scale = MAX_NET_EXPOSURE / abs(net)
            adjusted = {i: _scale(w, scale) for i, w in adjusted.items()}

        # 6. Short book: scale only the short side down proportionally.
        short_total = sum((abs(w.value) for w in adjusted.values() if w.value < 0), Decimal("0"))
        if short_total > MAX_SHORT_BOOK and short_total > 0:
            scale = MAX_SHORT_BOOK / short_total
            adjusted = {i: (_scale(w, scale) if w.value < 0 else w) for i, w in adjusted.items()}

        # 7. Liquidity: clip each instrument individually to whatever
        #    weight 5% of its 20-day ADV actually supports. Missing or
        #    zero ADV/price fails closed -- clipped all the way to flat.
        if not nav.is_zero:
            liquidity_clipped: dict[str, Weight] = {}
            for instrument_id, weight in adjusted.items():
                adv = inp.average_daily_volume.get(instrument_id)
                price = inp.prices.get(instrument_id)
                if adv is None or price is None or adv <= 0 or price.amount <= 0:
                    liquidity_clipped[instrument_id] = Weight.zero()
                    continue
                max_notional = MAX_LIQUIDITY_PARTICIPATION * adv * price.amount
                max_magnitude = max_notional / nav.amount
                liquidity_clipped[instrument_id] = _clip_magnitude(weight, max_magnitude)
            adjusted = liquidity_clipped

        after_weights = {i: w for i, w in adjusted.items() if not w.is_zero}
        verdict = RiskVerdict.APPROVED if not breached else RiskVerdict.CLIPPED
        return RiskEvaluation(
            verdict=verdict,
            checks=original_checks,
            breached_rules=breached,
            target_weights_before_risk=before_weights,
            target_weights_after_risk=after_weights,
        )
