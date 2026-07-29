"""
The eight default risk rules (ARCHITECTURE.md section 5.5's table), as
pure predicate functions over a `RiskCheckInput`.

Every rule here is "plain Python with a unit test," exactly as section 2's
non-negotiable constraint #2 demands: "No LLM output can bypass position
limits, exposure caps, or the drawdown circuit breaker." That constraint
is enforced structurally, not by convention -- `RiskCheckInput` only
accepts already-computed numbers (`Weight`, `Decimal`, `Money`), never an
`AgentRecommendation` or raw LLM output. There is no code path from "what
an LLM said" to "what a risk rule sees" that doesn't pass through
`AggregationService`'s consensus math first (a later milestone) -- by the
time anything reaches this file, it's just numbers.

Every input this file needs but cannot compute itself (sector membership,
average daily volume, the portfolio's all-time-high NAV) is passed in on
`RiskCheckInput`, pre-assembled by whatever later milestone owns that data
(the point-in-time repository, `RiskService`). This file only ever
combines numbers that are already in hand -- no I/O, per `domain/`'s one
rule (ARCHITECTURE.md section 4).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

from invest_platform.domain.models.portfolio import Portfolio
from invest_platform.domain.value_objects import Money, Weight, to_decimal

# ARCHITECTURE.md section 5.5's table, verbatim.
MAX_SINGLE_POSITION = Decimal("0.10")
MAX_SECTOR_CONCENTRATION = Decimal("0.30")
MAX_GROSS_EXPOSURE = Decimal("1.50")
MAX_NET_EXPOSURE = Decimal("1.00")
MAX_SHORT_BOOK = Decimal("0.30")
MAX_LIQUIDITY_PARTICIPATION = Decimal("0.05")  # of 20-day ADV
DRAWDOWN_HALT_THRESHOLD = Decimal("0.15")  # halt at -15% from peak
MAX_CYCLE_TURNOVER = Decimal("0.20")


@dataclass(frozen=True)
class RiskCheckInput:
    """
    Everything the risk gate needs for one cycle, pre-assembled.

    `proposed_target_weights` holds one `Weight` per instrument -- signed,
    individually within [-1, 1] by `Weight`'s own construction rule -- but
    every aggregate this file computes from them (sector totals, gross
    exposure up to 150%) is a plain `Decimal`, specifically because those
    aggregates can legitimately exceed the range a single `Weight` is
    allowed to represent.
    """

    portfolio: Portfolio
    prices: dict[str, Money]
    sectors: dict[str, str]
    average_daily_volume: dict[str, Decimal]
    peak_nav: Money
    proposed_target_weights: dict[str, Weight]
    turnover_so_far_today: Decimal = Decimal("0")

    def __post_init__(self) -> None:
        if self.peak_nav.currency != self.portfolio.base_currency:
            raise ValueError(
                f"peak_nav currency {self.peak_nav.currency} does not match "
                f"portfolio base_currency {self.portfolio.base_currency}"
            )
        if self.peak_nav.is_negative:
            raise ValueError(f"peak_nav must not be negative, got {self.peak_nav}")
        turnover = to_decimal(self.turnover_so_far_today, field_name="turnover_so_far_today")
        if turnover < 0:
            raise ValueError(f"turnover_so_far_today must not be negative, got {turnover}")
        object.__setattr__(self, "turnover_so_far_today", turnover)


@dataclass(frozen=True)
class RuleCheck:
    """One rule's verdict against one set of proposed weights."""

    rule: str
    passed: bool
    observed: Decimal
    limit: Decimal
    instrument_id: str | None = None
    detail: str | None = None


def _current_weight(instrument_id: str, inp: RiskCheckInput, nav: Money) -> Decimal:
    """The instrument's *current* weight of NAV, 0 if untraded or NAV is 0
    (can't meaningfully express a fraction of a zero NAV)."""
    if nav.is_zero:
        return Decimal("0")
    position = inp.portfolio.position_for(instrument_id)
    if position is None or position.is_flat:
        return Decimal("0")
    price = inp.prices.get(instrument_id)
    if price is None:
        return Decimal("0")
    return position.market_value(price).amount / nav.amount


def check_max_single_position(
    weights: dict[str, Weight], inp: RiskCheckInput
) -> list[RuleCheck]:
    return [
        RuleCheck(
            rule="max_single_position",
            passed=abs(weight.value) <= MAX_SINGLE_POSITION,
            observed=abs(weight.value),
            limit=MAX_SINGLE_POSITION,
            instrument_id=instrument_id,
        )
        for instrument_id, weight in weights.items()
    ]


def check_max_sector_concentration(
    weights: dict[str, Weight], inp: RiskCheckInput
) -> list[RuleCheck]:
    totals: dict[str, Decimal] = {}
    for instrument_id, weight in weights.items():
        sector = inp.sectors.get(instrument_id, "UNKNOWN")
        totals[sector] = totals.get(sector, Decimal("0")) + abs(weight.value)
    return [
        RuleCheck(
            rule="max_sector_concentration",
            passed=observed <= MAX_SECTOR_CONCENTRATION,
            observed=observed,
            limit=MAX_SECTOR_CONCENTRATION,
            detail=f"sector={sector}",
        )
        for sector, observed in totals.items()
    ]


def check_max_gross_exposure(weights: dict[str, Weight], inp: RiskCheckInput) -> RuleCheck:
    observed = sum((abs(w.value) for w in weights.values()), Decimal("0"))
    return RuleCheck(
        rule="max_gross_exposure",
        passed=observed <= MAX_GROSS_EXPOSURE,
        observed=observed,
        limit=MAX_GROSS_EXPOSURE,
    )


def check_max_net_exposure(weights: dict[str, Weight], inp: RiskCheckInput) -> RuleCheck:
    observed = sum((w.value for w in weights.values()), Decimal("0"))
    return RuleCheck(
        rule="max_net_exposure",
        passed=-MAX_NET_EXPOSURE <= observed <= MAX_NET_EXPOSURE,
        observed=observed,
        limit=MAX_NET_EXPOSURE,
    )


def check_max_short_book(weights: dict[str, Weight], inp: RiskCheckInput) -> RuleCheck:
    observed = sum((abs(w.value) for w in weights.values() if w.value < 0), Decimal("0"))
    return RuleCheck(
        rule="max_short_book",
        passed=observed <= MAX_SHORT_BOOK,
        observed=observed,
        limit=MAX_SHORT_BOOK,
    )


def check_liquidity(weights: dict[str, Weight], inp: RiskCheckInput) -> list[RuleCheck]:
    """
    Position size vs. 20-day ADV. Missing ADV or price data fails closed
    (treated as a breach, not skipped) -- a rule that silently passes
    when it can't actually check anything would defeat the point of
    having a deterministic gate with veto power (section 2, constraint 2).
    """
    nav = inp.portfolio.nav(inp.prices)
    checks = []
    for instrument_id, weight in weights.items():
        adv = inp.average_daily_volume.get(instrument_id)
        price = inp.prices.get(instrument_id)
        if adv is None or price is None or adv <= 0 or nav.is_zero:
            checks.append(
                RuleCheck(
                    rule="liquidity",
                    passed=False,
                    observed=Decimal("1"),
                    limit=MAX_LIQUIDITY_PARTICIPATION,
                    instrument_id=instrument_id,
                    detail="missing or zero ADV/price/NAV -- cannot verify liquidity",
                )
            )
            continue
        target_notional = abs(weight.value) * nav.amount
        target_shares = target_notional / price.amount if price.amount != 0 else Decimal("0")
        observed = target_shares / adv
        checks.append(
            RuleCheck(
                rule="liquidity",
                passed=observed <= MAX_LIQUIDITY_PARTICIPATION,
                observed=observed,
                limit=MAX_LIQUIDITY_PARTICIPATION,
                instrument_id=instrument_id,
            )
        )
    return checks


def check_drawdown_circuit_breaker(inp: RiskCheckInput) -> RuleCheck:
    """
    Halts *new* risk at -15% from the all-time-high NAV (section 5.5).
    Uses the portfolio's current NAV under `inp.prices` -- i.e. before any
    proposed trade -- since the breaker's job is to decide whether new
    risk is allowed at all, not to evaluate the proposal's own effect on
    drawdown.
    """
    nav = inp.portfolio.nav(inp.prices)
    if inp.peak_nav.is_zero:
        drawdown = Decimal("0")
    else:
        drawdown = (inp.peak_nav.amount - nav.amount) / inp.peak_nav.amount
    return RuleCheck(
        rule="drawdown_circuit_breaker",
        passed=drawdown < DRAWDOWN_HALT_THRESHOLD,
        observed=drawdown,
        limit=DRAWDOWN_HALT_THRESHOLD,
    )


def check_turnover_cap(weights: dict[str, Weight], inp: RiskCheckInput) -> RuleCheck:
    """Sum of |target - current| weight across every instrument either
    currently held or newly proposed, plus whatever's already turned over
    this cycle, against the 20%-of-NAV cap."""
    nav = inp.portfolio.nav(inp.prices)
    instrument_ids = set(weights) | {p.instrument_id for p in inp.portfolio.positions}
    cycle_turnover = Decimal("0")
    for instrument_id in instrument_ids:
        target = weights.get(instrument_id)
        target_value = target.value if target is not None else Decimal("0")
        current_value = _current_weight(instrument_id, inp, nav)
        cycle_turnover += abs(target_value - current_value)
    observed = inp.turnover_so_far_today + cycle_turnover
    return RuleCheck(
        rule="turnover_cap",
        passed=observed <= MAX_CYCLE_TURNOVER,
        observed=observed,
        limit=MAX_CYCLE_TURNOVER,
    )


def evaluate_all_rules(weights: dict[str, Weight], inp: RiskCheckInput) -> list[RuleCheck]:
    """Run all eight rules against `weights` (which need not be the
    original proposal -- `RiskGate` also calls this against intermediate,
    partially-clipped weights while it works). Returns every check, passed
    or not, in table-row order matching section 5.5."""
    checks: list[RuleCheck] = []
    checks.extend(check_max_single_position(weights, inp))
    checks.extend(check_max_sector_concentration(weights, inp))
    checks.append(check_max_gross_exposure(weights, inp))
    checks.append(check_max_net_exposure(weights, inp))
    checks.append(check_max_short_book(weights, inp))
    checks.extend(check_liquidity(weights, inp))
    checks.append(check_drawdown_circuit_breaker(inp))
    checks.append(check_turnover_cap(weights, inp))
    return checks
