# Phase 2 (M3: "Portfolio, risk, execution") vs. full ARCHITECTURE.md

Phase 1 built the pure domain core (enums, value objects, `MarketContext`,
`AgentRecommendation`). Phase 2 adds the pieces M3 groups together
(ARCHITECTURE.md section 8): `Position`/`Order`/`Portfolio` domain models,
the eight deterministic risk rules with veto power, and a paper broker
that simulates fills. Still nothing that talks to an LLM, a database, or
a real broker -- this phase is exercised entirely with hand-written
portfolios and price maps, matching M3's own exit criterion: "Feed a
hand-written list of target weights through risk + execution; NAV and
positions reconcile to the cent."

## What's here

```
backend/src/invest_platform/
├── domain/
│   ├── enums.py                 + OrderSide, OrderType, OrderStatus, RiskVerdict
│   ├── models/
│   │   ├── position.py          Position
│   │   ├── order.py             Order, Fill
│   │   └── portfolio.py         Portfolio
│   └── risk/
│       ├── rules.py             RiskCheckInput, RuleCheck, the 8 default rules
│       └── gate.py              RiskGate, RiskEvaluation
└── services/
    └── execution_service.py     execute_target_weights() -- the paper broker
```

Plus `backend/tests/unit/domain/{test_position,test_order,test_portfolio,test_risk}.py`
and `backend/tests/unit/services/test_execution_service.py`.

`services/` is a new top-level package this phase -- the first thing in
this codebase that orchestrates domain objects into a result rather than
just describing a shape. ARCHITECTURE.md's one rule (section 4) is
one-directional: `domain/` may not import from `services/`, but
`services/` importing from `domain/` is exactly how it's supposed to
work, and `execution_service.py` does exactly that.

## Two real bugs this phase caught, and what they say about the design

Building this incrementally against actual test scenarios (not just
writing the code and assuming it right) surfaced two genuine bugs in the
first draft of `RiskGate.evaluate()`, both now fixed and covered by
regression tests:

**1. An instrument being closed to flat could dodge the turnover clip.**
A proposed target weight of exactly zero means "no position," so that
instrument has no entry in the internal weights dict at all -- and the
turnover-throttling step originally only iterated over that dict's keys,
never touching an instrument that had been clipped out of it entirely.
Closing a large position was therefore applied in full, regardless of
the 20%-of-NAV turnover budget. Fixed by iterating over the full set of
instruments either currently held or targeted, not just the ones present
in the (possibly emptied-out) target dict. See `test_risk.py`'s
`test_turnover_cap_scales_the_trade_proportionally`.

**2. Applying the turnover clip last let it partially undo an exposure
clip computed just before it.** The original rule order ran the six hard
caps (single position through liquidity) first, then turnover last. When
a portfolio's current holdings already breached a hard cap (e.g. gross
exposure, from price drift since the last cycle) and the correction
needed more trading than the turnover budget allowed, the turnover step
would scale the correction back down -- silently leaving the final book
still over the exposure cap it had just been clipped to satisfy. That
directly undermines section 2's non-negotiable constraint #2 ("No LLM
output can bypass position limits, exposure caps"). Fixed by reordering:
turnover now throttles the *raw proposal* first, and the six hard caps
run afterward, on top of the turnover-limited base, and are allowed to
demand more trading than the nominal turnover budget if that's what
compliance requires. This is a deliberate priority call (documented at
the top of `gate.py`): hard risk caps outrank the turnover budget, not the
other way around. Real risk systems make the same call for the same
reason -- a cost/turnover limit is there to throttle discretionary
trading, not to protect an already-out-of-limits book from being fixed.

Neither bug would have been obvious from reading the code once -- both
only showed up by constructing a concrete scenario, computing the
expected numbers by hand, and checking the actual output against them.
That's the same lesson ARCHITECTURE.md section 1.4 makes about look-ahead
bias: subtle correctness bugs in a system like this hide in the
interaction between rules, not within any single rule read in isolation.

## Design decisions worth flagging

**The risk gate checks the resulting book, not just this cycle's
proposal.** `RiskCheckInput.proposed_target_weights` is overlaid onto the
portfolio's *current* holdings (expressed as weights of NAV) before any
rule runs. An instrument nobody re-proposed this cycle still counts
toward sector concentration, gross exposure, and every other rule --
checking only the touched subset would let a portfolio quietly drift past
a limit one untouched instrument at a time, which defeats the point of a
veto layer.

**Clipping is sequential, not a joint optimization.** When several rules
are breached simultaneously, `RiskGate` clips them one at a time in a
fixed order (turnover, single position, sector, gross, net, short,
liquidity) rather than solving a proper constrained optimization for the
"best" compliant book. This is stated plainly in `gate.py`'s docstring as
a v1 simplification: every step only ever shrinks exposure, and the final
result is always checked to fit within every limit, but the specific
numbers it lands on in a multi-breach edge case aren't necessarily
optimal. Good enough for "always safe," not the final word on portfolio
construction.

**Liquidity fails closed.** If ADV or price data is missing for an
instrument, `check_liquidity` doesn't skip it -- it's treated as a
breach, clipped all the way to flat. A rule that silently passes when it
can't actually verify anything would defeat the point of a deterministic
gate with veto power.

**`ExecutionService` resolves the "sell vs. short" ambiguity
ARCHITECTURE.md section 1.2 deliberately keeps out of agents and out of
`Direction`.** `_orders_for_delta()` splits a quantity change that
crosses through zero (covering a short and going long in the same
rebalance, or the mirror image) into two separate orders -- one that
exactly closes the old position, one that opens the new one -- so every
individual `Fill` is unambiguously "adding," "reducing," or "opening from
flat," never a blend of two of those at once.

**Cost accounting uses weighted-average cost basis, not FIFO/LIFO lots.**
`_new_avg_cost()` in `execution_service.py` re-bases a position's average
cost only when adding to it in the same direction; a partial reduction
leaves the cost basis untouched (you're realizing P&L on the reduced
portion, not re-basing what's left). Realized P&L itself isn't tracked
yet -- that's a `Portfolio`-level or ledger-level concern for a later
milestone.

**Slippage and commission are flat-rate, not size/ADV-scaled.**
ARCHITECTURE.md section 5.6 describes slippage "scaled by size/ADV" as
the more realistic model. `execute_target_weights()` uses constant
`Bps` rates for both (defaults: 5 bps slippage, 1 bp commission) as a v1
placeholder -- upgrading to a size-scaled model is natural once this
function is wired to real average-daily-volume data, which the risk
gate's liquidity rule already consumes.

## How this was verified

Same constraint as Phase 0 and Phase 1: no PyPI access in this sandbox,
so `pytest` couldn't actually run `backend/tests/unit/domain/{test_position,
test_order,test_portfolio,test_risk}.py` and
`backend/tests/unit/services/test_execution_service.py` here. Every
scenario in those files -- including both bug-catching regression tests
above -- was independently re-run against the real code via
`PYTHONPATH=backend/src python3 -c "..."`, using plain `assert`-style
checks, and all of them pass as of this writing. The two bugs described
above were *found* by this same process (an assertion failed against the
real code, not against a mental model of it), then fixed in `gate.py`,
then re-verified. Confirmed separately with `grep` that nothing under
`domain/` imports from `infrastructure/`, `api/`, or `services/`.

## Natural next steps (not part of this chat's scope)

1. `CycleOrchestrator` (M4) -- the state machine that would actually call
   `RiskGate.evaluate()` then `execute_target_weights()` in sequence,
   persisting a `DecisionCycle` row at each transition.
2. The `fundamentals` table and its `as_of`-gated repository (carried
   over from Phase 0/1's notes) -- still the prerequisite for
   `MarketContext.fundamentals` to ever be populated from real data.
3. The first quant agent (`agents/quant/momentum.py`, M5) -- can now
   produce a real `AgentRecommendation`, which `RiskGate` and
   `execute_target_weights()` can now actually act on.
4. Persisting `Portfolio`/`Position`/`Order`/`Fill` to the database --
   everything in this phase operates on in-memory objects; wiring them to
   SQLite (or Postgres, per the original architecture) is additive, not a
   rewrite, since the pure shapes already match ARCHITECTURE.md section
   7.3/7.4's schema.
