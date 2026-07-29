# Phase 1 (M1: "Domain core") vs. full ARCHITECTURE.md

Phase 0 built a project skeleton, a SQLite schema, and a script that pulls
price data. Phase 1 adds the **pure domain layer** on top of it — the
`domain/` half of ARCHITECTURE.md section 4, scoped to what section 8's M1
milestone actually asks for: "pure domain models, value objects (Money,
Weight), enums, MarketContext, AgentRecommendation. No database, no I/O."

## Why this milestone and not a bigger one

ARCHITECTURE.md section 4's full `domain/` folder tree also lists
`portfolio.py`, `position.py`, `order.py`, `aggregation/`, and `risk/`.
Those are deliberately **not** part of this phase, even though they live
under the same `domain/` directory long-term:

- `portfolio.py` / `position.py` / `order.py` and the risk gate's pure
  predicates are M3's job ("Portfolio, risk, execution") — section 8 is
  explicit that M3 builds the paper broker, position tracking, and "all
  eight risk rules" together, as one deliverable. Building the position/
  order shapes now, before there's a portfolio service that needs them,
  would mean guessing at a contract nothing consumes yet.
- `aggregation/` (equal-weight, confidence-weighted, performance-weighted)
  belongs to `AggregationService`, which is M9 ("Aggregation + evaluation
  loop"), well after the council exists. There's no `AgentRecommendation`
  list to aggregate yet — this phase produces the type, not the pipeline
  that consumes many of them.
- `ports/` (repository/LLM/market-data Protocols) shows up in the folder
  tree but isn't named in M1's exit criteria. It's the seam between
  `domain/` and `infrastructure/`, and defining it prematurely — before
  M2's point-in-time repository or M7's LLM provider abstraction exist to
  implement it — risks guessing the wrong shape. It arrives with whichever
  of those lands first.

So this phase is narrower than the full `domain/` folder, on purpose,
same as Phase 0 was narrower than the full `infrastructure/` folder.

## What's here

```
backend/src/invest_platform/domain/
├── enums.py                    Direction, RecommendationStatus, AgentFamily,
│                                RiskProfile, ExecutionMode, CycleStatus
├── value_objects.py             Money, Weight, Bps, Ticker
└── models/
    ├── instrument.py            (Phase 0, unchanged)
    ├── market_context.py        MarketContext, PriceBar, NewsSummary
    └── recommendation.py        AgentRecommendation
```

Plus `backend/tests/unit/domain/`, one test module per source file above,
and pytest wired in as `backend/pyproject.toml`'s `dev` extra
(`requirements-dev.txt` at the repo root installs it).

## Two design decisions worth flagging

**`Money` and `Weight` reject `float` at construction, not just in
documentation.** ARCHITECTURE.md section 3.3 calls the "money is Decimal,
never float" rule "not a trade-off," but a rule that only lives in a
comment gets violated the first time a `float` from some library sneaks
in three call sites away from where anyone's looking. `Money(10.5)` and
`Weight(0.05)` both raise `TypeError` immediately, with a message that
says what to use instead. This is more conservative than the doc strictly
requires (it only calls out *money*), but the same silent-precision-loss
argument applies to `Weight` and to `AgentRecommendation`'s
`conviction`/`confidence` fields, so the same guard applies there too.

**`MarketContext` enforces the look-ahead-bias rule at the object level,
not only at the repository level.** ARCHITECTURE.md section 1.4 assigns
this responsibility to a future point-in-time repository (M2) plus a lint
rule and an adversarial test suite. That's still the primary defense —
it's the only place that can filter a real query before rows ever reach
a `MarketContext`. But `MarketContext.__post_init__` *also* checks that no
`PriceBar.ts`, `NewsSummary.ingested_at`, or `fundamentals_reported_at` is
after `as_of`, and raises if one is. This is defense in depth: if the
future repository's filter ever has a bug, the object it hands to an
agent still refuses to exist. Given how emphatically ARCHITECTURE.md
treats this as "the single most important issue" alongside 1.1, a second,
independent check felt worth the ~15 lines it costs.

One asymmetry to note: `fundamentals` and `news` fields are typed and
validated even though nothing ingests them yet (Phase 0 only has
`price_bars`). This is the same "define the shape before the
infrastructure exists" approach `MarketContext` itself is an example of —
it means the `fundamentals` table and its repository (a natural next
step per `docs/PHASE0_NOTES.md`) plug into an already-correct shape
instead of requiring `MarketContext` to be redesigned.

## AgentRecommendation's two extra rules

Beyond what ARCHITECTURE.md's field list (section 6.2) specifies,
`AgentRecommendation.__post_init__` enforces two invariants that aren't
spelled out explicitly in the doc but follow directly from it:

1. **A `target_weight` magnitude above 0.10 raises.** Section 1.2's field
   spec says an agent's `target_weight` is "0.0 - 0.10 (fraction of NAV
   it would allocate)" — this is a single agent's own bet size, not a
   portfolio-level net exposure figure. `Weight` itself (the general-
   purpose value object) allows the much wider [-1, 1] range that a
   *portfolio's* net exposure needs; `AgentRecommendation` layers the
   narrower, context-specific cap on top.
2. **`direction=FLAT` with a nonzero `target_weight` raises.** A "flat"
   view that also asks for a position is self-contradictory; nothing in
   the doc says this explicitly, but nothing about the doc's model makes
   sense without it either.

## How this was verified

This sandbox has no PyPI access (the same restriction
`docs/PHASE0_NOTES.md` hit trying to install/run `yfinance`), so `pytest`
itself couldn't be installed here to actually run
`backend/tests/unit/domain/`. Instead, every scenario in that suite —
`Money`/`Weight`/`Bps`/`Ticker` construction and arithmetic, the float
rejections, the look-ahead guard on `MarketContext` (bar/news/fundamentals
before, at, and after `as_of`), and `AgentRecommendation`'s OK-vs-abstained
validation — was independently re-run as a standalone script against the
real domain code (`PYTHONPATH=backend/src python3 -c "..."`), using plain
`assert`-style checks rather than the `pytest` test runner, and all of
them passed. The `pytest` test files themselves are untouched by that
workaround; they're what you get when you run `pytest` locally, where
PyPI is presumably reachable. Confirmed separately with `grep` that
nothing under `domain/` imports from `infrastructure/`, `api/`, or
`services/` — only the standard library and sibling `domain/` modules.

## Natural next steps (not part of this chat's scope)

1. `domain/models/portfolio.py`, `position.py`, `order.py`, and
   `domain/risk/` (rules + gate) — together with `PortfolioService`,
   `RiskService`, and the paper broker, as M3 groups them.
2. The `fundamentals` table and its `as_of`-gated repository (M2,
   carried over from `docs/PHASE0_NOTES.md`) — this is what would let
   `MarketContext.fundamentals` actually get populated.
3. The first quant agent (`agents/quant/momentum.py`, M5) — doesn't need
   an LLM or the domain pieces above, just `price_bars` (which already
   exists) and `AgentRecommendation` (which now does too).
