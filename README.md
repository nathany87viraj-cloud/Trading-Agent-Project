# AI Investment Platform

A research system that runs committees of transparent, independently-scored agents
over US equities — and measures honestly whether they have any edge.

**They don't.** That is the finding, and the apparatus that produced it is the point
of the project.

| | agents | accuracy | baseline | result |
|---|---|---|---|---|
| **Daily council** (30–180 day horizons, 1976–2026) | 14 | 55.4% | 63.1% buy-and-hold | **−7.7 pts** |
| **Intraday council** (2pm calls, 2024–2026) | 8 | 38.1% | 41.2% breakeven · 44.3% always-long | **−6.2 pts** |

Measured across 4,681 and 890 resolved calls respectively, against the correct
baselines, with look-ahead guards and pessimistic fill assumptions. Details in
[`docs/FINDINGS.md`](ai-investment-platform/docs/FINDINGS.md).

---

## Why a negative result is the deliverable

It is easy to build a backtest that returns 400%. It is hard to build one you can
defend. This project is the second thing.

Most of the engineering here exists to stop the system fooling itself:

**Point-in-time correctness.** `MarketContext` raises — not warns — if a feature
postdates its knowledge timestamp. Fundamentals are queried on `retrieved_at`, when
the value was *observed*, never on `period_end`, which would let a figure be used
weeks before it was published.

**The baseline is always printed beside the claim.** 55.4% reads as skill until you
see that the market rose in 63.1% of the same windows. Most performance reports omit
that comparison; the dashboard prints it in red on the front page.

**Proper scoring.** Brier score against stated confidence — a *proper* scoring rule,
so an agent cannot improve its score by overstating certainty. Accuracy and stated
confidence are reported together, because being 55% right while sounding 90% sure is
a different and worse problem than being 55% right and saying so.

**Thresholds are measured, not chosen.** Both rosters' first attempts put 36–47% of
readings at maximum conviction — an agent that certain that often is expressing a
units mistake, not confidence. Endpoints are now derived from observed percentiles.

**Pessimistic by construction.** A 5-minute bar records a high and a low, not their
order, so a bar spanning both target and stop resolves as the *stop*. Assuming the
favourable side is the single easiest way to make a backtest lie.

## What the measurements actually showed

- **Conviction does not predict accuracy.** `bull-momentum` is right 61.6% of the
  time at low conviction and 59.8% at high, across 38,000 calls. Aggregation
  therefore weights by *agreement*, not conviction — weighting by a number with no
  demonstrated predictive content adds variance and nothing else.
- **No intraday agent beats its breakeven.** The best two clear it by 0.5 and 0.3
  points on ~320 observations each, well inside noise — and with eight agents tested
  at once, roughly one clearing by chance is the expected outcome.
- **Every bear underperforms.** Across both rosters. Twenty mega-caps in a rising
  sample punish anything betting against them — a property of the universe, not
  evidence that shorting cannot work.

## Architecture

```
backend/src/invest_platform/
  domain/          pure, zero I/O — value objects, scoring, risk rules, exit levels
  agents/          14 daily + 8 intraday deterministic agents, and their features
  services/        orchestration: council, backtest, execution, resolution
  infrastructure/  SQLite, two market-data adapters
  api/             FastAPI + a dependency-free dashboard
```

Some decisions worth noting:

- **Decimal money math throughout.** Floats are rejected at the type boundary.
- **Paper trading only, structurally.** `ExecutionMode.LIVE` raises
  `NotImplementedError`. The risk gate runs strictly after aggregation and strictly
  before execution and cannot be bypassed.
- **Mirror-pair rosters.** Each bull has a bear reading the same signals and asking
  the opposite question, so either conclusion stays reachable. No two agents on the
  same side may share a signal set — enforced at import, not merely intended.
- **Two data providers, by job.** Yahoo for 50 years of daily bars; Massive (formerly
  Polygon) for 1.4M intraday bars. Same `Bar` shape, so nothing above the adapters
  knows which produced a row.
- **An append-only archive, built forward.** Fundamentals cannot be re-fetched — a
  provider only reports *now*, so a value not recorded on the day is gone. A GitHub
  Action appends one every weekday and commits it as JSONL, which git stores as a
  small text delta and anyone can read without this codebase. 86 observation days
  and counting, none of which could have been bought after the fact.

523 tests. The ones worth reading are the look-ahead guards, the session-boundary
handling (09:30 New York is 13:30 UTC in summer and 14:30 in winter), and the
immutability triggers on the submissions ledger.

## Running it

```bash
cd ai-investment-platform
python -m venv .venv && .venv/bin/pip install -e "./backend[dev,ingest]"
.venv/bin/python backend/scripts/init_db.py
.venv/bin/python backend/scripts/ingest_prices.py --months 24
.venv/bin/uvicorn invest_platform.api.main:app --port 8000
```

Intraday data needs a free [Massive](https://massive.com) key in `.env` as
`MASSIVE_API_KEY`, then `backend/scripts/ingest_intraday.py --days 730`.

Reproduce the headline numbers:

```bash
.venv/bin/python backend/scripts/compute_track_record.py   # daily council vs baseline
.venv/bin/python backend/scripts/backtest_intraday.py      # intraday vs breakeven
.venv/bin/python backend/scripts/diagnose_intraday.py      # per-agent hit rates
```

Full setup notes: [`ai-investment-platform/README.md`](ai-investment-platform/README.md).

## Limitations

Stated here rather than discovered later:

- **The universe is survivorship-selected.** Twenty companies that are large *today*,
  evaluated back to 1976. This inflates every absolute number. It does not invalidate
  the council-vs-baseline comparison, which is measured over identical windows — but
  the absolute hit rates should not be quoted alone.
- **Ten of fourteen daily agents are not yet backtested.** They read fundamentals,
  and no provider exposes history for them — so the archive only grows forward from
  first ingest. A scheduled job has appended an observation every weekday since July
  2026, now **86 observation days and 21,120 rows**, which is becoming enough to test
  the shorter-horizon ones. The headline table predates that, so their claims are
  still *unmeasured* rather than measured and found wanting.
- **Overlapping windows.** Predictions every 5 sessions with 30–180 day horizons
  share most of their outcome period, so the nominal sample overstates the
  independent one by roughly 10×. A block bootstrap is the obvious next step.
- **No transaction costs in the hit rates.** The execution layer models 5bps slippage
  and 1bps commission; the accuracy figures are cost-free by construction.
- **Six LLM agents are specified but unbuilt.** They read news, which needs an API key
  and an archive deeper than three days.

## Status

Research tooling. Not investment advice, not connected to a broker, and by its own
measurement worse than an index fund.
