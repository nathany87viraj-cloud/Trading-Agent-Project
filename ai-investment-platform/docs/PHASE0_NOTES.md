# Phase 0 vs. full ARCHITECTURE.md

This folder currently holds only what Phase 0 needs. The full design in
`ARCHITECTURE.md` (kept in project knowledge) describes a much bigger
system — FastAPI, Postgres + TimescaleDB + pgvector, Redis, a 20-agent
council, a Next.js dashboard. None of that exists yet, deliberately.

## One deviation from ARCHITECTURE.md: package name

The doc's folder tree uses `backend/src/platform/`. I built it, then hit a
real bug: Python's standard library already has a module called `platform`
(`platform.python_implementation()`, `platform.system()`, etc., used
internally by pandas and plenty of other libraries). A package named
`platform` collides with it — depending on import order, you either can't
import your own `platform.config` submodules, or you silently shadow the
real stdlib module for every other library in the process, which breaks in
confusing ways far from where the actual mistake is. I verified both
failure modes directly while testing this.

So this project uses `backend/src/invest_platform/` instead — same folder
structure, same rule, just a name that doesn't fight the standard library.
Worth carrying that rename forward into later phases rather than reverting.

## What's here

```
backend/src/invest_platform/
├── config/           settings + the Phase 0 universe list
├── domain/models/    pure Instrument model (no I/O — see instrument.py)
└── infrastructure/
    ├── db/            SQLite schema + connection helper
    └── market_data/   yfinance adapter
```

This mirrors the target folder layout in ARCHITECTURE.md section 4 exactly
for the pieces it covers — `config/`, `domain/`, `infrastructure/` are the
real names and the real "one rule" (domain never imports infrastructure)
already applies. `agents/`, `services/`, `api/`, `workers/`, and the
`frontend/` directory don't exist yet because Phase 0 has nothing for them
to do — there's no council, no orchestrator, no API to serve. Adding them
later is additive, not a rewrite.

## What's deliberately simplified

- **SQLite instead of Postgres.** No server to install; the whole database
  is one file (`backend/data/platform.db`). See the comment block at the
  top of `schema.sql` for the exact type mapping and what changes when
  this becomes Postgres.
- **Two tables instead of the full section 7 schema.** Just `instruments`
  and `price_bars`. No `fundamentals`, `agents`, `decision_cycles`, etc. —
  those show up when there's an agent or a portfolio that needs them.
- **No point-in-time (`as_of`) gating yet.** ARCHITECTURE.md section 1.4
  treats this as the single most important schema-level decision in the
  whole project, and that's still true — but it matters for data that gets
  *restated* (fundamentals, corrected news), not for daily price bars,
  which don't change after the fact. It has to exist before a
  `fundamentals` table shows up. Don't skip it then.
- **No pydantic-settings, no SQLAlchemy, no Alembic.** All three are the
  right tool once there's a real config surface and schema migrations to
  manage. At two tables and one setting, they'd be pure overhead.

## Natural next steps (not part of this chat's scope)

1. A `fundamentals` table with `period_end` / `reported_at` and the
   `as_of`-gated repository from section 1.4 — this is what makes a
   backtest honest.
2. Swap SQLite for Postgres + TimescaleDB once there's a reason to (more
   data, concurrent writers, or you're ready to stand up docker-compose).
3. The first quant agent (`agents/quant/momentum.py`) — doesn't need an
   LLM, just needs `price_bars` to exist, which it now does.
