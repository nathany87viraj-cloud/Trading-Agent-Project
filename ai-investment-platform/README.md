# AI Investment Platform — Phase 0 + Phase 1 + Phase 2

Phase 0, Phase 1 (M1, "domain core"), and Phase 2 (M3, "portfolio, risk,
execution") of the platform described in `ARCHITECTURE.md` (project
knowledge). Phase 0's scope was a Python environment, a project skeleton,
a SQLite schema for instruments and price bars, and a script that pulls 23
months of daily bars for 20 large-cap US stocks from Yahoo Finance. Phase 1
added the pure domain layer: enums, `Money`/`Weight`/`Bps`/`Ticker` value
objects, `MarketContext` (with a look-ahead-bias guard built in), and
`AgentRecommendation`. Phase 2 adds `Position`/`Order`/`Portfolio`, the
eight deterministic risk rules with veto power, and a paper broker that
simulates fills. Still nothing that talks to an LLM, a database, or a real
broker — that's all later phases; see `docs/PHASE2_NOTES.md` for exactly
where the line is drawn.

This README explains each step and *why*, since it's meant to be run by
someone new to this kind of project.

## 1. Set up the Python environment

**Why a virtual environment (venv) at all?** Every Python project on your
machine shares one system-wide collection of installed packages by
default. If project A needs `pandas==2.0` and project B needs
`pandas==1.5`, installing one breaks the other. A venv is a private,
throwaway copy of Python + its packages, scoped to just this folder — so
this project's dependencies never collide with anything else on your
machine, and you can delete the whole thing without touching your system
Python.

From the repo root (`ai-investment-platform/`):

```bash
# Check your Python version first — this needs 3.10 or newer.
python3 --version

# Create the venv (a new folder called .venv, gitignored)
python3 -m venv .venv

# Activate it — your prompt should now show (.venv)
source .venv/bin/activate      # macOS/Linux
# .venv\Scripts\activate       # Windows

# Install this project's dependencies
pip install -e './backend[ingest,dev]'
```

That last command does two things: it installs `backend/` itself as an
**editable package** (so `import invest_platform` works from anywhere), and
the `[ingest,dev]` extras pull in `yfinance` (talks to Yahoo Finance),
`pandas` (used by the adapter and the query examples), and `pytest`.

Note it is **not** `pip install -r requirements.txt`. That file holds only
what the *deployed* dashboard needs to serve — FastAPI and uvicorn, no
data-science stack and no editable install, both of which break a serverless
build. See *Dependencies: what installs where* in section 9.

You'll need to run `source .venv/bin/activate` again in any new terminal
tab before running these scripts.

## 2. The project skeleton

```
ai-investment-platform/
├── README.md
├── requirements.txt
├── requirements-dev.txt        adds pytest (backend's "dev" extra)
├── docs/
│   ├── PHASE0_NOTES.md          how Phase 0 maps to (and differs from) ARCHITECTURE.md
│   ├── PHASE1_NOTES.md          same, for Phase 1 (domain core)
│   └── PHASE2_NOTES.md          same, for Phase 2 (portfolio, risk, execution)
└── backend/
    ├── pyproject.toml           package metadata + dependencies
    ├── data/                    platform.db lands here (gitignored)
    ├── scripts/                 the 3 commands you actually run
    │   ├── init_db.py
    │   ├── ingest_prices.py
    │   └── query_examples.py
    ├── tests/
    │   ├── unit/{domain,services,utils}/  pytest suite (zero I/O, no fixtures)
    │   └── integration/db/                real SQLite (:memory:), for the SQL itself
    └── src/invest_platform/
        ├── config/              settings.py (where's the DB?), universe.py (which 20 stocks?)
        ├── utils/dates.py       months_before() — shared by ingest + the read queries
        ├── api/                 FastAPI app + the dashboard's static/index.html
        ├── domain/
        │   ├── enums.py         Direction, RecommendationStatus, OrderSide, RiskVerdict, ...
        │   ├── value_objects.py Money, Weight, Bps, Ticker
        │   ├── models/          Instrument, MarketContext, AgentRecommendation,
        │   │                    Position, Order, Fill, Portfolio
        │   └── risk/            rules.py (the 8 default limits), gate.py (RiskGate)
        ├── services/
        │   └── execution_service.py   the paper broker
        └── infrastructure/
            ├── db/              schema.sql, a connection helper, read queries
            └── market_data/     the yfinance adapter
```

This mirrors ARCHITECTURE.md section 4's `backend/src/platform/` layout —
`config/`, `domain/`, `infrastructure/` are real names from that doc, with
one renamed package (`platform` → `invest_platform`; see
`docs/PHASE0_NOTES.md` for why — short version: `platform` collides with a
Python standard library module and I hit that bug directly while building
this). Folders like `agents/`, `services/`, `api/` don't exist yet because
Phase 0 has nothing for them to do.

**Why split `domain/` from `infrastructure/`?** `domain/models/instrument.py`
describes *what an instrument is* with a plain Python `dataclass` — no
database, no network, nothing that can fail or need mocking. Everything
that touches the outside world (SQLite, Yahoo Finance) lives in
`infrastructure/`. This split is ARCHITECTURE.md's one non-negotiable
rule, and the payoff shows up later: you can unit-test business logic in
milliseconds with zero setup, and swapping SQLite for Postgres someday
only touches `infrastructure/`.

## 3. The database schema

`backend/src/invest_platform/infrastructure/db/schema.sql` — two tables:

**`instruments`** — one row per stock (symbol, exchange, sector, etc.).

**`price_bars`** — one row per (stock, day): open/high/low/close/volume.
Primary key is `(instrument_id, interval, ts)`, so a given stock can only
have one row per day per interval — re-ingesting the same day updates that
row instead of duplicating it.

This is a trimmed, SQLite-flavored version of the schema in
ARCHITECTURE.md section 7.1 (which targets PostgreSQL + TimescaleDB). The
schema.sql file has a comment block at the top walking through exactly
what changed and why — worth a read since it explains a genuine tradeoff:
SQLite has no fixed-point decimal type, so prices are stored as `REAL`
(floating point) for now. That's fine for looking at charts; it stops
being fine the moment real money math depends on it, which is exactly why
the production schema uses Postgres's exact `NUMERIC` type instead.

Create the database:

```bash
python backend/scripts/init_db.py
```

This reads `schema.sql` and runs it against a new file at
`backend/data/platform.db`. Safe to run more than once.

## 4. Pull the data

```bash
python backend/scripts/ingest_prices.py
```

What this does, for each of the 20 stocks in
`backend/src/invest_platform/config/universe.py`:

1. Looks up (or creates) its row in `instruments`.
2. Calls `yfinance` for 23 months of daily bars.
3. Writes those bars into `price_bars`.

It prints progress as it goes and takes maybe 30–60 seconds total (20
separate calls to Yahoo Finance). It's safe to re-run any time — same
logic as above, rows get updated in place rather than duplicated, so
re-running tomorrow will just add the new day.

**The 20 stocks:** AAPL, MSFT, GOOGL, AMZN, NVDA, META, TSLA, BRK-B, JPM,
V, JNJ, UNH, LLY, HD, PG, MA, XOM, AVGO, MRK, ORCL — a mix of large,
liquid US names across several sectors, matching ARCHITECTURE.md section
9's suggested Phase 0 universe.

## 5. Query it

```bash
python backend/scripts/query_examples.py
```

Prints a row count and date range per stock, then the last 5 daily bars
for AAPL pulled into a pandas DataFrame. This is the "done" bar from the
brief — if this runs and shows ~480 trading days per stock (23 months ≈
483 trading days), Phase 0 is complete.

You can also poke at the database directly:

```bash
sqlite3 backend/data/platform.db "SELECT symbol, COUNT(*) FROM price_bars p JOIN instruments i ON i.id = p.instrument_id GROUP BY symbol;"
```

or open it in any SQLite GUI (e.g. [DB Browser for SQLite](https://sqlitebrowser.org/)).

## 5b. Look at it — the local dashboard

```bash
uvicorn invest_platform.api.main:app --reload --port 8000
```

Then open **http://localhost:8000**.

The page is a read-only view of whatever is in `platform.db`: coverage tiles
(instruments, bar count, window start, latest settled session), a daily
close chart for one instrument with a snapping crosshair, its volume in a
panel underneath, and a ranked return-across-the-window bar chart for all 20
names. The window presets (1M / 3M / 6M / 1Y / 23M) rescope every chart and
both tables at once, so the numbers on screen always agree with each other.

A few deliberate choices worth knowing about:

- **Volume gets its own panel rather than a second y-axis on the price
  chart.** Price and volume have unrelated scales; overlaying them on twin
  axes invites you to read crossings that don't mean anything.
- **Every chart has a "Table view" underneath it.** The tooltips are a
  convenience, not the only way to reach a number — which also keeps the
  page usable for anyone not hovering a mouse over it.
- **The API filters by window rather than the database being trimmed.**
  `platform.db` still holds the older bars from earlier 2-year pulls;
  `ts >= ?` on the query side means the dashboard shows exactly the 23-month
  window without anything being deleted. Re-running `ingest_prices.py` is
  always additive.

The three endpoints behind it are plain JSON, so they're worth poking at
directly (and are the contract a real frontend would consume later):

```bash
curl -s "http://localhost:8000/api/coverage?months=23"
```

`/api/coverage`, `/api/symbols`, and `/api/bars/{symbol}` all accept
`?months=N`. FastAPI also serves its own docs at
http://localhost:8000/docs.

**Where this sits architecturally:** `docs/PHASE0_NOTES.md` names a Next.js
dashboard as the eventual frontend, and this isn't that — it's one
self-contained HTML file with hand-written SVG, served as a static asset.
The reason to start here is that the dashboard's whole job right now is
"prove the ingested data is real and look at it," which needs no build step
and no second process. `backend/src/invest_platform/api/main.py` stays a
thin translator: the SQL lives in
`infrastructure/db/queries.py`, so the same functions serve the page today
and a `CycleOrchestrator` later.

## A note on how this was tested

I don't have network access to Yahoo Finance or PyPI from where I built
this, so I couldn't run `ingest_prices.py` against the real API myself.
Instead I verified every other piece end-to-end — schema creation,
instrument upserts, bar upserts (including that re-running doesn't create
duplicates), and all the queries in `query_examples.py` — using
realistic fake data shaped exactly like what `yfinance` returns (same
columns, same tz-aware timestamp index). That covers everything except
"does the real Yahoo Finance API respond the way I assumed" — you'll find
out the first time you run `ingest_prices.py`. If a symbol fails or the
response shape has changed, the traceback will point at
`yfinance_adapter.py`, and that's the one file worth double-checking.

## 6. Phase 1 — the domain core

`backend/src/invest_platform/domain/` now has four pieces beyond
`models/instrument.py`, matching ARCHITECTURE.md section 4's target
layout and M1's exit criteria (section 8):

- **`enums.py`** — `Direction`, `RecommendationStatus`, `AgentFamily`,
  `RiskProfile`, `ExecutionMode`, `CycleStatus`. Pure vocabulary.
- **`value_objects.py`** — `Money`, `Weight`, `Bps`, `Ticker`. Each is
  immutable and self-validating; `Money` and `Weight` refuse to be built
  from a `float` (ARCHITECTURE.md 3.3's "not a trade-off" rule on money),
  and `Money` refuses to combine mismatched currencies.
- **`models/market_context.py`** — `MarketContext`, the point-in-time
  bundle every agent will read from in a later phase. Its `__post_init__`
  actively rejects any price bar, news item, or fundamentals figure whose
  knowledge time is after `as_of` — a runtime guard for ARCHITECTURE.md
  section 1.4's look-ahead-bias rule, not just a convention.
- **`models/recommendation.py`** — `AgentRecommendation`, the one shape
  every agent (quant or LLM) will produce. Enforces the "views, not
  orders" rule (section 1.2: `direction` + `target_weight`, never a raw
  action) and the "abstain, don't crash the cycle" rule (section 5.2: an
  `OK` recommendation must carry a complete view, anything else must
  carry none of it).

All four are zero-I/O, standard-library-only Python — no database, no
network, nothing to mock. Run the test suite:

```bash
pip install -r requirements-dev.txt
pytest backend/tests/unit/domain/ -v
```

`docs/PHASE1_NOTES.md` has the full rationale and a note on how this was
verified given this environment's own network restrictions.

## 7. Phase 2 — portfolio, risk, execution

Three more pieces, matching M3's exit criteria (ARCHITECTURE.md section 8):

- **`domain/models/position.py`, `order.py`, `portfolio.py`** —
  `Position` (signed quantity, average cost), `Order`/`Fill` (the
  unambiguous BUY/SELL/SELL_SHORT/BUY_TO_COVER vocabulary `Direction`
  deliberately can't express), and `Portfolio` (cash + positions, with
  NAV/exposure math that takes a price map rather than fetching one).
- **`domain/risk/rules.py` + `gate.py`** — the eight default risk rules
  from section 5.5's table (max single position, sector concentration,
  gross/net exposure, short book, liquidity, drawdown circuit breaker,
  turnover cap) and `RiskGate`, which evaluates the *resulting* book
  against all eight and clips or halts as needed. Deterministic, no LLM
  input path — see `docs/PHASE2_NOTES.md` for the two real ordering bugs
  this caught during testing and how they were fixed.
- **`services/execution_service.py`** — a paper broker:
  `execute_target_weights()` diffs a target book against the current one,
  resolves the sell-vs-short ambiguity, and models fills with slippage
  and commission. Returns a new `Portfolio`; nothing is persisted yet.

Run the full test suite (domain + services):

```bash
pip install -r requirements-dev.txt
pytest backend/tests/unit/ -v
```

`docs/PHASE2_NOTES.md` has the full rationale, including a worked example
proving NAV reconciles to the cent under both zero-cost and realistic
slippage/commission scenarios.

## 8. Phase 3 (in progress) — the 20-agent council

The council from ARCHITECTURE.md section 1.1: 20 agents, 10 arguing the long
case and 10 the short case, scored on how accurate they turn out to be.
Four pieces of it exist so far, and **none of them call an LLM yet** — that
part comes next and needs an `ANTHROPIC_API_KEY`.

### The point-in-time archive

```bash
python backend/scripts/ingest_fundamentals.py
```

Pulls P/E, D/E, ROE, dividend yield, payout, P/B, margins, revenue growth,
beta and market cap for all 20 names, plus recent news, into two new tables.

**Read the comment block above `fundamentals` in `schema.sql` before relying
on any of this.** The short version: yfinance's fundamentals and news are
*current snapshots with no history*. You cannot ask what AAPL's P/E was on a
past date. So:

- Every run **appends** a dated observation rather than overwriting
  (the opposite of `ingest_prices.py`, deliberately). Run it daily and you
  accumulate a genuine point-in-time archive.
- That archive is only honest **going forward from your first run**. It can
  never be backfilled. A debate scored against a date before that run would
  be scored on data that didn't exist yet — the look-ahead bias
  `MarketContext` already raises on.
- An as-of query must filter on `retrieved_at`, never on the fiscal period.
  `period_end` and `reported_at` are in the schema for a provider that
  supplies them (Sharadar, Polygon); they stay NULL for yfinance.

### The roster — `config/roster.py`

The deliberate parallel to `universe.py`: that file says which 20 stocks,
this one says which 20 agents. Each mandate declares the `Signal`s it may
argue from, and **no two agents on the same side may share a signal set** —
enforced at import, not just intended. Ten identical bulls reading the same
P/E don't decorrelate; they fail together, and unanimous agreement then looks
like strong evidence when it's one opinion counted twenty times. Bull/bear
mirror pairs *do* share signals on purpose — that's the two sides reading the
same number and genuinely disagreeing about it.

### Two rounds, because "independent" and "debating" conflict

Taken literally those two requirements contradict each other — a debate needs
to see the opposing case. `DebateRound` splits them: `OPENING` is written in
total isolation (enforced — an opening that names peers it responded to is
rejected at construction), and `REBUTTAL` is the only round that sees the
other side.

### Scoring — `domain/scoring/`

Two separate scores, never blended, because only one is available immediately:

**Grounding** (`grounding.py`) — did the agent's numbers match the archive?
Available the instant an argument exists. Agents emit structured `Claim`s
rather than prose, so a fabricated figure is a measured quantity instead of
something a reader might happen to notice. Three anti-flattery properties:
unverifiable claims move the score in neither direction (an agent whose
claims can't all be checked gets `score=None`, not a perfect one); tolerance
is *relative*, so "about 41x" for 40.9431 passes; sign errors and
percent-vs-fraction unit bugs fail regardless of tolerance.

**Predictive** (`predictive.py`) — was the call right, at the confidence
claimed? Uses a Brier score, not a hit rate, because a hit rate treats
conviction 0.51 and 0.99 as the same call — so the cheapest way to top the
leaderboard would be to claim maximum conviction on everything, which is
exactly what the aggregator sizes positions by. Brier is a *proper* scoring
rule: overstating conviction loses more when wrong than it gains when right,
so honesty is the optimal strategy. Reported as `skill = 1 − 4·brier`, where
**0.0 means "no better than a coin flip"** and negative means worse than
having said nothing.

`PENDING` is a real state: a 30-day call has no predictive score for 30 days,
and moves inside a ±0.5% band score for neither side rather than handing
every bull a win on noise.

### The 14 deterministic agents

The council is deliberately **hybrid**: 14 of the 20 mandates reduce to a
computation over data already in the archive, and only 6 need a language model
(the four that must read news prose, and the two adversarial ones that must read
and attack the opposing case). `agents/deterministic.py` implements the 14;
`build_all()` asserts the two halves exactly partition the roster, so a mandate
assigned to neither — or both — fails loudly rather than silently producing a
19-agent council.

This is not a cost compromise. **Deterministic agents cannot hallucinate**: their
claims are the archive's own numbers, so grounding is 1.0 by construction. That
makes them a *control group* — their predictive scores measure whether the lens
works with zero model noise mixed in. If the 6 LLM agents can't beat them, the
LLM is contributing nothing, which is the most useful thing this council could
report. They also need no API key, so 14 of the 20 members run today.

Verified across the whole universe — 20 stocks × 14 agents:

```
views formed: 268   abstentions: 12
claims checked: 492  verified=492  contradicted=0  unverifiable=0
grounding score: 1.0
```

**Three outcomes, not two.** This is the honesty rule of `agents/base.py`:

| Situation | Outcome |
|---|---|
| Required input missing | `ABSTAINED` — no view, nothing to score |
| Data present, no case | `OK` + `FLAT` — a real view: "not here" |
| Data present, case | `OK` + `LONG`/`SHORT` |

Collapsing the first two corrupts the leaderboard in opposite directions: scoring
a missing-data abstention as FLAT credits caution the agent never exercised, and
scoring a genuine "too expensive to be long" as an abstention discards a value
agent's most common correct call.

All 12 abstentions above are real data absences, and they arrive in **mirror
pairs** — when a signal is missing, the bull and the bear that share it stand
aside together. AMZN/TSLA/BRK-B pay no dividend (income + dividend-trap abstain);
yfinance reports no D/E for JPM, a bank (balance-sheet + leverage abstain); PG
and XOM are the sole members of their sectors, so there are no peers to measure
relative strength against (both sector agents abstain).

**Units are the sharp edge here.** yfinance stores `roe` as a ratio (1.41 = 141%)
and `dividend_yield` as a percent (0.32 = 0.32%) — adjacent metrics on opposite
scales. Every threshold in `deterministic.py` names its unit for that reason, and
the grounding scorer flags factor-of-100 mismatches as suspected unit errors
because this class of bug is otherwise invisible.

**Combining signals: `gated_blend`, not an average.** Each mandate has one signal
that decides whether its thesis exists and others that only qualify it. Averaging
them is subtly catastrophic: AAPL at 40.9x earnings scores 0 on cheapness, its
141% ROE clamps to 1, and the average — 0.5 — put the *value* agent into a
5%-of-NAV long on the most expensive name in the universe. The income agent did
the same on a 0.32% dividend yield because the payout ratio was safe. The primary
signal now gates the result, so a vetoed thesis stays vetoed however good the
qualifiers look. `test_strong_qualifier_cannot_manufacture_a_thesis` pins it.

### Seeing it — the council on the dashboard

Two cards on http://localhost:8000, backed by `GET /api/council/{symbol}` and
`GET /api/council`:

- **Council — {SYMBOL}** — all 14 agents as rows, each with a conviction bar
  (long right, short left, a tick at zero for "no position"), the position size
  it would propose, and an expandable panel showing its rationale, conviction /
  confidence / horizon / grounding, and every claim with the archived value
  behind it. Abstentions stay as visible rows — an omitted agent is invisible,
  and invisible is indistinguishable from neutral.
- **Net council stance across the universe** — one diverging bar per
  instrument, summed long weight minus summed short weight. Click any bar to
  load that name's full council above. On demand, since it runs 20 councils
  (~500ms).

The card states **"14 of 20 mandates reporting"** rather than presenting the
council as complete, and the caveat under it says the missing 6 are *absent from
the view, not neutral in it*.

**A calibration finding, visible immediately.** The roster is balanced 7 bull /
7 bear, yet across the universe long views outnumber short 2.3:1 and long weight
outnumbers short weight 2.6:1 — 17 of 20 names read net long. That is structural,
not a market call: the bear ramps are simply wider than their bull mirrors, so a
bear needs a more extreme reading to earn the same conviction.

| Metric | Bull ramp | Bear ramp | |
|---|---|---|---|
| P/E | 30 → 10 (span 20) | 28 → 70 (span 42) | bear 2.1× wider |
| D/E | 60 → 5 (span 55) | 90 → 250 (span 160) | bear 2.9× wider |
| ROE | 0.05 → 0.30 (span 0.25) | 0.18 → 0.02 (span 0.16) | bull wider |
| Trend | 0 → 12 | −1 → −15 | roughly even |

These thresholds are judgement calls, and the honest way to settle them is the
predictive leaderboard rather than tuning until the split looks balanced —
forcing a 50/50 distribution would be fitting the thresholds to a pleasing
output, which is its own error.

**One thing the dashboard caught that tests didn't.** Claim interpretations
originally asserted each agent's thesis as fact, so the valuation bear rendered
*"return on equity of only 48.7% to justify it"* for GOOGL — where 48.7% is
excellent and the "only" was pure editorial. A `Claim` is the part of an argument
meant to be checkable, and while the grounding scorer verifies its `value`,
nothing verifies the prose beside it. All nine such strings are now purely
factual; directional argument lives in the thesis and the verdict, which are
plainly the agent's opinion. A visible side effect: mirror pairs now render the
same fact with opposite verdicts (`+9.0pp versus its sector` → LONG for sector
leadership, FLAT for sector headwind).

```bash
pytest backend/tests/ -q      # 235 tests
```

## 9. Deploying the dashboard to Vercel

The dashboard runs on Vercel as a single Python serverless function. Everything
needed is committed: `api/index.py` (entrypoint), `vercel.json` (routing +
env), and a read-only database snapshot.

### The one constraint that shapes everything

**Vercel's filesystem is read-only, and functions are ephemeral.** So the
deployed dashboard reads a *snapshot* of the database baked into the
deployment. It cannot ingest, and it cannot write. Two consequences:

- **Code changes deploy automatically** — push to `main`, Vercel rebuilds.
- **Data changes do not.** New price bars appear on the deployed site only when
  you publish a new snapshot.

This is a fit question, not a bug. Vercel is built for stateless request
handling; a SQLite file that ingestion appends to daily is state. The read path
happens to be pure, which is the only reason this works at all.

### Publishing a data refresh

```bash
python backend/scripts/ingest_prices.py          # optional: fetch new bars
python backend/scripts/ingest_fundamentals.py    # optional: fetch fundamentals + news
python backend/scripts/snapshot_for_deploy.py    # build the snapshot
git add backend/data/snapshot/platform.db && git commit -m "Refresh data" && git push
```

`snapshot_for_deploy.py` is a separate command on purpose. The working database
stays untracked and changes constantly; the snapshot is the thing that becomes
**public when pushed**, so publishing is an explicit act rather than a side
effect of ingesting. The script uses `VACUUM INTO` rather than copying the file,
because the live database runs in WAL mode and a plain copy can silently ship
without its newest rows — then verifies row counts in the copy before declaring
success.

### Dependencies: what installs where

`requirements.txt` lists **plain PyPI packages only** — no `-e ./backend`. An
editable local install breaks on Vercel: its installer resolves the relative
path against the repo root *and* applies the configured Root Directory, giving
a doubled path (`.../ai-investment-platform/ai-investment-platform/backend`)
and a hard build failure. The install isn't needed anyway — `api/index.py` puts
`backend/src` on `sys.path` directly.

`backend/pyproject.toml` also moved `yfinance` and `pandas` into an `[ingest]`
extra. Nothing in `api/`, `agents/`, `services/`, or `domain/` imports them, and
they add ~100MB to a bundle with a size limit.

So for **local development**, install the package explicitly rather than relying
on `requirements.txt`:

```bash
pip install -e './backend[ingest,dev]'    # package + yfinance/pandas + pytest
```

### Verifying against a genuinely clean environment

`requirements.txt` + `PYTHONPATH` is easy to "verify" from a venv that already
has the package installed — which proves nothing about the deploy. To reproduce
what Vercel actually does:

```bash
python3 -m venv /tmp/clean && /tmp/clean/bin/pip install -r requirements.txt
chmod -R a-w backend/data/snapshot
INVEST_DATA_DIR=data/snapshot INVEST_DB_READONLY=1 PYTHONPATH=. \
  /tmp/clean/bin/uvicorn api.index:app --port 8012
chmod -R u+w backend/data/snapshot   # afterwards, or the next snapshot fails
```

No editable install, no package on the path except via `api/index.py`, and a
read-only data directory.

### Read-only database handling

`settings.database_is_readonly()` auto-detects an unwritable data directory, and
`get_connection()` then opens with `mode=ro` and skips the WAL pragma. Both
matter on a serverless mount: WAL needs to write a `-shm` sidecar, and — the
dangerous one — `sqlite3.connect()` on a missing path *creates an empty
database*, so a mis-pointed `INVEST_DATA_DIR` would render a dashboard full of
zeros with no error anywhere. `mode=ro` raises instead.

### First-time setup

1. Vercel → **Add New Project** → import the GitHub repo.
2. Set **Root Directory** to `ai-investment-platform` (the repo root is one
   level above it).
3. Leave the build settings alone — `vercel.json` supplies the rest.
4. Deploy.

`vercel.json` sets `INVEST_DATA_DIR=data/snapshot` and `INVEST_DB_READONLY=1`,
and `includeFiles` bundles `backend/src` and the snapshot into the function.

### Verifying a deploy locally first

This reproduces the deployed environment exactly — read-only filesystem,
snapshot database, `api/index.py` entrypoint, no package install:

```bash
chmod -R a-w backend/data/snapshot
INVEST_DATA_DIR=data/snapshot INVEST_DB_READONLY=1 PYTHONPATH=. \
  .venv/bin/uvicorn api.index:app --port 8011
```

Remember `chmod -R u+w backend/data/snapshot` afterwards, or the next snapshot
will fail.

## What's next

Not in this chat's scope, but the natural follow-ups per
`docs/PHASE2_NOTES.md`: `CycleOrchestrator` (M4) — the state machine that
would actually call `RiskGate.evaluate()` then `execute_target_weights()`
in sequence — the first quant agent (`agents/quant/momentum.py`, M5,
which can now produce a real `AgentRecommendation` for the risk gate and
broker to act on), the point-in-time-gated `fundamentals` table
(carried over since `docs/PHASE0_NOTES.md`), and persisting
`Portfolio`/`Order`/`Fill` to the database instead of operating in memory.
