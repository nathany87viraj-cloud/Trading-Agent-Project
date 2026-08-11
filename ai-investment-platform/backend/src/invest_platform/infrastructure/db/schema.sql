-- Phase 0 schema: instruments + price_bars only.
--
-- This is a deliberately shrunk version of ARCHITECTURE.md section 7.1,
-- adapted from PostgreSQL + TimescaleDB down to plain SQLite so this can
-- be developed and tested with zero infrastructure -- no server to install,
-- no docker-compose. Column names and meaning match the target Postgres
-- schema exactly; only the types are simplified. Specifically:
--
--   UUID            -> TEXT
--       SQLite has no UUID type. We generate a UUID4 string in Python
--       (see scripts/ingest_prices.py) and store it as text. Production
--       uses UUIDv7 (ARCHITECTURE.md 7.6) for index-friendliness at scale;
--       that distinction doesn't matter at 20 rows.
--
--   TIMESTAMPTZ     -> TEXT
--       SQLite has no native timestamp type. We store ISO-8601 strings in
--       UTC, e.g. "2026-07-28T00:00:00+00:00". This still sorts correctly
--       with a plain text ORDER BY, because ISO-8601 is designed to be
--       lexicographically ordered.
--
--   NUMERIC(20,8)   -> REAL
--       This is the one simplification worth pausing on. Postgres NUMERIC
--       is exact fixed-point arithmetic. ARCHITECTURE.md is explicit that
--       money should NEVER be a float, because float arithmetic silently
--       loses cents. SQLite has no real fixed-point type, so Phase 0 uses
--       REAL (float) for prices as a prototyping shortcut -- fine for
--       "pull bars and look at them," not fine the moment real P&L math
--       depends on it. That's exactly why the full system moves to
--       Postgres NUMERIC once it starts tracking a portfolio.
--
--   hypertable      -> (nothing)
--       TimescaleDB's hypertable is a Postgres extension for fast
--       time-range queries on huge tables. At 20 stocks x 23 months x daily
--       bars (~10,000 rows), a plain SQLite table with an index answers
--       any query instantly. We add that index below and move on.
--
-- Nothing here enforces point-in-time correctness (ARCHITECTURE.md 1.4) --
-- that machinery (a bitemporal `fundamentals` table, an `as_of`-gated
-- repository) isn't needed until a later phase ingests fundamentals or
-- news, where restatements and reporting lag actually matter. Daily price
-- bars don't get restated, so it's out of scope here on purpose, not by
-- oversight.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS instruments (
    id              TEXT PRIMARY KEY,
    symbol          TEXT NOT NULL,
    exchange        TEXT NOT NULL,
    instrument_type TEXT NOT NULL DEFAULT 'EQUITY',
    currency        TEXT NOT NULL DEFAULT 'USD',
    sector          TEXT,
    industry        TEXT,
    is_active       INTEGER NOT NULL DEFAULT 1,   -- 0/1 stand-in for BOOLEAN
    listed_at       TEXT,                          -- ISO-8601 date
    delisted_at     TEXT,                          -- ISO-8601 date; NULL = still listed
    metadata        TEXT NOT NULL DEFAULT '{}',    -- JSON, stored as text
    UNIQUE (symbol, exchange)
);

-- delisted_at is here from day one even though every Phase 0 instrument is
-- currently listed. ARCHITECTURE.md 7.1 flags why: a universe built from
-- "whatever is listed today" silently drops every company that went
-- bankrupt or got acquired, which inflates backtest returns (survivorship
-- bias). Cheap to add the column now; expensive to retrofit once years of
-- rows exist without it.

CREATE TABLE IF NOT EXISTS price_bars (
    instrument_id  TEXT NOT NULL REFERENCES instruments(id),
    ts             TEXT NOT NULL,                  -- ISO-8601 UTC timestamp (bar date)
    interval       TEXT NOT NULL DEFAULT '1d',      -- only '1d' is populated in Phase 0
    open           REAL NOT NULL,
    high           REAL NOT NULL,
    low            REAL NOT NULL,
    close          REAL NOT NULL,
    adj_close      REAL,
    volume         INTEGER,
    source         TEXT NOT NULL,                  -- 'yfinance'
    ingested_at    TEXT NOT NULL,                  -- when WE pulled it, not when the bar happened
    PRIMARY KEY (instrument_id, interval, ts)
);

-- Speeds up "give me everything for this instrument in this date range,"
-- which is what every query in scripts/query_examples.py does.
CREATE INDEX IF NOT EXISTS idx_price_bars_instrument_ts
    ON price_bars (instrument_id, ts);


-- ────────────────────────────────────────────────────────────────────────
-- Fundamentals and news: the point-in-time tables.
--
-- The header comment above says point-in-time machinery was "out of scope
-- here on purpose, not by oversight" because price bars don't get restated.
-- Fundamentals and news are the exact case it was deferring, so the
-- discipline arrives with them.
--
-- THREE different timestamps matter, and conflating any two of them is how
-- a backtest quietly starts cheating:
--
--   period_end   the fiscal period the figure describes (Q2 FY26)
--   reported_at  when the company published it -- the EARLIEST moment a
--                trader could have acted on it
--   retrieved_at when WE fetched it and could first have used it
--
-- yfinance's `.info` endpoint returns a CURRENT SNAPSHOT with no history:
-- there is no way to ask what AAPL's trailing P/E was on 2025-03-14, and
-- the payload carries neither period_end nor reported_at. That is a hard
-- limitation of the source, not something a schema can fix, and it has one
-- unavoidable consequence:
--
--   *** An as-of query MUST filter on retrieved_at, never on period_end. ***
--
-- Filtering on period_end would let today's P/E answer a question dated
-- last year -- textbook look-ahead bias, and precisely what
-- MarketContext.__post_init__ raises on. So period_end and reported_at are
-- declared here (a provider that supplies them, e.g. Sharadar or Polygon,
-- should populate them) but remain NULL for yfinance rows, and the
-- as-of-gated read path ignores them. The practical upshot: every ingest
-- run appends a new dated observation, so the archive becomes genuinely
-- backtestable going FORWARD from the first run -- but it can never be
-- backfilled from this source. Debates scored against history before that
-- first run would be scored on data that did not exist yet.

-- A tall (metric-per-row) table rather than one column per ratio. Metrics
-- get added, renamed, and dropped as coverage changes, and a wide table
-- would need a migration each time; more importantly a wide row implies
-- every metric was observed together, which isn't true -- yfinance omits
-- fields per-symbol, and a NULL column can't distinguish "not reported"
-- from "we didn't ask".
CREATE TABLE IF NOT EXISTS fundamentals (
    instrument_id  TEXT NOT NULL REFERENCES instruments(id),
    metric         TEXT NOT NULL,   -- 'trailing_pe', 'debt_to_equity', 'roe', ...
    value          REAL,            -- NULL = the provider had no value for it
    unit           TEXT,            -- 'ratio' | 'pct' | 'usd' | 'x'
    period_end     TEXT,            -- ISO date; NULL from yfinance (see above)
    reported_at    TEXT,            -- ISO-8601 UTC; NULL from yfinance (see above)
    retrieved_at   TEXT NOT NULL,   -- ISO-8601 UTC; the only safe as-of key
    source         TEXT NOT NULL,   -- 'yfinance'
    -- retrieved_at is part of the key so re-running ingestion APPENDS a new
    -- observation instead of overwriting the last one. That is the opposite
    -- of price_bars' upsert-in-place, and deliberately so: a bar for a past
    -- day is a fact that doesn't change, whereas a fundamentals snapshot is
    -- only "what the provider said at that moment". Overwriting would
    -- destroy exactly the history that makes an honest backtest possible.
    PRIMARY KEY (instrument_id, metric, retrieved_at)
);

-- The as-of lookup: "latest observation per metric, as known at date D."
CREATE INDEX IF NOT EXISTS idx_fundamentals_asof
    ON fundamentals (instrument_id, metric, retrieved_at DESC);

CREATE TABLE IF NOT EXISTS news_items (
    id             TEXT PRIMARY KEY,   -- provider's own id, so re-ingest dedupes
    instrument_id  TEXT NOT NULL REFERENCES instruments(id),
    published_at   TEXT NOT NULL,      -- ISO-8601 UTC; the as-of key for news
    title          TEXT NOT NULL,
    publisher      TEXT,
    url            TEXT,
    summary        TEXT,
    content_type   TEXT,               -- 'STORY' | 'VIDEO' | ...
    retrieved_at   TEXT NOT NULL,
    source         TEXT NOT NULL
);

-- News has a real publication timestamp, so unlike fundamentals it can be
-- gated on published_at -- that IS the moment the information became
-- public. retrieved_at still matters as a floor: an item published before
-- we started collecting was never in our archive at that time, so a
-- backtest gated only on published_at would imply coverage we never had.
CREATE INDEX IF NOT EXISTS idx_news_instrument_published
    ON news_items (instrument_id, published_at DESC);


-- ────────────────────────────────────────────────────────────────────────
-- Agent predictions and their resolution.
--
-- Until this table existed the council was entirely ephemeral: every
-- dashboard request recomputed it and threw the result away, which meant the
-- predictive scorer in domain/scoring/predictive.py could never run. You
-- cannot resolve a prediction you did not record.
--
-- ONE table with nullable resolution columns, rather than a predictions table
-- plus a scores table. A prediction and its resolution are the same fact at
-- two points in time, and the split would need a join on every read to answer
-- the only question anyone asks ("how did this agent do?"). The NULLs are
-- meaningful rather than missing data: they are precisely the ScoreStatus
-- PENDING state -- a call whose horizon has not elapsed.
--
-- Serves both paths:
--   backtest  -- the future is already in price_bars, so a run writes the
--                prediction and its resolution in one pass
--   live      -- a cycle writes the prediction; a later job fills in the
--                resolution once enough sessions have passed
CREATE TABLE IF NOT EXISTS agent_predictions (
    id                TEXT PRIMARY KEY,
    -- Groups the rows written by one backtest or one live cycle, so a run can
    -- be compared, superseded, or deleted as a unit.
    run_id            TEXT NOT NULL,
    run_kind          TEXT NOT NULL,          -- 'BACKTEST' | 'LIVE'
    agent_key         TEXT NOT NULL,
    instrument_id     TEXT NOT NULL REFERENCES instruments(id),
    -- The knowledge time the agent was given. Everything it saw was gated on
    -- this; everything after it is the outcome, never an input.
    as_of             TEXT NOT NULL,

    -- The view, mirroring AgentRecommendation.
    status            TEXT NOT NULL,          -- OK | ABSTAINED | FAILED | TIMEOUT
    direction         TEXT,                   -- LONG | SHORT | FLAT
    conviction        REAL,
    confidence        REAL,
    horizon_days      INTEGER,
    target_weight_pct REAL,

    -- Resolution. NULL means the horizon has not elapsed yet.
    resolved_at        TEXT,
    forward_return_pct REAL,
    sessions_elapsed   INTEGER,
    directional_hit    INTEGER,                -- 0/1 stand-in for BOOLEAN
    brier              REAL,
    score_status       TEXT,                   -- AVAILABLE | PENDING | NOT_APPLICABLE

    -- One prediction per agent per instrument per moment, per run. Re-running
    -- a backtest with the same run_id overwrites rather than double-counting,
    -- which would otherwise silently inflate every sample size below.
    UNIQUE (run_id, agent_key, instrument_id, as_of)
);

-- The leaderboard query: every resolved call for one agent.
CREATE INDEX IF NOT EXISTS idx_predictions_agent
    ON agent_predictions (agent_key, score_status);

-- The resolver's query: find predictions whose horizon may now have elapsed.
CREATE INDEX IF NOT EXISTS idx_predictions_pending
    ON agent_predictions (score_status, as_of);


-- ────────────────────────────────────────────────────────────────────────
-- Decision cycles: what the council decided, what risk allowed, what filled.
--
-- Without these the orchestrator has no memory: every run starts from an empty
-- book, so two of the risk gate's rules are silently inert. The turnover cap
-- compares against the previous book (there isn't one, so every cycle looks
-- like a 100% rebalance) and the drawdown circuit breaker compares NAV against
-- its peak (with no history the peak IS today, so it can never fire). Both
-- become real the moment cycles chain.
--
-- Agent views are NOT duplicated here -- they go to `agent_predictions` with
-- run_kind='LIVE' and run_id=cycle_id, the same table the backtest writes.
-- That is deliberate: it means a live call and a backtested call are scored by
-- exactly the same code, and the leaderboard can compare them directly rather
-- than through two schemas that agree only by convention.

CREATE TABLE IF NOT EXISTS cycles (
    id                   TEXT PRIMARY KEY,
    as_of                TEXT NOT NULL,      -- the knowledge time the council was given
    started_at           TEXT NOT NULL,
    status               TEXT NOT NULL,      -- CycleStatus
    portfolio_id         TEXT NOT NULL,
    instruments_examined INTEGER NOT NULL,
    instruments_skipped  INTEGER NOT NULL,
    positions_proposed   INTEGER NOT NULL,
    risk_verdict         TEXT,               -- APPROVED | CLIPPED | REJECTED
    breached_rules       TEXT,               -- JSON array
    nav_before           REAL,
    nav_after            REAL,
    cash_after           REAL,
    error                TEXT
);

CREATE INDEX IF NOT EXISTS idx_cycles_as_of ON cycles (as_of DESC);

-- One row per instrument the council LOOKED AT, including the ones it declined
-- to trade. Storing the flats matters: it is what distinguishes "the council
-- examined twenty names and liked three" from "the council only saw three",
-- and it is the record that shows a near-miss like TSLA at 67% agreement.
CREATE TABLE IF NOT EXISTS cycle_consensus (
    cycle_id       TEXT NOT NULL REFERENCES cycles(id),
    instrument_id  TEXT NOT NULL REFERENCES instruments(id),
    direction      TEXT NOT NULL,            -- LONG | SHORT | FLAT
    target_weight  REAL NOT NULL,
    longs          INTEGER NOT NULL,
    shorts         INTEGER NOT NULL,
    flats          INTEGER NOT NULL,
    abstained      INTEGER NOT NULL,
    agreement      REAL NOT NULL,
    threshold      REAL NOT NULL,
    one_sided      INTEGER NOT NULL,         -- only one side voted at all
    reason         TEXT NOT NULL,
    -- What the risk gate did to this instrument, so a clip is attributable
    -- rather than only visible as a book-level verdict.
    weight_after_risk REAL,
    PRIMARY KEY (cycle_id, instrument_id)
);

CREATE TABLE IF NOT EXISTS cycle_orders (
    id            TEXT PRIMARY KEY,
    cycle_id      TEXT NOT NULL REFERENCES cycles(id),
    instrument_id TEXT NOT NULL REFERENCES instruments(id),
    side          TEXT NOT NULL,             -- BUY | SELL | SELL_SHORT | BUY_TO_COVER
    quantity      REAL NOT NULL,             -- always a positive magnitude
    order_type    TEXT NOT NULL,
    status        TEXT NOT NULL,
    -- Fill columns are on the same row: this broker fills each order exactly
    -- once and immediately, so a separate fills table would be a join that
    -- never returns more than one row. Partial fills would change that.
    fill_quantity REAL,
    fill_price    REAL,
    commission    REAL
);

CREATE INDEX IF NOT EXISTS idx_orders_cycle ON cycle_orders (cycle_id);

-- The book as it stood after a cycle. A full snapshot each time rather than a
-- position ledger: the portfolio is at most 20 rows, and a snapshot answers
-- "what did we hold on date X" without replaying every fill since inception.
CREATE TABLE IF NOT EXISTS portfolio_snapshots (
    cycle_id      TEXT NOT NULL REFERENCES cycles(id),
    instrument_id TEXT NOT NULL REFERENCES instruments(id),
    quantity      REAL NOT NULL,
    avg_cost      REAL NOT NULL,
    PRIMARY KEY (cycle_id, instrument_id)
);


-- ────────────────────────────────────────────────────────────────────────
-- Council track record: the headline the dashboard leads with.
--
-- Cached rather than computed per request because the council backtest takes
-- ~90 seconds over five decades of bars -- far too slow for a page load, and
-- the answer only changes when the archive or the agents change.
--
-- `accuracy` and `stated_confidence` are stored side by side on purpose. Shown
-- together they expose miscalibration: a council that is right 55% of the time
-- while sounding 62% sure is overstating itself, and a reader deciding how much
-- weight to give a recommendation needs both numbers, not the flattering one.
--
-- `baseline_accuracy` is not optional either. An accuracy figure alone is
-- unfalsifiable -- 55% reads as skill until you learn the market rose in 63% of
-- the windows being scored.
CREATE TABLE IF NOT EXISTS council_track_record (
    id                 INTEGER PRIMARY KEY CHECK (id = 1),  -- single row
    computed_at        TEXT NOT NULL,
    verdicts_resolved  INTEGER NOT NULL,
    accuracy           REAL,
    baseline_accuracy  REAL,
    stated_confidence  REAL,
    avg_return_pct     REAL,
    agents_tested      INTEGER NOT NULL,
    agents_total       INTEGER NOT NULL,
    span_start         TEXT,
    span_end           TEXT
);


-- ── Submissions: calls made by an outside predictor ─────────────────────
--
-- `agent_predictions` records what THIS system's agents said during a run.
-- These are what somebody else said, submitted over the API, and they carry
-- a different obligation: the whole value of the record is that the claimant
-- cannot revise it once the outcome is known.
--
-- Kept in its own table rather than folded into `agent_predictions` for
-- three reasons: the lifecycle differs (external, immutable, tenant-scoped),
-- snapshot_for_deploy.py deletes `agent_predictions` wholesale when it
-- publishes, and mixing a customer's record of account with this project's
-- own backtest scratch data is the kind of thing that is fine right up until
-- it is a disaster.

CREATE TABLE IF NOT EXISTS tenants (
    id           TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    -- SHA-256 of the API key. The key itself is shown once at creation and
    -- never stored: a leaked database should not hand over live credentials.
    api_key_hash TEXT NOT NULL UNIQUE,
    created_at   TEXT NOT NULL,
    is_active    INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS submissions (
    id             TEXT PRIMARY KEY,
    tenant_id      TEXT NOT NULL REFERENCES tenants(id),
    -- Who made the call: an analyst, a model version, a desk. Free text
    -- because the tenant owns the meaning of it, not us.
    predictor      TEXT NOT NULL,
    instrument_id  TEXT NOT NULL REFERENCES instruments(id),

    -- SERVER clock, always. A client-supplied timestamp would let a caller
    -- backdate a call after seeing how it turned out, which would make every
    -- number downstream of this table worthless.
    submitted_at   TEXT NOT NULL,

    direction      TEXT NOT NULL,      -- LONG | SHORT | FLAT
    -- P(the stated direction is correct). 0.5 is a coin flip; below that the
    -- caller should have stated the opposite direction instead.
    confidence     REAL NOT NULL,
    horizon_days   INTEGER NOT NULL,
    rationale      TEXT,
    -- JSON array of {metric, value, source} the caller says they relied on.
    -- Stored verbatim: this is the claim, and checking it against the archive
    -- is a separate step that must not be able to alter what was claimed.
    evidence       TEXT,

    -- Resolution, written once when the horizon elapses. NULL until then.
    resolved_at        TEXT,
    forward_return_pct REAL,
    sessions_elapsed   INTEGER,
    directional_hit    INTEGER,
    brier              REAL,
    score_status       TEXT
);

CREATE INDEX IF NOT EXISTS idx_submissions_tenant
    ON submissions (tenant_id, submitted_at);
CREATE INDEX IF NOT EXISTS idx_submissions_unresolved
    ON submissions (resolved_at) WHERE resolved_at IS NULL;

-- Immutability, enforced by the database rather than by everyone remembering.
-- Application-level discipline is exactly what an auditor cannot verify; a
-- trigger is checkable by anyone with a SQL prompt. `IS NOT` rather than `<>`
-- because NULL <> NULL is NULL, which would let a nullable field slip through.
CREATE TRIGGER IF NOT EXISTS submissions_claim_is_immutable
BEFORE UPDATE ON submissions
FOR EACH ROW
WHEN OLD.tenant_id     IS NOT NEW.tenant_id
  OR OLD.predictor     IS NOT NEW.predictor
  OR OLD.instrument_id IS NOT NEW.instrument_id
  OR OLD.submitted_at  IS NOT NEW.submitted_at
  OR OLD.direction     IS NOT NEW.direction
  OR OLD.confidence    IS NOT NEW.confidence
  OR OLD.horizon_days  IS NOT NEW.horizon_days
  OR OLD.rationale     IS NOT NEW.rationale
  OR OLD.evidence      IS NOT NEW.evidence
BEGIN
    SELECT RAISE(ABORT,
        'submission is immutable: the claim cannot be edited after it is made');
END;

-- Resolution happens once. Re-resolving would let a caller re-run scoring
-- until it produced a number they liked.
CREATE TRIGGER IF NOT EXISTS submissions_resolve_once
BEFORE UPDATE ON submissions
FOR EACH ROW
WHEN OLD.resolved_at IS NOT NULL
BEGIN
    SELECT RAISE(ABORT, 'submission is already resolved and cannot be rescored');
END;

-- Deleting a losing call is the simplest way to fake a track record.
CREATE TRIGGER IF NOT EXISTS submissions_no_delete
BEFORE DELETE ON submissions
BEGIN
    SELECT RAISE(ABORT, 'submissions cannot be deleted');
END;
