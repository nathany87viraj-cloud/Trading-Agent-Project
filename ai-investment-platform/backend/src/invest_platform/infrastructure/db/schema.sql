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
