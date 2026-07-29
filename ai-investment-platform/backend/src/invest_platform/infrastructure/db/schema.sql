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
