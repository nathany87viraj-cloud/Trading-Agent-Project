"""
Phase 0 universe: 20 liquid US large-cap stocks.

ARCHITECTURE.md section 9 (decision 5) suggests ~20 liquid large-caps for
v1: small enough to be cheap to run daily, large enough to be a meaningful
test of everything built on top later. This is just that list, hardcoded --
there's no universe-selection service yet (that arrives with the rest of
`services/` in a later phase), so a plain Python list is the right amount
of machinery for now.
"""

# (symbol, exchange, sector) -- as understood by Yahoo Finance's tickers.
# `sector` is informational only right now; nothing enforces it, but it's
# the same field the risk gate's "max sector concentration" rule (see
# ARCHITECTURE.md section 5.5) will read from in a later phase.
PHASE0_UNIVERSE: list[tuple[str, str, str]] = [
    ("AAPL", "NASDAQ", "Technology"),
    ("MSFT", "NASDAQ", "Technology"),
    ("GOOGL", "NASDAQ", "Communication Services"),
    ("AMZN", "NASDAQ", "Consumer Discretionary"),
    ("NVDA", "NASDAQ", "Technology"),
    ("META", "NASDAQ", "Communication Services"),
    ("TSLA", "NASDAQ", "Consumer Discretionary"),
    ("BRK-B", "NYSE", "Financials"),
    ("JPM", "NYSE", "Financials"),
    ("V", "NYSE", "Financials"),
    ("JNJ", "NYSE", "Health Care"),
    ("UNH", "NYSE", "Health Care"),
    ("LLY", "NYSE", "Health Care"),
    ("HD", "NYSE", "Consumer Discretionary"),
    ("PG", "NYSE", "Consumer Staples"),
    ("MA", "NYSE", "Financials"),
    ("XOM", "NYSE", "Energy"),
    ("AVGO", "NASDAQ", "Technology"),
    ("MRK", "NYSE", "Health Care"),
    ("ORCL", "NYSE", "Technology"),
]

assert len(PHASE0_UNIVERSE) == 20
