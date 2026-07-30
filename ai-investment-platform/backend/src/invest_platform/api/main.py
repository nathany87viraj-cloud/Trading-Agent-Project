"""
FastAPI app serving the price dashboard.

This is the first slice of ARCHITECTURE.md section 4's `api/` package, and
it is deliberately the thinnest thing that works: parse a query param, call
`infrastructure/db/queries.py`, return JSON. No SQL, no business logic, no
domain objects constructed here. If a route ever grows a calculation, that
calculation belongs one layer down.

`docs/PHASE0_NOTES.md` names a Next.js dashboard as the eventual frontend.
This isn't that -- it's a single self-contained HTML page with hand-written
SVG charts, served as a static file. The reason to start here rather than
scaffold Next.js: the dashboard's whole job right now is "prove the
ingested data is real and look at it," which needs no build step, no
node_modules, and no second process to run. When the dashboard needs
component state and routing, the JSON API below is already the contract a
real frontend would consume.

Run it:
    uvicorn invest_platform.api.main:app --reload --port 8000
"""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from invest_platform.infrastructure.db import queries
from invest_platform.infrastructure.db.session import get_connection
from invest_platform.services import council_service

# The window the ingestion script pulls (backend/scripts/ingest_prices.py).
# Kept as the default here so the dashboard shows exactly what was ingested.
DEFAULT_MONTHS = 23

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(
    title="AI Investment Platform — price dashboard",
    description="Read-only views over the ingested daily bars (Phase 0 data).",
    version="0.1.0",
)


def _fetch(fn, *args, **kwargs):
    """
    Open a connection, run one query function, always close.

    A per-request connection is the right call for SQLite here: connections
    are cheap to open, and sqlite3 objects are not safe to share across
    threads, which FastAPI's threadpool would otherwise do.
    """
    conn = get_connection()
    try:
        return fn(conn, *args, **kwargs)
    finally:
        conn.close()


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/coverage")
def coverage(months: int = Query(DEFAULT_MONTHS, ge=1, le=240)) -> dict:
    """Headline counts: instruments, bars, and the date range actually present."""
    return _fetch(queries.coverage, months=months)


@app.get("/api/symbols")
def symbols(months: int = Query(DEFAULT_MONTHS, ge=1, le=240)) -> list[dict]:
    """One row per instrument, with its return across the window."""
    return _fetch(queries.list_symbols, months=months)


@app.get("/api/bars/{symbol}")
def bars(symbol: str, months: int = Query(DEFAULT_MONTHS, ge=1, le=240)) -> dict:
    """Daily OHLCV for one symbol, oldest first."""
    # Symbols are stored uppercase by the ingestion script; normalize so
    # /api/bars/aapl works the same as /api/bars/AAPL.
    key = symbol.strip().upper()
    rows = _fetch(queries.get_bars, key, months=months)
    if not rows:
        raise HTTPException(status_code=404, detail=f"No bars for symbol {key!r}")
    return {"symbol": key, "months": months, "bars": rows}


@app.get("/api/council/{symbol}")
def council(symbol: str) -> dict:
    """
    Every deterministic agent's view on one instrument, with its claims.

    14 of the 20 mandates report here; the 6 that need a language model are
    counted in `tally.awaiting_llm` rather than omitted silently.
    """
    key = symbol.strip().upper()
    conn = get_connection()
    try:
        return council_service.run_council(conn, key)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"No instrument {key!r}")
    finally:
        conn.close()


@app.get("/api/council")
def council_overview() -> list[dict]:
    """Net council stance across the whole universe (~500ms for 20 names)."""
    conn = get_connection()
    try:
        return council_service.council_summary(conn)
    finally:
        conn.close()


# Mounted after the API routes so it can never shadow them.
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    # no-store, because a browser that heuristically caches this page will keep
    # serving an old dashboard after an edit -- which looks exactly like "my
    # change didn't work" and costs more time than the caching ever saves. The
    # file is a few tens of KB served from localhost; there is nothing to gain.
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={"Cache-Control": "no-store, must-revalidate"},
    )
