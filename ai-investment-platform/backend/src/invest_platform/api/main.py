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

from decimal import Decimal
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from invest_platform.infrastructure.db import queries
from invest_platform.config.settings import database_is_readonly
from invest_platform.infrastructure.db.session import get_connection
from invest_platform.services import (
    allocation_service,
    council_service,
    submission_service,
)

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


def _parse_agents(raw: str | None) -> list[str] | None:
    """`?agents=a,b` -> ["a", "b"]; absent or blank -> None (the full council)."""
    if raw is None:
        return None
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    return keys or None


@app.get("/api/council/{symbol}")
def council(
    symbol: str,
    agents: str | None = Query(
        None,
        description=(
            "Comma-separated agent keys to restrict the council to, e.g. "
            "'bull-value,bear-valuation-risk'. Omit for all deterministic "
            "agents. Every aggregate in the response is computed over the "
            "agents that ran — see the `roster` field."
        ),
    ),
) -> dict:
    """
    Deterministic agents' views on one instrument, with their claims.

    14 of the 20 mandates report here; the 6 that need a language model are
    counted in `tally.awaiting_llm` rather than omitted silently.
    """
    key = symbol.strip().upper()
    conn = get_connection()
    try:
        return council_service.run_council(conn, key, agent_keys=_parse_agents(agents))
    except KeyError as exc:
        # _select raises KeyError for a bad agent key and build_context raises
        # it for an unknown symbol. Distinguish them: a mistyped agent key is
        # the caller's request being wrong (400), not a missing resource (404).
        detail = exc.args[0] if exc.args else str(exc)
        if "agent" in str(detail):
            raise HTTPException(status_code=400, detail=detail)
        raise HTTPException(status_code=404, detail=f"No instrument {key!r}")
    finally:
        conn.close()


@app.get("/api/council")
def council_overview(agents: str | None = Query(None)) -> list[dict]:
    """Net council stance across the whole universe (~500ms for 20 names)."""
    conn = get_connection()
    try:
        return council_service.council_summary(
            conn, agent_keys=_parse_agents(agents)
        )
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=exc.args[0] if exc.args else str(exc))
    finally:
        conn.close()


@app.get("/api/track-record")
def track_record() -> dict:
    """
    How accurate the council's past recommendations were, and how confident it
    sounded while making them.

    Read from a cached table — computing it means backtesting five decades,
    which takes ~90s. Refresh with `python backend/scripts/compute_track_record.py`.
    Returns `available: false` rather than inventing numbers when it has never
    been computed.
    """
    conn = get_connection()
    try:
        row = conn.execute("SELECT * FROM council_track_record WHERE id = 1").fetchone()
        if row is None:
            return {"available": False}
        return {
            "available": True,
            "accuracy": row["accuracy"],
            "stated_confidence": row["stated_confidence"],
            "baseline_accuracy": row["baseline_accuracy"],
            "edge": (
                row["accuracy"] - row["baseline_accuracy"]
                if row["accuracy"] is not None and row["baseline_accuracy"] is not None
                else None
            ),
            "verdicts": row["verdicts_resolved"],
            "avg_return_pct": row["avg_return_pct"],
            "agents_tested": row["agents_tested"],
            "agents_total": row["agents_total"],
            "span_start": row["span_start"],
            "span_end": row["span_end"],
            "computed_at": row["computed_at"],
        }
    finally:
        conn.close()


@app.get("/api/allocation")
def allocation(
    cash: float = Query(
        10000,
        description=(
            "Cash to allocate, in dollars. The plan starts from an all-cash "
            "book: this answers 'if you began today with $X', not 'rebalance "
            "what you already hold' — nothing here has ever seen your holdings."
        ),
    ),
) -> dict:
    """
    What the council would actually buy with a given amount of money.

    Runs one real paper cycle — council, aggregation, risk gate, execution —
    rather than re-deriving weights, so the numbers match what the paper book
    does instead of being a second, friendlier calculation. Nothing is
    persisted and no real order is ever placed.

    Takes ~1s: twenty instruments, fourteen agents each.
    """
    conn = get_connection()
    try:
        # str() first: float -> Decimal directly carries the binary
        # representation error into money math the rest of the stack forbids.
        return allocation_service.plan_allocation(conn, Decimal(str(cash)))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        conn.close()


@app.get("/api/council-presets")
def council_presets() -> dict:
    """
    Selectable agent subsets: all, bulls, bears, mirror pairs, and the full
    agent list for building a custom selection.
    """
    return council_service.presets()


# ── submissions: the scored record of an outside predictor's calls ───────
#
# Versioned under /api/v1 because this is the surface an outside system codes
# against; the dashboard routes above are internal and can change freely.


class SubmissionIn(BaseModel):
    """
    One call.

    There is deliberately no timestamp field. The server clocks every
    submission, because a caller who can set their own `as_of` can backdate a
    call after seeing how it turned out — which would make every number this
    platform reports worthless.
    """

    predictor: str = Field(..., min_length=1, max_length=200,
                           description="Analyst, model, or desk making the call.")
    symbol: str = Field(..., min_length=1, max_length=16)
    direction: str = Field(..., description="LONG, SHORT, or FLAT")
    confidence: float = Field(..., ge=0.5, le=1.0,
                              description="P(the stated direction is right). 0.5 is a coin flip.")
    horizon_days: int = Field(..., ge=1, le=750,
                              description="Trading sessions, not calendar days.")
    rationale: str | None = Field(None, max_length=10_000)
    evidence: list[dict] | None = Field(
        None, description="What the call relied on, stored verbatim as claimed."
    )


def _tenant(conn, api_key: str | None):
    tenant = submission_service.authenticate(conn, api_key)
    if tenant is None:
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API key. Pass it in the X-API-Key header.",
        )
    return tenant


def _refresh_scores(conn, tenant) -> None:
    """
    Resolve anything matured before reporting on it.

    A read with a write side effect, which is a deliberate trade. The
    alternative is a scorecard whose accuracy depends on whether a scheduled
    job ran, and a number that silently means "as of whenever someone last
    remembered" is exactly the kind of thing this platform exists not to
    produce. Resolution is idempotent and touches only rows whose horizon has
    already elapsed, so doing it on read costs a query and cannot change an
    answer that was already correct.

    Skipped when the database is read-only — the deployed dashboard serves a
    snapshot with no submissions in it, and attempting a write there would
    turn a working page into a 500.
    """
    if database_is_readonly():
        return
    submission_service.resolve_matured(conn, tenant)


@app.post("/api/v1/predictions", status_code=201)
def create_prediction(
    body: SubmissionIn, x_api_key: str | None = Header(None)
) -> dict:
    """
    Record a call. The response carries the server timestamp it was locked at.

    Once stored the claim cannot be edited or deleted — that is enforced by
    database triggers, not by this endpoint declining to offer the option.
    """
    conn = get_connection()
    try:
        tenant = _tenant(conn, x_api_key)
        return submission_service.submit(
            conn, tenant,
            predictor=body.predictor, symbol=body.symbol,
            direction=body.direction, confidence=body.confidence,
            horizon_days=body.horizon_days, rationale=body.rationale,
            evidence=body.evidence,
        )
    except submission_service.SubmissionError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        conn.close()


@app.get("/api/v1/predictions")
def list_predictions(
    predictor: str | None = Query(None),
    limit: int = Query(100, ge=1, le=1000),
    x_api_key: str | None = Header(None),
) -> list[dict]:
    """Your calls, newest first. Scoped to your tenant in SQL."""
    conn = get_connection()
    try:
        tenant = _tenant(conn, x_api_key)
        _refresh_scores(conn, tenant)
        return submission_service.list_submissions(
            conn, tenant, predictor=predictor, limit=limit
        )
    finally:
        conn.close()


@app.post("/api/v1/predictions/resolve")
def resolve_predictions(x_api_key: str | None = Header(None)) -> dict:
    """
    Score every call whose horizon has elapsed.

    Idempotent: still-pending calls are left alone, and the database refuses
    to rescore one already resolved.
    """
    conn = get_connection()
    try:
        return submission_service.resolve_matured(conn, _tenant(conn, x_api_key))
    finally:
        conn.close()


@app.get("/api/v1/scorecard")
def get_scorecard(
    predictor: str | None = Query(None), x_api_key: str | None = Header(None)
) -> dict:
    """
    Accuracy, stated confidence, and the always-long baseline over the same
    windows — the three numbers that make each other mean something.
    """
    conn = get_connection()
    try:
        tenant = _tenant(conn, x_api_key)
        _refresh_scores(conn, tenant)
        return submission_service.scorecard(conn, tenant, predictor=predictor)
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
