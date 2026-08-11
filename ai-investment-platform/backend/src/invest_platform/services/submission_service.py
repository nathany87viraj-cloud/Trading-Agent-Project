"""
Submissions: recording, resolving, and scoring calls made by someone else.

This is the product. Everything else in the repo either feeds it (the price
archive, the point-in-time discipline) or demonstrates it (the 14 agents).

The obligation this module carries
──────────────────────────────────
A firm's own performance record is unauditable for a reason that has nothing
to do with dishonesty: nobody remembers two hundred calls accurately, the
losers fade, and by the time anyone asks, the reasoning has been reshaped by
knowing the outcome. A record only means something if the claimant could not
have altered it after the fact.

So three properties are load-bearing, and all three are enforced rather than
intended:

1. `submitted_at` is the SERVER clock, never a client field. A caller who can
   set their own timestamp can backdate a call after seeing the outcome, and
   every number computed downstream becomes decoration.
2. The claim is immutable, enforced by database triggers (see schema.sql).
   Application-level discipline is precisely what an auditor cannot verify.
3. Resolution happens once, against prices as of the horizon. Re-scoring on
   demand would let a caller retry until a number they liked came out.

Scoring is delegated, not reimplemented
───────────────────────────────────────
`domain/scoring/predictive.score_prediction` already resolves a directional
call honestly: it reports PENDING rather than a provisional number, ignores
moves inside a noise band instead of crediting whoever guessed, and computes
Brier against the stated confidence. A second scorer here would drift from it
and we would have two answers to the same question.
"""
from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from invest_platform.domain.enums import Direction, ScoreStatus
from invest_platform.domain.scoring.predictive import score_prediction

# A directional call below 50% confidence is the opposite call stated badly;
# rejecting it is kinder than scoring something the caller did not mean.
MIN_CONFIDENCE = 0.5
MAX_CONFIDENCE = 1.0

# Bounds on the stated horizon. The floor is one session -- anything shorter
# cannot resolve against daily closes, which is all this archive holds. The
# ceiling keeps a call from being unresolvable for longer than the archive is
# likely to be maintained.
MIN_HORIZON_DAYS = 1
MAX_HORIZON_DAYS = 750


class SubmissionError(ValueError):
    """A submission the caller got wrong, as opposed to a server fault."""


@dataclass(frozen=True)
class Tenant:
    id: str
    name: str


# ── tenancy ──────────────────────────────────────────────────────────────

def _hash_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()


def create_tenant(conn: sqlite3.Connection, name: str) -> tuple[Tenant, str]:
    """
    Register a firm and mint its API key.

    Returns the key in cleartext exactly once; only its hash is stored. A
    database that leaks should not also hand over live credentials.
    """
    name = name.strip()
    if not name:
        raise SubmissionError("tenant name must not be empty")

    api_key = f"sk_live_{secrets.token_urlsafe(32)}"
    tenant_id = f"ten-{uuid.uuid4().hex[:12]}"
    conn.execute(
        "INSERT INTO tenants (id, name, api_key_hash, created_at, is_active) "
        "VALUES (?, ?, ?, ?, 1)",
        (tenant_id, name, _hash_key(api_key), datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    return Tenant(id=tenant_id, name=name), api_key


def authenticate(conn: sqlite3.Connection, api_key: str | None) -> Tenant | None:
    """Resolve an API key to a tenant, or None. Never raises on a bad key."""
    if not api_key:
        return None
    row = conn.execute(
        "SELECT id, name FROM tenants WHERE api_key_hash = ? AND is_active = 1",
        (_hash_key(api_key),),
    ).fetchone()
    return Tenant(id=row["id"], name=row["name"]) if row else None


# ── submission ───────────────────────────────────────────────────────────

def _instrument_id(conn: sqlite3.Connection, symbol: str) -> str:
    row = conn.execute(
        "SELECT id FROM instruments WHERE symbol = ?", (symbol.strip().upper(),)
    ).fetchone()
    if row is None:
        raise SubmissionError(
            f"unknown symbol {symbol!r}; this platform can only resolve calls on "
            f"instruments it has price history for"
        )
    return row["id"]


def submit(
    conn: sqlite3.Connection,
    tenant: Tenant,
    *,
    predictor: str,
    symbol: str,
    direction: str,
    confidence: float,
    horizon_days: int,
    rationale: str | None = None,
    evidence: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Record one call. Returns the stored row, including the server timestamp.

    Note what is NOT a parameter: the time. That omission is the feature.
    """
    predictor = (predictor or "").strip()
    if not predictor:
        raise SubmissionError("predictor must not be empty — an unattributed call cannot be scored")

    try:
        parsed_direction = Direction(direction.strip().upper())
    except ValueError:
        raise SubmissionError(
            f"direction must be one of LONG, SHORT, FLAT — got {direction!r}"
        ) from None

    if not MIN_CONFIDENCE <= confidence <= MAX_CONFIDENCE:
        raise SubmissionError(
            f"confidence must be between {MIN_CONFIDENCE} and {MAX_CONFIDENCE} "
            f"(it is the probability the stated direction is right; below 0.5 "
            f"means you meant the other direction) — got {confidence}"
        )
    if not MIN_HORIZON_DAYS <= horizon_days <= MAX_HORIZON_DAYS:
        raise SubmissionError(
            f"horizon_days must be between {MIN_HORIZON_DAYS} and "
            f"{MAX_HORIZON_DAYS} — got {horizon_days}"
        )

    instrument_id = _instrument_id(conn, symbol)
    submission_id = f"sub-{uuid.uuid4().hex[:16]}"
    submitted_at = datetime.now(timezone.utc).isoformat()

    conn.execute(
        """
        INSERT INTO submissions
            (id, tenant_id, predictor, instrument_id, submitted_at, direction,
             confidence, horizon_days, rationale, evidence)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (submission_id, tenant.id, predictor, instrument_id, submitted_at,
         parsed_direction.value, float(confidence), int(horizon_days),
         rationale, json.dumps(evidence) if evidence else None),
    )
    conn.commit()

    return {
        "id": submission_id,
        "predictor": predictor,
        "symbol": symbol.strip().upper(),
        "submitted_at": submitted_at,
        "direction": parsed_direction.value,
        "confidence": float(confidence),
        "horizon_days": int(horizon_days),
        "score_status": ScoreStatus.PENDING.value,
    }


def list_submissions(
    conn: sqlite3.Connection,
    tenant: Tenant,
    *,
    predictor: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """One tenant's calls, newest first. Scoped in SQL, never filtered after."""
    sql = """
        SELECT s.id, s.predictor, i.symbol, s.submitted_at, s.direction,
               s.confidence, s.horizon_days, s.rationale, s.evidence,
               s.resolved_at, s.forward_return_pct, s.sessions_elapsed,
               s.directional_hit, s.brier, s.score_status
        FROM submissions s
        JOIN instruments i ON i.id = s.instrument_id
        WHERE s.tenant_id = ?
    """
    params: list[Any] = [tenant.id]
    if predictor:
        sql += " AND s.predictor = ?"
        params.append(predictor)
    sql += " ORDER BY s.submitted_at DESC LIMIT ?"
    params.append(max(1, min(limit, 1000)))

    out = []
    for row in conn.execute(sql, params):
        item = {k: row[k] for k in row.keys()}
        if item.get("evidence"):
            item["evidence"] = json.loads(item["evidence"])
        if item.get("directional_hit") is not None:
            item["directional_hit"] = bool(item["directional_hit"])
        out.append(item)
    return out


# ── resolution ───────────────────────────────────────────────────────────

def _forward_return(
    conn: sqlite3.Connection, instrument_id: str, submitted_at: str, horizon_days: int
) -> tuple[float | None, int]:
    """
    Percent change from the last close at or before `submitted_at` to the
    close `horizon_days` sessions later, with sessions actually available.

    Sessions, not calendar days: a 30-day horizon means 30 trading sessions,
    so a call made before a long weekend is not scored on a shorter window
    than one made mid-week.
    """
    start = conn.execute(
        """
        SELECT ts, close FROM price_bars
        WHERE instrument_id = ? AND interval = '1d' AND ts <= ?
        ORDER BY ts DESC LIMIT 1
        """,
        (instrument_id, submitted_at),
    ).fetchone()
    if start is None or not start["close"]:
        return None, 0

    later = conn.execute(
        """
        SELECT close FROM price_bars
        WHERE instrument_id = ? AND interval = '1d' AND ts > ?
        ORDER BY ts ASC LIMIT ?
        """,
        (instrument_id, start["ts"], horizon_days),
    ).fetchall()

    elapsed = len(later)
    if elapsed < horizon_days:
        return None, elapsed
    end = later[-1]["close"]
    return float((end / start["close"] - 1) * 100), elapsed


def resolve_matured(
    conn: sqlite3.Connection, tenant: Tenant | None = None
) -> dict[str, int]:
    """
    Score every unresolved submission whose horizon has elapsed.

    Safe to run repeatedly: a row that is still pending is left alone, and the
    database refuses to rescore one that is already resolved. `tenant=None`
    resolves across all tenants, which is how the scheduled job runs it.
    """
    sql = """
        SELECT id, tenant_id, instrument_id, submitted_at, direction,
               confidence, horizon_days
        FROM submissions WHERE resolved_at IS NULL
    """
    params: list[Any] = []
    if tenant is not None:
        sql += " AND tenant_id = ?"
        params.append(tenant.id)

    stats = {"examined": 0, "resolved": 0, "still_pending": 0, "not_applicable": 0}
    now = datetime.now(timezone.utc).isoformat()

    for row in conn.execute(sql, params).fetchall():
        stats["examined"] += 1
        forward, elapsed = _forward_return(
            conn, row["instrument_id"], row["submitted_at"], row["horizon_days"]
        )
        report = score_prediction(
            direction=Direction(row["direction"]),
            conviction=row["confidence"],
            horizon_days=row["horizon_days"],
            forward_return_pct=forward,
            sessions_elapsed=elapsed,
        )
        if report.status == ScoreStatus.PENDING:
            # Left unresolved on purpose: writing resolved_at now would lock
            # in a "not yet" and the trigger would refuse to score it later.
            stats["still_pending"] += 1
            continue

        conn.execute(
            """
            UPDATE submissions
               SET resolved_at = ?, forward_return_pct = ?, sessions_elapsed = ?,
                   directional_hit = ?, brier = ?, score_status = ?
             WHERE id = ?
            """,
            (now, report.forward_return_pct, report.sessions_elapsed,
             None if report.directional_hit is None else int(report.directional_hit),
             report.brier, report.status.value, row["id"]),
        )
        if report.status == ScoreStatus.AVAILABLE:
            stats["resolved"] += 1
        else:
            stats["not_applicable"] += 1

    conn.commit()
    return stats


# ── scorecard ────────────────────────────────────────────────────────────

# Confidence bands for the reliability curve. Ten-point bands from the 0.5
# floor: narrower would scatter a few hundred calls too thin to read, wider
# would hide the thing the curve exists to show.
CALIBRATION_BANDS = ((0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0))


def _calibration_buckets(scored: list[Any]) -> list[dict[str, Any]]:
    """
    Observed accuracy within each stated-confidence band.

    This is the reliability curve, and it answers a question the headline
    averages cannot: a predictor can average 65% stated against 65% actual
    while being wildly wrong at both ends — badly underconfident on the calls
    they hedged and badly overconfident on the ones they were sure about. The
    averages cancel; the curve shows it.

    Bands with no calls are omitted rather than plotted at zero, which would
    read as "always wrong here" instead of "never said this".
    """
    out = []
    for lo, hi in CALIBRATION_BANDS:
        # Upper edge inclusive on the last band so 1.0 lands somewhere.
        rows = [
            r for r in scored
            if lo <= r["confidence"] < hi or (hi == 1.0 and r["confidence"] == 1.0)
        ]
        if not rows:
            continue
        out.append({
            "band_low": lo,
            "band_high": hi,
            "n": len(rows),
            "stated_confidence": sum(r["confidence"] for r in rows) / len(rows),
            "accuracy": sum(1 for r in rows if r["directional_hit"]) / len(rows),
        })
    return out

def scorecard(
    conn: sqlite3.Connection, tenant: Tenant, *, predictor: str | None = None
) -> dict[str, Any]:
    """
    What a tenant's calls were actually worth.

    Three numbers carry the report, and the second and third are what make the
    first mean anything:

      accuracy    share of resolved calls that went the stated way
      confidence  what they said their odds were, averaged
      baseline    how often the stock moved UP over the same windows

    Accuracy alone is unfalsifiable -- 58% reads as skill until you notice the
    market rose in 63% of the periods being scored. And accuracy far below
    stated confidence is a distinct, worse problem than plain inaccuracy: it
    means positions get sized on an estimate of certainty the record does not
    support.
    """
    sql = """
        SELECT s.predictor, s.direction, s.confidence, s.forward_return_pct,
               s.directional_hit, s.brier, s.score_status
        FROM submissions s
        WHERE s.tenant_id = ? AND s.resolved_at IS NOT NULL
    """
    params: list[Any] = [tenant.id]
    if predictor:
        sql += " AND s.predictor = ?"
        params.append(predictor)
    resolved = conn.execute(sql, params).fetchall()

    scored = [r for r in resolved if r["score_status"] == ScoreStatus.AVAILABLE.value]
    pending = conn.execute(
        "SELECT COUNT(*) FROM submissions WHERE tenant_id = ? AND resolved_at IS NULL",
        (tenant.id,),
    ).fetchone()[0]

    if not scored:
        return {
            "tenant": tenant.name,
            "predictor": predictor,
            "scored": 0,
            "pending": pending,
            "unscoreable": len(resolved),
            "accuracy": None,
            "stated_confidence": None,
            "baseline_accuracy": None,
            "edge_vs_baseline": None,
            "mean_brier": None,
            "skill": None,
            "by_predictor": [],
            "note": (
                "No call has both resolved and produced a score yet. Calls "
                "resolve once their stated horizon of trading sessions has "
                "elapsed."
            ),
        }

    hits = sum(1 for r in scored if r["directional_hit"])
    accuracy = hits / len(scored)
    stated = sum(r["confidence"] for r in scored) / len(scored)
    # The always-long comparison over the SAME windows these calls were made
    # over -- not a market index, which would be a different question.
    baseline = sum(1 for r in scored if r["forward_return_pct"] > 0) / len(scored)
    mean_brier = sum(r["brier"] for r in scored) / len(scored)

    by_predictor = []
    names = sorted({r["predictor"] for r in scored})
    for name in names:
        rows = [r for r in scored if r["predictor"] == name]
        by_predictor.append({
            "predictor": name,
            "scored": len(rows),
            "accuracy": sum(1 for r in rows if r["directional_hit"]) / len(rows),
            "stated_confidence": sum(r["confidence"] for r in rows) / len(rows),
            "mean_brier": sum(r["brier"] for r in rows) / len(rows),
        })

    return {
        "tenant": tenant.name,
        "predictor": predictor,
        "scored": len(scored),
        "pending": pending,
        "unscoreable": len(resolved) - len(scored),
        "accuracy": accuracy,
        "stated_confidence": stated,
        "baseline_accuracy": baseline,
        "edge_vs_baseline": accuracy - baseline,
        "calibration": _calibration_buckets(scored),
        # Confidence minus accuracy. Positive is overconfidence, which is the
        # direction that costs money: it inflates position sizes.
        "overconfidence": stated - accuracy,
        "mean_brier": mean_brier,
        # Brier rescaled so 0.0 is a coin flip and 1.0 is confident and right.
        "skill": 1.0 - 4.0 * mean_brier,
        "by_predictor": by_predictor,
    }
