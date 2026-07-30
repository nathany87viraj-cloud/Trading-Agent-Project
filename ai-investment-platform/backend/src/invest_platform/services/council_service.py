"""
Runs the deterministic council and shapes the result for display.

Sits between `agents/` (pure logic, Decimal-typed) and `api/` (thin HTTP
translator): the agents produce domain objects, this converts them to plain
JSON-serializable dicts, and the API layer just returns what it gets. Keeping
the conversion here means the API has no idea what a `Weight` or a `Claim` is,
and the agents have no idea they're being rendered.

`float()` appears throughout, which is normally the thing this codebase refuses
to do with money. It is correct at this boundary and nowhere else: these values
are being serialized for a chart, not used in arithmetic that feeds a position.
The Decimal originals stay in the domain objects the scorer reads.

Nothing here decides anything. A council tally is a distribution of views for a
reader to look at -- it is not a recommendation, and the aggregation that would
turn views into a proposed portfolio is `PortfolioService`'s job (M3), behind
the deterministic risk gate, on the paper broker.
"""
from __future__ import annotations

import sqlite3
from datetime import datetime
from decimal import Decimal
from typing import Any

from invest_platform.agents.deterministic import LLM_MANDATE_KEYS, build_all
from invest_platform.config.universe import PHASE0_UNIVERSE
from invest_platform.domain.enums import Direction, RecommendationStatus
from invest_platform.domain.models.debate import DebateArgument
from invest_platform.domain.scoring.grounding import score_grounding
from invest_platform.services.context_service import build_context
from invest_platform.domain.models.market_context import MarketContext

# Built once at import: constructing an agent is just binding a mandate, and
# rebuilding 14 of them per request would be pure overhead. They hold no
# per-request state -- `evaluate` takes the context as an argument and returns a
# new object -- so sharing them across requests is safe.
_AGENTS = build_all()


def _archive_values(context: MarketContext) -> dict[str, float | None]:
    """
    Every number the archive knows for this instrument, keyed by metric.

    This is what the grounding scorer checks claims against. Assembling it from
    the same `MarketContext` the agents read is what makes the check meaningful:
    it verifies the agent cited what it was given, using the same point-in-time
    snapshot, rather than against a fresh read that may have moved on.
    """
    values: dict[str, float | None] = {}
    for source in (
        context.fundamentals or {},
        context.technical_features,
        context.peer_stats,
    ):
        for key, value in source.items():
            if isinstance(value, Decimal):
                values[key] = float(value)
    return values


def _argument_to_dict(
    argument: DebateArgument, actuals: dict[str, float | None]
) -> dict[str, Any]:
    rec = argument.recommendation
    row: dict[str, Any] = {
        "agent_key": argument.agent_key,
        "stance": argument.stance.value,
        "round": argument.round.value,
        "status": rec.status.value,
        "rationale": rec.rationale,
        "claims": [
            {
                "signal": c.signal.value,
                "metric": c.metric,
                "value": c.value,
                "interpretation": c.interpretation,
            }
            for c in argument.claims
        ],
    }

    if rec.status != RecommendationStatus.OK:
        # An abstention carries no view and no claims, so every view-shaped
        # field is explicitly null rather than absent -- the dashboard renders
        # one row shape and a missing key would read as a rendering bug.
        row.update(
            direction=None, conviction=None, confidence=None,
            target_weight_pct=None, horizon_days=None, grounding=None,
        )
        return row

    report = score_grounding(argument.claims, actuals)
    row.update(
        direction=rec.direction.value,
        conviction=float(rec.conviction),
        confidence=float(rec.confidence),
        target_weight_pct=float(rec.target_weight.as_percent),
        horizon_days=rec.horizon_days,
        # Reported per agent even though deterministic agents are 1.0 by
        # construction: the same column has to mean something once the 6 LLM
        # agents land, and a column that appears later reads as a new feature
        # rather than the measurement it always was.
        grounding={
            "score": report.score,
            "verified": report.verified,
            "contradicted": report.contradicted,
            "unverifiable": report.unverifiable,
        },
    )
    return row


def run_council(
    conn: sqlite3.Connection, symbol: str, as_of: datetime | None = None
) -> dict[str, Any]:
    """Every deterministic agent's view on one instrument, plus the tally."""
    context = build_context(conn, symbol, as_of)
    actuals = _archive_values(context)

    rows = []
    for agent in _AGENTS:
        argument = agent.evaluate(context)
        row = _argument_to_dict(argument, actuals)
        row["display_name"] = agent.mandate.display_name
        row["family"] = agent.mandate.family.value
        row["thesis"] = agent.mandate.thesis
        row["signals"] = [s.value for s in agent.mandate.primary_signals]
        rows.append(row)

    longs = [r for r in rows if r["direction"] == Direction.LONG.value]
    shorts = [r for r in rows if r["direction"] == Direction.SHORT.value]
    flats = [r for r in rows if r["direction"] == Direction.FLAT.value]
    abstained = [r for r in rows if r["status"] != RecommendationStatus.OK.value]

    long_weight = sum(r["target_weight_pct"] for r in longs)
    short_weight = sum(r["target_weight_pct"] for r in shorts)

    return {
        "symbol": context.symbol,
        "as_of": context.as_of.isoformat(),
        "coverage": {
            "price_bars": len(context.price_bars),
            "fundamental_metrics": len(context.fundamentals or {}),
            "news_items": len(context.news),
            "peer_metrics": len(context.peer_stats),
        },
        "tally": {
            "long": len(longs),
            "short": len(shorts),
            "flat": len(flats),
            "abstained": len(abstained),
            # The 6 mandates that need a language model. Surfaced so the page
            # can say "14 of 20 reporting" rather than implying the council is
            # complete -- an omission the reader can't see is a lie by default.
            "awaiting_llm": len(LLM_MANDATE_KEYS),
        },
        "long_weight_pct": round(long_weight, 4),
        "short_weight_pct": round(short_weight, 4),
        "net_weight_pct": round(long_weight - short_weight, 4),
        "agents": rows,
        "archive_values": actuals,
    }


def council_summary(
    conn: sqlite3.Connection, as_of: datetime | None = None
) -> list[dict[str, Any]]:
    """
    The net council stance for every instrument in the universe.

    One `build_context` per symbol (~25ms each, dominated by the peer-stats
    queries), so a full sweep is well under a second -- no caching layer, which
    would only add a staleness bug to hide work that isn't slow.
    """
    out = []
    for symbol, _exchange, sector in PHASE0_UNIVERSE:
        try:
            result = run_council(conn, symbol, as_of)
        except KeyError:
            # Symbol in the configured universe but not yet ingested. Skip it
            # rather than failing the whole sweep -- a partially-ingested
            # database should still render.
            continue
        out.append(
            {
                "symbol": result["symbol"],
                "sector": sector,
                "tally": result["tally"],
                "long_weight_pct": result["long_weight_pct"],
                "short_weight_pct": result["short_weight_pct"],
                "net_weight_pct": result["net_weight_pct"],
            }
        )
    return out
