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
from invest_platform.config import roster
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


def _select(agent_keys: list[str] | None):
    """
    Resolve a requested subset to agents, in roster order.

    Unknown keys raise rather than being ignored: a typo that silently drops an
    agent would quietly change every aggregate below, and a council that ran 13
    agents while you believed it ran 14 is worse than an error.
    """
    if agent_keys is None:
        return _AGENTS

    available = {a.key: a for a in _AGENTS}
    unknown = [k for k in agent_keys if k not in available]
    if unknown:
        llm = [k for k in unknown if k in LLM_MANDATE_KEYS]
        detail = f"unknown agent keys: {sorted(unknown)}"
        if llm:
            detail += f" ({sorted(llm)} need a language model and are not built yet)"
        raise KeyError(detail)
    if not agent_keys:
        raise KeyError("no agents selected — pass at least one key, or omit the filter")

    wanted = set(agent_keys)
    # Roster order, not request order, so two callers asking for the same set
    # get byte-identical output.
    return tuple(a for a in _AGENTS if a.key in wanted)


def _pairing(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Group the agents that ran into mirror pairs, for the face-off view.

    A pair's *shared fact* is computed from the claims both agents actually
    emitted, not from their declared signals. The two are not the same thing: a
    mandate declares which signals it may use, but on any given instrument it
    cites whichever metrics were available, so the declared overlap can include
    a metric one of them had to skip. Intersecting the real claims is what
    guarantees the number shown between them is one they both genuinely read.

    Agents whose mirror is an LLM mandate come back as `solo`. They are listed,
    never dropped -- silently omitting two of fourteen agents from the headline
    view would be exactly the kind of invisible omission the rest of this card
    works to avoid.
    """
    present = {r["agent_key"]: r for r in rows}
    pairs: list[dict[str, Any]] = []
    claimed: set[str] = set()

    for bull_key, bear_key in roster.mirror_pairs():
        bull, bear = present.get(bull_key), present.get(bear_key)
        if bull is None or bear is None:
            continue
        claimed |= {bull_key, bear_key}

        bull_claims = {c["metric"]: c for c in bull["claims"]}
        shared = [c for c in bear["claims"] if c["metric"] in bull_claims]
        head = shared[0] if shared else None

        took_a_side = {"LONG", "SHORT"}
        pairs.append(
            {
                "bull": bull_key,
                "bear": bear_key,
                "signals": [s.value for s in roster.by_key(bull_key).primary_signals],
                "shared_metric": head["metric"] if head else None,
                "shared_value": head["value"] if head else None,
                "shared_label": head["interpretation"] if head else None,
                # The genuinely interesting state: both sides looked at the same
                # number and both committed, in opposite directions.
                "split": bull["direction"] in took_a_side
                and bear["direction"] in took_a_side,
            }
        )

    return {
        "pairs": pairs,
        "solo": [r["agent_key"] for r in rows if r["agent_key"] not in claimed],
    }


def _evidence(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    One entry per distinct fact, with every agent that cited it.

    The inverse grouping of `agents`: there, a metric repeats once per agent
    that read it; here it appears exactly once. Ordered by how many agents read
    it, so the evidence the council actually leans on comes first.

    The stored `value` is taken from the first citation. Every agent reading a
    metric reads it from the same `MarketContext`, so they cannot disagree about
    it -- and if they ever did, that would be a bug worth surfacing rather than
    averaging away, which is why this takes a value rather than reconciling one.
    """
    facts: dict[str, dict[str, Any]] = {}
    for row in rows:
        for claim in row["claims"]:
            fact = facts.setdefault(
                claim["metric"],
                {
                    "metric": claim["metric"],
                    "value": claim["value"],
                    "signal": claim["signal"],
                    "readers": [],
                },
            )
            fact["readers"].append(
                {
                    "agent_key": row["agent_key"],
                    "display_name": row["display_name"],
                    "stance": row["stance"],
                    "direction": row["direction"],
                    "target_weight_pct": row["target_weight_pct"],
                    # How THIS agent read the number. Same fact, different
                    # lens -- which is the point of showing them together.
                    "interpretation": claim["interpretation"],
                }
            )
    return sorted(facts.values(), key=lambda f: (-len(f["readers"]), f["metric"]))


def run_council(
    conn: sqlite3.Connection,
    symbol: str,
    as_of: datetime | None = None,
    agent_keys: list[str] | None = None,
) -> dict[str, Any]:
    """
    Deterministic agents' views on one instrument, plus the tally.

    `agent_keys` restricts the council to a subset — useful when iterating on
    one lens. Every aggregate below is then computed over that subset only, so
    the response reports which agents ran (`roster`) and the caller can say so.
    A net stance from 2 agents and one from 14 are different quantities wearing
    the same field name.
    """
    context = build_context(conn, symbol, as_of)
    actuals = _archive_values(context)
    selected = _select(agent_keys)

    rows = []
    for agent in selected:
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
        # What the numbers above were computed over. Present even on a full run
        # so a consumer never has to infer whether a filter was applied, and
        # `is_subset` is explicit rather than something the caller re-derives
        # by comparing two counts.
        "roster": {
            "ran": [a.key for a in selected],
            "deterministic_available": len(_AGENTS),
            "is_subset": len(selected) != len(_AGENTS),
            "bulls": sum(1 for a in selected if a.mandate.is_bull),
            "bears": sum(1 for a in selected if not a.mandate.is_bull),
        },
        "long_weight_pct": round(long_weight, 4),
        "short_weight_pct": round(short_weight, 4),
        "net_weight_pct": round(long_weight - short_weight, 4),
        "agents": rows,
        "pairing": _pairing(rows),
        # Distinct facts behind the whole council, each appearing once, with the
        # agents that read it. Powers the evidence-first view -- and quantifies
        # the redundancy it removes: on a typical name the agent list prints
        # `trailing_pe` four separate times.
        "evidence": _evidence(rows),
        "archive_values": actuals,
    }


def council_summary(
    conn: sqlite3.Connection,
    as_of: datetime | None = None,
    agent_keys: list[str] | None = None,
) -> list[dict[str, Any]]:
    """
    The net council stance for every instrument in the universe.

    One `build_context` per symbol (~25ms each, dominated by the peer-stats
    queries), so a full sweep is well under a second -- no caching layer, which
    would only add a staleness bug to hide work that isn't slow.

    `agent_keys` applies the same subset to every name, so the comparison across
    instruments stays apples-to-apples.
    """
    # Validate once, before the sweep: a bad key should fail immediately rather
    # than after 20 context builds.
    _select(agent_keys)

    out = []
    for symbol, _exchange, sector in PHASE0_UNIVERSE:
        try:
            result = run_council(conn, symbol, as_of, agent_keys)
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
                "roster": result["roster"],
                "long_weight_pct": result["long_weight_pct"],
                "short_weight_pct": result["short_weight_pct"],
                "net_weight_pct": result["net_weight_pct"],
            }
        )
    return out


def presets() -> dict[str, Any]:
    """
    Selectable agent subsets for the dashboard's toggle.

    Mirror pairs are the headline entry because they are the only two-agent
    councils that can reach either conclusion. Offering a bare "run N agents"
    control instead would, in roster order, hand you `bull-value` and
    `bull-quality` -- two bulls, a council with no mechanism for producing a
    short view, and a test that looks bullish for reasons that have nothing to
    do with the data.
    """
    return {
        "all": [a.key for a in _AGENTS],
        "bulls": [a.key for a in _AGENTS if a.mandate.is_bull],
        "bears": [a.key for a in _AGENTS if not a.mandate.is_bull],
        "mirror_pairs": [
            {
                "bull": bull,
                "bear": bear,
                "signals": [s.value for s in roster.by_key(bull).primary_signals],
            }
            for bull, bear in roster.mirror_pairs()
            # Pairs whose members both have a deterministic implementation;
            # the LLM mandates form mirror pairs too but cannot run yet.
            if bull in {a.key for a in _AGENTS} and bear in {a.key for a in _AGENTS}
        ],
        "agents": [
            {
                "key": a.key,
                "display_name": a.mandate.display_name,
                "stance": a.mandate.stance.value,
                "signals": [s.value for s in a.mandate.primary_signals],
            }
            for a in _AGENTS
        ],
    }
