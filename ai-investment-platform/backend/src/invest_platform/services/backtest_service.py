"""
Walks the price archive and scores agents against what actually happened.

This is the first thing in the platform that produces a *result* rather than a
view: every prediction it writes is resolved against forward returns already
sitting in `price_bars`, so a run yields real hit rates and Brier scores in
minutes instead of the months a live forward test would take.

The rule that makes it honest
─────────────────────────────
Only agents whose evidence is genuinely historical may be backtested, and that
is ENFORCED (`assert_backtestable`), not left to whoever writes the script.

Price bars are real point-in-time data: the close on 2025-03-14 was that value
on that day and is never restated. Fundamentals are not — yfinance has no
as-of parameter, so the archive holds today's P/E and nothing earlier (see the
fundamentals block in schema.sql). Handing a 2025 decision today's P/E is
textbook look-ahead bias, and it does not fail loudly: it produces a
*better-looking* leaderboard, which is the worst possible failure mode for a
tool whose entire job is to tell you what works.

So of the 14 deterministic agents, only the 4 reading purely price-derived
signals are eligible. The other 10 become measurable as the fundamentals
archive accumulates forward from its first ingest.

A statistical caveat, stated rather than buried
───────────────────────────────────────────────
Consecutive as-of dates produce heavily OVERLAPPING forward windows: two calls
a week apart on a 30-day horizon share ~80% of their outcome period, so they
are nowhere near independent observations. `stride_sessions` thins the sample,
but no stride short of the horizon removes the overlap entirely. Treat the
sample counts below as a measure of coverage, not of statistical power, and
read a hit rate of 0.55 over 1,900 overlapping windows with far more suspicion
than the count invites.
"""
from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Iterable

from invest_platform.agents import features as F
from invest_platform.agents.base import DeterministicAgent
from invest_platform.agents.deterministic import build_all
from invest_platform.domain.enums import Direction, RecommendationStatus, ScoreStatus, Signal
from invest_platform.domain.models.market_context import MarketContext, PriceBar
from invest_platform.domain.scoring.predictive import score_prediction
from invest_platform.services.context_service import _parse_ts

# Signals derived entirely from price_bars, which are the only genuinely
# point-in-time data in the archive.
PRICE_DERIVED: frozenset[Signal] = frozenset({Signal.PRICE_TREND, Signal.SECTOR_TREND})


def backtestable_agents() -> tuple[DeterministicAgent, ...]:
    """The agents whose every declared signal is price-derived."""
    return tuple(
        a for a in build_all() if set(a.mandate.primary_signals) <= PRICE_DERIVED
    )


def assert_backtestable(agent: DeterministicAgent) -> None:
    """
    Refuse to backtest an agent that reads anything but price.

    A guard rather than a convention because the failure is invisible: adding
    the value agent here would produce a leaderboard that looks fine, reads
    better than the honest one, and is entirely an artifact of showing 2026
    fundamentals to a 2025 decision.
    """
    offending = sorted(
        s.value for s in agent.mandate.primary_signals if s not in PRICE_DERIVED
    )
    if offending:
        raise ValueError(
            f"{agent.key} cannot be backtested: it reads {offending}, which the "
            f"archive holds only as a current snapshot. Scoring it against "
            f"history would feed today's figures to a past decision — the "
            f"look-ahead bias this platform exists to avoid."
        )


@dataclass
class _Series:
    """One instrument's full history, held in memory for the whole run."""

    instrument_id: str
    symbol: str
    sector: str
    bars: tuple[PriceBar, ...]  # oldest first
    # Index of each bar's date, so an as-of lookup is a dict hit rather than a
    # scan. A run touches this tens of thousands of times.
    index: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.index = {b.ts.date().isoformat(): i for i, b in enumerate(self.bars)}

    def upto(self, pos: int) -> tuple[PriceBar, ...]:
        return self.bars[: pos + 1]

    def forward_return_pct(self, pos: int, sessions: int) -> tuple[float | None, int]:
        """
        Percent change from the close at `pos` to `sessions` sessions later,
        with how many sessions were actually available.

        Returning the elapsed count alongside is what lets the scorer report
        PENDING honestly: a call near the end of the archive has not had time
        to resolve, and scoring it over a shorter window would quietly measure
        a different horizon than the agent stated.
        """
        available = len(self.bars) - 1 - pos
        if available < sessions:
            return None, max(0, available)
        start = self.bars[pos].close
        end = self.bars[pos + sessions].close
        if start == 0:
            return None, available
        return float((end / start - Decimal("1")) * Decimal("100")), sessions


def load_series(conn: sqlite3.Connection) -> list[_Series]:
    """
    Every instrument's complete bar history, once.

    The naive alternative -- rebuilding a MarketContext from SQL at each as-of
    date -- costs ~24ms a time, which across ~95 dates x 20 symbols is minutes
    of pure query overhead. Loading 20 histories once and slicing in memory
    turns the whole run into arithmetic.
    """
    rows = conn.execute(
        "SELECT id, symbol, sector FROM instruments WHERE is_active = 1 ORDER BY symbol"
    ).fetchall()

    series = []
    for row in rows:
        bars = conn.execute(
            """
            SELECT ts, open, high, low, close, adj_close, volume
            FROM price_bars
            WHERE instrument_id = ? AND interval = '1d'
            ORDER BY ts ASC
            """,
            (row["id"],),
        ).fetchall()
        if not bars:
            continue
        series.append(
            _Series(
                instrument_id=row["id"],
                symbol=row["symbol"],
                sector=row["sector"] or "Unclassified",
                bars=tuple(
                    PriceBar(
                        ts=_parse_ts(b["ts"]),
                        open=F.from_db_float(b["open"]),
                        high=F.from_db_float(b["high"]),
                        low=F.from_db_float(b["low"]),
                        close=F.from_db_float(b["close"]),
                        adj_close=F.from_db_float(b["adj_close"]),
                        volume=b["volume"],
                    )
                    for b in bars
                ),
            )
        )
    return series


def _peer_stats(
    target: _Series, all_series: list[_Series], date_key: str, own_3m: Decimal | None
) -> dict[str, Decimal]:
    """
    Sector aggregates as of `date_key`, excluding the instrument itself.

    Every peer is sliced at the same date, so this carries no more information
    than the target's own context does. Excluding the target matters as much
    here as in the live path: a benchmark containing the name being measured
    against it dampens exactly the relative signal these agents look for.
    """
    stats: dict[str, Decimal] = {}
    returns: list[Decimal] = []
    for peer in all_series:
        if peer.instrument_id == target.instrument_id or peer.sector != target.sector:
            continue
        pos = peer.index.get(date_key)
        if pos is None:
            continue
        value = F.return_pct(peer.upto(pos), F.SESSIONS_3M)
        if value is not None:
            returns.append(value)

    if returns:
        sector_return = sum(returns) / Decimal(len(returns))
        stats[F.SECTOR_RETURN_3M_PCT] = sector_return
        if own_3m is not None:
            stats[F.RELATIVE_STRENGTH_3M_PCT] = own_3m - sector_return
    return stats


def run_backtest(
    conn: sqlite3.Connection,
    *,
    agents: Iterable[DeterministicAgent] | None = None,
    stride_sessions: int = 5,
    warmup_sessions: int = F.SESSIONS_12M,
    run_id: str | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """
    Score every eligible agent across the archive.

    `warmup_sessions` skips the start of the history: the 200-day average needs
    200 bars, so an as-of date before that produces agents that abstain for
    want of a feature rather than because their lens found nothing. Including
    those would drag every abstention rate toward the beginning of the file
    rather than reflecting the lens.
    """
    selected = tuple(agents) if agents is not None else backtestable_agents()
    for agent in selected:
        assert_backtestable(agent)
    if not selected:
        raise ValueError("no backtestable agents selected")

    run_id = run_id or f"bt-{uuid.uuid4().hex[:12]}"
    series = load_series(conn)
    written: list[tuple] = []
    resolved = pending = not_applicable = abstained = 0

    for target in series:
        total = len(target.bars)
        for pos in range(warmup_sessions, total, stride_sessions):
            as_of = target.bars[pos].ts
            date_key = as_of.date().isoformat()
            history = target.upto(pos)
            technical = F.compute_technical_features(history)
            peers = _peer_stats(
                target, series, date_key, technical.get(F.RETURN_3M_PCT)
            )

            # MarketContext re-checks that nothing inside it postdates as_of.
            # Slicing above should make that impossible; the guard is here to
            # turn a slicing bug into a loud failure rather than a good-looking
            # backtest.
            context = MarketContext(
                as_of=as_of,
                instrument_id=target.instrument_id,
                symbol=target.symbol,
                price_bars=history,
                technical_features=technical,
                peer_stats=peers,
            )

            for agent in selected:
                argument = agent.evaluate(context)
                rec = argument.recommendation

                if rec.status != RecommendationStatus.OK:
                    abstained += 1
                    written.append(
                        (
                            f"{run_id}:{agent.key}:{target.instrument_id}:{date_key}",
                            run_id, "BACKTEST", agent.key, target.instrument_id,
                            as_of.isoformat(), rec.status.value,
                            None, None, None, None, None,
                            None, None, None, None, None, None,
                        )
                    )
                    continue

                forward, elapsed = target.forward_return_pct(pos, rec.horizon_days)
                report = score_prediction(
                    direction=rec.direction,
                    conviction=rec.conviction,
                    horizon_days=rec.horizon_days,
                    forward_return_pct=forward,
                    sessions_elapsed=elapsed,
                )
                if report.status == ScoreStatus.AVAILABLE:
                    resolved += 1
                elif report.status == ScoreStatus.PENDING:
                    pending += 1
                else:
                    not_applicable += 1

                written.append(
                    (
                        f"{run_id}:{agent.key}:{target.instrument_id}:{date_key}",
                        run_id, "BACKTEST", agent.key, target.instrument_id,
                        as_of.isoformat(), rec.status.value,
                        rec.direction.value, float(rec.conviction),
                        float(rec.confidence), rec.horizon_days,
                        float(rec.target_weight.as_percent),
                        datetime.now(timezone.utc).isoformat(),
                        report.forward_return_pct, report.sessions_elapsed,
                        None if report.directional_hit is None else int(report.directional_hit),
                        report.brier, report.status.value,
                    )
                )

    if persist:
        conn.executemany(
            """
            INSERT INTO agent_predictions
                (id, run_id, run_kind, agent_key, instrument_id, as_of, status,
                 direction, conviction, confidence, horizon_days, target_weight_pct,
                 resolved_at, forward_return_pct, sessions_elapsed, directional_hit,
                 brier, score_status)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT (run_id, agent_key, instrument_id, as_of) DO UPDATE SET
                status=excluded.status, direction=excluded.direction,
                conviction=excluded.conviction, confidence=excluded.confidence,
                horizon_days=excluded.horizon_days,
                target_weight_pct=excluded.target_weight_pct,
                resolved_at=excluded.resolved_at,
                forward_return_pct=excluded.forward_return_pct,
                sessions_elapsed=excluded.sessions_elapsed,
                directional_hit=excluded.directional_hit,
                brier=excluded.brier, score_status=excluded.score_status
            """,
            written,
        )
        conn.commit()

    return {
        "run_id": run_id,
        "agents": [a.key for a in selected],
        "instruments": len(series),
        "stride_sessions": stride_sessions,
        "warmup_sessions": warmup_sessions,
        "predictions_written": len(written),
        "resolved": resolved,
        "pending": pending,
        "not_applicable": not_applicable,
        "abstained": abstained,
    }


def leaderboard(conn: sqlite3.Connection, run_id: str) -> list[dict[str, Any]]:
    """
    Per-agent results for one run, best skill first.

    `skill` is the rescaled Brier from domain/scoring/predictive.py: 0.0 is a
    coin flip, positive beats it, negative is worse than having said nothing.
    It is the headline number rather than hit rate because hit rate ignores
    conviction, and conviction is what a position would be sized by.
    """
    rows = conn.execute(
        """
        SELECT agent_key,
               COUNT(*)                                   AS resolved,
               AVG(directional_hit)                       AS hit_rate,
               AVG(brier)                                 AS brier,
               AVG(forward_return_pct)                    AS avg_forward,
               SUM(direction = 'LONG')                    AS longs,
               SUM(direction = 'SHORT')                   AS shorts,
               AVG(conviction)                            AS avg_conviction
        FROM agent_predictions
        WHERE run_id = ? AND score_status = 'AVAILABLE'
        GROUP BY agent_key
        """,
        (run_id,),
    ).fetchall()

    out = []
    for r in rows:
        # Same rescale as PredictiveReport.skill, applied to the mean Brier.
        skill = 1.0 - 4.0 * r["brier"] if r["brier"] is not None else None
        out.append(
            {
                "agent_key": r["agent_key"],
                "resolved": r["resolved"],
                "hit_rate": r["hit_rate"],
                "brier": r["brier"],
                "skill": skill,
                "avg_forward_return_pct": r["avg_forward"],
                "avg_conviction": r["avg_conviction"],
                "longs": r["longs"],
                "shorts": r["shorts"],
            }
        )
    return sorted(out, key=lambda x: (x["skill"] is None, -(x["skill"] or 0)))


# ── council-level scoring ────────────────────────────────────────────────
#
# Everything above scores individual agents. This scores what the council
# ACTUALLY RECOMMENDS -- the consensus verdict after aggregation -- which is a
# different and more honest question. An agent's hit rate says nothing about
# the system's, because consensus only acts when a supermajority agrees, so it
# trades a fraction of the opportunities and a different subset of them.
#
# This is the number a dashboard may show as "how often the council has been
# right". Anything else on that label would be a per-agent statistic wearing a
# system-level name.

def run_council_backtest(
    conn: sqlite3.Connection,
    *,
    stride_sessions: int = 5,
    warmup_sessions: int = F.SESSIONS_12M,
    threshold: Decimal | None = None,
    min_voters: int | None = None,
) -> dict[str, Any]:
    """
    Score the council's consensus verdicts against what happened next.

    Uses only backtestable (price-derived) agents, for the same reason the
    per-agent backtest does: the archive holds fundamentals as a current
    snapshot, so including those lenses would score a past decision on figures
    it could not have seen.

    The horizon is the mean horizon of the agents on the winning side -- a
    verdict carried by momentum agents resolves on a momentum clock, one
    carried by sector agents on a slower one.
    """
    from invest_platform.domain import aggregation

    kwargs: dict[str, Any] = {}
    if threshold is not None:
        kwargs["threshold"] = threshold
    if min_voters is not None:
        kwargs["min_voters"] = min_voters

    selected = backtestable_agents()
    for agent in selected:
        assert_backtestable(agent)
    series = load_series(conn)

    buckets: dict[str, list[tuple[bool, float]]] = {}
    baseline_hits: list[bool] = []
    stated_confidence: list[float] = []
    verdicts = 0
    flats = 0

    for target in series:
        for pos in range(warmup_sessions, len(target.bars), stride_sessions):
            as_of = target.bars[pos].ts
            history = target.upto(pos)
            technical = F.compute_technical_features(history)
            peers = _peer_stats(
                target, series, as_of.date().isoformat(), technical.get(F.RETURN_3M_PCT)
            )
            context = MarketContext(
                as_of=as_of, instrument_id=target.instrument_id,
                symbol=target.symbol, price_bars=history,
                technical_features=technical, peer_stats=peers,
            )

            recs, horizons = [], {}
            for agent in selected:
                rec = agent.evaluate(context).recommendation
                recs.append(rec)
                horizons[agent.key] = agent.horizon_days

            consensus = aggregation.aggregate(recs, **kwargs)
            if not consensus.acted:
                flats += 1
                continue

            winning = [
                r for r in recs
                if r.status == RecommendationStatus.OK and r.direction == consensus.direction
            ]
            horizon = round(sum(horizons[r.agent_key] for r in winning) / len(winning))
            forward, elapsed = target.forward_return_pct(pos, horizon)
            if forward is None or elapsed < horizon:
                continue

            # Mean conviction of the agents that carried the verdict. Shown
            # beside accuracy in the UI so overconfidence is visible rather
            # than implied: a council that is 55% accurate while sounding 62%
            # confident is overstating itself, and that gap is the single most
            # useful thing a reader can know about how to weigh a call.
            stated_confidence.append(
                float(sum(r.conviction for r in winning) / len(winning))
            )
            hit = forward > 0 if consensus.direction == Direction.LONG else forward < 0
            # Whether the window rose at all, regardless of what the council
            # said. This is the always-long baseline over the SAME windows --
            # without it an accuracy figure is unfalsifiable, because a number
            # like 55% reads as skill until you notice the market rose in 62%
            # of the periods being scored.
            baseline_hits.append(forward > 0)
            verdicts += 1
            # Bucketed by how much of the council agreed, so a reader can see
            # whether stronger agreement actually means a better call.
            key = f"{int(float(consensus.agreement) * 100)}%"
            buckets.setdefault(key, []).append((hit, forward))

    resolved = [x for rows in buckets.values() for x in rows]
    by_agreement = [
        {
            "agreement": k,
            "n": len(rows),
            "accuracy": sum(1 for hit, _ in rows if hit) / len(rows),
            "avg_return_pct": sum(r for _, r in rows) / len(rows),
        }
        for k, rows in sorted(buckets.items())
    ]
    baseline = (sum(baseline_hits) / len(baseline_hits)) if baseline_hits else None
    accuracy = (sum(1 for hit, _ in resolved if hit) / len(resolved)) if resolved else None
    return {
        "verdicts_resolved": len(resolved),
        "flat_opportunities": flats,
        # The comparison that makes `accuracy` mean something.
        "baseline_accuracy": baseline,
        "stated_confidence": (
            sum(stated_confidence) / len(stated_confidence) if stated_confidence else None
        ),
        "edge_vs_baseline": (accuracy - baseline) if (accuracy and baseline) else None,
        "accuracy": (sum(1 for hit, _ in resolved if hit) / len(resolved)) if resolved else None,
        "avg_return_pct": (sum(r for _, r in resolved) / len(resolved)) if resolved else None,
        "by_agreement": by_agreement,
        "agents": [a.key for a in selected],
    }
