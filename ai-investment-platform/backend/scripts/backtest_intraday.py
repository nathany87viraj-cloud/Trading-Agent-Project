"""
Backtest the intraday council against the archive.

Answers the only question that matters about it: does a 2pm call, with an
ATR-scaled target and stop, resolve in the caller's favour more often than the
geometry requires?

Two baselines, because accuracy alone is unfalsifiable
──────────────────────────────────────────────────────
`breakeven` is the hit rate the target/stop geometry needs just to be flat.
At 1.0/0.7 ATR that is 41.2%, so a 45% hit rate is a modest edge and a 38% one
loses money while still sounding respectable.

`always-long` is the same trade taken on every session regardless of what the
council said. If the council cannot beat indiscriminate participation, its
selectivity is adding nothing, which is exactly what the daily backtest found
at longer horizons.

Unresolved calls are reported separately and never folded into either bucket.
A position flat at the bell is a call the clock ran out on, and counting it as
a loss would punish the agent for the closing time.

Usage:
    python backend/scripts/backtest_intraday.py
    python backend/scripts/backtest_intraday.py --hour-utc 15 --stride 3
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
from decimal import Decimal

from invest_platform.agents import intraday_features as IF
from invest_platform.agents.intraday import build_all
from invest_platform.domain import aggregation
from invest_platform.domain.enums import Direction, RecommendationStatus
from invest_platform.domain.intraday_levels import exit_levels
from invest_platform.domain.models.market_context import MarketContext, PriceBar
from invest_platform.infrastructure.db.session import get_connection
from invest_platform.services.intraday_resolver import Outcome, resolve

AGENTS = build_all()


def _load(conn, inst):
    rows = conn.execute(
        "SELECT ts, open, high, low, close, volume FROM price_bars "
        "WHERE instrument_id = ? AND interval = '5m' ORDER BY ts", (inst,)
    ).fetchall()
    return tuple(
        PriceBar(ts=datetime.fromisoformat(r["ts"]),
                 open=Decimal(str(r["open"])), high=Decimal(str(r["high"])),
                 low=Decimal(str(r["low"])), close=Decimal(str(r["close"])),
                 volume=r["volume"])
        for r in rows
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hour-utc", type=int, default=18, help="18 = 14:00 ET")
    parser.add_argument("--stride", type=int, default=1, help="every Nth session")
    parser.add_argument("--min-voters", type=int, default=2)
    parser.add_argument("--threshold", type=float, default=0.70)
    args = parser.parse_args()

    conn = get_connection()
    symbols = [
        r["symbol"] for r in conn.execute(
            """SELECT i.symbol FROM price_bars p JOIN instruments i ON i.id = p.instrument_id
               WHERE p.interval = '5m' GROUP BY i.symbol HAVING COUNT(*) > 20000
               ORDER BY i.symbol""")
    ]

    council = {"target": 0, "stop": 0, "open": 0, "returns": [], "ambiguous": 0}
    baseline = {"target": 0, "stop": 0, "open": 0, "returns": []}
    by_direction: dict[str, dict] = defaultdict(
        lambda: {"target": 0, "stop": 0, "open": 0})
    verdicts = 0
    sessions_seen = 0

    for symbol in symbols:
        inst = conn.execute(
            "SELECT id FROM instruments WHERE symbol = ?", (symbol,)).fetchone()["id"]
        bars = _load(conn, inst)
        dailies = {
            r["ts"][:10]: Decimal(str(r["close"]))
            for r in conn.execute(
                "SELECT ts, close FROM price_bars WHERE instrument_id = ? "
                "AND interval = '1d'", (inst,))
        }
        daily_dates = sorted(dailies)
        sessions = sorted({b.ts.date().isoformat() for b in bars})

        for day in sessions[::args.stride]:
            as_of = datetime.fromisoformat(f"{day}T{args.hour_utc:02d}:00:00+00:00")
            earlier = [d for d in daily_dates if d < day]
            prior = dailies[earlier[-1]] if earlier else None
            features = IF.compute_intraday_features(bars, as_of=as_of, prior_close=prior)
            if not features:
                continue
            atr = features.get(IF.ATR_PCT)
            session = IF.current_session_bars(bars, as_of)
            if not session or atr is None:
                continue
            sessions_seen += 1
            entry = session[-1].close

            # The always-long baseline: the same trade, taken every session.
            base_levels = exit_levels(
                direction=Direction.LONG, entry=entry, atr_pct=atr)
            if base_levels:
                r = resolve(base_levels, bars, as_of)
                if r.outcome is Outcome.TARGET:
                    baseline["target"] += 1
                elif r.outcome is Outcome.STOP:
                    baseline["stop"] += 1
                elif r.outcome is Outcome.SESSION_CLOSE:
                    baseline["open"] += 1
                if r.return_pct is not None:
                    baseline["returns"].append(float(r.return_pct))

            ctx = MarketContext(as_of=as_of, instrument_id=inst, symbol=symbol,
                                price_bars=session, technical_features=features)
            recs = [a.evaluate(ctx).recommendation for a in AGENTS]
            consensus = aggregation.aggregate(
                recs, threshold=Decimal(str(args.threshold)),
                min_voters=args.min_voters)
            if not consensus.acted:
                continue

            levels = exit_levels(direction=consensus.direction, entry=entry, atr_pct=atr)
            if levels is None:
                continue
            verdicts += 1
            r = resolve(levels, bars, as_of)
            council["ambiguous"] += r.ambiguous_bars
            key = consensus.direction.value
            if r.outcome is Outcome.TARGET:
                council["target"] += 1
                by_direction[key]["target"] += 1
            elif r.outcome is Outcome.STOP:
                council["stop"] += 1
                by_direction[key]["stop"] += 1
            elif r.outcome is Outcome.SESSION_CLOSE:
                council["open"] += 1
                by_direction[key]["open"] += 1
            if r.return_pct is not None:
                council["returns"].append(float(r.return_pct))

    conn.close()

    def report(label, d):
        resolved = d["target"] + d["stop"]
        if not resolved:
            print(f"  {label:16s} no resolved calls")
            return None
        hit = d["target"] / resolved
        mean = sum(d["returns"]) / len(d["returns"]) if d["returns"] else 0.0
        print(f"  {label:16s} {resolved:>6,} resolved  "
              f"hit {hit*100:>5.1f}%   mean {mean:+.3f}%   "
              f"{d['open']:>5,} open at bell")
        return hit

    # Breakeven implied by the geometry, from a representative call.
    sample = exit_levels(direction=Direction.LONG,
                         entry=Decimal("100"), atr_pct=Decimal("1"))
    breakeven = float(sample.breakeven_hit_rate)

    print(f"\nIntraday council at {args.hour_utc:02d}:00 UTC, "
          f"{len(symbols)} symbols, {sessions_seen:,} sessions examined")
    print(f"target {sample.target_atr_multiple} ATR / stop "
          f"{sample.stop_atr_multiple} ATR  ->  breakeven hit rate "
          f"{breakeven*100:.1f}%\n")

    council_hit = report("council", council)
    baseline_hit = report("always-long", baseline)

    print(f"\n  verdicts taken: {verdicts:,} of {sessions_seen:,} sessions "
          f"({verdicts/max(sessions_seen,1)*100:.1f}%)")
    print(f"  ambiguous bars resolved against the position: {council['ambiguous']:,}")

    if council_hit is not None:
        print(f"\n  vs breakeven:   {(council_hit - breakeven)*100:+.1f} pts")
        if baseline_hit is not None:
            print(f"  vs always-long: {(council_hit - baseline_hit)*100:+.1f} pts")

    for direction in sorted(by_direction):
        d = by_direction[direction]
        resolved = d["target"] + d["stop"]
        if resolved:
            print(f"    {direction:5s} {resolved:>5,} resolved  "
                  f"hit {d['target']/resolved*100:>5.1f}%")


if __name__ == "__main__":
    main()
