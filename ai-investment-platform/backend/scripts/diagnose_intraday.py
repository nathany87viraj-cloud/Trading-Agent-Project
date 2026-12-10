"""
Per-agent diagnosis of the intraday council.

The council backtest says the aggregate loses: 38.1% hit against a 41.2%
breakeven and a 44.3% always-long baseline. That number cannot say WHY, and
the two explanations call for opposite responses:

  - One or two agents carry signal and the rest are noise. Consensus averages
    the signal away, and the fix is in the aggregation.
  - No agent carries signal. Then nothing in the aggregation can help, because
    no weighting of noise produces an edge, and the honest move is to say so.

So this scores each agent alone, on the same sessions, with the same levels
and the same pessimistic resolution. No tuning happens here — the point is to
find out what is true before deciding what to change, which is the opposite of
adjusting thresholds until the backtest looks better.

Also reports a fade column: how a given agent's calls would have resolved if
taken in reverse. A signal that is reliably wrong is as informative as one
that is reliably right. Expect it to be near the mirror of the hit column;
anything else is usually costs or geometry rather than an anti-signal.

Usage:
    python backend/scripts/diagnose_intraday.py --stride 4
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
from decimal import Decimal

from invest_platform.agents import intraday_features as IF
from invest_platform.agents.intraday import build_all
from invest_platform.domain.enums import Direction, RecommendationStatus
from invest_platform.domain.intraday_levels import exit_levels
from invest_platform.domain.models.market_context import MarketContext, PriceBar
from invest_platform.infrastructure.db.session import get_connection
from invest_platform.services.intraday_resolver import Outcome, resolve

AGENTS = build_all()
_FLIP = {Direction.LONG: Direction.SHORT, Direction.SHORT: Direction.LONG}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hour-utc", type=int, default=18)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--min-conviction", type=float, default=0.0,
                        help="ignore calls below this conviction")
    args = parser.parse_args()

    conn = get_connection()
    symbols = [
        r["symbol"] for r in conn.execute(
            """SELECT i.symbol FROM price_bars p JOIN instruments i ON i.id = p.instrument_id
               WHERE p.interval = '5m' GROUP BY i.symbol HAVING COUNT(*) > 20000
               ORDER BY i.symbol""")
    ]

    # per agent: resolved, target hits, fade hits, and by direction
    stats: dict[str, dict] = defaultdict(
        lambda: {"n": 0, "hit": 0, "fade": 0, "open": 0,
                 "long_n": 0, "long_hit": 0, "short_n": 0, "short_hit": 0,
                 "conv": []})
    sessions_seen = 0

    for symbol in symbols:
        inst = conn.execute(
            "SELECT id FROM instruments WHERE symbol = ?", (symbol,)).fetchone()["id"]
        rows = conn.execute(
            "SELECT ts, open, high, low, close, volume FROM price_bars "
            "WHERE instrument_id = ? AND interval = '5m' ORDER BY ts", (inst,)).fetchall()
        bars = tuple(
            PriceBar(ts=datetime.fromisoformat(r["ts"]),
                     open=Decimal(str(r["open"])), high=Decimal(str(r["high"])),
                     low=Decimal(str(r["low"])), close=Decimal(str(r["close"])),
                     volume=r["volume"])
            for r in rows
        )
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
            ctx = MarketContext(as_of=as_of, instrument_id=inst, symbol=symbol,
                                price_bars=session, technical_features=features)

            for agent in AGENTS:
                rec = agent.evaluate(ctx).recommendation
                if rec.status != RecommendationStatus.OK:
                    continue
                if rec.direction not in (Direction.LONG, Direction.SHORT):
                    continue
                if float(rec.conviction) < args.min_conviction:
                    continue

                levels = exit_levels(direction=rec.direction, entry=entry, atr_pct=atr)
                if levels is None:
                    continue
                r = resolve(levels, bars, as_of)
                if r.outcome is Outcome.NO_DATA:
                    continue

                s = stats[agent.key]
                s["conv"].append(float(rec.conviction))
                if r.outcome is Outcome.SESSION_CLOSE:
                    s["open"] += 1
                    continue
                s["n"] += 1
                won = r.outcome is Outcome.TARGET
                if won:
                    s["hit"] += 1
                side = "long" if rec.direction == Direction.LONG else "short"
                s[f"{side}_n"] += 1
                if won:
                    s[f"{side}_hit"] += 1

                # Would the opposite call have resolved as a target?
                flipped = exit_levels(
                    direction=_FLIP[rec.direction], entry=entry, atr_pct=atr)
                if flipped is not None:
                    fr = resolve(flipped, bars, as_of)
                    if fr.outcome is Outcome.TARGET:
                        s["fade"] += 1

    conn.close()

    sample = exit_levels(direction=Direction.LONG,
                         entry=Decimal("100"), atr_pct=Decimal("1"))
    breakeven = float(sample.breakeven_hit_rate) * 100

    print(f"\nper-agent, {len(symbols)} symbols, {sessions_seen:,} sessions, "
          f"2pm ET calls")
    print(f"breakeven hit rate {breakeven:.1f}%  "
          f"(target {sample.target_atr_multiple} / stop {sample.stop_atr_multiple} ATR)\n")
    print(f"{'agent':24s} {'n':>6} {'hit':>7} {'vs be':>7} {'fade':>7} "
          f"{'long':>7} {'short':>7} {'conv':>6}")
    print("-" * 80)

    for key in sorted(stats):
        s = stats[key]
        if not s["n"]:
            continue
        hit = s["hit"] / s["n"] * 100
        fade = s["fade"] / s["n"] * 100
        long_r = s["long_hit"] / s["long_n"] * 100 if s["long_n"] else float("nan")
        short_r = s["short_hit"] / s["short_n"] * 100 if s["short_n"] else float("nan")
        conv = sum(s["conv"]) / len(s["conv"]) if s["conv"] else 0
        mark = "  <--" if hit > breakeven else ""
        print(f"{key:24s} {s['n']:>6,} {hit:>6.1f}% {hit-breakeven:>+6.1f} "
              f"{fade:>6.1f}% {long_r:>6.1f}% {short_r:>6.1f}% {conv:>6.2f}{mark}")

    print(f"\n  '<--' marks an agent above breakeven. With eight agents tested at")
    print(f"  once, expect roughly one to clear it by chance — treat a single")
    print(f"  winner as a hypothesis, not a finding.")


if __name__ == "__main__":
    main()
