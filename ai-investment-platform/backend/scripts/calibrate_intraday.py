"""
Derive intraday ramp thresholds from the observed distribution.

The daily roster's first thresholds were set by feel and put 47% of readings
at maximum conviction — an agent that is maximally certain a third of the time
is not expressing confidence, it is expressing a units mistake. The intraday
roster's first pass repeated it: 36% saturation on the VWAP pair, 20% on the
opening range.

The fix is not a smaller number guessed more carefully. It is to measure what
each ramp actually receives and place `weak` and `strong` at chosen percentiles
of that distribution, so "decisive" means "rarer than 95% of observations"
rather than "bigger than a number someone liked".

Measures the ramp INPUT, not the raw feature: most of these are scaled into
units of the stock's own ATR before the ramp sees them, and calibrating on the
unscaled percent would set thresholds for a quantity no agent reads.

Usage:
    python backend/scripts/calibrate_intraday.py
    python backend/scripts/calibrate_intraday.py --stride 5   # denser sample
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
from decimal import Decimal

from invest_platform.agents import intraday_features as IF
from invest_platform.domain.models.market_context import PriceBar
from invest_platform.infrastructure.db.session import get_connection

# Where to place the ramp endpoints. `weak` at the median means half of all
# observations register as some signal; `strong` at p95 means maximum
# conviction is reserved for the top twentieth.
WEAK_PERCENTILE = 0.50
STRONG_PERCENTILE = 0.95


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[min(int(len(ordered) * p), len(ordered) - 1)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stride", type=int, default=10,
                        help="sample every Nth session (default 10)")
    parser.add_argument("--hour-utc", type=int, default=18,
                        help="hour to evaluate at, UTC (default 18 = 14:00 ET)")
    args = parser.parse_args()

    conn = get_connection()
    symbols = [
        r["symbol"] for r in conn.execute(
            """SELECT i.symbol FROM price_bars p JOIN instruments i ON i.id = p.instrument_id
               WHERE p.interval = '5m' GROUP BY i.symbol HAVING COUNT(*) > 20000
               ORDER BY i.symbol"""
        )
    ]
    if not symbols:
        raise SystemExit("No intraday history. Run ingest_intraday.py first.")

    # The quantity each ramp actually receives, per agent family.
    samples: dict[str, list[float]] = defaultdict(list)

    for symbol in symbols:
        inst = conn.execute(
            "SELECT id FROM instruments WHERE symbol = ?", (symbol,)).fetchone()["id"]
        rows = conn.execute(
            "SELECT ts, open, high, low, close, volume FROM price_bars "
            "WHERE instrument_id = ? AND interval = '5m' ORDER BY ts", (inst,)
        ).fetchall()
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
            # Absolute value: a ramp is one-sided, and the bull sees +x where
            # the bear sees -x. Calibrating on the magnitude sets both.
            if atr and atr > 0:
                for key, name in (
                    (IF.VWAP_DISTANCE_PCT, "vwap"),
                    (IF.INTRADAY_TREND_PCT, "trend"),
                    (IF.GAP_FROM_PRIOR_CLOSE_PCT, "gap"),
                ):
                    value = features.get(key)
                    if value is not None:
                        samples[name].append(abs(float(value / atr)))

            position = features.get(IF.OPENING_RANGE_POSITION)
            if position is not None:
                # Distance past whichever edge is nearer, on the bull's scale.
                samples["range"].append(
                    max(float(position), float(Decimal("1") - position)))

            rvol = features.get(IF.RELATIVE_VOLUME)
            if rvol is not None:
                samples["rvol"].append(float(rvol))

    conn.close()

    print(f"sampled {len(symbols)} symbols, every {args.stride}th session, "
          f"at {args.hour_utc:02d}:00 UTC\n")
    print(f"{'ramp input':10s} {'n':>7} {'p50 (weak)':>12} {'p95 (strong)':>14} "
          f"{'p99':>9}")
    print("-" * 56)
    for name in ("vwap", "range", "trend", "gap", "rvol"):
        values = samples[name]
        if not values:
            continue
        print(f"{name:10s} {len(values):>7,} {_percentile(values, WEAK_PERCENTILE):>12.2f} "
              f"{_percentile(values, STRONG_PERCENTILE):>14.2f} "
              f"{_percentile(values, 0.99):>9.2f}")

    print("\nSuggested constants for agents/intraday.py")
    print("(weak at p50, strong at p95 — so maximum conviction is the top 5%)\n")
    for name, weak_name, strong_name in (
        ("vwap", "VWAP_FLAT", "VWAP_DECISIVE"),
        ("trend", "TREND_FLAT", "TREND_DECISIVE"),
        ("gap", "GAP_FLAT", "GAP_DECISIVE"),
    ):
        if samples[name]:
            print(f"  {weak_name:16s} = Decimal(\"{_percentile(samples[name], WEAK_PERCENTILE):.1f}\")")
            print(f"  {strong_name:16s} = Decimal(\"{_percentile(samples[name], STRONG_PERCENTILE):.1f}\")")
    if samples["range"]:
        print(f"  {'RANGE_EDGE':16s} = Decimal(\"{_percentile(samples['range'], WEAK_PERCENTILE):.2f}\")")
        print(f"  {'RANGE_BROKEN':16s} = Decimal(\"{_percentile(samples['range'], STRONG_PERCENTILE):.2f}\")")
    if samples["rvol"]:
        print(f"  {'RVOL_THIN':16s} = Decimal(\"{_percentile(samples['rvol'], WEAK_PERCENTILE):.2f}\")")
        print(f"  {'RVOL_HEAVY':16s} = Decimal(\"{_percentile(samples['rvol'], STRONG_PERCENTILE):.2f}\")")


if __name__ == "__main__":
    main()
