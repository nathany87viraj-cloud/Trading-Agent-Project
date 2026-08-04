"""
The 14 deterministic council members.

These are the mandates from `config/roster.py` whose lens reduces to a
computation over data already in the archive. The other 6 -- the four that must
read news prose and the two adversarial ones that must read and attack the
opposing case -- need an LLM and are not here.

A note on units, because this is where a silent 100x error would live
──────────────────────────────────────────────────────────────────────
yfinance is inconsistent about scale, and `yfinance_adapter._INFO_METRICS`
records the unit for each metric rather than normalizing (the reasoning is
there). The thresholds below therefore have to match the stored scale exactly:

    trailing_pe      'x'      40.94 means 40.94x earnings
    debt_to_equity   'pct'    79.5  means 0.795x  -- NOT 79.5x
    roe              'ratio'  1.41  means 141%    -- NOT 1.41%
    dividend_yield   'pct'    0.32  means 0.32%   -- NOT 32%
    payout_ratio     'ratio'  0.126 means 12.6%

Getting `roe` and `dividend_yield` backwards is the specific mistake to guard
against: they look alike and are on opposite scales. Every threshold below
names its unit for that reason, and `domain/scoring/grounding.py` flags a
factor-of-100 mismatch as a suspected unit error precisely because this class
of bug is otherwise invisible.

Thresholds are judgement calls, not derived constants. They are stated as
named module-level values so they can be tuned in one place once the
predictive leaderboard has enough resolved calls to say which lenses work.
"""
from __future__ import annotations

from decimal import Decimal

from invest_platform.agents import features as F
from invest_platform.agents.base import DeterministicAgent, Reading, gated_blend, ramp
from invest_platform.domain.enums import Signal
from invest_platform.domain.models.market_context import MarketContext
from invest_platform.config import roster

_D = Decimal

# ── valuation (trailing_pe, unit 'x') ───────────────────────────────────
PE_CHEAP = _D("10")        # full conviction for a value bull
PE_FAIR = _D("30")         # no value case left
PE_RICH = _D("28")         # a valuation bear starts caring
PE_EXTREME = _D("70")      # full conviction for a valuation bear

# ── returns on equity (roe, unit 'ratio' -- 0.15 == 15%) ────────────────
ROE_WEAK = _D("0.05")
ROE_STRONG = _D("0.30")
ROE_POOR = _D("0.18")      # a quality bear starts caring below this
ROE_DIRE = _D("0.02")

# ── leverage (debt_to_equity, unit 'pct' -- 79.5 == 0.795x) ─────────────
DE_CONSERVATIVE = _D("60")
DE_PRISTINE = _D("5")
DE_ELEVATED = _D("90")
DE_DANGEROUS = _D("250")

# ── income (dividend_yield unit 'pct'; payout_ratio unit 'ratio') ───────
YIELD_THIN = _D("1.0")
YIELD_GENEROUS = _D("4.5")
YIELD_SUSPICIOUS = _D("4.0")   # high yield is a warning, not a gift, above this
YIELD_ALARMING = _D("9.0")
PAYOUT_SAFE = _D("0.35")
PAYOUT_STRETCHED = _D("0.95")

# ── trend (percent spreads from agents.features) ────────────────────────
#
# These endpoints are set from the OBSERVED distribution of each signal across
# the full archive (177k bars, 1976 onward, sampled weekly), not from intuition.
# The percentile each one sits at is noted, because that is the property that
# matters: a "full conviction" level reachable by a quarter of all observations
# is not full conviction, it is a saturated ramp.
#
# The first version was calibrated by feel and came out badly asymmetric --
# every bull saturated far earlier than its mirror bear:
#
#     TREND_DECISIVE  +12  was p78   (47% of momentum's calls hit conviction >=0.8)
#     RS_LEADING      +15  was p85   (37% of sector's calls)
#     TREND_COLLAPSED -15  was p5    <- the bears were already right
#     RS_LAGGING      -15  was p15
#
# so the bull agents were shouting maximum confidence at merely-above-average
# readings while their bear counterparts reserved it for genuine extremes. Both
# sides now reach full conviction at roughly the 5th/95th percentile, which
# makes a bull's 0.9 and a bear's 0.9 mean the same thing for the first time.
TREND_FLAT = _D("0")           # p35 — the 50d/200d crossover, a real level
TREND_DECISIVE = _D("26")      # p95 (was 12 = p78)
TREND_BROKEN = _D("-1")        # p27
TREND_COLLAPSED = _D("-14")    # p5 — already well placed, nudged off the sample
DRAWDOWN_MILD = _D("-8")       # p53 — reversion bull wants a real dislocation
DRAWDOWN_DEEP = _D("-42")      # p5 (was -35 = p8)
EXTENSION_MILD = _D("12")      # p69 — crowding bear: how far above the 200d
EXTENSION_EXTREME = _D("35")   # p95 (was 45 = p97)
RS_FLAT = _D("0")              # p52 — relative strength vs sector, in points
RS_LEADING = _D("28")          # p95 (was 15 = p85)
RS_LAGGING = _D("-28")         # p5  (was -15 = p15)


# ══════════════════════════════════════════════════════════════════════
# Bulls
# ══════════════════════════════════════════════════════════════════════

class ValueBull(DeterministicAgent):
    """Cheap versus earnings the company is already producing."""

    horizon_days = 90  # a re-rating is a quarters-long thesis, not a weeks-long one

    def _assess(self, context: MarketContext):
        pe = self.fundamental(context, "trailing_pe")
        roe = self.fundamental(context, "roe")
        # P/E is the load-bearing input; ROE only qualifies it. Without a P/E
        # there is no value lens at all, so abstain rather than lean on ROE.
        if pe is None:
            return None
        # A negative or zero P/E means the company is loss-making. That is not
        # "infinitely cheap" -- the ratio simply doesn't apply, and ranking a
        # lossmaker as the cheapest name in the universe is the classic
        # screening bug.
        if pe <= 0:
            return None

        cheapness = ramp(pe, weak=PE_FAIR, strong=PE_CHEAP)
        readings = [
            Reading(Signal.PE_RATIO, "trailing_pe", pe,
                    f"trades at {pe:.1f}x trailing earnings"),
        ]
        scores = [cheapness]
        if roe is not None:
            scores.append(ramp(roe, weak=ROE_WEAK, strong=ROE_STRONG))
            readings.append(
                Reading(Signal.ROE, "roe", roe,
                        f"return on equity of {roe * 100:.1f}%")
            )
        return gated_blend(*scores), tuple(readings)


class QualityBull(DeterministicAgent):
    """Durable high returns on equity, not financed by balance-sheet risk."""

    horizon_days = 180  # compounding quality is the slowest thesis on the roster

    def _assess(self, context: MarketContext):
        roe = self.fundamental(context, "roe")
        de = self.fundamental(context, "debt_to_equity")
        if roe is None:
            return None

        readings = [
            Reading(Signal.ROE, "roe", roe,
                    f"return on equity of {roe * 100:.1f}%"),
        ]
        scores = [ramp(roe, weak=ROE_WEAK, strong=ROE_STRONG)]
        if de is not None:
            # Low leverage scores high: quality means the returns are earned,
            # not borrowed.
            scores.append(ramp(de, weak=DE_CONSERVATIVE, strong=DE_PRISTINE))
            readings.append(
                Reading(Signal.DEBT_TO_EQUITY, "debt_to_equity", de,
                        f"debt/equity of {de / 100:.2f}x")
            )
        return gated_blend(*scores), tuple(readings)


class IncomeBull(DeterministicAgent):
    """A dividend that is both worth having and comfortably covered."""

    horizon_days = 180

    def _assess(self, context: MarketContext):
        dy = self.fundamental(context, "dividend_yield")
        payout = self.fundamental(context, "payout_ratio")
        if dy is None or dy <= 0:
            # No dividend means no income thesis. This is a real conclusion
            # about the instrument, but it is reached from an absent input, so
            # it abstains rather than claiming a FLAT view it didn't compute.
            return None

        readings = [
            Reading(Signal.DIVIDEND, "dividend_yield", dy,
                    f"dividend yield of {dy:.2f}%"),
        ]
        scores = [ramp(dy, weak=YIELD_THIN, strong=YIELD_GENEROUS)]
        if payout is not None and payout > 0:
            # Coverage: a low payout ratio scores high.
            scores.append(ramp(payout, weak=PAYOUT_STRETCHED, strong=PAYOUT_SAFE))
            readings.append(
                Reading(Signal.DIVIDEND, "payout_ratio", payout,
                        f"payout ratio of {payout * 100:.0f}% of earnings")
            )
        return gated_blend(*scores), tuple(readings)


class MomentumBull(DeterministicAgent):
    """The uptrend is intact, and trends persist longer than intuition expects."""

    horizon_days = 30

    def _assess(self, context: MarketContext):
        trend = self.feature(context, F.TREND_SPREAD_PCT)
        if trend is None:
            return None
        return (
            ramp(trend, weak=TREND_FLAT, strong=TREND_DECISIVE),
            (
                Reading(Signal.PRICE_TREND, F.TREND_SPREAD_PCT, trend,
                        f"50-day average sits {trend:+.1f}% vs the 200-day"),
            ),
        )


class ReversionBull(DeterministicAgent):
    """Sold off further than the fundamentals justify; snap back toward trend."""

    horizon_days = 60

    def _assess(self, context: MarketContext):
        dd = self.feature(context, F.DRAWDOWN_FROM_HIGH_PCT)
        pe = self.fundamental(context, "trailing_pe")
        if dd is None:
            return None

        readings = [
            Reading(Signal.PRICE_TREND, F.DRAWDOWN_FROM_HIGH_PCT, dd,
                    f"{abs(dd):.1f}% below its trailing 12-month high"),
        ]
        scores = [ramp(dd, weak=DRAWDOWN_MILD, strong=DRAWDOWN_DEEP)]
        if pe is not None and pe > 0:
            # A dislocation is only a buying opportunity if the survivor is
            # cheap. Falling and still expensive is the bear case, not this one.
            scores.append(ramp(pe, weak=PE_FAIR, strong=PE_CHEAP))
            readings.append(
                Reading(Signal.PE_RATIO, "trailing_pe", pe,
                        f"still trades at {pe:.1f}x after the fall")
            )
        return gated_blend(*scores), tuple(readings)


class SectorLeadershipBull(DeterministicAgent):
    """Outperforming its own sector -- where relative strength shows up first."""

    horizon_days = 60

    def _assess(self, context: MarketContext):
        rs = self.peer(context, F.RELATIVE_STRENGTH_3M_PCT)
        own = self.feature(context, F.RETURN_3M_PCT)
        if rs is None:
            return None

        readings = [
            Reading(Signal.SECTOR_TREND, F.RELATIVE_STRENGTH_3M_PCT, rs,
                    f"{rs:+.1f}pp versus its sector over 3 months"),
        ]
        scores = [ramp(rs, weak=RS_FLAT, strong=RS_LEADING)]
        if own is not None:
            # Leading a sector that is itself falling is a weaker case than
            # leading one that is rising, so the absolute move qualifies it.
            scores.append(ramp(own, weak=_D("-10"), strong=_D("20")))
            readings.append(
                Reading(Signal.PRICE_TREND, F.RETURN_3M_PCT, own,
                        f"own 3-month return of {own:+.1f}%")
            )
        return gated_blend(*scores), tuple(readings)


class BalanceSheetBull(DeterministicAgent):
    """Low leverage leaves room to buy back stock, raise the payout, or absorb a shock."""

    horizon_days = 180

    def _assess(self, context: MarketContext):
        de = self.fundamental(context, "debt_to_equity")
        payout = self.fundamental(context, "payout_ratio")
        if de is None:
            return None

        readings = [
            Reading(Signal.DEBT_TO_EQUITY, "debt_to_equity", de,
                    f"debt/equity of {de / 100:.2f}x"),
        ]
        scores = [ramp(de, weak=DE_CONSERVATIVE, strong=DE_PRISTINE)]
        if payout is not None and payout > 0:
            scores.append(ramp(payout, weak=PAYOUT_STRETCHED, strong=PAYOUT_SAFE))
            readings.append(
                Reading(Signal.DIVIDEND, "payout_ratio", payout,
                        f"payout ratio of {payout * 100:.0f}% of earnings")
            )
        return gated_blend(*scores), tuple(readings)


# ══════════════════════════════════════════════════════════════════════
# Bears
# ══════════════════════════════════════════════════════════════════════

class ValuationRiskBear(DeterministicAgent):
    """Priced for perfection, so ordinary results are enough to de-rate it."""

    horizon_days = 90

    def _assess(self, context: MarketContext):
        pe = self.fundamental(context, "trailing_pe")
        roe = self.fundamental(context, "roe")
        if pe is None or pe <= 0:
            return None

        readings = [
            Reading(Signal.PE_RATIO, "trailing_pe", pe,
                    f"trades at {pe:.1f}x trailing earnings"),
        ]
        scores = [ramp(pe, weak=PE_RICH, strong=PE_EXTREME)]
        if roe is not None:
            # An expensive multiple is defensible on exceptional returns. The
            # short case is strongest when the price assumes quality the
            # returns don't show, so weak ROE amplifies it.
            scores.append(ramp(roe, weak=ROE_STRONG, strong=ROE_WEAK))
            readings.append(
                Reading(Signal.ROE, "roe", roe,
                        f"return on equity of {roe * 100:.1f}%")
            )
        return gated_blend(*scores), tuple(readings)


class MarginErosionBear(DeterministicAgent):
    """Returns decaying relative to sector peers -- a company-specific loss of edge."""

    horizon_days = 90

    def _assess(self, context: MarketContext):
        roe = self.fundamental(context, "roe")
        sector_roe = self.peer(context, F.SECTOR_MEDIAN_ROE)
        if roe is None:
            return None

        readings = [
            Reading(Signal.ROE, "roe", roe,
                    f"return on equity of {roe * 100:.1f}%"),
        ]
        scores = [ramp(roe, weak=ROE_POOR, strong=ROE_DIRE)]
        if sector_roe is not None and sector_roe != 0:
            # Relative to peers is the point: a 12% ROE is a problem in a
            # sector earning 30% and unremarkable in one earning 10%.
            gap = (roe - sector_roe) * _D("100")
            scores.append(ramp(gap, weak=_D("0"), strong=_D("-20")))
            readings.append(
                Reading(Signal.SECTOR_TREND, F.SECTOR_MEDIAN_ROE, sector_roe,
                        f"sector median ROE is {sector_roe * 100:.1f}%, a {gap:+.1f}pp gap")
            )
        return gated_blend(*scores), tuple(readings)


class DividendTrapBear(DeterministicAgent):
    """The yield is high because the market doubts the dividend, not as a gift."""

    horizon_days = 120

    def _assess(self, context: MarketContext):
        dy = self.fundamental(context, "dividend_yield")
        de = self.fundamental(context, "debt_to_equity")
        payout = self.fundamental(context, "payout_ratio")
        if dy is None or dy <= 0:
            return None

        readings = [
            Reading(Signal.DIVIDEND, "dividend_yield", dy,
                    f"dividend yield of {dy:.2f}%"),
        ]
        # A high yield alone is not a trap; the trap is a high yield the
        # company cannot fund. Payout coverage is the real signal, so it is
        # weighted in wherever available.
        scores = [ramp(dy, weak=YIELD_SUSPICIOUS, strong=YIELD_ALARMING)]
        if payout is not None and payout > 0:
            scores.append(ramp(payout, weak=PAYOUT_SAFE, strong=PAYOUT_STRETCHED))
            readings.append(
                Reading(Signal.DIVIDEND, "payout_ratio", payout,
                        f"payout ratio of {payout * 100:.0f}% of earnings")
            )
        if de is not None:
            scores.append(ramp(de, weak=DE_ELEVATED, strong=DE_DANGEROUS))
            readings.append(
                Reading(Signal.DEBT_TO_EQUITY, "debt_to_equity", de,
                        f"debt/equity of {de / 100:.2f}x")
            )
        return gated_blend(*scores), tuple(readings)


class TrendBreakBear(DeterministicAgent):
    """The uptrend has already rolled over; the first leg down is rarely the last."""

    horizon_days = 30

    def _assess(self, context: MarketContext):
        trend = self.feature(context, F.TREND_SPREAD_PCT)
        if trend is None:
            return None
        return (
            ramp(trend, weak=TREND_BROKEN, strong=TREND_COLLAPSED),
            (
                Reading(Signal.PRICE_TREND, F.TREND_SPREAD_PCT, trend,
                        f"50-day average sits {trend:+.1f}% vs the 200-day"),
            ),
        )


class CrowdingBear(DeterministicAgent):
    """Extended far above its own trend -- where positioning unwinds hurt most."""

    horizon_days = 30

    def _assess(self, context: MarketContext):
        extension = self.feature(context, F.EXTENSION_ABOVE_SMA200_PCT)
        pe = self.fundamental(context, "trailing_pe")
        if extension is None:
            return None

        readings = [
            Reading(Signal.PRICE_TREND, F.EXTENSION_ABOVE_SMA200_PCT, extension,
                    f"trades {extension:+.1f}% above its 200-day average"),
        ]
        scores = [ramp(extension, weak=EXTENSION_MILD, strong=EXTENSION_EXTREME)]
        if pe is not None and pe > 0:
            # Extended and cheap can keep running. Extended and expensive is
            # where an unwind has the furthest to fall.
            scores.append(ramp(pe, weak=PE_RICH, strong=PE_EXTREME))
            readings.append(
                Reading(Signal.PE_RATIO, "trailing_pe", pe,
                        f"trades at {pe:.1f}x trailing earnings")
            )
        return gated_blend(*scores), tuple(readings)


class SectorHeadwindBear(DeterministicAgent):
    """Lagging its own sector, so the problem is company-specific."""

    horizon_days = 60

    def _assess(self, context: MarketContext):
        rs = self.peer(context, F.RELATIVE_STRENGTH_3M_PCT)
        own = self.feature(context, F.RETURN_3M_PCT)
        if rs is None:
            return None

        readings = [
            Reading(Signal.SECTOR_TREND, F.RELATIVE_STRENGTH_3M_PCT, rs,
                    f"{rs:+.1f}pp versus its sector over 3 months"),
        ]
        scores = [ramp(rs, weak=RS_FLAT, strong=RS_LAGGING)]
        if own is not None:
            scores.append(ramp(own, weak=_D("10"), strong=_D("-20")))
            readings.append(
                Reading(Signal.PRICE_TREND, F.RETURN_3M_PCT, own,
                        f"own 3-month return of {own:+.1f}%")
            )
        return gated_blend(*scores), tuple(readings)


class LeverageBear(DeterministicAgent):
    """High leverage turns a normal downturn into a solvency conversation --
    and flatters the headline ROE while it lasts."""

    horizon_days = 120

    def _assess(self, context: MarketContext):
        de = self.fundamental(context, "debt_to_equity")
        roe = self.fundamental(context, "roe")
        if de is None:
            return None

        readings = [
            Reading(Signal.DEBT_TO_EQUITY, "debt_to_equity", de,
                    f"debt/equity of {de / 100:.2f}x"),
        ]
        scores = [ramp(de, weak=DE_ELEVATED, strong=DE_DANGEROUS)]
        if roe is not None and de > DE_ELEVATED:
            # The specific insight of this mandate: on a heavily levered
            # balance sheet a high ROE is arithmetic, not evidence of quality
            # -- the denominator is small because equity has been replaced
            # with debt. So a HIGH ROE here strengthens the short case.
            scores.append(ramp(roe, weak=ROE_WEAK, strong=ROE_STRONG))
            readings.append(
                Reading(Signal.ROE, "roe", roe,
                        f"ROE of {roe * 100:.1f}% is flattered by that leverage, "
                        f"not earned on it")
            )
        return gated_blend(*scores), tuple(readings)


# ══════════════════════════════════════════════════════════════════════
# Registry
# ══════════════════════════════════════════════════════════════════════

# Maps each computable mandate key to its implementation. The 6 keys absent
# from this table are the LLM and adversarial mandates; `build_all` asserts the
# split is exactly what config/roster.py declares, so adding a mandate without
# deciding which half it belongs to fails loudly instead of silently producing
# a 19-agent council.
_IMPLEMENTATIONS: dict[str, type[DeterministicAgent]] = {
    "bull-value": ValueBull,
    "bull-quality": QualityBull,
    "bull-income": IncomeBull,
    "bull-momentum": MomentumBull,
    "bull-reversion": ReversionBull,
    "bull-sector": SectorLeadershipBull,
    "bull-balance-sheet": BalanceSheetBull,
    "bear-valuation-risk": ValuationRiskBear,
    "bear-margin-erosion": MarginErosionBear,
    "bear-dividend-trap": DividendTrapBear,
    "bear-trend-break": TrendBreakBear,
    "bear-crowding": CrowdingBear,
    "bear-sector-headwind": SectorHeadwindBear,
    "bear-leverage": LeverageBear,
}

# The mandates that require a language model, listed explicitly rather than
# inferred as "whatever isn't implemented" -- otherwise a typo in a key above
# would quietly reclassify a quant agent as an LLM one.
LLM_MANDATE_KEYS: frozenset[str] = frozenset({
    "bull-growth", "bull-catalyst", "bull-contrarian",
    "bear-growth-stall", "bear-news-risk", "bear-devil",
})


def build_all() -> tuple[DeterministicAgent, ...]:
    """
    Instantiate every deterministic agent, in roster order.

    Verifies that the implemented set and the declared LLM set exactly
    partition the roster. A mandate that is in neither (or both) is a
    configuration error that would otherwise show up as a council quietly
    running with the wrong number of members.
    """
    implemented = set(_IMPLEMENTATIONS)
    declared = {m.key for m in roster.COUNCIL}

    unknown = implemented - declared
    if unknown:
        raise ValueError(
            f"deterministic implementations reference keys not in the roster: "
            f"{sorted(unknown)}"
        )
    overlap = implemented & LLM_MANDATE_KEYS
    if overlap:
        raise ValueError(
            f"mandates claimed by both the deterministic and LLM halves: "
            f"{sorted(overlap)}"
        )
    unassigned = declared - implemented - LLM_MANDATE_KEYS
    if unassigned:
        raise ValueError(
            f"roster mandates assigned to neither half: {sorted(unassigned)} "
            f"-- every mandate must be either implemented here or listed in "
            f"LLM_MANDATE_KEYS"
        )

    return tuple(
        _IMPLEMENTATIONS[m.key](m)
        for m in roster.COUNCIL
        if m.key in _IMPLEMENTATIONS
    )


def build(key: str) -> DeterministicAgent:
    if key not in _IMPLEMENTATIONS:
        raise KeyError(
            f"{key!r} has no deterministic implementation"
            + (" (it is an LLM mandate)" if key in LLM_MANDATE_KEYS else "")
        )
    return _IMPLEMENTATIONS[key](roster.by_key(key))
