"""
MarketContext -- the point-in-time bundle of everything an agent is
allowed to see when it analyzes one instrument in one cycle.

ARCHITECTURE.md section 1.4 calls look-ahead bias "the #1 reason hobby
quant projects produce fake results" and treats it as a *schema-level*
concern: every fact has an event time (when it happened) and a knowledge
time (when the system could first have known it), and anything gated on
event time instead of knowledge time will let future information leak into
a decision, making backtests lie. Section 5.1 (`ResearchService`) makes
`as_of` a mandatory parameter of context assembly for exactly this reason.

This file is the domain-layer half of that rule: `MarketContext` is
immutable, requires a timezone-aware `as_of`, and its `__post_init__`
actively checks that nothing inside it -- no price bar, no news item --
carries a knowledge time later than `as_of`. `ResearchService` (a later
milestone, since it needs a real repository to query) is where the *data*
gets filtered; this class is the second line of defense, catching a
leak even if the repository that built it got the filter wrong. Both
matter: the repository is where a bug would happen, and this is what
turns that bug into an immediate, loud failure instead of a silently
inflated backtest.

`price_bars`, `fundamentals`, and `news` are `Phase 0`-appropriate:
`price_bars` is populated by the yfinance adapter today; `fundamentals`
and `news` are typed and validated here even though nothing ingests them
yet (see docs/PHASE0_NOTES.md's "natural next steps"). Defining the shape
now, ahead of the infrastructure that fills it in, means adding that
infrastructure later is additive -- it doesn't require redesigning
`MarketContext` or anything that already consumes it.

Zero I/O, zero external imports -- everything here is standard library
only, per `domain/`'s one rule (ARCHITECTURE.md section 4).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal


def _require_tz_aware(value: datetime, *, field_name: str) -> None:
    if value.tzinfo is None:
        raise ValueError(
            f"{field_name} must be timezone-aware (e.g. datetime.now(timezone.utc)) "
            f"-- point-in-time comparisons are meaningless without a timezone."
        )


@dataclass(frozen=True)
class PriceBar:
    """
    One OHLCV bar, shaped to match `infrastructure/db/schema.sql`'s
    `price_bars` table (event time and knowledge time are the same field
    here: daily price bars don't get restated after the fact, per
    docs/PHASE0_NOTES.md, unlike fundamentals or news).
    """

    ts: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    adj_close: Decimal | None = None
    volume: int | None = None

    def __post_init__(self) -> None:
        _require_tz_aware(self.ts, field_name="PriceBar.ts")


@dataclass(frozen=True)
class NewsSummary:
    """
    A single news item as an agent would see it -- deliberately thin
    (headline + sentiment, not full body text) since this is what gets
    passed into an LLM prompt, not a full-text store.

    `published_at` is event time (when the article happened);
    `ingested_at` is knowledge time (when this system first saw it). They
    can differ significantly for e.g. an overnight wire story ingested the
    next morning, and it's `ingested_at` that must be checked against
    `as_of`, never `published_at` -- ARCHITECTURE.md section 1.4's
    distinction, applied here.
    """

    headline: str
    published_at: datetime
    ingested_at: datetime
    sentiment: Decimal | None = None

    def __post_init__(self) -> None:
        _require_tz_aware(self.published_at, field_name="NewsSummary.published_at")
        _require_tz_aware(self.ingested_at, field_name="NewsSummary.ingested_at")


@dataclass(frozen=True)
class MarketContext:
    """
    Everything one agent may look at for one instrument in one cycle,
    assembled once per instrument per cycle and shared across all 20
    agents (ARCHITECTURE.md section 5.1) -- not fetched independently by
    each agent. That sharing is what makes cross-agent comparison
    meaningful: every agent that sees this object saw the exact same
    facts, as of the exact same moment.

    `fundamentals` and `fundamentals_reported_at` are split into two
    fields, mirroring the bitemporal `fundamentals` table this will
    eventually be backed by (`period_end` vs. `reported_at`,
    ARCHITECTURE.md section 7.1): the raw figures live in `fundamentals`,
    and `fundamentals_reported_at` is the knowledge-time timestamp that
    gets checked against `as_of`. Both are `None` until that table and its
    ingestion pipeline exist.
    """

    as_of: datetime
    instrument_id: str
    symbol: str
    price_bars: tuple[PriceBar, ...] = field(default_factory=tuple)
    technical_features: dict[str, Decimal] = field(default_factory=dict)
    fundamentals: dict[str, object] | None = None
    fundamentals_reported_at: datetime | None = None
    news: tuple[NewsSummary, ...] = field(default_factory=tuple)
    peer_stats: dict[str, Decimal] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_tz_aware(self.as_of, field_name="MarketContext.as_of")

        for bar in self.price_bars:
            if bar.ts > self.as_of:
                raise ValueError(
                    f"look-ahead violation: PriceBar.ts={bar.ts.isoformat()} is after "
                    f"MarketContext.as_of={self.as_of.isoformat()} -- a price bar from "
                    f"the future must never enter a MarketContext (ARCHITECTURE.md 1.4)."
                )

        for item in self.news:
            if item.ingested_at > self.as_of:
                raise ValueError(
                    f"look-ahead violation: NewsSummary.ingested_at="
                    f"{item.ingested_at.isoformat()} is after MarketContext.as_of="
                    f"{self.as_of.isoformat()} -- news this system had not yet ingested "
                    f"must never enter a MarketContext (ARCHITECTURE.md 1.4)."
                )

        if self.fundamentals is not None:
            if self.fundamentals_reported_at is None:
                raise ValueError(
                    "fundamentals is set but fundamentals_reported_at is None -- "
                    "fundamentals without a knowledge-time timestamp can't be "
                    "checked for look-ahead and must not be attached to a "
                    "MarketContext (ARCHITECTURE.md 1.4)."
                )
            _require_tz_aware(
                self.fundamentals_reported_at, field_name="MarketContext.fundamentals_reported_at"
            )
            if self.fundamentals_reported_at > self.as_of:
                raise ValueError(
                    f"look-ahead violation: fundamentals_reported_at="
                    f"{self.fundamentals_reported_at.isoformat()} is after "
                    f"MarketContext.as_of={self.as_of.isoformat()} -- fundamentals not "
                    f"yet reported as of this cycle must never enter a MarketContext "
                    f"(ARCHITECTURE.md 1.4)."
                )

    @property
    def has_price_history(self) -> bool:
        return len(self.price_bars) > 0

    @property
    def latest_bar(self) -> PriceBar | None:
        if not self.price_bars:
            return None
        return max(self.price_bars, key=lambda bar: bar.ts)
