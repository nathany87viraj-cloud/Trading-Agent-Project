"""
Tests for market_context.py -- specifically the look-ahead-bias guard,
which is the single most important behavior in this file
(ARCHITECTURE.md section 1.4). Every test that constructs a "bad" object
is checking that the violation is caught at construction time, not
discovered later in a backtest that quietly earns fake returns.
"""
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from invest_platform.domain.models.market_context import MarketContext, NewsSummary, PriceBar

AS_OF = datetime(2026, 7, 29, 12, 0, tzinfo=timezone.utc)


def _bar(ts: datetime, close: str = "100") -> PriceBar:
    return PriceBar(ts=ts, open=Decimal(close), high=Decimal(close), low=Decimal(close), close=Decimal(close))


class TestTimezoneRequirement:
    def test_naive_as_of_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="timezone-aware"):
            MarketContext(as_of=datetime(2026, 7, 29), instrument_id="i1", symbol="AAPL")

    def test_naive_price_bar_ts_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="timezone-aware"):
            PriceBar(
                ts=datetime(2026, 7, 29),
                open=Decimal("1"),
                high=Decimal("1"),
                low=Decimal("1"),
                close=Decimal("1"),
            )


class TestLookAheadGuard:
    def test_price_bar_before_as_of_is_allowed(self) -> None:
        ctx = MarketContext(
            as_of=AS_OF,
            instrument_id="i1",
            symbol="AAPL",
            price_bars=(_bar(AS_OF - timedelta(days=1)),),
        )
        assert ctx.has_price_history

    def test_price_bar_exactly_at_as_of_is_allowed(self) -> None:
        ctx = MarketContext(
            as_of=AS_OF, instrument_id="i1", symbol="AAPL", price_bars=(_bar(AS_OF),)
        )
        assert ctx.latest_bar is not None
        assert ctx.latest_bar.ts == AS_OF

    def test_price_bar_after_as_of_raises(self) -> None:
        future_bar = _bar(AS_OF + timedelta(days=1))
        with pytest.raises(ValueError, match="look-ahead violation"):
            MarketContext(
                as_of=AS_OF, instrument_id="i1", symbol="AAPL", price_bars=(future_bar,)
            )

    def test_news_ingested_after_as_of_raises(self) -> None:
        future_news = NewsSummary(
            headline="future scoop",
            published_at=AS_OF - timedelta(hours=1),
            ingested_at=AS_OF + timedelta(hours=1),
        )
        with pytest.raises(ValueError, match="look-ahead violation"):
            MarketContext(as_of=AS_OF, instrument_id="i1", symbol="AAPL", news=(future_news,))

    def test_news_ingested_before_as_of_is_allowed(self) -> None:
        past_news = NewsSummary(
            headline="old news",
            published_at=AS_OF - timedelta(days=2),
            ingested_at=AS_OF - timedelta(days=1),
        )
        ctx = MarketContext(as_of=AS_OF, instrument_id="i1", symbol="AAPL", news=(past_news,))
        assert len(ctx.news) == 1

    def test_fundamentals_without_reported_at_raises(self) -> None:
        with pytest.raises(ValueError, match="fundamentals_reported_at"):
            MarketContext(
                as_of=AS_OF,
                instrument_id="i1",
                symbol="AAPL",
                fundamentals={"eps": 1.5},
            )

    def test_fundamentals_reported_after_as_of_raises(self) -> None:
        with pytest.raises(ValueError, match="look-ahead violation"):
            MarketContext(
                as_of=AS_OF,
                instrument_id="i1",
                symbol="AAPL",
                fundamentals={"eps": 1.5},
                fundamentals_reported_at=AS_OF + timedelta(days=1),
            )

    def test_fundamentals_reported_before_as_of_is_allowed(self) -> None:
        ctx = MarketContext(
            as_of=AS_OF,
            instrument_id="i1",
            symbol="AAPL",
            fundamentals={"eps": 1.5},
            fundamentals_reported_at=AS_OF - timedelta(days=30),
        )
        assert ctx.fundamentals == {"eps": 1.5}


class TestConvenienceProperties:
    def test_empty_context_has_no_price_history(self) -> None:
        ctx = MarketContext(as_of=AS_OF, instrument_id="i1", symbol="AAPL")
        assert not ctx.has_price_history
        assert ctx.latest_bar is None

    def test_latest_bar_picks_the_most_recent(self) -> None:
        older = _bar(AS_OF - timedelta(days=2), close="90")
        newer = _bar(AS_OF - timedelta(days=1), close="95")
        ctx = MarketContext(
            as_of=AS_OF, instrument_id="i1", symbol="AAPL", price_bars=(older, newer)
        )
        assert ctx.latest_bar == newer
