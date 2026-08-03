"""
Tests for the backtest engine.

The property that matters most is the one a passing backtest cannot show you:
that nothing after the as-of date reached the agent. A leak does not raise —
it produces a *better* leaderboard, which is the worst failure mode a tool
like this can have. So the eligibility guard and the point-in-time slicing get
direct tests rather than being trusted.
"""
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

from invest_platform.agents.deterministic import build
from invest_platform.domain.enums import Signal
from invest_platform.services import backtest_service as bt
from invest_platform.domain.models.market_context import PriceBar

NOW = datetime(2026, 7, 30, tzinfo=timezone.utc)


def series(closes, *, sector="Technology", symbol="TEST", iid="i1"):
    start = NOW - timedelta(days=len(closes))
    bars = tuple(
        PriceBar(
            ts=start + timedelta(days=i),
            open=Decimal(c), high=Decimal(c), low=Decimal(c), close=Decimal(c),
        )
        for i, c in enumerate(closes)
    )
    return bt._Series(instrument_id=iid, symbol=symbol, sector=sector, bars=bars)


class TestEligibility:
    def test_only_price_derived_agents_are_eligible(self) -> None:
        for agent in bt.backtestable_agents():
            assert set(agent.mandate.primary_signals) <= bt.PRICE_DERIVED, agent.key

    def test_exactly_the_four_price_only_lenses(self) -> None:
        assert {a.key for a in bt.backtestable_agents()} == {
            "bull-momentum", "bull-sector", "bear-trend-break", "bear-sector-headwind",
        }

    @pytest.mark.parametrize(
        "key", ["bull-value", "bull-quality", "bear-leverage", "bear-dividend-trap"]
    )
    def test_fundamentals_agents_are_refused(self, key: str) -> None:
        """
        The guard that keeps the leaderboard honest. Backtesting these would
        feed a 2026 snapshot to a 2025 decision and score *better* for it.
        """
        with pytest.raises(ValueError, match="cannot be backtested"):
            bt.assert_backtestable(build(key))

    def test_refusal_names_the_offending_signals(self) -> None:
        with pytest.raises(ValueError, match="PE_RATIO"):
            bt.assert_backtestable(build("bull-value"))

    def test_run_rejects_an_ineligible_agent_passed_explicitly(self) -> None:
        """The guard must sit in run_backtest, not only in the default set."""
        with pytest.raises(ValueError, match="cannot be backtested"):
            bt.run_backtest(None, agents=[build("bull-value")], persist=False)

    def test_price_derived_is_exactly_trend_and_sector(self) -> None:
        assert bt.PRICE_DERIVED == {Signal.PRICE_TREND, Signal.SECTOR_TREND}


class TestForwardReturn:
    def test_measures_from_the_as_of_close_forward(self) -> None:
        s = series([str(100 + i) for i in range(10)])
        # close at pos 0 is 100, at pos 5 is 105 -> +5%
        value, elapsed = s.forward_return_pct(0, 5)
        assert value == pytest.approx(5.0)
        assert elapsed == 5

    def test_returns_none_when_the_horizon_runs_past_the_archive(self) -> None:
        """
        The PENDING case. Scoring over whatever happens to be left would
        silently measure a shorter horizon than the agent stated.
        """
        s = series([str(100 + i) for i in range(10)])
        value, elapsed = s.forward_return_pct(7, 30)
        assert value is None
        assert elapsed == 2

    def test_elapsed_is_reported_even_when_unresolvable(self) -> None:
        s = series([str(100 + i) for i in range(10)])
        assert s.forward_return_pct(9, 5)[1] == 0

    def test_handles_a_fall(self) -> None:
        s = series(["100", "95", "90"])
        assert s.forward_return_pct(0, 2)[0] == pytest.approx(-10.0)


class TestPointInTime:
    def test_upto_never_includes_a_future_bar(self) -> None:
        s = series([str(100 + i) for i in range(50)])
        for pos in (0, 10, 49):
            sliced = s.upto(pos)
            assert len(sliced) == pos + 1
            assert max(b.ts for b in sliced) == s.bars[pos].ts

    def test_features_at_an_early_date_cannot_see_later_prices(self) -> None:
        """
        The core guarantee. A 200-day average computed at bar 250 must not move
        when bars 251+ exist — if it does, the slice is leaking.
        """
        from invest_platform.agents import features as F

        full = series([str(100 + i) for i in range(400)])
        truncated = series([str(100 + i) for i in range(251)])
        assert F.compute_technical_features(full.upto(250)) == \
               F.compute_technical_features(truncated.upto(250))

    def test_peer_stats_exclude_the_instrument_itself(self) -> None:
        """
        A sector benchmark containing the name being measured against it damps
        exactly the relative signal the sector agents look for.
        """
        rising = series([str(100 + i * 2) for i in range(300)], symbol="A", iid="a")
        flat_a = series(["100"] * 300, symbol="B", iid="b")
        flat_b = series(["100"] * 300, symbol="C", iid="c")
        date_key = rising.bars[299].ts.date().isoformat()

        stats = bt._peer_stats(rising, [rising, flat_a, flat_b], date_key, Decimal("40"))
        # Peers are flat, so the sector return must be 0 — if the rising target
        # leaked into its own benchmark this would be positive.
        assert stats["sector_return_3m_pct"] == Decimal("0")
        assert stats["relative_strength_3m_pct"] == Decimal("40")

    def test_peer_stats_ignore_other_sectors(self) -> None:
        target = series(["100"] * 300, symbol="A", iid="a", sector="Technology")
        other = series([str(100 + i) for i in range(300)], symbol="X", iid="x",
                       sector="Energy")
        date_key = target.bars[299].ts.date().isoformat()
        assert bt._peer_stats(target, [target, other], date_key, Decimal("0")) == {}

    def test_no_peers_yields_no_sector_stats(self) -> None:
        """A sole member of a sector has nothing to be relative to."""
        solo = series(["100"] * 300, iid="only")
        date_key = solo.bars[299].ts.date().isoformat()
        assert bt._peer_stats(solo, [solo], date_key, Decimal("0")) == {}
