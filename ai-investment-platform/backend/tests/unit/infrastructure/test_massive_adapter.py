"""
Tests for the Massive (Polygon) adapter.

The HTTP layer is injected, so everything here runs with no key and no
network. That is deliberate: the parts of an adapter that actually break in
production are pagination, rate-limit backoff, and malformed rows — none of
which a live smoke test against a healthy API will ever exercise, and all of
which are cheap to drive with a fake.

What is NOT covered here is whether the real endpoint returns the shape this
file assumes. `backend/scripts/smoke_massive.py` checks that against a live
key; these tests check that we handle the documented shape correctly.
"""
from datetime import datetime, timezone

import pytest

from invest_platform.infrastructure.market_data import massive_adapter as ma


def _row(ts_ms: int, close: float = 100.0, volume: int = 1_000) -> dict:
    return {"t": ts_ms, "o": close, "h": close + 1, "l": close - 1, "c": close,
            "v": volume, "vw": close, "n": 42}


def _fake(pages: list[dict], record: list | None = None):
    """A getter returning canned pages in order, optionally recording URLs."""
    calls = {"i": 0}

    def getter(url, key):
        if record is not None:
            record.append(url)
        page = pages[min(calls["i"], len(pages) - 1)]
        calls["i"] += 1
        return page.get("status", 200), page
    return getter


class TestIntervals:
    def test_known_intervals_map_to_provider_vocabulary(self):
        assert ma._resolve_interval("5m") == (5, "minute")
        assert ma._resolve_interval("1h") == (1, "hour")
        assert ma._resolve_interval("1d") == (1, "day")

    def test_an_unknown_interval_fails_before_any_request(self):
        """
        Catching it here rather than as a provider 400 keeps the error
        actionable, and costs nothing on the rate-limited free tier.
        """
        sent = []
        with pytest.raises(ValueError, match="interval must be one of"):
            ma.fetch_intraday_bars("AAPL", interval="7s", getter=_fake([{}], sent), key="k")
        assert sent == []


class TestBarConversion:
    def test_millisecond_timestamps_become_utc_iso(self):
        ms = int(datetime(2026, 3, 2, 14, 30, tzinfo=timezone.utc).timestamp() * 1000)
        bar = ma._to_bar(_row(ms))
        assert bar["ts"] == "2026-03-02T14:30:00+00:00"

    def test_adjusted_close_mirrors_close(self):
        """
        We request adjusted bars, so there is no separate raw close. Carrying
        the same value rather than None means a consumer preferring adj_close
        gets a correct series instead of a hole.
        """
        bar = ma._to_bar(_row(1_700_000_000_000, close=214.5))
        assert bar["close"] == 214.5
        assert bar["adj_close"] == 214.5

    @pytest.mark.parametrize("missing", ["t", "o", "h", "l", "c"])
    def test_a_row_missing_a_price_is_dropped_not_defaulted(self, missing):
        """
        A bar with no close is not a bar with a close of zero. Defaulting one
        would write a 100% drawdown into every feature computed across it.
        """
        row = _row(1_700_000_000_000)
        row[missing] = None
        assert ma._to_bar(row) is None

    def test_missing_volume_is_tolerated(self):
        row = _row(1_700_000_000_000)
        row["v"] = None
        assert ma._to_bar(row)["volume"] is None


class TestPagination:
    def test_follows_next_url_until_exhausted(self):
        pages = [
            {"results": [_row(1_000)], "next_url": "https://api.polygon.io/p2"},
            {"results": [_row(2_000)], "next_url": "https://api.polygon.io/p3"},
            {"results": [_row(3_000)]},
        ]
        rows = ma._paginate("https://api.polygon.io/p1", "k", _fake(pages))
        assert len(rows) == 3

    def test_a_self_referential_next_url_raises_rather_than_spinning(self):
        """A provider bug should surface as an error, not a hung backfill."""
        page = {"results": [_row(1_000)], "next_url": "https://api.polygon.io/same"}
        with pytest.raises(ma.MassiveError, match="pagination loop"):
            ma._paginate("https://api.polygon.io/same", "k", _fake([page]))

    def test_an_empty_result_set_is_not_an_error(self):
        """A symbol with no bars in the window is a fact, not a failure."""
        assert ma._paginate("https://api.polygon.io/p", "k", _fake([{"results": []}])) == []


class TestRateLimiting:
    def test_a_429_is_retried_rather_than_raised(self):
        """
        The free tier's 5 calls/minute means 429 is an expected condition
        during a backfill, not an exceptional one.
        """
        slept = []
        pages = [{"status": 429}, {"status": 429}, {"results": [_row(1_000)]}]
        rows = ma._paginate("https://api.polygon.io/p", "k", _fake(pages), sleep=slept.append)
        assert len(rows) == 1
        assert slept == [ma.BACKOFF_SECONDS, ma.BACKOFF_SECONDS]

    def test_persistent_rate_limiting_eventually_gives_up_with_advice(self):
        with pytest.raises(ma.MassiveError, match="5 calls/minute"):
            ma._paginate("https://api.polygon.io/p", "k",
                         _fake([{"status": 429}]), sleep=lambda _s: None)

    @pytest.mark.parametrize("status", [401, 403])
    def test_a_bad_credential_fails_immediately(self, status):
        """Retrying a rejected key wastes a minute to arrive at the same place."""
        slept = []
        with pytest.raises(ma.MassiveError, match="credential"):
            ma._paginate("https://api.polygon.io/p", "k",
                         _fake([{"status": status}]), sleep=slept.append)
        assert slept == []


class TestRequestShape:
    def test_requests_adjusted_ascending_bars(self):
        sent = []
        ma.fetch_intraday_bars("aapl", interval="5m", days=5,
                               getter=_fake([{"results": []}], sent), key="k")
        url = sent[0]
        assert "/v2/aggs/ticker/AAPL/range/5/minute/" in url  # symbol upper-cased
        assert "adjusted=true" in url
        assert "sort=asc" in url

    def test_bars_come_back_chronological_even_if_the_provider_reorders(self):
        """
        Every feature downstream assumes chronological order; a silently
        reversed series produces plausible nonsense rather than an error.
        """
        pages = [{"results": [_row(3_000), _row(1_000), _row(2_000)]}]
        bars = ma.fetch_intraday_bars("AAPL", getter=_fake(pages), key="k")
        assert [b["ts"] for b in bars] == sorted(b["ts"] for b in bars)


class TestCredentials:
    def test_a_missing_key_raises_rather_than_falling_back(self, monkeypatch):
        """
        Silently serving Yahoo data where Massive was asked for would make the
        provenance of a bar unknowable, which is the one thing this project
        cannot tolerate.
        """
        monkeypatch.delenv("MASSIVE_API_KEY", raising=False)
        monkeypatch.delenv("POLYGON_API_KEY", raising=False)
        with pytest.raises(ma.MassiveError, match="No API key"):
            ma.api_key()

    def test_the_legacy_polygon_variable_still_works(self, monkeypatch):
        """The rebrand is recent; existing keys are named POLYGON_API_KEY."""
        monkeypatch.delenv("MASSIVE_API_KEY", raising=False)
        monkeypatch.setenv("POLYGON_API_KEY", "legacy-key")
        assert ma.api_key() == "legacy-key"

    def test_the_key_is_not_placed_in_the_url(self):
        """A URL reaches logs, shell history, and exception text. A key should not."""
        sent = []
        ma.fetch_intraday_bars("AAPL", getter=_fake([{"results": []}], sent),
                               key="sk_secret_value")
        assert "sk_secret_value" not in sent[0]


class TestInterfaceParity:
    def test_returns_the_same_bar_shape_as_the_yfinance_adapter(self):
        """
        The whole reason both providers can coexist. If these diverge, the
        ingest scripts and every feature above them have to start caring which
        provider produced a bar.
        """
        bars = ma.fetch_intraday_bars(
            "AAPL", getter=_fake([{"results": [_row(1_700_000_000_000)]}]), key="k")
        assert set(bars[0]) == {"ts", "open", "high", "low", "close", "adj_close", "volume"}

    def test_rejects_a_nonsense_window(self):
        with pytest.raises(ValueError, match="days must be >= 1"):
            ma.fetch_intraday_bars("AAPL", days=0, key="k")
        with pytest.raises(ValueError, match="months must be >= 1"):
            ma.fetch_daily_bars("AAPL", months=0, key="k")


class TestTransportFailures:
    """
    Network-layer failures that arrive as URLError rather than a status code.
    Worth translating because the raw traceback ends inside _ssl.c and reads
    as a bug in this code rather than a machine configuration problem.
    """

    @staticmethod
    def _urlopen_raising(monkeypatch, exc):
        import urllib.request

        def boom(*_args, **_kwargs):
            raise exc
        monkeypatch.setattr(urllib.request, "urlopen", boom)

    def test_a_missing_trust_store_explains_the_fix(self, monkeypatch):
        """
        python.org's macOS build ships no usable CA bundle until
        Install Certificates.command is run, so urllib fails where requests
        (and therefore yfinance) succeeds on the same machine. That asymmetry
        reads as "the new adapter is broken" unless the error says otherwise.
        """
        import urllib.error
        self._urlopen_raising(monkeypatch, urllib.error.URLError(
            "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed"))

        with pytest.raises(ma.MassiveError, match="Install Certificates|certifi"):
            ma._default_get("https://api.polygon.io/x", "k")

    def test_other_network_errors_are_wrapped_not_leaked(self, monkeypatch):
        import urllib.error
        self._urlopen_raising(
            monkeypatch, urllib.error.URLError("Name or service not known"))

        with pytest.raises(ma.MassiveError, match="Could not reach Massive"):
            ma._default_get("https://api.polygon.io/x", "k")


class TestEnvFileDiscovery:
    """
    'The repo root' is ambiguous: the Python package root and the git root are
    different directories here, and a key written to the wrong one produced a
    'no API key' error that was true and useless.
    """

    def test_finds_a_dotenv_in_either_root(self, tmp_path):
        from invest_platform.config import env_file

        package_root, git_root = tmp_path / "pkg", tmp_path
        package_root.mkdir()

        assert env_file.find_env_file((package_root, git_root)) is None

        (git_root / ".env").write_text("A=1\n")
        assert env_file.find_env_file((package_root, git_root)) == git_root / ".env"

        # Nearest wins when both exist, so a project-local file beats the top.
        (package_root / ".env").write_text("A=2\n")
        assert env_file.find_env_file((package_root, git_root)) == package_root / ".env"


class TestSymbolTranslation:
    """
    Yahoo writes BRK-B, Massive writes BRK.B. The universe is stored in
    Yahoo's spelling because that is where the daily archive came from.

    Worth a test because of how it fails: Massive answers an unknown ticker
    with HTTP 200 and an empty result set, so the wrong spelling looks like a
    stock that simply did not trade — which is exactly what happened to BRK-B
    on the first full ingest while every other symbol worked.
    """

    @pytest.mark.parametrize("universe,provider", [
        ("BRK-B", "BRK.B"),
        ("brk-b", "BRK.B"),      # case-normalised on the way through
        ("AAPL", "AAPL"),        # untouched
        ("BRK.B", "BRK.B"),      # already provider-spelled
    ])
    def test_class_suffixes_are_translated(self, universe, provider):
        assert ma.to_provider_symbol(universe) == provider

    @pytest.mark.parametrize("symbol", ["ABC-DEF", "A-BC", "SOME-THING"])
    def test_other_hyphens_are_left_alone(self, symbol):
        """
        Narrow on purpose — only a trailing single letter. A broader rule
        would mangle legitimate hyphenated symbols into unknown tickers,
        reintroducing the same silent-empty failure it exists to prevent.
        """
        assert ma.to_provider_symbol(symbol) == symbol

    def test_the_translated_symbol_reaches_the_request(self):
        sent = []
        ma.fetch_intraday_bars("BRK-B", getter=_fake([{"results": []}], sent), key="k")
        assert "/ticker/BRK.B/" in sent[0]


class TestRetryBudget:
    def test_patience_exceeds_the_free_tier_refill_window(self):
        """
        The free tier's quota refills on a 60-second window. An earlier budget
        of 4 attempts x 13s = 52s sat just under it and failed three symbols
        of twenty on the first real run — enough patience to pass a test, not
        enough to finish the job.
        """
        assert ma.MAX_RETRIES * ma.BACKOFF_SECONDS > 60
