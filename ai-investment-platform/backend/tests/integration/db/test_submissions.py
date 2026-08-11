"""
Tests for the submission API — the record of account.

Everything here guards a property a customer is paying for rather than an
implementation detail. A submissions table that merely stores rows is a
database; what makes it worth money is that the claimant cannot rewrite
history, cannot backdate, cannot delete a loser, and cannot see anyone else's
book. So those are the tests.

Built on real SQLite because the immutability guarantees live in database
triggers. A mocked connection would assert that our mock refuses updates,
which proves nothing about the thing shipping to a customer.
"""
import sqlite3
import uuid
from pathlib import Path

import pytest

from invest_platform.domain.enums import ScoreStatus
from invest_platform.services import submission_service as svc

SCHEMA = (
    Path(__file__).resolve().parents[3]
    / "src" / "invest_platform" / "infrastructure" / "db" / "schema.sql"
)


@pytest.fixture
def conn(tmp_path):
    c = sqlite3.connect(tmp_path / "t.db")
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA.read_text())
    c.execute(
        "INSERT INTO instruments (id, symbol, exchange, sector) "
        "VALUES ('inst-aapl', 'AAPL', 'NMS', 'Technology')"
    )
    # A rising series: 20 sessions, +1% each, so a LONG resolves as a hit and
    # a SHORT as a miss with no ambiguity about which is which.
    price = 100.0
    for day in range(1, 21):
        c.execute(
            "INSERT INTO price_bars (instrument_id, ts, interval, open, high, low, "
            " close, volume, source, ingested_at) "
            "VALUES ('inst-aapl', ?, '1d', ?, ?, ?, ?, 1000000, 'test', "
            "        '2026-03-21T00:00:00+00:00')",
            (f"2026-03-{day:02d}T00:00:00+00:00", price, price, price, price),
        )
        price *= 1.01
    c.commit()
    yield c
    c.close()


@pytest.fixture
def tenant(conn):
    t, _key = svc.create_tenant(conn, "Test Capital")
    return t


def _backdated(conn, tenant, *, direction="LONG", confidence=0.7, horizon=5,
               ts="2026-03-02T00:00:00+00:00", predictor="analyst"):
    """
    Insert a call with a past timestamp via SQL.

    Deliberately bypasses `submit()`, because `submit()` refuses to accept a
    timestamp at all — which is the behaviour under test elsewhere. Resolution
    needs a call with a future to resolve against, and only the database can
    manufacture one.
    """
    sub_id = f"sub-{uuid.uuid4().hex[:16]}"
    conn.execute(
        "INSERT INTO submissions (id, tenant_id, predictor, instrument_id,"
        " submitted_at, direction, confidence, horizon_days)"
        " VALUES (?,?,?,?,?,?,?,?)",
        (sub_id, tenant.id, predictor, "inst-aapl", ts, direction, confidence, horizon),
    )
    conn.commit()
    return sub_id


class TestTheClockIsOurs:
    def test_submit_takes_no_timestamp(self, conn, tenant):
        """
        The single most important property. A caller who can set `as_of` can
        wait for the outcome and then claim they called it — which would make
        every number this platform reports meaningless.
        """
        import inspect
        params = inspect.signature(svc.submit).parameters
        for forbidden in ("as_of", "submitted_at", "timestamp", "date"):
            assert forbidden not in params

    def test_server_stamps_the_submission(self, conn, tenant):
        from datetime import datetime, timezone
        before = datetime.now(timezone.utc)
        out = svc.submit(conn, tenant, predictor="a", symbol="AAPL",
                         direction="LONG", confidence=0.6, horizon_days=5)
        stamped = datetime.fromisoformat(out["submitted_at"])
        assert before <= stamped <= datetime.now(timezone.utc)


class TestImmutability:
    """These run against the triggers, not against application code."""

    @pytest.mark.parametrize("column,value", [
        ("direction", "SHORT"),
        ("confidence", 0.51),
        ("submitted_at", "2020-01-01T00:00:00+00:00"),
        ("horizon_days", 999),
        ("predictor", "someone else"),
        ("evidence", "[]"),
        ("tenant_id", "ten-someone-else"),
    ])
    def test_the_claim_cannot_be_edited(self, conn, tenant, column, value):
        sub_id = _backdated(conn, tenant)
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            conn.execute(f"UPDATE submissions SET {column} = ? WHERE id = ?",
                         (value, sub_id))

    def test_a_losing_call_cannot_be_deleted(self, conn, tenant):
        sub_id = _backdated(conn, tenant)
        with pytest.raises(sqlite3.IntegrityError, match="cannot be deleted"):
            conn.execute("DELETE FROM submissions WHERE id = ?", (sub_id,))

    def test_a_resolved_call_cannot_be_rescored(self, conn, tenant):
        """Otherwise a caller reruns scoring until a number they like appears."""
        _backdated(conn, tenant)
        svc.resolve_matured(conn, tenant)
        row = conn.execute(
            "SELECT id FROM submissions WHERE resolved_at IS NOT NULL"
        ).fetchone()
        with pytest.raises(sqlite3.IntegrityError, match="already resolved"):
            conn.execute(
                "UPDATE submissions SET directional_hit = 1, brier = 0.0 WHERE id = ?",
                (row["id"],),
            )


class TestTenantIsolation:
    def test_one_tenant_cannot_list_anothers_calls(self, conn):
        a, _ = svc.create_tenant(conn, "Firm A")
        b, _ = svc.create_tenant(conn, "Firm B")
        svc.submit(conn, a, predictor="a", symbol="AAPL",
                   direction="LONG", confidence=0.6, horizon_days=5)

        assert len(svc.list_submissions(conn, a)) == 1
        assert svc.list_submissions(conn, b) == []

    def test_one_tenant_cannot_resolve_anothers_calls(self, conn):
        a, _ = svc.create_tenant(conn, "Firm A")
        b, _ = svc.create_tenant(conn, "Firm B")
        _backdated(conn, a)

        assert svc.resolve_matured(conn, b)["examined"] == 0
        assert svc.resolve_matured(conn, a)["examined"] == 1

    def test_scorecard_is_scoped(self, conn):
        a, _ = svc.create_tenant(conn, "Firm A")
        b, _ = svc.create_tenant(conn, "Firm B")
        _backdated(conn, a)
        svc.resolve_matured(conn, a)

        assert svc.scorecard(conn, a)["scored"] == 1
        assert svc.scorecard(conn, b)["scored"] == 0

    def test_a_bad_key_authenticates_as_nobody(self, conn):
        svc.create_tenant(conn, "Firm A")
        assert svc.authenticate(conn, "sk_live_wrong") is None
        assert svc.authenticate(conn, None) is None
        assert svc.authenticate(conn, "") is None

    def test_the_raw_key_is_never_stored(self, conn):
        _t, key = svc.create_tenant(conn, "Firm A")
        stored = conn.execute("SELECT api_key_hash FROM tenants").fetchone()[0]
        assert key not in stored
        assert svc.authenticate(conn, key) is not None


class TestValidation:
    @pytest.mark.parametrize("confidence", [0.49, 0.0, 1.01, -1])
    def test_confidence_outside_the_band_is_rejected(self, conn, tenant, confidence):
        """Below 0.5 is the opposite call stated badly, not a weak one."""
        with pytest.raises(svc.SubmissionError, match="confidence"):
            svc.submit(conn, tenant, predictor="a", symbol="AAPL",
                       direction="LONG", confidence=confidence, horizon_days=5)

    def test_unknown_symbol_is_rejected(self, conn, tenant):
        with pytest.raises(svc.SubmissionError, match="unknown symbol"):
            svc.submit(conn, tenant, predictor="a", symbol="NOTREAL",
                       direction="LONG", confidence=0.6, horizon_days=5)

    def test_unattributed_calls_are_rejected(self, conn, tenant):
        with pytest.raises(svc.SubmissionError, match="predictor"):
            svc.submit(conn, tenant, predictor="   ", symbol="AAPL",
                       direction="LONG", confidence=0.6, horizon_days=5)

    def test_bad_direction_is_rejected(self, conn, tenant):
        with pytest.raises(svc.SubmissionError, match="direction"):
            svc.submit(conn, tenant, predictor="a", symbol="AAPL",
                       direction="MAYBE", confidence=0.6, horizon_days=5)


class TestResolution:
    def test_a_correct_long_on_a_rising_series_is_a_hit(self, conn, tenant):
        _backdated(conn, tenant, direction="LONG", confidence=0.8)
        svc.resolve_matured(conn, tenant)
        row = svc.list_submissions(conn, tenant)[0]
        assert row["score_status"] == ScoreStatus.AVAILABLE.value
        assert row["directional_hit"] is True
        assert row["forward_return_pct"] > 0
        # Brier against an 0.8 claim that came good.
        assert row["brier"] == pytest.approx((0.8 - 1.0) ** 2)

    def test_a_short_on_a_rising_series_is_a_miss(self, conn, tenant):
        _backdated(conn, tenant, direction="SHORT", confidence=0.8)
        svc.resolve_matured(conn, tenant)
        row = svc.list_submissions(conn, tenant)[0]
        assert row["directional_hit"] is False
        assert row["brier"] == pytest.approx((0.8 - 0.0) ** 2)

    def test_an_immature_call_stays_pending_rather_than_scoring_early(self, conn, tenant):
        """
        Scoring a 30-session call on 3 sessions of evidence would measure a
        different horizon than the one claimed, and would reward whichever
        side the first few days happened to favour.
        """
        _backdated(conn, tenant, horizon=500, ts="2026-03-18T00:00:00+00:00")
        stats = svc.resolve_matured(conn, tenant)
        assert stats["still_pending"] == 1
        assert stats["resolved"] == 0
        assert svc.list_submissions(conn, tenant)[0]["resolved_at"] is None

    def test_resolution_is_idempotent(self, conn, tenant):
        _backdated(conn, tenant)
        assert svc.resolve_matured(conn, tenant)["resolved"] == 1
        assert svc.resolve_matured(conn, tenant)["resolved"] == 0

    def test_horizon_counts_trading_sessions_not_calendar_days(self, conn, tenant):
        """
        The seeded series has one bar per calendar day for 20 days, so a
        5-session horizon must consume exactly 5 bars and report 5 elapsed.
        """
        _backdated(conn, tenant, horizon=5, ts="2026-03-02T00:00:00+00:00")
        svc.resolve_matured(conn, tenant)
        assert svc.list_submissions(conn, tenant)[0]["sessions_elapsed"] == 5


class TestScorecard:
    def test_reports_confidence_alongside_accuracy(self, conn, tenant):
        """
        The gap between the two is the finding. An analyst who is 55% right
        while claiming 90% certainty has a different, worse problem than one
        who is 55% right and says so.
        """
        for _ in range(4):
            _backdated(conn, tenant, direction="LONG", confidence=0.9)
        _backdated(conn, tenant, direction="SHORT", confidence=0.9)
        svc.resolve_matured(conn, tenant)

        card = svc.scorecard(conn, tenant)
        assert card["scored"] == 5
        assert card["accuracy"] == pytest.approx(0.8)
        assert card["stated_confidence"] == pytest.approx(0.9)
        assert card["overconfidence"] == pytest.approx(0.1)

    def test_reports_the_always_long_baseline(self, conn, tenant):
        """
        Accuracy without it is unfalsifiable: on a series that only rises,
        every long is 'right' and the number means nothing on its own.
        """
        _backdated(conn, tenant, direction="LONG")
        svc.resolve_matured(conn, tenant)
        card = svc.scorecard(conn, tenant)
        assert card["baseline_accuracy"] == pytest.approx(1.0)
        assert card["edge_vs_baseline"] == pytest.approx(0.0)

    def test_separates_predictors(self, conn, tenant):
        _backdated(conn, tenant, predictor="good", direction="LONG")
        _backdated(conn, tenant, predictor="bad", direction="SHORT")
        svc.resolve_matured(conn, tenant)

        by_name = {r["predictor"]: r for r in svc.scorecard(conn, tenant)["by_predictor"]}
        assert by_name["good"]["accuracy"] == 1.0
        assert by_name["bad"]["accuracy"] == 0.0

    def test_says_so_rather_than_inventing_a_number(self, conn, tenant):
        card = svc.scorecard(conn, tenant)
        assert card["scored"] == 0
        assert card["accuracy"] is None
        assert "resolve" in card["note"]


class TestSelfHealingScores:
    """
    The read path resolves matured calls before reporting.

    Without this, a scorecard's accuracy silently means "as of whenever a
    scheduled job last ran" — and a number whose meaning depends on cron is
    exactly what this platform exists not to produce.
    """

    def test_the_api_resolves_before_reporting(self, conn, tenant, monkeypatch):
        from invest_platform.api import main

        _backdated(conn, tenant, direction="LONG")
        assert svc.scorecard(conn, tenant)["scored"] == 0  # nothing resolved yet

        monkeypatch.setattr(main, "database_is_readonly", lambda: False)
        main._refresh_scores(conn, tenant)

        assert svc.scorecard(conn, tenant)["scored"] == 1

    def test_a_read_only_database_is_left_alone(self, conn, tenant, monkeypatch):
        """
        The deployed dashboard serves a read-only snapshot. Attempting a write
        there would turn a working page into a 500 — and there are no
        submissions in it to resolve anyway.
        """
        from invest_platform.api import main

        _backdated(conn, tenant, direction="LONG")
        monkeypatch.setattr(main, "database_is_readonly", lambda: True)
        main._refresh_scores(conn, tenant)

        assert svc.scorecard(conn, tenant)["scored"] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM submissions WHERE resolved_at IS NOT NULL"
        ).fetchone()[0] == 0

    def test_resolving_on_read_is_scoped_to_the_caller(self, conn, monkeypatch):
        """A read by one tenant must not resolve another's book."""
        from invest_platform.api import main

        a, _ = svc.create_tenant(conn, "Firm A")
        b, _ = svc.create_tenant(conn, "Firm B")
        _backdated(conn, a, direction="LONG")
        _backdated(conn, b, direction="LONG")

        monkeypatch.setattr(main, "database_is_readonly", lambda: False)
        main._refresh_scores(conn, a)

        assert svc.scorecard(conn, a)["scored"] == 1
        assert svc.scorecard(conn, b)["scored"] == 0
