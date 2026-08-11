"""
Tests for session classification.

The DST cases are the point. A fixed 13:30-20:00 UTC window is correct for
roughly eight months a year and silently wrong for the rest — which is worse
than no filter, because it looks like it works.
"""
import pytest

from invest_platform.utils.sessions import (
    is_regular_session,
    session_date,
    session_of,
)


class TestDaylightSaving:
    """09:30 New York is 13:30 UTC in summer and 14:30 UTC in winter."""

    def test_summer_open_is_1330_utc(self):
        assert is_regular_session("2026-07-15T13:30:00+00:00")
        assert not is_regular_session("2026-07-15T13:25:00+00:00")

    def test_winter_open_is_1430_utc(self):
        assert is_regular_session("2026-01-15T14:30:00+00:00")
        assert not is_regular_session("2026-01-15T14:25:00+00:00")

    def test_a_fixed_utc_window_would_get_winter_wrong(self):
        """
        The bug this module exists to prevent, stated as a test: 13:45 UTC in
        January is 08:45 ET — pre-market — even though it falls inside the
        summer session window.
        """
        assert session_of("2026-01-15T13:45:00+00:00") == "premarket"
        assert session_of("2026-07-15T13:45:00+00:00") == "regular"

    def test_summer_close_is_2000_utc(self):
        assert is_regular_session("2026-07-15T19:55:00+00:00")
        assert not is_regular_session("2026-07-15T20:00:00+00:00")


class TestClassification:
    @pytest.mark.parametrize("ts,expected", [
        ("2026-07-15T08:00:00+00:00", "premarket"),    # 04:00 ET
        ("2026-07-15T13:29:00+00:00", "premarket"),    # 09:29 ET
        ("2026-07-15T13:30:00+00:00", "regular"),      # 09:30 ET
        ("2026-07-15T19:59:00+00:00", "regular"),      # 15:59 ET
        ("2026-07-15T20:00:00+00:00", "afterhours"),   # 16:00 ET
        ("2026-07-15T23:59:00+00:00", "afterhours"),   # 19:59 ET
        ("2026-07-16T00:00:00+00:00", "closed"),       # 20:00 ET
        ("2026-07-16T03:00:00+00:00", "closed"),       # 23:00 ET
    ])
    def test_boundaries(self, ts, expected):
        assert session_of(ts) == expected

    def test_weekends_are_closed_whatever_the_clock_says(self):
        # 2026-07-18 is a Saturday; 13:45 UTC would be mid-session on a weekday.
        assert session_of("2026-07-18T13:45:00+00:00") == "closed"
        assert not is_regular_session("2026-07-18T13:45:00+00:00")

    def test_a_naive_timestamp_is_rejected(self):
        """
        Guessing a timezone here would produce a plausible answer that is
        wrong for a quarter of the day.
        """
        with pytest.raises(ValueError, match="timezone-aware"):
            session_of("2026-07-15T13:45:00")


class TestSessionDate:
    def test_uses_exchange_local_date_not_utc(self):
        """
        A 00:30 UTC bar in winter is the previous afternoon in New York.
        Grouping by UTC date would split one session across two buckets.
        """
        assert session_date("2026-01-16T00:30:00+00:00") == "2026-01-15"

    def test_matches_utc_date_mid_session(self):
        assert session_date("2026-07-15T18:00:00+00:00") == "2026-07-15"
