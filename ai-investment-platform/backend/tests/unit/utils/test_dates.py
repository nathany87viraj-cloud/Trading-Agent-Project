"""
Tests for utils/dates.py.

The interesting cases are all end-of-month: the naive implementation
(`anchor.replace(month=...)`) raises ValueError whenever the target month is
shorter than the anchor's day, which silently makes the last few days of most
months a crash rather than a wrong answer. Every clamp case below is one that
would fail that way.
"""
from datetime import date

import pytest

from invest_platform.utils.dates import months_before


class TestMonthsBefore:
    def test_same_day_of_month_when_it_exists(self) -> None:
        assert months_before(date(2026, 7, 30), 23) == date(2024, 8, 30)

    def test_zero_months_is_identity(self) -> None:
        assert months_before(date(2026, 7, 30), 0) == date(2026, 7, 30)

    @pytest.mark.parametrize(
        ("anchor", "months", "expected"),
        [
            # 23 months is the window the platform ingests.
            (date(2026, 7, 31), 23, date(2024, 8, 31)),
            (date(2026, 1, 15), 23, date(2024, 2, 15)),
            (date(2026, 12, 31), 23, date(2025, 1, 31)),
            # Crossing a year boundary backwards.
            (date(2026, 2, 10), 3, date(2025, 11, 10)),
            (date(2026, 1, 1), 1, date(2025, 12, 1)),
            (date(2026, 1, 1), 12, date(2025, 1, 1)),
        ],
    )
    def test_whole_month_shifts(self, anchor: date, months: int, expected: date) -> None:
        assert months_before(anchor, months) == expected

    @pytest.mark.parametrize(
        ("anchor", "months", "expected"),
        [
            # 31st -> a 30-day month.
            (date(2026, 5, 31), 1, date(2026, 4, 30)),
            (date(2026, 7, 31), 2, date(2026, 5, 31)),
            # 31st -> February, non-leap and leap.
            (date(2026, 3, 31), 1, date(2026, 2, 28)),
            (date(2024, 3, 31), 1, date(2024, 2, 29)),
            # 30th -> February.
            (date(2026, 3, 30), 1, date(2026, 2, 28)),
            # Feb 29 in a leap year -> a non-leap February.
            (date(2024, 2, 29), 12, date(2023, 2, 28)),
        ],
    )
    def test_clamps_to_last_day_of_short_target_month(
        self, anchor: date, months: int, expected: date
    ) -> None:
        assert months_before(anchor, months) == expected

    def test_result_is_always_a_valid_date_across_a_full_year(self) -> None:
        """
        Brute-force guard: every day of a leap year, shifted back by every
        window the API accepts, must produce a real date. This is the check
        that would have caught the naive implementation immediately.
        """
        day = date(2024, 1, 1)
        while day.year == 2024:
            for months in (1, 2, 3, 6, 12, 23, 24, 60):
                got = months_before(day, months)
                assert got <= day
                # The shift is whole months, so the target month is exact and
                # only the day may have been clamped downward.
                assert (day.year - got.year) * 12 + (day.month - got.month) == months
                assert got.day <= day.day
            day = date.fromordinal(day.toordinal() + 1)

    def test_rejects_negative_months(self) -> None:
        with pytest.raises(ValueError, match="must be >= 0"):
            months_before(date(2026, 7, 30), -1)
