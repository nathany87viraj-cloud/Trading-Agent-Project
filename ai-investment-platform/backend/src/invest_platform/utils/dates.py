"""
Calendar-window date math.

Exists because two unrelated layers need the same answer to "what date is N
whole months before this one": the yfinance adapter, to build the start of
the range it requests, and the read queries, to build the `ts >= ?` bound
the dashboard filters on. If those two ever disagree the dashboard silently
shows a different window than the one that was ingested, so there is one
implementation and it takes its anchor as an argument -- which also makes it
testable without freezing the clock.

Pure standard library, no I/O, so it is safe for anything to import.
"""
from __future__ import annotations

from datetime import date, timedelta


def months_before(anchor: date, months: int) -> date:
    """
    `anchor` shifted back by `months` whole calendar months.

    The day of month is preserved where it exists and clamped to the target
    month's last day where it doesn't -- so one month before March 31 is
    February 28 (or 29 in a leap year), not an invalid date. Naive
    `anchor.replace(month=...)` raises ValueError on exactly those days,
    which would turn the last three days of most months into a crash.
    """
    if months < 0:
        raise ValueError(f"months must be >= 0, got {months}")

    total = (anchor.year * 12 + anchor.month - 1) - months
    year, month = divmod(total, 12)
    month += 1
    # Day 1 of the following month, minus one day, is the last day of `month`.
    next_month_first = date(year + month // 12, month % 12 + 1, 1)
    last_day = (next_month_first - timedelta(days=1)).day
    return date(year, month, min(anchor.day, last_day))
