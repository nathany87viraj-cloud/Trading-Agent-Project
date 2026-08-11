"""
Which part of the trading day a bar belongs to.

Intraday data arrives with extended hours included, and on a normal day that
is the majority of it: for the twenty-name universe, 59% of 5-minute bars fall
outside the regular session, at a median volume 86x thinner than the bars
inside it. Those prints are real, but they are not the same instrument in any
statistical sense -- wide spreads, sparse trades, and prices that routinely
fail to survive the open.

Left unfiltered they poison exactly the features an intraday council needs:
a VWAP dominated by 3,000-share prints, an "opening range" that starts at 4am
rather than 9:30, and an exit price quoted off a bar nobody could have traded.

Why zoneinfo rather than a fixed UTC window
───────────────────────────────────────────
The obvious implementation -- treat 13:30-20:00 UTC as the session -- is
correct for about eight months a year. US equity hours are defined in New
York local time, so the UTC window shifts by an hour across daylight saving:
09:30 ET is 13:30 UTC in summer and 14:30 UTC in winter. A fixed window
silently mislabels every bar for a third of the year, which is worse than
having no filter at all because it looks like it is working.

`zoneinfo` is stdlib, so this costs nothing.

Not handled here: exchange holidays and early closes (the day after
Thanksgiving, Christmas Eve). A half-day is labelled as a full session, and
its afternoon simply contains no bars. That is benign for feature computation
-- absent bars are absent either way -- and fixing it properly needs an
exchange calendar, which is a dependency this does not yet earn.
"""
from __future__ import annotations

from datetime import datetime, time
from zoneinfo import ZoneInfo

EXCHANGE_TZ = ZoneInfo("America/New_York")

# US equity regular session, in exchange local time.
REGULAR_OPEN = time(9, 30)
REGULAR_CLOSE = time(16, 0)

# Pre-market opens at 4:00 and after-hours runs to 20:00 ET on most venues.
PREMARKET_OPEN = time(4, 0)
AFTERHOURS_CLOSE = time(20, 0)


def _local(ts: str | datetime) -> datetime:
    dt = datetime.fromisoformat(ts) if isinstance(ts, str) else ts
    if dt.tzinfo is None:
        raise ValueError(
            f"timestamp must be timezone-aware to place it in a session, got {ts!r}"
        )
    return dt.astimezone(EXCHANGE_TZ)


def session_of(ts: str | datetime) -> str:
    """`'regular'`, `'premarket'`, `'afterhours'`, or `'closed'`."""
    local = _local(ts)
    if local.weekday() >= 5:
        return "closed"
    clock = local.time()
    if REGULAR_OPEN <= clock < REGULAR_CLOSE:
        return "regular"
    if PREMARKET_OPEN <= clock < REGULAR_OPEN:
        return "premarket"
    if REGULAR_CLOSE <= clock < AFTERHOURS_CLOSE:
        return "afterhours"
    return "closed"


def is_regular_session(ts: str | datetime) -> bool:
    """
    True for bars inside 09:30-16:00 New York, on a weekday.

    The default filter for anything computing an intraday feature. Opt out
    deliberately -- for gap analysis, say -- rather than by forgetting.
    """
    return session_of(ts) == "regular"


def session_date(ts: str | datetime) -> str:
    """
    The exchange-local calendar date, as ISO.

    Not the same as the UTC date, and the difference is not cosmetic: a 20:30
    UTC bar is still the afternoon of the *previous* day in New York during
    winter. Grouping intraday bars by UTC date would split one session across
    two buckets and merge parts of two sessions into one.
    """
    return _local(ts).date().isoformat()
