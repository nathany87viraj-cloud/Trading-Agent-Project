"""
Massive (formerly Polygon.io) market data adapter.

Implements the same shape as `yfinance_adapter.fetch_daily_bars` -- a plain
list of `Bar` dicts -- plus `fetch_intraday_bars`, which yfinance cannot
usefully provide. That symmetry is the point: nothing above this file knows
which provider produced a bar, so the two coexist rather than one replacing
the other.

Why both providers, rather than a migration
───────────────────────────────────────────
They are good at different things and the project needs both:

    Yahoo     50 years of daily bars, free. Nothing here matches that;
              Massive's free tier reaches back 2 years.
    Massive   minute bars with real depth, a consolidated tape across all
              major exchanges rather than one venue, and flat-file bulk
              access if this ever goes past a handful of names.

So: Yahoo for the long-horizon daily archive, Massive for intraday. Reaching
for one to do the other's job is how you end up with 2 years of history or
30 days of minute bars.

Adjustment, and a genuine inconsistency between the two
──────────────────────────────────────────────────────
This adapter requests split-adjusted bars, so `close` is already adjusted and
`adj_close` carries the same value. yfinance's adapter reports a RAW close
plus a separate `adj_close`. The two providers therefore disagree about what
`close` means across a split, and a naive comparison of a Massive bar to a
yfinance bar for the same pre-split day will differ by the split factor.

That is tolerable only because the two are used over different horizons --
intraday windows measured in hours rather than years, where splits are rare
-- and because every consumer that does arithmetic on price uses one series
at a time. It is written down here rather than discovered later from a chart
with a cliff in it.

Stdlib only, deliberately
─────────────────────────
`urllib.request` rather than `requests`, so this module imports on a machine
that has not installed the `[ingest]` extra. The yfinance adapter imports
pandas at module scope and therefore cannot; keeping this one dependency-free
means its pagination and retry logic is testable anywhere.

Credentials: set `MASSIVE_API_KEY` (or `POLYGON_API_KEY`, still honoured
since the rebrand is recent and existing keys carry that name).
"""
from __future__ import annotations

import json
import os
import re
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, TypedDict

from invest_platform.utils.dates import months_before

# The rebrand to Massive did not move the API surface; polygon.io is still the
# host that answers, and existing keys keep working. Kept as a constant so the
# day it does move is a one-line change.
BASE_URL = "https://api.polygon.io"

# Free tier allows 5 calls/minute. Rather than sleep 12s between every request
# unconditionally -- which would make a paid key needlessly slow -- back off
# only when the server actually says to.
#
# Six attempts at 13s covers 78 seconds, comfortably past the 60-second window
# the quota refills on. An earlier value of four (52s) sat just under it, and
# duly failed three symbols of twenty on the first full run: enough patience to
# look correct in testing, not enough to finish the job.
MAX_RETRIES = 6
BACKOFF_SECONDS = 13.0

# Massive caps a page at 50,000 aggregates. Asking for the maximum minimises
# the number of round trips, which matters most on the rate-limited free tier.
PAGE_LIMIT = 50_000


class Bar(TypedDict):
    ts: str  # ISO-8601, UTC
    open: float
    high: float
    low: float
    close: float
    adj_close: float | None
    volume: int | None


class MassiveError(RuntimeError):
    """A provider or credential problem, distinct from a caller mistake."""


# ── intervals ────────────────────────────────────────────────────────────
#
# Callers speak in the same vocabulary the `price_bars.interval` column
# stores, so an ingest script never has to translate. Massive's own
# multiplier/timespan pair is this adapter's private business.
_INTERVALS: dict[str, tuple[int, str]] = {
    "1m": (1, "minute"),
    "5m": (5, "minute"),
    "15m": (15, "minute"),
    "30m": (30, "minute"),
    "1h": (1, "hour"),
    "1d": (1, "day"),
}


# Share classes are punctuated differently by provider: Yahoo writes BRK-B,
# Massive writes BRK.B. The universe is stored in Yahoo's spelling because
# that is where the daily archive came from, so translate on the way out.
#
# This matters more than a formatting nit because of HOW it fails: Massive
# answers an unknown ticker with HTTP 200 and an empty result set, so BRK-B
# silently produced zero bars while every other symbol worked. A wrong ticker
# should look like a missing stock, not like a quiet market.
#
# Narrow on purpose -- only a trailing single letter after a hyphen. Broader
# rules would mangle legitimate hyphenated symbols.
_CLASS_SUFFIX = re.compile(r"^([A-Z]+)-([A-Z])$")


def to_provider_symbol(symbol: str) -> str:
    """Universe spelling (BRK-B) to Massive's (BRK.B)."""
    upper = symbol.strip().upper()
    match = _CLASS_SUFFIX.match(upper)
    return f"{match.group(1)}.{match.group(2)}" if match else upper


def _resolve_interval(interval: str) -> tuple[int, str]:
    try:
        return _INTERVALS[interval]
    except KeyError:
        raise ValueError(
            f"interval must be one of {', '.join(sorted(_INTERVALS))} — got {interval!r}"
        ) from None


def api_key() -> str:
    key = os.environ.get("MASSIVE_API_KEY") or os.environ.get("POLYGON_API_KEY")
    if not key:
        raise MassiveError(
            "No API key. Set MASSIVE_API_KEY (or POLYGON_API_KEY) — get a free "
            "one at https://massive.com. This adapter never falls back to a "
            "different provider: silently returning Yahoo data where Massive "
            "was asked for would make the source of a bar unknowable."
        )
    return key


# ── HTTP ─────────────────────────────────────────────────────────────────

def _ssl_context() -> "ssl.SSLContext":
    """
    A TLS context that trusts a real CA bundle.

    Python installed from python.org on macOS does not read the system
    keychain; it expects `Install Certificates.command` to have been run, and
    when it has not, every HTTPS request through `urllib` fails with
    CERTIFICATE_VERIFY_FAILED. `requests` sidesteps this by bundling certifi,
    which is why yfinance works on the same machine where this would not --
    an inconsistency that looks like "the new adapter is broken" rather than
    "this Python has no trust store".

    certifi is a soft dependency: used when present (it always is here, pulled
    in by requests via yfinance), with the system context as the fallback so
    this module still imports and runs with nothing installed.
    """
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def _default_get(url: str, key: str) -> tuple[int, dict[str, Any]]:
    """
    One GET. Returns (status, parsed body).

    The key rides in the Authorization header rather than the query string:
    a URL ends up in logs, shell history, and exception messages, and a
    credential should not.
    """
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=60, context=_ssl_context()) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        body: dict[str, Any] = {}
        try:
            body = json.loads(exc.read().decode())
        except Exception:
            pass
        return exc.code, body
    except urllib.error.URLError as exc:
        # Surface the trust-store case with the fix, rather than a stack trace
        # ending in _ssl.c that reads as a code bug.
        if "CERTIFICATE_VERIFY_FAILED" in str(exc.reason):
            raise MassiveError(
                "TLS certificate verification failed. This Python has no usable "
                "CA bundle — on macOS, run:\n"
                "  /Applications/Python 3.12/Install Certificates.command\n"
                "or install certifi into the venv: pip install certifi"
            ) from exc
        raise MassiveError(f"Could not reach Massive: {exc.reason}") from exc


# Injectable so the retry and pagination logic below can be exercised without
# a key or a network. Signature: (url, key) -> (status, body).
Getter = Callable[[str, str], tuple[int, dict[str, Any]]]


def _get_with_retry(url: str, key: str, getter: Getter, sleep=time.sleep) -> dict[str, Any]:
    for attempt in range(MAX_RETRIES):
        status, body = getter(url, key)
        if status == 200:
            return body
        if status == 429:
            # The free tier's 5/min is hit constantly during a backfill, so
            # this is an expected condition rather than an error path.
            if attempt == MAX_RETRIES - 1:
                break
            sleep(BACKOFF_SECONDS)
            continue
        if status in (401, 403):
            raise MassiveError(
                f"Massive rejected the credential (HTTP {status}). Check "
                f"MASSIVE_API_KEY, and that your plan covers this endpoint."
            )
        raise MassiveError(
            f"Massive returned HTTP {status}: {body.get('error') or body.get('message') or body}"
        )
    raise MassiveError(
        f"Rate limited by Massive after {MAX_RETRIES} attempts. The free tier "
        f"allows 5 calls/minute; a wide backfill needs the paid tier or patience."
    )


def _paginate(url: str, key: str, getter: Getter, sleep=time.sleep) -> list[dict[str, Any]]:
    """Follow `next_url` until exhausted, collecting `results`."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    while url:
        if url in seen:
            # A provider bug that returned its own URL as `next_url` would
            # otherwise spin forever against a rate-limited endpoint.
            raise MassiveError(f"pagination loop: {url} repeated")
        seen.add(url)
        body = _get_with_retry(url, key, getter, sleep)
        out.extend(body.get("results") or [])
        nxt = body.get("next_url")
        # next_url comes back without credentials; the header supplies them
        # again on the next hop, so it is passed through unchanged.
        url = nxt or ""
    return out


# ── bars ─────────────────────────────────────────────────────────────────

def _to_bar(row: dict[str, Any]) -> Bar | None:
    """
    One aggregate to a `Bar`, or None if it is unusable.

    Dropped rather than defaulted: a bar missing its close is not a bar with a
    close of zero, and letting one through would put a 100% drawdown into
    every feature computed across it.
    """
    for field in ("t", "o", "h", "l", "c"):
        if row.get(field) is None:
            return None
    ts = datetime.fromtimestamp(row["t"] / 1000, tz=timezone.utc)
    close = float(row["c"])
    return Bar(
        ts=ts.isoformat(),
        open=float(row["o"]),
        high=float(row["h"]),
        low=float(row["l"]),
        close=close,
        # Already adjusted -- see the module docstring. Carrying the same value
        # rather than None so a consumer that prefers adj_close still gets a
        # correct series instead of a hole.
        adj_close=close,
        volume=int(row["v"]) if row.get("v") is not None else None,
    )


def _fetch_range(
    symbol: str,
    interval: str,
    start: date,
    end: date,
    *,
    getter: Getter | None = None,
    key: str | None = None,
    sleep=time.sleep,
) -> list[Bar]:
    multiplier, timespan = _resolve_interval(interval)
    key = key or api_key()
    getter = getter or _default_get

    path = (
        f"/v2/aggs/ticker/{urllib.parse.quote(to_provider_symbol(symbol))}"
        f"/range/{multiplier}/{timespan}/{start.isoformat()}/{end.isoformat()}"
    )
    query = urllib.parse.urlencode({
        "adjusted": "true",
        "sort": "asc",
        "limit": PAGE_LIMIT,
    })
    rows = _paginate(f"{BASE_URL}{path}?{query}", key, getter, sleep)

    bars = [b for b in (_to_bar(r) for r in rows) if b is not None]
    # Sorted defensively: `sort=asc` is requested, but every feature downstream
    # assumes chronological order and a silently reversed series would produce
    # plausible-looking nonsense rather than an error.
    bars.sort(key=lambda b: b["ts"])
    return bars


def fetch_daily_bars(
    symbol: str, months: int = 23, *,
    getter: Getter | None = None, key: str | None = None, sleep=time.sleep,
) -> list[Bar]:
    """
    Daily OHLCV for `symbol`, matching `yfinance_adapter.fetch_daily_bars`.

    Present for interface parity rather than because it should be the default
    source of daily bars: the free tier reaches back 2 years against Yahoo's
    50. Useful when you want one provider's adjustment convention across both
    intervals, or when Yahoo's unofficial scraper breaks.
    """
    if months < 1:
        raise ValueError(f"months must be >= 1, got {months}")
    today = date.today()
    return _fetch_range(
        symbol, "1d", months_before(today, months), today,
        getter=getter, key=key, sleep=sleep,
    )


def fetch_intraday_bars(
    symbol: str, interval: str = "5m", days: int = 30, *,
    getter: Getter | None = None, key: str | None = None, sleep=time.sleep,
) -> list[Bar]:
    """
    Intraday OHLCV for `symbol` over the last `days` calendar days.

    This is the function that does not exist on the yfinance side in any
    usable form -- Yahoo caps 5-minute history at roughly a month, which is
    too little to evaluate an intraday signal against.

    Calendar days, not sessions: the caller is choosing how far back to reach,
    and translating that into sessions would require a market calendar this
    layer has no business owning. The provider returns only real sessions, so
    weekends and holidays cost nothing but a wider date range.
    """
    if days < 1:
        raise ValueError(f"days must be >= 1, got {days}")
    _resolve_interval(interval)  # fail on a bad interval before any I/O
    today = date.today()
    return _fetch_range(
        symbol, interval, today - timedelta(days=days), today,
        getter=getter, key=key, sleep=sleep,
    )
