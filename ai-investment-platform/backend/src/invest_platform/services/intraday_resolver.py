"""
Resolving an intraday call against what the session actually did.

`domain/scoring/predictive.py` resolves in whole trading days: it compares the
close at the call to the close N sessions later. For a 2pm intraday call that
answers the wrong question. The claim was about *this session* — that price
would reach a target before hitting a stop, and if it did neither, that the
position closes at the bell. Grading it against tomorrow's close measures
something the agent never said.

This walks the 5-minute bars forward from the call to the closing bell and
reports which happened first.

The intrabar problem, and why the answer is pessimistic
──────────────────────────────────────────────────────
A 5-minute bar records a high and a low, not the order they occurred in. When
one bar's range spans BOTH the target and the stop, the data cannot say which
was touched first — and the choice is worth a great deal, because assuming the
favourable one turns every violent bar into a win.

This resolves those bars as STOP. Not because it is likelier, but because it
is the assumption that cannot flatter the result: a strategy that survives
pessimistic intrabar handling is genuinely surviving, while one that only
works under optimistic handling is measuring a coin it flipped itself. The
count of ambiguous bars is reported so the size of the assumption stays
visible rather than buried.

Resolving to finer bars would settle many of these — the archive holds
1-minute data — and that is a real improvement available later. It does not
remove the problem, only shrinks it: a 1-minute bar has the same ambiguity.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any

from invest_platform.domain.enums import Direction
from invest_platform.domain.intraday_levels import ExitLevels
from invest_platform.domain.models.market_context import PriceBar
from invest_platform.utils.sessions import is_regular_session, session_date


class Outcome(str, Enum):
    TARGET = "TARGET"                # reached the profit target
    STOP = "STOP"                    # hit the stop first
    SESSION_CLOSE = "SESSION_CLOSE"  # neither; flat at the bell
    NO_DATA = "NO_DATA"              # no bars after the call


@dataclass(frozen=True)
class Resolution:
    """What happened to one call, and how much of it was assumed."""

    outcome: Outcome
    exit_price: Decimal | None
    exit_at: datetime | None
    return_pct: Decimal | None
    bars_held: int
    # Bars whose range covered target AND stop, resolved pessimistically.
    ambiguous_bars: int

    @property
    def is_win(self) -> bool | None:
        """
        True for a target, False for a stop, None at the bell.

        A session-close exit is deliberately not a win or a loss: it is a call
        that did not resolve, and folding it into either bucket would either
        reward or punish the agent for the clock running out.
        """
        if self.outcome == Outcome.TARGET:
            return True
        if self.outcome == Outcome.STOP:
            return False
        return None

    def as_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome.value,
            "exit_price": float(self.exit_price) if self.exit_price is not None else None,
            "exit_at": self.exit_at.isoformat() if self.exit_at else None,
            "return_pct": float(self.return_pct) if self.return_pct is not None else None,
            "bars_held": self.bars_held,
            "ambiguous_bars": self.ambiguous_bars,
            "is_win": self.is_win,
        }


def _touched(bar: PriceBar, levels: ExitLevels) -> tuple[bool, bool]:
    """(target touched, stop touched) within this bar's range."""
    if levels.direction == Direction.LONG:
        return bar.high >= levels.target, bar.low <= levels.stop
    return bar.low <= levels.target, bar.high >= levels.stop


def _return_pct(levels: ExitLevels, exit_price: Decimal) -> Decimal:
    """Signed return on the position, so a profitable short is positive."""
    move = (exit_price - levels.entry) / levels.entry * Decimal("100")
    return move if levels.direction == Direction.LONG else -move


def resolve(
    levels: ExitLevels,
    bars: tuple[PriceBar, ...],
    as_of: datetime,
) -> Resolution:
    """
    Walk `bars` forward from `as_of` to the session close.

    Only bars strictly after `as_of` count: the bar containing the decision is
    excluded, because part of it had already happened when the call was made
    and using its full range would let the trade exit on a price that was in
    the past.
    """
    forward = tuple(
        b for b in sorted(bars, key=lambda b: b.ts)
        if b.ts > as_of
        and is_regular_session(b.ts)
        and session_date(b.ts) == session_date(as_of)
    )
    if not forward:
        return Resolution(Outcome.NO_DATA, None, None, None, 0, 0)

    ambiguous = 0
    for held, bar in enumerate(forward, start=1):
        hit_target, hit_stop = _touched(bar, levels)

        if hit_target and hit_stop:
            # The bar spans both and cannot say which came first. Resolved
            # against the position; see the module docstring.
            ambiguous += 1
            return Resolution(
                Outcome.STOP, levels.stop, bar.ts,
                _return_pct(levels, levels.stop), held, ambiguous,
            )
        if hit_target:
            return Resolution(
                Outcome.TARGET, levels.target, bar.ts,
                _return_pct(levels, levels.target), held, ambiguous,
            )
        if hit_stop:
            return Resolution(
                Outcome.STOP, levels.stop, bar.ts,
                _return_pct(levels, levels.stop), held, ambiguous,
            )

    # Neither level reached: the position is closed at the bell, which is what
    # an intraday call means. Exit at the last close, not the target.
    last = forward[-1]
    return Resolution(
        Outcome.SESSION_CLOSE, last.close, last.ts,
        _return_pct(levels, last.close), len(forward), ambiguous,
    )


def load_session_bars(
    conn: sqlite3.Connection, instrument_id: str, as_of: datetime, interval: str = "5m"
) -> tuple[PriceBar, ...]:
    """
    Regular-hours bars for the session containing `as_of`.

    Gated on the session date rather than a time window so a call near the
    close does not silently pull in the next morning's bars.
    """
    day = session_date(as_of)
    rows = conn.execute(
        """
        SELECT ts, open, high, low, close, volume
        FROM price_bars
        WHERE instrument_id = ? AND interval = ?
        ORDER BY ts
        """,
        (instrument_id, interval),
    ).fetchall()
    return tuple(
        PriceBar(
            ts=datetime.fromisoformat(r["ts"]),
            open=Decimal(str(r["open"])), high=Decimal(str(r["high"])),
            low=Decimal(str(r["low"])), close=Decimal(str(r["close"])),
            volume=r["volume"],
        )
        for r in rows
        if session_date(datetime.fromisoformat(r["ts"])) == day
        and is_regular_session(datetime.fromisoformat(r["ts"]))
    )
