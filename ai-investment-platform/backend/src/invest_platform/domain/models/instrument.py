"""
Instrument -- a pure domain model.

ARCHITECTURE.md's one non-negotiable rule (section 4): `domain/` may not
import from `infrastructure/`, `api/`, or `services/`. This file has zero
I/O and zero framework dependencies, on purpose -- it's just a description
of "what an instrument is." That means it's trivially unit-testable with no
database, and it's the one piece of this Phase 0 skeleton that won't need
to change when the project moves to Postgres later: only the storage
underneath it changes, not the shape of the thing itself.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Instrument:
    id: str  # UUID4 string, assigned when the instrument row is first created
    symbol: str
    exchange: str
    instrument_type: str = "EQUITY"
    currency: str = "USD"
    sector: str | None = None
    industry: str | None = None
    is_active: bool = True
    listed_at: date | None = None
    delisted_at: date | None = None
