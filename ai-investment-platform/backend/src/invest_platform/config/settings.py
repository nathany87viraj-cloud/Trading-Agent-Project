"""
Phase 0 settings.

Later phases (see docs/ARCHITECTURE.md) replace this with pydantic-settings
reading from environment variables / a .env file, because by then there's a
real API, a worker process, and secrets (LLM API keys, DB credentials) to
manage. Right now there's exactly one thing worth configuring -- where the
SQLite file lives -- so plain Python is enough. No need to add a dependency
to solve a one-variable problem.
"""
import os
from pathlib import Path

# This file lives at backend/src/invest_platform/config/settings.py.
# parents[0] = config, [1] = invest_platform, [2] = src, [3] = backend
BACKEND_DIR = Path(__file__).resolve().parents[3]

# INVEST_DATA_DIR points the app at a different database directory — used by
# the deployed dashboard, which reads a committed snapshot rather than the
# working database. A relative value resolves against BACKEND_DIR rather than
# the process's cwd, because a serverless host's cwd is not something this code
# should have to guess.
_configured = os.environ.get("INVEST_DATA_DIR")
if _configured:
    _candidate = Path(_configured)
    DATA_DIR = _candidate if _candidate.is_absolute() else BACKEND_DIR / _candidate
else:
    DATA_DIR = BACKEND_DIR / "data"

DB_PATH = DATA_DIR / "platform.db"

# Serverless hosts (Vercel, Lambda) mount the deployment read-only, so an
# unconditional mkdir would raise OSError at import and take the whole app down
# before it serves a single request. The directory only needs creating on a
# machine that ingests, and on those it is writable — so failing to create it is
# not an error worth propagating.
try:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
except OSError:
    pass


def database_is_readonly() -> bool:
    """
    Whether the database must be opened without write access.

    Auto-detected from the filesystem rather than configured, so the same code
    runs locally and on a serverless host with no environment-specific setup.
    `INVEST_DB_READONLY` overrides it, which is how the read-only path gets
    exercised on a normal machine.
    """
    override = os.environ.get("INVEST_DB_READONLY")
    if override is not None:
        return override.strip().lower() in {"1", "true", "yes"}
    return not os.access(DATA_DIR, os.W_OK)
