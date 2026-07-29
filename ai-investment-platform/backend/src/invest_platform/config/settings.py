"""
Phase 0 settings.

Later phases (see docs/ARCHITECTURE.md) replace this with pydantic-settings
reading from environment variables / a .env file, because by then there's a
real API, a worker process, and secrets (LLM API keys, DB credentials) to
manage. Right now there's exactly one thing worth configuring -- where the
SQLite file lives -- so plain Python is enough. No need to add a dependency
to solve a one-variable problem.
"""
from pathlib import Path

# This file lives at backend/src/invest_platform/config/settings.py.
# parents[0] = config, [1] = invest_platform, [2] = src, [3] = backend
BACKEND_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BACKEND_DIR / "data"
DB_PATH = DATA_DIR / "platform.db"

DATA_DIR.mkdir(parents=True, exist_ok=True)
