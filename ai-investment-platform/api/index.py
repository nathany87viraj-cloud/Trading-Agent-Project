"""
Vercel serverless entrypoint.

Vercel's Python runtime looks for a module under `api/` and serves the ASGI
callable named `app`. That is all this file does: put `backend/src` on the path
and re-export the FastAPI application defined in
`backend/src/invest_platform/api/main.py`.

Deliberately NOT where the app is defined. The application has to keep running
identically under `uvicorn` locally, and a host-specific entrypoint that owned
any real configuration would mean the deployed dashboard and the local one could
drift apart — the class of bug where something works on your machine and not in
production, for reasons living in a file you never look at.

The sys.path insert makes imports work whether or not the package was installed,
so a failed or skipped editable install during the build surfaces as nothing at
all rather than as an ImportError at cold start.
"""
from __future__ import annotations

import sys
from pathlib import Path

_BACKEND_SRC = Path(__file__).resolve().parents[1] / "backend" / "src"
if str(_BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(_BACKEND_SRC))

from invest_platform.api.main import app  # noqa: E402  (path setup must precede)

__all__ = ["app"]
