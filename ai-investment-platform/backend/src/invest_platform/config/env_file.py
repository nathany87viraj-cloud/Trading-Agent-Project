"""
Load `.env` into the environment.

Scripts need credentials; a shell `export` disappears when the window closes,
and retyping a 40-character key every session is the kind of friction that
ends with the key pasted into a source file instead. A gitignored `.env` is
the standard answer.

Hand-rolled rather than `python-dotenv` because the whole feature is twenty
lines and a dependency that reads one file is a dependency to audit, pin, and
install on every machine and CI runner.

**A real environment variable always wins.** CI sets secrets that way, and a
stale `.env` on a laptop silently overriding a deliberately-set variable is a
debugging session nobody enjoys.
"""
from __future__ import annotations

import os
from pathlib import Path

# backend/src/invest_platform/config/env_file.py -> repo root is 5 up.
_REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_ENV_PATH = _REPO_ROOT / ".env"


def load_env_file(path: Path | None = None) -> list[str]:
    """
    Read KEY=value lines into `os.environ`, returning the names it set.

    Missing file is not an error: on CI the variables are already there, and a
    script that refused to start without a `.env` would be broken exactly
    where it matters most.
    """
    path = path or DEFAULT_ENV_PATH
    if not path.exists():
        return []

    loaded: list[str] = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):  # tolerate a pasted shell line
            line = line[len("export "):].lstrip()
        if "=" not in line:
            continue
        name, _, value = line.partition("=")
        name, value = name.strip(), value.strip()
        if not name:
            continue
        # Strip one matched pair of surrounding quotes -- people paste keys
        # with them, and a quoted key fails auth in a way that looks like a
        # bad key rather than a formatting problem.
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name in os.environ:
            continue  # the real environment wins; see the module docstring
        os.environ[name] = value
        loaded.append(name)
    return loaded
