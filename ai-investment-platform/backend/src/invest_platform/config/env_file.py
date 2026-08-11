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

# backend/src/invest_platform/config/env_file.py
#   parents[0]=config [1]=invest_platform [2]=src [3]=backend [4]=ai-investment-platform
#
# "The repo root" is ambiguous here and that ambiguity is not the user's
# problem to solve. The Python package root is ai-investment-platform/; the
# GIT root is its parent, since the checkout contains .github/ and .claude/
# alongside it. Both are places a person will reasonably put a .env, and an
# earlier version of this file looked in only one of them -- so a correctly
# written key sat one directory away from where the loader looked, and the
# error message said "no API key", which is true and useless.
#
# Search outward from the package root instead. Nearest wins, so a
# project-local file beats one at the top when both exist.
_PACKAGE_ROOT = Path(__file__).resolve().parents[4]
SEARCH_DIRS: tuple[Path, ...] = (_PACKAGE_ROOT, _PACKAGE_ROOT.parent)
DEFAULT_ENV_PATH = _PACKAGE_ROOT / ".env"


def find_env_file(dirs: tuple[Path, ...] | None = None) -> Path | None:
    """The first `.env` in the search path, or None."""
    for directory in (dirs or SEARCH_DIRS):
        candidate = directory / ".env"
        if candidate.exists():
            return candidate
    return None


def load_env_file(path: Path | None = None) -> list[str]:
    """
    Read KEY=value lines into `os.environ`, returning the names it set.

    Missing file is not an error: on CI the variables are already there, and a
    script that refused to start without a `.env` would be broken exactly
    where it matters most.
    """
    path = path or find_env_file()
    if path is None or not path.exists():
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
