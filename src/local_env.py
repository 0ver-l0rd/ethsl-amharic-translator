"""
src/local_env.py
================
Keys for the team scripts (sync_contributions.py, publish_model.py) come from the
environment or from a .env file in the repository folder. .env is ignored by git, so
keys never reach the public repository; .env.example lists the names.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env(path: Path = ROOT / ".env") -> None:
    """Read KEY=value lines into os.environ (values already set in the environment win)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def need(*names: str) -> dict:
    """The named settings, or exit with a list of the missing ones."""
    missing = [n for n in names if not os.environ.get(n)]
    if missing:
        raise SystemExit(f"Missing settings: {', '.join(missing)}. Put them in .env (see .env.example).")
    return {n: os.environ[n] for n in names}
