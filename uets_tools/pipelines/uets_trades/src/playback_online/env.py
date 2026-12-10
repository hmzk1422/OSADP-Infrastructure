"""Small, dependency-free loader for project-local playback secrets."""

from __future__ import annotations

import os
from pathlib import Path


def load_project_env(root: Path) -> None:
    """Load simple KEY=VALUE lines from root/.env without overriding the shell."""
    path = root / ".env"
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if value.startswith(("'", '"')) and len(value) >= 2 and value[-1] == value[0]:
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value
