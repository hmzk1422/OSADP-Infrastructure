"""Decode UETS live RocksDB sessions through ``db_reader``.

The live store is RocksDB with bincode-encoded records (see
``uets_tools/pipelines/uets_db/src/schema.rs``). Python cannot decode those
values, so this module drives the small Rust reader built from
``sodom_backend/db_reader`` and caches its JSON output briefly. The reader opens
each store read-only, so inspecting a session cannot block the UETS writer.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from .config import settings

CACHE_TTL_SECONDS = 20.0


class LiveDbError(Exception):
    """The reader is missing or returned something unusable."""


def reader_binary() -> Path | None:
    override = os.environ.get("SODOM_DB_READER")
    if override:
        path = Path(override)
        return path if path.exists() else None
    exe = "sodom_db_reader.exe" if os.name == "nt" else "sodom_db_reader"
    candidates = [
        settings.root / "uets_hot" / "target" / "release" / exe,
        settings.root / "uets_hot" / "target" / "debug" / exe,
        settings.root / "sodom_backend" / "db_reader" / "target" / "release" / exe,
        settings.root / "sodom_backend" / "db_reader" / "target" / "debug" / exe,
    ]
    return next((path for path in candidates if path.exists()), None)


def availability() -> dict[str, Any]:
    binary = reader_binary()
    return {
        "available": binary is not None,
        "path": str(binary) if binary else None,
        "root": str(settings.live_db_root),
        "playback_root": str(settings.playback_db_root),
        "build": (
            "cargo build --release --manifest-path sodom_backend/db_reader/Cargo.toml"
            if binary is None
            else None
        ),
    }


class _Cache:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}

    def get(self, key: tuple[Any, ...]) -> dict[str, Any] | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            created, value = entry
            if time.time() - created > CACHE_TTL_SECONDS:
                self._entries.pop(key, None)
                return None
            return value

    def put(self, key: tuple[Any, ...], value: dict[str, Any]) -> None:
        with self._lock:
            self._entries[key] = (time.time(), value)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


_cache = _Cache()


def read_day(
    day: str,
    *,
    root: Path | None = None,
    max_trades: int = 5000,
    max_portfolios: int = 2000,
    max_telemetry: int = 200,
    instance: str | None = None,
    refresh: bool = False,
) -> dict[str, Any]:
    """Return one UTC day decoded from ``root/<day>`` (``live_db`` by default).

    ``root`` selects another daily-store tree with the same layout, such as
    ``uets_db/playback_db``. ``max_*`` bounds how many records are returned;
    counts always describe the whole store. Errors from individual stores are
    reported in ``errors``.
    """
    binary = reader_binary()
    if binary is None:
        raise LiveDbError(
            "sodom_db_reader is not built; run "
            "`cargo build --release --manifest-path sodom_backend/db_reader/Cargo.toml`"
        )
    root = root or settings.live_db_root
    key = (str(root), day, max_trades, max_portfolios, max_telemetry, instance)
    if not refresh:
        cached = _cache.get(key)
        if cached is not None:
            return cached
    command = [
        str(binary),
        "--root",
        str(root),
        "--day",
        day,
        "--max-trades",
        str(max_trades),
        "--max-portfolios",
        str(max_portfolios),
        "--max-telemetry",
        str(max_telemetry),
    ]
    if instance:
        command += ["--instance", instance]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(settings.root),
    )
    if completed.returncode != 0:
        raise LiveDbError(
            f"db reader failed for {day}: {completed.stderr.strip()[-1000:]}"
        )
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise LiveDbError(f"db reader returned invalid JSON: {exc}") from exc
    days = payload.get("days") or []
    if not days:
        raise LiveDbError(f"db reader returned no data for {day}")
    result = days[0]
    _cache.put(key, result)
    return result


def counts(day: str, *, root: Path | None = None) -> dict[str, Any]:
    """Counts plus store errors for a day, without returning records."""
    return read_day(day, root=root, max_trades=0, max_portfolios=0, max_telemetry=0)


_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def list_days(root: Path | None = None) -> list[str]:
    """UTC day directories in a daily-store tree, newest first."""
    root = root or settings.live_db_root
    if not root.is_dir():
        return []
    days = [entry.name for entry in root.iterdir() if entry.is_dir() and _DAY_RE.match(entry.name)]
    return sorted(days, reverse=True)


def invalidate() -> None:
    _cache.clear()
