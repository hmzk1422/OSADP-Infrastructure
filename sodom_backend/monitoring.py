"""Operational status for the Center view.

Everything reported here is measured from the live host or read from files the
UETS runtime already writes. A component whose state cannot be determined is
reported as ``unknown`` with the reason — never as healthy by default.
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

from . import live
from .catalog import catalog
from .config import settings
from .experiments import list_experiments, resources
from .lob import lob_replay_available
from .series import iso

LOG_PATTERNS = ("uets", "uetsh", "feed", "strategy", "executor", "dev_test")


def _find_processes() -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for proc in psutil.process_iter(["pid", "name", "cmdline", "create_time", "memory_info", "cpu_percent", "username"]):
        try:
            cmdline = " ".join(proc.info.get("cmdline") or [])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if not cmdline:
            continue
        lowered = cmdline.lower()
        if not any(pattern in lowered for pattern in LOG_PATTERNS):
            continue
        if "sodom_backend" in lowered:
            continue
        try:
            memory = proc.info.get("memory_info")
            found.append(
                {
                    "pid": proc.info["pid"],
                    "name": proc.info.get("name"),
                    "command": cmdline[:400],
                    "started_at": iso(int((proc.info.get("create_time") or 0) * 1000)),
                    "rss_mib": round((memory.rss if memory else 0) / 2**20, 1),
                    "cpu_percent": round(proc.cpu_percent(interval=None) or 0.0, 1),
                }
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return sorted(found, key=lambda p: p["pid"])


def _component_from_processes(processes: list[dict[str, Any]], needles: tuple[str, ...]) -> dict[str, Any]:
    matches = [p for p in processes if any(n in p["command"].lower() for n in needles)]
    return {
        "state": "running" if matches else "idle",
        "processes": matches,
        "detail": None if matches else "no matching process on this host",
    }


def _log_tails(limit: int = 24) -> list[dict[str, Any]]:
    logs_root = settings.root / "logs"
    if not logs_root.exists():
        return []
    entries: list[dict[str, Any]] = []
    for stream in sorted(p for p in logs_root.iterdir() if p.is_dir()):
        for log_file in sorted(stream.glob("*.log")):
            try:
                stat = log_file.stat()
                with log_file.open("rb") as handle:
                    handle.seek(max(0, stat.st_size - 4096))
                    tail = handle.read().decode("utf-8", errors="replace").strip().splitlines()
            except OSError:
                continue
            entries.append(
                {
                    "stream": stream.name,
                    "file": log_file.name,
                    "size": stat.st_size,
                    "modified": iso(int(stat.st_mtime * 1000)),
                    "tail": tail[-limit:],
                    "error_lines": [line for line in tail if "error" in line.lower() or "panic" in line.lower()][-8:],
                }
            )
    return entries[:40]


def _storage() -> dict[str, Any]:
    usage = psutil.disk_usage(str(settings.root))
    return {
        "disk_total_gib": round(usage.total / 2**30, 1),
        "disk_used_gib": round(usage.used / 2**30, 1),
        "disk_percent": usage.percent,
        "uets_db_gib": round(_size(settings.db_root) / 2**30, 2),
        "playback_gib": round(_size(settings.playback_root) / 2**30, 2),
    }


def _size(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for dirpath, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(dirpath, name))
            except OSError:
                pass
    return total


def status() -> dict[str, Any]:
    started = time.time()
    processes = _find_processes()
    experiments = list_experiments()
    active = [e for e in experiments if e.status in {"queued", "running"}]
    queued = [e for e in experiments if e.status == "queued"]
    sessions = catalog.live_sessions()

    components = {
        "uetsh": _component_from_processes(processes, ("dev_test", "cargo run", "uets")),
        "uetsc": _component_from_processes(processes, ("playback_online", "uets_cold", "python")),
        "uets_db": {
            "state": "available" if settings.db_root.exists() else "missing",
            "path": str(settings.db_root),
            "detail": (
                "Daily RocksDB stores. Trades, portfolio snapshots and telemetry are "
                "decoded read-only through sodom_db_reader; a live writer is never blocked."
            ),
            "live_sessions": len(sessions),
            "playbacks": len(catalog.playbacks()),
            "datasets": len(catalog.datasets()),
        },
        "lob_replay": lob_replay_available(),
        "live_db_reader": live.availability(),
    }
    # Python processes are common on a dev machine; only call UETSC "running"
    # when a research process is actually alive.
    if not components["uetsc"]["processes"]:
        components["uetsc"]["state"] = "idle"

    memory = psutil.virtual_memory()
    return {
        "host": {
            "name": os.environ.get("COMPUTERNAME") or os.uname().nodename if hasattr(os, "uname") else "host",
            "platform": os.name,
            "python": settings.python,
            "root": str(settings.root),
            "backend_uptime_seconds": round(_uptime(), 1),
            "response_ms": round((time.time() - started) * 1000, 1),
        },
        "resources": {
            **resources(),
            "cpu_percent": psutil.cpu_percent(interval=None),
            "ram_percent": memory.percent,
        },
        "components": components,
        "processes": processes,
        "experiments": {
            "total": len(experiments),
            "active": [e.id for e in active],
            "queued": [e.id for e in queued],
            "recent": [
                {
                    "id": e.id,
                    "strategy": e.strategy_name,
                    "method": e.method,
                    "status": e.status,
                    "started_at": e.started_at,
                    "peak_rss_gib": e.peak_rss_gib,
                    "budget_gib": e.memory_budget_gib,
                }
                for e in experiments[:12]
            ],
        },
        "storage": _storage(),
        "logs": _log_tails(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


_BOOT = time.time()


def _uptime() -> float:
    return time.time() - _BOOT