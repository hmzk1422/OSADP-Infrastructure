"""Dataset and session catalog.

The catalog is built from the files that exist on disk under ``uets_db``. A
dataset is only advertised with the capabilities its actual schema supports;
there is no synthetic fallback. Discovery is cached for ``CACHE_TTL`` seconds so
the Data view stays responsive while the tree is large (~430 day files for each
Binance dataset, 426 day directories for the L2 orderbook).
"""

from __future__ import annotations

import csv
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pyarrow.parquet as pq

from .config import settings

CACHE_TTL = 20.0
_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# --------------------------------------------------------------------------- #
# Schema knowledge. These describe the *actual* columns observed in uets_db.
# --------------------------------------------------------------------------- #

#: Sub-path inside a symbol directory for datasets that are not direct children.
DATASET_PATHS: dict[str, tuple[str, ...]] = {"book_state": ("snapshots", "book_state")}

#: Capabilities each parquet dataset layout can honestly support.
DATASET_KINDS: dict[str, dict[str, Any]] = {
    "aggTrades": {
        "label": "Aggregated trades (Binance USD-M)",
        "layout": "day-file",
        "time_column": "transact_time",
        "time_unit": "ms",
        "capabilities": ["candles", "footprint", "volume", "trade-volume-profile"],
        "notes": (
            "Individual aggregated trades. time = transact_time (UTC ms). "
            "is_buyer_maker=True means the seller was the aggressor."
        ),
    },
    "orderbook": {
        "label": "L2 order book diffs (CryptoHFTData)",
        "layout": "day-dir",
        "time_column": "event_time",
        "time_unit": "ms",
        "capabilities": ["lob", "l2-diff"],
        "notes": (
            "Price-level snapshots and incremental updates. update_id chain is "
            "(prev_final_update_id, final_update_id). Columns are strings; "
            "received_time is ns and event_time/transaction_time are ms."
        ),
    },
    "bookDepth": {
        "label": "Depth buckets by % from mid (Binance)",
        "layout": "day-file",
        "time_column": "timestamp",
        "time_unit": "ms",
        "capabilities": ["depth-profile"],
        "notes": "percentage -5..5 relative to mid; depth is cumulative quantity, notional is USD.",
    },
    "book_state": {
        "label": "Reconstructed 20-level book snapshots (UETS lob_replay output)",
        "layout": "day-dir",
        "time_column": "event_time",
        "time_unit": "ms",
        "capabilities": ["lob", "lob-20-levels"],
        "notes": "One row per valid exchange event with 20 bid and 20 ask levels.",
    },
    "merged": {
        "label": "Merged trades + 20-level book + depth buckets (event_merger)",
        "layout": "day-dir",
        "time_column": "timestamp",
        "time_unit": "ms",
        "capabilities": ["candles", "footprint", "lob", "depth-profile", "lob-20-levels"],
        "notes": (
            "Row-tagged by event_type (observed: TRADE | LOB | DEPTH). TRADE rows populate "
            "agg_trade_id/trade_price/…; LOB rows populate the 20-level ladder."
        ),
    },
}


@dataclass
class Dataset:
    id: str
    kind: str
    label: str
    symbol: str
    source: str
    root: Path
    layout: str
    capabilities: list[str]
    coverage: dict[str, Any]
    file_count: int
    record_count: int | None
    schema: list[dict[str, str]]
    validation: dict[str, Any]
    notes: str
    time_column: str
    time_unit: str

    def to_public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "label": self.label,
            "symbol": self.symbol,
            "source": self.source,
            "capabilities": self.capabilities,
            "coverage": self.coverage,
            "file_count": self.file_count,
            "record_count": self.record_count,
            "schema": self.schema,
            "validation": self.validation,
            "notes": self.notes,
            "time_column": self.time_column,
            "time_unit": self.time_unit,
            "layout": self.layout,
        }


@dataclass
class Playback:
    run_id: str
    path: Path
    summary: dict[str, Any] = field(default_factory=dict)
    metrics: list[dict[str, Any]] = field(default_factory=list)
    report: str | None = None
    equity_points: int | None = None

    @property
    def method(self) -> str:
        return str(self.summary.get("method") or self.run_id.split("_", 2)[-1].rsplit("_", 0)[0] or "unknown")

    @property
    def strategy(self) -> str:
        return str(self.summary.get("strategy") or "unknown")

    def to_public(self, include_metrics: bool = False) -> dict[str, Any]:
        created = self.summary.get("created_at_utc")
        created_iso = None
        if isinstance(created, str) and re.fullmatch(r"\d{8}_\d{6}", created):
            created_iso = datetime.strptime(created, "%Y%m%d_%H%M%S").replace(tzinfo=timezone.utc).isoformat()
        payload = {
            "run_id": self.run_id,
            "method": self.method,
            "strategy": self.strategy,
            "source": self.summary.get("source"),
            "created_at_utc": created_iso,
            "paths_run": self.summary.get("paths_run"),
            "total_trades": self.summary.get("total_trades"),
            "cumulative_return_mean": self.summary.get("cumulative_return_mean"),
            "expectancy_per_trade_mean": self.summary.get("expectancy_per_trade_mean"),
            "max_drawdown_mean": self.summary.get("max_drawdown_mean"),
            "sortino_mean": self.summary.get("sortino_mean"),
            "has_report": bool(self.report),
            "has_equity_paths": (self.path / "equity_paths.csv").exists()
            or (self.path / "equity_paths.json").exists(),
            "has_timeline": (self.path / "timeline.jsonl").exists(),
            "metrics": self.metrics if include_metrics else [],
        }
        return payload


@dataclass
class LiveSession:
    session_id: str
    day: str
    instances: list[str]
    sizes: dict[str, int]
    store_present: bool

    def to_public(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "day": self.day,
            "instances": self.instances,
            "sizes_bytes": self.sizes,
            "store_present": self.store_present,
            "storage": "rocksdb",
            "chart_available": True,
            "chart_unavailable_reason": None,
        }


class Catalog:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._built_at = 0.0
        self._datasets: list[Dataset] = []
        self._playbacks: list[Playback] = []
        self._sessions: list[LiveSession] = []

    # ------------------------------------------------------------------ #
    # public accessors
    # ------------------------------------------------------------------ #

    def datasets(self, force: bool = False) -> list[Dataset]:
        self._ensure(force)
        return self._datasets

    def dataset(self, dataset_id: str) -> Dataset | None:
        return next((d for d in self.datasets() if d.id == dataset_id), None)

    def playbacks(self) -> list[Playback]:
        self._ensure()
        return self._playbacks

    def playback(self, run_id: str) -> Playback | None:
        return next((p for p in self.playbacks() if p.run_id == run_id), None)

    def live_sessions(self) -> list[LiveSession]:
        self._ensure()
        return self._sessions

    def live_session(self, session_id: str) -> LiveSession | None:
        return next((s for s in self.live_sessions() if s.session_id == session_id), None)

    def refresh(self) -> None:
        self._ensure(force=True)

    # ------------------------------------------------------------------ #
    # discovery
    # ------------------------------------------------------------------ #

    def _ensure(self, force: bool = False) -> None:
        with self._lock:
            if not force and self._datasets and time.time() - self._built_at < CACHE_TTL:
                return
            self._datasets = self._discover_datasets()
            self._playbacks = self._discover_playbacks()
            self._sessions = self._discover_sessions()
            self._built_at = time.time()

    def _discover_datasets(self) -> list[Dataset]:
        root = settings.parquet_root
        out: list[Dataset] = []
        if not root.exists():
            return out
        for symbol_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            symbol = symbol_dir.name
            for kind, meta in DATASET_KINDS.items():
                kind_dir = symbol_dir.joinpath(*DATASET_PATHS.get(kind, (kind,)))
                if not kind_dir.is_dir():
                    continue
                dataset = self._describe(kind, meta, symbol, kind_dir)
                if dataset is not None:
                    out.append(dataset)
        return out

    def _describe(self, kind: str, meta: dict[str, Any], symbol: str, kind_dir: Path) -> Dataset | None:
        layout = meta["layout"]
        days: list[str] = []
        files: list[Path] = []
        if layout == "day-dir":
            for day_dir in sorted(p for p in kind_dir.iterdir() if p.is_dir()):
                if not _DAY_RE.match(day_dir.name):
                    continue
                hours = sorted(day_dir.glob("*.parquet"))
                if hours:
                    days.append(day_dir.name)
                    files.extend(hours)
        else:
            for f in sorted(kind_dir.glob("*.parquet")):
                if _DAY_RE.match(f.stem):
                    days.append(f.stem)
                    files.append(f)
        if not files:
            return None

        schema, validation, record_count = self._inspect_sample(files, meta)
        coverage = {
            "start": days[0],
            "end": days[-1],
            "days_available": len(days),
            "days_missing_in_range": _missing_days(days),
        }
        source = {
            "aggTrades": "binance",
            "bookDepth": "binance",
            "orderbook": "cryptohftdata",
            "book_state": "uets lob_replay",
            "merged": "uets event_merger",
        }[kind]
        return Dataset(
            id=f"{kind}:{symbol}",
            kind=kind,
            label=meta["label"],
            symbol=symbol,
            source=source,
            root=kind_dir,
            layout=layout,
            capabilities=list(meta["capabilities"]),
            coverage=coverage,
            file_count=len(files),
            record_count=record_count,
            schema=schema,
            validation=validation,
            notes=meta["notes"],
            time_column=meta["time_column"],
            time_unit=meta["time_unit"],
        )

    @staticmethod
    def _inspect_sample(files: list[Path], meta: dict[str, Any]) -> tuple[list[dict[str, str]], dict[str, Any], int | None]:
        """Read one file's footer (not its data) for schema, row counts and checks."""
        sample = files[len(files) // 2]
        try:
            pf = pq.ParquetFile(sample)
        except Exception as exc:  # unreadable file: report it, never hide it
            return [], {"status": "error", "detail": f"cannot read {sample.name}: {exc}"}, None
        schema = [
            {"name": f.name, "type": str(f.type)}
            for f in pf.schema_arrow
            if not f.name.startswith("__index")
        ]
        row_count: int | None = None
        problems: list[str] = []
        if meta["layout"] == "day-file":
            # Exact counts are cheap for single-file days: the footer stores them.
            try:
                row_count = sum(pq.ParquetFile(p).metadata.num_rows for p in files[-min(len(files), 3):])
            except Exception as exc:
                problems.append(f"row-count probe failed: {exc}")
        names = {c["name"] for c in schema}
        if meta["time_column"] not in names:
            problems.append(f"expected time column '{meta['time_column']}' is absent")
        validation = {
            "status": "ok" if not problems else "warnings",
            "sampled_file": str(sample.relative_to(settings.root)) if sample.is_relative_to(settings.root) else str(sample),
            "file_row_groups": pf.metadata.num_row_groups,
            "sample_rows": pf.metadata.num_rows,
            "problems": problems,
        }
        return schema, validation, row_count

    def _discover_playbacks(self) -> list[Playback]:
        root = settings.playback_root
        if not root.exists():
            return []
        out: list[Playback] = []
        for d in sorted((p for p in root.iterdir() if p.is_dir()), reverse=True):
            summary_path = d / "summary.json"
            summary: dict[str, Any] = {}
            if summary_path.exists():
                try:
                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                except Exception:
                    summary = {}
            metrics: list[dict[str, Any]] = []
            metrics_path = d / "metrics.csv"
            if metrics_path.exists():
                try:
                    with metrics_path.open(newline="", encoding="utf-8") as handle:
                        for row in csv.DictReader(handle):
                            metrics.append(_coerce_row(row))
                except Exception:
                    metrics = []
            report = None
            report_path = d / "report.txt"
            if report_path.exists():
                report = report_path.read_text(encoding="utf-8", errors="replace")
            out.append(Playback(run_id=d.name, path=d, summary=summary, metrics=metrics, report=report))
        return out

    def _discover_sessions(self) -> list[LiveSession]:
        root = settings.live_db_root
        if not root.exists():
            return []
        sessions: list[LiveSession] = []
        for day_dir in sorted((p for p in root.iterdir() if p.is_dir()), reverse=True):
            if not _DAY_RE.match(day_dir.name):
                continue
            instances: set[str] = set()
            sizes: dict[str, int] = {}
            for category in ("trades", "portfolio", "telemetry"):
                cat_dir = day_dir / category
                if not cat_dir.is_dir():
                    continue
                for inst in cat_dir.iterdir():
                    if not inst.is_dir():
                        continue
                    instances.add(inst.name)
                    sizes[f"{category}/{inst.name}"] = _dir_size(inst)
            store_present = (day_dir / "trades").is_dir() or (day_dir / "portfolio").is_dir()
            sessions.append(
                LiveSession(
                    session_id=f"{day_dir.name}",
                    day=day_dir.name,
                    instances=sorted(instances),
                    sizes=sizes,
                    store_present=store_present,
                )
            )
        return sessions


def _coerce_row(row: dict[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in row.items():
        try:
            out[key] = float(value) if value not in (None, "") else None
        except (TypeError, ValueError):
            out[key] = value
    return out


def _dir_size(path: Path) -> int:
    total = 0
    for dirpath, _dirnames, filenames in os.walk(path):
        for name in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, name))
            except OSError:
                pass
    return total


def _missing_days(days: Iterable[str]) -> list[str]:
    """List calendar days inside [first, last] with no file. Bounded to 400 entries."""
    days = list(days)
    if not days:
        return []
    seen = set(days)
    start = datetime.strptime(days[0], "%Y-%m-%d")
    end = datetime.strptime(days[-1], "%Y-%m-%d")
    missing: list[str] = []
    cursor = start
    while cursor <= end and len(missing) < 400:
        key = cursor.strftime("%Y-%m-%d")
        if key not in seen:
            missing.append(key)
        cursor = cursor.fromordinal(cursor.toordinal() + 1)
    return missing


catalog = Catalog()
