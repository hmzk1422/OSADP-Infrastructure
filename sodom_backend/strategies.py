"""Strategy registry with soft-delete (archival).

Layout (all inside ``sodom_backend/.state``):

    strategies/<id>.json          registry record (immutable-once-created fields)
    strategies/<id>/<version>/    generated bundle: trade.yaml, strategy.py|mod.rs …
    archive/                      archived records kept for traceability

Runtime assignment is strict and enforced here, not in the UI:

* ``python`` → UETSC: generated into ``uets_cold/strategy/<name>`` shape and run
  with ``python -m uets_tools.pipelines.uets_trades.src.playback_online``.
* ``rust``   → UETSH: generated into ``uets_hot/strategy/<name>`` shape and run
  with ``cargo run -p uets --bin dev_test -- run <name>@<method>``.

Generation only *writes into the SODOM state directory*; installation into UETS
is a separate, explicit step that is documented (and refused) because UETS is
read-only for SODOM (see ``sodom_backend/INTEGRATION.md``).

Archiving never deletes `runs`: every experiment record keeps the
``strategy_id`` + ``strategy_version`` it executed.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import yaml

from .config import settings

Runtime = Literal["python", "rust"]
RUNTIMES = {"python": "UETSC", "rust": "UETSH"}

#: Where each runtime keeps its strategy bundles inside UETS. Every directory in
#: there *is* a strategy; there is no separate manifest to keep in sync.
STRATEGY_ROOTS: dict[str, str] = {
    "rust": "uets_hot/strategy",
    "python": "uets_cold/strategy",
}
#: Ids for strategies that are read straight from UETS source trees.
DISCOVERED_PREFIX = "uets_"
_SKIP_DIRS = {"__pycache__", "target", ".git"}
_SKIP_SUFFIXES = {".pyc", ".pyo", ".pdb", ".so", ".dll", ".dylib", ".bin", ".onnx", ".pt", ".parquet"}
TIMEFRAMES = ["1s", "5s", "15s", "1m", "5m", "15m"]
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{2,47}$")


class StrategyError(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dir() -> Path:
    path = settings.state_dir / "strategies"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _record_path(strategy_id: str) -> Path:
    return _dir() / f"{strategy_id}.json"


@dataclass
class Strategy:
    id: str
    name: str
    description: str
    runtime: Runtime
    template: str
    version: str
    created_at: str
    instruments: list[str] = field(default_factory=list)
    archived: bool = False
    archived_at: str | None = None
    source_files: list[str] = field(default_factory=list)
    install_target: str = ""
    capabilities: dict[str, bool] = field(default_factory=dict)
    content_hash: str = ""
    #: ``sodom`` = generated into the SODOM state dir; ``uets`` = discovered in a
    #: UETS strategy folder (read-only here).
    origin: str = "sodom"

    def to_public(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["toolchain"] = RUNTIMES[self.runtime]
        payload["versioned_location"] = (
            self.install_target if self.origin == "uets" else f"strategies/{self.id}/{self.version}"
        )
        payload["read_only"] = self.origin == "uets"
        return payload


def list_strategies(include_archived: bool = False) -> list[Strategy]:
    items: list[Strategy] = []
    for path in sorted(_dir().glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            strategy = Strategy(**data)
        except Exception:
            continue
        if strategy.archived and not include_archived:
            continue
        items.append(strategy)
    return sorted(items, key=lambda s: s.created_at, reverse=True)


def get_strategy(strategy_id: str) -> Strategy:
    path = _record_path(strategy_id)
    if not path.exists():
        raise StrategyError(f"unknown strategy {strategy_id}")
    return Strategy(**json.loads(path.read_text(encoding="utf-8")))


def _save(strategy: Strategy) -> None:
    _record_path(strategy.id).write_text(json.dumps(asdict(strategy), indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Templates
# --------------------------------------------------------------------------- #

_PY_THESIS = '''"""UETSC single-asset research strategy.

Runtime: UETSC (Python). This bundle follows the uets_cold strategy contract:
`features.py` turns canonical market events into features, `strategy.py` holds
pure decision logic and must not place exchange orders.
"""


def compute_features(event, state):
    raise NotImplementedError("implement feature transforms for {name}")
'''

_PY_STRATEGY = '''"""Pure decision logic for {name} ({instrument})."""

THRESHOLD = 0.5


def decide(features):
    """Return a TradeIntent: "Long", "Short", "Exit" or "Hold"."""
    raise NotImplementedError("implement decision logic for {name}")
'''

_YAML = """# {name} — {runtime} ({toolchain})
name: {name}
version: "{version}"
description: {description}
template: single_asset
instrument: {instrument}
feature:
  lookback_bars: 60
trade:
  threshold: 0.5
  horizon_seconds: 3600
"""

_RS_MOD = '''//! UETSH single-asset strategy `{name}` (Rust hot path).
//!
//! Mirrors the `uets_hot/strategy/<name>` bundle contract: `compute_features`
//! and `strategy` are the two entrypoints the hot bundle must provide.

pub const THRESHOLD: f64 = 0.5;

pub fn compute_features(_event: &MarketEvent, _state: &mut StrategyState) -> Features {{
    todo!("implement feature transforms for {name}")
}}

pub fn strategy(_features: &Features) -> Decision {{
    todo!("implement decision logic for {name}")
}}
'''


def _bundle(strategy: Strategy, instrument: str) -> dict[str, str]:
    files: dict[str, str] = {}
    files["trade.yaml"] = _YAML.format(
        name=strategy.name,
        version=strategy.version,
        runtime=strategy.runtime,
        toolchain=RUNTIMES[strategy.runtime],
        description=json.dumps(strategy.description),
        instrument=instrument,
    )
    if strategy.runtime == "python":
        files["features.py"] = _PY_THESIS.format(name=strategy.name)
        files["strategy.py"] = _PY_STRATEGY.format(name=strategy.name, instrument=instrument)
        files["internal/mod.py"] = '"""Implementation helpers; expose via features.py / strategy.py."""\n'
    else:
        files["mod.rs"] = _RS_MOD.format(name=strategy.name)
    return files


# --------------------------------------------------------------------------- #
# Mutations
# --------------------------------------------------------------------------- #


def create_strategy(
    name: str,
    description: str,
    runtime: str,
    template: str,
    instruments: list[str],
) -> Strategy:
    if runtime not in RUNTIMES:
        raise StrategyError("runtime must be 'python' (UETSC) or 'rust' (UETSH)")
    if template != "single_asset":
        raise StrategyError("only the single-asset template is implemented; multi-asset is planned")
    slug = name.strip().lower().replace(" ", "_")
    if not NAME_RE.match(slug):
        raise StrategyError("name must be 3–48 chars, lowercase letters, digits and underscores, starting with a letter")
    if any(s.name == slug and not s.archived for s in all_strategies(include_archived=True)):
        raise StrategyError(f"a strategy named '{slug}' already exists")
    if not instruments:
        raise StrategyError("select at least one instrument")
    for instrument in instruments:
        if not (settings.parquet_root / instrument).is_dir():
            raise StrategyError(f"instrument {instrument} has no dataset under uets_db/ingest_parquet")

    strategy = Strategy(
        id=uuid.uuid4().hex[:12],
        name=slug,
        description=description.strip()[:500],
        runtime=runtime,
        template=template,
        version="1.0.0",
        created_at=_now(),
        instruments=instruments,
        install_target=f"uets_cold/strategy/{slug}" if runtime == "python" else f"uets_hot/strategy/{slug}",
        capabilities={
            "stress_test": runtime == "rust",
            "paper_backtest": True,
            "code_editor": False,
        },
    )
    bundle = _bundle(strategy, instruments[0])
    version_dir = _dir() / strategy.id / strategy.version
    for relative, content in bundle.items():
        target = version_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    digest = hashlib.sha256()
    for relative in sorted(bundle):
        digest.update(relative.encode() + b"\0" + bundle[relative].encode())
    strategy.content_hash = digest.hexdigest()[:16]
    strategy.source_files = sorted(bundle)
    _save(strategy)
    return strategy


def archive_strategy(strategy_id: str) -> Strategy:
    strategy = get_strategy(strategy_id)
    strategy.archived = True
    strategy.archived_at = _now()
    _save(strategy)
    return strategy


def restore_strategy(strategy_id: str) -> Strategy:
    strategy = get_strategy(strategy_id)
    strategy.archived = False
    strategy.archived_at = None
    _save(strategy)
    return strategy


def bundle_files(strategy: Strategy) -> dict[str, str]:
    version_dir = _dir() / strategy.id / strategy.version
    out: dict[str, str] = {}
    for relative in strategy.source_files:
        target = version_dir / relative
        if target.exists():
            out[relative] = target.read_text(encoding="utf-8")
    return out


def attach_run(strategy_id: str, run_id: str) -> None:
    """Record that an experiment used this strategy (traceability)."""
    path = _dir() / "runs.json"
    data: dict[str, list[str]] = {}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            data = {}
    data.setdefault(strategy_id, [])
    if run_id not in data[strategy_id]:
        data[strategy_id].append(run_id)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def runs_for(strategy_id: str) -> list[str]:
    path = _dir() / "runs.json"
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8")).get(strategy_id, [])
    except Exception:
        return []


# --------------------------------------------------------------------------- #
# Strategies that already live inside UETS
# --------------------------------------------------------------------------- #


def _on_disk_id(runtime: str, name: str) -> str:
    return f"{DISCOVERED_PREFIX}{runtime}_{name}"


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8-sig", errors="replace"))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _strategy_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(part in _SKIP_DIRS for part in relative.parts):
            continue
        if path.suffix.lower() in _SKIP_SUFFIXES:
            continue
        files.append(path)
    return files


def _describe_discovered(runtime: str, folder: Path) -> Strategy:
    documents = [_read_yaml(folder / name) for name in ("trade.yaml", "settings.yaml")]
    documents = [d for d in documents if d]
    head = documents[0] if documents else {}
    strategy_block = head.get("strategy") if isinstance(head.get("strategy"), dict) else {}

    name = str(strategy_block.get("name") or head.get("name") or folder.name)
    version = str(strategy_block.get("version") or head.get("version") or "on-disk")
    description = str(head.get("description") or head.get("thesis") or "").strip()
    if not description:
        readme = folder / "README.md"
        if readme.exists():
            for line in readme.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip().lstrip("#").strip()
                if line:
                    description = line[:400]
                    break

    instruments: list[str] = []
    for key in ("instruments", "symbols", "symbol", "instrument"):
        value = head.get(key)
        if isinstance(value, str):
            instruments.append(value)
        elif isinstance(value, list):
            instruments.extend(str(v) for v in value)
    instruments = list(dict.fromkeys(instruments))

    files = _strategy_files(folder)
    digest = hashlib.sha256()
    latest = 0.0
    for path in files:
        stat = path.stat()
        latest = max(latest, stat.st_mtime)
        digest.update(path.relative_to(folder).as_posix().encode() + b"\0")
        digest.update(str(stat.st_size).encode() + b"\0" + str(int(stat.st_mtime)).encode())

    return Strategy(
        id=_on_disk_id(runtime, folder.name),
        name=name,
        description=description,
        runtime=runtime,  # type: ignore[arg-type]
        template="single_asset",
        version=version,
        created_at=datetime.fromtimestamp(latest or folder.stat().st_mtime, timezone.utc).isoformat(),
        instruments=instruments,
        source_files=[p.relative_to(folder).as_posix() for p in files],
        install_target=f"{STRATEGY_ROOTS[runtime]}/{folder.name}",
        capabilities={
            "stress_test": runtime == "rust",
            "paper_backtest": True,
            "code_editor": False,
            "read_only": True,
        },
        content_hash=digest.hexdigest()[:16],
        origin="uets",
    )


def discovered_strategies() -> list[Strategy]:
    """Every folder inside the UETS strategy roots, described from its own files."""
    out: list[Strategy] = []
    for runtime, relative in STRATEGY_ROOTS.items():
        root = settings.root / relative
        if not root.is_dir():
            continue
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            if folder.name.startswith((".", "_")):
                continue
            try:
                out.append(_describe_discovered(runtime, folder))
            except OSError:
                continue
    return out


def all_strategies(include_archived: bool = False) -> list[Strategy]:
    """Generated SODOM records plus the bundles that already exist in UETS."""
    registry = list_strategies(include_archived)
    known = {(s.runtime, s.name) for s in registry}
    discovered = [s for s in discovered_strategies() if (s.runtime, s.name) not in known]
    return sorted(registry + discovered, key=lambda s: s.created_at, reverse=True)


def resolve_strategy(strategy_id: str) -> Strategy:
    """Look up a SODOM record or a strategy discovered in a UETS tree."""
    if strategy_id.startswith(DISCOVERED_PREFIX):
        for strategy in discovered_strategies():
            if strategy.id == strategy_id:
                return strategy
        raise StrategyError(f"unknown strategy {strategy_id}")
    return get_strategy(strategy_id)


def discovered_files(strategy: Strategy) -> dict[str, str]:
    """Text files of an on-disk strategy, bounded so a large bundle stays cheap."""
    folder = settings.root / strategy.install_target
    out: dict[str, str] = {}
    total = 0
    for relative in strategy.source_files:
        if len(out) >= 40 or total >= 400_000:
            break
        path = folder / relative
        try:
            if path.stat().st_size > 60_000:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        out[relative] = text
        total += len(text)
    return out