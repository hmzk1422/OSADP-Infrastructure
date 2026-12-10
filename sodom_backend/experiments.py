"""Research experiments (stress tests) and their supervision.

SODOM never executes strategies itself. It prepares a *reproducible* config,
submits the work to the existing UETS research engine as a subprocess, and then
tracks it:

* ``purged_walk_forward`` on the OFMR (Rust/UETSH) strategy →
  ``uets_tools.pipelines.uets_trades.src.playback_online.ofmr_pool_pwf``
  (randomized-chunk purged walk-forward; accepts ``--folds``, ``--seed`` and a
  real ``--max-rss-gib`` memory budget).
* everything else → ``uets_tools.pipelines.uets_trades.src.playback_online``
  with an explicit ``--config`` file generated in the SODOM state directory
  (so UETS' own config files are never edited).

Only parameter keys the engine actually reads are exposed. Keys such as
``embargo_bars`` exist on an unused CPCV class but are **not** wired into the
canonical config path, so the API reports them as unsupported rather than
accepting them and silently ignoring the value.

Reproducibility: every record stores strategy id + version + content hash,
the exact config text (hash included), dataset/source, date range, seed, memory
budget, interpreter and argv.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import subprocess
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import psutil
import yaml

from .catalog import catalog
from .config import settings
from .strategies import Strategy, attach_run, resolve_strategy

METHODS = {
    "cpcv": {
        "label": "CPCV — Combinatorial Purged Cross-Validation",
        "engine": "canonical playback (CPCV)",
        "supported": ["n_splits", "n_test_splits", "purge_bars", "max_paths", "max_abs_correlation"],
        "unsupported": {
            "embargo_bars": "present on an unused CPCVRunner class; the canonical config path does not read it",
        },
    },
    "pwf": {
        "label": "PWF — Purged Walk-Forward",
        "engine": "OFMR randomized-chunk purged walk-forward pool",
        "supported": ["folds", "seed", "min_chunk_bars", "max_chunk_bars", "max_rss_gib"],
        "unsupported": {
            "train_window": "the engine lays out randomly sized contiguous test blocks; a fixed train window is not a config key",
            "test_window": "test block size is randomized between min_chunk_bars and max_chunk_bars",
            "step_size": "walk-forward steps are the generated fold boundaries, not a configurable step",
            "embargo_bars": "not read by this driver; purge horizon comes from the OFMR config",
        },
    },
    "mc": {
        "label": "Monte Carlo",
        "engine": "parametric Monte Carlo bootstrap",
        "supported": ["n_bootstrap", "max_paths", "seed"],
        "unsupported": {
            "resampling_method": "only the parametric bootstrap over fitted returns is implemented",
        },
    },
}


class ExperimentError(ValueError):
    pass


# --------------------------------------------------------------------------- #
# System resources
# --------------------------------------------------------------------------- #


def resources() -> dict[str, Any]:
    memory = psutil.virtual_memory()
    available_gib = memory.available / 2**30
    total_gib = memory.total / 2**30
    # Leave headroom for the OS, the chart backend and parquet reads.
    suggested = max(0.5, min(available_gib * 0.6, total_gib * 0.5))
    return {
        "cpu_count": psutil.cpu_count(logical=True) or os.cpu_count() or 1,
        "physical_cores": psutil.cpu_count(logical=False),
        "ram_total_gib": round(total_gib, 2),
        "ram_available_gib": round(available_gib, 2),
        "ram_used_gib": round((memory.total - memory.available) / 2**30, 2),
        "suggested_budget_gib": round(suggested, 2),
        "max_recommended_budget_gib": round(max(0.5, available_gib * 0.85), 2),
    }


# --------------------------------------------------------------------------- #
# Dataset coverage per research source
# --------------------------------------------------------------------------- #


def source_coverage() -> dict[str, Any]:
    """Date coverage of the datasets each research source can actually read."""
    out: dict[str, Any] = {}

    offline_root = settings.matched_root
    offline_days: list[str] = []
    symbols: dict[str, list[str]] = {}
    if offline_root.exists():
        for symbol_dir in sorted(p for p in offline_root.iterdir() if p.is_dir()):
            files = sorted(symbol_dir.glob("merged_*.parquet"))
            days = sorted({f.stem.split("merged_")[1][:10] for f in files})
            if days:
                symbols[symbol_dir.name] = days
                offline_days.extend(days)
    if symbols:
        out["cryptol2_offline"] = {
            "label": "Local event-merger tables (uets_db/matched)",
            "start": min(offline_days),
            "end": max(offline_days),
            "symbols": {k: {"start": v[0], "end": v[-1], "hours": len(v)} for k, v in symbols.items()},
            "available": True,
        }
    else:
        out["cryptol2_offline"] = {"available": False, "reason": "uets_db/matched has no merged_*.parquet"}

    merged_root = settings.parquet_root
    merged_days: list[str] = []
    merged_symbols: dict[str, list[str]] = {}
    if merged_root.exists():
        for symbol_dir in sorted(p for p in merged_root.iterdir() if p.is_dir()):
            merged_dir = symbol_dir / "merged"
            if not merged_dir.is_dir():
                continue
            days = sorted(d.name for d in merged_dir.iterdir() if d.is_dir())
            if days:
                merged_symbols[symbol_dir.name] = days
                merged_days.extend(days)
    out["cryptol2"] = {
        "label": "Merged ingest parquet (uets_db/ingest_parquet/<sym>/merged)",
        "start": min(merged_days) if merged_days else None,
        "end": max(merged_days) if merged_days else None,
        "symbols": {
            k: {"start": v[0], "end": v[-1], "days": len(v)} for k, v in merged_symbols.items()
        },
        "available": bool(merged_days),
        "reason": None if merged_days else "no merged hour tables under ingest_parquet",
    }
    out["synthetic"] = {
        "label": "Synthetic generator (no market date range needed)",
        "available": True,
        "synthetic": True,
    }
    return out


def validate_range(source: str, start: date, end: date) -> dict[str, Any]:
    coverage = source_coverage().get(source)
    if coverage is None:
        raise ExperimentError(f"unknown research source '{source}'")
    if not coverage.get("available"):
        raise ExperimentError(coverage.get("reason") or f"source {source} is unavailable")
    if coverage.get("synthetic"):
        return {"source": source, "start": start.isoformat(), "end": end.isoformat(), "valid": True}
    first = date.fromisoformat(coverage["start"])
    last = date.fromisoformat(coverage["end"])
    if start < first or end > last:
        raise ExperimentError(
            f"{source} covers {coverage['start']} .. {coverage['end']} (inclusive); "
            f"requested {start.isoformat()} .. {end.isoformat()}. The range is not shortened automatically."
        )
    if end < start:
        raise ExperimentError("end date must not precede start date")
    return {"source": source, "start": start.isoformat(), "end": end.isoformat(), "valid": True}


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #


@dataclass
class Experiment:
    id: str
    strategy_id: str
    strategy_name: str
    strategy_version: str
    strategy_hash: str
    runtime: str
    toolchain: str
    method: str
    symbol: str
    source: str
    start_date: str
    end_date: str
    parameters: dict[str, Any]
    memory_budget_gib: float
    seed: int | None
    created_at: str
    status: str = "queued"
    pid: int | None = None
    runner: str = "canonical"
    config_path: str | None = None
    config_sha256: str | None = None
    argv: list[str] = field(default_factory=list)
    output_dir: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    exit_code: int | None = None
    error: str | None = None
    peak_rss_gib: float | None = None
    budget_exceeded: bool = False
    result_run_id: str | None = None

    def to_public(self, include_config: bool = False) -> dict[str, Any]:
        payload = asdict(self)
        payload["method_label"] = METHODS.get(self.method, {}).get("label", self.method)
        if not include_config:
            payload.pop("argv", None)
        if self.config_path and Path(self.config_path).exists():
            payload["config_text"] = Path(self.config_path).read_text(encoding="utf-8")
        return payload


def _exp_dir() -> Path:
    path = settings.state_dir / "experiments"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _record_path(exp_id: str) -> Path:
    return _exp_dir() / f"{exp_id}.json"


def _save(exp: Experiment) -> None:
    _record_path(exp.id).write_text(json.dumps(asdict(exp), indent=2), encoding="utf-8")


def list_experiments() -> list[Experiment]:
    items: list[Experiment] = []
    for path in _exp_dir().glob("*.json"):
        try:
            items.append(Experiment(**json.loads(path.read_text(encoding="utf-8"))))
        except Exception:
            continue
    return sorted(items, key=lambda e: e.created_at, reverse=True)


def get_experiment(exp_id: str) -> Experiment:
    path = _record_path(exp_id)
    if not path.exists():
        raise ExperimentError(f"unknown experiment {exp_id}")
    return Experiment(**json.loads(path.read_text(encoding="utf-8")))


# --------------------------------------------------------------------------- #
# Config generation
# --------------------------------------------------------------------------- #


def _base_config(method: str) -> dict[str, Any]:
    candidate = settings.root / "uets_hot" / "config" / f"execution_{method}.yaml"
    if candidate.exists():
        return yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}
    fallback = settings.root / "uets_hot" / "config" / "execution.yaml"
    if fallback.exists():
        return yaml.safe_load(fallback.read_text(encoding="utf-8")) or {}
    return {"mode": "playback", "playback": {}}


def _sanitize(values: dict[str, Any], allowed: list[str]) -> dict[str, Any]:
    # Keys prefixed with '_' are runner-internal (e.g. the strategy name used in
    # the generated config header) and are not part of the user parameter set.
    unknown = {k for k in values if not k.startswith("_")} - set(allowed) - {"max_rss_gib"}
    if unknown:
        raise ExperimentError(
            "these parameters are not supported by the selected method and would be ignored: "
            + ", ".join(sorted(unknown))
        )
    return {k: v for k, v in values.items() if k in allowed}


def _build_config(
    method: str, symbol: str, source: str, start: date, end: date, params: dict[str, Any], strategy_name: str
) -> str:
    config = _base_config(method)
    playback = config.setdefault("playback", {})
    playback["method"] = {
        "cpcv": "cpcv",
        "pwf": "purged_walk_forward",
        "mc": "parametric_monte_carlo",
    }[method]
    playback["symbols"] = [symbol]
    playback["source"] = source
    playback["strategies"] = []  # the strategy comes from --strategy, not this list
    # The driver resolves output paths against the repository root.
    config.setdefault("allow_live_trading", False)

    if source == "cryptol2_offline":
        offline = playback.setdefault("cryptol2_offline", {})
        offline.setdefault("root", str(settings.matched_root))
        offline["symbol"] = symbol
        offline.setdefault("path_glob", str(settings.matched_root / "{symbol}" / "merged_*.parquet"))
    if source == "cryptol2":
        l2 = playback.setdefault("cryptol2", {})
        l2.setdefault("root", str(settings.parquet_root))
        l2["symbol"] = symbol
        l2.setdefault("path_glob", str(settings.parquet_root / "{symbol}" / "merged" / "**" / "*.parquet"))
    if source == "synthetic":
        synthetic = playback.setdefault("synthetic", {})
        synthetic["symbol"] = symbol
        if params.get("seed") is not None:
            synthetic["seed"] = int(params["seed"])

    remote = playback.setdefault("remote_uets_db", {})
    remote["start_date"] = start.isoformat()
    remote["end_date"] = (end.toordinal() and date.fromordinal(end.toordinal() + 1)).isoformat()

    for key in ("n_splits", "n_test_splits", "purge_bars", "n_bootstrap", "max_paths"):
        if key in params and params[key] is not None:
            playback[key] = int(params[key])
    if "max_abs_correlation" in params and params["max_abs_correlation"] is not None:
        playback["max_abs_correlation"] = float(params["max_abs_correlation"])

    header = (
        "# Generated by SODOM for a reproducible research run.\n"
        f"# strategy: {strategy_name}  method: {method}  source: {source}\n"
        f"# generated: {datetime.now(timezone.utc).isoformat()}\n"
    )
    return header + yaml.safe_dump(config, sort_keys=True)


# --------------------------------------------------------------------------- #
# Submission and supervision
# --------------------------------------------------------------------------- #

_monitors: dict[str, threading.Thread] = {}


def submit(
    strategy_id: str,
    method: str,
    symbol: str,
    source: str,
    start: date,
    end: date,
    parameters: dict[str, Any],
    memory_budget_gib: float | None,
) -> Experiment:
    if method not in METHODS:
        raise ExperimentError(f"method must be one of {sorted(METHODS)}")
    strategy: Strategy = resolve_strategy(strategy_id)
    if strategy.archived:
        raise ExperimentError("this strategy is archived; restore it before running experiments")
    if strategy.runtime != "rust":
        raise ExperimentError(
            "stress testing is limited to UETSH (Rust) strategies in this workflow; "
            "UETSC strategies are not eligible"
        )

    limits = resources()
    budget = float(memory_budget_gib or limits["suggested_budget_gib"])
    if budget > limits["max_recommended_budget_gib"]:
        raise ExperimentError(
            f"memory budget {budget:.2f} GiB exceeds the recommended maximum "
            f"{limits['max_recommended_budget_gib']:.2f} GiB (of {limits['ram_available_gib']:.2f} GiB available)"
        )
    if budget <= 0:
        raise ExperimentError("memory budget must be positive")

    params = dict(parameters or {})
    sanitized = _sanitize(params, METHODS[method]["supported"])
    if method == "pwf":
        sanitized["max_rss_gib"] = budget
        sanitized.setdefault("folds", 16)
        sanitized.setdefault("seed", 84)
    if method == "mc":
        sanitized.setdefault("n_bootstrap", 20)
        sanitized.setdefault("max_paths", 50)
    validate_range(source, start, end)
    if not (settings.parquet_root / symbol).is_dir():
        raise ExperimentError(f"no dataset for {symbol}")

    config_text = _build_config(method, symbol, source, start, end, sanitized, strategy.name)
    config_sha = hashlib.sha256(config_text.encode()).hexdigest()

    exp_id = f"{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
    exp_dir = _exp_dir() / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    config_path = exp_dir / "config.yaml"
    config_path.write_text(config_text, encoding="utf-8")

    runner = "ofmr_pool" if (method == "pwf" and strategy.name == "ofmr") else "canonical"
    output_dir = settings.playback_root / f"{exp_id}_{method}_{strategy.name}"
    argv = _build_argv(runner, config_path, method, strategy.name, symbol, sanitized, exp_id)

    experiment = Experiment(
        id=exp_id,
        strategy_id=strategy.id,
        strategy_name=strategy.name,
        strategy_version=strategy.version,
        strategy_hash=strategy.content_hash,
        runtime=strategy.runtime,
        toolchain="UETSH",
        method=method,
        symbol=symbol,
        source=source,
        start_date=start.isoformat(),
        end_date=end.isoformat(),
        parameters=sanitized,
        memory_budget_gib=budget,
        seed=sanitized.get("seed"),
        created_at=datetime.now(timezone.utc).isoformat(),
        runner=runner,
        config_path=str(config_path),
        config_sha256=config_sha,
        argv=argv,
        output_dir=str(output_dir),
    )
    _save(experiment)
    attach_run(strategy.id, exp_id)
    _launch(experiment)
    return experiment


def _build_argv(
    runner: str,
    config_path: Path,
    method: str,
    strategy: str,
    symbol: str,
    params: dict[str, Any],
    exp_id: str,
) -> list[str]:
    python = settings.python
    if runner == "ofmr_pool":
        argv = [
            python,
            "-m",
            "uets_tools.pipelines.uets_trades.src.playback_online.ofmr_pool_pwf",
            "--config",
            str(config_path),
            "--assets",
            symbol,
            "--folds",
            str(params.get("folds", 16)),
            "--seed",
            str(params.get("seed", 84)),
            "--max-rss-gib",
            str(params.get("max_rss_gib", 2.0)),
            "--output",
            str(settings.playback_root / f"{exp_id}_{method}_{strategy}"),
        ]
        for key in ("min_chunk_bars", "max_chunk_bars", "min_chunks", "max_chunks"):
            if key in params:
                argv += [f"--{key.replace('_', '-')}", str(params[key])]
        return argv
    return [
        python,
        "-m",
        "uets_tools.pipelines.uets_trades.src.playback_online",
        "--config",
        str(config_path),
        "--method",
        "pwf" if method == "pwf" else method,
        "--strategy",
        strategy,
        "--symbol",
        symbol,
    ]


def _launch(experiment: Experiment) -> None:
    log_path = _exp_dir() / experiment.id / "run.log"
    log = log_path.open("w", encoding="utf-8", buffering=1)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(settings.root) + os.pathsep + env.get("PYTHONPATH", "")
    try:
        process = subprocess.Popen(
            experiment.argv,
            cwd=str(settings.root),
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=(os.name != "nt"),
        )
    except FileNotFoundError as exc:
        experiment.status = "failed"
        experiment.error = f"could not start research engine: {exc}"
        experiment.finished_at = datetime.now(timezone.utc).isoformat()
        _save(experiment)
        return

    experiment.pid = process.pid
    experiment.status = "running"
    experiment.started_at = datetime.now(timezone.utc).isoformat()
    _save(experiment)

    thread = threading.Thread(target=_supervise, args=(experiment.id, process), daemon=True)
    _monitors[experiment.id] = thread
    thread.start()


def _supervise(exp_id: str, process: subprocess.Popen) -> None:
    budget_bytes = None
    experiment = get_experiment(exp_id)
    budget_bytes = experiment.memory_budget_gib * 2**30
    peak = 0.0
    exceeded = False
    try:
        proc = psutil.Process(process.pid)
        while process.poll() is None:
            try:
                rss = proc.memory_info().rss
                for child in proc.children(recursive=True):
                    try:
                        rss += child.memory_info().rss
                    except psutil.Error:
                        pass
                peak = max(peak, rss)
                if budget_bytes and rss > budget_bytes and not exceeded:
                    exceeded = True
                    # The engine also enforces its own RSS ceiling; this guard
                    # keeps a runaway child from exhausting the host.
                    _terminate(process)
                    break
            except psutil.Error:
                pass
            time.sleep(0.5)
    except psutil.Error:
        pass

    code = process.wait()
    experiment = get_experiment(exp_id)
    experiment.exit_code = code
    experiment.finished_at = datetime.now(timezone.utc).isoformat()
    experiment.peak_rss_gib = round(peak / 2**30, 3) if peak else None
    experiment.budget_exceeded = exceeded
    if exceeded:
        experiment.status = "failed"
        experiment.error = (
            f"killed after exceeding the {experiment.memory_budget_gib:.2f} GiB memory budget"
        )
    elif code == 0:
        experiment.status = "completed"
        experiment.result_run_id = _find_result(experiment)
    else:
        experiment.status = "failed"
        experiment.error = _tail_log(exp_id)
    _save(experiment)


def _terminate(process: subprocess.Popen) -> None:
    try:
        if os.name != "nt":
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
        else:
            process.terminate()
    except Exception:
        pass
    try:
        process.wait(timeout=10)
    except Exception:
        process.kill()


def _find_result(experiment: Experiment) -> str | None:
    """Match the produced playback directory back to the experiment id."""
    prefix = experiment.id
    for playback in catalog.playbacks():
        if playback.run_id.startswith(prefix):
            return playback.run_id
    if experiment.output_dir and Path(experiment.output_dir).exists():
        return Path(experiment.output_dir).name
    return None


def _tail_log(exp_id: str, lines: int = 40) -> str:
    path = _exp_dir() / exp_id / "run.log"
    if not path.exists():
        return "no log output"
    content = path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    return "\n".join(content[-lines:])


def log_for(exp_id: str, tail: int = 400) -> dict[str, Any]:
    get_experiment(exp_id)  # existence check
    path = _exp_dir() / exp_id / "run.log"
    if not path.exists():
        return {"lines": [], "size": 0}
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        lines = handle.readlines()
    return {"lines": [line.rstrip("\n") for line in lines[-tail:]], "size": path.stat().st_size}


def cancel(exp_id: str) -> Experiment:
    experiment = get_experiment(exp_id)
    if experiment.status in {"completed", "failed", "cancelled"}:
        return experiment
    if experiment.pid:
        try:
            process = psutil.Process(experiment.pid)
            for child in process.children(recursive=True):
                child.terminate()
            process.terminate()
        except psutil.Error:
            pass
    experiment.status = "cancelled"
    experiment.finished_at = datetime.now(timezone.utc).isoformat()
    _save(experiment)
    return experiment


def live_memory(exp_id: str) -> dict[str, Any]:
    experiment = get_experiment(exp_id)
    used = 0
    if experiment.pid and experiment.status == "running":
        try:
            process = psutil.Process(experiment.pid)
            used = process.memory_info().rss
            for child in process.children(recursive=True):
                try:
                    used += child.memory_info().rss
                except psutil.Error:
                    pass
        except psutil.Error:
            used = 0
    return {
        "id": exp_id,
        "status": experiment.status,
        "rss_gib": round(used / 2**30, 3) if used else 0.0,
        "budget_gib": experiment.memory_budget_gib,
        "peak_gib": experiment.peak_rss_gib,
        "utilization": round(used / 2**30 / experiment.memory_budget_gib, 4) if used else 0.0,
    }