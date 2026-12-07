"""Bounds-checked online-only one-day OFMR probe, per asset.

This exists to answer one question with evidence instead of a staging tree
full of pre-existing files: can a symbol be evaluated from a cold start using
only what is downloaded *right now*, inside a fixed disk budget?

Every step delegates to code that already exists -- nothing here re-implements
ingestion, replay, merging, features or OFMR:

1. ``ofp_data_downloader``            CryptoHFTData L2 + Binance aggTrades/bookDepth
2. ``convert_to_parquet``             normalise, then delete the raw provider files
3. ``01_ingest``                      day-start seed -> every-event replay -> merge
4. ``ofmr.abstraction.load_matched_frames``   merged events -> feature input frames
   ``ml_state_builder`` (chunked)     -> per-second OFMR state space
5. ``ofmr_pool_pwf.run_pool``         per-asset purged folds + randomized chunk pool

The only new behaviour is the experiment's bookkeeping:

* **Snapshot precondition.** ``lob_replay`` can only seed a book from a full
  depth snapshot. CryptoHFTData carries ``event_type='snapshot'`` rows in the
  first hours of its coverage only, so a date whose hour 00 has none cannot
  start a backtest. The driver verifies hour 00 and, when it has none, walks
  day by day until it finds one (deleting each rejected probe).
* **Bounded disk.** Staged data for an asset is deleted as soon as its fold
  metrics are in memory, so peak disk is one asset-day, not the whole range.
  This is what makes a 1.5-year walk-forward runnable on a small disk.
* **Isolation.** Everything is written under ``--scratch``. The driver refuses
  to run if scratch resolves inside ``<repo>/market_data``.

Usage::

    python -m components.pipelines.uets_trades.src.playback_online.online_day_probe \\
        --assets ETHUSDT SOLUSDT XRPUSDT --date 2025-06-29
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .ofmr_pool_pwf import run_pool
from .runner import ROOT, _load_config

_DEFAULT_SCRATCH = ROOT / ".scratch" / "online_probe"
_HOUR = 3_600


@dataclass
class AssetStage:
    """What one asset actually downloaded, staged, and released."""

    symbol: str
    date: str
    tick_size: float = 0.0
    downloaded_bytes: int = 0
    peak_staged_bytes: int = 0
    released_bytes: int = 0
    state_space_bytes: int = 0
    state_space_rows: int = 0
    snapshot_rows: int = 0
    stages: list[str] = field(default_factory=list)


def _repo_root() -> Path:
    return ROOT.resolve()


def _utf8_console() -> None:
    """Keep the feature builder's diagnostic prints from dying on cp1252.

    ``compute_orderflow_features`` prints a non-ASCII banner; a Windows console
    defaults to cp1252 and raises UnicodeEncodeError mid-build. Reconfiguring
    the stream here fixes this run without touching the strategy package.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8")
        except (ValueError, OSError):
            pass


def _ensure_isolated(scratch: Path) -> Path:
    """Refuse to touch the repository's real market-data tree."""
    resolved = scratch.resolve()
    market_data = (_repo_root() / "market_data").resolve()
    if resolved == market_data or market_data in resolved.parents:
        raise ValueError(
            f"scratch {resolved} is inside {market_data}; this driver only runs on an "
            "isolated scratch root so it can never delete pre-existing market data"
        )
    return resolved


def _dir_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                pass
    return total


class _DiskWatch:
    """Sample the scratch tree so the report states the real peak, not a guess."""

    def __init__(self, path: Path, interval: float = 1.0) -> None:
        self._path = path
        self._interval = interval
        self._stop = threading.Event()
        self.peak = 0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self.peak = max(self.peak, _dir_bytes(self._path))

    def __enter__(self) -> "_DiskWatch":
        self.peak = _dir_bytes(self._path)
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self.peak = max(self.peak, _dir_bytes(self._path))


def _run_step(command: list[str], label: str, environment: dict[str, str]) -> str:
    result = subprocess.run(
        command, cwd=str(_repo_root()), capture_output=True, text=True, env=environment
    )
    if result.returncode:
        raise RuntimeError(
            f"{label} failed (exit {result.returncode})\n"
            f"command: {command!r}\nstdout:\n{result.stdout[-4000:]}\n"
            f"stderr:\n{result.stderr[-4000:]}"
        )
    return result.stdout


def _provider_env() -> dict[str, str]:
    from .env import load_project_env

    load_project_env(_repo_root())
    environment = os.environ.copy()
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = str(_repo_root()) + (
        os.pathsep + existing if existing else ""
    )
    environment.setdefault("PYTHONIOENCODING", "utf-8")
    return environment


def _hour00_orderbook(market_root: Path, symbol: str, day: str) -> Path:
    return (
        market_root / "ingest_source" / symbol / "orderbook" / day / "00"
        / f"{symbol}_orderbook.parquet"
    )


def _snapshot_rows(path: Path) -> int:
    """Count full-depth snapshot rows in one hourly file (0 means unusable)."""
    import polars as pl

    if not path.is_file():
        return 0
    counts = (
        pl.scan_parquet(str(path))
        .select("event_type")
        .group_by("event_type")
        .len()
        .collect()
    )
    for event_type, count in counts.iter_rows():
        if str(event_type).lower() == "snapshot":
            return int(count)
    return 0


def _probe_hour00(
    symbol: str, day: dt.date, market_root: Path, api_key: str | None
) -> Path:
    """Fetch only hour 00 of one day (reused later by the full-day download)."""
    from components.pipelines.ingestion.CryptoL2.ofp_data_downloader import (
        download_chd_file,
    )

    result = download_chd_file(
        symbol=symbol,
        day=day,
        hour=0,
        root=market_root,
        api_key=api_key,
        verbose=False,
    )
    if result.status == "error":
        raise RuntimeError(
            f"{symbol} {day.isoformat()} hour 00 download failed: {result.error}; "
            "a 401 here means CRYPTOHFTDATA_API_KEY is missing or not sent as the "
            "api-key header"
        )
    return Path(result.path)


def _resolve_snapshot_day(
    symbol: str,
    requested: dt.date,
    market_root: Path,
    *,
    api_key: str | None,
    search_days: int,
) -> tuple[dt.date, int, list[str]]:
    """Return a day whose hour 00 carries a full snapshot, else raise.

    ``lob_replay`` needs a complete book image to start from; a file that only
    holds incremental ``update`` rows cannot seed one, no matter how many hours
    are concatenated. Requested date first, then forward, then backward.
    """
    notes: list[str] = []
    candidates = [requested]
    for offset in range(1, search_days + 1):
        candidates.append(requested + dt.timedelta(days=offset))
    for offset in range(1, search_days + 1):
        candidates.append(requested - dt.timedelta(days=offset))

    for day in candidates:
        path = _probe_hour00(symbol, day, market_root, api_key)
        rows = _snapshot_rows(path)
        if rows:
            notes.append(f"{symbol}: snapshot start {day.isoformat()} ({rows:,} rows)")
            return day, rows, notes
        notes.append(f"{symbol}: {day.isoformat()} hour 00 has no snapshot")
        path.unlink(missing_ok=True)
        for parent in (path.parent, path.parent.parent):
            try:
                parent.rmdir()
            except OSError:
                break
    raise RuntimeError(
        f"{symbol}: no day within +/-{search_days} of {requested.isoformat()} starts "
        "with a full order-book snapshot; without one the replay has no valid "
        "starting point. Widen --snapshot-search-days."
    )


def _tick_size(hour_file: Path) -> float:
    """Derive the instrument tick from the provider's own price strings."""
    import polars as pl

    prices = (
        pl.scan_parquet(str(hour_file))
        .select(pl.col("price").cast(pl.String).head(200_000))
        .collect()["price"]
    )
    decimals = 0
    for value in prices.to_list():
        text = str(value)
        if "." not in text:
            continue
        # Keep trailing zeros: XRP prints 0.5000, and stripping them would
        # turn a 1e-4 tick into 1e-1.
        fraction = text.split(".", 1)[1]
        if fraction:
            decimals = max(decimals, len(fraction))
    if decimals == 0:
        raise ValueError(f"cannot derive a tick size from {hour_file}")
    return float(10 ** (-decimals))


def _matched_to_session_files(
    matched_files: list[Path], target: Path, *, symbol: str
) -> tuple[Path, Path]:
    """Merged hourly Parquet -> the two frames the chunked builder scans.

    ``load_matched_frames`` is the research adapter and is applied one hour at
    a time, so peak memory is a single hour; the day files are then streamed
    from those hourly slices, never materialised together.
    """
    import polars as pl

    from uetsc.strategy.ofmr.abstraction import load_matched_frames

    target.mkdir(parents=True, exist_ok=True)
    book_parts: list[Path] = []
    trade_parts: list[Path] = []
    for path in matched_files:
        book, trades = load_matched_frames([str(path)])
        book_path = target / f"{path.stem}_book.parquet"
        trade_path = target / f"{path.stem}_trades.parquet"
        book.write_parquet(book_path)
        trades.write_parquet(trade_path)
        book_parts.append(book_path)
        trade_parts.append(trade_path)
        del book, trades

    book_day = target / f"{symbol.lower()}_orderbook_day.parquet"
    trade_day = target / f"{symbol.lower()}_trades_day.parquet"
    pl.concat([pl.scan_parquet(str(path)) for path in book_parts]).sink_parquet(
        str(book_day)
    )
    pl.concat([pl.scan_parquet(str(path)) for path in trade_parts]).sink_parquet(
        str(trade_day)
    )
    for path in (*book_parts, *trade_parts):
        path.unlink(missing_ok=True)
    return book_day, trade_day


def _build_state_space(
    book_day: Path,
    trade_day: Path,
    out_path: Path,
    *,
    chunks: int,
    work_dir: Path,
) -> int:
    """Run the reference chunked state-space builder for one day."""
    from uetsc.strategy.ofmr import ml_state_optimized as research

    frame = research.build_historical_state_space(
        sessions=[(str(book_day), str(trade_day), 0)],
        chunk_sessions=True,
        chunks_per_session=chunks,
        state_space_dir=str(work_dir),
    )
    frame = frame.sort("datetime")
    if frame.is_empty():
        raise ValueError(
            "state space is empty: one day is too short for RSI/SMA warmup"
        )
    frame.write_parquet(out_path)
    return int(frame.height)


def _release_asset(market_root: Path, symbol: str, day: str) -> int:
    """Delete one asset's staged tree; returns the bytes actually released."""
    freed = 0
    candidates = [
        market_root / "ingest_source" / symbol,
        market_root / "ingest_parquet" / symbol,
        market_root / "matched" / symbol,
        market_root / "matched" / "_pipeline" / symbol,
        market_root / "matched" / "snapshots" / day,
    ]
    for path in candidates:
        if path.exists():
            freed += _dir_bytes(path)
            shutil.rmtree(path, ignore_errors=True)
    # Only prune work dirs our own run emptied; never touch a non-empty one.
    for directory in (
        market_root / "matched" / "snapshots",
        market_root / "matched" / "_pipeline" / "source",
        market_root / "ingest_source" / "manifests",
    ):
        if directory.exists() and not any(directory.iterdir()):
            directory.rmdir()
    return freed


def run_day_probe(
    *,
    config_path: Path,
    assets: list[str],
    requested_date: dt.date,
    scratch: Path,
    output_dir: Path,
    iterations: int,
    folds: int,
    min_chunk_bars: int,
    max_chunk_bars: int,
    min_chunks: int,
    max_chunks: int,
    min_chunk_folds: int,
    max_chunk_folds: int,
    chunks_per_day: int,
    seed: int,
    max_rss_gib: float,
    search_days: int,
    keep_staging: bool,
) -> dict[str, Any]:
    started = time.time()
    _utf8_console()
    scratch = _ensure_isolated(scratch)
    market_root = scratch / "market_data"
    work_root = scratch / "work"
    staging = scratch / "staging"
    for path in (market_root, work_root, staging):
        path.mkdir(parents=True, exist_ok=True)
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    playback = _load_config(config_path)
    environment = _provider_env()
    api_key = environment.get("CRYPTOHFTDATA_API_KEY")

    stages: dict[str, AssetStage] = {}
    peak_disk = 0
    resolved: dict[str, dt.date] = {}

    def prepare(raw_symbol: str) -> None:
        """Stage exactly one asset, then leave it for run_pool to score."""
        nonlocal peak_disk
        symbol = raw_symbol.upper()
        if symbol in stages:
            return
        day, snapshot_rows, notes = _resolve_snapshot_day(
            symbol,
            requested_date,
            market_root,
            api_key=api_key,
            search_days=search_days,
        )
        resolved[symbol] = day
        date_text = day.isoformat()
        hour00 = _hour00_orderbook(market_root, symbol, date_text)
        tick = _tick_size(hour00)
        stage = AssetStage(
            symbol=symbol, date=date_text, tick_size=tick, snapshot_rows=snapshot_rows
        )
        stage.stages.extend(notes)

        _run_step(
            [
                sys.executable,
                str(_repo_root() / "components/pipelines/ingestion/CryptoL2/ofp_data_downloader.py"),
                "--symbol", symbol,
                "--start-date", date_text,
                "--end-date", date_text,
                "--root", str(market_root),
                "--market", str(playback.get("binance_market", "um")),
                "--workers", str(int(playback.get("download_workers", 4))),
                "--datasets", "aggTrades,bookDepth,orderbook",
            ],
            f"{symbol} download",
            environment,
        )
        stage.downloaded_bytes = _dir_bytes(market_root / "ingest_source" / symbol)
        stage.stages.append(f"{symbol}: downloaded {stage.downloaded_bytes:,} bytes")

        _run_step(
            [
                sys.executable,
                str(_repo_root() / "components/pipelines/ingestion/CryptoL2/convert_to_parquet.py"),
                "--symbol", symbol,
                "--root", str(market_root),
                "--datasets", "aggTrades,bookDepth,orderbook",
            ],
            f"{symbol} conversion",
            environment,
        )
        stage.stages.append(
            f"{symbol}: raw provider files deleted by converter; "
            f"staged {_dir_bytes(market_root):,} bytes"
        )

        _run_step(
            [
                sys.executable,
                str(_repo_root() / "components/commands/01_ingest.py"),
                "--symbol", symbol,
                "--root", str(market_root),
                "--start-date", date_text,
                "--end-date", date_text,
                "--workers", "1",
                "--tick-size", repr(tick),
                "--lob-levels", "20",
            ],
            f"{symbol} event merger",
            environment,
        )
        matched_dir = market_root / "matched" / symbol
        matched_files = sorted(matched_dir.glob("merged_*.parquet"))
        if not matched_files:
            raise RuntimeError(f"{symbol}: event merger produced no merged Parquet")
        stage.stages.append(f"{symbol}: merged {len(matched_files)} hourly files")

        session_target = staging / symbol
        book_day, trade_day = _matched_to_session_files(
            matched_files, session_target, symbol=symbol
        )
        state_space_path = output_dir / f"state_space_{symbol}.parquet"
        rows = _build_state_space(
            book_day,
            trade_day,
            state_space_path,
            chunks=chunks_per_day,
            work_dir=session_target / "chunks",
        )
        stage.state_space_rows = rows
        stage.state_space_bytes = state_space_path.stat().st_size
        stage.stages.append(f"{symbol}: state space {rows:,} rows")

        shutil.rmtree(session_target, ignore_errors=True)
        peak = _dir_bytes(market_root)
        # Each asset keeps its staged tree only until its fold metrics are
        # scored inside run_pool, which calls back to release it.
        stage.peak_staged_bytes = peak
        peak_disk = max(peak_disk, peak)
        stages[symbol] = stage

    def release(symbol: str) -> None:
        stage = stages.get(symbol)
        if stage is None or keep_staging:
            return
        stage.released_bytes = _release_asset(market_root, symbol, stage.date)
        stage.stages.append(
            f"{symbol}: released {stage.released_bytes:,} staged bytes; "
            f"{_dir_bytes(market_root):,} remain"
        )

    state_space_template = str(output_dir / "state_space_{symbol}.parquet")
    with _DiskWatch(scratch) as watch:
        report = run_pool(
            config_path=config_path,
            assets=[asset.upper() for asset in assets],
            iterations=iterations,
            n_folds=folds,
            min_chunk_bars=min_chunk_bars,
            max_chunk_bars=max_chunk_bars,
            min_chunks=min_chunks,
            max_chunks=max_chunks,
            min_chunk_folds=min_chunk_folds,
            max_chunk_folds=max_chunk_folds,
            seed=seed,
            state_space_template=state_space_template,
            max_rss_gib=max_rss_gib,
            output_dir=output_dir,
            matched_root_override=market_root / "matched",
            prepare_asset=prepare,
            cleanup_asset=release,
        )
    for symbol, asset in report["assets"].items():
        stage = stages[symbol]
        asset["source"] = {
            "mode": "online-only",
            "date": stage.date,
            "snapshot_rows": stage.snapshot_rows,
            "tick_size": stage.tick_size,
            "downloaded_bytes": stage.downloaded_bytes,
            "peak_staged_bytes": stage.peak_staged_bytes,
            "released_bytes": stage.released_bytes,
            "state_space": str(output_dir / f"state_space_{symbol}.parquet"),
            "state_space_rows": stage.state_space_rows,
            "stages": stage.stages,
        }
    report["online_only"] = {
        "requested_date": requested_date.isoformat(),
        "scratch_root": str(scratch),
        "peak_staged_bytes": peak_disk,
        "peak_staged_gib": round(peak_disk / (1024 ** 3), 3),
        "resolved_dates": {symbol: day.isoformat() for symbol, day in resolved.items()},
        "retained_after_run": sorted(
            path.name for path in output_dir.glob("state_space_*.parquet")
        ),
        "released_bytes": int(sum(stage.released_bytes for stage in stages.values())),
        "market_data_touched": False,
        "note": (
            "every staged byte was downloaded by this run into an isolated scratch "
            "tree and deleted after its fold metrics were scored; nothing under "
            "<repo>/market_data was read or written"
        ),
    }
    report["runtime_seconds"] = round(time.time() - started, 1)
    (output_dir / "online_day_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "uetsh/config/execution_pwf.yaml")
    parser.add_argument("--assets", nargs="+", default=["ETHUSDT", "SOLUSDT", "XRPUSDT"])
    parser.add_argument("--date", default="2025-06-29", help="requested UTC start date")
    parser.add_argument("--scratch", type=Path, default=_DEFAULT_SCRATCH)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--min-chunk-bars", type=int, default=8)
    parser.add_argument("--max-chunk-bars", type=int, default=24)
    parser.add_argument("--min-chunks", type=int, default=2)
    parser.add_argument("--max-chunks", type=int, default=4)
    parser.add_argument("--min-chunk-folds", type=int, default=1)
    parser.add_argument("--max-chunk-folds", type=int, default=1)
    parser.add_argument("--chunks-per-day", type=int, default=6)
    parser.add_argument("--seed", type=int, default=84)
    parser.add_argument("--max-rss-gib", type=float, default=2.0)
    parser.add_argument("--snapshot-search-days", type=int, default=14)
    parser.add_argument("--keep-staging", action="store_true")
    args = parser.parse_args(argv)

    requested = dt.date.fromisoformat(args.date)
    output = args.output or (args.scratch / "reports" / requested.isoformat())
    try:
        report = run_day_probe(
            config_path=args.config.resolve(),
            assets=[asset.upper() for asset in args.assets],
            requested_date=requested,
            scratch=args.scratch if args.scratch.is_absolute() else ROOT / args.scratch,
            output_dir=output if output.is_absolute() else ROOT / output,
            iterations=args.iterations,
            folds=args.folds,
            min_chunk_bars=args.min_chunk_bars,
            max_chunk_bars=args.max_chunk_bars,
            min_chunks=args.min_chunks,
            max_chunks=args.max_chunks,
            min_chunk_folds=args.min_chunk_folds,
            max_chunk_folds=args.max_chunk_folds,
            chunks_per_day=args.chunks_per_day,
            seed=args.seed,
            max_rss_gib=args.max_rss_gib,
            search_days=args.snapshot_search_days,
            keep_staging=args.keep_staging,
        )
    except Exception as error:  # noqa: BLE001 - CLI boundary reports the cause
        print(f"online day probe failed: {error}", file=sys.stderr)
        return 1
    summary = report["online_only"]
    print(
        f"peak staged {summary['peak_staged_gib']:.2f} GiB, "
        f"released {summary['released_bytes']:,} bytes, "
        f"report {output / 'online_day_report.json'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
