"""Multi-asset CryptoHFTData playback orchestrator.

Loops over an asset list (e.g. BTCUSDT, ETHUSDT, ...) and builds one
:class:`CryptoHFTBarStream` per ticker — the same per-asset worker pattern
used by live workers (`ofmr@btcusdt`, `ofmr@ethusdt`).

Each asset is played independently through Purged Walk-Forward with strict
online lazy loading from CryptoHFTData (no ccxt, no Binance, no synthetic
fallback in the live data path).
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import yaml

from uetsh.playback.lazy_loader import CryptoHFTBarStream
from uetsh.playback.purged_walk_forward import (
    ChunkTelemetry,
    PathMetrics,
    PurgedWalkForwardRunner,
)


@dataclass
class AssetResult:
    symbol: str
    metrics: list[PathMetrics]
    telemetries: list[ChunkTelemetry]
    download_summary: dict[str, Any]


@dataclass
class MultiAssetResult:
    results: dict[str, AssetResult]
    total_trades: int
    total_bars: int
    start_timestamp_ms: int | None = None
    end_timestamp_ms: int | None = None


def load_config(path: str | None = None) -> dict[str, Any]:
    """Load playback config from YAML.

    Config example (``config/playback_assets.yaml``)::

        mode: playback
        assets:
          - symbol: btcusdt
            start_date: "2025-07-01"
            end_date: "2025-07-02"
          - symbol: ethusdt
            start_date: "2025-07-01"
            end_date: "2025-07-02"
        chunk_size: 2000
        batch_size: 5000
        bar_seconds: 0.0
        fee_bps: 4.0
        starting_capital: 10000.0
        live_display: true
    """
    if path is None:
        path = Path(__file__).resolve().parents[2] / "config" / "playback_assets.yaml"
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def run_multi_asset_playback(
    config: dict[str, Any],
    on_trade: Callable[[str, int, float, str], None] | None = None,
    on_chunk_telemetry: Callable[[ChunkTelemetry], None] | None = None,
    on_batch_loaded: Callable[[int, int, int, str], None] | None = None,
) -> MultiAssetResult:
    """Run PWF playback for every asset in ``config["assets"]``.

    Each asset gets its own :class:`CryptoHFTBarStream` (primed with the first
    5000-bar batch) and its own :class:`PurgedWalkForwardRunner`.  Streams are
    independent — asset selection comes from the config list, not hardcoded
    to BTCUSDT.
    """
    assets = config.get("assets", [])
    if not assets:
        raise ValueError("config['assets'] must be a non-empty list")

    chunk_size = int(config.get("chunk_size", 2000))
    batch_size = int(config.get("batch_size", 5000))
    bar_seconds = float(config.get("bar_seconds", 0.0))
    fee_bps = float(config.get("fee_bps", 4.0))
    starting_capital = float(config.get("starting_capital", 10_000.0))
    live_display = bool(config.get("live_display", True))

    results: dict[str, AssetResult] = {}
    total_trades = 0
    total_bars = 0
    start_ts: int | None = None
    end_ts: int | None = None

    for entry in assets:
        symbol = str(entry["symbol"]).upper()
        start_date = str(entry["start_date"])
        end_date = str(entry["end_date"])

        if live_display:
            print(f"\n{'=' * 78}")
            print(f"[ASSET] {symbol}  {start_date} -> {end_date}")
            print(f"{'=' * 78}")

        # Wire a per-asset batch callback so we can see which asset triggered
        # each lazy load (deterministic evidence of online loading).
        def _make_batch_handler(sym: str):
            def _handler(batch_num: int, count: int, total: int) -> None:
                if live_display:
                    tag = "PRIME" if batch_num == 1 else "INTERRUPT->LOAD"
                    print(
                        f"[LAZY LOAD {tag}] {sym} batch #{batch_num}: "
                        f"+{count:,} bars (total={total:,})"
                    )
                if on_batch_loaded is not None:
                    on_batch_loaded(batch_num, count, total, sym)

            return _handler

        start_ms = int(
            datetime.datetime.fromisoformat(start_date)
            .replace(tzinfo=datetime.timezone.utc)
            .timestamp()
            * 1000
        )
        end_ms = int(
            datetime.datetime.fromisoformat(end_date)
            .replace(tzinfo=datetime.timezone.utc)
            .timestamp()
            * 1000
        )
        stream = CryptoHFTBarStream(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            bar_seconds=bar_seconds,
            batch_size=batch_size,
            source="cryptohftdata",
            on_batch_loaded=_make_batch_handler(symbol),
        )
        stream.set_range(start_ms, end_ms)

        runner = PurgedWalkForwardRunner(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            chunk_size=chunk_size,
            batch_size=batch_size,
            bar_seconds=bar_seconds,
            fee_bps=fee_bps,
            starting_capital=starting_capital,
            source="cryptohftdata",
            live_display=live_display,
            max_bars=None,
            on_trade=on_trade,
            on_chunk_telemetry=on_chunk_telemetry,
            on_batch_loaded=stream.on_batch_loaded,
            stream=stream,
        )
        metrics, telemetries = runner.run()

        results[symbol] = AssetResult(
            symbol=symbol,
            metrics=metrics,
            telemetries=telemetries,
            download_summary=stream.download_summary(),
        )

        total_trades += metrics[0].trades if metrics else 0
        total_bars += sum(t.bars_processed for t in telemetries)
        if telemetries:
            if start_ts is None or telemetries[0].start_timestamp_ms < start_ts:
                start_ts = telemetries[0].start_timestamp_ms
            if end_ts is None or telemetries[-1].end_timestamp_ms > end_ts:
                end_ts = telemetries[-1].end_timestamp_ms

        if live_display:
            m = metrics[0] if metrics else None
            if m:
                print(
                    f"[ASSET DONE] {symbol}: trades={m.trades} | "
                    f"cum_ret={m.cumulative_return:+.2%} | "
                    f"max_drawdown={m.max_drawdown:.2%} | "
                    f"sortino={m.sortino:.2f}"
                )

    return MultiAssetResult(
        results=results,
        total_trades=total_trades,
        total_bars=total_bars,
        start_timestamp_ms=start_ts,
        end_timestamp_ms=end_ts,
    )


def run_from_config_file(config_path: str) -> MultiAssetResult:
    """Convenience: load YAML config and run multi-asset playback."""
    config = load_config(config_path)
    return run_multi_asset_playback(config)
