#!/usr/bin/env python3
"""Randomized multi-asset ensemble of purged OFMR out-of-sample folds.

Each selected fold comes from the configured purged walk-forward model catalog.
The command randomizes the asset assigned to each segment, the number of
segments per iteration, and the number of adjacent OOS folds grouped per
segment. Models are scored once per asset, then the deterministic seeded
sampler runs the requested number of portfolio paths. This does not retrain
models on newly randomized dates; use a per-asset catalog produced by the OFMR
purged trainer when asset-specific refitting is required.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _catalog(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    models = data.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError(f"fold catalog is empty: {path}")
    models = sorted(models, key=lambda item: int(item["test_start_ms"]))
    for previous, current in zip(models, models[1:]):
        if int(current["test_start_ms"]) <= int(previous["test_end_ms"]):
            raise ValueError(f"overlapping purged fold windows in {path}")
    for model in models:
        if not Path(str(model["model"])).is_absolute():
            model["model"] = str((path.parent / str(model["model"])).resolve())
    return models


def _sample_plan(
    fold_counts: dict[str, int], *, iterations: int, min_chunks: int,
    max_chunks: int, min_chunk_folds: int, max_chunk_folds: int, seed: int,
) -> list[list[dict[str, Any]]]:
    rng = random.Random(seed)
    assets = sorted(symbol for symbol, count in fold_counts.items() if count > 0)
    if not assets:
        raise ValueError("no assets have usable purged OFMR folds")
    plans: list[list[dict[str, Any]]] = []
    for iteration in range(iterations):
        chunk_count = rng.randint(min_chunks, max_chunks)
        chunks: list[dict[str, Any]] = []
        for _ in range(chunk_count):
            symbol = rng.choice(assets)
            count = fold_counts[symbol]
            width = min(rng.randint(min_chunk_folds, max_chunk_folds), count)
            first = rng.randint(0, count - width)
            chunks.append({
                "symbol": symbol,
                "first_fold_index": first,
                "fold_count": width,
                "fold_indices": list(range(first, first + width)),
            })
        plans.append(chunks)
    return plans


def _combine(metrics: list[Any]) -> dict[str, float | int]:
    trades = sum(int(metric.trades) for metric in metrics)
    expectancy = (
        sum(float(metric.expectancy_per_trade) * int(metric.trades) for metric in metrics)
        / trades if trades else 0.0
    )
    cumulative = 1.0
    for metric in metrics:
        cumulative *= 1.0 + float(metric.cumulative_return)
    return {
        "cumulative_return": cumulative - 1.0,
        "expectancy_per_trade": expectancy,
        "max_drawdown": max((float(metric.max_drawdown) for metric in metrics), default=0.0),
        "sortino": statistics.mean(float(metric.sortino) for metric in metrics) if metrics else 0.0,
        "trades": trades,
        "folds": len(metrics),
    }


def _quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _run(args: argparse.Namespace) -> dict[str, Any]:
    from components.pipelines.uets_trades.src.playback_online.runner import (
        _ensure_remote_market_data,
        _load_config,
        _ofmr_walk_forward_metrics,
    )

    config_path = args.config.resolve()
    playback = _load_config(config_path)
    remote = dict(playback.get("remote_market_data", {}))
    default_catalog = Path(args.catalog or playback.get("walk_forward", {}).get(
        "model_catalog", "build/walkforward_models/catalog.json"
    ))
    if not default_catalog.is_absolute():
        default_catalog = ROOT / default_catalog
    base_models = _catalog(default_catalog)
    start = dt.datetime.fromtimestamp(
        min(int(model["test_start_ms"]) for model in base_models) / 1000,
        tz=dt.timezone.utc,
    ).date()
    end = dt.datetime.fromtimestamp(
        max(int(model["test_end_ms"]) for model in base_models) / 1000,
        tz=dt.timezone.utc,
    ).date() + dt.timedelta(days=1)
    if start < dt.date(2025, 6, 28):
        raise ValueError("catalog test window predates CryptoHFTData order-book coverage")

    raw_assets = args.assets or playback.get("symbols") or [remote.get("symbol", "BTCUSDT")]
    assets = list(dict.fromkeys(str(item).upper() for item in raw_assets))
    scores: dict[str, list[Any]] = {}
    input_report: dict[str, Any] = {}
    for symbol in assets:
        catalog = Path(args.catalog_template.format(symbol=symbol)) if args.catalog_template else default_catalog
        if not catalog.is_absolute():
            catalog = ROOT / catalog
        models = _catalog(catalog)
        offline = dict(playback.get("cryptol2_offline", {}))
        market_root = Path(str(offline.get("root", "market_data/matched")))
        if not market_root.is_absolute():
            market_root = ROOT / market_root
        files = sorted((market_root / symbol).glob("merged_*.parquet"))
        fetched = False
        if not files and args.fetch_missing:
            request = dict(remote)
            request.update({"symbol": symbol, "start_date": start.isoformat(), "end_date": end.isoformat()})
            merged_root, _, _ = _ensure_remote_market_data(symbol, request)
            files = sorted((merged_root / symbol).glob("merged_*.parquet"))
            fetched = True
        if not files:
            raise FileNotFoundError(
                f"no event_merger Parquet for {symbol}; tried {market_root / symbol}; "
                "pass --fetch-missing to fetch Binance aggTrades + CryptoHFTData order book"
            )
        input_bytes = sum(path.stat().st_size for path in files)
        input_gib = input_bytes / (1024 ** 3)
        if input_gib > args.max_input_gib:
            raise RuntimeError(
                f"{symbol} matched Parquet totals {input_gib:.2f} GiB, above the "
                f"{args.max_input_gib:.2f} GiB safety limit. Rust OFMR playback "
                "currently retains decoded rows for the whole selected tape; "
                "a memory-bounded Rust stream is required before scoring this range."
            )
        symbol_playback = dict(playback)
        symbol_playback["strategy"] = dict(playback.get("strategy", {}), type="ofmr")
        symbol_playback["walk_forward"] = dict(playback.get("walk_forward", {}), model_catalog=str(catalog))
        symbol_playback["cryptol2_offline"] = {
            **offline,
            "root": str(market_root),
            "symbol": symbol,
            "path_glob": str(market_root / symbol / "merged_*.parquet"),
            "walk_forward": {"model_catalog": str(catalog)},
            # Cross-asset OOS counts legitimately differ from the training
            # asset's counts; folds remain chronological and purged.
            "strict_catalog_rows": False,
        }
        symbol_playback["method"] = "purged_walk_forward"
        metrics = _ofmr_walk_forward_metrics(symbol_playback, "cryptol2_offline")
        if len(metrics) != len(models):
            raise ValueError(f"{symbol}: got {len(metrics)} scored folds; catalog has {len(models)}")
        scores[symbol] = metrics
        input_report[symbol] = {
            "files": len(files),
            "compressed_input_bytes": input_bytes,
            "compressed_input_gib": round(input_gib, 3),
            "catalog_folds": len(models),
            "scored_folds": len(metrics),
            "data_root": str(market_root / symbol),
            "fetched_during_run": fetched,
            "oos_start_utc": start.isoformat(),
            "oos_end_exclusive_utc": end.isoformat(),
        }

    plans = _sample_plan(
        {symbol: len(items) for symbol, items in scores.items()},
        iterations=args.iterations,
        min_chunks=args.min_chunks,
        max_chunks=args.max_chunks,
        min_chunk_folds=args.min_chunk_folds,
        max_chunk_folds=args.max_chunk_folds,
        seed=args.seed,
    )
    runs: list[dict[str, Any]] = []
    for index, chunks in enumerate(plans):
        chunk_results = []
        for chunk in chunks:
            selected = scores[chunk["symbol"]][
                chunk["first_fold_index"]:chunk["first_fold_index"] + chunk["fold_count"]
            ]
            chunk_results.append({**chunk, **_combine(selected)})
        combined = _combine([type("Metric", (), result) for result in chunk_results])
        runs.append({"iteration": index + 1, **combined, "chunks": chunk_results})

    returns = [float(run["cumulative_return"]) for run in runs]
    drawdowns = [float(run["max_drawdown"]) for run in runs]
    report = {
        "experiment": "randomized_multi_asset_ofmr_purged_walk_forward",
        "seed": args.seed,
        "iterations": args.iterations,
        "assets": assets,
        "randomized_chunks_per_iteration": [args.min_chunks, args.max_chunks],
        "adjacent_purged_oos_folds_per_chunk": [args.min_chunk_folds, args.max_chunk_folds],
        "method": "seeded random asset assignment + contiguous fold blocks from purged OFMR OOS catalog",
        "training_note": "models are reused from the supplied purged-fold catalogs; randomized runs do not refit models",
        "input_coverage": input_report,
        "summary": {
            "median_return": statistics.median(returns),
            "return_p05": _quantile(returns, 0.05),
            "return_p95": _quantile(returns, 0.95),
            "median_max_drawdown": statistics.median(drawdowns),
            "total_trades": sum(int(run["trades"]) for run in runs),
            "runs_with_trades": sum(int(run["trades"] > 0) for run in runs),
        },
        "runs": runs,
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    text_path = output.with_suffix(".txt")
    summary = report["summary"]
    text_path.write_text(
        "Randomized multi-asset OFMR PWF report\n"
        f"seed={args.seed} iterations={args.iterations} assets={','.join(assets)}\n"
        f"random_chunks={args.min_chunks}..{args.max_chunks} "
        f"folds_per_chunk={args.min_chunk_folds}..{args.max_chunk_folds}\n"
        f"median_return={summary['median_return']:.8f} "
        f"p05={summary['return_p05']:.8f} p95={summary['return_p95']:.8f}\n"
        f"median_max_drawdown={summary['median_max_drawdown']:.8f} "
        f"total_trades={summary['total_trades']} "
        f"runs_with_trades={summary['runs_with_trades']}/{args.iterations}\n"
        f"JSON details: {output}\n",
        encoding="utf-8",
    )
    print(text_path.read_text(encoding="utf-8"), end="")
    print(f"RANDOMIZED_OFMR_PWF_PROOF chunks={sum(len(run['chunks']) for run in runs)} assets={len(assets)} report={output}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "uetsh/config/execution_pwf.yaml")
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--catalog-template", help="per-asset catalog path containing {symbol}")
    parser.add_argument("--assets", nargs="+", help="e.g. BTCUSDT ETHUSDT SOLUSDT")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--min-chunks", type=int, default=20)
    parser.add_argument("--max-chunks", type=int, default=50)
    parser.add_argument("--min-chunk-folds", type=int, default=1)
    parser.add_argument("--max-chunk-folds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=84)
    parser.add_argument("--max-input-gib", type=float, default=2.0,
                        help="fail closed above this compressed input size (Rust OFMR currently materializes decoded rows)")
    parser.add_argument("--fetch-missing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=Path, default=ROOT / "market_data/playback/randomized_ofmr_pwf.json")
    args = parser.parse_args(argv)
    if args.iterations < 1 or not 1 <= args.min_chunks <= args.max_chunks:
        parser.error("iterations and chunk-count bounds must be positive")
    if not 1 <= args.min_chunk_folds <= args.max_chunk_folds:
        parser.error("folds-per-chunk bounds must be positive")
    if args.max_input_gib <= 0:
        parser.error("max-input-gib must be positive")
    try:
        _run(args)
    except Exception as error:
        print(f"randomized OFMR PWF failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
