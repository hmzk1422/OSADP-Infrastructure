"""Randomized-chunk purged walk-forward over the real OFMR strategy.

This module is a driver around the uets_tools that already implement OFMR:

* ``_ofmr_research_frame`` (runner) builds the research frame from a per-asset
  state space with the exact research labeling/deduplication/zone rules.
* ``_ofmr_walk_forward_metrics`` (runner) scores each exported fold with the
  research signal, barrier, fee and risk-normalisation rules.
* ``uets_cold.strategy.ofmr.ml_state_optimized`` supplies the barrier labeler, the
  deduplication, the purge horizon and the LGBM classifier definition.

The only thing added here is the experiment structure requested for the pool:

1. Each asset in the configured pool is trained separately (one model set per
   asset, never a model trained on another asset).
2. Test windows are randomly sized contiguous blocks (``min_chunk_bars`` ..
   ``max_chunk_bars``) laid out chronologically after an initial training
   block. Every fold trains only on purged history before its test window.
3. N seeded iterations sample random contiguous blocks of those already-pure
   OOS folds across the asset pool and report the combined path statistics.

Nothing is hardcoded about the strategy: threshold, fee, barriers, RR, purge
horizon, lockout and risk fraction all come from the UETSH configuration that
``_load_config`` and the OFMR strategy bundle already expose.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .runner import (
    ROOT,
    PathMetrics,
    _load_config,
    _ofmr_research_frame,
    _ofmr_walk_forward_metrics,
)

# Same classifier as the research walk-forward export (ml_state_optimized.py,
# STEP 6a). Kept in one place here so folds cannot silently drift from it.
_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "learning_rate": 0.01,
    "max_depth": 3,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "class_weight": "balanced",
    "n_jobs": 1,
    "verbose": -1,
}

_MIN_INITIAL_TRAIN_FRACTION = 0.35  # same floor as purged_chronological_splits
_MIN_TRAIN_ROWS = 40                # same guard as the CPCV path


@dataclass(frozen=True)
class Fold:
    fold: int
    train_rows: int
    test_rows: int
    test_start_ms: int
    test_end_ms: int
    width_bars: int
    purged_rows: int


def _nanoseconds_multiplier(dtype: Any) -> int:
    """Rows per nanosecond multiplier for a Polars datetime column."""
    unit = getattr(dtype, "time_unit", None)
    mapping = {"ns": 1, "us": 1_000, "ms": 1_000_000}
    try:
        return mapping[unit]
    except KeyError as error:
        raise ValueError(f"unsupported state-space datetime unit: {dtype!r}") from error


def _random_purged_folds(
    timestamps_ns: np.ndarray,
    *,
    n_folds: int,
    min_chunk_bars: int,
    max_chunk_bars: int,
    purge_ns: int,
    seed: int,
) -> list[tuple[int, np.ndarray, np.ndarray, int]]:
    """Randomly sized contiguous test blocks with purged expanding training.

    The test windows never overlap and are separated by ``purge_ns`` so one
    block's barrier horizon (and embargo) cannot reach into the next. Training
    rows are only those whose own label horizon ends before the test window
    starts, which is the purge rule used by the research splitter.
    """
    if min_chunk_bars < 1 or max_chunk_bars < min_chunk_bars:
        raise ValueError("random chunk bounds must satisfy 1 <= min <= max")
    n = len(timestamps_ns)
    # Same floor the CPCV path applies: a fold needs _MIN_TRAIN_ROWS usable
    # training rows after the purge, not twice that. Both sides of the purge
    # are still enforced below, so a short (single-day) tape yields fewer,
    # smaller folds instead of silently skipping the purge requirement.
    minimum_train = max(int(n * _MIN_INITIAL_TRAIN_FRACTION), _MIN_TRAIN_ROWS)
    cursor = minimum_train
    rng = np.random.default_rng(seed)
    folds: list[tuple[int, np.ndarray, np.ndarray, int]] = []
    while len(folds) < n_folds:
        width = int(rng.integers(min_chunk_bars, max_chunk_bars + 1))
        start = cursor
        # The final window takes whatever remains, provided it is still at
        # least min_chunk_bars wide. Without this a short tape could reject
        # every fold and report "too short" while a valid purged test window
        # existed at the tail.
        end = min(start + width, n)
        if end - start < min_chunk_bars:
            break
        test_start_ns = int(timestamps_ns[start])
        possible = np.arange(0, start)
        train = possible[timestamps_ns[possible] + purge_ns < test_start_ns]
        if len(train) < _MIN_TRAIN_ROWS:
            cursor = end
            continue
        purged = start - len(train)
        test = np.arange(start, end)
        folds.append((len(folds), train, test, purged))
        # Leave a full purge gap between consecutive test blocks.
        cursor = end + int(np.searchsorted(timestamps_ns[end - 1:], timestamps_ns[end - 1] + purge_ns, side="left"))
    return folds


def _train_asset(
    symbol: str,
    *,
    playback: dict[str, Any],
    state_space_path: Path,
    matched_files: list[Path],
    output_dir: Path,
    n_folds: int,
    min_chunk_bars: int,
    max_chunk_bars: int,
    seed: int,
) -> tuple[list[Fold], list[str], dict[str, Any]]:
    """Fit one purged fold model set from this asset's own state space."""
    import lightgbm as lgb
    import polars as pl

    from uets_cold.strategy.ofmr import ml_state_optimized as research

    frame, features = _ofmr_research_frame(state_space_path)
    to_ns = _nanoseconds_multiplier(frame.schema["datetime"])
    timestamps_ns = frame["datetime"].cast(pl.Int64).to_numpy() * to_ns

    labels = frame["target"].to_numpy()
    X = frame.select(features).to_numpy()
    y = (labels == research.LABEL_WIN).astype(np.int8)
    usable = np.isfinite(X).all(axis=1) & np.isin(labels, (research.LABEL_LOSS, research.LABEL_WIN))

    timestamps_ms = timestamps_ns // 1_000_000
    purge_ns = int((research.LOOKAHEAD_SECONDS + research.EMBARGO_SECONDS) * 1_000_000_000)
    candidates = _random_purged_folds(
        timestamps_ns,
        n_folds=n_folds,
        min_chunk_bars=min_chunk_bars,
        max_chunk_bars=max_chunk_bars,
        purge_ns=purge_ns,
        seed=seed,
    )
    if not candidates:
        raise ValueError(
            f"{symbol}: the {len(timestamps_ns)}-bar state space is too short for "
            f"{n_folds} x [{min_chunk_bars},{max_chunk_bars}]-bar folds"
        )

    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    catalog: dict[str, Any] = {"symbol": symbol, "models": []}
    folds: list[Fold] = []
    for index, train_index, test_index, purged in candidates:
        train_index = train_index[usable[train_index]]
        if len(train_index) < _MIN_TRAIN_ROWS or len(np.unique(y[train_index])) < 2:
            continue
        classifier = lgb.LGBMClassifier(**_LGBM_PARAMS, random_state=seed)
        classifier.fit(X[train_index], y[train_index])
        model_name = f"fold_{index + 1:03d}.txt"
        classifier.booster_.save_model(str(model_dir / model_name))
        start_ms = int(timestamps_ms[test_index[0]])
        end_ms = int(timestamps_ms[test_index[-1]])
        # Exactly what the evaluator will count inside the inclusive window.
        test_rows = int(np.count_nonzero((timestamps_ms >= start_ms) & (timestamps_ms <= end_ms)))
        catalog["models"].append({
            "fold": index + 1,
            "model": str(Path("models") / model_name),
            "test_start_ms": start_ms,
            "test_end_ms": end_ms,
            "train_rows": int(len(train_index)),
            "test_rows": test_rows,
        })
        folds.append(Fold(
            fold=index + 1,
            train_rows=int(len(train_index)),
            test_rows=test_rows,
            test_start_ms=start_ms,
            test_end_ms=end_ms,
            width_bars=int(len(test_index)),
            purged_rows=int(purged),
        ))
    if not folds:
        raise ValueError(f"{symbol}: no purged fold had a usable two-class training set")

    catalog_path = output_dir / "catalog.json"
    catalog_path.write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    stats = {
        "state_space": str(state_space_path),
        "state_space_rows": int(frame.height),
        "bars": int(len(timestamps_ns)),
        "features": features,
        "label_wins": int(np.count_nonzero(labels == research.LABEL_WIN)),
        "label_losses": int(np.count_nonzero(labels == research.LABEL_LOSS)),
        "purge_ns": purge_ns,
        "matched_files": len(matched_files),
        "matched_bytes": int(sum(path.stat().st_size for path in matched_files)),
        "start": str(frame["datetime"].min()),
        "end": str(frame["datetime"].max()),
    }
    return folds, [str(model["model"]) for model in catalog["models"]], {
        "catalog": catalog_path, "stats": stats, "prepared": (frame, features),
    }


def _score_asset(
    symbol: str,
    *,
    playback: dict[str, Any],
    state_space_path: Path,
    catalog_path: Path,
    matched_glob: Path,
    prepared: tuple[Any, list[str]],
) -> list[PathMetrics]:
    """Score the asset's own fold catalog through the existing OFMR evaluator."""
    symbol_playback = json.loads(json.dumps(playback, default=str))
    strategy = dict(symbol_playback.get("strategy", {}))
    strategy["type"] = "ofmr"
    symbol_playback["strategy"] = strategy
    symbol_playback["walk_forward"] = {"model_catalog": str(catalog_path)}
    symbol_playback["cryptol2_offline"] = {
        "root": str(matched_glob.parent.parent),
        "symbol": symbol,
        "path_glob": str(matched_glob),
        "state_space_path": str(state_space_path),
        "walk_forward": {"model_catalog": str(catalog_path)},
    }
    return _ofmr_walk_forward_metrics(
        symbol_playback, "cryptol2_offline", prepared=prepared,
    )


def _path_statistics(trade_returns: np.ndarray, risk_pct: float) -> dict[str, float | int]:
    """Path statistics with the same definitions the runner's reports use."""
    returns = np.asarray(trade_returns, dtype=np.float64)
    equity = np.concatenate(([1.0], np.cumprod(1.0 + returns * risk_pct)))
    peak = np.maximum.accumulate(equity)
    drawdown = float(np.max((peak - equity) / peak)) if len(equity) else 0.0
    if len(returns):
        downside = np.minimum(returns, 0.0)
        downside_deviation = float(np.sqrt(np.mean(downside * downside)))
        sortino = float(np.mean(returns) / downside_deviation) if downside_deviation else 0.0
        wins = returns[returns > 0.0]
        losses = returns[returns < 0.0]
        profit_factor = (
            float(wins.sum() / abs(losses.sum())) if losses.size else float("inf") if wins.size else 0.0
        )
    else:
        sortino = 0.0
        profit_factor = 0.0
    return {
        "cumulative_rr": float(returns.sum()),
        "cumulative_return": float(equity[-1] - 1.0),
        "expectancy_per_trade": float(np.mean(returns)) if len(returns) else 0.0,
        "max_drawdown": drawdown,
        "sortino": sortino,
        "trades": int(len(returns)),
        "win_rate": float(np.count_nonzero(returns > 0.0) / len(returns)) if len(returns) else 0.0,
        "profit_factor": profit_factor,
    }


def _combine(metrics: list[PathMetrics], risk_pct: float) -> dict[str, float | int]:
    returns = np.concatenate([np.asarray(metric.trade_returns, dtype=np.float64) for metric in metrics]) \
        if metrics else np.zeros(0)
    return _path_statistics(returns, risk_pct)


def _sample_plans(
    fold_counts: dict[str, int],
    *,
    iterations: int,
    min_chunks: int,
    max_chunks: int,
    min_chunk_folds: int,
    max_chunk_folds: int,
    seed: int,
) -> list[list[dict[str, Any]]]:
    """Seeded random contiguous OOS fold blocks drawn across the asset pool."""
    import random

    rng = random.Random(seed)
    assets = sorted(symbol for symbol, count in fold_counts.items() if count > 0)
    if not assets:
        raise ValueError("no asset has usable purged folds")
    plans: list[list[dict[str, Any]]] = []
    for _ in range(iterations):
        chunks: list[dict[str, Any]] = []
        for _ in range(rng.randint(min_chunks, max_chunks)):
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


def _quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _state_space_for(symbol: str, explicit: str | None, matched_root: Path) -> Path:
    if explicit:
        path = Path(explicit.format(symbol=symbol))
        return path if path.is_absolute() else ROOT / path
    pattern = f"state_space_{symbol.lower()}_*.parquet"
    candidates = sorted((ROOT / "uets_cold" / "strategy" / "ofmr" / "models").glob(pattern))
    if not candidates:
        raise FileNotFoundError(
            f"no per-asset OFMR state space for {symbol} (looked for {pattern}); "
            "build it from matched data with "
            "`python -m uets_cold.strategy.ofmr.abstraction --symbol "
            f"{symbol}`"
        )
    return max(candidates, key=lambda path: path.stat().st_mtime_ns)


def _peak_rss_mib() -> float:
    import psutil

    info = psutil.Process(os.getpid()).memory_info()
    peak = getattr(info, "peak_wset", None)
    return float((peak if peak is not None else info.rss) / (1024 ** 2))


def run_pool(
    *,
    config_path: Path,
    assets: list[str],
    iterations: int,
    n_folds: int,
    min_chunk_bars: int,
    max_chunk_bars: int,
    min_chunks: int,
    max_chunks: int,
    min_chunk_folds: int,
    max_chunk_folds: int,
    seed: int,
    state_space_template: str | None,
    max_rss_gib: float,
    output_dir: Path,
    matched_root_override: Path | None = None,
    prepare_asset: Callable[[str], None] | None = None,
    cleanup_asset: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    started = time.time()
    playback = _load_config(config_path)
    strategy = playback.get("strategy", {})
    if not isinstance(strategy, dict):
        raise ValueError("playback.strategy must be a YAML mapping")
    if str(strategy.get("type", "ofmr")).lower() != "ofmr":
        raise ValueError("this driver evaluates the OFMR strategy only")

    from uets_cold.strategy.ofmr import config as ofmr_config
    from uets_cold.strategy.ofmr import ml_state_optimized as research

    risk_pct = float(getattr(ofmr_config, "RISK_PCT_PER_TRADE", 0.002))
    offline = playback.get("cryptol2_offline", {})
    matched_root = matched_root_override or Path(
        str(offline.get("root", "uets_db/matched"))
    )
    matched_root = Path(matched_root)
    if not matched_root.is_absolute():
        matched_root = ROOT / matched_root
    matched_root = matched_root.resolve()

    output_dir.mkdir(parents=True, exist_ok=True)
    per_asset: dict[str, dict[str, Any]] = {}
    score_metrics: dict[str, list[PathMetrics]] = {}
    blockers: dict[str, str] = {}

    for symbol in assets:
        symbol = symbol.upper()
        # Stage this asset now (download / merge / state space). Pairing this
        # with cleanup_asset keeps peak disk at one asset instead of the pool:
        # the previous asset's tree was already released before we get here.
        if prepare_asset is not None:
            prepare_asset(symbol)
        matched_files = sorted((matched_root / symbol).glob("merged_*.parquet"))
        if not matched_files:
            blockers[symbol] = (
                f"no event-merger L2/aggTrades Parquet under {matched_root / symbol}; "
                "cannot train or evaluate this asset without fabricating data"
            )
            continue
        try:
            state_space_path = _state_space_for(symbol, state_space_template, matched_root)
        except FileNotFoundError as error:
            blockers[symbol] = str(error)
            continue
        asset_dir = output_dir / symbol
        asset_dir.mkdir(parents=True, exist_ok=True)
        training = _train_asset(
            symbol,
            playback=playback,
            state_space_path=state_space_path,
            matched_files=matched_files,
            output_dir=asset_dir,
            n_folds=n_folds,
            min_chunk_bars=min_chunk_bars,
            max_chunk_bars=max_chunk_bars,
            seed=seed,
        )
        folds, model_names, detail = training
        metrics = _score_asset(
            symbol,
            playback=playback,
            state_space_path=state_space_path,
            catalog_path=detail["catalog"],
            matched_glob=matched_root / symbol / "merged_*.parquet",
            prepared=detail.pop("prepared"),
        )
        if len(metrics) != len(folds):
            raise ValueError(
                f"{symbol}: evaluator returned {len(metrics)} folds but {len(folds)} were trained"
            )
        score_metrics[symbol] = metrics
        fold_reports = []
        for fold, metric in zip(folds, metrics, strict=True):
            fold_reports.append({
                "fold": fold.fold,
                "test_start_utc": dt.datetime.fromtimestamp(
                    fold.test_start_ms / 1000, tz=dt.timezone.utc
                ).isoformat(),
                "test_end_utc": dt.datetime.fromtimestamp(
                    fold.test_end_ms / 1000, tz=dt.timezone.utc
                ).isoformat(),
                "width_bars": fold.width_bars,
                "test_rows": fold.test_rows,
                "train_rows": fold.train_rows,
                "purged_rows": fold.purged_rows,
                **{key: value for key, value in _path_statistics(
                    np.asarray(metric.trade_returns, dtype=np.float64), risk_pct
                ).items()},
            })
        per_asset[symbol] = {
            **detail["stats"],
            "models": model_names,
            "catalog": str(detail["catalog"]),
            "folds": fold_reports,
            "aggregate": _combine(metrics, risk_pct),
        }
        print(
            f"[asset] {symbol}: folds={len(folds)} bars={detail['stats']['bars']:,} "
            f"trades={per_asset[symbol]['aggregate']['trades']} "
            f"cumRR={per_asset[symbol]['aggregate']['cumulative_rr']:+.3f} "
            f"peak_rss={_peak_rss_mib():.0f}MiB"
        )
        # Fold metrics are now in memory (they are the only thing the pool
        # sampling needs), so the caller may release this asset's staged L2
        # files. Peak disk then stays at one asset instead of the whole pool.
        if cleanup_asset is not None:
            cleanup_asset(symbol)

    if not score_metrics:
        raise RuntimeError(
            "no asset in the pool had used data: " + "; ".join(f"{k}: {v}" for k, v in blockers.items())
        )

    plans = _sample_plans(
        {symbol: len(metrics) for symbol, metrics in score_metrics.items()},
        iterations=iterations,
        min_chunks=min_chunks,
        max_chunks=max_chunks,
        min_chunk_folds=min_chunk_folds,
        max_chunk_folds=max_chunk_folds,
        seed=seed,
    )
    runs: list[dict[str, Any]] = []
    for index, chunks in enumerate(plans, start=1):
        chunk_metrics: list[PathMetrics] = []
        chunk_reports = []
        for chunk in chunks:
            selected = score_metrics[chunk["symbol"]][
                chunk["first_fold_index"]:chunk["first_fold_index"] + chunk["fold_count"]
            ]
            chunk_metrics.extend(selected)
            chunk_reports.append({
                **{key: chunk[key] for key in ("symbol", "first_fold_index", "fold_count")},
                **_combine(selected, risk_pct),
            })
        runs.append({"iteration": index, **_combine(chunk_metrics, risk_pct), "chunks": chunk_reports})

    def summary(field: str) -> dict[str, float]:
        values = [float(run[field]) for run in runs]
        return {
            "median": float(np.median(values)),
            "mean": float(np.mean(values)),
            "p05": _quantile(values, 0.05),
            "p95": _quantile(values, 0.95),
        }

    peak_rss_mib = _peak_rss_mib()
    report = {
        "experiment": "ofmr_randomized_chunk_purged_walk_forward_pool",
        "strategy": "ofmr",
        "strategy_source": "UETSH playback config: "
                           f"{config_path} + uets_hot/strategy/ofmr/trade.yaml",
        "config": str(config_path),
        "method": "per-asset purged fold training, randomly sized chronological test "
                  "chunks, seeded random contiguous OOS fold blocks per iteration",
        "seed": seed,
        "risk_pct_per_trade": risk_pct,
        "purge_seconds": int(research.LOOKAHEAD_SECONDS + research.EMBARGO_SECONDS),
        "lockout_seconds": float(research.LOCKOUT_SECONDS),
        "rr_ratio": float(research.RR_RATIO),
        "confidence_threshold": float(ofmr_config.CONFIDENCE_THRESHOLD),
        "fold_training": {
            "folds_per_asset": n_folds,
            "test_chunk_bars": [min_chunk_bars, max_chunk_bars],
        },
        "randomized_pool": {
            "iterations": iterations,
            "chunks_per_iteration": [min_chunks, max_chunks],
            "folds_per_chunk": [min_chunk_folds, max_chunk_folds],
            "cumulative_rr": summary("cumulative_rr"),
            "expectancy_per_trade": summary("expectancy_per_trade"),
            "max_drawdown": summary("max_drawdown"),
            "sortino": summary("sortino"),
            "total_trades": int(sum(int(run["trades"]) for run in runs)),
        },
        "assets": per_asset,
        "blocked_assets": blockers,
        "memory": {"peak_rss_mib": peak_rss_mib, "limit_gib": max_rss_gib,
                   "within_limit": peak_rss_mib <= max_rss_gib * 1024},
        "runtime_seconds": round(time.time() - started, 1),
        "runs": runs,
    }
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_text_report(report, output_dir / "report.txt")
    if not report["memory"]["within_limit"]:
        raise RuntimeError(
            f"peak RSS {peak_rss_mib:.0f} MiB exceeds the {max_rss_gib:.2f} GiB budget; "
            f"report written to {report_path}"
        )
    return report


def _write_text_report(report: dict[str, Any], path: Path) -> None:
    pool = report["randomized_pool"]
    lines = [
        "OFMR randomized-chunk purged walk-forward pool",
        f"strategy source: {report['strategy_source']}",
        f"seed={report['seed']} iterations={pool['iterations']} "
        f"chunks/iteration={pool['chunks_per_iteration']} "
        f"folds/chunk={pool['folds_per_chunk']} "
        f"folds/asset={report['fold_training']['folds_per_asset']} "
        f"test-chunk-bars={report['fold_training']['test_chunk_bars']}",
        "",
    ]
    for symbol, asset in report["assets"].items():
        aggregate = asset["aggregate"]
        lines.append(
            f"{symbol}: bars={asset['bars']:,} folds={len(asset['folds'])} "
            f"trades={aggregate['trades']} cumulative_rr={aggregate['cumulative_rr']:+.6f}R "
            f"cumulative_return={aggregate['cumulative_return']:+.6f} "
            f"expectancy={aggregate['expectancy_per_trade']:+.6f}R "
            f"mdd={aggregate['max_drawdown']:.6f} sortino={aggregate['sortino']:+.6f} "
            f"win_rate={aggregate['win_rate']:.6f} pf={aggregate['profit_factor']:.6f}"
        )
    if report["blocked_assets"]:
        lines.append("")
        for symbol, reason in report["blocked_assets"].items():
            lines.append(f"{symbol}: BLOCKED - {reason}")
    lines.extend([
        "",
        f"pool randomized cumulative_rr: median={pool['cumulative_rr']['median']:+.6f}R "
        f"mean={pool['cumulative_rr']['mean']:+.6f}R "
        f"p05={pool['cumulative_rr']['p05']:+.6f}R p95={pool['cumulative_rr']['p95']:+.6f}R",
        f"pool expectancy: median={pool['expectancy_per_trade']['median']:+.6f}R "
        f"p05={pool['expectancy_per_trade']['p05']:+.6f}R "
        f"p95={pool['expectancy_per_trade']['p95']:+.6f}R",
        f"pool mdd: median={pool['max_drawdown']['median']:.6f} "
        f"p95={pool['max_drawdown']['p95']:.6f}",
        f"pool sortino: median={pool['sortino']['median']:+.6f} "
        f"p05={pool['sortino']['p05']:+.6f} p95={pool['sortino']['p95']:+.6f}",
        f"pool trades={pool['total_trades']}",
        f"peak_rss={report['memory']['peak_rss_mib']:.0f}MiB "
        f"limit={report['memory']['limit_gib']:.2f}GiB "
        f"within={report['memory']['within_limit']}",
        f"runtime={report['runtime_seconds']}s",
        f"report={path.with_name('report.json')}",
    ])
    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    print(text, end="")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "uets_hot/config/execution_pwf.yaml")
    parser.add_argument("--assets", nargs="+", default=None,
                        help="asset pool; defaults to playback.symbols in the config")
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--folds", type=int, default=16, help="purged fold models per asset")
    parser.add_argument("--min-chunk-bars", type=int, default=60)
    parser.add_argument("--max-chunk-bars", type=int, default=180)
    parser.add_argument("--min-chunks", type=int, default=8)
    parser.add_argument("--max-chunks", type=int, default=20)
    parser.add_argument("--min-chunk-folds", type=int, default=1)
    parser.add_argument("--max-chunk-folds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=84)
    parser.add_argument("--state-space", default=None,
                        help="per-asset state-space path template containing {symbol}")
    parser.add_argument("--max-rss-gib", type=float, default=2.0)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "uets_db/playback/ofmr_pool_pwf/latest")
    args = parser.parse_args(argv)

    if args.iterations < 1 or args.folds < 1:
        parser.error("iterations and folds must be positive")
    if not 1 <= args.min_chunk_bars <= args.max_chunk_bars:
        parser.error("require 1 <= min-chunk-bars <= max-chunk-bars")
    if not 1 <= args.min_chunks <= args.max_chunks:
        parser.error("require 1 <= min-chunks <= max-chunks")
    if not 1 <= args.min_chunk_folds <= args.max_chunk_folds:
        parser.error("require 1 <= min-chunk-folds <= max-chunk-folds")
    if args.max_rss_gib <= 0:
        parser.error("max-rss-gib must be positive")

    try:
        playback = _load_config(args.config)
        assets = args.assets or playback.get("symbols") or []
        if not assets:
            raise ValueError("no asset pool: pass --assets or set playback.symbols")
        run_pool(
            config_path=args.config.resolve(),
            assets=[str(asset) for asset in assets],
            iterations=args.iterations,
            n_folds=args.folds,
            min_chunk_bars=args.min_chunk_bars,
            max_chunk_bars=args.max_chunk_bars,
            min_chunks=args.min_chunks,
            max_chunks=args.max_chunks,
            min_chunk_folds=args.min_chunk_folds,
            max_chunk_folds=args.max_chunk_folds,
            seed=args.seed,
            state_space_template=args.state_space,
            max_rss_gib=args.max_rss_gib,
            output_dir=args.output.resolve(),
        )
    except Exception as error:  # noqa: BLE001 - CLI boundary reports the cause
        print(f"randomized OFMR pool PWF failed: {error}", file=__import__("sys").stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
