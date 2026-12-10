from __future__ import annotations

import json
import mmap
import gc
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from uets_tools.pipelines.uets_trades.src.playback_online import (
    PathMetrics,
    _render_paths_tui,
    _report,
    _resample_prices,
    _run_one_path,
    _strategy_positions,
    _canonical_manifest_path,
    _read_cryptol2_bars,
    read_cryptol2_offline,
)
import uets_tools.pipelines.uets_trades.src.playback_online as playback_module
from uets_tools.commands.pipelines.randomized_ofmr_pwf import _sample_plan


def _write_cryptol2_fixtures(directory: Path, duration_seconds: int = 80) -> None:
    rng = np.random.default_rng(20261022)
    start_ms = 1_800_000_000_000
    timestamps = np.arange(
        start_ms,
        start_ms + duration_seconds * 1_000,
        1_000,
    )
    for symbol in ("BTCUSDT", "ETHUSDT"):
        log_returns = rng.normal(0.0, 0.001, size=timestamps.size)
        prices = 100.0 * np.exp(np.cumsum(log_returns))
        table = pa.table({
            "timestamp": pa.array(timestamps, type=pa.int64()),
            "event_type": pa.array(["LOB"] * timestamps.size),
            "best_bid_price": pa.array(prices - 0.01),
            "best_ask_price": pa.array(prices + 0.01),
        })
        path = directory / symbol / "merged" / "20261022" / "00.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, path)


def _write_state_space_fixture(path: Path) -> tuple[int, int]:
    row_count = 8_000
    interval_ms = 300_000
    start_ms = (1_800_000_000_000 // interval_ms) * interval_ms
    timestamps_ms = start_ms + np.arange(row_count, dtype=np.int64) * 1_000
    volume = np.zeros(row_count, dtype=np.float64)
    volume[[10, 310]] = 1.0
    columns = {
        "datetime": pa.array(timestamps_ms * 1_000, type=pa.timestamp("us")),
        "session_id": pa.array(np.zeros(row_count, dtype=np.int32)),
        "execution_price": pa.array(np.full(row_count, 100.0)),
        "volume": pa.array(volume),
        "bar_vol_std": pa.array(np.full(row_count, 0.01)),
    }
    feature_names = (
        "spread_bps_z",
        "ma_slope_5",
        "rsi_x_ma",
        "ma_accel",
        "price_roc_3",
        "rsi_2",
        "sma_14",
        "ofi_z",
        "cvd_delta_z",
        "cvd_slope_z",
        "absorption_z",
        "tick_autocorr",
        "inst_ratio",
        "delta_divergence_z",
        "depth_imbalance_z",
    )
    for name in feature_names:
        columns[name] = pa.array(
            np.full(row_count, 20.0 if name == "rsi_2" else 0.0)
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path)
    return start_ms, start_ms + interval_ms


class PlaybackRunnerTests(unittest.TestCase):

    def test_randomized_ofmr_plans_are_seeded_and_vary_assets_and_chunks(self):
        fold_counts = {"BTCUSDT": 13, "ETHUSDT": 11, "SOLUSDT": 9}
        first = _sample_plan(
            fold_counts, iterations=100, min_chunks=20, max_chunks=50,
            min_chunk_folds=1, max_chunk_folds=4, seed=84,
        )
        second = _sample_plan(
            fold_counts, iterations=100, min_chunks=20, max_chunks=50,
            min_chunk_folds=1, max_chunk_folds=4, seed=84,
        )
        self.assertEqual(first, second)
        self.assertEqual(len(first), 100)
        self.assertTrue(all(20 <= len(plan) <= 50 for plan in first))
        self.assertEqual({chunk["symbol"] for plan in first for chunk in plan}, set(fold_counts))
        self.assertGreater(len({tuple(chunk["fold_indices"]) for plan in first for chunk in plan}), 1)
        print(
            "RANDOM_PLAN_PROOF iterations=100 assets=BTCUSDT,ETHUSDT,SOLUSDT "
            f"chunks={min(map(len, first))}..{max(map(len, first))} seed=84"
        )
    def test_settings_mode_selects_playback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="uets-playback-settings-") as temp:
            config_path = Path(temp) / "settings.yaml"
            config_path.write_text(
                yaml.safe_dump({"mode": "playback", "playback": {"method": "cpcv"}}),
                encoding="utf-8",
            )
            self.assertEqual(playback_module._load_config(config_path)["method"], "cpcv")

    def test_state_space_manifest_paths_match_across_windows_and_docker(self) -> None:
        host_path = r"C:\Users\trader\project\uets_db\matched\BTCUSDT\part.parquet"
        docker_path = "/workspace/uets_db/matched/BTCUSDT/part.parquet"
        self.assertEqual(_canonical_manifest_path(host_path), _canonical_manifest_path(docker_path))

    def test_live_mode_is_not_accepted_by_playback_runner(self) -> None:
        with tempfile.TemporaryDirectory(prefix="uets-playback-mode-") as temp:
            config_path = Path(temp) / "settings.yaml"
            config_path.write_text(
                yaml.safe_dump({"mode": "live-test", "playback": {"method": "cpcv"}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "mode: playback"):
                playback_module._load_config(config_path)

    def test_all_methods_work_with_online_offline_and_synthetic_data(self) -> None:
        with tempfile.TemporaryDirectory(prefix="uets-source-matrix-") as temp:
            work = Path(temp)
            cryptol2 = work / "cryptol2"
            _write_cryptol2_fixtures(cryptol2)
            # The same files exercise both readers: source selection controls the
            # default directory layout, while path_glob lets fixtures share data.
            for source in ("cryptol2", "cryptol2_offline", "synthetic"):
                for method in ("purged_walk_forward", "cpcv", "parametric_monte_carlo"):
                    with self.subTest(source=source, method=method):
                        config = {
                            "method": method,
                            "source": source,
                            "bar_seconds": 1.0,
                            "n_splits": 4,
                            "n_test_splits": 2,
                            "max_paths": 6,
                            "n_bootstrap": 6,
                            "n_bars": 80,
                            "strategy": {"type": "momentum", "lookback_bars": 3},
                            "cryptol2": {
                                "symbol": "BTCUSDT",
                                "path_glob": str(cryptol2 / "BTCUSDT" / "merged" / "**" / "*.parquet"),
                            },
                            "cryptol2_offline": {
                                "symbol": "BTCUSDT",
                                "path_glob": str(cryptol2 / "BTCUSDT" / "merged" / "**" / "*.parquet"),
                                # Non-PWF methods must read their selected tape,
                                # even when the default YAML also has a cached PWF state-space.
                                "state_space_path": str(work / "not-used-for-cpcv-or-mc.parquet"),
                            },
                            "synthetic": {
                                "generator": "synth2",
                                "paths": 6,
                                "n_bars": 80,
                                "seed": 7,
                            },
                        }
                        with patch.object(playback_module, "PLAYBACK_DIR", work / "results"):
                            report = playback_module._run_playback(config)
                        self.assertIn(f"Playback report: {method}", report)

    def test_heavy_parquet_dependencies_are_imported_on_demand(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; import uets_tools.pipelines.uets_trades.src.playback_online; "
                    "assert 'polars' not in sys.modules; "
                    "assert 'pandas' not in sys.modules"
                ),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )

    def test_ofmr_playback_uses_rust_model_on_cryptol2(self) -> None:
        with tempfile.TemporaryDirectory(prefix="uets-ofmr-playback-") as temp:
            work = Path(temp)
            cryptol2 = work / "cryptol2"
            warmup_seconds = 7_200
            test_seconds = 80
            _write_cryptol2_fixtures(
                cryptol2,
                duration_seconds=warmup_seconds + test_seconds,
            )
            catalog_path = work / "catalog.json"
            catalog_path.write_text(
                json.dumps({
                    "models": [{
                        "fold": 1,
                        "model": str(ROOT / "uets_hot" / "models" / "ofmr" / "trader.txt"),
                        "test_start_ms": 1_800_000_000_000 + warmup_seconds * 1_000,
                        "test_end_ms": (
                            1_800_000_000_000
                            + (warmup_seconds + test_seconds - 1) * 1_000
                        ),
                    }],
                }),
                encoding="utf-8",
            )
            config_path = work / "ofmr-playback.yaml"
            config_path.write_text(
                yaml.safe_dump({
                    "mode": "playback",
                    "playback": {
                        "method": "purged_walk_forward",
                        "source": "cryptol2",
                        "n_splits": 4,
                        "cryptol2": {
                            "symbols": ["BTCUSDT"],
                            "path_glob": str(
                                cryptol2 / "{symbol}" / "merged" / "**" / "*.parquet"
                            ),
                            "walk_forward": {"model_catalog": str(catalog_path)},
                        },
                        "strategy": {"type": "ofmr"},
                    },
                }),
                encoding="utf-8",
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "uets_hot.playback",
                    "--config",
                    str(config_path),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                result.returncode,
                0,
                msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
            )
            self.assertIn("Strategy: OFMR", result.stdout)
            self.assertNotIn("Strategy: momentum baseline", result.stdout)
            self.assertIn("Playback report: purged_walk_forward", result.stdout)
            self.assertIn("folds/combinations: 1", result.stdout)
            self.assertIn("Average expectancy per trade:", result.stdout)
            self.assertIn(" R +- ", result.stdout)
            self.assertIn("SUCCESS", result.stdout)
            print("OFMR CryptoL2 playback: SUCCESSFUL")

    def test_ofmr_expectancy_is_reported_in_risk_units(self) -> None:
        prices = np.array([[100.0], [101.0], [101.0]])
        positions = np.array([[1.0], [0.0], [0.0]])
        risk = np.array([[0.01], [0.0], [0.0]])
        metrics = _run_one_path(
            prices,
            {"fee_bps": 0.0, "starting_capital": 10_000.0},
            positions,
            risk,
        )
        self.assertAlmostEqual(metrics.expectancy_per_trade, 1.0)
        self.assertEqual(metrics.trades, 1)

    def test_example_strategy_playback_uses_its_live_feature_and_entry_rules(self) -> None:
        prices = np.array([[100.0], [100.0], [104.0], [99.0]])
        positions = _strategy_positions(
            prices,
            {
                "type": "example_strategy",
                "window": 3,
                "long_above": 1.0,
                "short_below": -1.0,
            },
        )
        np.testing.assert_array_equal(positions[:, 0], np.array([0.0, 0.0, 1.0, 1.0]))

    def test_uets_cold_research_and_uets_hot_example_bundle_have_row_level_parity(self) -> None:
        import os

        from uets_cold.strategy.example_strategy.feature import ExampleFeatures
        from uets_cold.strategy.example_strategy.strategy import ExampleStrategy

        bundle = yaml.safe_load(
            (ROOT / "uets_cold" / "strategy" / "example_strategy" / "trade.yaml")
            .read_text(encoding="utf-8")
        )
        features = ExampleFeatures(window=int(bundle["feature"]["window"]))
        strategy = ExampleStrategy(
            long_above=float(bundle["rules"]["long_above"]),
            short_below=float(bundle["rules"]["short_below"]),
        )
        prices = [100.0, 100.0, 104.0, 99.0, 98.0, 105.0, 103.0]
        expected = []
        position = 0
        for index, price in enumerate(prices):
            computed = features.compute_features({"price": price})
            decision, position = strategy.strategy(computed, position)
            expected.append((index, computed["dz"], decision, position))

        with tempfile.TemporaryDirectory(prefix="uets-example-parity-") as temp:
            directory = Path(temp)
            input_path = directory / "prices.jsonl"
            rust_output = directory / "playback.jsonl"
            input_path.write_text(
                "".join(json.dumps({"timestamp_ms": index, "price": price}) + "\n"
                        for index, price in enumerate(prices)),
                encoding="utf-8",
            )
            env = os.environ.copy()
            env.update({
                "PARITY_DATA_PATH": str(input_path),
                "PARITY_RUST_OUT": str(rust_output),
                "PARITY_SYMBOL": "ETHUSDT",
            })
            result = subprocess.run(
                [
                    "cargo", "run", "--quiet", "--manifest-path",
                    str(ROOT / "uets_hot" / "Cargo.toml"), "--bin",
                    "example_strategy_parity",
                ],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                result.returncode, 0,
                msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
            )
            rust_rows = [
                json.loads(line)
                for line in rust_output.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(rust_rows), len(expected))
            for rust_row, expected_row in zip(rust_rows, expected):
                index, dz, decision, position = expected_row
                self.assertEqual(int(rust_row["timestamp_ms"]), index)
                self.assertAlmostEqual(float(rust_row["dz"]), dz, places=10)
                self.assertEqual(int(rust_row["decision"]), decision)
                self.assertEqual(int(rust_row["position"]), position)

    def test_remote_uets_db_route_uses_both_providers_for_playback(self) -> None:
        import importlib
        from datetime import datetime, timezone

        runner_module = importlib.import_module(
            "uets_tools.pipelines.uets_trades.src.playback_online.runner"
        )
        start_date = "2025-07-01"
        start_ms = int(datetime(2025, 7, 1, tzinfo=timezone.utc).timestamp() * 1000)
        timestamps = start_ms + np.arange(288, dtype=np.int64) * 300_000
        prices = (3_000.0 + (np.arange(288) % 12) * 0.5).reshape(-1, 1)

        playback = {
            "method": "purged_walk_forward",
            "source": "cryptohftdata",
            "bar_seconds": 300.0,
            "cryptohftdata": {
                "symbol": "BTCUSDT",
                "start_date": start_date,
                "end_date": "2025-07-02",
            },
        }
        with tempfile.TemporaryDirectory(prefix="uets-online-report-") as temp:
            with patch.object(runner_module, "PLAYBACK_DIR", Path(temp)):
                with patch.object(
                    runner_module,
                    "_ensure_remote_uets_db",
                    return_value=(Path(temp) / "matched", start_date, "2025-07-02"),
                ) as fetch:
                    with patch.object(
                        runner_module,
                        "_read_cryptol2_bars",
                        return_value=(timestamps, prices, ("ETHUSDT",), None, None),
                    ):
                        report = runner_module._run_playback(
                            playback,
                            strategy_override="example_strategy",
                            symbol_override="ETHUSDT",
                        )
            fetch.assert_called_once()
            self.assertEqual(fetch.call_args.args[0], "ETHUSDT")
            self.assertEqual(fetch.call_args.args[1]["start_date"], start_date)
            self.assertEqual(fetch.call_args.args[1]["end_date"], "2025-07-02")
            self.assertIn("Playback report: purged_walk_forward", report)
            summary_files = list(Path(temp).glob("*/summary.json"))
            self.assertEqual(len(summary_files), 1)
            summary = json.loads(summary_files[0].read_text(encoding="utf-8"))
            self.assertEqual(summary["source"], "cryptol2_remote")

    def test_remote_market_fetch_runs_resumable_download_normalize_and_merge(self) -> None:
        import importlib

        runner_module = importlib.import_module(
            "uets_tools.pipelines.uets_trades.src.playback_online.runner"
        )
        with tempfile.TemporaryDirectory(prefix="uets-remote-cache-") as temp:
            with patch.object(
                runner_module.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0, "ok", ""),
            ) as run:
                merged_root, start, end = runner_module._ensure_remote_uets_db(
                    "BTCUSDT",
                    {
                        "root": temp,
                        "start_date": "2025-07-01",
                        "end_date": "2025-07-03",
                    },
                )
            self.assertEqual(merged_root, Path(temp) / "matched")
            self.assertEqual((start, end), ("2025-07-01", "2025-07-03"))
            self.assertEqual(run.call_count, 3)
            download, normalize, merge = [call.args[0] for call in run.call_args_list]
            self.assertIn("--datasets", download)
            self.assertIn("aggTrades,bookDepth,orderbook", download)
            self.assertIn("--keep-raw", normalize)
            self.assertIn("01_ingest.py", merge[1])
            self.assertIn("--end-date", merge)
            self.assertIn("2025-07-02", merge)

    def test_remote_source_is_available_to_pwf_cpcv_and_monte_carlo(self) -> None:
        import importlib
        from datetime import datetime, timezone

        runner_module = importlib.import_module(
            "uets_tools.pipelines.uets_trades.src.playback_online.runner"
        )
        timestamps = int(datetime(2025, 7, 1, tzinfo=timezone.utc).timestamp() * 1000)
        timestamps = timestamps + np.arange(160, dtype=np.int64) * 1_000
        prices = (100.0 + np.sin(np.arange(160) / 4.0) + np.arange(160) / 100.0).reshape(-1, 1)
        playback = {
            "source": "cryptol2_remote",
            "remote_uets_db": {
                "symbol": "BTCUSDT",
                "start_date": "2025-07-01",
                "end_date": "2025-07-02",
            },
            "bar_seconds": 1.0,
            "n_splits": 4,
            "n_test_splits": 1,
            "max_abs_correlation": 1.0,
            "max_paths": 4,
            "n_bootstrap": 4,
            "n_bars": 80,
            "synthetic": {"paths": 4, "n_bars": 80, "seed": 84},
            "strategy": {"type": "example_strategy", "window": 5},
        }
        with tempfile.TemporaryDirectory(prefix="uets-remote-methods-") as temp:
            with patch.object(runner_module, "PLAYBACK_DIR", Path(temp)):
                with patch.object(
                    runner_module,
                    "_ensure_remote_uets_db",
                    return_value=(Path(temp) / "matched", "2025-07-01", "2025-07-02"),
                ):
                    with patch.object(
                        runner_module,
                        "_read_cryptol2_bars",
                        return_value=(timestamps, prices, ("BTCUSDT",), None, None),
                    ):
                        for method in (
                            "purged_walk_forward",
                            "cpcv",
                            "parametric_monte_carlo",
                        ):
                            with self.subTest(method=method):
                                report = runner_module._run_playback(
                                    playback,
                                    method_override=method,
                                    strategy_override="example_strategy",
                                )
                                self.assertIn("Playback report:", report)
            summaries = list(Path(temp).glob("*/summary.json"))
            self.assertEqual(len(summaries), 3)
            for path in summaries:
                self.assertEqual(
                    json.loads(path.read_text(encoding="utf-8"))["source"],
                    "cryptol2_remote",
                )

    def test_all_three_methods_accept_strategy_and_ticker_overrides(self) -> None:
        import importlib

        runner_module = importlib.import_module(
            "uets_tools.pipelines.uets_trades.src.playback_online.runner"
        )
        methods = (
            "purged_walk_forward",
            "cpcv",
            "parametric_monte_carlo",
        )
        playback = {
            "source": "synthetic",
            "bar_seconds": 1.0,
            "n_splits": 4,
            "n_test_splits": 2,
            "n_bootstrap": 4,
            "max_paths": 4,
            "synthetic": {
                "generator": "synth2",
                "paths": 4,
                "n_bars": 80,
                "seed": 84,
                "symbol": "SYNTH",
                "bar_seconds": 1.0,
            },
        }
        with tempfile.TemporaryDirectory(prefix="uets-method-matrix-") as temp:
            with patch.object(runner_module, "PLAYBACK_DIR", Path(temp)):
                for method in methods:
                    with self.subTest(method=method):
                        report = runner_module._run_playback(
                            playback,
                            method_override=method,
                            strategy_override="example_strategy",
                            symbol_override="ETHUSDT",
                        )
                        self.assertIn("Strategy: EXAMPLE_STRATEGY", report)
                summaries = [
                    json.loads(path.read_text(encoding="utf-8"))
                    for path in Path(temp).glob("*/summary.json")
                ]
        self.assertEqual(len(summaries), len(methods))
        self.assertTrue(all(item["symbol_override"] == "ETHUSDT" for item in summaries))
        self.assertTrue(all(item["strategy"] == "example_strategy" for item in summaries))

    def test_report_weights_average_expectancy_by_trade_count(self) -> None:
        report = _report(
            "purged_walk_forward",
            [
                PathMetrics(0.0, 2.0, 0.0, 0.0, 9),
                PathMetrics(0.0, -4.0, 0.0, 0.0, 1),
            ],
            strategy="ofmr",
        )
        self.assertIn(
            "Average expectancy per trade: 1.400000 R +- "
            "[CVaR05 -4.000000 R, CVaR95 2.000000 R]",
            report,
        )

    def test_path_tui_renders_multiple_equity_paths(self) -> None:
        prices = np.array([[100.0], [101.0], [99.0], [102.0]])
        first = _run_one_path(
            prices,
            {"fee_bps": 0.0, "starting_capital": 10_000.0},
            capture_path=True,
        )
        second = _run_one_path(
            prices[::-1].copy(),
            {"fee_bps": 0.0, "starting_capital": 10_000.0},
            capture_path=True,
        )
        chart = _render_paths_tui([first, second], "cpcv")
        self.assertIn("Monte Carlo TUI | method=cpcv | paths shown=2/2", chart)
        self.assertTrue("*" in chart or "#" in chart)

    def test_price_resampling_uses_last_value_per_interval(self) -> None:
        timestamps = np.array([1_800_000_000_000, 1_800_000_000_500, 1_800_000_001_000])
        prices = np.array([[100.0], [101.0], [102.0]])
        resampled_timestamps, resampled_prices, indices = _resample_prices(
            timestamps, prices, 1.0
        )
        np.testing.assert_array_equal(indices, np.array([1, 2]))
        np.testing.assert_array_equal(resampled_timestamps, timestamps[indices])
        np.testing.assert_array_equal(resampled_prices, prices[indices])

    def test_offline_reader_aggregates_parquet_before_materializing_rows(self) -> None:
        with tempfile.TemporaryDirectory(prefix="uets-lazy-parquet-") as temp:
            root = Path(temp)
            symbol_dir = root / "BTCUSDT"
            symbol_dir.mkdir()
            start_ms = 1_800_000_000_000
            timestamps = start_ms + np.array(
                [0, 1_000, 299_000, 300_000, 301_000, 600_000],
                dtype=np.int64,
            )
            prices = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0])
            pq.write_table(
                pa.table({
                    "timestamp": pa.array(timestamps),
                    "best_bid_price": pa.array(prices - 0.01),
                    "best_ask_price": pa.array(prices + 0.01),
                }),
                symbol_dir / "merged_fixture.parquet",
            )

            with patch.object(playback_module.runner, "ROOT", root):
                result_timestamps, result_prices, symbols = read_cryptol2_offline(
                    {
                        "root": str(root),
                        "path_glob": str(symbol_dir / "merged_*.parquet"),
                    },
                    bar_seconds=300.0,
                )

            self.assertEqual(symbols, ("BTCUSDT",))
            np.testing.assert_array_equal(
                result_timestamps,
                timestamps[[2, 4, 5]],
            )
            np.testing.assert_allclose(result_prices[:, 0], prices[[2, 4, 5]])
            del result_timestamps, result_prices
            gc.collect()

    def test_reader_caps_rows_and_returns_disk_backed_mmap_views(self) -> None:
        with tempfile.TemporaryDirectory(prefix="uets-mmap-parquet-") as temp:
            root = Path(temp)
            symbol_dir = root / "BTCUSDT"
            symbol_dir.mkdir()
            ticks = np.arange(20, dtype=np.int64) * 1_000 + 1_800_000_000_000
            values = np.arange(20, dtype=np.float64) + 100.0
            pq.write_table(pa.table({
                "timestamp": pa.array(ticks),
                "best_bid_price": pa.array(values - 0.01),
                "best_ask_price": pa.array(values + 0.01),
            }), symbol_dir / "merged_fixture.parquet")
            settings = {"root": str(root), "path_glob": str(symbol_dir / "merged_*.parquet")}
            with patch.object(playback_module.runner, "ROOT", root):
                timestamps, prices, symbols, _, _ = _read_cryptol2_bars(
                    settings, offline=True, bar_seconds=1.0, max_bars=5,
                )
                self.assertEqual(len(timestamps), 5)
                self.assertEqual(prices.shape, (5, 1))
                self.assertEqual(symbols, ("BTCUSDT",))
                owner = prices
                while getattr(owner, "base", None) is not None:
                    owner = owner.base
                self.assertIsInstance(owner, mmap.mmap)
                timestamps_full, prices_full, _, _, _ = _read_cryptol2_bars(
                    settings, offline=True, bar_seconds=1.0,
                )
                self.assertEqual(len(timestamps_full), 20)
                self.assertEqual(prices_full.shape, (20, 1))
                np.testing.assert_allclose(prices[:, 0], prices_full[:5, 0])
                cached = list((root / "uets_db" / "playback" / "bar_cache").glob("*.bars.bin"))
                self.assertEqual(len(cached), 1)
                self.assertEqual(cached[0].stat().st_size, 20 * 32)
                del owner, timestamps, prices, timestamps_full, prices_full
                gc.collect()
            print("MMAP_LAZY_PROOF source_bars=20 returned_limit=5 mmap=true cache_bytes=640")

    def test_state_space_playback_uses_catalogued_research_folds(self) -> None:
        with tempfile.TemporaryDirectory(prefix="uets-ofmr-state-space-") as temp:
            work = Path(temp)
            state_space = work / "state_space.parquet"
            start_ms, end_ms = _write_state_space_fixture(state_space)
            catalog_path = work / "catalog.json"
            catalog_path.write_text(
                json.dumps({
                    "models": [{
                        "fold": 1,
                        "model": str(ROOT / "uets_hot" / "models" / "ofmr" / "trader.txt"),
                        "test_start_ms": start_ms,
                        "test_end_ms": end_ms,
                        "test_rows": 2,
                    }],
                }),
                encoding="utf-8",
            )
            config_path = work / "state-space-playback.yaml"
            config_path.write_text(
                yaml.safe_dump({
                    "mode": "playback",
                    "playback": {
                        "method": "purged_walk_forward",
                        "source": "state_space",
                        "starting_capital": 10_000.0,
                        "fee_bps": 4.0,
                        "periods_per_year": 252.0,
                        "state_space": {
                            "path": str(state_space),
                            "walk_forward": {"model_catalog": str(catalog_path)},
                        },
                        "strategy": {"type": "ofmr"},
                    },
                }),
                encoding="utf-8",
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "uets_hot.playback",
                    "--config",
                    str(config_path),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                result.returncode,
                0,
                msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
            )
            self.assertIn("Strategy: OFMR", result.stdout)
            self.assertIn("Paths run: 1; rejected: 0; folds/combinations: 1", result.stdout)
            self.assertIn("Average expectancy per trade:", result.stdout)
            self.assertIn("SUCCESS", result.stdout)
            print("OFMR state-space playback: SUCCESSFUL")

    def test_all_playback_modes_run_and_emit_reports(self) -> None:
        with tempfile.TemporaryDirectory(prefix="uets-playback-") as temp:
            work = Path(temp)
            cryptol2 = work / "cryptol2"
            _write_cryptol2_fixtures(cryptol2)

            cases = (
                {
                    "method": "purged_walk_forward",
                    "source": "synthetic",
                    "n_splits": 4,
                    "synthetic": {"generator": "synth2", "paths": 4, "n_bars": 96, "seed": 10},
                },
                {
                    "method": "parametric_monte_carlo",
                    "source": "synthetic",
                    "max_paths": 8,
                    "synthetic": {"generator": "synth2", "paths": 8, "n_bars": 96, "seed": 100},
                },
                {
                    "method": "cpcv",
                    "source": "cryptol2",
                    "max_abs_correlation": 1.0,
                    "n_splits": 4,
                    "n_test_splits": 2,
                    "cryptol2": {
                        "symbols": ["BTCUSDT", "ETHUSDT"],
                        "path_glob": str(cryptol2 / "{symbol}" / "merged" / "**" / "*.parquet"),
                    },
                },
            )
            for case in cases:
                with self.subTest(method=case["method"]):
                    config = {
                        "mode": "playback",
                        "playback": {
                            "workers": 2,
                            "strategy": {"type": "momentum", "lookback_bars": 3},
                            **case,
                        },
                    }
                    config_path = work / f"{case['method']}.yaml"
                    config_path.write_text(
                        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
                    )
                    result = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "uets_hot.playback",
                            "--config",
                            str(config_path),
                        ],
                        cwd=ROOT,
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(
                        result.returncode,
                        0,
                        msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
                    )
                    self.assertIn(f"Playback report: {case['method']}", result.stdout)
                    self.assertIn("Cumulative return:", result.stdout)
                    self.assertIn("Average expectancy per trade:", result.stdout)
                    self.assertIn("MDD:", result.stdout)
                    self.assertIn("Sortino:", result.stdout)
                    print(f"{case['method']}: SUCCESSFUL")

    def test_rust_cli_dispatches_playback_module(self) -> None:
        with tempfile.TemporaryDirectory(prefix="uets-playback-cli-") as temp:
            work = Path(temp)
            cryptol2 = work / "cryptol2"
            _write_cryptol2_fixtures(cryptol2)
            config_path = work / "playback.yaml"
            config_path.write_text(
                yaml.safe_dump({
                    "mode": "playback",
                    "playback": {
                        "method": "cpcv",
                        "source": "cryptol2",
                        "max_abs_correlation": 1.0,
                        "n_splits": 4,
                        "n_test_splits": 2,
                        "cryptol2": {
                            "symbols": ["BTCUSDT", "ETHUSDT"],
                            "path_glob": str(
                                cryptol2 / "{symbol}" / "merged" / "**" / "*.parquet"
                            ),
                        },
                    },
                }),
                encoding="utf-8",
            )
            result = subprocess.run(
                [
                    "cargo",
                    "run",
                    "--manifest-path",
                    "uets_hot/Cargo.toml",
                    "--bin",
                    "dev_test",
                    "--",
                    "playback",
                    "--config",
                    str(config_path),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                result.returncode,
                0,
                msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
            )
            self.assertIn("Playback report: cpcv", result.stdout)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PlaybackRunnerTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print("SUCCESSFUL")
def test_cryptohft_rows_use_full_event_merger_schema():
    from uets_tools.pipelines.uets_trades.src.playback_online.lazy_loader import (
        _event_merger_columns,
        _cryptohft_l2_rows_to_bars,
    )

    timestamp_ms = 1_751_245_200_083
    # Fixture has the raw CryptoHFTData shape: event time, side, price, qty.
    # Reversed order proves conversion sorts the book into canonical price order.
    source_rows = [
        (timestamp_ms, "bid", 100.0 - level, float(level))
        for level in reversed(range(1, 21))
    ] + [
        (timestamp_ms, "ask", 101.0 + level, float(level))
        for level in reversed(range(1, 21))
    ]
    bar = _cryptohft_l2_rows_to_bars(source_rows, "fixture")[0]
    row = bar.event_merger_row
    assert row is not None

    assert len(row) == 128
    assert list(row) == _event_merger_columns()
    assert row["timestamp"] == 1_751_245_200_083_000_000
    assert row["event_type"] == "LOB"
    assert row["event_sequence"] == 1_751_245_200_083
    assert row["book_state__best_bid_price"] == 99.0
    assert row["book_state__best_ask_price"] == 102.0
    assert row["book_state__bid_price_20"] == 80.0
    assert row["book_state__ask_price_20"] == 121.0
    assert row["lob__final_update_id"] == 1_751_245_200_083
    assert row["agg__price"] is None
    assert bar.bid == 99.0
    assert bar.ask == 102.0
    print("CryptoHFTData event_merger proof:")
    print(json.dumps({
        "source_rows": len(source_rows),
        "converted_lob_rows": 1,
        "field_count": len(row),
        "timestamp_ns": row["timestamp"],
        "event_type": row["event_type"],
        "event_sequence": row["event_sequence"],
        "synthetic_lob_final_update_id": row["lob__final_update_id"],
        "synthetic_id_basis": "source event_time in milliseconds",
        "bid_levels": 20,
        "ask_levels": 20,
        "best_bid": [row["book_state__best_bid_price"], row["book_state__best_bid_qty"]],
        "best_ask": [row["book_state__best_ask_price"], row["book_state__best_ask_qty"]],
        "bid_level_20": [row["book_state__bid_price_20"], row["book_state__bid_qty_20"]],
        "ask_level_20": [row["book_state__ask_price_20"], row["book_state__ask_qty_20"]],
        "trade_payload": row["agg__price"],
    }, indent=2))
