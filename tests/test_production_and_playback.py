"""Focused examples and unit tests for playback, configuration, and serialization.

These tests do not exercise live websocket/API ingestion, RocksDB rollover, or
process-crash dashboard recovery; those require integration tests.
"""

from __future__ import annotations

import datetime
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from uetsh.playback import (
    CPCVRunner,
    LazyOnlineDataLoader,
    MonteCarloRunner,
    PurgedWalkForwardRunner,
    export_html_chart,
    render_multi_path_chart,
    run_cpcv,
    run_monte_carlo,
    run_purged_walk_forward,
)


class TestStrategyExecutionAndDataStream(unittest.TestCase):
    """Illustrate position transitions and decode a sample stream payload."""

    def test_example_position_transitions(self):
        """Verify the example signal loop enters and exits a position."""
        prices = [100.0, 101.0, 102.5, 101.8, 99.0, 98.0, 97.5, 99.2]
        position = "FLAT"
        trades = []
        entry_price = 0.0

        for p in prices:
            if position == "FLAT" and p > 102.0:
                position = "LONG"
                entry_price = p
                trades.append(("BUY", p))
            elif position == "LONG" and p < 100.0:
                position = "FLAT"
                trades.append(("EXIT", p))

        self.assertEqual(len(trades), 2)
        self.assertEqual(trades[0], ("BUY", 102.5))
        self.assertEqual(trades[1], ("EXIT", 99.0))
        self.assertEqual(position, "FLAT")

    def test_sample_stream_payload_decoding(self):
        """Verify a sample line protocol payload decodes without errors."""
        payload = b"timestamp:1800000000000\nprice:65000.5\nbid_price:64999.0\nask_price:65001.0\n"
        decoded = {}
        for line in payload.decode("utf-8").strip().split("\n"):
            k, v = line.split(":")
            decoded[k.strip()] = float(v.strip())

        self.assertEqual(decoded["price"], 65000.5)
        self.assertEqual(decoded["bid_price"], 64999.0)
        self.assertEqual(decoded["ask_price"], 65001.0)


class TestDatabasePartitionRollover(unittest.TestCase):
    """Check UTC date arithmetic at a midnight boundary, not RocksDB rollover."""

    def test_utc_date_changes_at_midnight(self):
        """Verify adjacent timestamps fall on different UTC dates."""
        # 2026-11-12 23:59:59 UTC
        t_before = 1794527999
        # 2026-11-13 00:00:01 UTC
        t_after = 1794528001

        day_before = datetime.datetime.fromtimestamp(t_before, tz=datetime.timezone.utc).strftime("%Y-%m-%d")
        day_after = datetime.datetime.fromtimestamp(t_after, tz=datetime.timezone.utc).strftime("%Y-%m-%d")

        self.assertEqual(day_before, "2026-11-12")
        self.assertEqual(day_after, "2026-11-13")
        self.assertNotEqual(day_before, day_after)


class TestDashboardStateFileRoundTrip(unittest.TestCase):
    """Check instance-state and session-marker file serialization only."""

    def test_instances_yaml_roundtrip_preserves_entries(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            control_dir = tmp / "control"
            control_dir.mkdir(parents=True)
            session_id = "test-session-recovery"
            instance_file = control_dir / f"{session_id}.instances.yaml"

            # 1. Dashboard had ofmr@btcusdt and ofmr@ethusdt running
            initial_state = [
                {"identity": "ofmr@btcusdt", "enabled": True},
                {"identity": "ofmr@ethusdt", "enabled": True},
            ]
            with instance_file.open("w", encoding="utf-8") as f:
                yaml.safe_dump(initial_state, f)

            # Session data represented by a fixture file, not RocksDB.
            session_data = tmp / "portfolio" / session_id
            session_data.mkdir(parents=True)
            (session_data / "portfolio_snapshot.json").write_text('{"equity": 10520.0}', encoding="utf-8")

            # The files are read back; no process crash or restart is performed.
            marker = tmp / "current_session"
            marker.write_text(f"{session_id}\n", encoding="utf-8")

            reused_session = marker.read_text(encoding="utf-8").strip()
            self.assertEqual(reused_session, session_id)

            # Read instance state file
            with instance_file.open("r", encoding="utf-8") as f:
                restored_state = yaml.safe_load(f)

            self.assertEqual(len(restored_state), 2)
            self.assertEqual(restored_state[0]["identity"], "ofmr@btcusdt")
            self.assertTrue(restored_state[0]["enabled"])
            self.assertEqual(restored_state[1]["identity"], "ofmr@ethusdt")
            self.assertTrue(restored_state[1]["enabled"])

            # Verify session data was preserved
            saved_equity = (session_data / "portfolio_snapshot.json").read_text(encoding="utf-8")
            self.assertIn("10520.0", saved_equity)

    def test_invalid_yaml_is_rejected(self):
        """The YAML parser rejects malformed state input."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "corrupt.yaml"
            path.write_text("::: [not valid yaml ::: broken", encoding="utf-8")
            content = path.read_text(encoding="utf-8")
            with self.assertRaises(yaml.YAMLError):
                yaml.safe_load(content)


class TestPresetSelectionExample(unittest.TestCase):
    """Illustrate preset: true/false selection between hot and cold settings."""

    def test_preset_flag_resolution(self):
        research_config = {
            "timeframe_barrier_secs": 300,
            "barrier_multiplier": 0.3,
            "confidence_threshold": 0.2,
            "lockout_seconds": 1000.0,
        }
        live_config_preset_true = {
            "preset": True,
            "trade": {"lockout_seconds": 10.0},
        }
        live_config_preset_false = {
            "preset": False,
            "trade": {"lockout_seconds": 10.0},
        }

        # Resolution when preset=True: uses research config
        resolved_true = research_config if live_config_preset_true.get("preset") else live_config_preset_true["trade"]
        self.assertEqual(resolved_true["lockout_seconds"], 1000.0)

        # Resolution when preset=False: uses live config
        resolved_false = research_config if live_config_preset_false.get("preset") else live_config_preset_false["trade"]
        self.assertEqual(resolved_false["lockout_seconds"], 10.0)


class TestPlaybackEngine(unittest.TestCase):
    """Task 2: Playback algorithms and explicit data-source behavior."""

    def test_synthetic_lazy_loader_month_buffering(self):
        loader = LazyOnlineDataLoader(
            symbol="BTCUSDT",
            start_date="2024-01-01",
            end_date="2024-03-01",
            bar_seconds=3600.0,
            source="synthetic",
        )
        bars = list(loader.stream_bars())
        self.assertGreater(len(bars), 100)
        self.assertGreater(bars[0].price, 0.0)
        # Monotonically increasing timestamps
        ts = [b.timestamp_ms for b in bars]
        self.assertEqual(ts, sorted(ts))
        start_ms = int(datetime.datetime(2024, 1, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)
        end_ms = int(datetime.datetime(2024, 3, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)
        self.assertGreaterEqual(ts[0], start_ms)
        self.assertLess(ts[-1], end_ms)
        self.assertEqual(loader.month_schedule, [(2024, 1), (2024, 2)])

    def test_cryptol2_source_fails_without_online_adapter(self):
        loader = LazyOnlineDataLoader(
            symbol="BTCUSDT",
            start_date="2024-01-01",
            end_date="2024-02-01",
            bar_seconds=3600.0,
            source="cryptol2",
        )
        with self.assertRaisesRegex(NotImplementedError, "remote CryptoL2/CryptoL1 streaming is not implemented"):
            next(loader.stream_bars())

    def test_purged_walk_forward_n_chunks(self):
        settings = {
            "symbol": "BTCUSDT",
            "start_date": "2024-01-01",
            "end_date": "2024-06-01",
            "n_chunks": 6,
            "bar_seconds": 3600.0,
            "source": "synthetic",
            "live_display": False,
        }
        metrics, telemetries = run_purged_walk_forward(settings)
        self.assertEqual(len(metrics), 1)
        self.assertGreater(len(telemetries), 0)
        self.assertGreater(len(metrics[0].equity_path), 10)
        self.assertGreater(metrics[0].trades, 0)

    def test_cpcv_combinatorial_evaluation(self):
        settings = {
            "symbol": "BTCUSDT",
            "start_date": "2024-01-01",
            "end_date": "2024-04-01",
            "n_splits": 4,
            "n_test_splits": 2,
            "n_chunks": 4,
            "bar_seconds": 3600.0,
            "source": "synthetic",
            "live_display": False,
        }
        metrics, _ = run_cpcv(settings)
        # Combinations: 4 choose 2 = 6 paths
        self.assertEqual(len(metrics), 6)
        for m in metrics:
            self.assertGreater(len(m.equity_path), 0)

    def test_parametric_monte_carlo_paths(self):
        settings = {
            "symbol": "BTCUSDT",
            "n_paths": 32,
            "n_bars": 50,
            "starting_capital": 10_000.0,
        }
        metrics = run_monte_carlo(settings)
        self.assertEqual(len(metrics), 32)
        for m in metrics:
            self.assertEqual(len(m.equity_path), 51)
            self.assertGreater(m.max_drawdown, -0.01)

    def test_multi_path_chart_rendering(self):
        """Verify final chart displays multiple paths."""
        paths = [
            [10000.0, 10100.0, 10250.0, 10400.0],
            [10000.0, 9900.0, 9850.0, 9950.0],
            [10000.0, 10050.0, 10150.0, 10300.0],
        ]
        chart = render_multi_path_chart(paths, title="TEST MULTI-PATH GRAPH")
        self.assertIn("TEST MULTI-PATH GRAPH", chart)
        self.assertIn("Max:", chart)
        self.assertIn("Min:", chart)
        self.assertIn("Total Paths: 3", chart)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "chart.html"
            export_html_chart(paths, out_file)
            self.assertTrue(out_file.exists())
            self.assertIn("Plotly.newPlot", out_file.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
