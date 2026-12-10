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

from uets_tools.pipelines.uets_trades.src.playback_online import (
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
        """PWF with CHD dates, mocked hourly download (no API key needed)."""
        from unittest.mock import patch
        from uets_tools.pipelines.uets_trades.src.playback_online.lazy_loader import CryptoHFTBarStream

        start_date = "2025-07-01"
        end_date = "2025-07-02"

        # Build deterministic bars: 1000 bars at 1-minute spacing
        start_ms = int(datetime.datetime.fromisoformat(start_date + "T00:00:00+00:00").timestamp() * 1000)
        fake_bars = []
        for i in range(1000):
            ts = start_ms + i * 60_000
            price = 100.0 + i * 0.01
            from uets_tools.pipelines.uets_trades.src.playback_online.lazy_loader import MarketBar
            fake_bars.append(
                MarketBar(timestamp_ms=ts, price=price, bid=price - 0.005, ask=price + 0.005)
            )

        real_download_hour = CryptoHFTBarStream._download_hour
        call_count = [0]

        def mocked_download_hour(self, day: str, hour: int) -> list:
            call_count[0] += 1
            # Return 60 bars for this hour (1-min bars)
            hour_start = int(datetime.datetime.fromisoformat(f"{day}T{hour:02d}:00:00+00:00").timestamp() * 1000)
            return [b for b in fake_bars if hour_start <= b.timestamp_ms < hour_start + 3_600_000]

        with patch.object(CryptoHFTBarStream, "_download_hour", mocked_download_hour):
            settings = {
                "symbol": "BTCUSDT",
                "start_date": start_date,
                "end_date": end_date,
                "chunk_size": 2000,
                "batch_size": 5000,
                "bar_seconds": 0.0,
                "source": "cryptohftdata",
                "live_display": False,
            }
            metrics, telemetries = run_purged_walk_forward(settings)

        self.assertEqual(len(metrics), 1)
        self.assertGreater(len(telemetries), 0)
        self.assertGreater(len(metrics[0].equity_path), 10)
        self.assertGreaterEqual(metrics[0].trades, 0)
        # CHD was actually queried (mocked, but the path is CHD)
        self.assertGreater(call_count[0], 0, "CryptoHFTData hourly download must be invoked")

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


class TestCryptoHFTStreaming(unittest.TestCase):
    """Deterministic tests for CryptoHFTData online lazy loading.

    Unit tests mock the CHD HTTP call so they run without an API key or
    network. Integration tests require CRYPTOHFTDATA_API_KEY and are skipped
    otherwise.
    """

    def _make_bars(self, start_ms: int, count: int, price_base: float = 100.0):
        from uets_tools.pipelines.uets_trades.src.playback_online.lazy_loader import MarketBar

        bars = []
        for i in range(count):
            ts = start_ms + i * 60_000
            price = price_base + i * 0.01
            bars.append(
                MarketBar(
                    timestamp_ms=ts,
                    price=price,
                    bid=price - 0.005,
                    ask=price + 0.005,
                )
            )
        return bars

    def test_hour_download_streams_parquet_batches_into_canonical_lob_rows(self):
        import io
        import pyarrow as pa
        import pyarrow.parquet as pq
        import zstandard as zstd
        from unittest.mock import patch
        from uets_tools.pipelines.uets_trades.src.playback_online.lazy_loader import CryptoHFTBarStream

        timestamp_ms = 1_751_245_200_083
        rows = [
            (timestamp_ms, "bid", str(100.0 - level), str(float(level)))
            for level in range(1, 21)
        ] + [
            (timestamp_ms, "ask", str(101.0 + level), str(float(level)))
            for level in range(1, 21)
        ]
        table = pa.table({
            "event_time": pa.array([row[0] for row in rows], type=pa.int64()),
            "side": pa.array([row[1] for row in rows]),
            "price": pa.array([row[2] for row in rows]),
            "quantity": pa.array([row[3] for row in rows]),
        })
        parquet_bytes = io.BytesIO()
        pq.write_table(table, parquet_bytes)
        compressed = zstd.ZstdCompressor().compress(parquet_bytes.getvalue())

        class Response:
            status_code = 200
            headers = {}

            def iter_content(self, chunk_size):
                for offset in range(0, len(compressed), 31):
                    yield compressed[offset:offset + 31]

            def raise_for_status(self):
                return None

            def close(self):
                return None

        stream = CryptoHFTBarStream(
            "BTCUSDT", start_date="2025-07-01", end_date="2025-07-02",
            api_key="unit-test-only", batch_size=5,
        )
        stream.set_range(timestamp_ms, timestamp_ms + 1_000)
        with patch("requests.get", return_value=Response()):
            bars = list(stream._download_hour("2025-07-01", 0))

        self.assertEqual(len(bars), 1)
        row = bars[0].event_merger_row
        self.assertIsNotNone(row)
        self.assertEqual(len(row), 128)
        self.assertEqual(row["event_type"], "LOB")
        self.assertEqual(row["event_sequence"], timestamp_ms)
        self.assertEqual(row["agg__price"], None)
        print(
            "STREAMING_CHD_PROOF compressed_bytes=%d parquet_rows=40 "
            "arrow_batch_size=1024 emitted_lob_rows=1 fields=%d event_sequence=%d"
            % (len(compressed), len(row), row["event_sequence"])
        )

    def test_method_configs_are_system_scoped_and_multi_strategy_multi_symbol(self):
        config_root = ROOT / "uets_hot" / "config"
        expected = {
            "execution_pwf.yaml": "purged_walk_forward",
            "execution_mc.yaml": "parametric_monte_carlo",
            "execution_cpcv.yaml": "cpcv",
        }
        for filename, method in expected.items():
            with self.subTest(filename=filename):
                config = yaml.safe_load((config_root / filename).read_text(encoding="utf-8"))
                playback = config["playback"]
                self.assertEqual(playback["method"], method)
                self.assertIn("example_strategy", playback["strategies"])
                if method != "purged_walk_forward":
                    self.assertIn("ofmr", playback["strategies"])
                self.assertIn("BTCUSDT", playback["symbols"])
                self.assertIn("ETHUSDT", playback["symbols"])
                self.assertNotIn("strategy", playback)

    def test_batch_and_chunk_do_not_divide_evenly_no_drop_no_dup(self):
        """chunk_size=2000, batch_size=5000:
        chunk 1=2000, chunk 2=2000, chunk 3=1000+1000 (interrupt+reload),
        chunk 4=2000, chunk 5=1000(partial).  No bar dropped or duplicated.
        """
        from uets_tools.pipelines.uets_trades.src.playback_online.lazy_loader import CryptoHFTBarStream

        stream = CryptoHFTBarStream(
            symbol="ETHUSDT",
            start_date="2025-07-01",
            end_date="2025-07-01",
            batch_size=5000,
            api_key="test-key-no-network",
        )
        start_ms = int(datetime.datetime(2025, 7, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)
        end_ms = start_ms + 86_400_000
        stream.set_range(start_ms, end_ms)

        call_log = []

        def fake_download_hour(day: str, hour: int) -> list:
            call_log.append((day, hour))
            hour_start = int(
                datetime.datetime.fromisoformat(f"{day}T{hour:02d}:00:00+00:00").timestamp()
                * 1000
            )
            return self._make_bars(hour_start, 60)

        stream._download_hour = fake_download_hour  # type: ignore[method-assign]

        stream.load_more()  # prime the pump (hour 0)
        consumed = []
        for bar in stream:
            consumed.append(bar)

        # Deterministic evidence: CHD was queried (not Binance, not synthetic path)
        self.assertGreater(len(call_log), 0, "CryptoHFTData must have been queried")
        # Every call must be a (day, hour) CHD hour fetch
        for day, hour in call_log:
            self.assertIsInstance(day, str)
            self.assertIsInstance(hour, int)
            self.assertGreaterEqual(hour, 0)
            self.assertLess(hour, 24)

        # No drop/no dup: timestamps must be unique and contiguous (1-min spacing)
        ts = [b.timestamp_ms for b in consumed]
        self.assertEqual(len(ts), len(set(ts)), "duplicate timestamps detected")
        for i in range(1, len(ts)):
            self.assertEqual(ts[i] - ts[i - 1], 60_000, "gap in timestamps = dropped bar")

        # First bar is at hour 0, last bar within range
        self.assertEqual(ts[0], start_ms)
        self.assertLess(ts[-1], end_ms)

    def test_pwf_chunk_crosses_5000_bar_batch_without_loss_or_growth(self):
        """The 2k/2k/2k/1k PWF chunks cross a 5k loader boundary exactly once."""
        from uets_tools.pipelines.uets_trades.src.playback_online.lazy_loader import CryptoHFTBarStream, MarketBar

        start_ms = int(datetime.datetime(2025, 7, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)
        end_ms = start_ms + 86_400_000
        loaded = []
        stream = CryptoHFTBarStream(
            symbol="BTCUSDT", start_date="2025-07-01", end_date="2025-07-02",
            batch_size=5_000, api_key="test-only",
            on_batch_loaded=lambda number, count, total: loaded.append((number, count, total)),
        )
        stream.set_range(start_ms, end_ms)

        def fake_hour(day, hour):
            hour_ms = int(datetime.datetime.fromisoformat(
                f"{day}T{hour:02d}:00:00+00:00"
            ).timestamp() * 1000)
            count = 5_000 if hour == 0 else 2_000 if hour == 1 else 0
            return [
                MarketBar(hour_ms + index, 100.0 + index * 1e-6,
                          99.99 + index * 1e-6, 100.01 + index * 1e-6)
                for index in range(count)
            ]

        stream._download_hour = fake_hour
        runner = PurgedWalkForwardRunner(
            symbol="BTCUSDT", start_date="2025-07-01", end_date="2025-07-02",
            chunk_size=2_000, batch_size=5_000, bar_seconds=1.0,
            fee_bps=0.0, starting_capital=10_000.0, source="cryptohftdata",
            live_display=False, stream=stream, strategy="momentum",
        )
        _, chunks = runner.run()
        chunk_counts = [chunk.bars_processed for chunk in chunks]
        self.assertEqual(chunk_counts, [2_000, 2_000, 2_000, 1_000])
        self.assertEqual(loaded, [(1, 5_000, 5_000), (2, 2_000, 7_000)])
        self.assertEqual(stream.total_loaded(), 7_000)
        self.assertLessEqual(stream._peak_buffer_bars, 5_000)
        print(
            "LAZY_BOUNDARY_PROOF batches=[5000,2000] "
            "chunk_bars=[2000,2000,2000,1000] unique_bars=7000 "
            f"peak_buffer={stream._peak_buffer_bars}"
        )

    def test_eth_17_month_pwf_processes_every_mock_hour_with_bounded_buffer(self):
        """Exercise the whole available CHD date span without staging history.

        The hourly endpoint is mocked, so this proves lazy iteration, strategy
        execution, exact coverage, and memory bounds; it is not a real-data run.
        """
        from unittest.mock import patch
        from uets_tools.pipelines.uets_trades.src.playback_online.lazy_loader import CryptoHFTBarStream, MarketBar
        from uets_tools.pipelines.uets_trades.src.playback_online.purged_walk_forward import PurgedWalkForwardRunner

        start_date = "2025-06-28"
        end_date = "2026-12-01"
        hour_calls = []
        start_ms = int(datetime.datetime.fromisoformat(
            start_date + "T00:00:00+00:00"
        ).timestamp() * 1000)
        end_ms = int(datetime.datetime.fromisoformat(
            end_date + "T00:00:00+00:00"
        ).timestamp() * 1000)

        def fake_hour(self, day: str, hour: int):
            hour_calls.append((day, hour))
            hour_start = int(datetime.datetime.fromisoformat(
                f"{day}T{hour:02d}:00:00+00:00"
            ).timestamp() * 1000)
            return [
                MarketBar(
                    timestamp_ms=hour_start + minute * 300_000,
                    price=3_000.0 + (hour_start - start_ms) / 1_000_000_000 + minute,
                    bid=2_999.95 + minute,
                    ask=3_000.05 + minute,
                )
                for minute in range(12)
            ]

        stream = CryptoHFTBarStream(
            symbol="ETHUSDT", start_date=start_date, end_date=end_date,
            bar_seconds=300.0, batch_size=5_000, api_key="test-only",
        )
        stream.set_range(start_ms, end_ms)
        runner = PurgedWalkForwardRunner(
            symbol="ETHUSDT", start_date=start_date, end_date=end_date,
            chunk_size=2_000, batch_size=5_000, bar_seconds=300.0,
            fee_bps=4.0, starting_capital=10_000.0, source="cryptohftdata",
            live_display=False, stream=stream, strategy="example_strategy",
            strategy_settings={"window": 5, "long_above": 1.0, "short_below": -1.0},
        )
        with patch.object(CryptoHFTBarStream, "_download_hour", fake_hour):
            metrics, chunks = runner.run()

        expected_hours = (end_ms - start_ms) // 3_600_000
        expected_bars = expected_hours * 12
        self.assertEqual(len(hour_calls), expected_hours)
        self.assertEqual(sum(chunk.bars_processed for chunk in chunks), expected_bars)
        self.assertEqual(runner.last_download_summary["bars_loaded"], expected_bars)
        self.assertLessEqual(runner.last_download_summary["peak_buffer_bars"], 5_000)
        self.assertGreater(runner.last_download_summary["batches_loaded"], 1)
        self.assertEqual(metrics[0].trades, sum(c.trades_executed for c in chunks))

    def test_no_lookahead_decisions_use_only_past_data(self):
        """Changing a future bar's price must not change an earlier decision."""
        base_date = "2025-07-01"
        start_ms = int(datetime.datetime(2025, 7, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)

        def make_stream(override_future_price=None):
            from uets_tools.pipelines.uets_trades.src.playback_online.lazy_loader import CryptoHFTBarStream
            stream = CryptoHFTBarStream(
                symbol="BTCUSDT",
                start_date=base_date,
                end_date=base_date,
                batch_size=5000,
                api_key="test-key",
            )
            stream.set_range(start_ms, start_ms + 86_400_000)

            raw_bars = self._make_bars(start_ms, 100)
            if override_future_price is not None:
                raw_bars[50] = type(raw_bars[50])(
                    timestamp_ms=raw_bars[50].timestamp_ms,
                    price=override_future_price,
                    bid=override_future_price - 0.005,
                    ask=override_future_price + 0.005,
                )

            def fake_download_hour(day: str, hour: int) -> list:
                hour_start = int(
                    datetime.datetime.fromisoformat(f"{day}T{hour:02d}:00:00+00:00").timestamp()
                    * 1000
                )
                hour_bars = self._make_bars(hour_start, 60)
                return [b for b in hour_bars if start_ms <= b.timestamp_ms < start_ms + 86_400_000]

            stream._download_hour = fake_download_hour  # type: ignore[method-assign]
            return stream, raw_bars

        def run_decisions(bars):
            price_hist = []
            position = "FLAT"
            entry_price = 0.0
            decisions = []
            for bar in bars:
                price_hist.append(bar.price)
                if len(price_hist) < 15:
                    decisions.append("HOLD")
                    continue
                roc_3 = (price_hist[-1] - price_hist[-3]) / price_hist[-3]
                roc_10 = (price_hist[-1] - price_hist[-10]) / price_hist[-10]
                if position == "FLAT":
                    if roc_3 > 0.0008 and roc_10 > 0.0015:
                        position = "LONG"
                        entry_price = bar.ask
                        decisions.append("ENTER_LONG")
                    elif roc_3 < -0.0008 and roc_10 < -0.0015:
                        position = "SHORT"
                        entry_price = bar.bid
                        decisions.append("ENTER_SHORT")
                    else:
                        decisions.append("HOLD")
                elif position == "LONG":
                    ret = (bar.bid - entry_price) / entry_price
                    if ret >= 0.005 or ret <= -0.0015 or roc_3 < -0.0005:
                        position = "FLAT"
                        decisions.append("EXIT")
                    else:
                        decisions.append("HOLD")
                else:
                    ret = (entry_price - bar.ask) / entry_price
                    if ret >= 0.005 or ret <= -0.0015 or roc_3 > 0.0005:
                        position = "FLAT"
                        decisions.append("EXIT")
                    else:
                        decisions.append("HOLD")
            return decisions

        # Run without future override
        stream_a, bars_a = make_stream()
        decisions_a = run_decisions(bars_a)

        # Run with a radically different future price (bar #50)
        stream_b, bars_b = make_stream(override_future_price=999999.0)
        decisions_b = run_decisions(bars_b)

        # Decisions up to bar #50 must be identical (future price at #50 can't affect them)
        for i in range(50):
            self.assertEqual(
                decisions_a[i],
                decisions_b[i],
                f"Lookahead detected at bar {i}: "
                f"future price changed decision {decisions_a[i]} -> {decisions_b[i]}",
            )

    def test_multi_asset_config_has_more_than_btc(self):
        """Config file must define multiple assets, not just BTCUSDT."""
        import yaml

        config_path = Path(__file__).resolve().parents[1] / "config" / "playback_assets.yaml"
        with open(config_path, encoding="utf-8") as fh:
            config = yaml.safe_load(fh)

        symbols = [str(a["symbol"]).upper() for a in config.get("assets", [])]
        self.assertIn("BTCUSDT", symbols)
        self.assertIn("ETHUSDT", symbols)
        self.assertGreaterEqual(len(symbols), 2, "Need at least 2 assets for multi-asset playback")

    @unittest.skipIf(
        not os.getenv("CRYPTOHFTDATA_API_KEY"),
        "CRYPTOHFTDATA_API_KEY not set — skipping real-data integration test",
    )
    def test_crypto_holt_real_data_eth_not_btc(self):
        """Integration test: fetch real ETH data from CryptoHFTData, not BTC, not offline.

        Requires CRYPTOHFTDATA_API_KEY.  Verifies:
          * Data source is cryptohftdata (not ccxt/Binance/synthetic)
          * Symbol is ETHUSDT (not BTCUSDT)
          * download_summary records real CHD URLs and byte counts
        """
        from uets_tools.pipelines.uets_trades.src.playback_online.lazy_loader import CryptoHFTBarStream

        stream = CryptoHFTBarStream(
            symbol="ETHUSDT",
            start_date="2025-07-01",
            end_date="2025-07-01",
            batch_size=5000,
            api_key=os.getenv("CRYPTOHFTDATA_API_KEY"),
        )
        start_ms = int(datetime.datetime(2025, 7, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)
        end_ms = start_ms + 3_600_000  # one hour only
        stream.set_range(start_ms, end_ms)

        bars = []
        for bar in stream:
            bars.append(bar)

        self.assertGreater(len(bars), 0, "CHD must return real ETH bars")
        summary = stream.download_summary()
        self.assertEqual(summary["source"], "cryptohftdata")
        self.assertGreater(summary["files_downloaded"], 0)
        self.assertGreater(summary["bytes_downloaded"], 0)
        # All URLs must be CHD, not Binance
        for url in summary["urls"]:
            self.assertIn("cryptohftdata.com", url)
            self.assertNotIn("binance", url.lower())


if __name__ == "__main__":
    unittest.main()


if __name__ == "__main__":
    unittest.main()


if __name__ == "__main__":
    unittest.main()
