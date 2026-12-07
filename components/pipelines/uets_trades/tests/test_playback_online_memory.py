from __future__ import annotations

import io
import os
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import zstandard

from components.pipelines.uets_trades.src.playback_online.lazy_loader import (
    CryptoHFTBarStream,
    _iter_cryptohft_l2_rows_to_bars,
)


class _DownloadResponse:
    status_code = 200
    headers: dict[str, str] = {}

    def __init__(self, payload: bytes):
        self.payload = payload
        self.closed = False

    def iter_content(self, chunk_size: int):
        del chunk_size
        yield self.payload

    def raise_for_status(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


class OnlineLoaderMemoryTests(unittest.TestCase):
    def test_partial_updates_preserve_the_book_and_warm_up_before_range(self) -> None:
        rows = [
            (1_000, 100, "bid", 100.0 - level, 1.0)
            for level in range(21)
        ] + [
            (1_000, 100, "ask", 101.0 + level, 1.0)
            for level in range(21)
        ] + [
            (2_000, 101, "bid", 100.5, 2.0),
            (2_000, 102, "ask", 101.0, 0.0),
            (1_999, 103, "bid", 100.6, 3.0),
        ]

        bars = list(
            _iter_cryptohft_l2_rows_to_bars(
                rows,
                "test",
                start_ms=2_000,
                end_ms=3_000,
            )
        )

        self.assertEqual(len(bars), 1)
        self.assertEqual(bars[0].bid, 100.6)
        self.assertEqual(bars[0].ask, 102.0)
        self.assertEqual(
            bars[0].event_merger_row["book_state__best_bid_qty"],
            3.0,
        )
        self.assertEqual(bars[0].event_merger_row["event_sequence"], 103)

    def test_crossed_snapshot_can_be_skipped_and_counted_without_resetting_book(self) -> None:
        rows = [
            (1_000, 100, "bid", 100.0 - level, 1.0)
            for level in range(20)
        ] + [
            (1_000, 100, "ask", 101.0 + level, 1.0)
            for level in range(20)
        ] + [
            (2_000, 101, "bid", 102.0, 1.0),
            (3_000, 102, "bid", 102.0, 0.0),
        ]
        crossed = []

        bars = list(_iter_cryptohft_l2_rows_to_bars(
            rows,
            "test",
            skip_crossed=True,
            on_crossed=lambda *details: crossed.append(details),
        ))

        self.assertEqual([bar.timestamp_ms for bar in bars], [1_000, 3_000])
        self.assertEqual(len(crossed), 1)
        self.assertEqual(crossed[0], (2_000, 101, 102.0, 101.0))
        with self.assertRaisesRegex(RuntimeError, "crossed or locked"):
            list(_iter_cryptohft_l2_rows_to_bars(rows, "test"))

    def test_hourly_parquet_is_read_from_temporary_spools(self) -> None:
        rows = [
            (1_750_000_000_000, "bid", 100.0 - level / 100, 1.0)
            for level in range(20)
        ] + [
            (1_750_000_000_000, "ask", 101.0 + level / 100, 1.0)
            for level in range(20)
        ]
        table = pa.table({
            "event_time": [row[0] for row in rows],
            "final_update_id": [123] * len(rows),
            "side": [row[1] for row in rows],
            "price": [row[2] for row in rows],
            "quantity": [row[3] for row in rows],
        })
        parquet_buffer = io.BytesIO()
        pq.write_table(table, parquet_buffer)
        parquet_payload = parquet_buffer.getvalue()
        compressed_payload = zstandard.ZstdCompressor().compress(parquet_payload)
        interrupted = _DownloadResponse(compressed_payload[:-4])
        interrupted.headers = {"Content-Length": str(len(compressed_payload))}
        response = _DownloadResponse(compressed_payload)
        response.headers = {"Content-Length": str(len(compressed_payload))}
        with patch.dict(os.environ, {"CRYPTOHFTDATA_API_KEY": "<REQUIRED>"}):
            stream = CryptoHFTBarStream(
                "ETHUSDT",
                start_date="2025-06-30",
                end_date="2025-07-01",
            )
        spools = []

        def temporary_spool(*args, **kwargs):
            del args, kwargs
            spool = io.BytesIO()
            spools.append(spool)
            return spool

        with (
            patch("requests.get", side_effect=[interrupted, response]) as get,
            patch("tempfile.TemporaryFile", side_effect=temporary_spool) as make_spool,
        ):
            bars = list(stream._download_hour("2025-06-30", 0))

        self.assertEqual(len(bars), 1)
        self.assertEqual(bars[0].event_merger_row["event_type"], "LOB")
        self.assertTrue(response.closed)
        self.assertTrue(interrupted.closed)
        self.assertEqual(get.call_count, 2)
        self.assertNotIn("api_key", get.call_args.kwargs["params"])
        self.assertEqual(make_spool.call_count, 2)
        self.assertTrue(all(spool.closed for spool in spools))
        summary = stream.download_summary()
        self.assertEqual(summary["bytes_downloaded"], len(compressed_payload))
        self.assertEqual(summary["decompressed_bytes"], len(parquet_payload))


if __name__ == "__main__":
    unittest.main()
