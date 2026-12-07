from __future__ import annotations

import csv
import io
import unittest
import zipfile
from unittest.mock import patch

from components.pipelines.uets_trades.src.playback_online.lazy_loader import (
    MarketBar,
    OnlineAggTrade,
    _event_merger_columns,
    _trade_event_merger_row,
    iter_binance_agg_trades,
    iter_online_event_merger_rows,
)


class _ZipResponse:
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


def _aggtrades_zip(rows: list[list[str]]) -> bytes:
    csv_buffer = io.StringIO(newline="")
    writer = csv.writer(csv_buffer)
    writer.writerow([
        "aggTradeId", "price", "quantity", "firstTradeId",
        "lastTradeId", "transactTime", "isBuyerMaker", "isBestMatch",
    ])
    writer.writerows(rows)
    archive_buffer = io.BytesIO()
    with zipfile.ZipFile(archive_buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("ETHUSDT-aggTrades-2025-06-30.csv", csv_buffer.getvalue())
    return archive_buffer.getvalue()


class OnlineAggTradesTests(unittest.TestCase):
    def test_daily_archive_is_parsed_from_a_temporary_spool(self) -> None:
        payload = _aggtrades_zip([
            ["10", "2500.5", "0.2", "20", "22", "1751241600000", "true", "true"],
            ["11", "2500.6", "0.1", "23", "23", "1751241600001", "false", "true"],
        ])
        response = _ZipResponse(payload)
        spools = []

        def temporary_spool(*args, **kwargs):
            del args, kwargs
            spool = io.BytesIO()
            spools.append(spool)
            return spool

        with (
            patch("requests.get", return_value=response),
            patch(
                "components.pipelines.uets_trades.src.playback_online.lazy_loader."
                "tempfile.TemporaryFile",
                side_effect=temporary_spool,
            ) as make_spool,
        ):
            trades = list(iter_binance_agg_trades("ETHUSDT", "2025-06-30"))

        self.assertEqual(len(trades), 2)
        self.assertEqual(trades[0], OnlineAggTrade(
            timestamp_ms=1_751_241_600_000,
            agg_trade_id=10,
            price=2500.5,
            quantity=0.2,
            first_trade_id=20,
            last_trade_id=22,
            is_buyer_maker=True,
        ))
        self.assertFalse(trades[1].is_buyer_maker)
        self.assertTrue(response.closed)
        make_spool.assert_called_once()
        self.assertTrue(spools[0].closed)

    def test_trade_rows_use_the_canonical_event_merger_schema(self) -> None:
        trade = OnlineAggTrade(1_751_241_600_000, 10, 2500.5, 0.2, 20, 22, True)

        row = _trade_event_merger_row(trade, 7)

        self.assertEqual(len(row), 128)
        self.assertEqual(set(row), set(_event_merger_columns()))
        self.assertEqual(row["event_type"], "TRADE")
        self.assertEqual(row["event_sequence"], 7)
        self.assertEqual(row["timestamp"], trade.timestamp_ms * 1_000_000)
        self.assertEqual(row["agg__agg_trade_id"], 10)
        self.assertEqual(row["agg__is_buyer_maker"], True)
        self.assertEqual(row["source_agg__last_trade_id"], 22)

    def test_l2_and_trades_merge_in_timestamp_order_with_stable_sequence(self) -> None:
        day_start_ms = 1_751_241_600_000
        l2_rows = []
        for timestamp_ms, update_id in (
            (day_start_ms, 101),
            (day_start_ms + 1000, 102),
        ):
            row = dict.fromkeys(_event_merger_columns())
            row.update({
                "timestamp": timestamp_ms * 1_000_000,
                "event_type": "LOB",
                "event_sequence": update_id,
                "lob__event_time": timestamp_ms,
                "lob__final_update_id": update_id,
            })
            l2_rows.append(MarketBar(
                timestamp_ms, 100.5, 100.0, 101.0, event_merger_row=row
            ))

        class FakeL2Stream:
            def __init__(self, *args, **kwargs):
                del args, kwargs

            def set_range(self, start_ms: int, end_ms: int) -> None:
                self.requested_range = (start_ms, end_ms)

            def __iter__(self):
                return iter(l2_rows)

            def download_summary(self):
                return {"missing_hours": []}

            def close(self) -> None:
                return None

        trades = [
            OnlineAggTrade(day_start_ms, 50, 100.5, 0.3, 70, 71, False),
        ]
        summaries = []
        with (
            patch(
                "components.pipelines.uets_trades.src.playback_online.lazy_loader."
                "CryptoHFTBarStream",
                FakeL2Stream,
            ),
            patch(
                "components.pipelines.uets_trades.src.playback_online.lazy_loader."
                "iter_binance_agg_trades",
                side_effect=lambda symbol, day, **kwargs: iter(trades),
            ),
        ):
            rows = list(iter_online_event_merger_rows(
                "ETHUSDT", "2025-06-30", "2025-07-01",
                on_summary=summaries.append,
            ))

        self.assertEqual([row["event_type"] for row in rows], ["LOB", "TRADE", "LOB"])
        self.assertEqual([row["event_sequence"] for row in rows], [0, 1, 2])
        self.assertEqual(
            [row["timestamp"] for row in rows],
            [
                day_start_ms * 1_000_000,
                day_start_ms * 1_000_000,
                (day_start_ms + 1000) * 1_000_000,
            ],
        )
        self.assertEqual(summaries[0]["event_count"], 3)
        self.assertEqual(summaries[0]["aggtrades_count"], 1)


if __name__ == "__main__":
    unittest.main()
