"""Playback loader with online CryptoHFTData L2 and Binance aggTrades.

Supports one online L2 source for streaming playback:
- ``cryptohftdata`` -- L2 market data from CryptoHFTData (binance_futures L2
  orderbook hourly Parquet), downloaded directly from
  https://api.cryptohftdata.com/v1/download

Binance USD-M aggTrades are downloaded as daily ZIP archives. L2 and trades
are merged deterministically into the canonical 128-field event-merger rows.
Compressed archives and decompressed L2 Parquet are spooled to temporary files;
event buffers remain batch-bounded.

Lazy loading: bars are fetched from CryptoHFTData in fixed-size batches
(``batch_size``, default 5000). When the buffer is exhausted, ``load_more()``
delivers the next batch (downloading the next hourly CHD Parquet file on demand).
Purged walk-forward consumes bars in independent ``chunk_size`` chunks
(default 2000), so a chunk can straddle a batch boundary (the
"interrupt + lazy load" pattern).

No ccxt. No Binance REST. No synthetic fallback in CryptoHFTBarStream.
"""

from __future__ import annotations

import calendar
import csv
import datetime
import gc
import heapq
import io
import math
import os
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Generator, Iterable, Iterator, Optional

from .env import load_project_env

CHD_BASE = "https://api.cryptohftdata.com/v1"
BINANCE_VISION_BASE = "https://data.binance.vision/data/futures/um/daily/aggTrades"
CHD_MIN_DATE = datetime.date(2025, 6, 28)
MAX_AGGTRADES_ARCHIVE_BYTES = 512 * 1024 * 1024


@dataclass
class MarketBar:
    timestamp_ms: int
    price: float
    bid: float
    ask: float
    position: float | None = None
    risk_fraction: float | None = None
    # Full 128-field event_merger row from the source event. Bar-only callers
    # may leave this unset; CryptoHFTData playback always populates it.
    event_merger_row: dict[str, int | float | str | None] | None = None


@dataclass(frozen=True)
class OnlineAggTrade:
    timestamp_ms: int
    agg_trade_id: int
    price: float
    quantity: float
    first_trade_id: int
    last_trade_id: int
    is_buyer_maker: bool


def _binance_agg_trades_url(symbol: str, day: datetime.date) -> str:
    symbol = symbol.upper()
    return (
        f"{BINANCE_VISION_BASE}/{symbol}/"
        f"{symbol}-aggTrades-{day.isoformat()}.zip"
    )


def iter_binance_agg_trades(
    symbol: str,
    day: str | datetime.date,
    *,
    retries: int = 4,
    on_archive_downloaded: Callable[[int], None] | None = None,
) -> Iterator[OnlineAggTrade]:
    """Yield validated Binance USD-M aggTrades from a disk-backed daily ZIP."""
    import requests

    trading_day = (
        datetime.date.fromisoformat(day) if isinstance(day, str) else day
    )
    if retries < 0:
        raise ValueError("retries must be non-negative")
    url = _binance_agg_trades_url(symbol, trading_day)
    with tempfile.TemporaryFile(mode="w+b") as payload:
        downloaded_size = 0
        for attempt in range(retries + 1):
            response = None
            payload.seek(0)
            payload.truncate(0)
            downloaded_size = 0
            try:
                response = requests.get(
                    url,
                    headers={"User-Agent": "OFMR-v2/1.0"},
                    timeout=120,
                    stream=True,
                )
                if response.status_code == 404:
                    raise FileNotFoundError(
                        f"Binance aggTrades archive is unavailable: {url}"
                    )
                if response.status_code == 429 or response.status_code >= 500:
                    retry_after = response.headers.get("Retry-After")
                    if attempt == retries:
                        response.raise_for_status()
                    try:
                        wait = float(retry_after) if retry_after else 2.0**attempt
                    except ValueError:
                        wait = 2.0**attempt
                    response.close()
                    time.sleep(min(30.0, wait))
                    continue
                response.raise_for_status()
                expected_size = response.headers.get("Content-Length")
                for block in response.iter_content(chunk_size=1024 * 1024):
                    if not block:
                        continue
                    downloaded_size += len(block)
                    if downloaded_size > MAX_AGGTRADES_ARCHIVE_BYTES:
                        raise RuntimeError(
                            f"Binance aggTrades archive exceeds the configured "
                            f"size limit of {MAX_AGGTRADES_ARCHIVE_BYTES} bytes: {url}"
                        )
                    payload.write(block)
                if expected_size is not None and downloaded_size != int(expected_size):
                    raise requests.ConnectionError(
                        f"incomplete Binance aggTrades download: received {downloaded_size} "
                        f"of {expected_size} bytes from {url}"
                    )
                break
            except FileNotFoundError:
                raise
            except requests.HTTPError:
                raise
            except (requests.RequestException, OSError, ValueError) as exc:
                if attempt == retries:
                    raise RuntimeError(
                        f"Binance aggTrades download failed after {retries + 1} "
                        f"attempts: {url}: {exc}"
                    ) from exc
                time.sleep(min(30.0, 2.0**attempt))
            finally:
                if response is not None:
                    response.close()

        if downloaded_size == 0:
            raise ValueError(f"Binance aggTrades archive is empty: {url}")
        if on_archive_downloaded is not None:
            on_archive_downloaded(downloaded_size)
        payload.seek(0)
        try:
            archive = zipfile.ZipFile(payload)
        except zipfile.BadZipFile as exc:
            raise ValueError(f"Binance aggTrades response is not a valid ZIP: {url}") from exc

        with archive:
            csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
            if len(csv_names) != 1:
                raise ValueError(
                    f"Expected one CSV in Binance archive {url}, found {len(csv_names)}"
                )
            with archive.open(csv_names[0], "r") as binary:
                text = io.TextIOWrapper(binary, encoding="utf-8", newline="")
                records = csv.reader(text)
                first_row = next(records, None)
                if first_row is None:
                    raise ValueError(f"Binance aggTrades CSV is empty: {url}")
                if first_row[0].strip().lower() in {"aggtradeid", "agg_trade_id"}:
                    first_row = next(records, None)
                previous_time = -1
                previous_id = -1
                row_number = 0
                while first_row is not None:
                    row_number += 1
                    if len(first_row) < 7:
                        raise ValueError(
                            f"Malformed Binance aggTrades row {row_number} in {url}: "
                            f"expected at least 7 fields, got {len(first_row)}"
                        )
                    try:
                        agg_trade_id = int(first_row[0])
                        price = float(first_row[1])
                        quantity = float(first_row[2])
                        first_trade_id = int(first_row[3])
                        last_trade_id = int(first_row[4])
                        timestamp_ms = int(first_row[5])
                        maker_text = first_row[6].strip().lower()
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"Malformed Binance aggTrades row {row_number} in {url}"
                        ) from exc
                    if maker_text not in {"true", "false", "0", "1"}:
                        raise ValueError(
                            f"Invalid isBuyerMaker value {maker_text!r} in {url} "
                            f"row {row_number}"
                        )
                    if (
                        agg_trade_id <= previous_id
                        or timestamp_ms < previous_time
                        or timestamp_ms <= 0
                        or first_trade_id > last_trade_id
                        or not math.isfinite(price)
                        or price <= 0.0
                        or not math.isfinite(quantity)
                        or quantity <= 0.0
                    ):
                        raise ValueError(
                            f"Invalid or out-of-order Binance aggTrades row {row_number} "
                            f"in {url}"
                        )
                    yield OnlineAggTrade(
                        timestamp_ms=timestamp_ms,
                        agg_trade_id=agg_trade_id,
                        price=price,
                        quantity=quantity,
                        first_trade_id=first_trade_id,
                        last_trade_id=last_trade_id,
                        is_buyer_maker=maker_text in {"true", "1"},
                    )
                    previous_time = timestamp_ms
                    previous_id = agg_trade_id
                    first_row = next(records, None)


def _trade_event_merger_row(
    trade: OnlineAggTrade, event_sequence: int
) -> dict[str, int | float | str | None]:
    row: dict[str, int | float | str | None] = dict.fromkeys(_event_merger_columns())
    row.update({
        "timestamp": trade.timestamp_ms * 1_000_000,
        "event_type": "TRADE",
        "event_sequence": event_sequence,
        "agg__agg_trade_id": trade.agg_trade_id,
        "agg__price": trade.price,
        "agg__quantity": trade.quantity,
        "agg__qty": trade.quantity,
        "agg__first_trade_id": trade.first_trade_id,
        "agg__last_trade_id": trade.last_trade_id,
        "agg__transact_time": trade.timestamp_ms,
        "agg__is_buyer_maker": trade.is_buyer_maker,
        "source_agg__agg_trade_id": trade.agg_trade_id,
        "source_agg__price": trade.price,
        "source_agg__quantity": trade.quantity,
        "source_agg__first_trade_id": trade.first_trade_id,
        "source_agg__last_trade_id": trade.last_trade_id,
        "source_agg__transact_time": trade.timestamp_ms,
        "source_agg__is_buyer_maker": trade.is_buyer_maker,
    })
    return row


def _utc_bound(value: str) -> datetime.datetime:
    try:
        parsed_date = datetime.date.fromisoformat(value)
    except ValueError:
        parsed_datetime = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed_datetime.tzinfo is None:
            parsed_datetime = parsed_datetime.replace(tzinfo=datetime.timezone.utc)
        return parsed_datetime.astimezone(datetime.timezone.utc)
    return datetime.datetime.combine(
        parsed_date, datetime.time(), datetime.timezone.utc
    )


def iter_online_event_merger_rows(
    symbol: str,
    start_date: str,
    end_date: str,
    *,
    batch_size: int = 5000,
    on_summary: Callable[[dict], None] | None = None,
) -> Iterator[dict[str, int | float | str | None]]:
    """Merge online CryptoHFT L2 and Binance aggTrades as canonical 128-field rows.

    Date-only or ISO-8601 UTC bounds are accepted; the end is exclusive.
    Only one hourly L2 spool and one daily compressed aggTrades spool are
    retained at a time; rows are yielded in bounded batches.
    """
    start_dt = _utc_bound(start_date)
    end_dt = _utc_bound(end_date)
    if end_dt <= start_dt:
        raise ValueError("end_date must be later than start_date")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)
    start_day = start_dt.date()
    last_day = datetime.datetime.fromtimestamp(
        (end_ms - 1) / 1000, tz=datetime.timezone.utc
    ).date()
    aggtrades_bytes = 0
    aggtrades_count = 0
    event_count = 0
    l2_stream = CryptoHFTBarStream(
        symbol,
        start_date=start_day.isoformat(),
        end_date=end_dt.date().isoformat(),
        bar_seconds=0.0,
        batch_size=batch_size,
        source="cryptohftdata",
        skip_crossed_book_updates=True,
    )
    l2_stream.set_range(start_ms, end_ms)

    def l2_events():
        last_timestamp_ms = -1
        last_order: tuple[int, int] | None = None
        for bar in l2_stream:
            if bar.event_merger_row is None:
                raise RuntimeError("CryptoHFTData L2 event did not produce a canonical row")
            row = bar.event_merger_row
            timestamp_ms = int(row["timestamp"]) // 1_000_000
            if timestamp_ms < last_timestamp_ms:
                timestamp_ms = last_timestamp_ms
                row = dict(row)
                row["timestamp"] = timestamp_ms * 1_000_000
                row["lob__event_time"] = timestamp_ms
            update_id = int(row["lob__final_update_id"] or 0)
            current_order = (timestamp_ms, update_id)
            if last_order is not None and current_order < last_order:
                raise ValueError(
                    "CryptoHFTData L2 events are not ordered by timestamp and update ID"
                )
            yield (timestamp_ms, 0, update_id, row)
            last_timestamp_ms = timestamp_ms
            last_order = current_order
        missing_hours = l2_stream.download_summary()["missing_hours"]
        if missing_hours:
            sample = ", ".join(missing_hours[:5])
            raise FileNotFoundError(
                f"CryptoHFTData has {len(missing_hours)} missing L2 hour(s); "
                f"first missing: {sample}"
            )

    def trade_events():
        nonlocal aggtrades_count
        current_day = start_day
        previous_timestamp = -1
        while current_day <= last_day:
            def record_archive_bytes(size: int) -> None:
                nonlocal aggtrades_bytes
                aggtrades_bytes += size

            for trade in iter_binance_agg_trades(
                symbol, current_day, on_archive_downloaded=record_archive_bytes
            ):
                if trade.timestamp_ms < previous_timestamp:
                    raise ValueError("Binance aggTrades timestamps regress between daily archives")
                previous_timestamp = trade.timestamp_ms
                if start_ms <= trade.timestamp_ms < end_ms:
                    aggtrades_count += 1
                    yield (
                        trade.timestamp_ms,
                        1,
                        trade.agg_trade_id,
                        trade,
                    )
            current_day += datetime.timedelta(days=1)

    try:
        merged = heapq.merge(
            l2_events(),
            trade_events(),
            key=lambda item: (item[0], item[1], item[2]),
        )
        for event_sequence, (timestamp_ms, rank, _, payload) in enumerate(merged):
            if rank == 0:
                row = dict(payload)
                row["event_sequence"] = event_sequence
            else:
                row = _trade_event_merger_row(payload, event_sequence)
            row_timestamp = row.get("timestamp")
            if row_timestamp != timestamp_ms * 1_000_000:
                raise RuntimeError("event-merger timestamp does not match source event time")
            yield row
            event_count += 1
        if on_summary is not None:
            on_summary({
                "symbol": symbol.upper(),
                "event_count": event_count,
                "aggtrades_count": aggtrades_count,
                "aggtrades_downloaded_bytes": aggtrades_bytes,
                "cryptohftdata": l2_stream.download_summary(),
            })
    finally:
        l2_stream.close()


def _event_merger_columns() -> list[str]:
    """Canonical event_merger schema, kept in the Rust row.rs order."""
    columns = [
        "timestamp", "event_type", "event_sequence", "lob__event_time",
        "lob__final_update_id", "book_state__best_bid_price",
        "book_state__best_bid_qty", "book_state__best_ask_price",
        "book_state__best_ask_qty",
    ]
    for level in range(2, 21):
        columns.extend((
            f"book_state__bid_price_{level}", f"book_state__bid_qty_{level}",
            f"book_state__ask_price_{level}", f"book_state__ask_qty_{level}",
        ))
    columns.extend((
        "agg__agg_trade_id", "agg__price", "agg__quantity", "agg__qty",
        "agg__first_trade_id", "agg__last_trade_id", "agg__transact_time",
        "agg__is_buyer_maker", "depth__timestamp", "depth__percentage",
        "depth__depth", "depth__notional",
    ))
    bands = ("-5", "-4", "-3", "-2", "-1", "1", "2", "3", "4", "5")
    columns.extend(f"depth_state__{band}" for band in bands)
    columns.extend(f"depth_state__notional_{band}" for band in bands)
    columns.extend((
        "source_agg__agg_trade_id", "source_agg__price", "source_agg__quantity",
        "source_agg__first_trade_id", "source_agg__last_trade_id",
        "source_agg__transact_time", "source_agg__is_buyer_maker",
        "source_depth__timestamp", "source_depth__percentage",
        "source_depth__depth", "source_depth__notional",
    ))
    if len(columns) != 128:
        raise RuntimeError(f"event_merger schema drift: expected 128 columns, got {len(columns)}")
    return columns


def _full_event_merger_lob_row(
    timestamp_ms: int,
    sequence: int,
    bids: list[tuple[float, float]],
    asks: list[tuple[float, float]],
) -> dict[str, int | float | str | None]:
    """Build a complete canonical row, retaining every available book level."""
    row: dict[str, int | float | str | None] = dict.fromkeys(_event_merger_columns())
    row.update({
        "timestamp": timestamp_ms * 1_000_000,
        "event_type": "LOB",
        "event_sequence": sequence,
        "lob__event_time": timestamp_ms,
        # Use the source's final update ID as the canonical LOB sequence.
        "lob__final_update_id": sequence,
    })
    for side_name, levels in (("bid", bids[:20]), ("ask", asks[:20])):
        if levels:
            best = levels[0]
            row[f"book_state__best_{side_name}_price"] = best[0]
            row[f"book_state__best_{side_name}_qty"] = best[1]
        for level, (price, quantity) in enumerate(levels[1:], start=2):
            row[f"book_state__{side_name}_price_{level}"] = price
            row[f"book_state__{side_name}_qty_{level}"] = quantity
    return row


def _cryptohft_l2_rows_to_bars(
    source_rows: Iterable[tuple[int, int, str, float, float]],
    context: str,
) -> list[MarketBar]:
    """Convert raw CHD (time, side, price, quantity) rows into full LOB rows."""
    return list(_iter_cryptohft_l2_rows_to_bars(source_rows, context))


def _iter_cryptohft_l2_rows_to_bars(
    source_rows: Iterable[tuple[int, int, str, float, float]],
    context: str,
    start_ms: int = 0,
    end_ms: int = 2**63 - 1,
    *,
    skip_crossed: bool = False,
    on_crossed: Callable[[int, int, float, float], None] | None = None,
):
    """Apply update-ID-ordered CHD changes and emit full-depth LOB rows."""
    timestamp_ms: int | None = None
    sequence = 0
    book: dict[str, dict[float, float]] = {"bid": {}, "ask": {}}

    def finish_book(
        event_ms: int, levels: dict[str, dict[float, float]]
    ) -> MarketBar | None:
        bids = sorted(levels["bid"].items(), key=lambda level: level[0], reverse=True)
        asks = sorted(levels["ask"].items(), key=lambda level: level[0])
        if len(bids) < 20 or len(asks) < 20:
            raise RuntimeError(
                f"{context} event_time={event_ms} cannot form a full-depth "
                f"event_merger LOB row: got {len(bids)} bid levels and "
                f"{len(asks)} ask levels; need 20 each"
            )
        if bids[0][0] >= asks[0][0]:
            if skip_crossed:
                if on_crossed is not None:
                    on_crossed(event_ms, sequence, bids[0][0], asks[0][0])
                return None
            raise RuntimeError(
                f"{context} event_time={event_ms} update_id={sequence} has a "
                f"crossed or locked order book (best_bid={bids[0][0]}, "
                f"best_ask={asks[0][0]})"
            )
        canonical = _full_event_merger_lob_row(event_ms, sequence, bids, asks)
        return MarketBar(
            event_ms,
            (bids[0][0] + asks[0][0]) * 0.5,
            bids[0][0],
            asks[0][0],
            event_merger_row=canonical,
        )

    for event_ms, update_id, side, price, quantity in source_rows:
        if side not in ("bid", "ask"):
            raise RuntimeError(f"{context}: unexpected CryptoHFTData side {side!r}")
        if timestamp_ms is not None and event_ms < timestamp_ms:
            # Update IDs define source order; delayed updates can regress in event time.
            event_ms = timestamp_ms
        if timestamp_ms is not None and event_ms != timestamp_ms:
            if start_ms <= timestamp_ms < end_ms:
                completed = finish_book(timestamp_ms, book)
                if completed is not None:
                    yield completed
        if timestamp_ms is None or event_ms != timestamp_ms:
            timestamp_ms = event_ms
        sequence = update_id
        if quantity < 0.0:
            raise RuntimeError(f"{context}: negative quantity at event_time={event_ms}")
        if quantity == 0.0:
            book[side].pop(float(price), None)
        else:
            book[side][float(price)] = float(quantity)
    if timestamp_ms is not None and start_ms <= timestamp_ms < end_ms:
        completed = finish_book(timestamp_ms, book)
        if completed is not None:
            yield completed


# ---------------------------------------------------------------------------
# CryptoHFTBarStream — strict online CryptoHFTData bar stream in fixed batches
# ---------------------------------------------------------------------------


class CryptoHFTBarStream:
    """Stream market bars from CryptoHFTData L2 orderbook Parquet in batches.

    Downloads hourly CHD Parquet files from the CryptoHFTData REST API,
    decompresses one hourly file into a temporary disk-backed spool, reads Arrow record batches,
    applies update-ID-ordered price changes to a persistent order book, and
    yields full-depth canonical 128-field LOB rows with a derived BBO view.
    A small number of delayed updates have regressing event times; those are
    kept in source update-ID order and clamped to the last emitted timestamp.

    Each call to :meth:`load_more` appends up to ``batch_size`` bars (default
    5000) to the active buffer.  When the consumer exhausts those bars mid-chunk,
    ``__next__`` transparently triggers ``load_more()`` to fetch the next
    ``batch_size`` bars — implementing the "interrupt + lazy load" pattern
    independent of the consumer's ``chunk_size``.

    Raises loudly (no silent fallback) when:
      * the CHD API returns 404 or an HTTP/network error for a requested hour
      * ``zstandard``, ``pyarrow``, or ``requests`` is unavailable
      * the Parquet schema is missing required L2 columns
      * a crossed/locked book is encountered, unless explicit skip-and-count
        handling is enabled for transient invalid snapshots
    """

    def __init__(
        self,
        symbol: str,
        start_date: str = "2025-07-01",
        end_date: str = "2025-07-02",
        bar_seconds: float = 0.0,
        batch_size: int = 5000,
        api_key: Optional[str] = None,
        source: str = "cryptohftdata",
        on_batch_loaded: Optional[Callable[[int, int, int], None]] = None,
        skip_crossed_book_updates: bool = False,
    ):
        src = source.lower()
        if src not in ("cryptohftdata", "cryptol2"):
            raise ValueError(
                f"CryptoHFTBarStream strictly requires source='cryptohftdata' "
                f"(got {source!r}). No ccxt, Binance, or synthetic fallback."
            )
        try:
            import zstandard as _zstd  # type: ignore  # noqa: F401
        except Exception as exc:
            raise RuntimeError(
                "zstandard is required for CryptoHFTData; pip install zstandard"
            ) from exc

        self.symbol = symbol.upper()
        self.start_date = start_date
        self.end_date = end_date
        self.bar_seconds = float(bar_seconds)
        self.batch_size = max(1, int(batch_size))
        load_project_env(Path(__file__).resolve().parents[5])
        configured_api_key = api_key or os.getenv("CRYPTOHFTDATA_API_KEY")
        self.api_key = (
            None
            if configured_api_key and configured_api_key.strip().casefold() == "<required>"
            else configured_api_key
        )
        self.source = "cryptohftdata"
        self.on_batch_loaded = on_batch_loaded
        self.skip_crossed_book_updates = bool(skip_crossed_book_updates)

        self._buffer: list[MarketBar] = []
        self._pending: list[MarketBar] = []
        self._hour_iter = None
        self._idx = 0
        self._since_ms: Optional[int] = None
        self._end_ms: Optional[int] = None
        self._current_day: Optional[str] = None
        self._current_hour: Optional[int] = None
        self._eof = False
        self._hours_exhausted = False
        self._downloaded_urls: list[str] = []
        self._missing_hours: list[str] = []
        self._downloaded_bytes = 0
        self._decompressed_bytes = 0
        self._batches_loaded = 0
        self._batch_sizes: list[int] = []
        self._total_bars_loaded = 0
        self._peak_buffer_bars = 0
        self._skipped_crossed_states = 0
        self._crossed_examples: list[dict[str, int | float]] = []

    # ------------------------------------------------------------------ setup

    def set_range(self, start_ms: int, end_ms: int) -> None:
        """Set the [start_ms, end_ms) window and reset the stream."""
        self._since_ms = start_ms
        self._end_ms = end_ms
        self._buffer = []
        self._pending = []
        self._hour_iter = None
        self._idx = 0
        self._current_day = None
        self._current_hour = None
        self._eof = False
        self._hours_exhausted = False
        self._batches_loaded = 0
        self._batch_sizes = []
        self._total_bars_loaded = 0
        self._peak_buffer_bars = 0

    # ------------------------------------------------------------------ CHD download

    def _chd_url(self, day: str, hour: int) -> str:
        file_path = f"binance_futures/{day}/{hour:02d}/{self.symbol}_orderbook.parquet"
        return f"{CHD_BASE}/download?file={file_path}"

    def _download_hour(self, day: str, hour: int):
        """Download one hourly CHD Parquet file to a temporary spool and stream L2 rows.

        Raises RuntimeError on any download/parse failure — never falls back
        to synthetic or offline data.
        """
        import requests
        import pyarrow.parquet as pq
        import zstandard as zstd  # type: ignore

        url = self._chd_url(day, hour)
        params: dict[str, str] = {
            "file": f"binance_futures/{day}/{hour:02d}/{self.symbol}_orderbook.parquet",
        }
        # The API authenticates with the `api-key` request header; the same key
        # sent as `?api_key=` is rejected with HTTP 401.
        headers = {"User-Agent": "OFMR-v2/1.0"}
        if self.api_key:
            headers["api-key"] = self.api_key

        compressed_file = tempfile.TemporaryFile(mode="w+b")
        parquet_payload = tempfile.TemporaryFile(mode="w+b")
        try:
            compressed_bytes = 0
            for attempt in range(4):
                response = None
                compressed_file.seek(0)
                compressed_file.truncate(0)
                compressed_bytes = 0
                try:
                    response = requests.get(
                        f"{CHD_BASE}/download",
                        params=params,
                        headers=headers,
                        timeout=180,
                        stream=True,
                    )
                    if response.status_code == 404:
                        self._missing_hours.append(f"{day}T{hour:02d}:00Z")
                        compressed_file.close()
                        parquet_payload.close()
                        return []
                    if response.status_code == 429 or response.status_code >= 500:
                        if attempt == 3:
                            raise RuntimeError(
                                f"CryptoHFTData returned HTTP {response.status_code} "
                                f"for {self.symbol} {day} hour {hour:02d} after 4 attempts."
                            )
                        retry_after = response.headers.get("Retry-After")
                        try:
                            wait = float(retry_after) if retry_after else 2.0 ** attempt
                        except ValueError:
                            wait = 2.0 ** attempt
                        time.sleep(min(30.0, wait))
                        continue

                    response.raise_for_status()
                    expected_size = response.headers.get("Content-Length")
                    for block in response.iter_content(chunk_size=1024 * 1024):
                        if block:
                            compressed_file.write(block)
                            compressed_bytes += len(block)
                    if expected_size is not None and compressed_bytes != int(expected_size):
                        raise requests.ConnectionError(
                            f"incomplete CryptoHFTData download: received {compressed_bytes} "
                            f"of {expected_size} bytes for {self.symbol} {day} hour {hour:02d}"
                        )
                    break
                except requests.HTTPError:
                    raise
                except requests.RequestException as exc:
                    if attempt == 3:
                        raise RuntimeError(
                            f"CryptoHFTData download failed after 4 attempts for "
                            f"{self.symbol} {day} hour {hour:02d}: {exc}"
                        ) from exc
                    time.sleep(min(30.0, 2.0 ** attempt))
                finally:
                    if response is not None:
                        response.close()
            if compressed_bytes == 0:
                raise ValueError(
                    f"CryptoHFTData returned an empty Parquet archive for "
                    f"{self.symbol} {day} hour {hour:02d}"
                )

            compressed_file.seek(0)
            decompressed_bytes = 0
            with zstd.ZstdDecompressor().stream_reader(compressed_file) as reader:
                while True:
                    block = reader.read(1024 * 1024)
                    if not block:
                        break
                    parquet_payload.write(block)
                    decompressed_bytes += len(block)
            parquet_payload.seek(0)
        except BaseException:
            compressed_file.close()
            parquet_payload.close()
            raise

        self._downloaded_urls.append(url)
        self._downloaded_bytes += compressed_bytes
        self._decompressed_bytes += decompressed_bytes
        compressed_file.close()

        try:
            parquet_file = pq.ParquetFile(parquet_payload)
        except Exception:
            parquet_payload.close()
            raise
        required = {
            "event_time",
            "final_update_id",
            "side",
            "price",
            "quantity",
        }
        missing = required - set(parquet_file.schema.names)
        if missing:
            parquet_file.close()
            parquet_payload.close()
            raise RuntimeError(
                f"CryptoHFTData Parquet for {self.symbol} {day} hour {hour:02d} "
                f"missing columns: {sorted(missing)}. Columns present: {parquet_file.schema.names}"
            )

        start_ms = self._since_ms or 0
        end_ms = self._end_ms or 2**63 - 1

        def source_rows():
            previous_update_id = None
            for batch in parquet_file.iter_batches(
                batch_size=max(1024, self.batch_size),
                columns=[
                    "event_time",
                    "final_update_id",
                    "side",
                    "price",
                    "quantity",
                ],
            ):
                columns = [batch.column(index).to_pylist() for index in range(5)]
                for values in zip(*columns):
                    event_time, update_id, side, price, quantity = values
                    event_time = int(event_time)
                    if update_id is None:
                        raise RuntimeError(
                            f"CryptoHFTData Parquet has no final_update_id: {day} hour {hour:02d}"
                        )
                    update_id = int(update_id)
                    if previous_update_id is not None and update_id < previous_update_id:
                        raise RuntimeError(
                            f"CryptoHFTData Parquet is not update-ID ordered: {day} hour {hour:02d}"
                        )
                    previous_update_id = update_id
                    numeric_quantity = float(quantity)
                    yield event_time, update_id, str(side), float(price), numeric_quantity

        raw_bars = _iter_cryptohft_l2_rows_to_bars(
            source_rows(),
            f"CryptoHFTData {self.symbol} {day} {hour:02d}:00Z",
            start_ms=start_ms,
            end_ms=end_ms,
            skip_crossed=self.skip_crossed_book_updates,
            on_crossed=self._record_crossed_state,
        )

        def cleanup_bars():
            try:
                yield from raw_bars
            finally:
                parquet_file.close()
                parquet_payload.close()

        bars = cleanup_bars()
        if self.bar_seconds > 0.0:
            # The legacy bar view is still available to research strategies,
            # but each source row is first decoded and validated at the full
            # event_merger width above.
            bucket_ms = max(1, int(self.bar_seconds * 1000.0))
            def aggregate():
                last_bucket = None
                latest = None
                try:
                    for row in bars:
                        bucket = (row.timestamp_ms // bucket_ms) * bucket_ms
                        if last_bucket is not None and bucket != last_bucket:
                            yield latest
                        last_bucket, latest = bucket, row
                    if latest is not None:
                        yield latest
                finally:
                    close = getattr(bars, "close", None)
                    if close is not None:
                        close()
            return aggregate()
        return bars

    def _init_cursor(self) -> None:
        assert self._since_ms is not None
        since_dt = datetime.datetime.fromtimestamp(
            self._since_ms / 1000.0, tz=datetime.timezone.utc
        )
        if since_dt.date() < CHD_MIN_DATE:
            raise RuntimeError(
                f"Requested start {since_dt.date()} precedes CryptoHFTData minimum "
                f"date {CHD_MIN_DATE}. No synthetic fallback."
            )
        self._current_day = since_dt.strftime("%Y-%m-%d")
        self._current_hour = since_dt.hour

    def _pull_next_hour(self) -> bool:
        """Append one bar from the current hour, downloading hours on demand.

        Returns False when ``end_ms`` is reached.
        """
        assert self._end_ms is not None
        if self._hours_exhausted:
            return False
        if self._current_day is None or self._current_hour is None:
            self._init_cursor()

        while True:
            if self._hour_iter is not None:
                try:
                    self._pending.append(next(self._hour_iter))
                    return True
                except StopIteration:
                    self._hour_iter = None
            assert self._current_day is not None and self._current_hour is not None
            cur_dt = datetime.datetime.fromisoformat(
                f"{self._current_day}T{self._current_hour:02d}:00:00+00:00"
            )
            cur_ms = int(cur_dt.timestamp() * 1000)
            if cur_ms >= self._end_ms:
                self._hours_exhausted = True
                return False

            bars = self._download_hour(self._current_day, self._current_hour)

            self._current_hour += 1
            if self._current_hour >= 24:
                self._current_hour = 0
                next_day = datetime.datetime.fromisoformat(
                    f"{self._current_day}T00:00:00+00:00"
                ) + datetime.timedelta(days=1)
                self._current_day = next_day.strftime("%Y-%m-%d")

            self._hour_iter = iter(bars)

    # ------------------------------------------------------------------ loading

    def load_more(self) -> int:
        """Load the next batch of up to ``batch_size`` bars into the buffer.

        Returns the number of bars added to ``self._buffer``.
        """
        if self._eof or self._since_ms is None or self._end_ms is None:
            return 0

        while len(self._pending) < self.batch_size and not self._hours_exhausted:
            if not self._pull_next_hour():
                break

        if not self._pending:
            self._eof = True
            return 0

        take = min(self.batch_size, len(self._pending))
        batch = self._pending[:take]
        del self._pending[:take]

        self._buffer.extend(batch)
        self._total_bars_loaded += take
        self._peak_buffer_bars = max(self._peak_buffer_bars, len(self._buffer))
        self._batches_loaded += 1
        self._batch_sizes.append(take)
        if self.on_batch_loaded is not None:
            self.on_batch_loaded(self._batches_loaded, take, self.total_loaded())
        return take

    # ------------------------------------------------------------------ iteration

    def __iter__(self) -> CryptoHFTBarStream:
        return self

    def close(self) -> None:
        """Release the active hourly Parquet reader if playback stops early."""
        close = getattr(self._hour_iter, "close", None)
        if close is not None:
            close()
        self._hour_iter = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __next__(self) -> MarketBar:
        if self._idx >= len(self._buffer):
            # Release the consumed batch before requesting another. Keeping all
            # prior batches here made long-range playback grow linearly with
            # the history despite the network loader being hourly.
            self._buffer.clear()
            self._idx = 0
            loaded = self.load_more()
            if loaded == 0:
                self._eof = True
                raise StopIteration
        bar = self._buffer[self._idx]
        self._idx += 1
        return bar

    def available(self) -> int:
        """Number of bars currently buffered and unread."""
        return max(0, len(self._buffer) - self._idx)

    def total_loaded(self) -> int:
        """Cumulative bars appended to batches during this date range."""
        return self._total_bars_loaded

    def download_summary(self) -> dict:
        """Return diagnostics about files and batches loaded from CryptoHFTData."""
        return {
            "symbol": self.symbol,
            "source": "cryptohftdata",
            "urls": list(self._downloaded_urls),
            "bytes_downloaded": self._downloaded_bytes,
            "decompressed_bytes": self._decompressed_bytes,
            "files_downloaded": len(self._downloaded_urls),
            "missing_hours": list(self._missing_hours),
            "missing_hours_count": len(self._missing_hours),
            "batches_loaded": self._batches_loaded,
            "batch_sizes": list(self._batch_sizes),
            "bars_loaded": self._total_bars_loaded,
            "peak_buffer_bars": self._peak_buffer_bars,
            "buffer_limit_bars": self.batch_size,
            "skipped_crossed_states": self._skipped_crossed_states,
            "crossed_examples": list(self._crossed_examples),
        }

    def _record_crossed_state(
        self, timestamp_ms: int, update_id: int, bid: float, ask: float
    ) -> None:
        self._skipped_crossed_states += 1
        if len(self._crossed_examples) < 5:
            self._crossed_examples.append({
                "timestamp_ms": timestamp_ms,
                "update_id": update_id,
                "best_bid": bid,
                "best_ask": ask,
            })


OnlineBarStream = CryptoHFTBarStream


# ---------------------------------------------------------------------------
# Multi-asset stream builder
# ---------------------------------------------------------------------------


def build_streams_from_config(
    config: dict,
    batch_size: int = 5000,
    bar_seconds: float = 0.0,
) -> dict[str, CryptoHFTBarStream]:
    """Build a primed :class:`CryptoHFTBarStream` for each asset in ``config["assets"]``."""
    load_project_env(Path(__file__).resolve().parents[5])
    api_key = os.getenv("CRYPTOHFTDATA_API_KEY")
    streams: dict[str, CryptoHFTBarStream] = {}
    for entry in config.get("assets", []):
        symbol = entry["symbol"].upper()
        start_date = entry["start_date"]
        end_date = entry["end_date"]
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
            api_key=api_key,
        )
        stream.set_range(start_ms, end_ms)
        stream.load_more()
        streams[symbol] = stream
    return streams


# ---------------------------------------------------------------------------
# Legacy month-chunk loader (kept for CPCV / unit tests)
# ---------------------------------------------------------------------------


class OnlineMonthChunk:
    """Represents one month of data for CPCV / legacy playback callers."""

    def __init__(self, year: int, month: int, symbol: str):
        self.year = year
        self.month = month
        self.symbol = symbol.upper()
        self.loaded = False
        self.timestamps = None
        self.prices = None
        self.bids = None
        self.asks = None
        self.positions = None
        self.risk_fractions = None

    @property
    def label(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"

    def load_online(self, source: str = "synthetic", bar_seconds: float = 1.0) -> None:
        self.source = source
        src = source.lower()
        if src == "synthetic":
            self._load_synthetic(bar_seconds)
        elif src in ("cryptol2", "cryptol1"):
            raise NotImplementedError(
                f"remote CryptoL2/CryptoL1 streaming is not implemented in OnlineMonthChunk; "
                f"use CryptoHFTBarStream for live CryptoHFTData ({src})."
            )
        else:
            raise ValueError(f"Unknown playback source '{source}'.")

    def _load_synthetic(self, bar_seconds: float) -> None:
        import numpy as np

        _, num_days = calendar.monthrange(self.year, self.month)
        start_dt = datetime.datetime(
            self.year, self.month, 1, 0, 0, 0, tzinfo=datetime.timezone.utc
        )
        start_ms = int(start_dt.timestamp() * 1000)
        end_ms = start_ms + num_days * 86_400 * 1000
        bars_per_day = int(86_400 / max(bar_seconds, 1.0))
        n_bars = min(bars_per_day * num_days, 50_000)
        t = np.linspace(start_ms, end_ms, n_bars, dtype=np.int64)
        symbol_seed = sum(
            (index + 1) * byte for index, byte in enumerate(self.symbol.encode("utf-8"))
        )
        seed = ((self.year * 100 + self.month) ^ symbol_seed) & 0x7FFFFFFF
        rng = np.random.default_rng(seed)
        base_price = (
            60_000.0 if "BTC" in self.symbol else (3_000.0 if "ETH" in self.symbol else 100.0)
        )
        daily_vol = 0.035
        step_vol = daily_vol / np.sqrt(bars_per_day)
        drift = 0.0001 / bars_per_day
        returns = rng.normal(drift, step_vol, size=n_bars)
        price_series = base_price * np.exp(np.cumsum(returns))
        half_spread = price_series * 0.0001
        self.timestamps = t
        self.prices = price_series
        self.bids = price_series - half_spread
        self.asks = price_series + half_spread
        self.positions = np.zeros(n_bars, dtype=np.float64)
        self.risk_fractions = np.full(n_bars, 0.002, dtype=np.float64)
        self.loaded = True

    def unload(self) -> None:
        self.timestamps = None
        self.prices = None
        self.bids = None
        self.asks = None
        self.positions = None
        self.risk_fractions = None
        self.loaded = False
        gc.collect()


class LazyOnlineDataLoader:
    """Manages month-by-month loading across a date range for CPCV."""

    def __init__(
        self,
        symbol: str = "BTCUSDT",
        start_date: str = "2024-01-01",
        end_date: str = "2026-01-01",
        bar_seconds: float = 1.0,
        source: str = "cryptohftdata",
    ):
        self.symbol = symbol.upper()
        self.start_date = datetime.datetime.fromisoformat(start_date).replace(
            tzinfo=datetime.timezone.utc
        )
        self.end_date = datetime.datetime.fromisoformat(end_date).replace(
            tzinfo=datetime.timezone.utc
        )
        self.bar_seconds = bar_seconds
        self.source = source
        if self.end_date <= self.start_date:
            raise ValueError("end_date must be later than start_date")
        self.month_schedule = self._build_month_schedule()

    def _build_month_schedule(self) -> list[tuple[int, int]]:
        cur = datetime.datetime(
            self.start_date.year, self.start_date.month, 1, tzinfo=datetime.timezone.utc
        )
        schedule = []
        while cur < self.end_date:
            schedule.append((cur.year, cur.month))
            if cur.month == 12:
                cur = datetime.datetime(cur.year + 1, 1, 1, tzinfo=datetime.timezone.utc)
            else:
                cur = datetime.datetime(cur.year, cur.month + 1, 1, tzinfo=datetime.timezone.utc)
        return schedule

    def stream_bars(self) -> Generator[MarketBar, None, None]:
        active_chunk: OnlineMonthChunk | None = None
        next_chunk: OnlineMonthChunk | None = None
        start_ms = int(self.start_date.timestamp() * 1000)
        end_ms = int(self.end_date.timestamp() * 1000)

        for idx, (year, month) in enumerate(self.month_schedule):
            if active_chunk is None:
                active_chunk = OnlineMonthChunk(year, month, self.symbol)
                active_chunk.load_online(source=self.source, bar_seconds=self.bar_seconds)

            has_next = idx + 1 < len(self.month_schedule)
            next_ym = self.month_schedule[idx + 1] if has_next else None
            assert active_chunk.timestamps is not None
            total_bars = len(active_chunk.timestamps)
            prefetch_threshold = int(total_bars * 0.90)

            for bar_idx in range(total_bars):
                if has_next and next_chunk is None and bar_idx >= prefetch_threshold:
                    assert next_ym is not None
                    next_chunk = OnlineMonthChunk(next_ym[0], next_ym[1], self.symbol)
                    next_chunk.load_online(source=self.source, bar_seconds=self.bar_seconds)

                timestamp_ms = int(active_chunk.timestamps[bar_idx])
                if timestamp_ms < start_ms or timestamp_ms >= end_ms:
                    continue

                yield MarketBar(
                    timestamp_ms=timestamp_ms,
                    price=float(active_chunk.prices[bar_idx]),
                    bid=float(active_chunk.bids[bar_idx]),
                    ask=float(active_chunk.asks[bar_idx]),
                    position=(
                        float(active_chunk.positions[bar_idx])
                        if active_chunk.positions is not None
                        else None
                    ),
                    risk_fraction=(
                        float(active_chunk.risk_fractions[bar_idx])
                        if active_chunk.risk_fractions is not None
                        else None
                    ),
                )

            active_chunk.unload()
            active_chunk = next_chunk
            next_chunk = None

    def get_chunk_arrays(self, year: int, month: int):
        chunk = OnlineMonthChunk(year, month, self.symbol)
        chunk.load_online(source=self.source, bar_seconds=self.bar_seconds)
        t, p, b, a = chunk.timestamps, chunk.prices, chunk.bids, chunk.asks
        assert t is not None and p is not None and b is not None and a is not None
        chunk.unload()
        return t, p, b, a
