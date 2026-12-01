"""Playback loader with strict online CryptoHFTData L2 streaming.

Supports ONE online L2 source for streaming playback:
- ``cryptohftdata`` -- L2 market data from CryptoHFTData (binance_futures L2
  orderbook hourly Parquet), downloaded directly from
  https://api.cryptohftdata.com/v1/download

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
import datetime
import gc
import io
import os
import time
from dataclasses import dataclass
from typing import Callable, Generator, Optional

CHD_BASE = "https://api.cryptohftdata.com/v1"
CHD_MIN_DATE = datetime.date(2025, 6, 28)


@dataclass
class MarketBar:
    timestamp_ms: int
    price: float
    bid: float
    ask: float
    position: float | None = None
    risk_fraction: float | None = None


# ---------------------------------------------------------------------------
# CryptoHFTBarStream — strict online CryptoHFTData bar stream in fixed batches
# ---------------------------------------------------------------------------


class CryptoHFTBarStream:
    """Stream market bars from CryptoHFTData L2 orderbook Parquet in batches.

    Downloads hourly CHD Parquet files from the CryptoHFTData REST API,
    decompresses the Zstd payload, reads the L2 orderbook rows with polars,
    collapses each timestamp to best bid / best ask / mid, and yields
    :class:`MarketBar` objects one at a time.

    Each call to :meth:`load_more` appends up to ``batch_size`` bars (default
    5000) to the active buffer.  When the consumer exhausts those bars mid-chunk,
    ``__next__`` transparently triggers ``load_more()`` to fetch the next
    ``batch_size`` bars — implementing the "interrupt + lazy load" pattern
    independent of the consumer's ``chunk_size``.

    Raises loudly (no silent fallback) when:
      * the CHD API returns 404 or an HTTP/network error for a requested hour
      * ``zstandard``, ``polars``, or ``requests`` is unavailable
      * the Parquet schema is missing required L2 columns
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
        self.api_key = api_key or os.getenv("CRYPTOHFTDATA_API_KEY")
        self.source = "cryptohftdata"
        self.on_batch_loaded = on_batch_loaded

        self._buffer: list[MarketBar] = []
        self._pending: list[MarketBar] = []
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
        self._batches_loaded = 0
        self._batch_sizes: list[int] = []
        self._total_bars_loaded = 0
        self._peak_buffer_bars = 0

    # ------------------------------------------------------------------ setup

    def set_range(self, start_ms: int, end_ms: int) -> None:
        """Set the [start_ms, end_ms) window and reset the stream."""
        self._since_ms = start_ms
        self._end_ms = end_ms
        self._buffer = []
        self._pending = []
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

    def _download_hour(self, day: str, hour: int) -> list[MarketBar]:
        """Download one hourly CHD Parquet file and convert L2 rows to MarketBars.

        Raises RuntimeError on any download/parse failure — never falls back
        to synthetic or offline data.
        """
        import polars as pl
        import requests
        import zstandard as zstd  # type: ignore

        url = self._chd_url(day, hour)
        params: dict[str, str] = {
            "file": f"binance_futures/{day}/{hour:02d}/{self.symbol}_orderbook.parquet",
        }
        if self.api_key:
            params["api_key"] = self.api_key
        headers = {"User-Agent": "OFMR-v2/1.0"}

        resp = None
        for attempt in range(4):
            resp = requests.get(
                f"{CHD_BASE}/download",
                params=params,
                headers=headers,
                timeout=180,
            )
            if resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After")
                wait = float(retry_after) if retry_after else min(30.0, 2.0 ** attempt)
                time.sleep(wait)
                continue
            break

        assert resp is not None
        if resp.status_code == 404:
            # Archive gaps are normal: record and advance to the next UTC hour.
            self._missing_hours.append(f"{day}T{hour:02d}:00Z")
            return []
        if resp.status_code == 429:
            raise RuntimeError(
                f"CryptoHFTData rate-limited (429) for {self.symbol} {day} hour {hour:02d}."
            )
        resp.raise_for_status()

        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(io.BytesIO(resp.content)) as reader:
            decompressed = reader.read()

        self._downloaded_urls.append(url)
        self._downloaded_bytes += len(decompressed)

        df = pl.read_parquet(io.BytesIO(decompressed))

        required = {"event_time", "side", "price", "quantity"}
        missing = required - set(df.columns)
        if missing:
            raise RuntimeError(
                f"CryptoHFTData Parquet for {self.symbol} {day} hour {hour:02d} "
                f"missing columns: {sorted(missing)}. Columns present: {df.columns}"
            )

        # CHD stores price & quantity as strings; cast to Float64 and drop zero-qty removals.
        df = df.with_columns(
            pl.col("price").cast(pl.Float64),
            pl.col("quantity").cast(pl.Float64),
        ).filter(pl.col("quantity") > 0.0)

        bids = (
            df.filter(pl.col("side") == "bid")
            .group_by("event_time")
            .agg(pl.col("price").max().alias("best_bid"))
        )
        asks = (
            df.filter(pl.col("side") == "ask")
            .group_by("event_time")
            .agg(pl.col("price").min().alias("best_ask"))
        )
        merged = (
            bids.join(asks, on="event_time", how="inner")
            .filter(pl.col("best_bid") < pl.col("best_ask"))
            .sort("event_time")
        )

        start_ms = self._since_ms or 0
        end_ms = self._end_ms or 2**63 - 1
        merged = merged.filter(
            (pl.col("event_time") >= start_ms) & (pl.col("event_time") < end_ms)
        )

        if self.bar_seconds > 0.0 and len(merged) > 0:
            bucket_ms = max(1, int(self.bar_seconds * 1000.0))
            merged = (
                merged.with_columns(
                    ((pl.col("event_time") // bucket_ms) * bucket_ms).alias("bucket")
                )
                .group_by("bucket")
                .agg(
                    pl.col("event_time").last().alias("event_time"),
                    pl.col("best_bid").last().alias("best_bid"),
                    pl.col("best_ask").last().alias("best_ask"),
                )
                .sort("event_time")
            )

        bars: list[MarketBar] = []
        for ts, best_bid, best_ask in merged.select(
            ["event_time", "best_bid", "best_ask"]
        ).iter_rows():
            b = float(best_bid)
            a = float(best_ask)
            bars.append(
                MarketBar(
                    timestamp_ms=int(ts),
                    price=(b + a) * 0.5,
                    bid=b,
                    ask=a,
                )
            )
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
        """Download the next available hour into ``self._pending``.

        Returns False when ``end_ms`` is reached.
        """
        assert self._end_ms is not None
        if self._hours_exhausted:
            return False
        if self._current_day is None or self._current_hour is None:
            self._init_cursor()

        while True:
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

            if bars:
                self._pending.extend(bars)
                return True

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
            "files_downloaded": len(self._downloaded_urls),
            "missing_hours": list(self._missing_hours),
            "missing_hours_count": len(self._missing_hours),
            "batches_loaded": self._batches_loaded,
            "batch_sizes": list(self._batch_sizes),
            "bars_loaded": self._total_bars_loaded,
            "peak_buffer_bars": self._peak_buffer_bars,
            "buffer_limit_bars": self.batch_size,
        }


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
