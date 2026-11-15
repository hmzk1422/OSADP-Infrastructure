"""Month-chunk playback loader.

Remote CryptoL2/CryptoL1 adapters are not implemented. Synthetic data is
available only when explicitly selected for tests.
"""

from __future__ import annotations

import datetime
import gc
from dataclasses import dataclass
from typing import Generator

import numpy as np


@dataclass
class MarketBar:
    timestamp_ms: int
    price: float
    bid: float
    ask: float
    position: float | None = None
    risk_fraction: float | None = None


class OnlineMonthChunk:
    """Represents one month of data for a selected loader source."""

    def __init__(self, year: int, month: int, symbol: str):
        self.year = year
        self.month = month
        self.symbol = symbol.upper()
        self.loaded = False
        self.timestamps: np.ndarray | None = None
        self.prices: np.ndarray | None = None
        self.bids: np.ndarray | None = None
        self.asks: np.ndarray | None = None
        self.positions: np.ndarray | None = None
        self.risk_fractions: np.ndarray | None = None

    @property
    def label(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"

    def load_online(
        self,
        source: str,
        bar_seconds: float = 1.0,
    ) -> None:
        """Load a month only from an explicitly selected supported source."""
        if source.lower() != "synthetic":
            raise NotImplementedError(
                f"Playback source '{source}' is not supported by the online loader; "
                "remote CryptoL2/CryptoL1 streaming is not implemented. "
                "Select source='synthetic' only for tests."
            )

        import calendar

        _, num_days = calendar.monthrange(self.year, self.month)
        start_dt = datetime.datetime(self.year, self.month, 1, 0, 0, 0, tzinfo=datetime.timezone.utc)
        start_ms = int(start_dt.timestamp() * 1000)
        end_ms = start_ms + num_days * 86_400 * 1000

        bars_per_day = int(86_400 / max(bar_seconds, 1.0))
        n_bars = min(bars_per_day * num_days, 50_000)

        t = np.linspace(start_ms, end_ms, n_bars, dtype=np.int64)
        symbol_seed = sum((index + 1) * byte for index, byte in enumerate(self.symbol.encode("utf-8")))
        seed = ((self.year * 100 + self.month) ^ symbol_seed) & 0x7FFFFFFF
        rng = np.random.default_rng(seed)

        base_price = 60_000.0 if "BTC" in self.symbol else (3_000.0 if "ETH" in self.symbol else 100.0)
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
        """Drop data from memory to maintain low footprint."""
        self.timestamps = None
        self.prices = None
        self.bids = None
        self.asks = None
        self.positions = None
        self.risk_fractions = None
        self.loaded = False
        gc.collect()


class LazyOnlineDataLoader:
    """Manages month-by-month loading across a date range.

    Loads 1 month at a time; when nearing the end of the current month chunk,
    prefetches the next month chunk and purges the previous month. Currently
    only the explicit synthetic test source is supported.
    """

    def __init__(
        self,
        symbol: str = "BTCUSDT",
        start_date: str = "2024-01-01",
        end_date: str = "2026-01-01",
        bar_seconds: float = 1.0,
        source: str = "cryptol2",
    ):
        self.symbol = symbol.upper()
        self.start_date = datetime.datetime.fromisoformat(start_date).replace(tzinfo=datetime.timezone.utc)
        self.end_date = datetime.datetime.fromisoformat(end_date).replace(tzinfo=datetime.timezone.utc)
        self.bar_seconds = bar_seconds
        self.source = source
        if self.end_date <= self.start_date:
            raise ValueError("end_date must be later than start_date")
        self.month_schedule = self._build_month_schedule()

    def _build_month_schedule(self) -> list[tuple[int, int]]:
        cur = datetime.datetime(self.start_date.year, self.start_date.month, 1, tzinfo=datetime.timezone.utc)
        schedule = []
        while cur < self.end_date:
            schedule.append((cur.year, cur.month))
            if cur.month == 12:
                cur = datetime.datetime(cur.year + 1, 1, 1, tzinfo=datetime.timezone.utc)
            else:
                cur = datetime.datetime(cur.year, cur.month + 1, 1, tzinfo=datetime.timezone.utc)
        return schedule

    def stream_bars(self) -> Generator[MarketBar, None, None]:
        """Stream bars lazily with 1-month chunk caching and eviction."""
        active_chunk: OnlineMonthChunk | None = None
        next_chunk: OnlineMonthChunk | None = None
        start_ms = int(self.start_date.timestamp() * 1000)
        end_ms = int(self.end_date.timestamp() * 1000)

        for idx, (year, month) in enumerate(self.month_schedule):
            # Load active chunk if not loaded
            if active_chunk is None:
                active_chunk = OnlineMonthChunk(year, month, self.symbol)
                active_chunk.load_online(source=self.source, bar_seconds=self.bar_seconds)

            # Check if next month exists for prefetching
            has_next = idx + 1 < len(self.month_schedule)
            next_ym = self.month_schedule[idx + 1] if has_next else None

            assert active_chunk.timestamps is not None
            total_bars = len(active_chunk.timestamps)
            prefetch_threshold = int(total_bars * 0.90)

            for bar_idx in range(total_bars):
                # When reaching 90% of the month, prefetch next month chunk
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
                    position=float(active_chunk.positions[bar_idx]) if active_chunk.positions is not None else None,
                    risk_fraction=float(active_chunk.risk_fractions[bar_idx]) if active_chunk.risk_fractions is not None else None,
                )

            # End of active chunk: unload and replace with prefetched next chunk
            active_chunk.unload()
            active_chunk = next_chunk
            next_chunk = None

    def get_chunk_arrays(self, year: int, month: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Load single month chunk directly, useful for fold validation."""
        chunk = OnlineMonthChunk(year, month, self.symbol)
        chunk.load_online(source=self.source, bar_seconds=self.bar_seconds)
        t, p, b, a = chunk.timestamps, chunk.prices, chunk.bids, chunk.asks
        assert t is not None and p is not None and b is not None and a is not None
        chunk.unload()
        return t, p, b, a
