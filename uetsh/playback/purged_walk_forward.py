"""Experimental Purged Walk-Forward runner for UETS playback.

Features:
- Configurable start date, end date, and N telemetry chunks.
- Month-chunk loading independent of N telemetry chunks.
- A generic momentum simulation, not the production OFMR strategy.
- Records telemetry snapshots at the end of each of the N chunks.
- Returns PathMetrics with equity paths for the final multi-path chart.

Remote market-data adapters and production strategy/dashboard integration are
not implemented; use the explicit synthetic source only for tests.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from uetsh.playback.lazy_loader import CryptoHFTBarStream, MarketBar


@dataclass(frozen=True)
class PathMetrics:
    cumulative_return: float
    expectancy_per_trade: float
    max_drawdown: float
    sortino: float
    trades: int
    equity_path: tuple[float, ...] = ()
    trade_returns: tuple[float, ...] = ()


@dataclass
class ChunkTelemetry:
    chunk_index: int
    start_timestamp_ms: int
    end_timestamp_ms: int
    bars_processed: int
    trades_executed: int
    current_equity: float
    chunk_return: float
    drawdown: float


class PurgedWalkForwardRunner:
    def __init__(
        self,
        symbol: str,
        start_date: str = "2025-07-01",
        end_date: str = "2025-07-02",
        chunk_size: int = 2000,
        batch_size: int = 5000,
        bar_seconds: float = 0.0,
        fee_bps: float = 4.0,
        starting_capital: float = 10_000.0,
        source: str = "cryptohftdata",
        live_display: bool = True,
        max_bars: int | None = None,
        on_trade: Callable[[str, int, float, str], None] | None = None,
        on_chunk_telemetry: Callable[[ChunkTelemetry], None] | None = None,
        on_batch_loaded: Callable[[int, int, int], None] | None = None,
        strategy: str = "momentum",
        strategy_settings: dict[str, Any] | None = None,
        stream: CryptoHFTBarStream | None = None,
    ):
        self.symbol = symbol.upper()
        self.start_date = start_date
        self.end_date = end_date
        self.chunk_size = max(1, chunk_size)
        self.batch_size = max(1, batch_size)
        self.bar_seconds = bar_seconds
        self.fee_bps = fee_bps
        self.starting_capital = starting_capital
        self.source = source
        self.live_display = live_display
        self.max_bars = max_bars
        self.on_trade = on_trade
        self.on_chunk_telemetry = on_chunk_telemetry
        self.on_batch_loaded = on_batch_loaded
        self.strategy = strategy.lower()
        self.strategy_settings = dict(strategy_settings or {})
        self.stream = stream
        if self.strategy not in {"momentum", "example_strategy"}:
            raise ValueError(
                "online CryptoHFT PWF supports momentum and example_strategy; "
                "OFMR requires its complete feature/model playback path"
            )
        self.last_download_summary: dict[str, Any] | None = None

    def run(self) -> tuple[list[PathMetrics], list[ChunkTelemetry]]:
        """Run purged walk-forward with strict online lazy loading.

        Data is fetched from CryptoHFT in ``batch_size``-bar batches.
        Purged walk-forward consumes bars in ``chunk_size``-bar chunks,
        independent of the batch boundary.  When a chunk needs more bars
        than are currently buffered, the stream transparently loads the
        next batch (the "interrupt + lazy load" pattern).

        Example (chunk_size=2000, batch_size=5000)::

            chunk 1: 2000 bars  (from batch 1, 3000 left)
            chunk 2: 2000 bars  (from batch 1, 1000 left)
            chunk 3: 1000 bars  (rest of batch 1)  ->  load_more() -> batch 2
            chunk 3: 1000 bars  (from batch 2, completes 2000-bar chunk)
            chunk 4: 2000 bars  (from batch 2, 2000 left)
            chunk 5: 2000 bars  (from batch 2, 0 left)  ->  DONE
        """
        print(f"\n[PWF] Starting Purged Walk-Forward Playback for {self.symbol}")
        print(
            f"[PWF] Period: {self.start_date} -> {self.end_date} | "
            f"Chunk: {self.chunk_size} bars | Lazy batch: {self.batch_size} bars | "
            f"Source: {self.source} (online CryptoHFT)"
        )
        print("-" * 78)

        start_ms = int(
            datetime.datetime.fromisoformat(self.start_date)
            .replace(tzinfo=datetime.timezone.utc)
            .timestamp()
            * 1000
        )
        end_ms = int(
            datetime.datetime.fromisoformat(self.end_date)
            .replace(tzinfo=datetime.timezone.utc)
            .timestamp()
            * 1000
        )

        def _handle_batch(batch_num: int, count: int, total: int) -> None:
            if self.live_display:
                if batch_num == 1:
                    print(f"[LAZY LOAD] Batch #{batch_num}: loaded {count:,} bars (total={total:,})")
                else:
                    print(f"[INTERRUPT -> LAZY LOAD] Batch #{batch_num}: loaded +{count:,} bars (total={total:,})")
            if self.on_batch_loaded:
                self.on_batch_loaded(batch_num, count, total)

        stream = self.stream
        if stream is None:
            stream = CryptoHFTBarStream(
                symbol=self.symbol,
                start_date=self.start_date,
                end_date=self.end_date,
                bar_seconds=self.bar_seconds,
                batch_size=self.batch_size,
                source=self.source,
                on_batch_loaded=_handle_batch,
            )
            stream.set_range(start_ms, end_ms)
        if stream.total_loaded() == 0:
            stream.load_more()  # prime the pump with the first batch

        # ------------------------------------------------------------------ state
        capital = self.starting_capital
        position: str = "FLAT"  # FLAT, LONG, SHORT
        position_size: float = 0.0
        entry_price: float = 0.0
        entry_ts: int = 0
        peak_capital = capital
        max_drawdown = 0.0

        equity_path: list[float] = [capital]
        trade_returns: list[float] = []
        trades_count = 0

        price_history: list[float] = []

        # ------------------------------------------------------------------ chunk tracking
        bars_in_chunk = 0
        chunk_start_ts: int | None = None
        chunk_start_capital = capital
        chunk_bars = 0
        chunk_trades = 0
        chunk_telemetries: list[ChunkTelemetry] = []
        current_chunk_idx = 0

        # ------------------------------------------------------------------ main loop
        first_bar = True
        cur_bar: MarketBar | None = None
        total_bars_seen = 0
        while True:
            if self.max_bars is not None and total_bars_seen >= self.max_bars:
                break
            try:
                cur_bar = next(stream)
            except StopIteration:
                break
            total_bars_seen += 1

            if first_bar:
                chunk_start_ts = cur_bar.timestamp_ms
                first_bar = False

            bars_in_chunk += 1
            chunk_bars += 1
            price_history.append(cur_bar.price)
            if len(price_history) > 50:
                price_history.pop(0)

            # The example bundle shares its rolling-deviation signal with the
            # Rust strategy. The momentum branch remains an explicit baseline.
            decision = "HOLD"
            if self.strategy == "example_strategy":
                window = int(self.strategy_settings.get("window", 5))
                long_above = float(self.strategy_settings.get("long_above", 1.0))
                short_below = float(self.strategy_settings.get("short_below", -1.0))
                if window < 1 or short_below >= long_above:
                    raise ValueError("invalid example_strategy window or thresholds")
                deviation = cur_bar.price - float(np.mean(price_history[-window:]))
                if position == "FLAT":
                    if deviation > long_above:
                        decision = "ENTER_LONG"
                    elif deviation < short_below:
                        decision = "ENTER_SHORT"
                elif position == "LONG":
                    ret = (cur_bar.bid - entry_price) / entry_price
                    held_ms = cur_bar.timestamp_ms - entry_ts
                    if (
                        ret >= self.strategy_settings.get("take_profit_pct", 0.02)
                        or ret <= -self.strategy_settings.get("stop_loss_pct", 0.01)
                        or held_ms >= self.strategy_settings.get("max_hold_seconds", 300) * 1_000
                    ):
                        decision = "EXIT"
                elif position == "SHORT":
                    ret = (entry_price - cur_bar.ask) / entry_price
                    held_ms = cur_bar.timestamp_ms - entry_ts
                    if (
                        ret >= self.strategy_settings.get("take_profit_pct", 0.02)
                        or ret <= -self.strategy_settings.get("stop_loss_pct", 0.01)
                        or held_ms >= self.strategy_settings.get("max_hold_seconds", 300) * 1_000
                    ):
                        decision = "EXIT"
            elif len(price_history) >= 15:
                roc_3 = (price_history[-1] - price_history[-3]) / price_history[-3]
                roc_10 = (price_history[-1] - price_history[-10]) / price_history[-10]

                if position == "FLAT":
                    if roc_3 > 0.0008 and roc_10 > 0.0015:
                        decision = "ENTER_LONG"
                    elif roc_3 < -0.0008 and roc_10 < -0.0015:
                        decision = "ENTER_SHORT"
                elif position == "LONG":
                    # Take profit (0.5%), Stop loss (0.15%), or reversal
                    ret = (cur_bar.bid - entry_price) / entry_price
                    if ret >= 0.005 or ret <= -0.0015 or roc_3 < -0.0005:
                        decision = "EXIT"
                elif position == "SHORT":
                    ret = (entry_price - cur_bar.ask) / entry_price
                    if ret >= 0.005 or ret <= -0.0015 or roc_3 > 0.0005:
                        decision = "EXIT"

            # Execute decision
            if decision == "ENTER_LONG" and position == "FLAT":
                position = "LONG"
                entry_price = cur_bar.ask
                entry_ts = cur_bar.timestamp_ms
                fee = capital * (self.fee_bps / 10_000.0)
                capital -= fee
                position_size = capital / entry_price
                trades_count += 1
                chunk_trades += 1
                if self.live_display:
                    print(f"[{datetime.datetime.fromtimestamp(entry_ts/1000, tz=datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}] "
                          f"LIVE BUY  {self.symbol} @ {entry_price:.2f} | Equity: ${capital:.2f}")
                if self.on_trade:
                    self.on_trade("BUY", entry_ts, entry_price, self.symbol)

            elif decision == "ENTER_SHORT" and position == "FLAT":
                position = "SHORT"
                entry_price = cur_bar.bid
                entry_ts = cur_bar.timestamp_ms
                fee = capital * (self.fee_bps / 10_000.0)
                capital -= fee
                position_size = capital / entry_price
                trades_count += 1
                chunk_trades += 1
                if self.live_display:
                    print(f"[{datetime.datetime.fromtimestamp(entry_ts/1000, tz=datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}] "
                          f"LIVE SELL {self.symbol} @ {entry_price:.2f} | Equity: ${capital:.2f}")
                if self.on_trade:
                    self.on_trade("SELL", entry_ts, entry_price, self.symbol)

            elif decision == "EXIT" and position != "FLAT":
                exit_price = cur_bar.bid if position == "LONG" else cur_bar.ask
                pnl = (exit_price - entry_price) * position_size if position == "LONG" else (entry_price - exit_price) * position_size
                fee = (exit_price * position_size) * (self.fee_bps / 10_000.0)
                capital += pnl - fee
                trade_ret = (capital - (capital - pnl)) / max(capital - pnl, 1.0)
                trade_returns.append(trade_ret)
                if self.live_display:
                    print(f"[{datetime.datetime.fromtimestamp(cur_bar.timestamp_ms/1000, tz=datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}] "
                          f"LIVE EXIT {self.symbol} @ {exit_price:.2f} | PnL: ${pnl:+.2f} | Equity: ${capital:.2f}")
                if self.on_trade:
                    self.on_trade("EXIT", cur_bar.timestamp_ms, exit_price, self.symbol)
                position = "FLAT"
                position_size = 0.0

            # Mark to market equity
            current_eq = capital
            if position == "LONG":
                current_eq += (cur_bar.bid - entry_price) * position_size
            elif position == "SHORT":
                current_eq += (entry_price - cur_bar.ask) * position_size

            equity_path.append(current_eq)
            if current_eq > peak_capital:
                peak_capital = current_eq
            dd = (peak_capital - current_eq) / peak_capital
            if dd > max_drawdown:
                max_drawdown = dd

            # --- chunk boundary: every chunk_size bars (independent of batch) ---
            if bars_in_chunk >= self.chunk_size:
                chunk_ret = (current_eq - chunk_start_capital) / max(chunk_start_capital, 1.0)
                telem = ChunkTelemetry(
                    chunk_index=current_chunk_idx,
                    start_timestamp_ms=chunk_start_ts,
                    end_timestamp_ms=cur_bar.timestamp_ms,
                    bars_processed=chunk_bars,
                    trades_executed=chunk_trades,
                    current_equity=current_eq,
                    chunk_return=chunk_ret,
                    drawdown=dd,
                )
                chunk_telemetries.append(telem)
                if self.on_chunk_telemetry:
                    self.on_chunk_telemetry(telem)

                if self.live_display:
                    print(
                        f"[Telemetry Chunk {current_chunk_idx + 1}] "
                        f"Bars: {chunk_bars:,} | Trades: {chunk_trades:3d} | "
                        f"Equity: ${current_eq:10.2f} | Return: {chunk_ret:+.2%} | MaxDD: {dd:.2%}"
                    )

                current_chunk_idx += 1
                chunk_start_ts = cur_bar.timestamp_ms
                chunk_start_capital = current_eq
                chunk_bars = 0
                chunk_trades = 0
                bars_in_chunk = 0

        # Final partial chunk
        if chunk_bars > 0 and cur_bar is not None:
            current_eq = capital
            if position == "LONG":
                current_eq += (cur_bar.bid - entry_price) * position_size
            elif position == "SHORT":
                current_eq += (entry_price - cur_bar.ask) * position_size
            chunk_ret = (current_eq - chunk_start_capital) / max(chunk_start_capital, 1.0)
            dd = (peak_capital - current_eq) / peak_capital
            telem = ChunkTelemetry(
                chunk_index=current_chunk_idx,
                start_timestamp_ms=chunk_start_ts,
                end_timestamp_ms=cur_bar.timestamp_ms,
                bars_processed=chunk_bars,
                trades_executed=chunk_trades,
                current_equity=current_eq,
                chunk_return=chunk_ret,
                drawdown=dd,
            )
            chunk_telemetries.append(telem)
            if self.on_chunk_telemetry:
                self.on_chunk_telemetry(telem)
            if self.live_display:
                print(
                    f"[Telemetry Chunk {current_chunk_idx + 1} (final)] "
                    f"Bars: {chunk_bars:,} | Trades: {chunk_trades:3d} | "
                    f"Equity: ${current_eq:10.2f} | Return: {chunk_ret:+.2%} | MaxDD: {dd:.2%}"
                )

        # Final metrics
        total_return = (capital - self.starting_capital) / self.starting_capital
        avg_trade_ret = float(np.mean(trade_returns)) if trade_returns else 0.0
        downside_returns = [r for r in trade_returns if r < 0]
        downside_dev = float(np.std(downside_returns)) if len(downside_returns) >= 2 else 1e-4
        sortino = (avg_trade_ret / max(downside_dev, 1e-6)) * np.sqrt(252.0)

        metrics = PathMetrics(
            cumulative_return=total_return,
            expectancy_per_trade=avg_trade_ret,
            max_drawdown=max_drawdown,
            sortino=sortino,
            trades=trades_count,
            equity_path=tuple(equity_path),
            trade_returns=tuple(trade_returns),
        )

        self.last_download_summary = stream.download_summary()
        return [metrics], chunk_telemetries


def run_purged_walk_forward(
    settings: dict[str, Any],
) -> tuple[list[PathMetrics], list[ChunkTelemetry]]:
    """Entry point for Purged Walk-Forward validation with lazy loading."""
    runner = PurgedWalkForwardRunner(
        symbol=settings["symbol"],
        start_date=settings.get("start_date", "2025-07-01"),
        end_date=settings.get("end_date", "2025-07-02"),
        chunk_size=int(settings.get("chunk_size", 2000)),
        batch_size=int(settings.get("batch_size", 5000)),
        bar_seconds=float(settings.get("bar_seconds", 0.0)),
        fee_bps=float(settings.get("fee_bps", 4.0)),
        starting_capital=float(settings.get("starting_capital", 10_000.0)),
        source=str(settings.get("source", "cryptohftdata")),
        live_display=settings.get("live_display", True),
        max_bars=settings.get("max_bars"),
        strategy=str(settings.get("strategy", "momentum")),
        strategy_settings=settings.get("strategy_settings", {}),
    )
    return runner.run()
