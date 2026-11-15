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

from uetsh.playback.lazy_loader import LazyOnlineDataLoader, MarketBar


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
        symbol: str = "BTCUSDT",
        start_date: str = "2024-01-01",
        end_date: str = "2026-01-01",
        n_chunks: int = 24,
        bar_seconds: float = 1.0,
        fee_bps: float = 4.0,
        starting_capital: float = 10_000.0,
        purge_bars: int = 10,
        embargo_bars: int = 10,
        source: str = "cryptol2",
        live_display: bool = True,
        on_trade: Callable[[str, int, float, str], None] | None = None,
        on_chunk_telemetry: Callable[[ChunkTelemetry], None] | None = None,
    ):
        self.symbol = symbol.upper()
        self.start_date = start_date
        self.end_date = end_date
        self.n_chunks = max(1, n_chunks)
        self.bar_seconds = bar_seconds
        self.fee_bps = fee_bps
        self.starting_capital = starting_capital
        self.purge_bars = purge_bars
        self.embargo_bars = embargo_bars
        self.source = source
        self.live_display = live_display
        self.on_trade = on_trade
        self.on_chunk_telemetry = on_chunk_telemetry

        self.loader = LazyOnlineDataLoader(
            symbol=self.symbol,
            start_date=self.start_date,
            end_date=self.end_date,
            bar_seconds=self.bar_seconds,
            source=self.source,
        )

    def run(self) -> tuple[list[PathMetrics], list[ChunkTelemetry]]:
        """Run the configured month-chunked walk-forward simulation."""
        print(f"\n[PWF] Starting Purged Walk-Forward Playback for {self.symbol}")
        print(f"[PWF] Period: {self.start_date} -> {self.end_date} | Telemetry Chunks: {self.n_chunks}")
        print(f"[PWF] Lazy Loading: 1-month chunks from {self.source} with forward prefetching")
        print("-" * 78)

        # Simulation state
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

        # Bar streamer
        bar_iter = self.loader.stream_bars()

        # Collect bars into memory chunk-by-chunk for telemetry evaluation
        # First bar to establish timeline
        try:
            first_bar = next(bar_iter)
        except StopIteration:
            return [], []

        all_bars_processed = 0
        current_chunk_idx = 0
        chunk_start_ts = first_bar.timestamp_ms
        chunk_start_capital = capital
        chunk_bars = 0
        chunk_trades = 0
        chunk_telemetries: list[ChunkTelemetry] = []

        # Time range in ms
        dt_start = datetime.datetime.fromisoformat(self.start_date).replace(tzinfo=datetime.timezone.utc)
        dt_end = datetime.datetime.fromisoformat(self.end_date).replace(tzinfo=datetime.timezone.utc)
        total_span_ms = max(1, int((dt_end - dt_start).total_seconds() * 1000))
        chunk_span_ms = total_span_ms // self.n_chunks

        # Walk-forward simple momentum / OFMR baseline rule for live simulation
        price_history: list[float] = [first_bar.price]

        cur_bar: MarketBar | None = first_bar
        while cur_bar is not None:
            all_bars_processed += 1
            chunk_bars += 1
            price_history.append(cur_bar.price)
            if len(price_history) > 50:
                price_history.pop(0)

            # Strategy decision logic
            decision = "HOLD"
            if len(price_history) >= 15:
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

            # Check chunk boundary for telemetry
            if (cur_bar.timestamp_ms - chunk_start_ts >= chunk_span_ms) or (cur_bar is None):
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

                # Summary output per chunk
                print(f"[Telemetry Chunk {current_chunk_idx + 1:02d}/{self.n_chunks:02d}] "
                      f"Bars: {chunk_bars:,} | Trades: {chunk_trades:3d} | "
                      f"Equity: ${current_eq:10.2f} | Return: {chunk_ret:+.2%} | MaxDD: {dd:.2%}")

                current_chunk_idx += 1
                chunk_start_ts = cur_bar.timestamp_ms
                chunk_start_capital = current_eq
                chunk_bars = 0
                chunk_trades = 0

            # Next bar
            try:
                cur_bar = next(bar_iter)
            except StopIteration:
                cur_bar = None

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

        return [metrics], chunk_telemetries


def run_purged_walk_forward(
    settings: dict[str, Any],
) -> tuple[list[PathMetrics], list[ChunkTelemetry]]:
    """Entry point for Purged Walk-Forward validation with lazy loading."""
    runner = PurgedWalkForwardRunner(
        symbol=settings.get("symbol", "BTCUSDT"),
        start_date=settings.get("start_date", "2024-01-01"),
        end_date=settings.get("end_date", "2026-01-01"),
        n_chunks=int(settings.get("n_chunks", 24)),
        bar_seconds=float(settings.get("bar_seconds", 1.0)),
        fee_bps=float(settings.get("fee_bps", 4.0)),
        starting_capital=float(settings.get("starting_capital", 10_000.0)),
        source=str(settings.get("source", "cryptol2")),
        live_display=settings.get("live_display", True),
    )
    return runner.run()
