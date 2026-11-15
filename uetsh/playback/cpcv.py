"""Experimental Combinatorial Purged Cross-Validation (CPCV) for UETS playback.

The runner uses a generic momentum simulation and month-chunk loading.
Remote market-data adapters and production strategy/dashboard integration are
not implemented; use the explicit synthetic source only for tests.
"""

from __future__ import annotations

import datetime
from itertools import combinations
from typing import Any, Callable

import numpy as np

from uetsh.playback.lazy_loader import LazyOnlineDataLoader, MarketBar
from uetsh.playback.purged_walk_forward import ChunkTelemetry, PathMetrics


class CPCVRunner:
    def __init__(
        self,
        symbol: str = "BTCUSDT",
        start_date: str = "2024-01-01",
        end_date: str = "2026-01-01",
        n_splits: int = 6,
        n_test_splits: int = 2,
        n_chunks: int = 24,
        bar_seconds: float = 1.0,
        fee_bps: float = 4.0,
        starting_capital: float = 10_000.0,
        purge_bars: int = 10,
        embargo_bars: int = 10,
        source: str = "cryptol2",
        live_display: bool = True,
    ):
        self.symbol = symbol.upper()
        self.start_date = start_date
        self.end_date = end_date
        self.n_splits = max(2, min(64, n_splits))
        self.n_test_splits = max(1, min(self.n_splits - 1, n_test_splits))
        self.n_chunks = max(1, n_chunks)
        self.bar_seconds = bar_seconds
        self.fee_bps = fee_bps
        self.starting_capital = starting_capital
        self.purge_bars = purge_bars
        self.embargo_bars = embargo_bars
        self.source = source
        self.live_display = live_display

        self.loader = LazyOnlineDataLoader(
            symbol=self.symbol,
            start_date=self.start_date,
            end_date=self.end_date,
            bar_seconds=self.bar_seconds,
            source=self.source,
        )

    def run(self) -> tuple[list[PathMetrics], list[ChunkTelemetry]]:
        """Run the configured month-chunked CPCV simulation across combinations."""
        print(f"\n[CPCV] Starting Combinatorial Purged Cross-Validation for {self.symbol}")
        print(f"[CPCV] Period: {self.start_date} -> {self.end_date}")
        print(f"[CPCV] Splits: {self.n_splits} | Test Splits: {self.n_test_splits} | Telemetry Chunks: {self.n_chunks}")
        print(f"[CPCV] Lazy Loading: 1-month chunks from {self.source} with forward prefetching")
        print("-" * 78)

        combos = list(combinations(range(self.n_splits), self.n_test_splits))
        print(f"[CPCV] Total evaluation combinations: {len(combos)}")

        # Collect bars using lazy loader
        bars: list[MarketBar] = []
        for bar in self.loader.stream_bars():
            bars.append(bar)

        if len(bars) < self.n_splits * 10:
            return [], []

        n_total_bars = len(bars)
        split_size = n_total_bars // self.n_splits

        all_path_metrics: list[PathMetrics] = []
        all_telemetries: list[ChunkTelemetry] = []

        # Run each combination as an independent path
        for combo_idx, test_indices in enumerate(combos):
            capital = self.starting_capital
            position = "FLAT"
            position_size = 0.0
            entry_price = 0.0
            equity_path = [capital]
            trade_returns: list[float] = []
            trades_count = 0
            peak_capital = capital
            max_drawdown = 0.0

            # Gather test slices for this combination with purge/embargo
            test_bars: list[MarketBar] = []
            for test_idx in test_indices:
                start_i = max(0, test_idx * split_size + self.purge_bars)
                end_i = min(n_total_bars, (test_idx + 1) * split_size - self.embargo_bars)
                if end_i > start_i:
                    test_bars.extend(bars[start_i:end_i])

            if len(test_bars) < 10:
                continue

            price_history: list[float] = [test_bars[0].price]
            for bar in test_bars:
                price_history.append(bar.price)
                if len(price_history) > 50:
                    price_history.pop(0)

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
                        ret = (bar.bid - entry_price) / entry_price
                        if ret >= 0.005 or ret <= -0.0015 or roc_3 < -0.0005:
                            decision = "EXIT"
                    elif position == "SHORT":
                        ret = (entry_price - bar.ask) / entry_price
                        if ret >= 0.005 or ret <= -0.0015 or roc_3 > 0.0005:
                            decision = "EXIT"

                if decision == "ENTER_LONG" and position == "FLAT":
                    position = "LONG"
                    entry_price = bar.ask
                    fee = capital * (self.fee_bps / 10_000.0)
                    capital -= fee
                    position_size = capital / entry_price
                    trades_count += 1
                    if self.live_display and combo_idx == 0:
                        print(f"[{datetime.datetime.fromtimestamp(bar.timestamp_ms/1000, tz=datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}] "
                              f"CPCV LIVE BUY  {self.symbol} @ {entry_price:.2f} | Equity: ${capital:.2f}")

                elif decision == "ENTER_SHORT" and position == "FLAT":
                    position = "SHORT"
                    entry_price = bar.bid
                    fee = capital * (self.fee_bps / 10_000.0)
                    capital -= fee
                    position_size = capital / entry_price
                    trades_count += 1
                    if self.live_display and combo_idx == 0:
                        print(f"[{datetime.datetime.fromtimestamp(bar.timestamp_ms/1000, tz=datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}] "
                              f"CPCV LIVE SELL {self.symbol} @ {entry_price:.2f} | Equity: ${capital:.2f}")

                elif decision == "EXIT" and position != "FLAT":
                    exit_price = bar.bid if position == "LONG" else bar.ask
                    pnl = (exit_price - entry_price) * position_size if position == "LONG" else (entry_price - exit_price) * position_size
                    fee = (exit_price * position_size) * (self.fee_bps / 10_000.0)
                    capital += pnl - fee
                    trade_ret = (capital - (capital - pnl)) / max(capital - pnl, 1.0)
                    trade_returns.append(trade_ret)
                    if self.live_display and combo_idx == 0:
                        print(f"[{datetime.datetime.fromtimestamp(bar.timestamp_ms/1000, tz=datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}] "
                              f"CPCV LIVE EXIT {self.symbol} @ {exit_price:.2f} | PnL: ${pnl:+.2f} | Equity: ${capital:.2f}")
                    position = "FLAT"
                    position_size = 0.0

                current_eq = capital
                if position == "LONG":
                    current_eq += (bar.bid - entry_price) * position_size
                elif position == "SHORT":
                    current_eq += (entry_price - bar.ask) * position_size

                equity_path.append(current_eq)
                if current_eq > peak_capital:
                    peak_capital = current_eq
                dd = (peak_capital - current_eq) / peak_capital
                if dd > max_drawdown:
                    max_drawdown = dd

            total_return = (capital - self.starting_capital) / self.starting_capital
            avg_trade_ret = float(np.mean(trade_returns)) if trade_returns else 0.0
            downside_returns = [r for r in trade_returns if r < 0]
            downside_dev = float(np.std(downside_returns)) if len(downside_returns) >= 2 else 1e-4
            sortino = (avg_trade_ret / max(downside_dev, 1e-6)) * np.sqrt(252.0)

            path_metric = PathMetrics(
                cumulative_return=total_return,
                expectancy_per_trade=avg_trade_ret,
                max_drawdown=max_drawdown,
                sortino=sortino,
                trades=trades_count,
                equity_path=tuple(equity_path),
                trade_returns=tuple(trade_returns),
            )
            all_path_metrics.append(path_metric)

            print(f"[CPCV Combination {combo_idx + 1:02d}/{len(combos):02d}] "
                  f"Test Splits: {test_indices} | Trades: {trades_count:3d} | "
                  f"Final Equity: ${capital:10.2f} | Return: {total_return:+.2%}")

        return all_path_metrics, all_telemetries


def run_cpcv(settings: dict[str, Any]) -> tuple[list[PathMetrics], list[ChunkTelemetry]]:
    """Entry point for CPCV playback."""
    runner = CPCVRunner(
        symbol=settings.get("symbol", "BTCUSDT"),
        start_date=settings.get("start_date", "2024-01-01"),
        end_date=settings.get("end_date", "2026-01-01"),
        n_splits=int(settings.get("n_splits", 6)),
        n_test_splits=int(settings.get("n_test_splits", 2)),
        n_chunks=int(settings.get("n_chunks", 24)),
        bar_seconds=float(settings.get("bar_seconds", 1.0)),
        fee_bps=float(settings.get("fee_bps", 4.0)),
        starting_capital=float(settings.get("starting_capital", 10_000.0)),
        source=str(settings.get("source", "cryptol2")),
        live_display=settings.get("live_display", True),
    )
    return runner.run()
