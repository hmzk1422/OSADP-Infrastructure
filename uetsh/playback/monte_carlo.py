"""Parametric Monte Carlo simulation for UETS playback.

Features:
- Parametric bootstrap and geometric Brownian motion path generation.
- Computes distribution percentiles, drawdown distributions, and Sortino metrics.
- Emits multiple equity paths directly compatible with the multi-path chart renderer.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from uetsh.playback.purged_walk_forward import PathMetrics


class MonteCarloRunner:
    def __init__(
        self,
        symbol: str = "BTCUSDT",
        n_paths: int = 512,
        n_bars: int = 500,
        starting_capital: float = 10_000.0,
        empirical_returns: list[float] | None = None,
        mu: float = 0.0002,
        sigma: float = 0.015,
        fee_bps: float = 4.0,
    ):
        self.symbol = symbol.upper()
        self.n_paths = max(10, n_paths)
        self.n_bars = max(20, n_bars)
        self.starting_capital = starting_capital
        self.empirical_returns = empirical_returns
        self.mu = mu
        self.sigma = sigma
        self.fee_bps = fee_bps

    def run(self) -> list[PathMetrics]:
        """Run parametric or empirical bootstrap Monte Carlo simulation."""
        print(f"\n[MC] Starting Parametric Monte Carlo Simulation for {self.symbol}")
        print(f"[MC] Paths: {self.n_paths} | Bars Per Path: {self.n_bars} | Starting Capital: ${self.starting_capital:,.2f}")
        print("-" * 78)

        rng = np.random.default_rng(42)
        metrics: list[PathMetrics] = []

        for p_idx in range(self.n_paths):
            if self.empirical_returns and len(self.empirical_returns) >= 5:
                # Bootstrap sampling from empirical trade returns
                sampled = rng.choice(self.empirical_returns, size=self.n_bars, replace=True)
            else:
                # Parametric geometric Brownian motion returns
                sampled = rng.normal(self.mu, self.sigma, size=self.n_bars)

            # Subtract fees
            fee_factor = 1.0 - (self.fee_bps / 10_000.0)
            cum_factors = np.cumprod((1.0 + sampled) * fee_factor)
            path_equity = [self.starting_capital] + list(self.starting_capital * cum_factors)

            peak = self.starting_capital
            max_dd = 0.0
            for eq in path_equity:
                if eq > peak:
                    peak = eq
                dd = (peak - eq) / peak
                if dd > max_dd:
                    max_dd = dd

            final_cap = path_equity[-1]
            cum_ret = (final_cap - self.starting_capital) / self.starting_capital
            avg_ret = float(np.mean(sampled))
            downside = [r for r in sampled if r < 0]
            down_dev = float(np.std(downside)) if len(downside) >= 2 else 1e-4
            sortino = (avg_ret / max(down_dev, 1e-6)) * np.sqrt(252.0)

            metric = PathMetrics(
                cumulative_return=cum_ret,
                expectancy_per_trade=avg_ret,
                max_drawdown=max_dd,
                sortino=sortino,
                trades=self.n_bars,
                equity_path=tuple(path_equity),
                trade_returns=tuple(sampled),
            )
            metrics.append(metric)

        final_returns = [m.cumulative_return for m in metrics]
        print(f"[MC] Simulation complete across {len(metrics)} paths.")
        print(f"[MC] Median Return: {np.median(final_returns):+.2%} | "
              f"5th Percentile: {np.percentile(final_returns, 5):+.2%} | "
              f"95th Percentile: {np.percentile(final_returns, 95):+.2%}")
        return metrics


def run_monte_carlo(settings: dict[str, Any]) -> list[PathMetrics]:
    """Entry point for Monte Carlo simulation."""
    runner = MonteCarloRunner(
        symbol=settings.get("symbol", "BTCUSDT"),
        n_paths=int(settings.get("n_paths", 256)),
        n_bars=int(settings.get("n_bars", 300)),
        starting_capital=float(settings.get("starting_capital", 10_000.0)),
        fee_bps=float(settings.get("fee_bps", 4.0)),
    )
    return runner.run()
