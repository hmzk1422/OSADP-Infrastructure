from __future__ import annotations

import unittest

import numpy as np

from components.pipelines.uets_trades.src.playback_online.ofmr_pool_pwf import (
    _path_statistics,
    _random_purged_folds,
)


class RandomPurgedFoldTests(unittest.TestCase):
    def setUp(self) -> None:
        # 5-minute bars over ~12 days.
        self.timestamps_ns = np.arange(0, 3_448) * np.int64(300 * 1_000_000_000)
        self.purge_ns = 12_000 * 1_000_000_000

    def test_folds_are_disjoint_purged_and_deterministic(self) -> None:
        folds = _random_purged_folds(
            self.timestamps_ns,
            n_folds=12,
            min_chunk_bars=60,
            max_chunk_bars=180,
            purge_ns=self.purge_ns,
            seed=84,
        )
        repeated = _random_purged_folds(
            self.timestamps_ns,
            n_folds=12,
            min_chunk_bars=60,
            max_chunk_bars=180,
            purge_ns=self.purge_ns,
            seed=84,
        )
        self.assertGreater(len(folds), 4)
        self.assertEqual(
            [(f[1].tolist(), f[2].tolist()) for f in folds],
            [(f[1].tolist(), f[2].tolist()) for f in repeated],
        )

        previous_end = -1
        for _, train, test, purged in folds:
            self.assertEqual(len(test), len(np.arange(test[0], test[-1] + 1)))
            self.assertGreater(test[0], previous_end)
            self.assertEqual(purged, test[0] - len(train))
            # No training row may have a label horizon reaching the test block.
            self.assertTrue(
                np.all(
                    self.timestamps_ns[train] + self.purge_ns
                    < self.timestamps_ns[test[0]]
                )
            )
            previous_end = test[-1]

    def test_random_widths_stay_inside_bounds(self) -> None:
        folds = _random_purged_folds(
            self.timestamps_ns,
            n_folds=20,
            min_chunk_bars=40,
            max_chunk_bars=90,
            purge_ns=self.purge_ns,
            seed=7,
        )
        widths = [len(test) for _, _, test, _ in folds]
        self.assertTrue(widths)
        self.assertGreaterEqual(min(widths), 40)
        self.assertLessEqual(max(widths), 90)
        self.assertGreater(len(set(widths)), 1)


class PathStatisticsTests(unittest.TestCase):
    def test_cumulative_rr_is_sum_of_trade_r(self) -> None:
        trades = np.array([10.0, -1.0, -1.0, 10.0])
        stats = _path_statistics(trades, risk_pct=0.002)
        self.assertAlmostEqual(stats["cumulative_rr"], 18.0)
        self.assertAlmostEqual(stats["expectancy_per_trade"], 4.5)
        self.assertAlmostEqual(stats["win_rate"], 0.5)
        self.assertAlmostEqual(stats["profit_factor"], 10.0)
        self.assertGreater(stats["max_drawdown"], 0.0)


if __name__ == "__main__":
    unittest.main()
