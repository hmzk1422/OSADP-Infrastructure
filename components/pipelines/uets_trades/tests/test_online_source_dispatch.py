from __future__ import annotations

import unittest
from unittest.mock import patch

from components.pipelines.uets_trades.src.playback_online.runner import _run_playback


class OnlineSourceDispatchTests(unittest.TestCase):
    def test_cryptohftdata_pwf_uses_online_runner_without_staging(self) -> None:
        playback = {
            "source": "cryptohftdata",
            "strategy": {"type": "example_strategy"},
        }
        with (
            patch(
                "components.pipelines.uets_trades.src.playback_online.runner."
                "_run_cryptohft_pwf",
                return_value="online report",
            ) as online_runner,
            patch(
                "components.pipelines.uets_trades.src.playback_online.runner."
                "_ensure_remote_market_data"
            ) as disk_stager,
        ):
            result = _run_playback(
                playback,
                method_override="purged_walk_forward",
                symbol_override="SOLUSDT",
            )

        self.assertEqual(result, "online report")
        online_runner.assert_called_once()
        dispatched_playback = online_runner.call_args.args[0]
        self.assertEqual(dispatched_playback["source"], "cryptohftdata")
        self.assertEqual(dispatched_playback["cryptol2"]["symbol"], "SOLUSDT")
        self.assertEqual(online_runner.call_args.kwargs["strategy_type"], "example_strategy")
        self.assertEqual(online_runner.call_args.kwargs["symbol_override"], "SOLUSDT")
        disk_stager.assert_not_called()

    def test_cryptohftdata_ofmr_fails_before_staging_or_scoring(self) -> None:
        playback = {
            "source": "cryptohftdata",
            "strategy": {"type": "ofmr"},
        }
        with (
            patch(
                "components.pipelines.uets_trades.src.playback_online.runner."
                "_ensure_remote_market_data"
            ) as disk_stager,
            self.assertRaisesRegex(ValueError, "no bounded per-asset state-space training"),
        ):
            _run_playback(
                playback,
                method_override="purged_walk_forward",
                symbol_override="XRPUSDT",
            )

        disk_stager.assert_not_called()


if __name__ == "__main__":
    unittest.main()
