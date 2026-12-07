from __future__ import annotations

import importlib
import unittest


class StrategyPackageAliasTests(unittest.TestCase):
    def test_legacy_latent_import_is_the_canonical_module(self) -> None:
        legacy = importlib.import_module(
            "strategy_system.strategy.latent.diagnostic.similarity"
        )
        canonical = importlib.import_module(
            "uetsc.strategy.latent.diagnostic.similarity"
        )

        self.assertIs(legacy, canonical)

    def test_legacy_ofmr_import_is_the_canonical_module(self) -> None:
        legacy = importlib.import_module(
            "strategy_system.strategy.ofmr.ml_shared_config"
        )
        canonical = importlib.import_module(
            "uetsc.strategy.ofmr.ml_shared_config"
        )

        self.assertIs(legacy, canonical)


if __name__ == "__main__":
    unittest.main()
