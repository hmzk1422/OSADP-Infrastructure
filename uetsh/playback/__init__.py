"""UETS playback components.

Exports:
- Purged Walk-Forward (`run_purged_walk_forward`, `PurgedWalkForwardRunner`)
- Combinatorial Purged Cross-Validation (`run_cpcv`, `CPCVRunner`)
- Parametric Monte Carlo (`run_monte_carlo`, `MonteCarloRunner`)
- Month-chunk loader (`LazyOnlineDataLoader`, `MarketBar`)
- Multi-path Chart (`render_multi_path_chart`, `export_html_chart`)
- Legacy runner methods for backward compatibility
"""

from __future__ import annotations

# Import and dynamically expose ALL names (including private helpers like _load_config) from runner
from uetsh.playback import runner

for _name in dir(runner):
    if not _name.startswith("__"):
        globals()[_name] = getattr(runner, _name)

# New modular playback implementations
from uetsh.playback.chart import export_html_chart, render_multi_path_chart
from uetsh.playback.cpcv import CPCVRunner, run_cpcv
from uetsh.playback.lazy_loader import LazyOnlineDataLoader, MarketBar, OnlineMonthChunk
from uetsh.playback.lazy_loader import CryptoHFTBarStream, build_streams_from_config
from uetsh.playback.monte_carlo import MonteCarloRunner, run_monte_carlo
from uetsh.playback.multi_asset import (
    AssetResult,
    MultiAssetResult,
    load_config,
    run_from_config_file,
    run_multi_asset_playback,
)
from uetsh.playback.purged_walk_forward import (
    ChunkTelemetry,
    PurgedWalkForwardRunner,
    run_purged_walk_forward,
)
