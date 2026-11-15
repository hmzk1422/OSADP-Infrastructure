# Hot Strategy Bundle Contract (`uetsh`)

New or migrated Rust strategies follow the standardized production layout under `uetsh/strategy/<name>/`:

```text
uetsh/strategy/<name>/
├── trade.yaml       # Live trading settings (or ofmr.yaml)
├── features.rs      # ComputeFeatures: raw market row -> computed features
├── strategy.rs      # StateBuilder: computed features -> pure Decision
├── mod.rs           # Module registration and wiring
└── internal/        # Sockets, settings, model inference, telemetry
```

## Strategy Trait Contracts

- `features.rs` implements `ComputeFeatures::compute_features`: canonical market row in, derived feature row out.
- `strategy.rs` implements `StateBuilder::strategy`: feature state in, a pure `Decision` out (`EnterLong`, `EnterShort`, `Exit`, `Hold`).
- Neither `features.rs` nor `strategy.rs` submits orders, queries balances, or directly touches network I/O.
- The shared executor owns order sizing, account state tracking, and routing across modes (`live-test`, `testnet`, `live-trade`).

## Config Resolution & Single Source of Truth (`original: true`)

Each strategy supports an `original` flag (with `preset` alias for backward compatibility) in its live configuration:
- `original: true`: Strategy dynamically mirrors research parameters from `uetsc/strategy/<name>/<name>.yaml` (or `trade.yaml`).
- `original: false`: Strategy uses local configuration values from `uetsh/config/<name>.yaml` or `uetsh/strategy/<name>/trade.yaml`.

Configuration file lookup order:
1. Live Config: `uetsh/config/<name>.yaml` -> `uetsh/strategy/<name>/<name>.yaml` -> `uetsh/strategy/<name>/trade.yaml`
2. Research Config: `uetsc/strategy/<name>/<name>.yaml` -> `uetsc/strategy/<name>/trade.yaml`

## Single Source of Truth Streaming Architecture

- Market data feeds (aggregators/providers) merge aggTrades and orderbook depth (20 levels) into a single canonical streamer.
- Strategy workers attach to Unix-domain sockets as `strategy@ticker` (e.g., `ofmr@btcusdt`).
- All strategies listening to the same ticker consume from the exact same stream, ensuring complete consistency across all running workers.

## Playback Engine Architecture

The playback engine is modularized under `uetsh/playback/`:
- `purged_walk_forward.py`: Purged Walk-Forward (PWF) with N chunks, purging, and embargoing.
- `cpcv.py`: Combinatorial Purged Cross-Validation across fold combinations.
- `monte_carlo.py`: Parametric Monte Carlo simulation with bootstrapped paths.
- `lazy_loader.py`: Online 1-month chunk data loader with 90% prefetch and previous-month eviction.
- `chart.py`: Multi-path ASCII and HTML chart generation.

Run unit tests with:

```powershell
cargo test --manifest-path uetsh\Cargo.toml --lib -j1
python -m unittest tests/test_production_and_playback.py
python -m unittest tests/test_playback_runner.py
```
