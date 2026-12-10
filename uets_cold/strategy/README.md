# Cold strategy bundle contract (`uets_cold`)

New or migrated Python research strategies should use this public surface:

```text
<name>/
├── trade.yaml
├── features.py
├── strategy.py
├── internal/       # implementation details, loaders, indicators, helpers
└── tests/
```

`trade.yaml` is the research-side parameter source. `features.py` transforms
canonical market events into the features consumed by `strategy.py`.
`strategy.py` contains pure decision logic and research/backtest adapters; it
must not place exchange orders. Keep implementation helpers under `internal/`
and expose them through the two entrypoint modules.

The matching hot bundle lives at `uets_hot/strategy/<name>/`. A hot
`trade.yaml` uses `preset: true` to read parameters from this cold bundle, or
`preset: false` to use its local `model`, `feature`, and `trade` values. Keep
the parameter meanings and units aligned in either mode.

The existing OFMR research implementation still has legacy helper modules at
its strategy root. They remain there to preserve current import paths and have
not yet been moved under `internal/`; do not infer that every strategy has
completed this migration.

## Data and execution boundary

The market-data provider and event merger own normalization and event ordering.
The live feed publishes one canonical per-symbol stream to isolated strategy
workers; a worker's feature state and position are scoped to its strategy and
symbol. A strategy returns a decision/order intent. Shared execution code owns
sizing, account access, and routing for `live-test`, `testnet`, and
`live-trade`. Strategy code must not call exchange order APIs directly.

The Rust interface currently exposes `ComputeFeatures::compute_features` and
`StateBuilder::strategy`; these correspond to the Python feature and pure
decision entrypoints. Keep changes to either interface coordinated across the
hot bundle and runner.

## Current implementation boundary

The `ofmr` bundle is the implemented research/hot parity pair. In the Rust
runtime, `ofmr` and `example_strategy` are compiled strategy bundles, but the
live socket order worker is still OFMR-specific. Multi-exchange/multi-leg
selectors and a common order-executing worker for every strategy are not yet
implemented. Do not treat a research strategy folder as live-executable until
it has a hot bundle, worker registration, execution routing, and integration
tests.
