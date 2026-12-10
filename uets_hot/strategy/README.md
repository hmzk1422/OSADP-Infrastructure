# Strategy bundles

Research implementations live in `uets_cold/strategy/<id>/`; compiled live
implementations live in `uets_hot/strategy/<id>/`. `trade.yaml` is the bundle
marker and the strategy's own parameter contract. A bundle has this public
shape:

```text
uets_hot/strategy/<id>/
├── trade.yaml       # required: bundle identity, feature/rule/risk settings
├── feature.rs       # stable singular entry module
├── features.rs      # feature implementation (compatibility module)
├── strategy.rs      # pure rule: feature state -> Decision
└── internal/        # parsers, model internals, persistence
```

`ComputeFeatures::compute_features` owns per-instance rolling feature state.
`StateBuilder::strategy` is pure and returns `Decision::{EnterLong,
EnterShort, Hold, Exit}`. Neither should open sockets or submit orders. The
shared UDS framing, policy, barriers, order sizing, exchange connector, and
recovery code live under `uets_hot/worker/`; strategy bundles plug into that
runtime. Research and playback load the same bundle parameters from
`uets_cold/strategy/<id>/trade.yaml` (when configured as the source of truth) and
the compiled live bundle's `trade.yaml` is checked into parity tests.

The live registry currently compiles and routes `example_strategy` and
`ofmr`. A folder is discoverable only when it has both `trade.yaml` and
`mod.rs`; an on-disk folder is not reported as runnable until its Rust module
is compiled and registered in `uets_hot/strategy/mod.rs`. This avoids promising
runtime-loaded native code. Other folders in the checkout are dormant until
they have a compiled loader and worker route.

Use `strategy@ticker` for instance identity, for example
`example_strategy@ethusdt` or `ofmr@btcusdt`. Every strategy/ticker receives
an independent feature and position state. During research, the selected
method comes from the chosen system YAML (`execution_pwf.yaml`,
`execution_mc.yaml`, or `execution_cpcv.yaml`); the `strategy@ticker` argument
chooses the bundle and data symbol. The legacy `strategy@pwf|mc|cpcv` spelling
remains supported.

## Playback and parity

`uets_tools/pipelines/uets_trades/src/playback_online/runner.py` runs the system-selected research method. The
`cryptohftdata` PWF source fetches one hourly ETH/BTC L2 file at a time, emits
configured bars into a bounded batch buffer, and discards consumed batches.
Its result summary records the requested and observed time range, bar count,
hourly-file count, transferred bytes, batch count, and peak buffered bars.
This online path currently runs `example_strategy` and the explicit momentum
baseline. OFMR requires its complete feature/model path and must use its
supported local CryptoL2/state-space playback configuration; it is rejected
by the price-only online runner instead of being silently replaced with a
different strategy.

The parity harness in `uets_hot/executor/example_strategy_parity.rs` evaluates
the compiled live bundle on deterministic price rows. The Python research
counterpart is `uets_cold/strategy/example_strategy/`; the parity test compares
each row's feature, decision, and resulting position. It is a signal parity
check, not evidence of profitability or exchange fill parity.

Run the focused checks from the repository root:

```powershell
cargo test --manifest-path uets_hot\Cargo.toml --lib -j1
python -m unittest tests.test_production_and_playback -v
python -m unittest tests.test_playback_runner -v
```
