# Hot strategy bundles

Live Rust strategies belong under `uetsh/strategy/<name>/`. Research counterparts
belong under `uetsc/strategy/<name>/`. The intended bundle surface is deliberately
small:

```text
uetsh/strategy/<name>/
├── trade.yaml
├── features.rs
├── strategy.rs
├── mod.rs
└── internal/           # model/configuration details, not the public contract
```

`features.rs` implements `ComputeFeatures::compute_features`, converting the
canonical market row into strategy features. `strategy.rs` implements
`StateBuilder::strategy`, converting those features into a `Decision`. Neither
module submits orders or performs network I/O.

## Shared worker runtime

`uetsh/worker/` owns reusable runtime behavior:

- `socket.rs`: Unix-domain listener, length-prefixed frame decoding, and the
  `Worker` event contract.
- `policy.rs` and `barriers.rs`: lockout, hourly trade cap, max-hold, stop, and
  target handling.
- `executor.rs`: sizing and order routing for `live-test`, `testnet`, and
  explicitly enabled `live-trade`.

The OFMR-specific adapter is `uetsh/strategy/ofmr/worker.rs`; it supplies OFMR
features, decisions, settings, telemetry, and recovery state while using the
shared transport and execution components. A new strategy can implement the
same worker contract instead of copying the UDS framing or order executor.

The feed publishes one merged stream per ticker and fans frames out to strategy
worker sockets. The socket consumer remains Unix-only. At present, OFMR is the
only strategy with a complete live order worker; `example_strategy` is a
reference bundle and is not independently routable. Multi-venue/multi-leg
subscriptions are not implemented.

## Configuration

OFMR's `uetsh/strategy/ofmr/trade.yaml` is the live selector and local fallback.
`preset: true` loads the canonical research settings from
`uetsc/strategy/ofmr/trade.yaml`; `preset: false` uses the hot OFMR values.
The legacy `original` key is rejected by the Rust parser. This selector has not
yet been generalized to every strategy.

## Playback status

Playback entrypoints are in `uetsh/playback/`:

- `runner.py`: Purged Walk-Forward, CPCV, and Parametric Monte Carlo report
  generation against the configured source.
- `purged_walk_forward.py`, `cpcv.py`, and `monte_carlo.py`: modular experimental
  runners and telemetry/path metrics.
- `lazy_loader.py`: month-chunk test loader. It accepts only the explicit
  `synthetic` source; remote CryptoL2/CryptoL1 streaming is not implemented.

The report runner currently reads locally staged CryptoL2 Parquet and does not
route historical decisions through the live dashboard. The modular PWF/CPCV
implementations use a generic momentum simulation, not production OFMR.
Therefore neither path is evidence of OFMR live/backtest parity or a positive
trading edge.

## Focused checks

```powershell
cargo test --manifest-path uetsh\Cargo.toml --lib -j1
python -m unittest discover -s tests -p test_production_and_playback.py
python -m unittest discover -s tests -p test_playback_runner.py
```
