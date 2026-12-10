# System Architecture 2: Strategies, Execution Modes, and Playback

## Strategy bundle contract

The Rust runtime separates a strategy into two operations:

1. A feature computer updates per-instance rolling state and emits a feature
   row.
2. A state builder consumes that row and returns a decision such as enter,
   hold, or exit.

The shared runtime then applies execution policy, barriers, sizing, order
routing, account updates, and persistence. Strategy code should not open
exchange connections or own worker sockets.

The currently compiled strategies are `ofmr` and `example_strategy`, registered
in [`uets_hot/strategy/mod.rs`](../../uets_hot/strategy/mod.rs). Python research
folders do not become live Rust strategies until a compiled bundle and loader
are added. See the [strategy bundle contract](../../uets_hot/strategy/README.md).

## Execution modes

The selected mode is read from
[`uets_hot/config/execution.yaml`](../../uets_hot/config/execution.yaml).

| Mode | Market input | Order behavior |
|---|---|---|
| `live-test` | Live exchange market data | Simulated orders; no exchange order connection. |
| `testnet` | Live exchange market data | Orders routed to the configured exchange test network. |
| `live-trade` | Live exchange market data | Real orders; requires credentials and `allow_live_trading: true`. |
| `playback` | A local canonical capture | Historical feed through the same worker/simulated-execution path used by `live-test`; no real orders. |

In `playback` mode, `dev_test run strategy@asset` starts the normal worker
supervisor but substitutes the recorded feed. The default capture directory is
`uets_db/live_capture`; `playback.replay.path` can select an explicit file.
If it is empty, the runtime chooses the newest `<SYMBOL>_*.jsonl` capture.
Playback warms each strategy from an initial history segment, then sends rows
to the strategy sockets at the configured replay speed. `speed: 0` reads as
fast as possible; `speed: 1` is approximately real time.

To create a capture, use `dev_test record SYMBOL` first. The replay file must
contain canonical rows with usable book data. Playback finishes when the file
ends and writes to its separate playback database, not the live database.

## Do not confuse replay with research evaluation

There are two historical-data workflows:

- **Execution replay:** `mode: playback` plus `dev_test run strategy@asset`.
  This runs the live worker and simulated order path on recorded events.
- **Research evaluation:** `dev_test playback` or a research selector such as
  `strategy@pwf`, `strategy@rpwf`, `strategy@mc`, or `strategy@cpcv`. These run
  fold/scenario evaluations and produce reports; they are not the live worker
  loop.

`dev_test playback --folds SYMBOL` is the OFMR historical-Parquet fold path.
It evaluates the OFMR feature/model/barrier pipeline by purged walk-forward
fold. The Rust execution-replay feed instead consumes captured canonical JSONL.
Use the workflow appropriate to the question; their inputs and outputs differ.

## Python/Rust parity

Parity is strategy-specific, not automatic. For OFMR, Python and Rust use the
same ordered 15 model inputs (`Column_0` through `Column_14`), and the hot Rust
bundle parses the exported LightGBM text model. The canonical parameter file is
[`uets_cold/strategy/ofmr/trade.yaml`](../../uets_cold/strategy/ofmr/trade.yaml);
the hot bundle and parity tests must remain aligned with it.

The example strategy has a row-level parity test comparing features, decisions,
and resulting positions. That demonstrates implementation agreement for the
tested input set, not profitability, live fill parity, or parity for every
strategy. Review
[`unit-tests/live_test/test_parity.py`](../../unit-tests/live_test/test_parity.py)
and the focused Rust strategy tests when changing shared semantics.

## Configuration and references

- Mode and playback source: `uets_hot/config/execution*.yaml`
- Strategy-specific runtime parameters: `uets_hot/strategy/<name>/trade.yaml`
- Research implementation and canonical research settings:
  `uets_cold/strategy/<name>/`
- Shared simulated/live execution contracts:
  [`uets_tools/pipelines/uets_trades/README.md`](../../uets_tools/pipelines/uets_trades/README.md)
