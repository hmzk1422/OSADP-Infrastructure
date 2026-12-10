# Orderflow Mean Reversion (OFMR)

OFMR is the repository's order-flow/short-horizon strategy bundle. Its Python
research implementation lives under
[`uets_cold/strategy/ofmr/`](../../uets_cold/strategy/ofmr/); its compiled Rust
runtime bundle is under
[`uets_hot/strategy/ofmr/`](../../uets_hot/strategy/ofmr/).

## Research-to-runtime shape

The research side prepares order-book/trade state, creates the model inputs,
trains or loads a LightGBM classifier, and evaluates entry/exit labels over
chronological folds. The live Rust bundle computes per-instance features,
evaluates the exported LightGBM text model, and returns a strategy decision.
The shared UETS worker owns order simulation/routing, barriers, account state,
and persistence.

The model interface currently expects 15 ordered values:

| Columns | Inputs |
|---|---|
| `Column_0`–`Column_6` | `spread_bps_z`, `ma_slope_5`, `rsi_x_ma`, `ma_accel`, `price_roc_3`, `rsi_2`, `sma_14` |
| `Column_7`–`Column_14` | `ofi_z`, `cvd_delta_z`, `cvd_slope_z`, `absorption_z`, `tick_autocorr`, `inst_ratio`, `delta_divergence_z`, `depth_imbalance_z` |

The mapping is defined by
[`features.py`](../../uets_cold/strategy/ofmr/features.py) and the model
contract must remain in the same order in Rust. Reordering the inputs without
retraining and parity validation changes model meaning.

## Signal and risk parameters

The shared parameter file is
[`trade.yaml`](../../uets_cold/strategy/ofmr/trade.yaml). Current checked-in
values include a 0.20 confidence threshold, long-only direction, volatility
scaled barriers (`barrier_multiplier: 0.3`), and a 10:1 reward/risk target
ratio. These are configuration values, not evidence that a trade is
profitable. Hot runtime settings and model path are read from the compiled
OFMR bundle/configuration; inspect those files before running a deployment.

The model and features require warm-up history. A `Hold` can mean the strategy
is still warming up or that the model did not signal an entry; check worker
status and logs before interpreting it.

## Data and validation

The feature builder consumes trade and order-book observations and produces
point-in-time state. The Python side uses the same feature source ordering for
the research state space and exports features to `Column_0..Column_14`.
Research folds must keep training and validation chronological and purge
examples whose forward label window overlaps the validation boundary.

Use the focused OFMR feature/model tests and the Rust worker tests after
changing input ordering, barriers, decision thresholds, or state recovery.
Python/Rust similarity is a testable implementation property; it does not
establish matching exchange fills or positive out-of-sample expectancy.

## Current limitations to keep visible

- The checked-in direction is long-only; a long-only result is sensitive to
  market direction.
- Research performance observations are historical and may reflect a
  particular data source, model, date range, and configuration. See the
  [strategy journal](./engineering_journal.md) and [engineering results](../system/result.md).
- Live order routing and local telemetry persistence should not be mistaken
  for a reconciled exchange account ledger. See the execution limitations in
  [`uets_hot/README.md`](../../uets_hot/README.md).
