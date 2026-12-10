# Research execution adapters

The shared live executor and strategy workers are in `uets_hot/executor/`.
Research-side execution and backtest adapters live here only when they are
specific to offline evaluation; they must not implement a second live order
router.

Strategy interfaces and parameter-selection rules are documented in
[`../strategy/README.md`](../strategy/README.md). Live strategy bundles and
their shared runner are documented in
[`../../uets_hot/strategy/README.md`](../../uets_hot/strategy/README.md).
