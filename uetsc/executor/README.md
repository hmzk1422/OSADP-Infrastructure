# Research execution adapters

The shared live executor and strategy workers are in `uetsh/executor/`.
Research-side execution and backtest adapters live here only when they are
specific to offline evaluation; they must not implement a second live order
router.

Strategy interfaces and parameter-selection rules are documented in
[`../strategy/README.md`](../strategy/README.md). Live strategy bundles and
their shared runner are documented in
[`../../uetsh/strategy/README.md`](../../uetsh/strategy/README.md).
