# Rules and Semantics

These are repository conventions inferred from the current implementations and
tests. They describe the intended contracts; they are not all enforced by an
automated linter.

## Architecture boundaries

- Keep live execution in `uets_hot/` and research/data analysis in
  `uets_cold/`. Shared ingestion, playback, database, and execution components
  belong under `uets_tools/` or their owning Rust crate.
- A Rust strategy bundle supplies feature computation and a decision builder.
  Keep exchange access, sockets, order routing, persistence, and worker
  lifecycle in the runtime, not in strategy decision logic.
- Only strategies compiled and registered by
  [`uets_hot/strategy/mod.rs`](../../uets_hot/strategy/mod.rs) are runnable in
  the Rust CLI. A folder on disk alone does not make a strategy executable.

## Causality and research integrity

- Features used at time `t` may use current and prior observations only. Keep
  forward returns, labels, and outcomes out of feature fitting and regime
  assignment.
- Fit scalers, encoders, thresholds, and models only on the training portion of
  a chronological split. Purge training examples whose label horizon overlaps
  validation.
- Preserve event timestamps, ordering, and source semantics. When merging
  streams, define tie ordering and duplicate handling rather than relying on
  incidental file order.
- Treat parity as a measured property: compare feature values, decisions, and
  positions over the same inputs. Passing parity tests does not establish
  profitability or realistic exchange fills.

## Runtime and execution safety

- `live-test` uses live public market data with simulated orders. `playback`
  uses recorded market data with the worker's simulated execution path.
  `testnet` and `live-trade` require explicit exchange routing and credentials;
  `live-trade` additionally requires `allow_live_trading: true`.
- Do not silently downgrade an invalid setting, missing model, stale feed, or
  unsupported input into a success-shaped result. Fail with a useful error or
  expose the unavailable state.
- Keep each strategy/asset instance's rolling features, position, and account
  state isolated. Preserve recovery state when restarting an existing session;
  do not infer missing position data.
- The live worker transport uses Unix-domain sockets. On Windows, run those
  commands in the repository's Linux Docker environment rather than assuming
  native Windows socket support.

## Change and validation checklist

1. Identify the owning component before changing behavior.
2. Keep the strategy's public inputs and parameter names consistent between
   research and live implementations where parity is intended.
3. Add a focused regression/parity test for changed behavior.
4. Run the smallest relevant test first; run the workspace checks when a shared
   Rust contract or runtime path changes.
5. Update the component README and the linked technical page when behavior,
   configuration, or command syntax changes.

Useful entry points:

- [UETS runtime commands and modes](../../uets_hot/README.md)
- [Strategy bundle contract](../../uets_hot/strategy/README.md)
- [Trading and playback library](../../uets_tools/pipelines/uets_trades/README.md)
- [Python requirements](../../requirements.txt)
