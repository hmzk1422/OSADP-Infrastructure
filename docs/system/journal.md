# Engineering Journal and AWS Operations Notes

This page consolidates engineering issues already recorded in
[`docs/dev_journal.md`](../dev_journal.md) and implementation facts in the
deployment scripts. It does not claim a particular AWS instance, region, or
production run unless a dated entry below says so.

## 23 August 2026 — Python/Rust strategy consistency

The development journal records concern that a Python research implementation
and Rust execution implementation could drift. The proposed checks were to
compare long/short behavior and run the same walk-forward inputs through both
implementations, measuring correlation and mean absolute error. The journal
reports positive directional correlation with an average deviation around
0.19 R ± 0.08 R and says the remaining differences still required
investigation.

## September 2026 — timing and connection failures

The journal documents two live-paper concerns:

- Wall-clock skew can distort cross-process event ordering and dashboard
  comparisons. Use a common event-time reference for correlation and monotonic
  clocks for elapsed durations.
- Stale market/execution state after network loss can cause invalid decisions
  or a burst of actions after reconnect. A safe runtime needs explicit
  staleness detection and must not resume trading until state is re-established.

The current capture implementation includes source-staleness checks, reseeding,
and Binance-to-Bybit failover. These code paths should still be exercised under
the intended deployment conditions; their presence alone is not evidence that
every outage scenario is safe.

## Data scale and memory

The development notes describe memory pressure when processing long, raw L2
history. The design moved toward Parquet datasets, projection of required
columns, bounded batches, and persistent feature context. Recursive features
can drift if a chunk boundary resets their state, so chunked and unchunked
outputs need parity checks before a result is trusted.

## AWS deployment features in the repository

The VPS installer and systemd units configure the UETS user, services, restart
behavior, and optional S3 archival. The archive scripts use an EC2 IAM
instance profile rather than embedding access keys. The archival path creates
and verifies a checkpoint, uploads it, downloads/checksums it, and verifies a
separate restore; see [`deploy/`](../../deploy/) and
[`uets_hot/README.md`](../../uets_hot/README.md).

These are documented implementation capabilities, not a record of measured
AWS uptime, cost, recovery time, or successful production trading. Add a dated
deployment entry with instance type, region, commit, workload, duration,
resource samples, failures, recovery actions, and archival verification when
those measurements are available.
