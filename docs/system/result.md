# Engineering Results

This page separates source-supported telemetry from historical notes. The
numbers below were recorded in
[`docs/trade_journal.md`](../trade_journal.md); the repository does not include
the original machine details, raw samples, or a repeatable benchmark harness
for those observations. Treat them as developer-reported results, not
independently reproduced performance guarantees.

## Historical strategy/runtime observations

| Observation in the journal | Recorded value | Qualification |
|---|---:|---|
| OFMR resource use per instance after a later optimization | About 1.2–1.6% CPU and 15 MB memory | Journal says this was an average, but does not state host, sampling window, build mode, or workload. |
| Earlier OFMR memory use | More than 100 MB | Historical comparison; exact version and measurement conditions are not specified. |
| Python/Rust strategy comparison | MAE around 0.19 R ± 0.08 R and positive correlation | The journal says directional structure was preserved but notes remaining implementation differences. |
| OFMR research expectancy after feature/data changes | Roughly 0.30–0.40 R per trade | Recorded research observation; not a forward-performance guarantee. |
| OFMR cross-asset observation | BTC-trained model had 33.33% win rate on BTC and an average 16% across nine other assets | A dated journal observation, not a controlled universal result. |

See the entries in the linked journal for context. Do not mix these historical
research observations with current runtime telemetry without reproducing the
same method and conditions.

## Measurements currently exposed by the runtime

UETS records process resource and strategy-compute telemetry. Depending on the
runtime path, the monitor includes worker RSS/CPU, compute observations, and
latency summaries such as mean, p95, and p99. The histogram implementation is
in [`uets_hot/aggregator/latency.rs`](../../uets_hot/aggregator/latency.rs).

The monitor can also show an arithmetic multi-worker projection. It is a
capacity estimate from observed workers, not proof that the same average will
hold at a larger worker count. RSS can include shared pages, and summed CPU
may exceed 100% on a multicore machine.

## Reproducible benchmark checklist

For a result that can be compared over time, record:

1. Commit and build profile.
2. Host/VM type, vCPU, RAM, OS, container limits, and storage.
3. Strategy, symbol, mode, number of workers, and source/data interval.
4. Warm-up duration and measurement duration.
5. Per-worker and total RSS/CPU, number of observations, and latency
   mean/p50/p95/p99.
6. Whether data gaps, reconnects, dropped rows, or replay completion occurred.
7. Test command, full logs, and the raw telemetry/output artifacts.

Without those details, values are useful investigative notes, not production
capacity claims.
