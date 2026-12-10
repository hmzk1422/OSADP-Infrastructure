# System Architecture 3: IPC, Replay, and Performance

## Unix-domain socket topology

The live runner uses Unix-domain sockets to separate market capture from
strategy workers. The capture process sends length-prefixed feature frames to
strategy sockets; workers decode a frame and update their own strategy state.
The monitor and GUI telemetry use separate channels.

The worker socket protocol begins with a 4-byte little-endian payload length,
followed by the encoded row. Socket listeners use read timeouts to service
worker heartbeats. Socket ownership checks prevent a new process from
overwriting a path owned by a live worker.

These runtime sockets are Unix-only. On Windows, run the live and replay
services in the Linux container defined by
[`docker-compose.dev.yml`](../../docker-compose.dev.yml).

## Capture and replay

The capture pipeline consumes Binance aggregate trades and diff-depth updates.
It seeds the depth book from REST, merges events through a reorder buffer, and
emits canonical rows. A recording is a timestamped JSONL file under
`uets_db/live_capture/` by default.

When live fan-out is enabled, capture uses a bounded queue. If strategy
consumers cannot keep up, the pipeline fails rather than silently dropping
market data and producing a misleadingly complete replay. Playback reads the
same canonical row shape and writes the same strategy frames to the worker
sockets. A configurable warm-up period lets feature state initialize before
new replay rows can cause decisions.

Important source files:

- Capture and order-book merge:
  [`uets_hot/executor/connectors/binance/websocket/live.rs`](../../uets_hot/executor/connectors/binance/websocket/live.rs)
- Replay feed:
  [`uets_hot/executor/replay.rs`](../../uets_hot/executor/replay.rs)
- Worker socket framing:
  [`uets_hot/worker/socket.rs`](../../uets_hot/worker/socket.rs)

## State and hot-path efficiency

- Rolling strategy features use fixed-capacity trailing windows. A window
  update is amortized O(1), with no growth after its capacity is filled.
- Latency telemetry records observations into fixed log-spaced atomic
  histogram buckets. Percentiles are calculated from a snapshot off the hot
  path; the code does not sort a concurrently mutated ring buffer.
- Feed and strategy workers are isolated processes. The supervisor monitors
  child health, restarts failed children with bounded backoff, and cleans up
  owned sockets.
- Playback state is written under its own database root so replay results are
  not mistaken for live-test/live-trade records.

These choices bound state and reduce interference between workers, but do not
guarantee a specific throughput or latency. Results depend on the host,
container limits, symbol activity, strategy, replay speed, and storage.

## Measure instead of extrapolating

Record the build mode, CPU/memory limits, symbol and strategy count, test
duration, sample count, and observed percentiles when reporting performance.
The monitor's multi-worker projection is an estimate based on sampled worker
averages, not a measurement of a running 100-worker deployment. See
[Engineering Results](./result.md) for the available reported figures and
their caveats.
