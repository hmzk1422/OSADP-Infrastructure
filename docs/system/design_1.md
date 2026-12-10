# System Architecture 1: Repository Boundaries and Data Flow

This page explains the repository's main architectural boundary: Python
research/backtesting and the Rust live runtime are separate execution domains.
It also describes where memory controls and point-in-time feature alignment
exist, and where those guarantees are specific to one pipeline rather than
universal.

## The two execution domains

| Area | Primary role | What belongs here |
|---|---|---|
| [`uets_cold/`](../../uets_cold/) | Python research and backtesting | Research strategies, data preparation, feature engineering, labels, model training, diagnostics, and historical evaluation. This applies to research strategies throughout `uets_cold`; it does not mean every strategy uses the same loader or validation pipeline. |
| [`uets_hot/`](../../uets_hot/) | Rust execution runtime | The latency-sensitive runtime: live feeds, compiled strategy bundles, feature state, decisions, execution modes, workers, persistence, and runtime monitoring. A Python strategy folder is not automatically executable here; it needs a compiled hot-side implementation and registration. |
| [`uets_tools/`](../../uets_tools/) | Supporting libraries and pipelines | Reusable ingestion, LOB reconstruction, event merging, playback/execution, database, and operational components. This area contains both Python and Rust; selected Rust crates are used by the hot runtime. |
| [`uets_db/`](../../uets_db/) | Data and runtime artifacts | Local raw/normalized market data, matched data, captures, playback outputs, and runtime stores. The contents depend on which pipelines have been run. |
| [`sodom_backend/`](../../sodom_backend/) and [`sodom_frontend/`](../../sodom_frontend/) | Research and operations UI | A separate desktop/data-terminal application. It can present UETS data and launch supported research jobs; it is not the Rust exchange execution loop. |

“Cold” and “hot” describe where work runs, not two names for one strategy
implementation. Research code in `uets_cold` does not execute inside the
`uets_hot` worker. Their handoff is through data/model/configuration artifacts
and explicitly implemented parity paths. Some lower-level Rust libraries live
under `uets_tools` and are compiled into or used by the hot side; that is
library reuse, not Python execution in the live loop.

```mermaid
flowchart LR
  subgraph COLD["uets_cold — mostly Python research and backtesting"]
    CData["Historical data scans and preparation"]
    CFeatures["Strategy-specific features"]
    CLabels["Labels, training and evaluation"]
    CData --> CFeatures --> CLabels
  end

  subgraph HOT["uets_hot — mostly Rust live runtime"]
    HFeed["WebSocket feeds and REST book seed"]
    HMerge["Typed events, book state and canonical rows"]
    HWorker["Compiled feature computation and strategy decision"]
    HExecution["Execution policy and selected order backend"]
    HStore["Runtime state, telemetry and monitoring"]
    HFeed --> HMerge --> HWorker --> HExecution --> HStore
  end

  Artifacts["File/artifact boundary<br/>Parquet, replay captures, model and config files"]
  CLabels -->|"exports research artifacts"| Artifacts
  Artifacts -->|"loads explicit inputs"| HWorker
  HStore -->|"captures and runtime exports"| Artifacts
  Artifacts -->|"historical analysis inputs"| CData
```

The diagram intentionally has no direct Python-to-Rust function call. The
artifact arrows are not a claim that every strategy has a proven one-click
promotion path: each model, feature schema, configuration, and replay contract
must match the hot implementation.

## Cold-side data volume: bound the working set, then process

Large market datasets are a major RAM risk, so some research paths avoid
materializing the entire raw history at once. These controls are
pipeline-specific; they are not automatically applied to every script under
`uets_cold`.

### OFMR state-space build

The OFMR historical builder uses lazy Parquet/CSV scans, divides a session into
configured time chunks, and filters each chunk's raw inputs before eager
feature work. Each chunk includes an earlier warm-up interval so rolling
features can start with historical context; the output is trimmed back to that
chunk's requested interval. Recursive session context such as RSI is computed
continuously so it does not restart at every chunk boundary.

For each chunk, `_materialize_via_disk` sinks the cleaned lazy inputs to
temporary Parquet files and reads that chunk back for feature construction.
The completed state-space chunk is then written to Parquet and released before
the next chunk. See
[`ml_state_builder.py`](../../uets_cold/strategy/ofmr/ml_state_builder.py) and
the strategy's
[`ml_state_optimized.py`](../../uets_cold/strategy/ofmr/ml_state_optimized.py).

That is **chunked, disk-staged processing**, not a guarantee that the whole
pipeline can never run out of memory. The selected chunk is still read into
memory; disabling chunking explicitly loads a full session; and the current
orchestration collects the concatenated final state space. Chunking lowers
peak working-set pressure during raw-event feature construction, but does not
impose a hard process-memory ceiling.

### Other out-of-core paths

The online CryptoHFTData playback loader in
[`lazy_loader.py`](../../uets_tools/pipelines/uets_trades/src/playback_online/lazy_loader.py)
reads Parquet record batches and buffers a bounded batch of bars for a
purged-walk-forward consumer. The CryptoL2 reader in
[`runner.py`](../../uets_tools/pipelines/uets_trades/src/playback_online/runner.py)
also writes reduced bars to a disk-backed binary tape and exposes read-only
`numpy.memmap` views. Memory mapping lets the operating system page file
contents into the process address space as they are accessed; it is not the
same operation as Polars sinking a chunk to temporary Parquet.

Treat these as techniques used by named pipelines, not a universal promise for
all Python research code. Other strategy scripts may use eager Pandas or
Polars operations and need their own memory review.

## Lookahead control: where the timing guarantee actually lives

The important distinction is between **features available at decision time**
and **future outcomes used as training labels**. A negative shift is expected
in a forward-return label; it becomes leakage only if that future-derived
value, or a transform that depends on it, is admitted into the predictor
matrix.

### OFMR's cold feature boundary

For the OFMR state-space path, the feature table is lagged before it is
selected as model input. The dedicated
`_broadcast_bar_features_to_micro` step shifts micro features by one second,
lags bar-level features, forward-fills only previously known values, and uses
a backward as-of join. It also checks that the join inputs are sorted and have
unique timestamps, because a bad as-of alignment can silently attach a future
bar. The feature path is in
[`ml_state_builder.py`](../../uets_cold/strategy/ofmr/ml_state_builder.py);
the production feature selection is in
[`features.py`](../../uets_cold/strategy/ofmr/features.py).

The unlagged `execution_price` is carried separately from the model feature
columns so a simulated trade can use the contemporaneous price without
mistaking it for predictive information. The current OFMR production feature
list selects its named model inputs separately; forward outcomes belong in
the label/target path, not that feature list.

**So, for this OFMR cold path, yes:** the selected input features are intended
to be point-in-time lagged before they reach the model/strategy decision
function. The guarantee comes from the state-space construction and feature
selection, not merely from having a feature-builder/state-builder interface.
The Rust live interface similarly calls `ComputeFeatures` before
`StateBuilder`, but that separation alone does not prove causality: each
incremental feature implementation must use only events available so far.

There are two important scope limits:

1. This is not a repository-wide proof for every `uets_cold` experiment,
   notebook, or strategy. Some pipelines explicitly create forward-return or
   barrier labels. Audit each strategy's selected `X` columns and timestamp
   alignment separately; do not assume one OFMR safeguard applies everywhere.
2. The OFMR builder currently has lagging at more than one stage
   (`_shift_feature_dict`, macro-frame construction, and the final broadcast).
   That is a reason to test exact row-to-feature alignment and effective
   delay—not a reason to claim those inputs look ahead. This page documents
   the causal intent, not an assertion that every feature is shifted exactly
   once.

One specific caution: the OFMR research builder computes `vpin` using a bucket
size derived from **total session volume**, which is only known after the
session. The current 15-column production feature contract and default
orderflow model-input list exclude `vpin`, so this does not establish leakage
in those selected inputs. If `vpin` is added to a predictor set, its
full-session dependency must be removed or justified with a strictly
point-in-time alternative.

## Market-data and book-building pipelines

| Component | Responsibility | Further reading |
|---|---|---|
| `lob_builder` | Replays L2 snapshots and updates into full-depth books, validates sequence continuity, and can write checkpoints. The B-tree and hash-map variants make different performance/order-maintenance tradeoffs; neither makes the entire historical replay O(1). | [`lob_builder/README.md`](../../uets_tools/pipelines/lob_builder/README.md), [`lob_builder/DOCS.md`](../../uets_tools/pipelines/lob_builder/DOCS.md) |
| `event_merger` | Merges independently arriving trade and book events into a deterministic canonical event stream, maintains as-of book state, and exposes matched timeframe reconstruction. | [`event_merger/README.md`](../../uets_tools/pipelines/event_merger/README.md) |
| CryptoL2 ingestion | Acquires and organizes historical provider data for downstream reconstruction and research. | [`CryptoL2/main.py`](../../uets_tools/pipelines/ingestion/CryptoL2/main.py), [historical ingestion notes](../legacy/ingestion.md) |
| `uets_trades` | Provides playback/evaluation and execution/accounting components; see its documented mode boundaries rather than assuming it is identical to every hot-worker simulation path. | [`uets_trades/README.md`](../../uets_tools/pipelines/uets_trades/README.md) |

### B-tree versus hash-map lookup

The `lob_builder` B-tree variant stores price levels in sorted maps. Lookup,
insertion, and removal are `O(log L)` for `L` active levels, while ordered
best-price and top-of-book traversal are straightforward. The hash-map
variant makes price-level map operations **O(1) expected**, not guaranteed
worst-case O(1); its auxiliary heaps also have their own costs. A single
exchange event can contain multiple level updates, so total event work scales
with the number of updates in that event. Full replay must still process the
historical events in sequence.

The current Python orchestrator documents the B-tree CLI as its target. Check
the selected binary/variant before attributing hash-map complexity to a
particular ingestion run. See
[`run_lob.py`](../../uets_tools/pipelines/lob_builder/orchestrator/run_lob.py)
and the variant notes in the
[`lob_builder README`](../../uets_tools/pipelines/lob_builder/README.md).

## Hot-side live path

At a high level, the latency-sensitive Rust path is:

```text
exchange WebSockets + REST book seed
        ↓
typed trade/depth events → ordering, sequence validation and book updates
        ↓
canonical market rows ──→ optional capture/replay files
        ↓
feature computation → compiled strategy decision → execution policy
        ↓
simulated, testnet, or configured live order backend
        ↓
runtime state, telemetry and monitoring
```

The capture implementation is in
[`live.rs`](../../uets_hot/executor/connectors/binance/websocket/live.rs).
Workers communicate through the Rust UDS framing in
[`socket.rs`](../../uets_hot/worker/socket.rs). The compiled strategy
interface and supported bundles are described in the
[`uets_hot strategy README`](../../uets_hot/strategy/README.md) and
[`uets_hot README`](../../uets_hot/README.md).

The division is intentional: Python is productive for research, model
experiments, and large historical transformations; Rust owns the live
event/decision path where predictable state and lower runtime overhead matter.
This is a design goal, not a claim that every operation is allocation-free or
that a lower-latency language makes the strategy profitable.

## SODOM and the operator surface

SODOM's React/Tauri frontend talks to its Python backend over loopback HTTP.
The backend can discover supported strategies and launch research-related
jobs, while the UETS Rust runtime remains responsible for its own feed,
workers, and execution mode. See
[`sodom_backend/INTEGRATION.md`](../../sodom_backend/INTEGRATION.md).

## Read next

- [Execution modes, strategy parity, and playback](./design_2.md)
- [Unix sockets, capture, and performance design](./design_3.md)
- [UETS implementation notes (legacy reference)](../legacy/uets.md)
