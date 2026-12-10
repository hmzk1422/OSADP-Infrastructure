# Event Merger

The event-merger pipeline converts trade and order-book events into a
deterministically ordered, canonical market-data stream. It separates event
ordering and book-state reconstruction from exchange-specific networking and
from strategy feature computation.

## Components

- [`live/`](./live/) is the Rust `stream_handler` crate used by the live capture
  path. The caller parses exchange wire messages into typed `MarketEvent`
  values; the crate reorders events, maintains book state, and writes canonical
  rows.
- [`live/src/event_merger/`](./live/src/event_merger/) contains the typed event
  model, reorder buffer, order book, state machine, and row writer.
- [`live/src/matched/`](./live/src/matched/) reconstructs timeframe bars from
  canonical event rows.
- [`matched/`](./matched/) contains the Python historical reconstruction and
  matched-data orchestration.
- [`merger/`](./merger/) contains the historical Rust Parquet replay and
  columnar-output implementation.

## Live ordering and book validity

Trade and depth streams arrive independently. `ReorderBuffer` orders by event
time, source priority (book before trade), source-local sequence, then arrival
order as a deterministic tie-break. The crate exposes a 200 ms default
lateness constant; the pending queue also has a configured capacity. Events
that arrive too late
or after the capacity is reached are counted and dropped rather than emitted
out of order or allowed to grow memory without bound.

The book must be seeded from a complete snapshot before its state is trusted.
Depth updates are checked for sequence continuity; a detected gap marks the
book stale and requires reseeding. The merger keeps absent fields distinct
from numeric zero in its canonical schema.

The crate's live event model is intentionally independent of WebSocket,
Parquet, and JSON libraries. The caller owns those I/O and parsing
responsibilities. The live crate documents a 128-column schema compatible
with the historical merger and a matching ordering key, while noting that
some fields have no live source and therefore remain empty rather than being
set to zero. The implementations are separate; see
[`live/src/lib.rs`](./live/src/lib.rs) for the exact parity boundaries.

## Related pipeline

[`lob_builder`](../lob_builder/README.md) focuses on reconstructing L2 books
from snapshot/update datasets and producing checkpoints. `event_merger`
combines book and trade events into canonical rows and matched timeframes.
They share book-reconstruction concerns but are not interchangeable tools.

## Build and tests

From the repository root:

```bash
cargo test --manifest-path uets_tools/pipelines/event_merger/live/Cargo.toml
```
