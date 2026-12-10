# SODOM ↔ UETS integration notes

This document records what was inspected, what SODOM uses, and the changes that
would have to happen **outside** `sodom_frontend/` and `sodom_backend/` to close
the remaining gaps. SODOM makes none of those changes: UETS is read-only for
this task, and no root-level Cargo/workspace/package configuration was touched.

---

## 1. What exists (verified)

### 1.1 Parquet datasets — `uets_db/ingest_parquet/BTCUSDT/`

| kind | layout | schema (actual) | coverage | used for |
|---|---|---|---|---|
| `aggTrades` | `YYYY-MM-DD.parquet` | `agg_trade_id i64, price f64, quantity f64, first_trade_id i64, last_trade_id i64, transact_time i64 (ms), is_buyer_maker bool` | 2025-06-28 → 2026-09-02, 432 files | candles, footprint, inspector |
| `orderbook` | `YYYY-MM-DD/HH.parquet` (zstd) | `received_time i64 (ns), event_time i64 (ms), transaction_time i64 (ms), symbol str, event_type str ('snapshot'\|'update'), first_update_id i64, final_update_id i64, prev_final_update_id i64, last_update_id i64, side str ('bid'\|'ask'), price str, quantity str` | 2025-06-28 → 2026-09-01, 426 days | catalog + LOB source (see §3.2) |
| `bookDepth` | `YYYY-MM-DD.parquet` | `timestamp i64 (ms), percentage i64 (-5..5), depth f64, notional f64` | 2025-06-28 → 2026-09-01 | depth profile endpoint |
| `snapshots/book_state` | `YYYY-MM-DD/HH.parquet` | `event_time i64 (ms)` + 20 `best_*`/`bid_price_N`/`bid_qty_N`/`ask_*` columns | 2026-04-05 20:00–22:59 only | 20-level book for the chart |
| `merged` | `YYYY-MM-DD/HH.parquet` | 20-level ladder + `agg_trade_*` + `bd_depth_*`/`bd_notional_*`, row-tagged `event_type ∈ {TRADE, LOB, DEPTH}` | 2026-04-05 20:59 only | richer trade/book source |

Notes verified against the files:

* Timestamps are UTC. `aggTrades.transact_time`, `bookDepth.timestamp`,
  `orderbook.event_time`, `book_state.event_time` and `merged.timestamp` are
  **milliseconds**; `orderbook.received_time` is **nanoseconds**.
* Order-book price/quantity are **strings** in the raw L2 dataset; `merged` and
  `book_state` are floats.
* The 2025-06-28 05:00 hour contains duplicated update rows, so no candle code may
  assume uniqueness. SODOM aggregates with `numpy` grouping; duplicates are
  reported through record counts, never silently dropped.
* `orderbook` hours exist for 426 of 431 days; 5 days are missing and the Data
  view lists missing calendar days explicitly.
* Aggressor side is available only through `is_buyer_maker` (`true` ⇒ seller was
  the aggressor). UETS uses the same convention in
  `uets_hot/strategy/ofmr/feature.rs` (`signed_amount = -amount` when buyer is maker).

### 1.2 Order-book reconstruction

UETS already owns L2 replay:

* `uets_tools/target/debug/lob_replay.exe` — CLI `columnar --input <hour.parquet>
  --output <out.parquet> --tick-size <f> --levels <n> --snapshot-policy
  every_event [--warm-start]`. Emits one row per valid exchange event with the
  reconstructed top-N book.
* `uets_tools/pipelines/event_merger/matched/normalize_orderbook_ids.py`
  documents the update-ID continuity rules (`prev_final_update_id`,
  `first_update_id`, `final_update_id`) and the false-gap problem.
* `uets_tools/pipelines/event_merger/matched/lob.py` drives the binary from Python.

SODOM therefore **reads precomputed book states** and can invoke the same binary
(`sodom_backend/lob.py::reconstruct_hour`, `POST`-free admin path) rather than
re-implementing replay. SODOM does not write a second LOB engine.

### 1.3 UETS_DB (RocksDB)

`uets_tools/pipelines/uets_db/src/store.rs`:

* One RocksDB instance, **default column family**, four prefix namespaces:
  `trades/`, `portfolio/`, `metadata/`, `telemetry/`.
* Values are **bincode** (`schema.rs`): `TradeRecord`, `SessionMeta`,
  `SessionSummary`, `TelemetryRecord`, `PortfolioRecord`.
* Metadata keys: `session|<id>`, plus a summary key and `schema_version`.
* Session layout on disk: `uets_db/live_db/<YYYY-MM-DD>/{trades,portfolio,telemetry}/<strategy@asset>`,
  plus `uets_db/live_control/live_*.{active,instances.yaml}`.

SODOM decodes these stores through `sodom_backend/db_reader`
(`sodom_db_reader`), a standalone crate in its own workspace. It opens each
RocksDB **read-only** (`DB::open_for_read_only`), so a running UETS writer keeps
its lock, iterates keys by namespace, and bincode-decodes only the sampled rows.
The record structs are the real `uets_db` types (no duplicated schema); counts
cover the whole store, while records are evenly sampled for the API.

Build: `cargo build --release --manifest-path sodom_backend/db_reader/Cargo.toml`
(the binary is also found under `uets_hot/target/release/` when a shared
`CARGO_TARGET_DIR` was used). `SODOM_DB_READER` overrides the path.

### 1.4 Playback artifacts — `uets_db/playback/<run_id>/`

Verified files: `summary.json` (run_id, method, source, strategy, paths, metrics,
created_at_utc), `metrics.csv`/`metrics.json`, `report.txt`, and equity paths.
Current runners write `equity_paths.json`; older runs have `equity_paths.csv`.
SODOM reads both. OFMR runs now also persist `timeline.jsonl` — the engine's own
one-row-per-bar output (`fold`, `timestamp_ms`, `price`, `position`,
`risk_fraction`) — so a run has a real market timeline. Older runs have no
timeline and remain results-only; that is reported per run, never fabricated.

### 1.5 Execution entry points

| tool | invocation | notes |
|---|---|---|
| UETSH | `cargo run -p uets --bin dev_test -- run <strategy>@pwf\|mc\|cpcv` | reads `uets_hot/config/execution_<method>.yaml`; no CLI overrides for folds/seed |
| UETSC research | `python -m uets_tools.pipelines.uets_trades.src.playback_online --config <yaml> --method pwf\|mc\|cpcv --strategy <s> --symbol <s>` | config path is a real CLI argument |
| OFMR PWF pool (Rust strategy scoring) | `python -m …playback_online.ofmr_pool_pwf --config … --assets … --folds N --seed S --max-rss-gib G --output …` | writes the same artifact set; has a real memory budget |

Config keys the canonical path actually reads: `n_splits`, `n_test_splits`,
`purge_bars`, `n_bootstrap`, `max_paths`, `max_abs_correlation`, `max_bars`,
`synthetic.seed`, `workers`, `source`, `cryptol2{,_offline}.root/symbol/path_glob`,
`remote_uets_db.start_date/end_date`. `embargo_bars` exists only on an unused
`CPCVRunner` class and is therefore **not** exposed by SODOM.

SODOM generates its own config in `sodom_backend/.state/experiments/<id>/config.yaml`
and passes it with `--config`, so UETS' own YAML is never modified.

---

## 2. What SODOM does

* Reads parquet with `pyarrow` only for the requested window (day/hour files),
  never whole datasets.
* Serves candles, footprint (aggressor-classified), depth profile, 20-level book,
  raw records, playbacks, sessions, strategies, experiments and system status.
* Launches research through the existing engine using a generated config and
  records strategy id/version/hash, config SHA-256, range, seed and memory budget.
* Archives strategies instead of deleting them; every experiment retains the
  strategy version it ran.

## 3. Gaps and the changes required outside SODOM

§3.1–3.3 (reader, LOB replay, playback timeline) are implemented in this tree.
The remaining items are required changes in UETS or at the repository root.

### 3.1 Read live-session trades and portfolio records — implemented

`sodom_backend/db_reader` is a standalone crate (its own empty `[workspace]`), so
no root Cargo file changed. It depends on `uets_tools/pipelines/uets_db` by path
and prints JSON for a day (optionally filtered by instance), sampling records and
reporting per-store errors.

Verified on the real store: 2026-12-02 has 309 trades, 448,084 portfolio
snapshots and 45,560 telemetry samples; 2026-12-03 has 198 / 202,614 / 20,563.
A full day decodes in ~0.7 s, read-only, so a live writer is not blocked.
Endpoints: `/api/sessions`, `/api/sessions/{day}`,
`/api/sessions/{day}/trades`.

### 3.2 Reconstruct the book for arbitrary historical hours — implemented

`sodom_backend/lob.py::_replay_orderbook` reconstructs the top-20 book from the
raw `orderbook` diff stream when no `book_state`/`merged` row exists. It pushes
the timestamp bound into the Parquet scan, keeps the last absolute quantity per
(price, side) from the UTC hour start to the requested instant, and caches the
result per (hour file, second). The response is labelled
`origin: orderbook-replay`, carries the hour file, applied-event count, spread,
mid, `warm_start` and `continuity_verified: false` — it does not pretend to be a
continuity-checked `lob_replay` book. Cold cost is ~1.3 s for a 4.4M-row hour;
cached lookups are ~50 ms. `book_state`/`merged` remain preferred when present.

### 3.3 Playback timelines for replay — timeline persisted; runtime DB still open

OFMR playback now writes `timeline.jsonl` (the Rust engine's own per-bar rows)
next to `summary.json`, and SODOM reads `equity_paths.json`/`.csv` plus the
timeline. This gives the exact timestamps, simulated prices and position changes
for every fold, so the results view can show a real window instead of aggregates
only.

**Playback is a mode (implemented):** `mode: playback` in
`uets_hot/config/execution_*.yaml` now runs the live supervisor
(`run_live_system`), spawning the same workers as `live-test` and a `replay`
feed that publishes recorded canonical rows to the same strategy sockets
(`uets_hot/executor/replay.rs`). Simulated fills are the live-test path, and
the workers write `playback_db/<day>/{trades,portfolio}` (a separate root, so a
replay never resumes or pollutes a live session). The recording is selected by
`playback.replay.path` or the newest `<SYMBOL>_*.jsonl` under
`playback.replay.capture_dir`. Research selectors (`strategy@pwf|mc|cpcv`) and
the `dev_test playback` subcommand still run the offline research runner.
The replay feed supports recorded captures, not the parquet/remote sources of
the research runner, and is Linux/UDS-only; it was compile- and unit-tested on
this Windows host, not run end to end.

### 3.4 Live capture as a chart source

**Need:** live sessions on the chart.

**Status:** captures now exist (e.g. `BTCUSDT_20261202_211217.jsonl`, ~1.1 GB),
but the writer (`event_merger/jsonl.rs`) emits 128-column canonical rows whose
field order is defined in Rust (`FIELD_COUNT`). A `live_capture` reader must pin
that column map before it can be presented as candles; none is implemented, so
this source is not advertised.

### 3.5 Parameter overrides for the pure-Rust research path

**Need:** choose folds/seed for `cargo run … run <strategy>@cpcv` directly.

**Why not done:** the Rust executor takes no parameter flags; values come from
`uets_hot/config/execution_<method>.yaml`.

**Proposed:** add `--config <path>` to `dev_test run`, or accept the SODOM-generated
config. Until then SODOM routes parameterised runs through the canonical Python
orchestrator (which does accept `--config`) and reports the runner name on every
experiment record.

### 3.6 Footprint tick size

`BTCUSDT` tick is `0.1` on the exchange and the L2 pipeline normalises to
`1/100`; `merged`/`book_state` use float prices. SODOM derives the footprint tick
from the last close (10 USD for >1000 prices). Expose the instrument tick from
`uets_cold/config/platform.json` to remove the heuristic.

### 3.7 Root configuration

No root file was changed. If SODOM is later added to the root workspace,
`Cargo.toml` would need `sodom_frontend/src-tauri` (or an exclusion) — deliberately
left to the repository owner.
