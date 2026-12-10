# Commands:
cargo check            : compiles the crate
cargo test             : runs all tests
cargo run --bin dev_test -- help         : prints help
cargo run --bin dev_test -- market [symbol] [datatype]     : symbol, datatype (aggTrade|depth@100ms|...)
cargo run --bin dev_test -- depth [symbol]     : symbol
cargo run --bin dev_test -- kline [symbol]     : symbol
cargo run --bin dev_test -- ticker [symbol]     : symbol
cargo run --bin dev_test -- all-tickers     : none
cargo run --bin dev_test -- multi [symbols...]     : one or more symbols
cargo run --bin dev_test -- record [args...]     : record args
cargo run --bin dev_test -- monitor [symbol]     : symbol
cargo run --bin dev_test -- diag [symbol] [dir]     : symbol, output dir
cargo run --bin dev_test -- strategies [name]     : strategy name (optional)
cargo run --bin dev_test -- strategy <name> <symbol>     : strategy name, symbol (ofmr btc, ofmr eth, ...)
cargo run --release --bin dev_test -- run [<strategy>@<asset> ...] : launch the TUI and isolated workers
cargo run --bin dev_test -- playback          : run offline research playback (reports only)
cargo run --bin dev_test -- playback --folds <symbol> ... : OFMR purged walk-forward folds over merged Parquet (playback data source)
cargo run --bin dev_test -- replay <symbol> <strategy>@<asset> ... : replay a recording into strategy sockets (mode: playback)
cargo run --release --bin dev_test -- run <strategy>@pwf|rpwf|mc|cpcv ... : run offline research jobs
cargo run --bin dev_test -- user-stream     : none (needs API key)
cargo run --bin dev_test -- user-stream-ws     : none (needs API key)
docker compose -f docker-compose.dev.yml --profile live run --rm uets-live

From the repository root, start multiple live market-data/OFMR monitor
instances with:

```sh
cargo run --release --manifest-path uets_hot/Cargo.toml --bin dev_test -- run ofmr@btcusdt ofmr@ethusdt
```

The terminal monitor owns strategy lifecycle and uses Unix-domain sockets.
Press `a` and enter an instance such as `ofmr@solusdt` to add it disabled;
select it with `j`/`k`, then press `e` to enable or disable it. Press `x` to
delete a disabled instance only, `Enter` to inspect it, `Esc` for aggregate,
and `q` to stop all workers and quit. You can also start with no instances:

```sh
cargo run --release --manifest-path uets_hot/Cargo.toml --bin dev_test -- run
```

Worker and feed stderr/stdout are separated into `logs/uets_hot/strategy_<strategy>_<asset>.log`
and `logs/uets_hot/feed_<asset>.log`; each process start overwrites its own file.
The GUI displays stale telemetry and process failures with a pointer to the
relevant log. On Windows, use the Linux Docker profile documented in
`docs/system_design/uets_hot.md`.

The live capture uses Binance as the primary market-data source and Bybit V5
linear as its single fallback. Bybit order-book and trade messages are
normalized into the same event-merger schema. If the active order book stops
updating for 10 seconds, UETS switches sources, clears buffered events from the
old feed, and reseeds from the selected exchange's REST order book before
strategy rows can resume. If both feeds stop producing updates, capture exits
with an error rather than continuing on stale data. This is fixed
Binance-to-Bybit failover; it does not rank multiple alternatives by measured
latency.

For a Linux VPS, use `bash restart_uets.sh ofmr@btcusdt` from the extracted
bundle root to restart after unexpected top-level exits. It records stderr and
restart decisions in `logs/uets_hot/watchdog.log`; the UETS UI remains attached to
the terminal. The watchdog passes `--reuse-rocksdb` on each launch, which
reuses the persisted session ID and its per-strategy trade/portfolio RocksDB
directories. OFMR workers restore their persisted account, open position,
order quantity, barrier levels, and latest market mark from those databases;
cash and unrealized PnL therefore survive an unexpected process restart. If
recovery state is missing while old portfolio/trade records exist, the worker
fails closed rather than silently resetting the account. Older sessions
created before account recovery was added need an intentional fresh session;
their records do not contain enough information to safely reconstruct an open
position. Pressing `q` exits normally, stops the watchdog, and retires the
current-session marker so a later watchdog launch starts a fresh session; the
old database files are retained. A new ordinary `uets run` (without the reuse
flag) also creates a fresh session.

The watchdog prevents duplicate supervisors with a lock, records the runner PID,
and isolates each run in its own process group. If the runner crashes, the
watchdog stops any surviving worker/feed children before relaunching, avoiding
stale processes holding RocksDB locks or continuing an old feed. It reports
nonzero exits including likely OOM kills (and cgroup OOM counters when
available). By default it keeps retrying indefinitely, doubling the delay up
to 300 seconds, and resets the delay after a stable run. Set
`UETS_MAX_RESTARTS` to a positive integer to opt into a finite retry limit;
`UETS_RESTART_DELAY_SECONDS`, `UETS_MAX_RESTART_DELAY_SECONDS`, and
`UETS_STABLE_SECONDS` control backoff and reset behavior. systemd is configured
without a start-rate limit so it can relaunch the watchdog if the watchdog
process itself is killed.

For telemetry backup, set `AWS_ARCHIVE_URI`, `AWS_REGION`, and
`UETS_LIVE_DB`, then run `./cloud.sh [SESSION_ID]`. The binary creates a
consistent checkpoint through the RocksDB handle already open in UETS, verifies
that it reopens, uploads a compressed copy to S3 Glacier Instant Retrieval,
downloads and checksums it, then verifies a separate restore. The live database
is never removed. See [VPS_SERVER_SETUP.md](../VPS_SERVER_SETUP.md) for the
daily systemd timer and IAM requirements. The Linux Docker OOM supervisor
fixture is `unit-tests/production_check/crash_recovery_test.sh`.

## Runtime cost and scaling

The aggregate monitor reports summed RSS and CPU across workers with current
samples, plus an arithmetic 100-worker projection from the sampled per-worker
mean. This projection assumes independent workers with the same workload; it is
a capacity estimate, not a measurement of 100 workers. RSS is resident memory
per worker and may count shared pages more than once. CPU is sampled process
CPU as a percentage of one core, so summed CPU can exceed 100% on a multicore
host. The worker's `Strategy ms` is its latest compute observation; use latency
p95/p99 over the rolling histogram to describe typical and tail strategy time.
For a defensible capacity claim, report the host/container limits, build mode,
strategy and feed workload, sample duration, worker count, and observed totals
alongside the projection.

## Linux VPS executable

The Linux CI job publishes a release-mode x86_64 bundle built on Amazon Linux
2023 named `uets-linux-x86_64-amazonlinux2023`. Download
`uets-linux-x86_64.tar.gz` from the successful workflow run's artifacts and
extract it on the VPS. The archive contains
`bin/uets_hot`, execution defaults under `uets_hot/config/`, the OFMR trade preset
under `uets_hot/strategy/ofmr/trade.yaml`, and the OFMR model file.
Run it from the extracted directory so runtime data, logs, sockets, and the
live database are stored there:

```sh
tar -xzf uets-linux-x86_64.tar.gz
cd uets-linux-x86_64
./bin/uets_hot run ofmr@btcusdt
```

Edit `uets_hot/config/execution.yaml` and
`uets_hot/strategy/ofmr/trade.yaml` on the VPS; the binary reads them at startup,
so restart the relevant process after changing a file. Set `UETS_HOME` to the deployment directory when launching from another
working directory. `UETS_EXECUTION_CONFIG` and `OFMR_SETTINGS_PATH` can point
to alternate YAML files. The bundle changes the default execution mode to
`live-test` (real-time public data, simulated orders); set `testnet` or
`live-trade` explicitly to route orders. Keep API credentials in environment
variables, not in the bundle.

The artifact targets Linux x86_64 and Amazon Linux 2023's glibc baseline. A
native executable avoids installing Rust/Cargo and Cargo's build-time memory
use on the VPS. It does not remove UETS runtime processes: the live dashboard
still starts feed and strategy workers, so measure RSS under the intended
workload before assuming a 1 GB host is sufficient.

Each `run` also records one-second telemetry snapshots in the day's RocksDB at
`uets_db/live_db/YYYY-MM-DD/telemetry/`. A snapshot contains total RSS and
CPU across running strategy worker processes (feed-process overhead is not
included), per-connection readings, and cumulative
strategy-compute latency sum, observation count, arithmetic mean, p95, and p99
since each worker started. It also stores Binance Futures public API ping RTT
and order-acknowledgement RTT summaries per connection. Public ping RTT is
sampled every 10 seconds without submitting an order; order-ack RTT measures
the REST order request/response and is only available in `testnet` or
`live-trade` mode (it is unavailable in `live-test`, where orders are simulated).
The RTT means and p95s use each worker's most recent 300 successful samples.
RAM and CPU are point-in-time samples; strategy-latency stats cover all
observations accumulated by each worker. Inspect
the latest samples with:

```sh
cargo run --manifest-path uets_hot/Cargo.toml --bin dev_test -- db <run-id>
```

OFMR keeps rolling feature history per strategy/asset. History is capped at
2,048 bars; an extreme time jump resets that history instead of allocating
every missing bar. This prevents per-ticker feature state from growing without
bound, while preserving the configured rolling features after warm-up.

The portfolio equity curve retains the latest 3,001 samples per worker. Lifetime
Sortino and maximum drawdown are maintained as running statistics, so frequent
market marks do not grow per-worker memory without bound.

Live records are partitioned by UTC day under `uets_db/live_db/`:
`YYYY-MM-DD/telemetry/`, `YYYY-MM-DD/portfolio/<strategy@asset>/`,
`YYYY-MM-DD/trades/<strategy@asset>/`, and
`YYYY-MM-DD/trades/aggregate/`. Portfolio recovery state carries forward at
midnight; executions remain in the day they occurred. Playback outputs and
caches are stored separately under `uets_db/playback/`. Run
`dev_test db seal-days` to aggregate completed-day executions and seal closed
days before `cloud.sh` checkpoints and archives them.

Use `dev_test db days` to print the daily directory tree and identify each
RocksDB store. JSONL files produced by `dev_test record` or `dev_test diag` are
raw market-data capture artifacts under `uets_db/live_capture/`; they are
not the trading database or the source of portfolio/trade history. They remain
outside `live_db`, as do playback outputs. `cloud.sh` checkpoints the complete
sealed day directory, including its telemetry, portfolio, per-instance trades,
and aggregate RocksDBs.

To migrate a legacy session-oriented database, first stop every process that
can write to it. Run the preflight, then apply the migration:

```powershell
cargo run -p uets --bin dev_test -- db migrate-layout --dry-run
cargo run -p uets --bin dev_test -- db migrate-layout
```

The migration rejects locked stores, ambiguous recovery state, sealed-day
writes, and artifact collisions. It preserves legacy RocksDB stores in a
sibling `live_db_legacy_backup_*` directory and reports its path. Before
restarting workers, verify the migrated trades, portfolio snapshots,
telemetry, recovery state, and daily trade aggregates against that backup:

```powershell
cargo run -p uets --bin dev_test -- db verify-migration <BACKUP_DIR>
```
# Live order modes

The OFMR socket worker supports three execution modes in
`uets_hot/config/execution.yaml`: `live-test` uses real-time public market data but
simulates all orders locally; `testnet` sends orders to the exchange test
network; `live-trade` sends real orders. Testnet/live-trade require
`BINANCE_API_KEY` and `BINANCE_API_SECRET`. Live-trade also requires
`allow_live_trading: true`. Provide credentials only through environment
variables or Docker Compose secrets.

The worker limits entry notional using `trade.max_position_usd` and exits with
`reduce_only`. Order/transport failures terminate that worker rather than
silently converting to paper mode. Live routing is not yet production-ready:
fill/account reconciliation and authoritative portfolio persistence are not
connected. Trade, portfolio, and telemetry RocksDB records are best-effort
development records, not a reconciled account ledger.

# Research playback

`mode: playback` in `execution.yaml` is not this evaluator: it runs the live
supervisor and workers above, with the `replay` feed publishing a recorded
capture onto their sockets (see the repository README). The section below is
the offline research evaluator, reached with `dev_test playback` or a
`strategy@pwf|mc|cpcv` selector.

Research playback is independent of live execution and never submits exchange
orders. Four system configs select the method: `execution_pwf.yaml`,
`execution_rpwf.yaml` (randomized purged walk-forward), `execution_mc.yaml`,
and `execution_cpcv.yaml`. Select a compiled bundle and
symbol as `strategy@ticker`; for example, `example_strategy@ethusdt`. For the
online PWF config:

```powershell
$env:UETS_EXECUTION_CONFIG = "uets_hot/config/execution_pwf.yaml"
cargo run --release --manifest-path uets_hot\Cargo.toml --bin dev_test -- run example_strategy@ethusdt
```

The CryptoHFTData reader downloads and processes one ETHUSDT hourly L2 file at
a time, aggregates bars, and drops consumed batches. It writes a result report
with the requested and observed timestamps, processed-bar count, downloaded
files/bytes, and maximum buffered bars. Set `CRYPTOHFTDATA_API_KEY` for the
real-data run. That config currently spans 2025-06-28 through 2026-12-01
(end-exclusive, 521 days), which is the configured available window; it is
short of a full 18 months. The configured `example_strategy` path has row-level
signal parity against its compiled Rust bundle. The online price-bar runner
also accepts the momentum baseline; OFMR's full model/features are evaluated
through its dedicated local CryptoL2/state-space path, not approximated by
price-only online data.

RPWF keeps the same purged out-of-sample folds as PWF and resamples them into
seeded random contiguous blocks (`playback.rpwf`: `iterations`, `seed`,
`min_chunks`/`max_chunks`, `min_chunk_folds`/`max_chunk_folds`), matching
`uets_tools/commands/pipelines/randomized_ofmr_pwf.py`. CPCV and Monte Carlo
use their own YAML files and accept strategy/ticker
overrides; their strategy and symbol lists are system defaults, not fixed
OFMR/BTC settings. Local CryptoL2 Parquet is projected and aggregated before
materialization. Results and equity paths are written under
`uets_db/playback/`. This research evaluator records backtest
metrics; it does not route historical fills through the live exchange worker.

Run `cargo test --manifest-path uets_hot\Cargo.toml --lib -j1`,
`python -m unittest tests.test_production_and_playback -v`, and
`python -m unittest tests.test_playback_runner -v` for the deterministic unit,
loader, method, and strategy-parity evidence. The real-data integration test is
skipped unless the CryptoHFTData API key is set.
