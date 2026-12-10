# SODOM — Systematic Optimization and Diagnostic of Market Strategies

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Rust](https://img.shields.io/badge/Rust-1.80%2B-000000?logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Hybrid Python/Rust research and trading platform. On Windows, start Docker
Desktop for UETS commands that need Linux Unix-domain sockets; market data is
bind-mounted and remains on the host. Run the Python commands from an activated
repository virtual environment with `python -m pip install -r requirements.txt`.

## Setup SODOM (Source)
Run the following commands.
```bash
git clone https://github.com/hmzk1422/osadp-core.git SODOM
cd SODOM
python -m venv venv
python -m pip install -r requirements.txt
```
Once finished, continue to Run UETS to compile binary files

## Repository layout

- `uets_hot/` — live execution and playback runtime.
- `uets_cold/` — strategy research and backtesting code.
- `uets_db/` — local market data and runtime database files.
- `uets_tools/` — ingestion, diagnostics, and shared pipeline tools.
- `deploy/` — VPS installer and operational shell scripts, including verified
  S3 archival.

## Set up a UETS VPS

On Ubuntu/Debian, run these commands on the VPS to install UETS and enable
verified S3 archival:

```bash
sudo apt update
sudo apt install -y ca-certificates curl
curl -fsSL https://raw.githubusercontent.com/hmzk1422/osadp-core/main/deploy/install_vps.sh -o install_vps.sh
sudo bash install_vps.sh --strategy ofmr@btcusdt --archive-uri s3://YOUR_BUCKET/cold-sst --region ap-southeast-2
```

The installer creates the `uets` user and configures packages, tmux, systemd,
crash recovery, and daily release updates. Use an EC2 IAM instance profile for
S3 access. See [VPS setup and operations](./VPS_SERVER_SETUP.md) for update,
status, tmux, and service commands.

## Run UETS

Run from the repository root. The playback command runs directly in Python;
Docker commands require the Docker Desktop Linux engine to be running:

Master Command: `docker compose -f docker-compose.dev.yml --profile live run --rm uets-live run strategy@ticker`
- `uets_hot/config/execution.yaml` to change the mode.
- Testnet/live-test/live-trade: strategy@ticker
- Playback: strategy@method (with master command)

The checked-in `uets_hot/config/execution.yaml` defaults to `mode: live-test`, so
the `uets-live` command starts with simulated orders and does not place real
exchange orders. Change the mode to `testnet` or `live-trade` only when
intentionally using those order routes; `live-trade` also requires the
explicit `allow_live_trading: true` guard. Use the canonical `strategy@asset`
order, for example `ofmr@btcusdt`. Set `mode: playback` when you want the
configured playback strategies to run with `run` and no explicit selectors.

```bash
python -m uets_hot.playback # Run the configured local research analysis
docker compose -f docker-compose.dev.yml config --quiet # Validate Docker Compose configuration without starting containers
docker compose -f docker-compose.dev.yml build uets-dev # Build the Linux Rust/Python development image
docker compose -f docker-compose.dev.yml run --rm uets-dev cargo check --workspace --all-targets # Compile UETS and all workspace uets_tools in Linux
docker compose -f docker-compose.dev.yml run --rm uets-dev cargo test --workspace # Run all UETS and component tests in Linux
docker compose -f docker-compose.dev.yml run --rm uets-dev cargo clippy --workspace --all-targets -- -D clippy::correctness -D clippy::suspicious # Run Rust static analysis
docker compose -f docker-compose.dev.yml run --rm uets-dev cargo run --manifest-path uets_hot/Cargo.toml --bin dev_test -- help # Show UETS CLI help
docker compose -f docker-compose.dev.yml run --rm uets-dev cargo run --manifest-path uets_hot/Cargo.toml --bin dev_test -- playback # Run selected playback method from the YAML
docker compose -f docker-compose.dev.yml run --rm uets-dev python unit-tests/test_playback_runner.py # Verify all playback modes; prints SUCCESSFUL
# Master command to open the TUI and start simulated trading:
#   - Docker (live profile):       docker compose -f docker-compose.dev.yml --profile live run --rm uets-live run ofmr@btcusdt
#   - Docker (multiple workers):    docker compose -f docker-compose.dev.yml --profile live run --rm uets-live run ofmr@btcusdt ofmr@ethusdt
#   - Local Rust:                   cargo run --release --manifest-path uets_hot/Cargo.toml --bin dev_test -- run ofmr@btcusdt ofmr@ethusdt
docker compose -f docker-compose.dev.yml --profile live run --rm uets-live run ofmr@btcusdt ofmr@ethusdt # Start multiple OFMR workers; configure execution.yaml first
docker compose -f docker-compose.dev.yml --profile live run --rm uets-live run ofmr@pwf ofmr@cpcv # Run two offline research jobs; prints SUCCESS 2/2
```

For an interactive development container:

```bash
docker compose -f docker-compose.dev.yml up -d uets-dev # Start the reusable dev container
docker compose -f docker-compose.dev.yml exec uets-dev cargo run --manifest-path uets_hot/Cargo.toml --bin dev_test -- strategies ofmr # List OFMR strategies
docker compose -f docker-compose.dev.yml down # Stop the dev container
```

Local Rust equivalents (Linux/macOS):

```bash
cargo run --release --manifest-path uets_hot/Cargo.toml --bin dev_test -- run ofmr@btcusdt ofmr@ethusdt # Launch UETS TUI and strategy workers
cargo check --workspace --all-targets # Compile UETS and all workspace uets_tools
cargo test --workspace # Run all UETS and component tests
cargo clippy --workspace --all-targets -- -D clippy::correctness -D clippy::suspicious # Run Rust static analysis
cargo run --manifest-path uets_hot/Cargo.toml --bin dev_test -- playback # Run YAML-selected playback
python -m uets_hot.playback # Run configured playback directly and print its report
python unit-tests/test_playback_runner.py # Run all three playback smoke tests; prints SUCCESSFUL
```

Run playback
```
python -m uets_tools.pipelines.uets_trades.src.playback_online.online_day_probe \
  --assets ETHUSDT SOLUSDT XRPUSDT --date 2025-06-29 \
  --scratch .scratch/online_probe --output .scratch/reports/online_2025-06-29

```

The Bybit order-acceptance smoke test is optional and submits real orders to
testnet; run it only after setting all `UETS_BYBIT_TESTNET_*` variables and
confirming the configured symbol and order size:
`python unit-tests/bybit_testnet_order_smoke.py`.

Before starting an OFMR worker, set `mode: live-test` in
[execution.yaml](./uets_hot/config/execution.yaml) to use exchange market data with
simulated orders and no exchange order connection. `testnet` routes orders to
the exchange test network. `live-trade` routes real orders and requires API
credentials plus `allow_live_trading: true`. Workers run until stopped with
`q` or Ctrl+C.

OFMR's model uses 5-minute features and requires 15 completed bars to warm up.
After a fresh start, expect `Hold (warming up)` and no entries for about 75
minutes; `Hold` after warm-up means the model did not signal an entry, not that
the worker failed. With `preset: true`, the canonical research threshold is
0.20; the hot local fallback threshold is 0.25.

## Pre-loaded tickers

Set `tickers: [` ofmr@btcusdt, ofmr@ethusdt `]` in
[execution.yaml](./uets_hot/config/execution.yaml) to automatically start the TUI
with those strategy@asset instances already loaded. If no tickers are configured
and none are passed on the command line, the TUI will start with a prompt to
configure tickers.

The TUI supports adding/disabling workers; press `q` to stop. Logs are written
under `logs/uets/`. See [uets_hot/README.md](./uets_hot/README.md) for CLI commands and
TUI controls.

## Configuration and playback status

UETS execution mode and playback settings are in
[uets_hot/config/execution.yaml](./uets_hot/config/execution.yaml). OFMR uses
[uets_hot/strategy/ofmr/trade.yaml](./uets_hot/strategy/ofmr/trade.yaml) for its hot
selector/local fallback and [uets_cold/strategy/ofmr/trade.yaml](./uets_cold/strategy/ofmr/trade.yaml)
for canonical research settings.
Choose `playback.method`: `parametric_monte_carlo` (synthetic paths),
`purged_walk_forward` (single asset), or `cpcv` (CryptoL2 Parquet; multiple
symbols supported). Analysis selectors such as `run ofmr@pwf ofmr@cpcv`
discover strategy folders under `uets_hot/strategy/` and save reports/equity paths
in `uets_db/playback/`. `cryptol2` reads locally staged Parquet;
the separate lazy loader only accepts explicit synthetic test data. Remote
month-at-a-time streaming and historical decisions through the live dashboard
are not implemented. The modular PWF/CPCV runners are experimental generic
momentum simulations, not production OFMR. Configure source and research
settings in `uets_hot/config/execution.yaml`. Playback analysis is independent of
the selected order mode and cannot route live orders.
CryptoL2 scans project only the required price/signal columns and aggregate each
Parquet file to `bar_seconds` before collecting it, rather than keeping raw event
rows from the full dataset in memory. When live asset instances and research
selectors are supplied together, research runs first and the live dashboard
starts afterward so the two workloads do not overlap.

Research is runnable via `dev_test playback` or `run <strategy>@pwf|mc|cpcv`
and prints a report
with mean cumulative return, per-trade expectancy, MDD, Sortino, and CVaR05/95.
Its current built-in strategy is a vectorized momentum baseline, **not the
trained OFMR model**; use results accordingly. The Python end-to-end smoke test
executes all three methods and verifies their reports. It uses generated
temporary CryptoL2-format Parquet fixtures for CPCV, not exchange history.
Research settings live under `uets_cold/strategy/`, and hot execution settings live
under `uets_hot/config/`. See [uets_hot/trading docs](./uets_hot/README.md) and
[playback details](./uets_tools/pipelines/uets_trades/README.md).