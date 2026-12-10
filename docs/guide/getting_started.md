
# Setting Up SODOM

## 1. Initializing UETS
### Source
Run the following commands.
```bash
git clone https://github.com/hmzk1422/osadp-core.git SODOM
cd SODOM
python -m venv venv
python -m pip install -r requirements.txt
```
Once finished, continue to [Run UETS](#2-run-uets).

### VPS installation
> NOTE: OCI Cloud is no longer supported. Migrated to AWS.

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
S3 access. See [VPS setup and operations](./docs/guide/VPS_SERVER_SETUP.md) for update,
status, tmux, and service commands.

## 2. Run UETS

Run these commands from the repository root with Docker Desktop's Linux engine
running. Build the development image once. Rebuild it after changing
`Dockerfile.dev`.

### Create Docker environment

Validate the Compose file, then build the image used by both `uets-dev` and
`uets-live`:

```bash
docker compose -f docker-compose.dev.yml config --quiet
docker compose -f docker-compose.dev.yml build uets-dev
```

### Code Checks

Run whichever checks you need:

```bash
docker compose -f docker-compose.dev.yml run --rm uets-dev cargo check --workspace --all-targets
docker compose -f docker-compose.dev.yml run --rm uets-dev cargo test --workspace
docker compose -f docker-compose.dev.yml run --rm uets-dev cargo clippy --workspace --all-targets -- -D clippy::correctness -D clippy::suspicious
```

`cargo check` checks compilation, `cargo test` runs the Rust workspace tests,
and `cargo clippy` runs Rust lint checks.

### UETS Commands
Commands to interact with UETSH (Hot path)
```bash
# HELP COMMAND
docker compose -f docker-compose.dev.yml run --rm uets-dev cargo run --manifest-path uets_hot/Cargo.toml --bin dev_test -- help

# RUNS TRADING STRATEGY. Defaults to live-test
docker compose -f docker-compose.dev.yml --profile live run --rm uets-live run {STRATEGY}@{ASSET}

# BACKTEST: 3 modess (purged wf, cpcv, pmc)
UETS_EXECUTION_CONFIG=uets_hot/config/execution_pwf.yaml \
  cargo run --release --manifest-path uets_hot/Cargo.toml --bin dev_test -- run strategy@ticker

UETS_EXECUTION_CONFIG=uets_hot/config/execution_cpcv.yaml \
  cargo run --release --manifest-path uets_hot/Cargo.toml --bin dev_test -- run strategy@ticker

UETS_EXECUTION_CONFIG=uets_hot/config/execution_mc.yaml \
  cargo run --release --manifest-path uets_hot/Cargo.toml --bin dev_test -- run strategy@ticker

```
Commands to interact with UETSC (Cold path): Freestyle, total freedom for user so long as they follow the rules.
```bash
# Example command, to backtest ofmr
python -m uets_cold.strategy.ofmr.ml_state_optimized
```
SODOM GUI (Experimental, backend currently doesn't work)
```bash
# How to initialize SODOM. Currently, backend doesn't work.
cd sodom_frontend
npm install
npm run desktop
```