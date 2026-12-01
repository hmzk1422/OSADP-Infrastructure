//! Dispatcher for the Binance websocket readers in `connectors/binance/websocket/reader.rs`.
//!
//! Run any reader directly through this binary:
//!
//!     cargo run --bin dev_test -- market btcusdt aggTrade
//!     cargo run --bin dev_test -- help
//!
//! The Python extension module (lib.rs) is a separate build target -- build
//! it with `maturin develop` (maturin enables the extension-module feature
//! automatically).

use std::io::{IsTerminal, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use uets::connectors::binance::websocket::{diagnostic, live, monitor, reader};
use uets::strategy::{self, ComputeFeatures, LiveStrategy, StateBuilder};
use uets_db::partition::{self, DbKind};
use uets_db::{QueryFilter, UetsDb};

/// Default capture directory, `market_data/live_db` at the repo root.
///
/// Resolved from the manifest directory rather than the process CWD, because
/// this binary is normally run through `cargo run` from anywhere and a capture
/// landing in a random CWD is worse than one landing in a predictable place.
fn default_live_db_dir() -> String {
    uets::runtime_paths::workspace_root()
        .join("market_data")
        .join("live_db")
        .display()
        .to_string()
}

/// Default diagnostic directory: `out/live` under the package (beside the
/// monitor's frames), resolved from the manifest rather than the CWD.
fn default_out_dir() -> String {
    uets::runtime_paths::package_dir()
        .join("out")
        .join("live")
        .display()
        .to_string()
}

/// The executor's live strategy selection — test 2's subject.
///
/// `executor.rs` is the only place that decides *which* bundle runs. A
/// selection swaps the whole [`LiveStrategy`] — state builder
/// (`state_builder.rs`) and feature builder (`compute_feature.rs`) travel
/// together — and a failed switch leaves the previous selection untouched,
/// so a typo in a config can never half-configure the process.
struct StrategySwitch {
    active: Option<String>,
    bundle: Option<LiveStrategy>,
}

impl StrategySwitch {
    fn new() -> Self {
        Self {
            active: None,
            bundle: None,
        }
    }

    /// Strategies compiled into this binary.
    fn available(&self) -> Vec<String> {
        strategy::available_strategies()
    }

    /// Strategy folders on disk (`uetsh/strategy/*`).
    fn discovered(&self) -> Vec<String> {
        strategy::discover_strategy_dirs()
    }

    fn active(&self) -> Option<&str> {
        self.active.as_deref()
    }

    /// Switch the selection to `name`. Unknown names change nothing.
    fn select(&mut self, name: &str) -> Result<(), String> {
        let bundle = strategy::load_strategy(name)?;
        self.active = Some(name.to_string());
        self.bundle = Some(bundle);
        Ok(())
    }

    /// The selected bundle's state builder (`state_builder.rs`).
    fn state_builder(&self) -> Result<&dyn StateBuilder, String> {
        self.bundle
            .as_ref()
            .map(|bundle| bundle.builder.as_ref())
            .ok_or_else(|| "no strategy selected".to_string())
    }

    /// The selected bundle's feature builder (`compute_feature.rs`).
    fn feature_builder_mut(&mut self) -> Result<&mut (dyn ComputeFeatures + 'static), String> {
        self.bundle
            .as_mut()
            .map(|bundle| bundle.computer.as_mut())
            .ok_or_else(|| "no strategy selected".to_string())
    }
}

impl Default for StrategySwitch {
    fn default() -> Self {
        Self::new()
    }
}

fn print_help() {
    println!(
        "usage: dev_test [command] [args...]\n\
         \n\
         commands:\n\
         \x20 market [SYMBOL] [TYPE]  public market stream (default: btcusdt aggTrade)\n\
         \x20 depth [SYMBOL]          diff-depth stream @100ms (default: btcusdt)\n\
         \x20 kline [SYMBOL]          1-minute kline stream (default: btcusdt)\n\
         \x20 ticker [SYMBOL]         24h rolling ticker (default: btcusdt)\n\
         \x20 all-tickers             all-symbols mini-ticker stream (!miniTicker@arr)\n\
         \x20 multi [SYMBOLS...]      multiple diff-depth streams on one connection\n\
         \x20 record SYM1 [SYM2 ...] [DIR] live capture -> one merged CSV per symbol under DIR\n\
         \x20 feed SYMBOL INSTANCE...  capture live data and fan it out over Unix sockets\n\
         \x20 run INSTANCE...         start the VIM monitor and isolated strategy/feed processes\n\
         \x20                         prefix an instance with disabled: to omit its worker\n\
         \x20                         (default DIR: market_data/live_db)\n\
         \x20                         flags: --dir DIR  explicit output dir (removes ambiguity)\n\
         \x20                                --rows N   stop after N rows *per symbol*\n\
         \x20                                --append  keep the existing file\n\
         \x20 monitor [SYMBOL]        live tape + 20-level orderbook monitor;\n\
         \x20                         view with:  python uetsh/display.py [SYMBOL]\n\
         \x20 diag [SYMBOL] [DIR]      diagnostic CSV: one row per event with\n\
         \x20                         update_type=aggTrades|orderbook and the\n\
         \x20                         other stream's columns as NaN\n\
         \x20                         (default DIR: uetsh/out/live)\n\
         \x20 strategies               list compiled vs on-disk strategy bundles\n\
         \x20 strategy <strategy>@<asset> run one strategy socket consumer\n\
         \x20 run <strategy>@pwf|mc|cpcv ... run offline research evaluations\n\
         \x20                         research runs before any requested live instances
         \x20                         live flag: --reuse-rocksdb resumes the last run session\n\
         \x20 playback [--config PATH] run offline evaluation from the UETS YAML settings\n\
         \x20 db [SESSION [STRAT@ASSET]]  inspect live_db contents (trades + portfolio + telemetry)\n\
         \x20 db seal-days [TODAY]     mark completed UTC days whose databases are closed as sealed\n\
         \x20 db checkpoint DAY DIR    checkpoint every database of a sealed UTC day (YYYY-MM-DD)\n\
         \x20 db verify-checkpoint DAY DIR  open and verify a daily checkpoint\n\
         \x20 user-stream             REST listen-key lifecycle (needs API key)\n\
         \x20 user-stream-ws          account/order update stream (needs API key)\n\
         \x20 help                    show this message\n\
         \n\
         examples:\n\
         \x20 dev_test market btcusdt aggTrade\n\
         \x20 dev_test depth btcusdt\n\
         \x20 dev_test multi ethbtc bnbusdt\n\
         \x20 dev_test strategy ofmr@btcusdt\n\
         \x20 dev_test feed btcusdt ofmr@btcusdt\n\
         \x20 dev_test run ofmr@btcusdt ofmr@ethusdt\n\
         \x20 dev_test record btcusdt            # -> market_data/live_db\n\
         \n\
         All streams run until interrupted (Ctrl+C)."
    );
}

fn parse_strategy_instance(value: &str) -> Result<(String, String), String> {
    let Some((strategy, asset)) = value.split_once('@') else {
        return Err(format!(
            "invalid strategy instance '{value}'; expected strategy@asset"
        ));
    };
    if strategy.is_empty()
        || asset.is_empty()
        || asset.contains('@')
        || !strategy
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_')
        || !asset
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
    {
        return Err(format!(
            "invalid strategy instance '{value}'; expected strategy@asset"
        ));
    }
    Ok((strategy.to_ascii_lowercase(), asset.to_ascii_lowercase()))
}

fn execute_playback(args: &[String]) -> (ExitCode, String) {
    let workspace_root = uets::runtime_paths::workspace_root();
    let python = std::env::var_os("PYTHON").unwrap_or_else(|| {
        let venv_python = if cfg!(windows) {
            workspace_root
                .join("venv")
                .join("Scripts")
                .join("python.exe")
        } else {
            workspace_root.join("venv").join("bin").join("python")
        };
        if venv_python.is_file() {
            venv_python.into_os_string()
        } else if cfg!(windows) {
            "python".into()
        } else {
            "python3".into()
        }
    });
    match std::process::Command::new(python)
        .arg("-m")
        .arg("uetsh.playback")
        .args(args)
        .current_dir(workspace_root)
        .output()
    {
        Ok(output) => {
            let stdout = String::from_utf8_lossy(&output.stdout).into_owned();
            let stderr = String::from_utf8_lossy(&output.stderr);
            if !stderr.trim().is_empty() {
                eprint!("{stderr}");
            }
            let code = if output.status.success() {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(output.status.code().unwrap_or(1).clamp(1, 255) as u8)
            };
            (code, stdout)
        }
        Err(error) => {
            eprintln!("could not start Python playback runner: {error}");
            (ExitCode::FAILURE, String::new())
        }
    }
}

fn result_directory(stdout: &str) -> Option<PathBuf> {
    stdout
        .lines()
        .find_map(|line| line.trim().strip_prefix("[results] saved to "))
        .map(PathBuf::from)
}

fn run_playback_results_tui(result_dirs: &[PathBuf]) -> Result<(), String> {
    use uets_gui::{DashboardSnapshot, Monitor, SnapshotSource, Statistics};

    let mut metrics = Vec::new();
    let mut summaries = Vec::new();
    let mut paths = std::collections::BTreeMap::<usize, Vec<(usize, f64)>>::new();
    let mut path_offset = 0usize;
    for path in result_dirs {
        let summary_path = path.join("summary.json");
        let summary: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&summary_path)
                .map_err(|error| format!("read {}: {error}", summary_path.display()))?,
        )
        .map_err(|error| format!("parse {}: {error}", summary_path.display()))?;
        summaries.push(summary);
        let metrics_path = path.join("metrics.csv");
        for (line_number, line) in std::fs::read_to_string(&metrics_path)
            .map_err(|error| format!("read {}: {error}", metrics_path.display()))?
            .lines()
            .enumerate()
        {
            if line_number == 0 || line.trim().is_empty() {
                continue;
            }
            let fields: Vec<_> = line.split(',').collect();
            if fields.len() >= 5 {
                metrics.push((
                    fields[0].parse::<f64>().unwrap_or_default(),
                    fields[1].parse::<f64>().unwrap_or_default(),
                    fields[2].parse::<f64>().unwrap_or_default(),
                    fields[3].parse::<f64>().unwrap_or_default(),
                    fields[4].parse::<usize>().unwrap_or_default(),
                ));
            }
        }
        let equity_path = path.join("equity_paths.csv");
        for (line_number, line) in std::fs::read_to_string(&equity_path)
            .map_err(|error| format!("read {}: {error}", equity_path.display()))?
            .lines()
            .enumerate()
        {
            if line_number == 0 || line.trim().is_empty() {
                continue;
            }
            let fields: Vec<_> = line.split(',').collect();
            if fields.len() != 3 {
                continue;
            }
            if let (Ok(path_index), Ok(step), Ok(value)) = (
                fields[0].parse::<usize>(),
                fields[1].parse::<usize>(),
                fields[2].parse::<f64>(),
            ) {
                paths
                    .entry(path_offset + path_index)
                    .or_default()
                    .push((step, value));
            }
        }
        path_offset += summaries
            .last()
            .and_then(|value| value.get("paths_run"))
            .and_then(|value| value.as_u64())
            .unwrap_or(0) as usize;
    }
    if metrics.is_empty() || summaries.is_empty() {
        return Err("playback results contain no paths".into());
    }
    let total_trades: usize = metrics.iter().map(|item| item.4).sum();
    let expectancy = if total_trades > 0 {
        metrics
            .iter()
            .map(|item| item.1 * item.4 as f64)
            .sum::<f64>()
            / total_trades as f64
    } else {
        0.0
    };
    let starting_equity = 10_000.0;
    let cumulative_return =
        metrics.iter().map(|item| item.0).sum::<f64>() / metrics.len().max(1) as f64;
    let equity_paths = paths
        .into_values()
        .map(|mut points| {
            points.sort_by_key(|point| point.0);
            points.into_iter().map(|point| point.1).collect::<Vec<_>>()
        })
        .collect();
    let mut snapshot = DashboardSnapshot {
        timestamp: summaries
            .last()
            .and_then(|summary| summary.get("created_at_utc"))
            .and_then(|value| value.as_str())
            .map(str::to_string),
        aggregate_title: Some(format!(
            "Completed playback · {} methods · {} paths",
            summaries.len(),
            metrics.len(),
        )),
        aggregate: Statistics {
            starting_equity: Some(starting_equity),
            equity: Some(starting_equity * (1.0 + cumulative_return)),
            cash: Some(starting_equity * (1.0 + cumulative_return)),
            cumulative_return: Some(cumulative_return),
            absolute_return: Some(starting_equity * cumulative_return),
            expectancy_rr: Some(expectancy),
            expectancy_trades: Some(total_trades),
            max_drawdown: Some(
                metrics.iter().map(|item| item.2).sum::<f64>() / metrics.len().max(1) as f64,
            ),
            sortino: Some(
                metrics.iter().map(|item| item.3).sum::<f64>() / metrics.len().max(1) as f64,
            ),
            trades: Some(total_trades),
            status: Some("completed playback · q to close".into()),
            ..Statistics::default()
        },
        aggregate_equity_paths: equity_paths,
        ..DashboardSnapshot::default()
    };
    if snapshot.aggregate_equity_paths.is_empty() {
        snapshot.aggregate_equity_history = vec![1.0, 1.0 + cumulative_return];
    }
    struct PlaybackSnapshot(DashboardSnapshot);
    impl SnapshotSource for PlaybackSnapshot {
        fn snapshot(&mut self) -> DashboardSnapshot {
            self.0.clone()
        }
    }
    Monitor::new(PlaybackSnapshot(snapshot))
        .run()
        .map_err(|error| format!("playback TUI failed: {error}"))
}

fn run_playback(args: &[String]) -> ExitCode {
    let (code, stdout) = execute_playback(args);
    print!("{stdout}");
    let _ = std::io::stdout().flush();
    if code == ExitCode::SUCCESS && std::io::stdout().is_terminal() {
        if let Some(path) = result_directory(&stdout) {
            if let Err(error) = run_playback_results_tui(&[path]) {
                eprintln!("{error}");
                return ExitCode::FAILURE;
            }
        }
    }
    code
}

fn research_method(selector: &str) -> Option<&'static str> {
    match selector.to_ascii_lowercase().as_str() {
        "pwf" => Some("purged_walk_forward"),
        "mc" => Some("parametric_monte_carlo"),
        "cpcv" => Some("cpcv"),
        _ => None,
    }
}

fn configured_research_method() -> Result<String, String> {
    let config_path = uets::runtime_paths::execution_config_path();
    let content = std::fs::read_to_string(&config_path)
        .map_err(|error| format!("read execution config {}: {error}", config_path.display()))?;
    let config: serde_yaml::Value = serde_yaml::from_str(&content)
        .map_err(|error| format!("parse execution config {}: {error}", config_path.display()))?;
    let method = config
        .get("playback")
        .and_then(|value| value.get("method"))
        .and_then(serde_yaml::Value::as_str)
        .unwrap_or("purged_walk_forward");
    match method.to_ascii_lowercase().as_str() {
        "pwf" | "purged_walk_forward" => Ok("purged_walk_forward".into()),
        "mc" | "parametric_monte_carlo" => Ok("parametric_monte_carlo".into()),
        "cpcv" => Ok("cpcv".into()),
        other => Err(format!(
            "unsupported playback.method '{other}' in {}",
            config_path.display()
        )),
    }
}

fn is_research_request(identity: &str) -> bool {
    identity
        .split_once('@')
        .is_some_and(|(_, selector)| research_method(selector).is_some())
}

fn is_playback_request(identity: &str) -> bool {
    let Some((strategy, selector)) = identity.split_once('@') else {
        return false;
    };
    !strategy.is_empty()
        && !selector.is_empty()
        && (research_method(selector).is_some()
            || selector
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-'))
}

fn validate_playback_run_requests(requested: &[String]) -> Result<(), String> {
    if let Some(identity) = requested
        .iter()
        .find(|identity| !is_playback_request(identity))
    {
        return Err(format!(
            "execution mode is 'playback', so 'run' accepts strategy@ticker (using the selected YAML method) or a legacy selector such as ofmr@pwf; \
             '{identity}' is not a playback selector. To start a live worker, set mode to live-test, \
             testnet, or live-trade in uetsh/config/execution.yaml and use strategy@asset \
             (for example ofmr@btcusdt)."
        ));
    }
    Ok(())
}

fn run_research_batch(requested: &[String]) -> ExitCode {
    let strategies = strategy::available_strategies();
    let mut succeeded = 0;
    let mut result_dirs = Vec::new();

    for identity in requested {
        let Some((strategy, selector)) = identity.split_once('@') else {
            eprintln!(
                "invalid research selector '{identity}'; expected strategy@pwf, strategy@mc, or strategy@cpcv"
            );
            continue;
        };
        let strategy = strategy.to_ascii_lowercase();
        // Keep the legacy `strategy@pwf` spelling, and also accept the
        // general `strategy@ticker` form. In the latter case the selected
        // system YAML chooses CPCV, MC, or PWF.
        let (method, symbol) = if let Some(method) = research_method(selector) {
            (method.to_string(), None)
        } else if !selector.is_empty()
            && selector
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-')
        {
            match configured_research_method() {
                Ok(method) => (method, Some(selector.to_ascii_uppercase())),
                Err(error) => {
                    eprintln!("{error}");
                    continue;
                }
            }
        } else {
            eprintln!(
                "invalid research selector '{identity}'; expected strategy@ticker or strategy@pwf|mc|cpcv"
            );
            continue;
        };
        if !strategies.iter().any(|name| name == &strategy) {
            eprintln!(
                "unknown strategy folder '{strategy}'; discovered: {:?}",
                strategies
            );
            continue;
        }
        if let Err(error) = strategy::load_strategy(&strategy) {
            eprintln!("{error}");
            continue;
        }

        // execution.yaml is the mode and data-source authority. The @pwf/@mc/
        // @cpcv suffix selects only the evaluation method.
        let config_path = uets::runtime_paths::execution_config_path();
        let mut args = vec![
            "--config".to_string(),
            config_path.display().to_string(),
            "--method".to_string(),
            method.to_string(),
            "--strategy".to_string(),
            strategy,
        ];
        if let Some(symbol) = symbol {
            args.extend(["--symbol".to_string(), symbol]);
        }
        println!("\nRunning {identity} using {}", config_path.display());
        let (status, stdout) = execute_playback(&args);
        print!("{stdout}");
        if status == ExitCode::SUCCESS {
            succeeded += 1;
            if let Some(path) = result_directory(&stdout) {
                result_dirs.push(path);
            }
        }
    }

    println!("SUCCESS {succeeded}/{}", requested.len());
    let _ = std::io::stdout().flush();
    if succeeded == requested.len() && !requested.is_empty() {
        if std::io::stdout().is_terminal() {
            if !result_dirs.is_empty() {
                if let Err(error) = run_playback_results_tui(&result_dirs) {
                    eprintln!("{error}");
                    return ExitCode::FAILURE;
                }
            }
        }
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn configured_execution_mode() -> Result<(String, Vec<String>), String> {
    let config_path = uets::runtime_paths::execution_config_path();
    let content = std::fs::read_to_string(&config_path)
        .map_err(|error| format!("read execution config {}: {error}", config_path.display()))?;
    let config: serde_yaml::Value = serde_yaml::from_str(&content)
        .map_err(|error| format!("parse execution config {}: {error}", config_path.display()))?;
    let mode = config
        .get("mode")
        .and_then(serde_yaml::Value::as_str)
        .unwrap_or("live-test")
        .to_ascii_lowercase()
        .replace('_', "-");
    let strategies = config
        .get("playback")
        .and_then(|value| value.get("playback_strategies"))
        .and_then(serde_yaml::Value::as_sequence)
        .map(|values| {
            values
                .iter()
                .filter_map(serde_yaml::Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    Ok((mode, strategies))
}

fn split_run_requests(requested: &[String]) -> (Vec<String>, Vec<String>) {
    let mut research = Vec::new();
    let mut live = Vec::new();
    for identity in requested {
        if is_research_request(identity) {
            research.push(identity.clone());
        } else {
            live.push(identity.clone());
        }
    }
    (research, live)
}

#[cfg(any(unix, test))]
fn choose_session_id(
    live_db_root: &std::path::Path,
    reuse_rocksdb: bool,
) -> Result<String, String> {
    std::fs::create_dir_all(live_db_root).map_err(|error| {
        format!(
            "create live database root {}: {error}",
            live_db_root.display()
        )
    })?;
    let marker = live_db_root.join("current_session");
    if reuse_rocksdb {
        match std::fs::read_to_string(&marker) {
            Ok(value) => {
                let session_id = value.trim();
                if session_id.is_empty()
                    || !session_id
                        .chars()
                        .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-'))
                {
                    return Err(format!("invalid session id in {}", marker.display()));
                }
                eprintln!("[live_db] reusing session={session_id}");
                return Ok(session_id.to_string());
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                eprintln!(
                    "[live_db] --reuse-rocksdb requested but no previous session exists; creating one"
                );
            }
            Err(error) => {
                return Err(format!(
                    "read live database session {}: {error}",
                    marker.display()
                ));
            }
        }
    }

    let session_id = strategy::live_db::new_session_id();
    let mut marker_file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(&marker)
        .map_err(|error| format!("write live database session {}: {error}", marker.display()))?;
    use std::io::Write;
    writeln!(marker_file, "{session_id}")
        .and_then(|()| marker_file.sync_all())
        .map_err(|error| {
            format!(
                "persist live database session {}: {error}",
                marker.display()
            )
        })?;
    Ok(session_id)
}

#[cfg(any(unix, test))]
fn retire_session_marker(live_db_root: &std::path::Path, session_id: &str) -> Result<(), String> {
    let marker = live_db_root.join("current_session");
    let current = match std::fs::read_to_string(&marker) {
        Ok(value) => value,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => {
            return Err(format!(
                "read live database session {} before retiring it: {error}",
                marker.display()
            ));
        }
    };
    if current.trim() == session_id {
        std::fs::remove_file(&marker).map_err(|error| {
            format!(
                "retire live database session marker {}: {error}",
                marker.display()
            )
        })?;
    }
    Ok(())
}

#[cfg(unix)]
struct LiveProcesses(Vec<std::process::Child>);

#[cfg(unix)]
impl Drop for LiveProcesses {
    fn drop(&mut self) {
        for child in &mut self.0 {
            let _ = child.kill();
        }
        for child in &mut self.0 {
            let _ = child.wait();
        }
    }
}

#[cfg(unix)]
fn run_live_system(requested: &[String], reuse_rocksdb: bool) -> Result<(), String> {
    use uets_gui::{Monitor, SocketSnapshotSource};

    let root = uets::runtime_paths::workspace_root();
    std::env::set_current_dir(&root).map_err(|error| error.to_string())?;
    let gui_socket = root.join("sockets").join("gui.sock");
    let snapshots = SocketSnapshotSource::bind(&gui_socket)
        .map_err(|error| format!("bind UETS GUI socket: {error}"))?;
    let executable = std::env::current_exe().map_err(|error| error.to_string())?;
    let log_dir = root.join("logs").join("uetsh");
    std::fs::create_dir_all(&log_dir).map_err(|error| error.to_string())?;
    let live_db_root = std::env::var("UETS_LIVE_DB")
        .map(PathBuf::from)
        .unwrap_or_else(|_| strategy::live_db::default_live_db_root());
    let session_id = choose_session_id(&live_db_root, reuse_rocksdb)?;
    // Telemetry is stored in daily UTC partitions and written by its own thread,
    // so neither the TUI snapshot path nor a midnight database swap blocks.
    let telemetry = TelemetryWriter::start(&live_db_root, &session_id)?;
    eprintln!(
        "[live_db] telemetry session={} store={}",
        session_id,
        partition::db_path(
            &live_db_root,
            &partition::utc_today(),
            DbKind::Telemetry,
            &session_id
        )
        .display()
    );

    // Read default tickers from execution.yaml
    let exec_config_path = uets::runtime_paths::execution_config_path();
    let exec_config: serde_yaml::Value = if exec_config_path.is_file() {
        let content = std::fs::read_to_string(&exec_config_path)
            .map_err(|error| format!("read execution config {error}"))?;
        serde_yaml::from_str(&content).unwrap_or_default()
    } else {
        serde_yaml::Value::Mapping(Default::default())
    };
    let default_tickers: Vec<String> = exec_config
        .get("tickers")
        .and_then(|v| v.as_sequence())
        .map(|seq| {
            seq.iter()
                .filter_map(|v| v.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();

    let control_dir = live_db_root.join("control");
    std::fs::create_dir_all(&control_dir)
        .map_err(|error| format!("create live database control directory: {error}"))?;
    let instance_state_file = control_dir.join(format!("{session_id}.instances.yaml"));
    let restored_instances = if reuse_rocksdb {
        read_dashboard_instances(&instance_state_file).unwrap_or_else(|error| {
            eprintln!("[live_db] warning: {error}; falling back to defaults");
            None
        })
    } else {
        None
    };
    let active_file = control_dir.join(format!("{session_id}.active"));
    std::fs::write(&active_file, format!("{}\n", std::process::id())).map_err(|error| {
        format!(
            "write live database active marker {}: {error}",
            active_file.display()
        )
    })?;

    let mut dashboard = LiveDashboard {
        snapshots,
        gui_socket,
        root,
        executable,
        log_dir,
        live_db_root: live_db_root.clone(),
        session_id: session_id.clone(),
        telemetry: Some(telemetry),
        control_dir,
        active_file,
        instance_state_file,
        suppressing_persistence: false,
        last_telemetry_sample: std::time::Instant::now() - std::time::Duration::from_secs(1),
        instances: std::collections::BTreeMap::new(),
    };

    let initial_instances = if let Some(instances) = restored_instances {
        instances
    } else {
        let identities = if requested.is_empty() {
            default_tickers
        } else {
            requested.to_vec()
        };
        identities
            .iter()
            .map(|identity| {
                let enabled = !identity.starts_with("disabled:");
                let clean_id = identity.strip_prefix("disabled:").unwrap_or(identity);
                let (strategy, asset) = parse_strategy_instance(clean_id)?;
                Ok(DashboardInstanceState {
                    identity: format!("{strategy}@{asset}"),
                    enabled,
                })
            })
            .collect::<Result<Vec<_>, String>>()?
    };

    dashboard.suppressing_persistence = true;
    for instance in &initial_instances {
        dashboard.add(instance.identity.clone())?;
        if instance.enabled {
            dashboard.enable(&instance.identity)?;
        }
    }
    dashboard.suppressing_persistence = false;
    dashboard.persist_instances()?;

    if initial_instances.is_empty() {
        eprintln!(
            "No tickers configured. Add tickers to uetsh/config/execution.yaml or pass them as arguments."
        );
    } else if requested.is_empty() {
        eprintln!("UETS monitor ready: j/k select, a add, e enable/disable, x delete, q quit");
    }

    let result = Monitor::new(dashboard).run();
    if result.is_ok() {
        retire_session_marker(&live_db_root, &session_id)?;
    }
    result.map_err(|error| format!("UETS monitor failed: {error}"))
}

#[cfg(any(unix, test))]
#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
struct DashboardInstanceState {
    identity: String,
    enabled: bool,
}

#[cfg(any(unix, test))]
fn read_dashboard_instances(
    path: &std::path::Path,
) -> Result<Option<Vec<DashboardInstanceState>>, String> {
    if !path.is_file() {
        return Ok(None);
    }
    let content = match std::fs::read_to_string(path) {
        Ok(c) => c,
        Err(error) => {
            eprintln!(
                "[dashboard] warning: read dashboard state {}: {error}",
                path.display()
            );
            return Ok(None);
        }
    };
    let instances: Vec<DashboardInstanceState> = match serde_yaml::from_str(&content) {
        Ok(inst) => inst,
        Err(error) => {
            eprintln!(
                "[dashboard] warning: parse dashboard state {}: {error}; falling back to defaults",
                path.display()
            );
            return Ok(None);
        }
    };
    let mut identities = std::collections::BTreeSet::new();
    let mut validated = Vec::new();
    for instance in instances {
        let Ok((strategy, asset)) = parse_strategy_instance(&instance.identity) else {
            eprintln!(
                "[dashboard] warning: invalid strategy identity '{}' in {}; skipping",
                instance.identity,
                path.display()
            );
            continue;
        };
        let canonical = format!("{strategy}@{asset}");
        if canonical != instance.identity {
            eprintln!(
                "[dashboard] warning: non-canonical identity '{}' in {}; normalizing to '{canonical}'",
                instance.identity,
                path.display()
            );
        }
        if identities.insert(canonical.clone()) {
            validated.push(DashboardInstanceState {
                identity: canonical,
                enabled: instance.enabled,
            });
        }
    }
    if validated.is_empty() {
        Ok(None)
    } else {
        Ok(Some(validated))
    }
}

#[cfg(any(unix, test))]
fn write_dashboard_instances(
    path: &std::path::Path,
    instances: &[DashboardInstanceState],
) -> Result<(), String> {
    let content = serde_yaml::to_string(instances)
        .map_err(|error| format!("serialize dashboard state: {error}"))?;
    let temporary = path.with_extension("yaml.tmp");
    let mut file = std::fs::File::create(&temporary)
        .map_err(|error| format!("create dashboard state {}: {error}", temporary.display()))?;
    file.write_all(content.as_bytes())
        .map_err(|error| format!("write dashboard state {}: {error}", temporary.display()))?;
    file.sync_all()
        .map_err(|error| format!("flush dashboard state {}: {error}", temporary.display()))?;
    std::fs::rename(&temporary, path)
        .map_err(|error| format!("replace dashboard state {}: {error}", path.display()))
}

#[cfg(unix)]
struct ManagedInstance {
    strategy: String,
    asset: String,
    worker: Option<std::process::Child>,
    feed: Option<std::process::Child>,
    enabled: bool,
    restart_attempts: u32,
    restart_after: Option<std::time::Instant>,
    healthy_since: Option<std::time::Instant>,
}

/// Telemetry hand-off queue depth. Telemetry is one record per second, so this
/// is minutes of slack; when it is ever full the newest sample is dropped and
/// counted rather than blocking the TUI.
#[cfg(unix)]
const TELEMETRY_QUEUE: usize = 256;

/// Owns the telemetry database on a dedicated thread.
///
/// The TUI snapshot path only does a non-blocking `try_send`. Writing, the UTC
/// day rollover (pre-open, carry-forward, flush/close of the previous day) and the
/// final flush all happen on the writer thread.
#[cfg(unix)]
struct TelemetryWriter {
    tx: Option<std::sync::mpsc::SyncSender<uets_db::TelemetryRecord>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

#[cfg(unix)]
impl TelemetryWriter {
    fn start(live_db_root: &std::path::Path, session_id: &str) -> Result<Self, String> {
        let rolling = uets_db::partition::RollingDb::<UetsDb>::open(
            live_db_root,
            DbKind::Telemetry,
            session_id,
            partition::unix_now(),
        )
        .map_err(|error| format!("open telemetry store: {error}"))?;
        let (tx, rx) = std::sync::mpsc::sync_channel(TELEMETRY_QUEUE);
        let thread = std::thread::Builder::new()
            .name("uets-telemetry".into())
            .spawn(move || telemetry_writer_loop(rolling, rx))
            .map_err(|error| format!("spawn telemetry writer: {error}"))?;
        Ok(Self {
            tx: Some(tx),
            thread: Some(thread),
        })
    }

    /// Queue a sample without ever waiting on disk.
    fn submit(&self, record: uets_db::TelemetryRecord) {
        use std::sync::mpsc::TrySendError;
        let Some(tx) = self.tx.as_ref() else {
            return;
        };
        match tx.try_send(record) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => {
                eprintln!("[live_db] telemetry queue full; sample dropped");
            }
            Err(TrySendError::Disconnected(_)) => {
                eprintln!("[live_db] telemetry writer stopped; sample dropped");
            }
        }
    }

    /// Close the queue, let the writer drain and flush, and join it.
    fn shutdown(mut self) {
        self.tx.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(unix)]
fn telemetry_roll(rolling: &mut uets_db::partition::RollingDb<UetsDb>) {
    match rolling.tick(partition::unix_now()) {
        Ok(Some(rollover)) => eprintln!(
            "[live_db] telemetry rolled {} -> {} (previous handle closed: {})",
            rollover.from, rollover.to, rollover.previous_handle_closed
        ),
        Ok(None) => {}
        Err(error) => eprintln!(
            "[live_db] telemetry daily rollover failed ({error}); continuing on the previous day, will retry"
        ),
    }
}

#[cfg(unix)]
fn telemetry_writer_loop(
    mut rolling: uets_db::partition::RollingDb<UetsDb>,
    rx: std::sync::mpsc::Receiver<uets_db::TelemetryRecord>,
) {
    use std::sync::mpsc::RecvTimeoutError;
    loop {
        match rx.recv_timeout(std::time::Duration::from_secs(1)) {
            Ok(record) => {
                telemetry_roll(&mut rolling);
                if let Err(error) = rolling.current().write_telemetry(&record) {
                    eprintln!("[live_db] telemetry write failed: {error}");
                }
            }
            // Keep ticking while idle so the next day is pre-opened and swapped on time.
            Err(RecvTimeoutError::Timeout) => telemetry_roll(&mut rolling),
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
    if let Err(error) = rolling.current().flush() {
        eprintln!("[live_db] telemetry flush failed: {error}");
    }
}

#[cfg(unix)]
struct LiveDashboard {
    snapshots: uets_gui::SocketSnapshotSource,
    gui_socket: PathBuf,
    root: PathBuf,
    executable: PathBuf,
    log_dir: PathBuf,
    live_db_root: PathBuf,
    session_id: String,
    telemetry: Option<TelemetryWriter>,
    control_dir: PathBuf,
    active_file: PathBuf,
    instance_state_file: PathBuf,
    suppressing_persistence: bool,
    last_telemetry_sample: std::time::Instant,
    instances: std::collections::BTreeMap<String, ManagedInstance>,
}

#[cfg(unix)]
impl LiveDashboard {
    fn persist_instances(&self) -> Result<(), String> {
        if self.suppressing_persistence {
            return Ok(());
        }
        let instances = self
            .instances
            .iter()
            .map(|(identity, instance)| DashboardInstanceState {
                identity: identity.clone(),
                enabled: instance.enabled,
            })
            .collect::<Vec<_>>();
        write_dashboard_instances(&self.instance_state_file, &instances)
    }

    fn process_log(log_dir: &std::path::Path, file: &str) -> Result<std::fs::File, String> {
        const MAX_LOG_BYTES: u64 = 10 * 1024 * 1024;
        const ROTATED_LOG_SUFFIX: &str = ".1";
        let path = log_dir.join(file);
        if path
            .metadata()
            .is_ok_and(|metadata| metadata.len() > MAX_LOG_BYTES)
        {
            let rotated = path.with_extension(format!(
                "{}{}",
                path.extension()
                    .and_then(|value| value.to_str())
                    .unwrap_or("log"),
                ROTATED_LOG_SUFFIX
            ));
            if rotated.exists() {
                std::fs::remove_file(&rotated).map_err(|error| {
                    format!("remove old rotated log {}: {error}", rotated.display())
                })?;
            }
            std::fs::rename(&path, &rotated)
                .map_err(|error| format!("rotate process log {}: {error}", path.display()))?;
        }
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|error| format!("open logs/uetsh/{file}: {error}"))
    }

    fn add(&mut self, value: String) -> Result<(), String> {
        use uets_gui::{InstanceSnapshot, Statistics, publish_instance};
        let (strategy, asset) = parse_strategy_instance(&value)?;
        if !crate::strategy::available_strategies().contains(&strategy) {
            return Err(format!("'{strategy}' has no live UDS consumer yet"));
        }
        let identity = format!("{strategy}@{asset}");
        if self.instances.contains_key(&identity) {
            return Err(format!("{identity} already exists"));
        }
        if self
            .instances
            .values()
            .any(|instance| instance.asset == asset)
        {
            return Err(format!(
                "an instance for {asset} already exists; this feed adapter allows one strategy per asset"
            ));
        }
        publish_instance(
            &self.gui_socket,
            &InstanceSnapshot {
                strategy_id: strategy.clone(),
                asset_id: asset.clone(),
                statistics: Statistics {
                    status: Some("disabled".to_string()),
                    ..Statistics::default()
                },
                equity_history: Vec::new(),
                equity_paths: Vec::new(),
            },
        )
        .map_err(|error| format!("publish disabled status for {identity}: {error}"))?;
        self.instances.insert(
            identity,
            ManagedInstance {
                strategy,
                asset,
                worker: None,
                feed: None,
                enabled: false,
                restart_attempts: 0,
                restart_after: None,
                healthy_since: None,
            },
        );
        self.persist_instances()
    }

    fn enable(&mut self, identity: &str) -> Result<(), String> {
        use std::time::{Duration, Instant};
        use uets_gui::SnapshotSource;
        use uets_gui::publish_instance;
        let Some(instance) = self.instances.get_mut(identity) else {
            return Err(format!("unknown strategy {identity}"));
        };
        if instance.enabled {
            return Err(format!("{identity} is already enabled"));
        }
        if let Some(worker) = instance.worker.as_mut() {
            match worker.try_wait() {
                Ok(Some(_)) => instance.worker = None,
                Ok(None) => {}
                Err(error) => {
                    return Err(format!(
                        "inspect {identity} worker before enabling: {error}"
                    ));
                }
            }
        }
        let worker_was_running = instance.worker.is_some();
        if instance.worker.is_none() {
            let file = format!("strategy_{}_{}.log", instance.strategy, instance.asset);
            let log = Self::process_log(&self.log_dir, &file)?;
            let mut command = std::process::Command::new(&self.executable);
            command
                .current_dir(&self.root)
                .env("UETS_GUI_SOCKET", &self.gui_socket)
                // Each worker owns a RocksDB lock for its trade/portfolio stores.
                // Retain the run prefix while isolating per-worker sessions.
                .env(
                    "UETS_SESSION_ID",
                    format!(
                        "{}_{}_{}",
                        self.session_id, instance.strategy, instance.asset
                    ),
                )
                .env("UETS_LIVE_DB", &self.live_db_root)
                .arg("strategy")
                .arg(identity)
                .stdout(std::process::Stdio::from(
                    log.try_clone().map_err(|error| error.to_string())?,
                ))
                .stderr(std::process::Stdio::from(log));
            instance.worker = Some(
                command
                    .spawn()
                    .map_err(|error| format!("start {identity}: {error}"))?,
            );
        }
        if !worker_was_running {
            let deadline = Instant::now() + Duration::from_secs(10);
            loop {
                let snapshot = self.snapshots.snapshot();
                if snapshot.instances.iter().any(|item| {
                    item.identity() == identity
                        && item.statistics.status.as_deref() == Some("enabled")
                }) {
                    break;
                }
                if instance
                    .worker
                    .as_mut()
                    .and_then(|child| child.try_wait().ok().flatten())
                    .is_some()
                {
                    return Err(format!(
                        "worker exited during startup; inspect logs/uetsh/strategy_{}_{}.log",
                        instance.strategy, instance.asset
                    ));
                }
                if Instant::now() >= deadline {
                    return Err(format!(
                        "worker telemetry timed out; inspect logs/uetsh/strategy_{}_{}.log",
                        instance.strategy, instance.asset
                    ));
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        let file = format!("feed_{}.log", instance.asset);
        let log = Self::process_log(&self.log_dir, &file)?;
        let mut command = std::process::Command::new(&self.executable);
        command
            .current_dir(&self.root)
            .env("UETS_GUI_SOCKET", &self.gui_socket)
            .arg("feed")
            .arg(&instance.asset)
            .arg(identity)
            .stdout(std::process::Stdio::from(
                log.try_clone().map_err(|error| error.to_string())?,
            ))
            .stderr(std::process::Stdio::from(log));
        instance.feed = Some(
            command
                .spawn()
                .map_err(|error| format!("start feed for {identity}: {error}"))?,
        );
        instance.enabled = true;
        instance.healthy_since = Some(Instant::now());
        instance.restart_after = None;
        let mut status_snapshot = self
            .snapshots
            .snapshot()
            .instances
            .into_iter()
            .find(|snapshot| snapshot.identity() == identity)
            .unwrap_or_default();
        status_snapshot.strategy_id = instance.strategy.clone();
        status_snapshot.asset_id = instance.asset.clone();
        status_snapshot.statistics.status = Some("enabled".into());
        let _ = publish_instance(&self.gui_socket, &status_snapshot);
        self.persist_instances()
    }

    fn disable(&mut self, identity: &str) -> Result<(), String> {
        use uets_gui::SnapshotSource;
        use uets_gui::publish_instance;
        let mut snapshot = self
            .snapshots
            .snapshot()
            .instances
            .into_iter()
            .find(|snapshot| snapshot.identity() == identity)
            .unwrap_or_default();
        let Some(instance) = self.instances.get_mut(identity) else {
            return Err(format!("unknown strategy {identity}"));
        };
        if !instance.enabled {
            return Err(format!("{identity} is already disabled"));
        }
        if let Some(mut feed) = instance.feed.take() {
            let _ = feed.kill();
            let _ = feed.wait();
        }
        instance.enabled = false;
        instance.healthy_since = None;
        instance.restart_after = None;
        instance.restart_attempts = 0;
        self.persist_instances()?;
        snapshot.strategy_id = instance.strategy.clone();
        snapshot.asset_id = instance.asset.clone();
        snapshot.statistics.status = Some("disabled".into());
        publish_instance(&self.gui_socket, &snapshot)
            .map_err(|error| format!("publish disabled status: {error}"))
    }

    fn remove(&mut self, identity: &str) -> Result<(), String> {
        let Some(instance) = self.instances.get(identity) else {
            return Err(format!("unknown strategy {identity}"));
        };
        if instance.enabled {
            return Err("disable the strategy before deleting it".to_string());
        }
        if let Some(mut instance) = self.instances.remove(identity) {
            if let Some(mut worker) = instance.worker.take() {
                let _ = worker.kill();
                let _ = worker.wait();
            }
        }
        self.snapshots.forget_instance(identity);
        self.persist_instances()
    }

    fn supervise_children(&mut self) -> std::collections::BTreeMap<String, String> {
        use std::time::{Duration, Instant};

        const RESTART_LIMIT: u32 = 5;
        const HEALTHY_RESET: Duration = Duration::from_secs(3600);

        let now = Instant::now();
        let mut restart = Vec::new();
        let mut errors = std::collections::BTreeMap::new();
        for (identity, instance) in &mut self.instances {
            if !instance.enabled {
                continue;
            }
            if instance
                .healthy_since
                .is_some_and(|since| since.elapsed() >= HEALTHY_RESET)
            {
                instance.restart_attempts = 0;
            }

            let mut reason = None;
            for (name, child) in [
                ("feed", &mut instance.feed),
                ("worker", &mut instance.worker),
            ] {
                if let Some(process) = child.as_mut() {
                    match process.try_wait() {
                        Ok(Some(status)) => {
                            *child = None;
                            reason.get_or_insert_with(|| format!("{name} exited with {status}"));
                        }
                        Ok(None) => {}
                        Err(error) => {
                            reason.get_or_insert_with(|| {
                                format!("could not inspect {name} process: {error}")
                            });
                        }
                    }
                } else {
                    reason.get_or_insert_with(|| format!("{name} process is not running"));
                }
            }

            let Some(reason) = reason else {
                continue;
            };
            if instance.restart_attempts >= RESTART_LIMIT {
                errors.insert(
                    identity.clone(),
                    format!("{reason}; automatic restart limit ({RESTART_LIMIT}) reached"),
                );
                continue;
            }
            let deadline = *instance.restart_after.get_or_insert_with(|| {
                now + uets::aggregator::supervisor::backoff(instance.restart_attempts + 1)
            });
            if now >= deadline {
                eprintln!("[supervisor] {identity}: {reason}; restarting");
                restart.push((identity.clone(), reason));
            } else {
                errors.insert(
                    identity.clone(),
                    format!("{reason}; restart scheduled at {deadline:?}"),
                );
            }
        }

        for (identity, reason) in restart {
            if let Err(error) = self.restart_instance(&identity, &reason) {
                errors.insert(
                    identity.clone(),
                    format!("{reason}; restart failed: {error}"),
                );
            }
        }
        errors
    }

    fn restart_instance(&mut self, identity: &str, reason: &str) -> Result<(), String> {
        let Some(instance) = self.instances.get_mut(identity) else {
            return Err(format!("unknown strategy {identity}"));
        };
        if !instance.enabled {
            return Ok(());
        }

        stop_child(&mut instance.feed, &format!("{identity} feed"))?;
        stop_child(&mut instance.worker, &format!("{identity} worker"))?;
        instance.enabled = false;
        instance.restart_attempts += 1;
        instance.restart_after = None;
        eprintln!(
            "[supervisor] restarting {identity} after {reason} (attempt {})",
            instance.restart_attempts
        );

        match self.enable(identity) {
            Ok(()) => Ok(()),
            Err(error) => {
                let Some(instance) = self.instances.get_mut(identity) else {
                    return Err(error);
                };
                instance.enabled = true;
                instance.healthy_since = None;
                instance.restart_after = Some(
                    std::time::Instant::now()
                        + uets::aggregator::supervisor::backoff(instance.restart_attempts + 1),
                );
                Err(error)
            }
        }
    }
}

#[cfg(unix)]
fn stop_child(child: &mut Option<std::process::Child>, label: &str) -> Result<(), String> {
    let Some(mut process) = child.take() else {
        return Ok(());
    };
    if process
        .try_wait()
        .map_err(|error| format!("inspect {label}: {error}"))?
        .is_none()
    {
        if let Err(kill_error) = process.kill() {
            if process
                .try_wait()
                .map_err(|error| format!("inspect {label} after kill error: {error}"))?
                .is_none()
            {
                return Err(format!("stop {label}: {kill_error}"));
            }
        }
    }
    process
        .wait()
        .map_err(|error| format!("reap {label}: {error}"))?;
    Ok(())
}

#[allow(dead_code)]
fn apply_supervisor_errors(
    snapshot: &mut uets_gui::DashboardSnapshot,
    errors: &std::collections::BTreeMap<String, String>,
) {
    for instance in &mut snapshot.instances {
        let identity = instance.identity();
        if let Some(error) = errors.get(&identity) {
            instance.statistics.status = Some("error".into());
            instance.statistics.last_error = Some(format!(
                "{error}; inspect logs/uetsh/feed_{}.log and logs/uetsh/strategy_{}_{}.log",
                instance.asset_id, instance.strategy_id, instance.asset_id
            ));
        }
    }
}

#[cfg(unix)]
impl uets_gui::SnapshotSource for LiveDashboard {
    fn snapshot(&mut self) -> uets_gui::DashboardSnapshot {
        let supervisor_errors = self.supervise_children();
        let mut snapshot = self.snapshots.snapshot();
        apply_supervisor_errors(&mut snapshot, &supervisor_errors);
        if self.last_telemetry_sample.elapsed() >= std::time::Duration::from_secs(1) {
            use uets_db::{ConnectionTelemetry, SchemaVersion, TelemetryRecord};
            let connections = snapshot
                .instances
                .iter()
                .filter_map(|item| {
                    let managed = self.instances.get_mut(&item.identity())?;
                    let worker_running = managed.worker.as_mut().is_some_and(|worker| {
                        worker.try_wait().is_ok_and(|status| status.is_none())
                    });
                    if !worker_running {
                        return None;
                    }
                    let stats = &item.statistics;
                    Some(ConnectionTelemetry {
                        strategy_id: item.strategy_id.clone(),
                        asset_id: item.asset_id.clone(),
                        ram_mb: stats.memory_mb,
                        cpu_percent: stats.cpu_percent,
                        latency_mean_ms: stats.processing_latency_mean_ms,
                        latency_sum_ms: stats.latency_sum_ms.unwrap_or_default(),
                        latency_observations: stats.latency_observations.unwrap_or(0),
                        latency_p95_ms: stats.latency_p95_ms,
                        latency_p99_ms: stats.latency_p99_ms,
                        public_ping_rtt_ms: stats.public_ping_rtt_ms,
                        public_ping_rtt_mean_ms: stats.public_ping_rtt_mean_ms,
                        public_ping_rtt_p95_ms: stats.public_ping_rtt_p95_ms,
                        public_ping_rtt_samples: stats.public_ping_rtt_samples.unwrap_or(0),
                        order_ack_rtt_ms: stats.order_ack_rtt_ms,
                        order_ack_rtt_mean_ms: stats.order_ack_rtt_mean_ms,
                        order_ack_rtt_p95_ms: stats.order_ack_rtt_p95_ms,
                        order_ack_rtt_samples: stats.order_ack_rtt_samples.unwrap_or(0),
                    })
                })
                .collect::<Vec<_>>();
            let total_ram_mb = connections.iter().filter_map(|c| c.ram_mb).sum();
            let total_cpu_percent = connections.iter().filter_map(|c| c.cpu_percent).sum();
            let latency_observations = connections
                .iter()
                .map(|c| c.latency_observations)
                .fold(0u64, u64::saturating_add);
            let latency_mean_ms = (latency_observations > 0).then(|| {
                connections.iter().map(|c| c.latency_sum_ms).sum::<f64>()
                    / latency_observations as f64
            });
            let latency_sum_ms = connections.iter().map(|c| c.latency_sum_ms).sum::<f64>();
            let timestamp_ms = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis() as u64;
            let record = TelemetryRecord {
                schema: SchemaVersion { major: 1, minor: 1 },
                session_id: self.session_id.clone(),
                timestamp_ms,
                connection_count: connections.len(),
                total_ram_mb,
                total_cpu_percent,
                latency_mean_ms,
                latency_sum_ms,
                latency_observations,
                connections,
            };
            // Non-blocking hand-off to the telemetry writer thread (never waits on disk).
            if let Some(writer) = self.telemetry.as_ref() {
                writer.submit(record);
            }
            self.last_telemetry_sample = std::time::Instant::now();
        }
        snapshot
    }

    fn control(&mut self, command: uets_gui::StrategyCommand) -> Result<(), String> {
        match command {
            uets_gui::StrategyCommand::Add(identity) => self.add(identity),
            uets_gui::StrategyCommand::Toggle(identity) => {
                if self
                    .instances
                    .get(&identity)
                    .is_some_and(|instance| instance.enabled)
                {
                    self.disable(&identity)
                } else {
                    self.enable(&identity)
                }
            }
            uets_gui::StrategyCommand::Remove(identity) => self.remove(&identity),
        }
    }
}

#[cfg(unix)]
impl Drop for LiveDashboard {
    fn drop(&mut self) {
        let marker_pid = std::fs::read_to_string(&self.active_file)
            .ok()
            .and_then(|value| value.trim().parse::<u32>().ok());
        if marker_pid == Some(std::process::id()) {
            if let Err(error) = std::fs::remove_file(&self.active_file) {
                if error.kind() != std::io::ErrorKind::NotFound {
                    eprintln!("[live_db] remove active marker failed: {error}");
                }
            }
        }
        if let Some(writer) = self.telemetry.take() {
            writer.shutdown();
        }
        for instance in self.instances.values_mut() {
            if let Some(mut child) = instance.feed.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
            if let Some(mut child) = instance.worker.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

#[cfg(not(unix))]
fn run_live_system(_requested: &[String], _reuse_rocksdb: bool) -> Result<(), String> {
    Err("the live UETS runner requires Unix-domain sockets; run it on Linux or in Docker".into())
}

/// Live capture orchestration: websockets -> merge -> the 128-column CSV.
///
/// This mirrors `uets::connectors::binance::websocket::live::run_capture` but fixes two defects
/// that could not be fixed there (`live.rs` is frozen; only this file may
/// change -- see `docs/system_design/uetsh.md` for the network history):
///
/// * **No aggTrades in the output.** On some networks `fstream.binance.com`
///   serves the depth stream but delivers *zero* `@aggTrade` frames (the
///   exact symptom documented under "Binance futures data degraded on some
///   networks"). This capture keeps the futures trade feed but also
///   subscribes to the proven spot feed (`stream.binance.com:9443`); when
///   the futures feed stays silent for [`TRADE_FALLBACK`] the spot feed is
///   added, and single-venue ownership guarantees at most one trade venue
///   contributes rows at a time.
/// * **UNSEEDED/STALE book.** The old flow seeded *before* connecting and
///   gave up after one attempt. Here the sockets connect first, incoming
///   events are staged until a REST snapshot lands (so the snapshot covers
///   every buffered diff -- no phantom startup gap), and a background thread
///   retries the seed forever, doubling as the gap re-seed.
mod record {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

    use stream_handler::{BookSnapshot, CsvRecorder, MarketEvent, Merger, ReorderBuffer};
    use tungstenite::{Message, connect};

    use super::live;

    /// No frames at all for this long (sockets connected but silent) -> give up.
    const STALL_TIMEOUT: Duration = Duration::from_secs(30);
    /// No *seed* for this long -> give up (REST unreachable despite retries).
    const SEED_TIMEOUT: Duration = Duration::from_secs(60);
    /// Poll interval of the seed / re-seed thread while a seed is needed.
    const RESEED_POLL: Duration = Duration::from_millis(500);
    /// Backoff after a failed seed attempt (bounds DNS-failure log spam).
    const RESEED_BACKOFF: Duration = Duration::from_secs(3);
    /// Heartbeat cadence.
    const HEARTBEAT: Duration = Duration::from_secs(1);
    /// Futures trade feed silent this long -> also subscribe the spot feed.
    const TRADE_FALLBACK: Duration = Duration::from_secs(10);
    /// Current trade venue silent this long -> ownership may move to the other feed.
    const VENUE_TAKEOVER: Duration = Duration::from_secs(30);
    /// Cap on events buffered before the first successful seed.
    const STAGE_CAP: usize = 50_000;
    /// Reorder buffer capacity (matches `live::run_capture`).
    const REORDER_CAP: usize = 65_536;

    pub(crate) const VENUE_NONE: u8 = 0;
    pub(crate) const VENUE_FUTURES: u8 = 1;
    pub(crate) const VENUE_SPOT: u8 = 2;

    fn now_ms() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }

    fn venue_name(venue: u8) -> &'static str {
        match venue {
            VENUE_FUTURES => "futures",
            VENUE_SPOT => "spot",
            _ => "none",
        }
    }

    /// Shared, mutex-guarded capture state.
    ///
    /// Both websocket threads push into this; emission order is decided in
    /// exactly one place: the [`ReorderBuffer`].
    pub(crate) struct Capture {
        pub(crate) merger: Merger,
        pub(crate) reorder: ReorderBuffer,
        csv: CsvRecorder,
        /// A gap was detected; the seed thread re-seeds while this is set.
        pub(crate) reseeds_pending: bool,
        /// False until the first REST snapshot has been applied.
        pub(crate) seeded: bool,
        /// Events received before the first seed, held until it lands.
        staged: Vec<MarketEvent>,
        /// Events dropped because the pre-seed buffer was full.
        staged_dropped: u64,
        /// Diffs dropped because the snapshot already covers them (the
        /// Binance "discard events with `u < lastUpdateId`" rule).
        covered_dropped: u64,
        /// Trade rows refused because the other venue owns the trade stream.
        foreign_dropped: u64,
        /// Every event that entered [`Capture::offer`], seeded or not.
        pub(crate) events_seen: u64,
        /// Venue currently allowed to emit trade rows.
        pub(crate) trade_owner: u8,
        /// When the owner last emitted a trade (drives takeover/fallback).
        pub(crate) last_owner_trade_ms: u64,
    }

    impl Capture {
        /// Open (or append to) the capture file and write the header
        /// immediately, so a capture that never connects still leaves a
        /// readable CSV.
        pub(crate) fn new(
            path: &std::path::Path,
            append: bool,
            levels: usize,
            lateness_ms: i64,
        ) -> Result<Self, String> {
            let csv = if append {
                CsvRecorder::append(path)
            } else {
                CsvRecorder::create(path)
            }
            // One row, one syscall.
            //
            // This is the live capture path, and its output is read by a human
            // or a trader watching the file *while it is being written*. The
            // previous `.flush_every(64)` batched 64 rows -- roughly a minute
            // of market time -- into the OS at once, so the file sat flat and
            // then jumped. Measured: 104 of 116 samples had zero new rows and
            // 5 had >=20, which is exactly that flat-then-burst profile.
            //
            // At ~10 rows/s the syscall cost is irrelevant; what matters is
            // that a row lands on disk when it is produced, not a minute later.
            // The reorder buffer is what actually decides *when* a row becomes
            // emittable, and that is a separate problem (see the watermark
            // note on `Capture::emit`); this only removes the sink-side batching.
            .map_err(|e| e.to_string())?
            .flush_every(1);
            let mut capture = Self {
                merger: Merger::new(levels),
                reorder: ReorderBuffer::new(lateness_ms, REORDER_CAP),
                csv,
                reseeds_pending: false,
                seeded: false,
                staged: Vec::new(),
                staged_dropped: 0,
                covered_dropped: 0,
                foreign_dropped: 0,
                events_seen: 0,
                trade_owner: VENUE_NONE,
                last_owner_trade_ms: now_ms(),
            };
            capture.csv.write_header().map_err(|e| e.to_string())?;
            capture.csv.flush().map_err(|e| e.to_string())?;
            Ok(capture)
        }

        /// Single-venue ownership for trade rows.
        ///
        /// The first venue to deliver a trade claims the stream. Ownership
        /// moves to the other feed only after the owner has been silent for
        /// [`VENUE_TAKEOVER`], so a healthy feed is never overruled and a
        /// dead one never blocks recovery. Returns false when the event must
        /// be dropped.
        fn claim_trade(&mut self, venue: u8) -> bool {
            if venue == VENUE_NONE {
                return true;
            }
            let now = now_ms();
            if self.trade_owner == venue {
                self.last_owner_trade_ms = now;
                return true;
            }
            if self.trade_owner == VENUE_NONE {
                self.trade_owner = venue;
                self.last_owner_trade_ms = now;
                eprintln!("[capture] trade source: {}", venue_name(venue));
                return true;
            }
            if now.saturating_sub(self.last_owner_trade_ms) >= VENUE_TAKEOVER.as_millis() as u64 {
                eprintln!(
                    "[capture] trade source: {} -> {} (old source silent {:?})",
                    venue_name(self.trade_owner),
                    venue_name(venue),
                    VENUE_TAKEOVER
                );
                self.trade_owner = venue;
                self.last_owner_trade_ms = now;
                return true;
            }
            self.foreign_dropped += 1;
            false
        }

        /// Accept one event: gate trades by venue, stage until seeded, then emit.
        pub(crate) fn offer(&mut self, event: MarketEvent, venue: u8) -> Result<u64, String> {
            self.events_seen += 1;
            if matches!(event, MarketEvent::Trade(_)) && !self.claim_trade(venue) {
                return Ok(0);
            }
            if !self.seeded {
                if self.staged.len() < STAGE_CAP {
                    self.staged.push(event);
                } else {
                    self.staged_dropped += 1;
                }
                return Ok(0);
            }
            self.emit(event)
        }

        /// Merge one already-reordered event and write its row.
        ///
        /// Shared by the live path ([`Capture::emit`]) and the shutdown path
        /// ([`Capture::flush_pending`]), so both apply the covered-diff rule
        /// and both flag re-seeds identically.
        fn write_ready(&mut self, event: MarketEvent) -> Result<u64, String> {
            // Binance sync rule: drop diffs the snapshot already covers.
            // Without this, applying an old diff after a fresh seed would
            // rewind book levels the seed has superseded. A re-seed lands
            // directly on the merger, so diffs waiting in the reorder buffer
            // can become covered at any moment -- checked here for both paths.
            if let MarketEvent::Diff(frame) = &event
                && let Some(last) = self.merger.state().last_update_id
                && frame.final_update_id <= last
            {
                self.covered_dropped += 1;
                return Ok(0);
            }
            let (row, outcome) = self.merger.merge_event(event);
            if outcome.needs_reseed {
                // Visible, not silent: the book is wrong until the seed
                // thread lands a fresh snapshot.
                self.reseeds_pending = true;
            }
            self.csv
                .write_row(&mut self.merger, &row)
                .map_err(|e| e.to_string())?;
            Ok(1)
        }

        /// Merge one event and write whatever rows become emittable.
        fn emit(&mut self, event: MarketEvent) -> Result<u64, String> {
            let ready = self.reorder.push(event);
            let mut written = 0;
            for ready_event in ready {
                written += self.write_ready(ready_event)?;
            }
            Ok(written)
        }

        /// Apply a REST snapshot, then flush everything staged before it.
        ///
        /// Staged diffs covered by the snapshot vanish under the same rule as
        /// in [`Capture::emit`], so the first applied diff joins the snapshot
        /// without a phantom gap.
        pub(crate) fn apply_seed(&mut self, snapshot: &BookSnapshot) -> Result<u64, String> {
            self.merger.apply_seed(snapshot);
            self.seeded = true;
            self.reseeds_pending = false;
            let staged = std::mem::take(&mut self.staged);
            let mut written = 0;
            for event in staged {
                written += self.emit(event)?;
            }
            Ok(written)
        }

        /// Emit everything still held by the reorder buffer (shutdown path).
        ///
        /// Drained events go straight to the merger -- pushing them back
        /// through [`Capture::emit`] would only re-buffer them behind the
        /// lateness window and lose them on exit.
        pub(crate) fn flush_pending(&mut self) -> Result<u64, String> {
            let mut written = 0;
            for event in self.reorder.flush() {
                written += self.write_ready(event)?;
            }
            Ok(written)
        }
    }

    /// Merge one event and count it against the row cap.
    fn push(
        shared: &Arc<Mutex<Capture>>,
        rows_seen: &Arc<AtomicU64>,
        keep: &Arc<AtomicBool>,
        max_rows: Option<u64>,
        event: MarketEvent,
        venue: u8,
    ) {
        let Ok(mut guard) = shared.lock() else { return };
        match guard.offer(event, venue) {
            Ok(written) => {
                let total = rows_seen.fetch_add(written, Ordering::Relaxed) + written;
                if max_rows.is_some_and(|limit| total >= limit) {
                    keep.store(false, Ordering::Relaxed);
                }
            }
            Err(e) => {
                eprintln!("[capture] write failed: {e}");
                keep.store(false, Ordering::Relaxed);
            }
        }
    }

    /// Fire-and-forget reconnecting stream thread (same shape as the private
    /// helper in `live.rs`, plus the venue tag that gates trade rows).
    fn spawn_stream(
        url: String,
        venue: u8,
        parser: fn(&str) -> Option<MarketEvent>,
        shared: Arc<Mutex<Capture>>,
        rows_seen: Arc<AtomicU64>,
        keep: Arc<AtomicBool>,
        max_rows: Option<u64>,
    ) {
        std::thread::spawn(move || {
            loop {
                match connect(url.as_str()) {
                    Ok((mut ws, _)) => {
                        eprintln!("[capture] connected: {url}");
                        loop {
                            match ws.read() {
                                Ok(Message::Text(text)) => {
                                    if let Some(event) = parser(&text) {
                                        push(&shared, &rows_seen, &keep, max_rows, event, venue);
                                    }
                                }
                                Ok(Message::Ping(_))
                                | Ok(Message::Pong(_))
                                | Ok(Message::Binary(_))
                                | Ok(Message::Frame(_)) => (),
                                Ok(Message::Close(frame)) => {
                                    eprintln!(
                                        "[capture] closed by server: {:?} ({url})",
                                        frame.map(|f| f.code)
                                    );
                                    break;
                                }
                                Err(e) => {
                                    eprintln!("[capture] socket error: {e} ({url})");
                                    break;
                                }
                            }
                        }
                    }
                    Err(e) => eprintln!("[capture] connect failed: {e} ({url})"),
                }
                if !keep.load(Ordering::Relaxed) {
                    break;
                }
                eprintln!("[capture] reconnecting in 3s... ({url})");
                std::thread::sleep(Duration::from_secs(3));
            }
        });
    }

    /// Background seed thread: applies the first REST snapshot (retrying
    /// until it lands) and keeps re-seeding after sequence gaps.
    ///
    /// The old flow attempted the seed exactly once, *before* connecting, and
    /// never again -- one dropped DNS answer left the book UNSEEDED forever.
    /// This thread makes the seed self-healing: it runs while `!seeded` or
    /// while `reseeds_pending`, and backs off between failures so a dead
    /// resolver produces a line every few seconds instead of a firehose.
    fn spawn_seed_thread(
        symbol: String,
        capture: Arc<Mutex<Capture>>,
        rows_seen: Arc<AtomicU64>,
        keep: Arc<AtomicBool>,
        max_rows: Option<u64>,
    ) {
        std::thread::spawn(move || {
            let mut attempts = 0u32;
            while keep.load(Ordering::Relaxed) {
                let needed = capture
                    .lock()
                    .map(|g| !g.seeded || g.reseeds_pending)
                    .unwrap_or(false);
                if !needed {
                    std::thread::sleep(RESEED_POLL);
                    continue;
                }
                attempts += 1;
                match live::seed_from_rest(&symbol) {
                    Ok(snapshot) => {
                        let outcome = {
                            let mut guard = match capture.lock() {
                                Ok(g) => g,
                                Err(_) => return,
                            };
                            let seeded = guard.seeded;
                            guard.apply_seed(&snapshot).map(|written| (seeded, written))
                        };
                        match outcome {
                            Ok((was_seeded, written)) => {
                                let total =
                                    rows_seen.fetch_add(written, Ordering::Relaxed) + written;
                                if max_rows.is_some_and(|limit| total >= limit) {
                                    keep.store(false, Ordering::Relaxed);
                                }
                                if was_seeded {
                                    eprintln!("[capture] book re-seeded after a sequence gap");
                                } else {
                                    eprintln!(
                                        "[capture] book seeded from REST (attempt {attempts})"
                                    );
                                }
                            }
                            Err(e) => {
                                eprintln!("[capture] write failed after seed: {e}");
                                keep.store(false, Ordering::Relaxed);
                                return;
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("[capture] REST seed attempt {attempts} failed: {e}");
                        std::thread::sleep(RESEED_BACKOFF);
                    }
                }
            }
        });
    }

    /// Run a live capture until interrupted, or until `max_rows` is reached.
    ///
    /// Ordering matters: sockets connect *first*, events are staged, and the
    /// seed thread lands the REST snapshot whenever the network allows. That
    /// is the reverse of the old flow and eliminates both the "UNSEEDED
    /// forever" state (the seed is retried until it succeeds) and the
    /// phantom startup gap (the snapshot covers every buffered diff).
    pub(crate) fn run(config: super::live::CaptureConfig) -> Result<(), String> {
        let symbol = config.symbol.to_lowercase();
        let keep_running = Arc::new(AtomicBool::new(true));
        let rows_seen = Arc::new(AtomicU64::new(0));

        let capture = Arc::new(Mutex::new(Capture::new(
            &config.output,
            config.append,
            config.levels,
            config.lateness_ms,
        )?));

        eprintln!("[capture] output   {}", config.output.display());
        eprintln!("[capture] symbol   {}", config.symbol);
        eprintln!("[capture] columns  {}", stream_handler::schema().len());

        let max_rows = config.max_rows;

        // 1. Sockets first; events stage until the seed lands.
        spawn_stream(
            format!("wss://fstream.binance.com/stream?streams={symbol}@depth@100ms"),
            VENUE_NONE,
            live::parse_diff,
            Arc::clone(&capture),
            Arc::clone(&rows_seen),
            Arc::clone(&keep_running),
            max_rows,
        );
        spawn_stream(
            format!("wss://fstream.binance.com/stream?streams={symbol}@aggTrade"),
            VENUE_FUTURES,
            live::parse_trade,
            Arc::clone(&capture),
            Arc::clone(&rows_seen),
            Arc::clone(&keep_running),
            max_rows,
        );

        // 2. Seed thread: first snapshot + every gap re-seed, retrying forever.
        spawn_seed_thread(
            config.symbol.clone(),
            Arc::clone(&capture),
            Arc::clone(&rows_seen),
            Arc::clone(&keep_running),
            max_rows,
        );

        // 3. Fallback trade feed (spot). Spawned lazily from the heartbeat
        //    once the futures feed proves silent, so a healthy network keeps
        //    historical futures parity and a broken one still gets trades.
        let mut spot_spawned = false;

        let started = Instant::now();
        let mut last_beat = Duration::ZERO;

        loop {
            std::thread::sleep(Duration::from_millis(200));
            let total = rows_seen.load(Ordering::Relaxed);
            if max_rows.is_some_and(|limit| total >= limit) {
                break;
            }
            if !keep_running.load(Ordering::Relaxed) {
                break;
            }

            let (seeded, events_seen, trade_owner, last_owner_trade_ms) = {
                let guard = capture.lock().expect("capture mutex poisoned");
                (
                    guard.seeded,
                    guard.events_seen,
                    guard.trade_owner,
                    guard.last_owner_trade_ms,
                )
            };

            // Stall guards: distinguish "no network at all" from "REST seed
            // unreachable" -- both otherwise look like a hung capture.
            let elapsed = started.elapsed();
            if events_seen == 0 && elapsed > STALL_TIMEOUT {
                keep_running.store(false, Ordering::Relaxed);
                return Err(format!(
                    "no market data received within {:?}: cannot reach the websockets. \
                     Check the network, then retry.",
                    STALL_TIMEOUT
                ));
            }
            if !seeded && elapsed > SEED_TIMEOUT {
                keep_running.store(false, Ordering::Relaxed);
                return Err(format!(
                    "REST depth seed failed for {:?}: the book cannot be trusted. \
                     Check DNS/VPN for fapi.binance.com, then retry.",
                    SEED_TIMEOUT
                ));
            }

            // Lazy spot fallback: no trade venue has produced anything for
            // TRADE_FALLBACK while the capture is demonstrably alive, so the
            // documented futures-aggTrade-silent network loses no data.
            if seeded && !spot_spawned && elapsed >= TRADE_FALLBACK {
                let silent_for = now_ms().saturating_sub(last_owner_trade_ms);
                if silent_for >= TRADE_FALLBACK.as_millis() as u64 {
                    spot_spawned = true;
                    eprintln!(
                        "[capture] no aggTrade for {TRADE_FALLBACK:?} -- also subscribing \
                         the spot feed (stream.binance.com:9443)"
                    );
                    spawn_stream(
                        format!("wss://stream.binance.com:9443/ws/{symbol}@aggTrade"),
                        VENUE_SPOT,
                        live::parse_trade,
                        Arc::clone(&capture),
                        Arc::clone(&rows_seen),
                        Arc::clone(&keep_running),
                        max_rows,
                    );
                }
            }

            // Heartbeat: the evidence a capture is alive and the book is sound.
            if elapsed - last_beat >= HEARTBEAT {
                last_beat = elapsed;
                let (book_ok, gaps, seeds, staged_left, trades) = {
                    let guard = capture.lock().expect("capture mutex poisoned");
                    let c = guard.merger.counters();
                    (
                        guard.merger.state().book_valid(),
                        c.gaps,
                        c.seeds_applied,
                        guard.staged.len(),
                        c.trades,
                    )
                };
                eprintln!(
                    "[capture] rows={total} book={} trades={trades} venue={} \
                     staged={staged_left} gaps={gaps} seeds={seeds}",
                    if book_ok { "valid" } else { "UNSEEDED/STALE" },
                    venue_name(trade_owner),
                );
            }
        }
        keep_running.store(false, Ordering::Relaxed);

        let mut guard = capture.lock().expect("capture mutex poisoned");
        let trailing = guard.flush_pending()?;
        guard.csv.flush().map_err(|e| e.to_string())?;
        let counters = guard.merger.counters();
        eprintln!(
            "[capture] wrote {} rows ({trailing} trailing)",
            guard.csv.rows_written()
        );
        eprintln!(
            "[capture] applied={} diffs={} trades={} gaps={} seeds={} \
             covered_dropped={} foreign_dropped={} staged_dropped={} venue={}",
            counters.events_applied,
            counters.diff_frames,
            counters.trades,
            counters.gaps,
            counters.seeds_applied,
            guard.covered_dropped,
            guard.foreign_dropped,
            guard.staged_dropped,
            venue_name(guard.trade_owner),
        );
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use stream_handler::schema;

        fn temp(name: &str) -> std::path::PathBuf {
            let mut p = std::env::temp_dir();
            p.push(format!("uets_record_{name}.csv"));
            let _ = std::fs::remove_file(&p);
            p
        }

        fn seed(id: u64) -> BookSnapshot {
            BookSnapshot {
                last_update_id: id,
                bids: vec![(108_663.2, 0.095), (108_662.9, 0.553)],
                asks: vec![(108_666.0, 0.004), (108_668.8, 0.002)],
            }
        }

        fn diff(text: &str) -> MarketEvent {
            live::parse_diff(text).expect("diff frame")
        }

        fn trade(text: &str) -> MarketEvent {
            live::parse_trade(text).expect("trade frame")
        }

        const DIFF_OLD: &str =
            r#"{"e":"depthUpdate","E":1751245200083,"U":1,"u":900,"pu":0,"b":[],"a":[]}"#;
        const DIFF_SPANS: &str = r#"{"e":"depthUpdate","E":1751245200406,"U":901,"u":1100,"pu":900,"b":[["108663.2","9.141"]],"a":[["108665.6","12.556"]]}"#;
        const TRADE_WIRE: &str = r#"{"e":"aggTrade","E":1751245200354,"a":2773899591,"p":"108665.6","q":"0.002","f":6438488841,"l":6438488841,"T":1751245200354,"m":true}"#;

        #[test]
        fn events_stage_until_the_seed_then_flush_without_a_phantom_gap() {
            let path = temp("staged");
            let mut cap = Capture::new(&path, false, 20, 1_000).expect("open");

            // Before the seed nothing is written: an unseeded book would put
            // wrong book_state__* values on disk.
            assert_eq!(cap.offer(diff(DIFF_OLD), VENUE_NONE).unwrap(), 0);
            assert_eq!(cap.offer(trade(TRADE_WIRE), VENUE_FUTURES).unwrap(), 0);
            assert_eq!(cap.offer(diff(DIFF_SPANS), VENUE_NONE).unwrap(), 0);
            assert_eq!(cap.events_seen, 3);

            // Seed at id 1000: DIFF_OLD (u=900) is covered and must vanish;
            // DIFF_SPANS (u=1100 > 1000) joins without flagging a gap.
            // The reorder buffer still holds both survivors behind its
            // lateness window, so nothing reaches the file yet.
            let written = cap.apply_seed(&seed(1_000)).expect("seed");
            assert_eq!(written, 0, "rows wait in the reorder buffer");
            assert!(!cap.reseeds_pending, "no phantom gap from covered diffs");
            assert!(cap.merger.state().book_valid());

            // A covered diff arriving after the seed is also dropped.
            assert_eq!(cap.offer(diff(DIFF_OLD), VENUE_NONE).unwrap(), 0);

            let trailing = cap.flush_pending().expect("flush");
            assert_eq!(trailing, 2, "trade + spanning diff become rows");
            cap.csv.flush().expect("csv flush");

            let text = std::fs::read_to_string(&path).expect("read back");
            let rows: Vec<&str> = text.lines().collect();
            assert_eq!(rows.len(), 3, "header + two rows");
            let width = rows[0].split(',').count();
            assert_eq!(width, schema().len(), "header matches schema");
            for row in &rows {
                assert_eq!(row.split(',').count(), width, "no column shift");
            }
            assert!(
                rows[1].contains("TRADE") || rows[2].contains("TRADE"),
                "a TRADE row"
            );
            let _ = std::fs::remove_file(&path);
        }

        #[test]
        fn trade_venue_ownership_is_exclusive_and_self_healing() {
            let path = temp("venue");
            let mut cap = Capture::new(&path, false, 20, 1_000).expect("open");
            cap.apply_seed(&seed(1_000)).expect("seed");

            // First claim wins; the other venue is refused while the owner is alive.
            assert_eq!(cap.offer(trade(TRADE_WIRE), VENUE_FUTURES).unwrap(), 0);
            assert_eq!(cap.trade_owner, VENUE_FUTURES);
            assert_eq!(cap.offer(trade(TRADE_WIRE), VENUE_SPOT).unwrap(), 0);
            assert_eq!(cap.trade_owner, VENUE_FUTURES, "no takeover while fresh");
            assert_eq!(cap.foreign_dropped, 1);

            // Owner silent past VENUE_TAKEOVER -> ownership moves.
            cap.last_owner_trade_ms =
                now_ms().saturating_sub(VENUE_TAKEOVER.as_millis() as u64 + 1_000);
            assert_eq!(cap.offer(trade(TRADE_WIRE), VENUE_SPOT).unwrap(), 0);
            assert_eq!(cap.trade_owner, VENUE_SPOT, "takeover after silence");
            assert_eq!(cap.offer(trade(TRADE_WIRE), VENUE_FUTURES).unwrap(), 0);
            assert_eq!(cap.foreign_dropped, 2, "old owner now refused");

            let _ = std::fs::remove_file(&path);
        }

        #[test]
        fn a_fresh_seed_supersedes_older_diffs() {
            let path = temp("reseed");
            let mut cap = Capture::new(&path, false, 20, 1_000).expect("open");
            cap.apply_seed(&seed(1_000)).expect("first seed");

            // Gap -> re-seed at a much higher id; diffs below it are stale.
            cap.reseeds_pending = true;
            cap.apply_seed(&seed(5_000)).expect("second seed");
            assert!(!cap.reseeds_pending, "seed clears the re-seed flag");
            assert_eq!(cap.offer(diff(DIFF_SPANS), VENUE_NONE).unwrap(), 0);
            assert_eq!(cap.flush_pending().unwrap(), 0, "u=1100 <= 5000 dropped");

            let _ = std::fs::remove_file(&path);
        }
    }
}

#[cfg(test)]
mod strategy_tests {
    //! The executor knows the compiled strategies and can switch bundles.
    //! switch their state builders / feature builders on demand.

    use super::*;
    use uets::core::feature::FeatureRow;
    use uets::core::strategy::{Decision, MarketState, Position};

    fn row(price: f64) -> FeatureRow {
        let mut row = FeatureRow::new();
        row.insert("price", price);
        row
    }

    fn state(feature: &str, value: f64) -> MarketState {
        let mut features = FeatureRow::new();
        features.insert(feature, value);
        MarketState {
            features,
            position: Position::Flat,
            sequence: 1,
        }
    }

    #[test]
    fn the_executor_knows_both_strategies_on_disk_and_in_the_binary() {
        let switch = StrategySwitch::new();
        let available = switch.available();
        assert!(available.iter().any(|name| name == "ofmr"));
        assert!(available.iter().any(|name| name == "example_strategy"));
        let discovered = switch.discovered();
        assert!(discovered.contains(&"ofmr".to_string()));
        assert!(discovered.contains(&"example_strategy".to_string()));
        for dir in &discovered {
            assert!(
                available.iter().any(|name| name == dir),
                "folder {dir} has no compiled module"
            );
        }
    }

    #[test]
    fn selecting_ofmr_returns_ofmrs_builders() {
        let mut switch = StrategySwitch::new();
        assert!(
            switch.state_builder().is_err(),
            "nothing selected yet is an error, not a default"
        );

        switch.select("ofmr").unwrap();
        assert_eq!(switch.active(), Some("ofmr"));

        // Its feature builder computes Column_0..Column_14...
        let outputs = {
            let features = switch.feature_builder_mut().unwrap();
            let mut input = row(100.0);
            input.insert("event_time_ms", 1_000.0);
            let computed_result = features.compute_features(&input);
            assert!(
                computed_result.is_ok(),
                "OFMR feature computation failed: {computed_result:?}"
            );
            let Some(computed) = computed_result.ok() else {
                return;
            };
            for i in 0..15 {
                assert!(
                    computed.contains(&format!("Column_{i}")),
                    "missing Column_{i}"
                );
            }
            features.output_names()
        };
        assert_eq!(outputs.len(), 15);
        assert_eq!(outputs[0], "Column_0");
        assert_eq!(outputs[14], "Column_14");

        // ...and its state builder holds when features are missing.
        let builder = switch.state_builder().unwrap();
        let empty = FeatureRow::new();
        let st = MarketState {
            features: empty,
            position: Position::Flat,
            sequence: 1,
        };
        assert_eq!(builder.strategy(&st), Decision::Hold);
        // The example rule reads its own `dz` feature.
        let other = strategy::load_strategy("example_strategy").unwrap();
        assert_eq!(
            other.builder.strategy(&state("dz", 2.0)),
            Decision::EnterLong
        );
    }

    #[test]
    fn selecting_example_strategy_returns_its_builders() {
        let mut switch = StrategySwitch::new();
        switch.select("example_strategy").unwrap();
        assert_eq!(switch.active(), Some("example_strategy"));

        let outputs = {
            let features = switch.feature_builder_mut().unwrap();
            let computed = features.compute_features(&row(100.0)).unwrap();
            assert_eq!(computed.get("dz"), Some(0.0), "first row: price - mean");
            features.output_names()
        };
        assert_eq!(outputs, vec!["dz".to_string()]);

        let builder = switch.state_builder().unwrap();
        assert_eq!(builder.strategy(&state("dz", 2.0)), Decision::EnterLong);
        // ofmr's rule would hold: it needs all 15 columns and reads nothing but them.
        let other = strategy::load_strategy("ofmr").unwrap();
        assert_eq!(other.builder.strategy(&state("dz", 2.0)), Decision::Hold);
    }

    #[test]
    fn switching_back_and_forth_returns_the_right_builders_each_time() {
        let mut switch = StrategySwitch::new();
        for (name, feature) in [
            ("ofmr", "Column_0"),
            ("example_strategy", "dz"),
            ("ofmr", "Column_0"),
        ] {
            switch.select(name).unwrap();
            assert_eq!(switch.active(), Some(name));
            let outputs = switch.feature_builder_mut().unwrap().output_names();
            assert_eq!(
                outputs.first(),
                Some(&feature.to_string()),
                "after selecting {name}"
            );
        }
    }

    #[test]
    fn an_unknown_strategy_is_rejected_and_keeps_the_current_selection() {
        let mut switch = StrategySwitch::new();
        switch.select("ofmr").unwrap();
        let error = switch.select("no_such_strategy").unwrap_err();
        assert!(error.contains("no_such_strategy"), "got: {error}");
        assert_eq!(
            switch.active(),
            Some("ofmr"),
            "a failed switch changes nothing"
        );
        let outputs = switch.feature_builder_mut().unwrap().output_names();
        assert_eq!(
            outputs.first(),
            Some(&"Column_0".to_string()),
            "still ofmr's builder"
        );
    }
}

/// `record` argument parsing: `record SYM1 [SYM2 ...] [DIR] [--dir DIR] [--rows N] [--append]`.
///
/// Every positional that is not path-like is a symbol; a trailing path-like
/// positional (contains `/`, `\` or `.`, or is an existing directory) is the
/// output dir, which keeps `record btcusdt <dir>` working. `--dir` always
/// wins and removes all ambiguity when a bare directory name would otherwise
/// read as a symbol:
///
/// ```text
/// record btcusdt                     # one symbol, default dir
/// record btcusdt ethusdt bnbusdt     # three symbols, default dir
/// record btcusdt ethusdt ./captures  # two symbols, explicit dir
/// record btcusdt out --dir out       # bare dirname needs --dir
/// ```
fn parse_record_args(rest: &[String]) -> Result<(Vec<String>, String, Option<u64>, bool), String> {
    let mut dir_flag: Option<String> = None;
    let mut max_rows: Option<u64> = None;
    let mut append = false;
    let mut positionals: Vec<String> = Vec::new();
    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--rows" => {
                let value = rest.get(i + 1).ok_or("--rows expects a number")?;
                max_rows = Some(
                    value
                        .parse::<u64>()
                        .map_err(|_| format!("--rows expects a number, got: {value}"))?,
                );
                i += 2;
            }
            "--dir" => {
                dir_flag = Some(
                    rest.get(i + 1)
                        .cloned()
                        .ok_or("--dir expects a directory")?,
                );
                i += 2;
            }
            "--append" => {
                append = true;
                i += 1;
            }
            other if other.starts_with("--") => {
                i += 1; // unknown flag: skip rather than misread as a symbol
            }
            other => {
                positionals.push(other.to_string());
                i += 1;
            }
        }
    }
    let mut symbols = positionals;
    let dir = match dir_flag {
        Some(d) => d,
        None => {
            // Backward compatible: `record btcusdt <dir>` still resolves the
            // second positional as the dir -- but only when it is path-like,
            // so `record btcusdt ethusdt` reads as two symbols.
            if symbols.len() >= 2 && looks_like_dir(symbols.last().expect("len checked")) {
                symbols.pop().expect("len checked")
            } else {
                default_live_db_dir()
            }
        }
    };
    if symbols.is_empty() {
        symbols.push("btcusdt".to_string());
    }
    Ok((symbols, dir, max_rows, append))
}

/// Symbols are bare alphanumerics (`btcusdt`); anything with a separator, a
/// dot, or an existing directory on disk reads as an output path.
fn looks_like_dir(s: &str) -> bool {
    s.contains('/') || s.contains('\\') || s.contains('.') || std::path::Path::new(s).is_dir()
}

/// Run `record`: one capture thread per symbol, one CSV per symbol.
///
/// Each thread owns its websocket pair, seed thread, merger, and CSV writer,
/// so symbols never block each other -- nineteen quiet books and one frantic
/// book still write at their own cadences. `--rows N` applies per symbol.
/// Ctrl+C stops the process; per-row flushing (fix A) means at most one row
/// per symbol is lost on a hard kill.
fn run_record(rest: &[String]) -> ExitCode {
    let (symbols, dir, max_rows, append) = match parse_record_args(rest) {
        Ok(parsed) => parsed,
        Err(e) => {
            eprintln!("record: {e}");
            return ExitCode::FAILURE;
        }
    };
    if symbols.len() == 1 {
        let mut config = live::CaptureConfig::new(&symbols[0], dir);
        config.max_rows = max_rows;
        config.append = append;
        return match record::run(config) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("capture failed: {e}");
                ExitCode::FAILURE
            }
        };
    }
    eprintln!("[record] {} symbols -> {}", symbols.len(), dir);
    let handles: Vec<std::thread::JoinHandle<(String, Result<(), String>)>> = symbols
        .into_iter()
        .map(|symbol| {
            let dir = dir.clone();
            std::thread::spawn(move || {
                let mut config = live::CaptureConfig::new(&symbol, &dir);
                config.max_rows = max_rows;
                config.append = append;
                let outcome = record::run(config);
                (symbol, outcome)
            })
        })
        .collect();
    let mut failed = false;
    for handle in handles {
        match handle.join() {
            Ok((symbol, Ok(()))) => eprintln!("[record] {symbol}: done"),
            Ok((symbol, Err(e))) => {
                eprintln!("[record] {symbol}: failed: {e}");
                failed = true;
            }
            Err(_) => {
                eprintln!("[record] worker panicked");
                failed = true;
            }
        }
    }
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

#[cfg(test)]
mod record_args_tests {
    use super::*;

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn empty_defaults_to_btcusdt() {
        let (syms, _dir, rows, append) = parse_record_args(&[]).expect("parses");
        assert_eq!(syms, vec!["btcusdt"]);
        assert!(rows.is_none() && !append);
    }

    #[test]
    fn two_bare_words_are_two_symbols() {
        let (syms, _dir, _, _) = parse_record_args(&args(&["btcusdt", "ethusdt"])).expect("parses");
        assert_eq!(syms, vec!["btcusdt", "ethusdt"]);
    }

    #[test]
    fn trailing_path_is_dir_not_symbol() {
        let (syms, dir, _, _) =
            parse_record_args(&args(&["btcusdt", "ethusdt", "./captures"])).expect("parses");
        assert_eq!(syms, vec!["btcusdt", "ethusdt"]);
        assert_eq!(dir, "./captures");
    }

    #[test]
    fn dir_flag_wins_over_heuristic() {
        let (syms, dir, _, _) =
            parse_record_args(&args(&["btcusdt", "out", "--dir", "out"])).expect("parses");
        assert_eq!(syms, vec!["btcusdt", "out"]);
        assert_eq!(dir, "out");
    }

    #[test]
    fn single_symbol_with_legacy_dir() {
        let (syms, dir, _, _) =
            parse_record_args(&args(&["btcusdt", "market_data/live_db"])).expect("parses");
        assert_eq!(syms, vec!["btcusdt"]);
        assert_eq!(dir, "market_data/live_db");
    }

    #[test]
    fn rows_and_append_parse() {
        let (_, _, rows, append) =
            parse_record_args(&args(&["btcusdt", "--rows", "50", "--append"])).expect("parses");
        assert_eq!(rows, Some(50));
        assert!(append);
    }
}

/// `db` inspector: verify live_db contents.
///
/// Physical layout: `live_db/trades/<session>/` and
/// `live_db/portfolio/<session>/` are independent RocksDB instances.
///
/// Usage:
///   dev_test db                      — list all sessions and record counts
///   dev_test db <SESSION>            — list trades + portfolio for a session
///   dev_test db <SESSION> <STRAT@ASSET>  — list trades + portfolio for one instance
fn cmd_db(args: &[String]) -> Result<(), String> {
    if args
        .first()
        .is_some_and(|argument| argument == "checkpoint")
    {
        return cmd_db_checkpoint(&args[1..]);
    }
    if args
        .first()
        .is_some_and(|argument| argument == "verify-checkpoint")
    {
        return cmd_db_verify_checkpoint(&args[1..]);
    }
    if args.first().is_some_and(|argument| argument == "seal-days") {
        return cmd_db_seal_days(&args[1..]);
    }

    let root: PathBuf = std::env::var_os("UETS_LIVE_DB")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(default_live_db_dir()));

    let session = args.first().map(String::as_str).filter(|s| !s.is_empty());
    let instance = args.get(1).map(String::as_str).filter(|s| !s.is_empty());

    if let Some((strategy, asset)) = instance.and_then(|i| i.split_once('@')) {
        // Specific session + instance.
        let Some(sid) = session else {
            return Err("usage: dev_test db <SESSION> <STRATEGY@ASSET>".into());
        };
        let filter = QueryFilter::new()
            .session(sid)
            .strategy(strategy)
            .asset(asset);
        let trades_db = open_latest_db(&root, DbKind::Trades, sid)?;
        let portfolio_db = open_latest_db(&root, DbKind::Portfolio, sid)?;
        print_instance(&trades_db, &portfolio_db, sid, &filter)?;
    } else if let Some(sid) = session {
        // Whole session: both strategy instances.
        let filter = QueryFilter::new().session(sid);
        let trades_db = open_latest_db(&root, DbKind::Trades, sid)?;
        let portfolio_db = open_latest_db(&root, DbKind::Portfolio, sid)?;
        print_session(&trades_db, &portfolio_db, sid, &filter)?;
        print_telemetry(&root, sid)?;
    } else {
        // No args: list all sessions from both stage directories.
        print_all_sessions(&root)?;
    }

    Ok(())
}

fn live_db_root_from_env() -> PathBuf {
    std::env::var_os("UETS_LIVE_DB")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(default_live_db_dir()))
}

/// Every database directory for `kind`/`sid`, oldest first: the legacy
/// `<root>/<kind>/<sid>` layout (if present) followed by one per UTC day.
fn db_dirs(root: &std::path::Path, kind: DbKind, sid: &str) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let legacy = root.join(kind.dir_name()).join(sid);
    if legacy.is_dir() {
        dirs.push(legacy);
    }
    if let Ok(days) = partition::list_days(root) {
        for day in days {
            let path = partition::db_path(root, &day, kind, sid);
            if path.is_dir() {
                dirs.push(path);
            }
        }
    }
    dirs
}

/// Session ids that have a `kind` database in the legacy layout or any daily partition.
fn session_ids(root: &std::path::Path, kind: DbKind) -> Vec<String> {
    let mut sessions = list_session_dirs(root, kind.dir_name());
    if let Ok(days) = partition::list_days(root) {
        for day in days {
            sessions.extend(list_session_dirs(&root.join(&day), kind.dir_name()));
        }
    }
    sessions
}

/// Open the newest database for `kind`/`sid` (latest daily partition).
fn open_latest_db(root: &std::path::Path, kind: DbKind, sid: &str) -> Result<UetsDb, String> {
    let path = db_dirs(root, kind, sid)
        .pop()
        .ok_or_else(|| format!("no {} database for session {sid}", kind.dir_name()))?;
    UetsDb::open(&path).map_err(|e| format!("open {}: {e}", path.display()))
}

/// True when another process holds the RocksDB `LOCK` of `db_dir` (POSIX
/// `fcntl` probe, the same lock RocksDB takes). Anything uncertain counts as
/// locked so a day is never sealed, checkpointed or deleted while in use. The
/// probe only sees locks held by *other* processes, which is exactly what the
/// archiver (a separate process) needs.
#[cfg(unix)]
fn rocksdb_dir_locked(db_dir: &std::path::Path) -> bool {
    use std::os::unix::io::AsRawFd;
    let lock = db_dir.join("LOCK");
    let file = match std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&lock)
    {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return false,
        Err(_) => return true,
    };
    // SAFETY: `flock` is plain data; F_GETLK only inspects, it never takes the lock.
    let mut probe: libc::flock = unsafe { std::mem::zeroed() };
    probe.l_type = libc::F_WRLCK as _;
    probe.l_whence = libc::SEEK_SET as _;
    probe.l_start = 0;
    probe.l_len = 0;
    let status = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETLK, &mut probe) };
    status != 0 || probe.l_type != libc::F_UNLCK as i16
}

#[cfg(not(unix))]
fn rocksdb_dir_locked(_db_dir: &std::path::Path) -> bool {
    // Cannot probe locks here: never seal.
    true
}

/// `db seal-days [TODAY]`: mark completed UTC days (`day < TODAY`) whose
/// databases are all closed as sealed. Idempotent; also migrates days written
/// before sealing existed. `TODAY` defaults to the current UTC date.
fn cmd_db_seal_days(args: &[String]) -> Result<(), String> {
    let today = match args {
        [] => partition::utc_today(),
        [today] => today.clone(),
        _ => return Err("usage: dev_test db seal-days [YYYY-MM-DD]".into()),
    };
    let root = live_db_root_from_env();
    let sealed = partition::seal_days(&root, &today, rocksdb_dir_locked)
        .map_err(|error| format!("seal days: {error}"))?;
    for day in &sealed {
        println!("sealed {day}");
    }
    if sealed.is_empty() {
        println!("no days to seal (today={today})");
    }
    Ok(())
}

/// `db verify-checkpoint DAY DIR`: open every database listed in the daily
/// checkpoint's MANIFEST and check that its records decode.
fn cmd_db_verify_checkpoint(args: &[String]) -> Result<(), String> {
    let [day, checkpoint_dir] = args else {
        return Err("usage: dev_test db verify-checkpoint <YYYY-MM-DD> <CHECKPOINT_DIR>".into());
    };
    if !partition::is_day_name(day) {
        return Err("invalid day; use YYYY-MM-DD".into());
    }
    let checkpoint_dir = PathBuf::from(checkpoint_dir);
    let manifest = std::fs::read_to_string(checkpoint_dir.join("MANIFEST"))
        .map_err(|error| format!("read checkpoint MANIFEST: {error}"))?;
    let entries: Vec<&str> = manifest
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    if entries.is_empty() {
        return Err("checkpoint MANIFEST lists no databases".into());
    }
    for entry in entries {
        let (kind_name, session) = entry
            .split_once('/')
            .ok_or_else(|| format!("bad MANIFEST entry: {entry}"))?;
        let kind = DbKind::from_dir_name(kind_name)
            .ok_or_else(|| format!("bad MANIFEST kind: {kind_name}"))?;
        if session.is_empty()
            || session == "."
            || session == ".."
            || !session
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
        {
            return Err(format!("bad MANIFEST session: {session}"));
        }
        let path = checkpoint_dir.join(kind.dir_name()).join(session);
        if !path.is_dir() {
            return Err(format!("checkpoint is missing {entry}"));
        }
        let db =
            UetsDb::open(&path).map_err(|error| format!("open checkpoint {entry}: {error}"))?;
        let detail = match kind {
            DbKind::Telemetry => {
                let records = db
                    .query_telemetry(session)
                    .map_err(|error| format!("read checkpoint {entry}: {error}"))?;
                format!("telemetry_records={}", records.len())
            }
            DbKind::Portfolio | DbKind::Trades => {
                let report = db
                    .integrity_check()
                    .map_err(|error| format!("scan checkpoint {entry}: {error}"))?;
                if !report.corrupt_keys.is_empty() {
                    return Err(format!(
                        "checkpoint {entry} has {} corrupt record(s)",
                        report.corrupt_keys.len()
                    ));
                }
                format!(
                    "trade_records={} portfolio_records={}",
                    report.trade_records, report.portfolio_records
                )
            }
        };
        db.shutdown()
            .map_err(|error| format!("close checkpoint {entry}: {error}"))?;
        println!("checkpoint valid: day={day} {entry} {detail}");
    }
    Ok(())
}

/// `db checkpoint DAY DIR`: checkpoint every database of a sealed, completed UTC
/// day into `DIR/<kind>/<session>` and write `DIR/MANIFEST`. Never touches the
/// live day and never talks to the running UETS process.
fn cmd_db_checkpoint(args: &[String]) -> Result<(), String> {
    let [day, destination] = args else {
        return Err("usage: dev_test db checkpoint <YYYY-MM-DD> <OUTPUT_DIR>".into());
    };
    if !partition::is_day_name(day) {
        return Err("invalid day; use YYYY-MM-DD".into());
    }
    let root = live_db_root_from_env();
    let today = partition::utc_today();
    if day.as_str() >= today.as_str() {
        return Err(format!(
            "refusing to checkpoint {day}: only completed days before {today} (UTC) can be archived"
        ));
    }
    if !partition::is_sealed(&root, day) {
        return Err(format!(
            "day {day} is not sealed; run `db seal-days` (a writer may still hold its databases)"
        ));
    }
    let destination = PathBuf::from(destination);
    if destination.exists() {
        return Err(format!(
            "checkpoint destination already exists: {}",
            destination.display()
        ));
    }
    if destination
        .to_string_lossy()
        .chars()
        .any(|character| matches!(character, '\n' | '\r'))
    {
        return Err("checkpoint destination cannot contain line breaks".into());
    }
    let dirs = partition::db_dirs_in_day(&root, day)
        .map_err(|error| format!("list databases of {day}: {error}"))?;
    if dirs.is_empty() {
        return Err(format!("day {day} has no databases"));
    }
    std::fs::create_dir_all(&destination)
        .map_err(|error| format!("create {}: {error}", destination.display()))?;

    let mut manifest = String::new();
    for (kind, session, path) in &dirs {
        if rocksdb_dir_locked(path) {
            return Err(format!(
                "{} is held by another process; day {day} is not closed",
                path.display()
            ));
        }
        let target_parent = destination.join(kind.dir_name());
        std::fs::create_dir_all(&target_parent)
            .map_err(|error| format!("create {}: {error}", target_parent.display()))?;
        let db = UetsDb::open(path)
            .map_err(|error| format!("open {} for checkpoint: {error}", path.display()))?;
        db.create_checkpoint(target_parent.join(session))
            .map_err(|error| format!("checkpoint {}: {error}", path.display()))?;
        db.shutdown()
            .map_err(|error| format!("close {}: {error}", path.display()))?;
        manifest.push_str(&format!("{}/{session}\n", kind.dir_name()));
    }
    std::fs::write(destination.join("MANIFEST"), manifest)
        .map_err(|error| format!("write checkpoint MANIFEST: {error}"))?;
    println!(
        "checkpoint created: {} ({} databases)",
        destination.display(),
        dirs.len()
    );
    Ok(())
}

fn list_session_dirs(root: &std::path::Path, stage: &str) -> Vec<String> {
    let stage_dir = root.join(stage);
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&stage_dir) {
        for entry in entries.flatten() {
            if entry.path().is_dir()
                && let Some(name) = entry.file_name().to_str()
            {
                out.push(name.to_string());
            }
        }
    }
    out
}

fn print_all_sessions(root: &std::path::Path) -> Result<(), String> {
    let trades_sessions = session_ids(root, DbKind::Trades);
    let portfolio_sessions = session_ids(root, DbKind::Portfolio);

    let mut all: std::collections::BTreeSet<String> = trades_sessions.into_iter().collect();
    all.extend(portfolio_sessions);
    all.extend(session_ids(root, DbKind::Telemetry));

    if all.is_empty() {
        println!("no sessions found");
        return Ok(());
    }
    println!("sessions:");
    for sid in &all {
        let mut trades = 0usize;
        for path in db_dirs(root, DbKind::Trades, sid) {
            trades += UetsDb::open(path)
                .and_then(|db| db.query_trades(&QueryFilter::new().session(sid)))
                .map_err(|e| e.to_string())?
                .len();
        }
        let mut portfolios = 0usize;
        for path in db_dirs(root, DbKind::Portfolio, sid) {
            portfolios += UetsDb::open(path)
                .and_then(|db| db.query_portfolio(&QueryFilter::new().session(sid)))
                .map_err(|e| e.to_string())?
                .len();
        }
        let mut telemetry = 0usize;
        for path in db_dirs(root, DbKind::Telemetry, sid) {
            telemetry += UetsDb::open(path)
                .and_then(|db| db.query_telemetry(sid))
                .map_err(|e| e.to_string())?
                .len();
        }
        println!(
            "  {}  trades={} portfolio={} telemetry={}",
            sid, trades, portfolios, telemetry
        );
    }
    Ok(())
}

fn print_telemetry(root: &std::path::Path, sid: &str) -> Result<(), String> {
    let dirs = db_dirs(root, DbKind::Telemetry, sid);
    if dirs.is_empty() {
        return Ok(());
    }
    let mut samples = Vec::new();
    for path in dirs {
        let db = UetsDb::open(&path).map_err(|e| format!("open telemetry: {e}"))?;
        samples.extend(
            db.query_telemetry(sid)
                .map_err(|e| format!("read telemetry: {e}"))?,
        );
    }
    println!("telemetry: {} samples", samples.len());
    for sample in samples.iter().rev().take(5).rev() {
        println!(
            "  t={} connections={} ram={:.2} MB cpu={:.2}% latency_sum={:.3} ms mean={:.6} ms observations={}",
            sample.timestamp_ms,
            sample.connection_count,
            sample.total_ram_mb,
            sample.total_cpu_percent,
            sample.latency_sum_ms,
            sample.latency_mean_ms.unwrap_or_default(),
            sample.latency_observations,
        );
    }
    Ok(())
}

fn print_session(
    trades_db: &UetsDb,
    portfolio_db: &UetsDb,
    sid: &str,
    filter: &QueryFilter,
) -> Result<(), String> {
    let trades = trades_db.query_trades(filter).map_err(|e| e.to_string())?;
    let portfolios = portfolio_db
        .query_portfolio(filter)
        .map_err(|e| e.to_string())?;

    println!("session: {sid}");
    println!(
        "  trades: {}   portfolio: {}",
        trades.len(),
        portfolios.len()
    );

    if !trades.is_empty() {
        println!("  trades:");
        for t in &trades {
            println!(
                "    t={}  sym={}  strat={}  asset={}  decision={:?}  price={:?}",
                t.event_time.timestamp_millis(),
                t.symbol,
                t.instance.strategy_id,
                t.instance.asset_id,
                t.decision,
                t.entry_price
            );
        }
    }

    if !portfolios.is_empty() {
        println!("  portfolio:");
        for p in &portfolios {
            println!(
                "    t={}  cash={:.2}  equity={:.2}  realized={:.2}  unrealized={:.2}  dd={:.4}  ret={:.4}",
                p.timestamp.timestamp_millis(),
                p.cash,
                p.equity,
                p.realized_pnl,
                p.unrealized_pnl,
                p.max_drawdown,
                p.cumulative_return
            );
        }
    }

    Ok(())
}

fn print_instance(
    trades_db: &UetsDb,
    portfolio_db: &UetsDb,
    sid: &str,
    filter: &QueryFilter,
) -> Result<(), String> {
    print_session(trades_db, portfolio_db, sid, filter)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("help");
    let rest: Vec<String> = args.iter().skip(1).cloned().collect();
    let first = || rest.first().cloned().unwrap_or_default();

    match cmd {
        "market" => {
            let symbol = if first().is_empty() {
                "btcusdt".into()
            } else {
                first()
            };
            let datatype = rest.get(1).cloned().unwrap_or_else(|| "aggTrade".into());
            reader::market_websocket(&symbol, &datatype);
        }
        "depth" => {
            let symbol = if first().is_empty() {
                "btcusdt".into()
            } else {
                first()
            };
            reader::market_websocket(&symbol, "depth@100ms");
        }
        "kline" => {
            let symbol = if first().is_empty() {
                "btcusdt".into()
            } else {
                first()
            };
            reader::kline_websocket(&symbol);
        }
        "ticker" => {
            let symbol = if first().is_empty() {
                "btcusdt".into()
            } else {
                first()
            };
            reader::ticker_websocket(&symbol);
        }
        "all-tickers" => reader::all_trades_websocket(),
        "multi" => {
            let symbols: Vec<&str> = if rest.is_empty() {
                vec!["ethbtc", "bnbusdt"]
            } else {
                rest.iter().map(String::as_str).collect()
            };
            reader::multiple_streams(&symbols);
        }
        "record" => {
            return run_record(&rest);
        }
        "run" => {
            let reuse_rocksdb = rest.iter().any(|argument| argument == "--reuse-rocksdb");
            let requested: Vec<String> = rest
                .iter()
                .filter(|argument| argument.as_str() != "--reuse-rocksdb")
                .cloned()
                .collect();
            let (mode, configured_playbacks) = match configured_execution_mode() {
                Ok(config) => config,
                Err(error) => {
                    eprintln!("{error}");
                    return ExitCode::FAILURE;
                }
            };
            if mode == "playback" {
                if reuse_rocksdb {
                    eprintln!("--reuse-rocksdb can only be used with live run mode");
                    return ExitCode::FAILURE;
                }
                let requested = if requested.is_empty() {
                    configured_playbacks
                } else {
                    requested
                };
                if requested.is_empty() {
                    eprintln!("mode is playback but playback.playback_strategies is empty");
                    return ExitCode::FAILURE;
                }
                if let Err(error) = validate_playback_run_requests(&requested) {
                    eprintln!("{error}");
                    return ExitCode::FAILURE;
                }
                return run_research_batch(&requested);
            }
            let (research, live) = split_run_requests(&requested);
            if !research.is_empty() {
                let result = run_research_batch(&research);
                if result != ExitCode::SUCCESS || live.is_empty() {
                    return result;
                }
            }
            return match run_live_system(&live, reuse_rocksdb) {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("UETS runtime failed: {error}");
                    ExitCode::FAILURE
                }
            };
        }
        "playback" => return run_playback(&rest),
        "feed" => {
            if rest.len() < 2 {
                eprintln!("usage: dev_test feed <symbol> <strategy>@<asset> [...]");
                return ExitCode::FAILURE;
            }
            let mut config = live::CaptureConfig::new(&rest[0], default_live_db_dir());
            config.fanout_instances = rest.iter().skip(1).cloned().collect();
            return match live::run_capture(config) {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("live feed failed: {error}");
                    ExitCode::FAILURE
                }
            };
        }
        "monitor" => {
            let symbol = if first().is_empty() {
                "btcusdt".into()
            } else {
                first()
            };
            monitor::monitor_websocket(&symbol);
        }
        "diag" => {
            // One row per event: timestamp, update_type (aggTrades|orderbook),
            // that stream's data — the other stream's columns stay NaN.
            let symbol = if first().is_empty() {
                "btcusdt".into()
            } else {
                first()
            };
            let dir = rest
                .iter()
                .skip(1)
                .find(|a| !a.starts_with("--"))
                .cloned()
                .unwrap_or_else(default_out_dir);
            if let Err(e) = diagnostic::run(&symbol, dir) {
                eprintln!("diag failed: {e}");
                return ExitCode::FAILURE;
            }
        }
        "strategies" => {
            // The executor's own view of what it can run: compiled-in
            // bundles vs folders on disk, and (with a name) the switch.
            let mut switch = StrategySwitch::new();
            println!("compiled:   {:?}", switch.available());
            println!("discovered: {:?}", switch.discovered());
            let name = first();
            if name.is_empty() {
                println!("selected:   (none); try: dev_test strategies ofmr");
            } else {
                if let Err(e) = switch.select(&name) {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
                println!("selected:   {}", switch.active().unwrap_or("?"));
                println!("state_builder present:  {}", switch.state_builder().is_ok());
                println!(
                    "feature_builder present: {}",
                    switch.feature_builder_mut().is_ok()
                );
            }
        }
        "strategy" => {
            // Run a strategy's Unix-domain socket consumer. Aggregator
            // (aggregator.py) binds the exchange side at
            // sockets/exchanges/<venue>.sock and fans out to
            // sockets/strategies/<name>_<symbol>.sock so multiple instances
            // can run side by side (ofmr->btc, ofmr->eth, ofmr->sol,
            // ... 100 assets).
            let identity = first();
            if identity.is_empty() {
                eprintln!("usage: dev_test strategy <strategy>@<asset> (or <strategy> <asset>)");
                print_help();
                return ExitCode::FAILURE;
            }
            let (name, symbol) = if identity.contains('@') {
                match parse_strategy_instance(&identity) {
                    Ok(instance) => instance,
                    Err(error) => {
                        eprintln!("{error}");
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                let symbol = rest.get(1).cloned().unwrap_or_else(|| "btcusdt".into());
                match parse_strategy_instance(&format!("{identity}@{symbol}")) {
                    Ok(instance) => instance,
                    Err(error) => {
                        eprintln!("{error}");
                        return ExitCode::FAILURE;
                    }
                }
            };
            let socket_path = format!("sockets/strategies/{name}_{symbol}.sock");
            println!("instance:   {name}@{symbol}");
            println!("socket:     {socket_path}");
            let result = match name.as_str() {
                "ofmr" => uets::strategy::ofmr::strategy::worker(&socket_path, &symbol),
                "example_strategy" => {
                    uets::strategy::example_strategy::strategy::worker(&socket_path, &symbol)
                }
                _ => Err(format!("strategy '{name}' has no live worker adapter")),
            };
            if let Err(e) = result {
                eprintln!("strategy socket failed: {e}");
                return ExitCode::FAILURE;
            }
        }
        "user-stream" => {
            println!("note: requires a real API key (edit reader::user_stream)");
            reader::user_stream();
        }
        "user-stream-ws" => {
            println!("note: requires a real API key (edit reader::user_stream_websocket)");
            reader::user_stream_websocket();
        }
        "db" => {
            return match cmd_db(&rest) {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("db failed: {error}");
                    return ExitCode::FAILURE;
                }
            };
        }
        "help" | "--help" | "-h" => print_help(),
        other => {
            eprintln!("unknown command: {other}");
            print_help();
            return ExitCode::FAILURE;
        }
    }

    ExitCode::SUCCESS
}

#[cfg(test)]
mod strategy_instance_tests {
    use super::{
        DashboardInstanceState, apply_supervisor_errors, parse_strategy_instance,
        read_dashboard_instances, split_run_requests, validate_playback_run_requests,
        write_dashboard_instances,
    };

    #[test]
    fn parses_canonical_identity_case_insensitively() {
        assert_eq!(
            parse_strategy_instance("OFMR@BTCUSDT").unwrap(),
            ("ofmr".to_string(), "btcusdt".to_string())
        );
    }

    #[test]
    fn dashboard_instances_restore_enabled_and_disabled_state() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("session.instances.yaml");
        let expected = vec![
            DashboardInstanceState {
                identity: "ofmr@btcusdt".into(),
                enabled: true,
            },
            DashboardInstanceState {
                identity: "ofmr@ethusdt".into(),
                enabled: false,
            },
        ];

        assert_eq!(read_dashboard_instances(&path).unwrap(), None);
        write_dashboard_instances(&path, &expected).unwrap();
        let updated = vec![
            expected[0].clone(),
            DashboardInstanceState {
                identity: "ofmr@ethusdt".into(),
                enabled: true,
            },
        ];
        write_dashboard_instances(&path, &updated).unwrap();
        assert_eq!(read_dashboard_instances(&path).unwrap(), Some(updated));
    }

    #[test]
    fn corrupt_dashboard_state_file_returns_none_instead_of_failing() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("corrupted.instances.yaml");
        std::fs::write(&path, "this is: not [valid {yaml::: broken").unwrap();
        let result = read_dashboard_instances(&path);
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), None);
    }

    #[test]
    fn restart_restores_all_dashboard_instances_and_session_data_after_crash() {
        let directory = tempfile::tempdir().unwrap();
        let live_db_root = directory.path();
        let control_dir = live_db_root.join("control");
        std::fs::create_dir_all(&control_dir).unwrap();

        // 1. Initial run: choose session id
        let session_id = super::choose_session_id(live_db_root, false).unwrap();
        let instance_file = control_dir.join(format!("{session_id}.instances.yaml"));

        // Save running instances (ofmr@btcusdt and ofmr@ethusdt both enabled)
        let initial_running = vec![
            DashboardInstanceState {
                identity: "ofmr@btcusdt".into(),
                enabled: true,
            },
            DashboardInstanceState {
                identity: "ofmr@ethusdt".into(),
                enabled: true,
            },
        ];
        write_dashboard_instances(&instance_file, &initial_running).unwrap();

        // Write some session portfolio/trades data
        let session_db = live_db_root.join("portfolio").join(&session_id);
        std::fs::create_dir_all(&session_db).unwrap();
        std::fs::write(session_db.join("trades.log"), b"session trade record 123").unwrap();

        // 2. Simulate crash: process dies without calling retire_session_marker
        assert!(live_db_root.join("current_session").exists());

        // 3. Restart: reuse_rocksdb = true
        let restored_session = super::choose_session_id(live_db_root, true).unwrap();
        assert_eq!(restored_session, session_id);

        let restored_instances = read_dashboard_instances(&instance_file).unwrap();
        assert_eq!(restored_instances, Some(initial_running));

        // Verify session data is completely intact
        assert_eq!(
            std::fs::read(session_db.join("trades.log")).unwrap(),
            b"session trade record 123"
        );
    }

    #[test]
    fn rejects_incomplete_or_unsafe_identity() {
        assert!(parse_strategy_instance("ofmr").is_err());
        assert!(parse_strategy_instance("@btcusdt").is_err());
        assert!(parse_strategy_instance("ofmr@../../tmp").is_err());
    }

    #[test]
    fn separates_live_assets_from_research_selectors() {
        let requested = vec![
            "ofmr@btcusdt".to_string(),
            "ofmr@pwf".to_string(),
            "ofmr@ethusdt".to_string(),
            "ofmr@cpcv".to_string(),
        ];
        let (research, live) = split_run_requests(&requested);
        assert_eq!(
            research,
            vec!["ofmr@pwf".to_string(), "ofmr@cpcv".to_string()]
        );
        assert_eq!(
            live,
            vec!["ofmr@btcusdt".to_string(), "ofmr@ethusdt".to_string()]
        );
    }

    #[test]
    fn playback_mode_accepts_strategy_ticker_identities() {
        assert!(
            validate_playback_run_requests(&[
                "example_strategy@ethusdt".to_string(),
                "ofmr@btcusdt".to_string(),
            ])
            .is_ok()
        );
    }

    #[test]
    fn playback_mode_accepts_research_selectors() {
        assert!(
            validate_playback_run_requests(&["ofmr@pwf".to_string(), "ofmr@cpcv".to_string()])
                .is_ok()
        );
    }

    #[test]
    fn failed_worker_is_visible_in_dashboard_status_and_error() {
        let mut snapshot = uets_gui::DashboardSnapshot {
            instances: vec![uets_gui::InstanceSnapshot {
                strategy_id: "ofmr".into(),
                asset_id: "btcusdt".into(),
                statistics: uets_gui::Statistics {
                    status: Some("enabled".into()),
                    ..uets_gui::Statistics::default()
                },
                ..uets_gui::InstanceSnapshot::default()
            }],
            ..uets_gui::DashboardSnapshot::default()
        };
        let errors = std::collections::BTreeMap::from([(
            "ofmr@btcusdt".into(),
            "worker exited during startup".into(),
        )]);

        apply_supervisor_errors(&mut snapshot, &errors);

        let statistics = &snapshot.instances[0].statistics;
        assert_eq!(statistics.status.as_deref(), Some("error"));
        let message = statistics
            .last_error
            .as_deref()
            .expect("error is displayed");
        assert!(message.contains("worker exited during startup"));
        assert!(message.contains("logs/uetsh/feed_btcusdt.log"));
        assert!(message.contains("logs/uetsh/strategy_ofmr_btcusdt.log"));
    }

    #[test]
    fn reuse_flag_keeps_the_previous_session_database() {
        let directory = tempfile::tempdir().unwrap();
        let first = super::choose_session_id(directory.path(), false).unwrap();
        let reused = super::choose_session_id(directory.path(), true).unwrap();
        assert_eq!(first, reused);

        let fresh = super::choose_session_id(directory.path(), false).unwrap();
        assert_ne!(first, fresh);
        assert_eq!(
            super::choose_session_id(directory.path(), true).unwrap(),
            fresh
        );
    }

    #[test]
    fn reuse_flag_rejects_path_like_session_markers() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("current_session"), "../outside").unwrap();
        assert!(super::choose_session_id(directory.path(), true).is_err());
    }

    #[test]
    fn clean_quit_retires_session_marker_but_preserves_database()
    -> Result<(), Box<dyn std::error::Error>> {
        let directory = tempfile::tempdir()?;
        let session_id =
            super::choose_session_id(directory.path(), false).map_err(std::io::Error::other)?;
        let session_db = directory.path().join("portfolio").join(&session_id);
        std::fs::create_dir_all(&session_db)?;
        let record = session_db.join("preserved-record");
        std::fs::write(&record, b"still here")?;

        super::retire_session_marker(directory.path(), &session_id)
            .map_err(std::io::Error::other)?;

        assert!(!directory.path().join("current_session").exists());
        assert_eq!(std::fs::read(record)?, b"still here");
        assert_ne!(
            super::choose_session_id(directory.path(), true).map_err(std::io::Error::other)?,
            session_id
        );
        Ok(())
    }
}
