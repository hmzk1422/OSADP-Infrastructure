use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use uets::core::feature::FeatureRow;
use uets::core::strategy::{Decision, MarketState, Position};
use uets::strategy::load_strategy;

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("example strategy parity executable failed: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let data_path = required_env_path("PARITY_DATA_PATH")?;
    let output_path = required_env_path("PARITY_RUST_OUT")?;
    let symbol = env::var("PARITY_SYMBOL").unwrap_or_else(|_| "example".into());
    let input = File::open(&data_path)
        .map_err(|error| format!("open input {}: {error}", data_path.display()))?;
    let lines = BufReader::new(input).lines();

    if let Some(parent) = output_path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("create output directory {}: {error}", parent.display()))?;
    }
    let output = File::create(&output_path)
        .map_err(|error| format!("create output {}: {error}", output_path.display()))?;
    let mut writer = BufWriter::new(output);
    let mut strategy = load_strategy("example_strategy")?;
    let mut state = MarketState::new(FeatureRow::new(), 0);
    let mut rows_seen = 0usize;
    for (line_index, line) in lines.enumerate() {
        let line = line.map_err(|error| format!("read input row {}: {error}", line_index + 1))?;
        if line.trim().is_empty() {
            continue;
        }
        let input_row: serde_json::Value = serde_json::from_str(&line)
            .map_err(|error| format!("invalid JSON on input row {}: {error}", line_index + 1))?;
        let timestamp_ms = input_row["timestamp_ms"]
            .as_u64()
            .ok_or_else(|| format!("invalid timestamp on row {}", line_index + 1))?;
        let price = input_row["price"]
            .as_f64()
            .ok_or_else(|| format!("invalid price on row {}", line_index + 1))?;
        if !price.is_finite() {
            return Err(format!("non-finite price on row {}", line_index + 1));
        }

        let mut row = FeatureRow::new();
        row.insert("price", price);
        state.features = strategy.computer.compute_features(&row)?;
        state.sequence = state.sequence.saturating_add(1);
        let decision = strategy.builder.strategy(&state);
        let position = state.apply(decision);
        let dz = state
            .features
            .get("dz")
            .ok_or_else(|| format!("missing dz output on row {}", line_index + 1))?;
        serde_json::to_writer(&mut writer, &serde_json::json!({
            "timestamp_ms": timestamp_ms,
            "dz": dz,
            "decision": decision_code(decision),
            "position": position_code(position),
        }))
        .map_err(|error| format!("write output row {}: {error}", line_index + 1))?;
        writer
            .write_all(b"\n")
            .map_err(|error| format!("write output row {}: {error}", line_index + 1))?;
        rows_seen += 1;
    }
    if rows_seen == 0 {
        return Err(format!("input {} has no JSONL rows", data_path.display()));
    }
    writer
        .flush()
        .map_err(|error| format!("flush output {}: {error}", output_path.display()))?;
    println!(
        "Rust example strategy processed {} for {symbol}",
        data_path.display()
    );
    Ok(())
}

fn required_env_path(name: &str) -> Result<PathBuf, String> {
    env::var_os(name)
        .map(PathBuf::from)
        .ok_or_else(|| format!("{name} must be set"))
}

fn decision_code(decision: Decision) -> i8 {
    match decision {
        Decision::Hold => 0,
        Decision::EnterLong => 1,
        Decision::EnterShort => -1,
        Decision::Exit => 2,
    }
}

fn position_code(position: Position) -> i8 {
    match position {
        Position::Flat => 0,
        Position::Long => 1,
        Position::Short => -1,
    }
}
