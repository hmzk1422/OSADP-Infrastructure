//! Rust/Python parity check for the `example_strategy` bundle.
//!
//! This used to be a separate `example_strategy_parity` binary. It is a test,
//! not a feature, so it lives here: `cargo test --test example_strategy_parity`
//! runs the exact strategy bundle the live worker compiles, over a fixed price
//! series, and asserts the row-level feature/decision/position stream.
//!
//! The Python/Rust comparison harnesses
//! (`unit-tests/production_check/run_strategy_parity.py`,
//! `unit-tests/test_playback_runner.py`) still drive it through the same
//! environment contract:
//!
//! - `PARITY_DATA_PATH` — optional CSV input header `timestamp_ms,price`.
//!   When unset, the built-in price series below is used.
//! - `PARITY_RUST_OUT` — optional CSV output path
//!   (`timestamp_ms`, `dz`, `decision`, `position`), the same schema the
//!   Python counterpart writes.
//! - `PARITY_SYMBOL` — label for the log line only.

use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;

use uets::core::feature::FeatureRow;
use uets::core::strategy::{Decision, MarketState, Position};
use uets::strategy::load_strategy;

/// Reference price series, identical to the fixture used by
/// `uets_cold/strategy/example_strategy/parity.py` and the Python parity test.
const REFERENCE_PRICES: [f64; 7] = [100.0, 100.0, 104.0, 99.0, 98.0, 105.0, 103.0];

#[derive(Debug, PartialEq)]
struct OutputRow {
    timestamp_ms: u64,
    dz: f64,
    decision: i8,
    position: i8,
}

#[test]
fn example_strategy_matches_the_reference_decision_stream() {
    let inputs = match env::var_os("PARITY_DATA_PATH") {
        Some(path) => read_csv_input(&PathBuf::from(path)),
        None => REFERENCE_PRICES
            .iter()
            .enumerate()
            .map(|(index, price)| (index as u64, *price))
            .collect(),
    };

    let rows = evaluate(&inputs).expect("evaluate example_strategy");

    if let Some(output) = env::var_os("PARITY_RUST_OUT") {
        write_csv_output(&PathBuf::from(output), &rows).expect("write parity output");
    }

    // Only the built-in series has pinned expectations; an external input file
    // is compared against the Python side by the calling harness.
    if env::var_os("PARITY_DATA_PATH").is_none() {
        let expected = [
            (0, 0.0, 0, 0),
            (1, 0.0, 0, 0),
            (2, 2.6666666666666714, 1, 1),
            (3, -1.75, 0, 1),
            (4, -2.200000000000003, 0, 1),
            (5, 3.799999999999997, 0, 1),
            (6, 1.2000000000000028, 0, 1),
        ];
        assert_eq!(rows.len(), expected.len(), "row count");
        for (row, (timestamp_ms, dz, decision, position)) in rows.iter().zip(expected) {
            assert_eq!(row.timestamp_ms, timestamp_ms);
            assert!(
                (row.dz - dz).abs() < 1e-9,
                "dz mismatch at {timestamp_ms}: {} vs {dz}",
                row.dz
            );
            assert_eq!(row.decision, decision, "decision at {timestamp_ms}");
            assert_eq!(row.position, position, "position at {timestamp_ms}");
        }
    }

    assert!(!rows.is_empty(), "strategy produced no rows");
    if let Ok(symbol) = env::var("PARITY_SYMBOL") {
        println!("Rust example strategy verified {symbol}");
    }
}

fn evaluate(inputs: &[(u64, f64)]) -> Result<Vec<OutputRow>, String> {
    let mut strategy = load_strategy("example_strategy")?;
    let mut state = MarketState::new(FeatureRow::new(), 0);
    let mut rows = Vec::with_capacity(inputs.len());
    for (timestamp_ms, price) in inputs {
        if !price.is_finite() {
            return Err(format!("non-finite price at {timestamp_ms}"));
        }
        let mut row = FeatureRow::new();
        row.insert("price", *price);
        state.features = strategy.computer.compute_features(&row)?;
        state.sequence = state.sequence.saturating_add(1);
        let decision = strategy.builder.strategy(&state);
        let position = state.apply(decision);
        let dz = state
            .features
            .get("dz")
            .ok_or_else(|| format!("missing dz output at {timestamp_ms}"))?;
        rows.push(OutputRow {
            timestamp_ms: *timestamp_ms,
            dz,
            decision: decision_code(decision),
            position: position_code(position),
        });
    }
    Ok(rows)
}

fn read_csv_input(path: &PathBuf) -> Vec<(u64, f64)> {
    let input = File::open(path).unwrap_or_else(|error| panic!("open {}: {error}", path.display()));
    BufReader::new(input)
        .lines()
        .enumerate()
        .filter_map(|(line_index, line)| {
            let line = line.unwrap_or_else(|error| panic!("read row {}: {error}", line_index + 1));
            let line = line.trim();
            if line.is_empty() {
                return None;
            }
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            let timestamp_ms = match fields[0].parse::<u64>() {
                Ok(timestamp_ms) => timestamp_ms,
                // The header row is the only non-numeric first column.
                Err(_) if line_index == 0 => return None,
                Err(error) => panic!(
                    "invalid timestamp on row {} (expected timestamp_ms,price): {error}",
                    line_index + 1
                ),
            };
            let price = fields
                .get(1)
                .unwrap_or_else(|| panic!("missing price on row {}", line_index + 1))
                .parse::<f64>()
                .unwrap_or_else(|error| panic!("invalid price on row {}: {error}", line_index + 1));
            Some((timestamp_ms, price))
        })
        .collect()
}

fn write_csv_output(path: &PathBuf, rows: &[OutputRow]) -> Result<(), String> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)
            .map_err(|error| format!("create {}: {error}", parent.display()))?;
    }
    let output =
        File::create(path).map_err(|error| format!("create {}: {error}", path.display()))?;
    let mut writer = BufWriter::new(output);
    writer
        .write_all(b"timestamp_ms,dz,decision,position\n")
        .map_err(|error| format!("write {}: {error}", path.display()))?;
    for row in rows {
        writeln!(
            writer,
            "{},{},{},{}",
            row.timestamp_ms, row.dz, row.decision, row.position
        )
        .map_err(|error| format!("write {}: {error}", path.display()))?;
    }
    writer
        .flush()
        .map_err(|error| format!("flush {}: {error}", path.display()))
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
