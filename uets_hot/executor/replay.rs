//! Historical replay feed for `mode: playback`.
//!
//! Playback is the live runtime with one thing swapped: the market source.
//! Instead of a websocket capture writing canonical rows, this module reads a
//! recording of those same rows (`dev_test record` output) and publishes the
//! identical strategy frames to the same Unix sockets
//! (`sockets/strategies/<strategy>_<symbol>.sock`). The strategy workers,
//! feature builders, execution policy and simulated fills are therefore the
//! `live-test` ones, not a separate research engine.
//!
//! Only the fields the live feed puts on the wire are replayed, with the same
//! names and formatting, so a strategy cannot tell a recording from a feed by
//! looking at a frame.

// The socket transport is Unix-only, so the row/frame helpers are unused in a
// Windows build even though their tests are platform-neutral.
#![cfg_attr(not(unix), allow(dead_code))]

use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::io::{BufRead, BufReader};
#[cfg(unix)]
use std::time::{Duration, Instant};

use crate::core::feature::FeatureRow;

const DEFAULT_CAPTURE_DIR: &str = "uets_db/live_capture";
/// `0` warms up over each strategy's own warm-up lookback instead of a row
/// count, which is what keeps a dense replay from trading before its features
/// exist.
const DEFAULT_WARMUP_ROWS: usize = 0;

/// `playback.replay` in `uets_hot/config/execution.yaml`.
#[derive(Clone, Debug)]
pub struct PlaybackReplaySettings {
    /// Directory searched for `<SYMBOL>_*.jsonl` when `path` is not set.
    pub capture_dir: PathBuf,
    /// Explicit recording; `{symbol}` is replaced with the upper-case symbol.
    pub path: Option<PathBuf>,
    /// `0` replays as fast as the file can be read; `1` is real time.
    pub speed: f64,
    /// Rows pushed through the warm-up gate before trading starts; `0` uses
    /// the strategy's warm-up lookback in event time.
    pub warmup_rows: usize,
}

impl Default for PlaybackReplaySettings {
    fn default() -> Self {
        Self {
            capture_dir: crate::runtime_paths::workspace_root().join(DEFAULT_CAPTURE_DIR),
            path: None,
            speed: 0.0,
            warmup_rows: DEFAULT_WARMUP_ROWS,
        }
    }
}

impl PlaybackReplaySettings {
    pub fn load() -> Result<Self, String> {
        let config_path = crate::runtime_paths::execution_config_path();
        let content = std::fs::read_to_string(&config_path)
            .map_err(|error| format!("read execution config {}: {error}", config_path.display()))?;
        let config: serde_yaml::Value = serde_yaml::from_str(&content).map_err(|error| {
            format!("parse execution config {}: {error}", config_path.display())
        })?;
        let replay = config.get("playback").and_then(|value| value.get("replay"));
        let mut settings = Self::default();
        if let Some(replay) = replay {
            if let Some(dir) = replay.get("capture_dir").and_then(|v| v.as_str()) {
                if !dir.trim().is_empty() {
                    settings.capture_dir = Self::resolve_path(dir, "");
                }
            }
            if let Some(path) = replay.get("path").and_then(|v| v.as_str()) {
                if !path.trim().is_empty() {
                    settings.path = Some(Self::resolve_path(path, ""));
                }
            }
            // `acceleration` is the name the playback backend already uses;
            // `speed` is accepted as the replay-feed spelling.
            if let Some(speed) = replay
                .get("speed")
                .or_else(|| replay.get("acceleration"))
                .and_then(|v| v.as_f64())
            {
                if speed.is_finite() && speed >= 0.0 {
                    settings.speed = speed;
                }
            }
            if let Some(warmup) = replay.get("warmup_rows").and_then(|v| v.as_u64()) {
                settings.warmup_rows = warmup as usize;
            }
        }
        Ok(settings)
    }

    fn resolve_path(value: &str, symbol: &str) -> PathBuf {
        let expanded = if symbol.is_empty() {
            value.to_string()
        } else {
            value.replace("{symbol}", &symbol.to_ascii_uppercase())
                .replace("{SYMBOL}", &symbol.to_ascii_uppercase())
        };
        let path = PathBuf::from(expanded);
        if path.is_absolute() {
            path
        } else {
            crate::runtime_paths::workspace_root().join(path)
        }
    }

    /// The recording this instance replays.
    ///
    /// An explicit `playback.replay.path` (or `--path` override) wins; otherwise
    /// the newest `<SYMBOL>_*.jsonl` in `capture_dir` is used.
    pub fn resolve(&self, symbol: &str, override_path: Option<&Path>) -> Result<PathBuf, String> {
        if let Some(path) = override_path {
            if !path.is_file() {
                return Err(format!("replay recording {} does not exist", path.display()));
            }
            return Ok(path.to_path_buf());
        }
        if let Some(template) = &self.path {
            let path = Self::expand_symbol(template, symbol);
            if !path.is_file() {
                return Err(format!("replay recording {} does not exist", path.display()));
            }
            return Ok(path);
        }
        let prefix = format!("{}_", symbol.to_ascii_uppercase());
        let mut candidates = Vec::new();
        let entries = std::fs::read_dir(&self.capture_dir).map_err(|error| {
            format!(
                "mode is playback but no recording was found: cannot list {} ({error}). \
                 Record one with `dev_test record {symbol}` or set playback.replay.path",
                self.capture_dir.display()
            )
        })?;
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(_) => continue,
            };
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with(&prefix) && name.ends_with(".jsonl") {
                candidates.push((name.to_string(), entry.path()));
            }
        }
        candidates.sort();
        candidates
            .pop()
            .map(|(_, path)| path)
            .ok_or_else(|| {
                format!(
                    "mode is playback but {} has no {}*.jsonl recording; \
                     record one with `dev_test record {}` or set playback.replay.path",
                    self.capture_dir.display(),
                    prefix,
                    symbol.to_ascii_lowercase()
                )
            })
    }

    fn expand_symbol(template: &Path, symbol: &str) -> PathBuf {
        let text = template.to_string_lossy();
        if text.contains("{symbol}") || text.contains("{SYMBOL}") {
            Self::resolve_path(&text, symbol)
        } else {
            template.to_path_buf()
        }
    }
}

#[derive(Clone, Debug)]
pub struct ReplayConfig {
    pub symbol: String,
    pub path: PathBuf,
    pub speed: f64,
    pub warmup_rows: usize,
    /// `strategy@asset` instances that receive the frames.
    pub instances: Vec<String>,
}

/// One replayable canonical row, reduced to the fields the live feed sends.
struct RecordedRow {
    event_time_ms: i64,
    bid_price: f64,
    bid_qty: f64,
    ask_price: f64,
    ask_qty: f64,
    price: Option<f64>,
    amount: Option<f64>,
    is_buyer_maker: Option<f64>,
}

impl RecordedRow {
    fn parse(line: &str) -> Option<Self> {
        let value: serde_json::Value = serde_json::from_str(line).ok()?;
        let event_time_ms = number(&value, "timestamp")? as i64 / 1_000_000;
        if event_time_ms <= 0 {
            return None;
        }
        let event_type = value
            .get("event_type")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_string();
        let bid_price = number(&value, "book_state__best_bid_price")?;
        let bid_qty = number(&value, "book_state__best_bid_qty").unwrap_or_default();
        let ask_price = number(&value, "book_state__best_ask_price")?;
        let ask_qty = number(&value, "book_state__best_ask_qty").unwrap_or_default();
        if bid_price <= 0.0 || ask_price <= 0.0 || ask_price < bid_price {
            return None;
        }
        let is_trade = event_type.eq_ignore_ascii_case("TRADE");
        let price = is_trade
            .then(|| number(&value, "agg__price"))
            .flatten()
            .filter(|price| *price > 0.0);
        let (price, amount, is_buyer_maker) = match price {
            Some(price) => (
                Some(price),
                Some(number(&value, "agg__quantity").unwrap_or_default()),
                Some(number(&value, "agg__is_buyer_maker").unwrap_or_default()),
            ),
            None => (None, None, None),
        };
        Some(Self {
            event_time_ms,
            bid_price,
            bid_qty,
            ask_price,
            ask_qty,
            price,
            amount,
            is_buyer_maker,
        })
    }

    fn trade_side(&self) -> bool {
        self.price.is_some()
    }

    /// The live feed's frame body, field for field.
    fn payload(&self) -> String {
        let mut payload = format!(
            "event_time_ms:{}\nreceived_time_ms:{}\npersistence_write_ms:0\npersistence_errors:0\npersistence_queue:0\nbid_price:{}\nbid_qty:{}\nask_price:{}\nask_qty:{}\n",
            self.event_time_ms,
            self.event_time_ms,
            self.bid_price,
            self.bid_qty,
            self.ask_price,
            self.ask_qty,
        );
        if self.trade_side() {
            payload.push_str(&format!(
                "price:{}\namount:{}\nis_buyer_maker:{}\n",
                self.price.unwrap_or_default(),
                self.amount.unwrap_or_default(),
                self.is_buyer_maker.unwrap_or_default(),
            ));
        } else {
            payload.push_str("amount:0\nis_buyer_maker:0\n");
        }
        payload
    }

    fn frame(&self) -> Vec<u8> {
        framed(self.payload().into_bytes())
    }

    fn warmup_row(&self) -> FeatureRow {
        let mut row = FeatureRow::new();
        row.insert("event_time_ms", self.event_time_ms as f64);
        row.insert("bid_price", self.bid_price);
        row.insert("bid_qty", self.bid_qty);
        row.insert("ask_price", self.ask_price);
        row.insert("ask_qty", self.ask_qty);
        if self.trade_side() {
            row.insert("price", self.price.unwrap_or_default());
            row.insert("amount", self.amount.unwrap_or_default());
            row.insert("is_buyer_maker", self.is_buyer_maker.unwrap_or_default());
        }
        row
    }
}

fn number(value: &serde_json::Value, key: &str) -> Option<f64> {
    let value = value.get(key)?;
    if let Some(number) = value.as_f64() {
        return number.is_finite().then_some(number);
    }
    value
        .as_str()
        .and_then(|text| text.parse::<f64>().ok())
        .filter(|number| number.is_finite())
}

fn framed(payload: Vec<u8>) -> Vec<u8> {
    let mut frame = Vec::with_capacity(4 + payload.len());
    frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    frame.extend_from_slice(&payload);
    frame
}

#[cfg(unix)]
pub fn run(config: ReplayConfig) -> Result<(), String> {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    let lookback_secs = validate_instances(&config.instances, &config.symbol)?;
    let failed = Arc::new(AtomicBool::new(false));
    let queue_depth = Arc::new(AtomicUsize::new(0));
    // Strategy sockets are named with the lower-case asset, exactly as the
    // worker binds them (`run_capture` normalises the same way).
    let socket_symbol = config.symbol.to_ascii_lowercase();
    let sender = crate::connectors::binance::websocket::live::start_strategy_fanout(
        &config.instances,
        &socket_symbol,
        Arc::clone(&failed),
        Arc::clone(&queue_depth),
    )?;

    let file = std::fs::File::open(&config.path)
        .map_err(|error| format!("open replay recording {}: {error}", config.path.display()))?;
    let reader = BufReader::with_capacity(1 << 20, file);

    let mut warmup: Vec<FeatureRow> = Vec::with_capacity(config.warmup_rows.max(1));
    let mut warmup_started_ms: Option<i64> = None;
    let mut streaming = false;
    let mut first_event_ms: Option<i64> = None;
    let started = Instant::now();
    let mut rows = 0u64;
    let mut frames = 0u64;
    let mut skipped = 0u64;

    for line in reader.lines() {
        if failed.load(Ordering::Relaxed) {
            return Err("strategy socket fan-out failed during replay".into());
        }
        let line = line.map_err(|error| format!("read {}: {error}", config.path.display()))?;
        rows += 1;
        if rows % 100_000 == 0 {
            eprintln!(
                "[replay] {} rows read, {} frames sent",
                rows, frames
            );
        }
        let Some(row) = RecordedRow::parse(&line) else {
            skipped += 1;
            continue;
        };
        if !streaming {
            // Warm up over enough event time for the strategy's own lookback;
            // a row count alone under-warms a dense recording.
            let first = *warmup_started_ms.get_or_insert(row.event_time_ms);
            warmup.push(row.warmup_row());
            let warm_enough = if config.warmup_rows > 0 {
                warmup.len() >= config.warmup_rows
            } else {
                row.event_time_ms.saturating_sub(first)
                    >= i64::try_from(lookback_secs).unwrap_or(i64::MAX) * 1_000
            };
            if !warm_enough {
                continue;
            }
            send(
                &sender,
                crate::strategy::warmup::encode_history_frame(None, "warmup_start")?,
            )?;
            for historical in &warmup {
                send(
                    &sender,
                    crate::strategy::warmup::encode_history_frame(Some(historical), "")?,
                )?;
            }
            send(
                &sender,
                crate::strategy::warmup::encode_history_frame(None, "warmup_end")?,
            )?;
            eprintln!(
                "[replay] warmed {} rows from {} before trading",
                warmup.len(),
                config.path.display()
            );
            streaming = true;
            continue;
        }

        let first = *first_event_ms.get_or_insert(row.event_time_ms);
        if config.speed > 0.0 {
            let target = Duration::from_secs_f64(
                (row.event_time_ms - first).max(0) as f64 / 1_000.0 / config.speed,
            );
            let elapsed = started.elapsed();
            if target > elapsed {
                std::thread::sleep(target - elapsed);
            }
        }
        send(&sender, row.frame())?;
        frames += 1;
    }

    if !streaming && !warmup.is_empty() {
        // The recording ended inside the warm-up window; still hand the
        // workers a closed warm-up segment instead of leaving them gated.
        eprintln!(
            "[replay] recording ends inside the warm-up window; {} rows replayed",
            warmup.len()
        );
        send(
            &sender,
            crate::strategy::warmup::encode_history_frame(None, "warmup_start")?,
        )?;
        for historical in &warmup {
            send(
                &sender,
                crate::strategy::warmup::encode_history_frame(Some(historical), "")?,
            )?;
        }
        send(
            &sender,
            crate::strategy::warmup::encode_history_frame(None, "warmup_end")?,
        )?;
    }
    eprintln!(
        "[replay] {}: {} rows, {} frames, {} skipped",
        config.path.display(),
        rows,
        frames,
        skipped
    );
    Ok(())
}

#[cfg(not(unix))]
pub fn run(_config: ReplayConfig) -> Result<(), String> {
    Err("playback replay requires Unix-domain sockets; run it on Linux or in Docker".into())
}

#[cfg(unix)]
fn validate_instances(instances: &[String], symbol: &str) -> Result<u64, String> {
    if instances.is_empty() {
        return Err(format!(
            "replay for {symbol} requires at least one strategy@asset instance"
        ));
    }
    let mut lookback_secs = 0u64;
    for instance in instances {
        let Some((strategy, asset)) = instance.split_once('@') else {
            return Err(format!(
                "invalid strategy instance '{instance}'; expected strategy@asset"
            ));
        };
        if !asset.eq_ignore_ascii_case(symbol) {
            return Err(format!(
                "replay for {symbol} cannot route strategy instance '{instance}'"
            ));
        }
        let bundle = crate::strategy::load_strategy(strategy)?;
        lookback_secs = lookback_secs.max(bundle.computer.warmup_lookback_secs());
    }
    Ok(lookback_secs)
}

#[cfg(unix)]
fn send(sender: &std::sync::mpsc::SyncSender<Vec<u8>>, frame: Vec<u8>) -> Result<(), String> {
    sender
        .send(frame)
        .map_err(|error| format!("send strategy replay frame: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(event_type: &str, trade: bool) -> String {
        let trade_fields = if trade {
            "\"agg__price\":100.5,\"agg__quantity\":2.0,\"agg__is_buyer_maker\":1"
        } else {
            "\"agg__price\":null,\"agg__quantity\":null,\"agg__is_buyer_maker\":null"
        };
        format!(
            "{{\"timestamp\":1700000000000000000,\"event_type\":\"{event_type}\",\"event_sequence\":1,\
             \"book_state__best_bid_price\":100.0,\"book_state__best_bid_qty\":1.5,\
             \"book_state__best_ask_price\":101.0,\"book_state__best_ask_qty\":2.5,{trade_fields}}}"
        )
    }

    #[test]
    fn trade_rows_carry_price_and_amount_like_the_live_feed() {
        let row = RecordedRow::parse(&line("TRADE", true)).expect("parsed trade row");
        let payload = row.payload();
        assert!(payload.contains("bid_price:100"));
        assert!(payload.lines().any(|line| line == "price:100.5"));
        assert!(payload.contains("amount:2"));
        assert!(payload.contains("is_buyer_maker:1"));
    }

    #[test]
    fn book_rows_omit_price_like_the_live_feed() {
        let payload = RecordedRow::parse(&line("LOB", false))
            .expect("parsed book row")
            .payload();
        assert!(!payload.lines().any(|line| line.starts_with("price:")));
        assert!(payload.contains("amount:0"));
    }

    #[test]
    fn rows_without_a_valid_book_are_skipped() {
        assert!(RecordedRow::parse("{\"timestamp\":0}").is_none());
        assert!(
            RecordedRow::parse(
                "{\"timestamp\":1000000,\"event_type\":\"TRADE\",\
                 \"book_state__best_bid_price\":null,\"book_state__best_ask_price\":null}"
            )
            .is_none()
        );
    }

    #[test]
    fn frame_is_length_prefixed() {
        let frame = RecordedRow::parse(&line("LOB", false)).unwrap().frame();
        let length = u32::from_le_bytes(frame[..4].try_into().unwrap()) as usize;
        assert_eq!(frame.len(), 4 + length);
    }
}
