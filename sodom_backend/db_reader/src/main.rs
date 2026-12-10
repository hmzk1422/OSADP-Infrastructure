//! Decode UETS daily `live_db` RocksDB stores into JSON, read-only.
//!
//! Usage:
//!   sodom_db_reader --root uets_db/live_db [--day YYYY-MM-DD] [--instance ofmr@btcusdt]
//!                   [--max-trades N] [--max-portfolios N] [--max-telemetry N]
//!
//! Layout and key/value encoding mirror
//! `uets_tools/pipelines/uets_db/src/{partition,store,schema}.rs`:
//!
//! * `<day>/trades/<strategy@asset>/`      keys `trades|…` (+ `ix|` index keys)
//! * `<day>/portfolio/<strategy@asset>/`   keys `portfolio|…` (+ `ix|`)
//! * `<day>/telemetry/`                    keys `<session>|<timestamp_ms>`
//! * values are bincode 1.3 (fixed-int) encodings of `TradeRecord`,
//!   `PortfolioRecord`, `TelemetryRecord`, `SessionMeta`, `SessionSummary`.
//!
//! Stores are opened read-only, so a session that is still being written can
//! be inspected without taking the writer's RocksDB lock. Sampling is done by
//! counting keys first and decoding only the selected rows, which keeps a day
//! with hundreds of thousands of snapshots cheap to serve.

use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use rocksdb::{IteratorMode, Options, DB};
use serde_json::{json, Value};
use uets_db::{OrderStatus, SessionMeta, SessionSummary, TradeIntent, TradeRecord};

#[derive(Clone, Copy)]
struct Limits {
    max_trades: usize,
    max_portfolios: usize,
    max_telemetry: usize,
}

fn trade_intent(value: &TradeIntent) -> &'static str {
    match value {
        TradeIntent::Long => "Long",
        TradeIntent::Short => "Short",
        TradeIntent::Exit => "Exit",
        TradeIntent::Hold => "Hold",
    }
}

fn order_status(value: &OrderStatus) -> &'static str {
    match value {
        OrderStatus::Submitted => "Submitted",
        OrderStatus::Accepted => "Accepted",
        OrderStatus::PartiallyFilled => "PartiallyFilled",
        OrderStatus::Filled => "Filled",
        OrderStatus::Rejected => "Rejected",
        OrderStatus::Cancelled => "Cancelled",
        OrderStatus::Uncertain => "Uncertain",
    }
}

fn ts(value: &DateTime<Utc>) -> Value {
    json!({
        "ms": value.timestamp_millis(),
        "iso": value.to_rfc3339_opts(chrono::SecondsFormat::Millis, true),
    })
}

fn json_text(text: &str) -> Value {
    serde_json::from_str::<Value>(text).unwrap_or_else(|_| Value::String(text.to_string()))
}

fn trade_json(record: &TradeRecord) -> Value {
    json!({
        "session_id": record.session_id,
        "instance": record.instance.composite(),
        "strategy_id": record.instance.strategy_id,
        "asset_id": record.instance.asset_id,
        "symbol": record.symbol,
        "event_time": ts(&record.event_time),
        "feature_inputs": json_text(&record.feature_inputs),
        "decision": trade_intent(&record.decision),
        "decision_metadata": json_text(&record.decision_metadata),
        "intent": trade_intent(&record.intent),
        "order_events": record.order_events.iter().map(|event| json!({
            "order_id": event.order_id,
            "status": order_status(&event.status),
            "filled_qty": event.filled_qty,
            "fill_price": event.fill_price,
            "fee": event.fee,
            "timestamp": ts(&event.timestamp),
        })).collect::<Vec<_>>(),
        "entry_price": record.entry_price,
        "exit_price": record.exit_price,
        "tp_price": record.tp_price,
        "sl_price": record.sl_price,
        "vertical_time": record.vertical_time.as_ref().map(ts),
        "fill_qty": record.fill_qty,
        "fees": record.fees,
        "realized_pnl": record.realized_pnl,
        "model_version": record.model_version,
        "config_id": record.config_id,
    })
}

fn portfolio_json(record: &uets_db::PortfolioRecord) -> Value {
    json!({
        "session_id": record.session_id,
        "instance": record.instance.composite(),
        "strategy_id": record.instance.strategy_id,
        "asset_id": record.asset_id,
        "timestamp": ts(&record.timestamp),
        "allocated_capital": record.allocated_capital,
        "cash": record.cash,
        "equity": record.equity,
        "realized_pnl": record.realized_pnl,
        "unrealized_pnl": record.unrealized_pnl,
        "cumulative_return": record.cumulative_return,
        "sortino": record.sortino,
        "drawdown": record.drawdown,
        "max_drawdown": record.max_drawdown,
        "gross_exposure": record.gross_exposure,
        "net_exposure": record.net_exposure,
        "margin_used": record.margin_used,
        "available_margin": record.available_margin,
        "effective_leverage": record.effective_leverage,
        "fees_paid": record.fees_paid,
        "trade_count": record.trade_count,
        "win_count": record.win_count,
        "loss_count": record.loss_count,
        "win_rate": record.win_rate,
    })
}

fn session_json(meta: &SessionMeta) -> Value {
    json!({
        "id": meta.id,
        "started_at": ts(&meta.started_at),
        "ended_at": meta.ended_at.as_ref().map(ts),
        "active": meta.active,
    })
}

fn summary_json(summary: &SessionSummary) -> Value {
    json!({
        "session_id": summary.session_id,
        "finalized_at": ts(&summary.finalized_at),
        "trade_count": summary.trade_count,
        "portfolio_snapshots": summary.portfolio_snapshots,
        "final_equity": summary.final_equity,
        "cumulative_return": summary.cumulative_return,
        "sortino": summary.sortino,
        "max_drawdown": summary.max_drawdown,
    })
}

fn open_read_only(path: &Path) -> Result<DB, String> {
    if !path.join("CURRENT").is_file() {
        return Err(format!("not a RocksDB store: {}", path.display()));
    }
    let options = Options::default();
    DB::open_for_read_only(&options, path, false).map_err(|error| error.to_string())
}

fn instance_dirs(root: &Path, day: &str, kind: &str) -> Vec<(String, PathBuf)> {
    let dir = root.join(day).join(kind);
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut out: Vec<(String, PathBuf)> = entries
        .flatten()
        .filter(|entry| entry.file_type().map(|t| t.is_dir()).unwrap_or(false))
        .filter(|entry| entry.path().join("CURRENT").is_file())
        .map(|entry| (entry.file_name().to_string_lossy().to_string(), entry.path()))
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// Keys (namespace prefix stripped) matching `prefix`, in key order.
fn keys_with_prefix(db: &DB, namespace: &str, prefix: &str) -> Vec<Vec<u8>> {
    let full = format!("{namespace}/{prefix}").into_bytes();
    let mut out = Vec::new();
    for entry in db.iterator(IteratorMode::From(&full, rocksdb::Direction::Forward)) {
        let Ok((key, _)) = entry else { break };
        if !key.starts_with(&full) {
            break;
        }
        out.push(key[namespace.len() + 1..].to_vec());
    }
    out
}

fn decode_value<T: serde::de::DeserializeOwned>(db: &DB, namespace: &str, key: &[u8]) -> Option<T> {
    let mut full = namespace.as_bytes().to_vec();
    full.push(b'/');
    full.extend_from_slice(key);
    let value = db.get(full).ok().flatten()?;
    bincode::deserialize(&value).ok()
}

/// Indices selected by even sampling of `total` into at most `limit` rows.
fn sampled_indices(total: usize, limit: usize) -> Vec<usize> {
    if limit == 0 {
        return Vec::new();
    }
    if total <= limit {
        return (0..total).collect();
    }
    let stride = total as f64 / limit as f64;
    (0..limit)
        .map(|index| ((index as f64) * stride).floor() as usize)
        .collect()
}

fn decode_instance<T: serde::de::DeserializeOwned, F: Fn(&T) -> Value>(
    path: &Path,
    namespace: &str,
    primary_prefix: &str,
    limit: usize,
    map: F,
    errors: &mut Vec<Value>,
) -> (Vec<Value>, usize) {
    let db = match open_read_only(path) {
        Ok(db) => db,
        Err(error) => {
            errors.push(json!({"store": path.display().to_string(), "error": error}));
            return (Vec::new(), 0);
        }
    };
    let keys: Vec<Vec<u8>> = keys_with_prefix(&db, namespace, primary_prefix)
        .into_iter()
        .filter(|key| !key.starts_with(b"ix|"))
        .collect();
    let total = keys.len();
    let mut records = Vec::new();
    for index in sampled_indices(total, limit) {
        if let Some(record) = decode_value::<T>(&db, namespace, &keys[index]) {
            records.push(map(&record));
        }
    }
    (records, total)
}

fn decode_telemetry(path: &Path, limit: usize, errors: &mut Vec<Value>) -> (Vec<Value>, usize) {
    let db = match open_read_only(path) {
        Ok(db) => db,
        Err(error) => {
            errors.push(json!({"store": path.display().to_string(), "error": error}));
            return (Vec::new(), 0);
        }
    };
    let keys = keys_with_prefix(&db, "telemetry", "");
    let total = keys.len();
    let mut records = Vec::new();
    for index in sampled_indices(total, limit) {
        let Some(record) = decode_value::<uets_db::TelemetryRecord>(&db, "telemetry", &keys[index])
        else {
            continue;
        };
        records.push(json!({
            "session_id": record.session_id,
            "timestamp_ms": record.timestamp_ms,
            "connection_count": record.connection_count,
            "total_ram_mb": record.total_ram_mb,
            "total_cpu_percent": record.total_cpu_percent,
            "latency_mean_ms": record.latency_mean_ms,
            "latency_sum_ms": record.latency_sum_ms,
            "latency_observations": record.latency_observations,
            "connections": record.connections.iter().map(|c| json!({
                "strategy_id": c.strategy_id,
                "asset_id": c.asset_id,
                "ram_mb": c.ram_mb,
                "cpu_percent": c.cpu_percent,
                "latency_mean_ms": c.latency_mean_ms,
                "latency_p95_ms": c.latency_p95_ms,
                "latency_p99_ms": c.latency_p99_ms,
                "public_ping_rtt_ms": c.public_ping_rtt_ms,
                "order_ack_rtt_ms": c.order_ack_rtt_ms,
            })).collect::<Vec<_>>(),
        }));
    }
    (records, total)
}

fn decode_metadata(path: &Path, errors: &mut Vec<Value>) -> (Vec<Value>, Vec<Value>) {
    let db = match open_read_only(path) {
        Ok(db) => db,
        Err(error) => {
            errors.push(json!({"store": path.display().to_string(), "error": error}));
            return (Vec::new(), Vec::new());
        }
    };
    let mut sessions = Vec::new();
    for key in keys_with_prefix(&db, "metadata", "session|") {
        if let Some(meta) = decode_value::<SessionMeta>(&db, "metadata", &key) {
            sessions.push(session_json(&meta));
        }
    }
    let mut summaries = Vec::new();
    for key in keys_with_prefix(&db, "metadata", "summary|") {
        if let Some(summary) = decode_value::<SessionSummary>(&db, "metadata", &key) {
            summaries.push(summary_json(&summary));
        }
    }
    let _ = Path::new(path);
    (sessions, summaries)
}

fn collector(root: &Path, day: &str, instance_filter: Option<&str>, limits: Limits) -> Value {
    let mut errors: Vec<Value> = Vec::new();
    let mut trades: Vec<Value> = Vec::new();
    let mut portfolios: Vec<Value> = Vec::new();
    let mut sessions: Vec<Value> = Vec::new();
    let mut summaries: Vec<Value> = Vec::new();
    let mut counts = json!({"trades": 0, "portfolios": 0, "telemetry": 0});

    let mut trade_total = 0usize;
    for (name, path) in instance_dirs(root, day, "trades") {
        if instance_filter.is_some_and(|wanted| wanted != name) {
            continue;
        }
        let (records, total) = decode_instance(
            &path,
            "trades",
            "trades|",
            limits.max_trades,
            trade_json,
            &mut errors,
        );
        trade_total += total;
        trades.extend(records);
    }

    let mut portfolio_total = 0usize;
    for (name, path) in instance_dirs(root, day, "portfolio") {
        if instance_filter.is_some_and(|wanted| wanted != name) {
            continue;
        }
        let (records, total) = decode_instance(
            &path,
            "portfolio",
            "portfolio|",
            limits.max_portfolios,
            portfolio_json,
            &mut errors,
        );
        portfolio_total += total;
        portfolios.extend(records);
        let (day_sessions, day_summaries) = decode_metadata(&path, &mut errors);
        for value in day_sessions {
            if !sessions.contains(&value) {
                sessions.push(value);
            }
        }
        for value in day_summaries {
            if !summaries.contains(&value) {
                summaries.push(value);
            }
        }
    }

    let (telemetry, telemetry_total) = decode_telemetry(
        &root.join(day).join("telemetry"),
        limits.max_telemetry,
        &mut errors,
    );

    counts["trades"] = json!(trade_total);
    counts["portfolios"] = json!(portfolio_total);
    counts["telemetry"] = json!(telemetry_total);

    trades.sort_by_key(|value| value["event_time"]["ms"].as_i64().unwrap_or(0));
    portfolios.sort_by_key(|value| value["timestamp"]["ms"].as_i64().unwrap_or(0));

    json!({
        "day": day,
        "counts": counts,
        "trades": trades,
        "portfolios": portfolios,
        "telemetry": telemetry,
        "sessions": sessions,
        "summaries": summaries,
        "errors": errors,
    })
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut root = PathBuf::from("uets_db/live_db");
    let mut day: Option<String> = None;
    let mut instance: Option<String> = None;
    let mut limits = Limits {
        max_trades: 5000,
        max_portfolios: 2000,
        max_telemetry: 200,
    };
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--root" => root = PathBuf::from(args.next().ok_or("--root requires a path")?),
            "--day" => day = Some(args.next().ok_or("--day requires YYYY-MM-DD")?),
            "--instance" => instance = Some(args.next().ok_or("--instance requires strategy@asset")?),
            "--max-trades" => {
                limits.max_trades = args
                    .next()
                    .ok_or("--max-trades requires a number")?
                    .parse()
                    .map_err(|_| "--max-trades requires a number")?
            }
            "--max-portfolios" => {
                limits.max_portfolios = args
                    .next()
                    .ok_or("--max-portfolios requires a number")?
                    .parse()
                    .map_err(|_| "--max-portfolios requires a number")?
            }
            "--max-telemetry" => {
                limits.max_telemetry = args
                    .next()
                    .ok_or("--max-telemetry requires a number")?
                    .parse()
                    .map_err(|_| "--max-telemetry requires a number")?
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }

    if !root.is_dir() {
        return Err(format!("live db root not found: {}", root.display()));
    }

    let days: Vec<String> = match day {
        Some(day) => {
            if !uets_db::partition::is_day_name(&day) || !root.join(&day).is_dir() {
                return Err(format!("no live db day {day} under {}", root.display()));
            }
            vec![day]
        }
        None => uets_db::partition::list_days(&root).map_err(|error| error.to_string())?,
    };

    let payload = json!({
        "root": root.display().to_string(),
        "days": days.iter().map(|day| collector(&root, day, instance.as_deref(), limits)).collect::<Vec<_>>(),
    });
    let text = serde_json::to_string(&payload).map_err(|error| error.to_string())?;
    println!("{text}");
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("sodom_db_reader: {error}");
        std::process::exit(2);
    }
}
