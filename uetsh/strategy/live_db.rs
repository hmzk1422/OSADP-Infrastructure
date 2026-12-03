//! live_db: live engine -> RocksDB via `uets_db`.
//! Physical layout:
//!   live_db/YYYY-MM-DD/trades/<strategy@asset>/
//!   live_db/YYYY-MM-DD/portfolio/<strategy@asset>/
//! Each day is an independent RocksDB instance. Records retain session and
//! strategy identity for historical queries across daily partitions.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uets_db::partition::{self, DbKind, RollingDb};
use uets_db::{
    OrderEvent, OrderStatus, QueryFilter, SchemaVersion, StrategyInstance, TradeIntent,
    TradeRecord, UetsDb,
};

type DailyDatabase = std::sync::Mutex<RollingDb<UetsDb>>;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LiveTradeTick {
    pub session_id: String,
    pub strategy_id: String,
    pub asset_id: String,
    pub symbol: String,
    pub seq: u64,
    pub event_time_ms: Option<u64>,
    pub received_time_ms: Option<u64>,
    pub price: Option<f64>,
    pub amount: Option<f64>,
    pub is_buyer_maker: Option<bool>,
    pub bid_price: Option<f64>,
    pub bid_qty: Option<f64>,
    pub ask_price: Option<f64>,
    pub ask_qty: Option<f64>,
    pub raw_inputs_json: String,
    pub features_json: String,
    pub decision: String,
    pub position: String,
    pub fills_json: String,
    pub equity: f64,
    pub cash: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LivePortfolioSnapshot {
    pub session_id: String,
    pub strategy_id: String,
    pub asset_id: String,
    pub symbol: String,
    pub seq: u64,
    pub event_time_ms: Option<u64>,
    pub cash: f64,
    pub equity: f64,
    pub realized_pnl: f64,
    pub unrealized_pnl: f64,
    pub fees_paid: f64,
    pub gross_exposure: f64,
    pub net_exposure: f64,
    pub margin_used: f64,
    pub available_margin: f64,
    pub effective_leverage: f64,
    pub r_multiple_sum: f64,
    pub r_trades: u64,
    pub sortino: f64,
    pub win_rate: f64,
    pub cumulative_return: f64,
    pub max_drawdown: f64,
    pub trades: usize,
    pub wins: usize,
    pub losses: usize,
    pub expectancy_rr: f64,
    pub mdd: f64,
}

pub struct LiveDb {
    trades_db: Option<DailyDatabase>,
    portfolio_db: Option<DailyDatabase>,
    root: PathBuf,
    store_id: String,
    session_id: String,
    strategy_id: String,
    asset_id: String,
    symbol: String,
    legacy_session_data: bool,
    seq: AtomicU64,
    last_write_ms: Arc<std::sync::Mutex<f64>>,
    errors: Arc<AtomicU64>,
}

impl LiveDb {
    pub fn open(
        live_db_root: impl Into<PathBuf>,
        session_id: &str,
        strategy_id: &str,
        asset_id: &str,
    ) -> Self {
        let asset_id = asset_id.to_ascii_lowercase();
        let strategy_id = strategy_id.to_ascii_lowercase();
        let symbol = asset_id.to_ascii_uppercase();
        let root: PathBuf = live_db_root.into();
        let errors = Arc::new(AtomicU64::new(0));
        let last_write_ms = Arc::new(std::sync::Mutex::new(0.0));
        let store_id = StrategyInstance::new(&strategy_id, &asset_id).composite();
        let now = partition::unix_now();
        let trades_db = match RollingDb::open(&root, DbKind::Trades, &store_id, now) {
            Ok(db) => Some(std::sync::Mutex::new(db)),
            Err(error) => {
                eprintln!(
                    "[live_db] daily trades open failed: {error}; trades persistence disabled"
                );
                errors.fetch_add(1, Ordering::Relaxed);
                None
            }
        };
        let portfolio_db = match RollingDb::open(&root, DbKind::Portfolio, &store_id, now) {
            Ok(db) => Some(std::sync::Mutex::new(db)),
            Err(error) => {
                eprintln!(
                    "[live_db] daily portfolio open failed: {error}; portfolio persistence disabled"
                );
                errors.fetch_add(1, Ordering::Relaxed);
                None
            }
        };
        let legacy_session_data = ["trades", "portfolio"]
            .iter()
            .any(|kind| root.join(kind).join(session_id).is_dir());
        if legacy_session_data {
            eprintln!(
                "[live_db] legacy per-session stores found for {session_id}; daily recovery state will be required before this instance can resume"
            );
        }

        Self {
            trades_db,
            portfolio_db,
            root,
            store_id,
            session_id: session_id.to_string(),
            strategy_id: strategy_id.to_string(),
            asset_id: asset_id.to_string(),
            symbol,
            legacy_session_data,
            seq: AtomicU64::new(0),
            last_write_ms,
            errors,
        }
    }

    pub fn disabled() -> Self {
        Self {
            trades_db: None,
            portfolio_db: None,
            root: PathBuf::new(),
            store_id: String::new(),
            session_id: String::new(),
            strategy_id: String::new(),
            asset_id: String::new(),
            symbol: String::new(),
            legacy_session_data: false,
            seq: AtomicU64::new(0),
            last_write_ms: Arc::new(std::sync::Mutex::new(0.0)),
            errors: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn enabled(&self) -> bool {
        self.trades_db.is_some() || self.portfolio_db.is_some()
    }

    pub fn last_write_ms(&self) -> f64 {
        *self.last_write_ms.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn error_count(&self) -> u64 {
        self.errors.load(Ordering::Relaxed)
    }

    pub fn next_seq(&self) -> u64 {
        self.seq.load(Ordering::Relaxed)
    }

    fn current_database(&self, database: &DailyDatabase) -> Arc<UetsDb> {
        let mut rolling = database.lock().unwrap_or_else(|error| error.into_inner());
        if let Err(error) = rolling.tick(partition::unix_now()) {
            self.errors.fetch_add(1, Ordering::Relaxed);
            eprintln!(
                "[live_db] daily {} rollover failed ({error}); continuing to write the previous partition and retry",
                rolling.current_day()
            );
        }
        Arc::clone(rolling.current())
    }

    pub fn flush(&self) {
        if let Some(database) = self.trades_db.as_ref() {
            if let Err(error) = self.current_database(database).flush() {
                self.errors.fetch_add(1, Ordering::Relaxed);
                eprintln!("[live_db] trades flush failed (counted): {error}");
            }
        }
        if let Some(database) = self.portfolio_db.as_ref() {
            if let Err(error) = self.current_database(database).flush() {
                self.errors.fetch_add(1, Ordering::Relaxed);
                eprintln!("[live_db] portfolio flush failed (counted): {error}");
            }
        }
    }

    pub fn read_all(&self) -> Result<(Vec<LiveTradeTick>, Vec<LivePortfolioSnapshot>), String> {
        let filter = QueryFilter::new()
            .strategy(&self.strategy_id)
            .asset(&self.asset_id);

        let mut trades = Vec::new();
        for record in self.query_trades(&filter)? {
            trades.push(trade_record_to_tick(&record)?);
        }
        trades.sort_by_key(|t: &LiveTradeTick| t.seq);

        let mut portfolios = Vec::new();
        for record in self.query_portfolio(&filter)? {
            portfolios.push(portfolio_record_to_snapshot(&record));
        }
        portfolios.sort_by_key(|p: &LivePortfolioSnapshot| p.seq);

        Ok((trades, portfolios))
    }

    pub fn read_recovery_state(&self) -> Result<Option<Vec<u8>>, String> {
        let database = self
            .portfolio_db
            .as_ref()
            .ok_or_else(|| "portfolio database is unavailable for crash recovery".to_string())?;
        let state = database
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .current()
            .read_runtime_state("ofmr_account_v1")
            .map_err(|error| format!("read persisted OFMR account state: {error}"))?;
        if state.is_none() && self.legacy_session_data {
            return Err(
                "legacy per-session RocksDB data exists without a daily recovery state; migrate it before resuming to avoid resetting the account"
                    .into(),
            );
        }
        Ok(state)
    }

    pub fn write_recovery_state(&self, state: &[u8]) -> Result<(), String> {
        let database = self
            .portfolio_db
            .as_ref()
            .ok_or_else(|| "portfolio database is unavailable for crash recovery".to_string())?;
        self.current_database(database)
            .write_runtime_state("ofmr_account_v1", state)
            .map_err(|error| format!("persist OFMR account state: {error}"))
    }

    pub fn read_market_state(&self) -> Result<Option<Vec<u8>>, String> {
        let database = self
            .portfolio_db
            .as_ref()
            .ok_or_else(|| "portfolio database is unavailable for crash recovery".to_string())?;
        self.current_database(database)
            .read_runtime_state("ofmr_market_state_v1")
            .map_err(|error| format!("read persisted OFMR market state: {error}"))
    }

    pub fn write_market_state(&self, state: &[u8]) -> Result<(), String> {
        let database = self
            .portfolio_db
            .as_ref()
            .ok_or_else(|| "portfolio database is unavailable for crash recovery".to_string())?;
        self.current_database(database)
            .write_runtime_state("ofmr_market_state_v1", state)
            .map_err(|error| format!("persist OFMR market state: {error}"))
    }

    pub fn has_persisted_history(&self) -> Result<bool, String> {
        if self.legacy_session_data {
            return Ok(true);
        }
        let filter = QueryFilter::new()
            .strategy(&self.strategy_id)
            .asset(&self.asset_id);
        let (trades, portfolios) = self.read_instance_history(&filter)?;
        Ok(!trades.is_empty() || !portfolios.is_empty())
    }

    fn query_trades(&self, filter: &QueryFilter) -> Result<Vec<TradeRecord>, String> {
        let Some(database) = self.trades_db.as_ref() else {
            return Ok(Vec::new());
        };
        let current = self.current_database(database);
        let current_day = database
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .current_day()
            .to_string();
        let mut records = current
            .query_trades(filter)
            .map_err(|error| format!("read current daily trades: {error}"))?;

        for day in partition::list_days(&self.root)
            .map_err(|error| format!("list daily trade stores: {error}"))?
        {
            if day == current_day {
                continue;
            }
            let path = partition::db_path(&self.root, &day, DbKind::Trades, &self.store_id);
            if !path.is_dir() {
                continue;
            }
            let db = UetsDb::open(&path)
                .map_err(|error| format!("open historical trades {}: {error}", path.display()))?;
            records.extend(
                db.query_trades(filter).map_err(|error| {
                    format!("read historical trades {}: {error}", path.display())
                })?,
            );
            db.shutdown()
                .map_err(|error| format!("close historical trades {}: {error}", path.display()))?;
        }
        Ok(records)
    }

    fn query_portfolio(
        &self,
        filter: &QueryFilter,
    ) -> Result<Vec<uets_db::PortfolioRecord>, String> {
        let Some(database) = self.portfolio_db.as_ref() else {
            return Ok(Vec::new());
        };
        let current = self.current_database(database);
        let current_day = database
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .current_day()
            .to_string();
        let mut records = current
            .query_portfolio(filter)
            .map_err(|error| format!("read current daily portfolio: {error}"))?;

        for day in partition::list_days(&self.root)
            .map_err(|error| format!("list daily portfolio stores: {error}"))?
        {
            if day == current_day {
                continue;
            }
            let path = partition::db_path(&self.root, &day, DbKind::Portfolio, &self.store_id);
            if !path.is_dir() {
                continue;
            }
            let db = UetsDb::open(&path).map_err(|error| {
                format!("open historical portfolio {}: {error}", path.display())
            })?;
            records.extend(db.query_portfolio(filter).map_err(|error| {
                format!("read historical portfolio {}: {error}", path.display())
            })?);
            db.shutdown().map_err(|error| {
                format!("close historical portfolio {}: {error}", path.display())
            })?;
        }
        Ok(records)
    }

    fn read_instance_history(
        &self,
        filter: &QueryFilter,
    ) -> Result<(Vec<TradeRecord>, Vec<uets_db::PortfolioRecord>), String> {
        Ok((self.query_trades(filter)?, self.query_portfolio(filter)?))
    }

    pub fn record_tick(
        &self,
        raw: &crate::core::feature::FeatureRow,
        computed: &crate::core::feature::FeatureRow,
        event_time_ms: Option<u64>,
        received_time_ms: Option<u64>,
        decision: &str,
        previous_position: &str,
        position: &str,
        fills: &[crate::core::order::Fill],
        previous_entry_price: Option<f64>,
        previous_realized_pnl: f64,
        previous_fees: f64,
        realized_pnl: f64,
        fees: f64,
        equity: f64,
        cash: f64,
    ) {
        self.seq.fetch_add(1, Ordering::Relaxed);
        if fills.is_empty() {
            return;
        }
        let Some(database) = self.trades_db.as_ref() else {
            return;
        };
        let started = std::time::Instant::now();
        let event_time = event_time_ms
            .and_then(|ms| DateTime::from_timestamp_millis(ms as i64))
            .unwrap_or_else(Utc::now);
        let fill_qty = fills.iter().map(|fill| fill.qty).sum::<f64>();
        let fill_notional = fills.iter().map(|fill| fill.price * fill.qty).sum::<f64>();
        let fill_price = fill_notional / fill_qty;
        let fees_paid = fees - previous_fees;
        let gross_realized_pnl = realized_pnl - previous_realized_pnl;
        if !fill_qty.is_finite()
            || fill_qty <= 0.0
            || !fill_price.is_finite()
            || !fees_paid.is_finite()
            || !gross_realized_pnl.is_finite()
            || fills.iter().any(|fill| {
                !fill.qty.is_finite()
                    || fill.qty <= 0.0
                    || !fill.price.is_finite()
                    || !fill.fee.is_finite()
            })
        {
            self.errors.fetch_add(1, Ordering::Relaxed);
            eprintln!("[live_db] invalid fill data; execution record was not written");
            return;
        }

        let db = self.current_database(database);
        let filter = QueryFilter::new()
            .strategy(&self.strategy_id)
            .asset(&self.asset_id);
        let out = db.query_trades(&filter).and_then(|records| {
            let daily_pnl_before = records
                .iter()
                .map(|record| record.realized_pnl - record.fees)
                .sum::<f64>();
            let net_realized_delta = gross_realized_pnl - fees_paid;
            let daily_cumulative_pnl = daily_pnl_before + net_realized_delta;
            let intent = match decision {
                value if value.contains("Short") => TradeIntent::Short,
                value if value.contains("Exit") => TradeIntent::Exit,
                value if value.contains("Hold") => TradeIntent::Hold,
                _ => TradeIntent::Long,
            };
            let order_events = fills
                .iter()
                .map(|fill| OrderEvent {
                    order_id: fill.order_id.as_str().to_string(),
                    status: OrderStatus::Filled,
                    filled_qty: fill.qty,
                    fill_price: Some(fill.price),
                    fee: fill.fee,
                    timestamp: event_time.clone(),
                })
                .collect();
            let record = TradeRecord {
                schema: SchemaVersion::default(),
                session_id: self.session_id.clone(),
                instance: StrategyInstance::new(&self.strategy_id, &self.asset_id),
                symbol: self.symbol.clone(),
                event_time,
                feature_inputs: feature_inputs_json(raw, computed),
                decision: intent.clone(),
                decision_metadata: serde_json::json!({
                    "decision": decision,
                    "position_before": previous_position,
                    "position_after": position,
                    "received_time_ms": received_time_ms,
                    "equity": equity,
                    "cash": cash,
                    "realized_pnl_net": net_realized_delta,
                    "cumulative_pnl_day": daily_cumulative_pnl,
                })
                .to_string(),
                intent,
                order_events,
                entry_price: if previous_position == "Flat" {
                    Some(fill_price)
                } else {
                    previous_entry_price
                },
                exit_price: if decision.contains("Exit") || position == "Flat" {
                    Some(fill_price)
                } else {
                    None
                },
                tp_price: None,
                sl_price: None,
                vertical_time: None,
                fill_qty,
                fees: fees_paid,
                realized_pnl: gross_realized_pnl,
                model_version: self.strategy_id.clone(),
                config_id: self.strategy_id.clone(),
            };
            db.write_trade(&record)
        });
        *self.last_write_ms.lock().unwrap_or_else(|e| e.into_inner()) =
            started.elapsed().as_secs_f64() * 1_000.0;
        if let Err(error) = out {
            self.errors.fetch_add(1, Ordering::Relaxed);
            eprintln!("[live_db] execution write failed (counted): {error}");
        }
    }

    pub fn record_portfolio(&self, snapshot: LivePortfolioSnapshot) {
        let Some(database) = self.portfolio_db.as_ref() else {
            return;
        };
        let started = std::time::Instant::now();
        let out = {
            let event_time = snapshot
                .event_time_ms
                .and_then(|ms| DateTime::from_timestamp_millis(ms as i64))
                .unwrap_or_else(Utc::now);
            let record = uets_db::PortfolioRecord {
                schema: SchemaVersion::default(),
                session_id: self.session_id.clone(),
                instance: StrategyInstance::new(&self.strategy_id, &self.asset_id),
                asset_id: self.asset_id.clone(),
                timestamp: event_time,
                allocated_capital: snapshot.equity,
                cash: snapshot.cash,
                equity: snapshot.equity,
                realized_pnl: snapshot.realized_pnl,
                unrealized_pnl: snapshot.unrealized_pnl,
                cumulative_return: snapshot.cumulative_return,
                sortino: snapshot.sortino,
                drawdown: snapshot.mdd,
                max_drawdown: snapshot.mdd,
                gross_exposure: snapshot.gross_exposure,
                net_exposure: snapshot.net_exposure,
                margin_used: snapshot.margin_used,
                available_margin: snapshot.available_margin,
                effective_leverage: snapshot.effective_leverage,
                fees_paid: snapshot.fees_paid,
                trade_count: snapshot.trades,
                win_count: snapshot.wins,
                loss_count: snapshot.losses,
                win_rate: snapshot.win_rate,
            };
            self.current_database(database)
                .write_portfolio(&record)
                .map_err(|e| e.to_string())
        };
        *self.last_write_ms.lock().unwrap_or_else(|e| e.into_inner()) =
            started.elapsed().as_secs_f64() * 1_000.0;
        if let Err(error) = out {
            self.errors.fetch_add(1, Ordering::Relaxed);
            eprintln!("[live_db] portfolio write failed (counted): {error}");
        }
    }
}

fn trade_record_to_tick(record: &TradeRecord) -> Result<LiveTradeTick, String> {
    let metadata = record
        .decision_metadata_json()
        .map_err(|error| format!("decode trade decision metadata: {error}"))?;
    let fills = record
        .order_events
        .iter()
        .map(|event| {
            serde_json::json!({
                "order": event.order_id,
                "status": format!("{:?}", event.status),
                "qty": event.filled_qty,
                "price": event.fill_price,
                "fee": event.fee,
            })
        })
        .collect::<Vec<_>>();
    Ok(LiveTradeTick {
        session_id: record.session_id.clone(),
        strategy_id: record.instance.strategy_id.clone(),
        asset_id: record.instance.asset_id.clone(),
        symbol: record.symbol.clone(),
        seq: record
            .event_time
            .timestamp_nanos_opt()
            .map(|n| (n / 1_000_000) as u64)
            .unwrap_or(0),
        event_time_ms: Some(record.event_time.timestamp_millis() as u64),
        received_time_ms: metadata
            .get("received_time_ms")
            .and_then(serde_json::Value::as_u64),
        price: record.entry_price.or(record.exit_price),
        amount: Some(record.fill_qty),
        is_buyer_maker: None,
        bid_price: None,
        bid_qty: None,
        ask_price: None,
        ask_qty: None,
        raw_inputs_json: record.feature_inputs.clone(),
        features_json: record.feature_inputs.clone(),
        decision: metadata
            .get("decision")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_else(|| match record.decision {
                TradeIntent::Long => "Long",
                TradeIntent::Short => "Short",
                TradeIntent::Exit => "Exit",
                TradeIntent::Hold => "Hold",
            })
            .to_string(),
        position: metadata
            .get("position_after")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_string(),
        fills_json: serde_json::Value::Array(fills).to_string(),
        equity: metadata
            .get("equity")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or_default(),
        cash: metadata
            .get("cash")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or_default(),
    })
}

fn portfolio_record_to_snapshot(record: &uets_db::PortfolioRecord) -> LivePortfolioSnapshot {
    LivePortfolioSnapshot {
        session_id: record.session_id.clone(),
        strategy_id: record.instance.strategy_id.clone(),
        asset_id: record.instance.asset_id.clone(),
        symbol: record.asset_id.to_ascii_uppercase(),
        seq: record
            .timestamp
            .timestamp_nanos_opt()
            .map(|n| (n / 1_000_000) as u64)
            .unwrap_or(0),
        event_time_ms: Some(record.timestamp.timestamp_millis() as u64),
        cash: record.cash,
        equity: record.equity,
        realized_pnl: record.realized_pnl,
        unrealized_pnl: record.unrealized_pnl,
        fees_paid: record.fees_paid,
        gross_exposure: record.gross_exposure,
        net_exposure: record.net_exposure,
        margin_used: record.margin_used,
        available_margin: record.available_margin,
        effective_leverage: record.effective_leverage,
        r_multiple_sum: 0.0,
        r_trades: 0,
        sortino: record.sortino,
        win_rate: record.win_rate,
        cumulative_return: record.cumulative_return,
        max_drawdown: record.max_drawdown,
        trades: record.trade_count,
        wins: record.win_count,
        losses: record.loss_count,
        expectancy_rr: 0.0,
        mdd: record.max_drawdown,
    }
}

fn feature_inputs_json(
    raw: &crate::core::feature::FeatureRow,
    computed: &crate::core::feature::FeatureRow,
) -> String {
    serde_json::json!({
        "raw": feature_row_json(raw),
        "computed": feature_row_json(computed),
    })
    .to_string()
}

fn feature_row_json(row: &crate::core::feature::FeatureRow) -> serde_json::Value {
    let mut map = serde_json::Map::new();
    for (name, value) in row.iter() {
        match value {
            crate::core::feature::FeatureValue::Number(v) => {
                map.insert(name.to_string(), serde_json::json!(v));
            }
            crate::core::feature::FeatureValue::Missing => {
                map.insert(name.to_string(), serde_json::Value::Null);
            }
        }
    }
    serde_json::Value::Object(map)
}

pub fn default_live_db_root() -> PathBuf {
    crate::runtime_paths::workspace_root()
        .join("market_data")
        .join("live_db")
}

pub fn new_session_id() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    format!("live_{nanos}_{}", std::process::id())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_db_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let db = LiveDb::open(dir.path(), "sess_1", "ofmr", "btcusdt");
        assert!(db.enabled());

        let disabled = LiveDb::disabled();
        assert!(!disabled.enabled());
        assert_eq!(disabled.next_seq(), 0);
        disabled.record_tick(
            &crate::core::feature::FeatureRow::default(),
            &crate::core::feature::FeatureRow::default(),
            None,
            None,
            "Hold",
            "Flat",
            "Flat",
            &[],
            None,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        );
        disabled.record_portfolio(crate::strategy::live_db::LivePortfolioSnapshot {
            session_id: String::new(),
            strategy_id: String::new(),
            asset_id: String::new(),
            symbol: String::new(),
            seq: 0,
            event_time_ms: None,
            cash: 0.0,
            equity: 0.0,
            realized_pnl: 0.0,
            unrealized_pnl: 0.0,
            fees_paid: 0.0,
            gross_exposure: 0.0,
            net_exposure: 0.0,
            margin_used: 0.0,
            available_margin: 0.0,
            effective_leverage: 0.0,
            r_multiple_sum: 0.0,
            r_trades: 0,
            sortino: 0.0,
            win_rate: 0.0,
            cumulative_return: 0.0,
            max_drawdown: 0.0,
            trades: 0,
            wins: 0,
            losses: 0,
            expectancy_rr: 0.0,
            mdd: 0.0,
        });
        assert_eq!(disabled.error_count(), 0);
    }

    #[test]
    fn executed_fills_are_saved_in_daily_instance_store_with_profit_context() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        let db = LiveDb::open(root, "sess_1", "OFMR", "BTCUSDT");
        let row = crate::core::feature::FeatureRow::default();
        let fill = crate::core::order::Fill::new(
            "order-1",
            "BTCUSDT",
            crate::core::order::Side::Buy,
            2.0,
            100.0,
            0.2,
        );
        db.record_tick(
            &row,
            &row,
            Some(1_798_692_000_000),
            Some(1_798_692_000_010),
            "EnterLong",
            "Flat",
            "Long",
            &[fill],
            None,
            0.0,
            0.0,
            0.0,
            0.2,
            9_999.8,
            9_999.8,
        );
        db.record_tick(
            &row,
            &row,
            Some(1_798_692_001_000),
            None,
            "Hold",
            "Long",
            "Long",
            &[],
            Some(100.0),
            0.0,
            0.2,
            0.0,
            0.2,
            9_999.8,
            9_999.8,
        );

        let (trades, portfolios) = db.read_all().unwrap();
        assert_eq!(trades.len(), 1, "unfilled decisions are not trades");
        assert_eq!(trades[0].decision, "EnterLong");
        assert_eq!(trades[0].position, "Long");
        assert_eq!(trades[0].price, Some(100.0));
        assert_eq!(trades[0].amount, Some(2.0));
        assert!(trades[0].fills_json.contains("order-1"));
        assert!(portfolios.is_empty());

        let day = partition::utc_today();
        let instance_trades = partition::db_path(root, &day, DbKind::Trades, "ofmr@btcusdt");
        let instance_portfolio = partition::db_path(root, &day, DbKind::Portfolio, "ofmr@btcusdt");
        assert!(instance_trades.is_dir());
        assert!(instance_portfolio.is_dir());
        assert!(!root.join("trades").join("sess_1").exists());
        drop(db);

        let stored = UetsDb::open(&instance_trades).unwrap();
        let records = stored
            .query_trades(&QueryFilter::new().strategy("ofmr").asset("btcusdt"))
            .unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].entry_price, Some(100.0));
        assert_eq!(records[0].fill_qty, 2.0);
        assert_eq!(records[0].fees, 0.2);
        assert_eq!(records[0].order_events.len(), 1);
        let metadata = records[0].decision_metadata_json().unwrap();
        assert_eq!(metadata["cumulative_pnl_day"].as_f64(), Some(-0.2));
        stored.shutdown().unwrap();
    }

    #[test]
    fn read_all_combines_trade_and_portfolio_history_across_days() {
        use chrono::{DateTime, Utc};
        use uets_db::{PortfolioRecord, SchemaVersion, StrategyInstance, TradeIntent, TradeRecord};

        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        let today_start_ms = partition::unix_now().div_euclid(86_400) * 86_400 * 1_000;
        let timestamps = [
            DateTime::<Utc>::from_timestamp_millis(today_start_ms - 1_000).unwrap(),
            DateTime::<Utc>::from_timestamp_millis(today_start_ms + 1_000).unwrap(),
        ];
        let session_id = "multi_day_session";
        let instance = StrategyInstance::new("ofmr", "btcusdt");

        for timestamp in timestamps {
            let day = partition::utc_day(timestamp.timestamp());
            let trade_path = partition::db_path(root, &day, DbKind::Trades, "ofmr@btcusdt");
            let trade_db = UetsDb::open(&trade_path).unwrap();
            let record = TradeRecord {
                schema: SchemaVersion::default(),
                session_id: session_id.to_string(),
                instance: instance.clone(),
                symbol: "BTCUSDT".to_string(),
                event_time: timestamp,
                feature_inputs: "{}".to_string(),
                decision: TradeIntent::Long,
                decision_metadata: serde_json::json!({
                    "decision": "EnterLong",
                    "position_after": "Long",
                    "equity": 10_000.0,
                    "cash": 10_000.0,
                })
                .to_string(),
                intent: TradeIntent::Long,
                order_events: Vec::new(),
                entry_price: Some(100.0),
                exit_price: None,
                tp_price: None,
                sl_price: None,
                vertical_time: None,
                fill_qty: 1.0,
                fees: 0.0,
                realized_pnl: 0.0,
                model_version: "ofmr".to_string(),
                config_id: "ofmr".to_string(),
            };
            trade_db.write_trade(&record).unwrap();
            trade_db.shutdown().unwrap();

            let portfolio_path =
                partition::db_path(root, &day, DbKind::Portfolio, "ofmr@btcusdt");
            let portfolio_db = UetsDb::open(&portfolio_path).unwrap();
            portfolio_db
                .write_portfolio(&PortfolioRecord {
                    schema: SchemaVersion::default(),
                    session_id: session_id.to_string(),
                    instance: instance.clone(),
                    asset_id: "btcusdt".to_string(),
                    timestamp,
                    allocated_capital: 10_000.0,
                    cash: 10_000.0,
                    equity: 10_000.0,
                    realized_pnl: 0.0,
                    unrealized_pnl: 0.0,
                    cumulative_return: 0.0,
                    sortino: 0.0,
                    drawdown: 0.0,
                    max_drawdown: 0.0,
                    gross_exposure: 0.0,
                    net_exposure: 0.0,
                    margin_used: 0.0,
                    available_margin: 10_000.0,
                    effective_leverage: 0.0,
                    fees_paid: 0.0,
                    trade_count: 0,
                    win_count: 0,
                    loss_count: 0,
                    win_rate: 0.0,
                })
                .unwrap();
            portfolio_db.shutdown().unwrap();
        }

        let db = LiveDb::open(root, session_id, "ofmr", "btcusdt");
        let (trades, portfolios) = db.read_all().unwrap();
        assert_eq!(trades.len(), 2);
        assert_eq!(portfolios.len(), 2);
        assert!(trades[0].seq < trades[1].seq);
        assert!(portfolios[0].seq < portfolios[1].seq);
    }
}
