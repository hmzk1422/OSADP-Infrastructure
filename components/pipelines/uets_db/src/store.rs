//! Database store — wraps the embedded key-value store with session-aware
//! keys, indexes, batched writes, and async persistence.

use crate::schema::{
    IntegrityReport, PortfolioRecord, QueryFilter, SessionMeta, SessionSummary, TelemetryRecord,
    TradeRecord,
};
use chrono::Utc;
use rocksdb::{DB, Direction, IteratorMode, WriteBatch, checkpoint::Checkpoint};
use std::path::Path;
use std::sync::Arc;
use thiserror::Error;

use crate::partition::PartitionStore;
use crate::schema::SchemaVersion;

#[derive(serde::Deserialize, serde::Serialize)]
struct LegacyTelemetryRecord {
    schema: SchemaVersion,
    session_id: String,
    timestamp_ms: u64,
    connection_count: usize,
    total_ram_mb: f64,
    total_cpu_percent: f64,
    latency_mean_ms: Option<f64>,
    latency_sum_ms: f64,
    latency_observations: u64,
    connections: Vec<LegacyConnectionTelemetry>,
}

#[derive(serde::Deserialize, serde::Serialize)]
struct LegacyConnectionTelemetry {
    strategy_id: String,
    asset_id: String,
    ram_mb: Option<f64>,
    cpu_percent: Option<f64>,
    latency_mean_ms: Option<f64>,
    latency_sum_ms: f64,
    latency_observations: u64,
    latency_p95_ms: Option<f64>,
    latency_p99_ms: Option<f64>,
}

impl From<LegacyTelemetryRecord> for TelemetryRecord {
    fn from(record: LegacyTelemetryRecord) -> Self {
        Self {
            schema: record.schema,
            session_id: record.session_id,
            timestamp_ms: record.timestamp_ms,
            connection_count: record.connection_count,
            total_ram_mb: record.total_ram_mb,
            total_cpu_percent: record.total_cpu_percent,
            latency_mean_ms: record.latency_mean_ms,
            latency_sum_ms: record.latency_sum_ms,
            latency_observations: record.latency_observations,
            connections: record
                .connections
                .into_iter()
                .map(|connection| crate::schema::ConnectionTelemetry {
                    strategy_id: connection.strategy_id,
                    asset_id: connection.asset_id,
                    ram_mb: connection.ram_mb,
                    cpu_percent: connection.cpu_percent,
                    latency_mean_ms: connection.latency_mean_ms,
                    latency_sum_ms: connection.latency_sum_ms,
                    latency_observations: connection.latency_observations,
                    latency_p95_ms: connection.latency_p95_ms,
                    latency_p99_ms: connection.latency_p99_ms,
                    public_ping_rtt_ms: None,
                    public_ping_rtt_mean_ms: None,
                    public_ping_rtt_p95_ms: None,
                    public_ping_rtt_samples: 0,
                    order_ack_rtt_ms: None,
                    order_ack_rtt_mean_ms: None,
                    order_ack_rtt_p95_ms: None,
                    order_ack_rtt_samples: 0,
                })
                .collect(),
        }
    }
}

/// Database errors.
#[derive(Debug, Error)]
pub enum DbError {
    #[error("RocksDB error: {0}")]
    RocksDb(#[from] rocksdb::Error),
    #[error("serialization error: {0}")]
    Serialization(String),
    #[error("record not found: {key}")]
    NotFound { key: String },
    #[error("corrupt record: {key}")]
    Corrupt { key: String },
    #[error("incompatible schema version: found {found}, supported {supported}")]
    IncompatibleSchema { found: String, supported: String },
    #[error("session already exists: {id}")]
    SessionExists { id: String },
    #[error("session not found: {id}")]
    SessionNotFound { id: String },
    /// Test-only injected failure (never produced outside tests).
    #[cfg(test)]
    #[error("injected write failure")]
    Injected,
}

fn decode_telemetry_record(value: &[u8]) -> Result<TelemetryRecord, DbError> {
    match bincode::deserialize::<TelemetryRecord>(value) {
        Ok(record) => Ok(record),
        Err(current_error) => {
            let legacy: LegacyTelemetryRecord = bincode::deserialize(value)
                .map_err(|_| DbError::Serialization(current_error.to_string()))?;
            Ok(legacy.into())
        }
    }
}

/// The database store. Wraps a single RocksDB instance with logical namespaces.
pub struct UetsDb {
    db: Arc<DB>,
    trades: DbTree,
    portfolio: DbTree,
    metadata: DbTree,
    telemetry: DbTree,
    /// Test-only: simulate storage failures for failure-handling tests.
    #[cfg(test)]
    fail_writes: std::sync::atomic::AtomicBool,
}

#[derive(Clone)]
struct DbTree {
    db: Arc<DB>,
    namespace: &'static str,
}

impl DbTree {
    fn key(&self, key: impl AsRef<[u8]>) -> Vec<u8> {
        let mut result = self.namespace.as_bytes().to_vec();
        result.push(b'/');
        result.extend_from_slice(key.as_ref());
        result
    }

    fn get(&self, key: impl AsRef<[u8]>) -> Result<Option<Vec<u8>>, rocksdb::Error> {
        self.db.get(self.key(key))
    }

    fn insert(&self, key: impl AsRef<[u8]>, value: impl AsRef<[u8]>) -> Result<(), rocksdb::Error> {
        self.db.put(self.key(key), value)
    }

    fn apply_batch(&self, batch: DbBatch) -> Result<(), rocksdb::Error> {
        let mut writes = WriteBatch::default();
        for (key, value) in batch.0 {
            writes.put(self.key(key), value);
        }
        self.db.write(writes)
    }

    fn iter(&self) -> impl Iterator<Item = Result<(Vec<u8>, Vec<u8>), rocksdb::Error>> + '_ {
        self.range(Vec::<u8>::new()..)
    }

    fn range<K: AsRef<[u8]>>(
        &self,
        start: std::ops::RangeFrom<K>,
    ) -> impl Iterator<Item = Result<(Vec<u8>, Vec<u8>), rocksdb::Error>> + '_ {
        let start = self.key(start.start);
        let prefix = format!("{}/", self.namespace).into_bytes();
        let prefix_len = prefix.len();
        let range_prefix = prefix.clone();
        self.db
            .iterator(IteratorMode::From(&start, Direction::Forward))
            .take_while(move |entry| match entry {
                Ok((key, _)) => key.starts_with(&range_prefix),
                Err(_) => true,
            })
            .map(move |entry| {
                entry.map(|(key, value)| (key[prefix_len..].to_vec(), value.to_vec()))
            })
    }
}

#[derive(Default)]
struct DbBatch(Vec<(Vec<u8>, Vec<u8>)>);

impl DbBatch {
    fn insert(&mut self, key: impl AsRef<[u8]>, value: impl AsRef<[u8]>) {
        self.0
            .push((key.as_ref().to_vec(), value.as_ref().to_vec()));
    }
}

impl UetsDb {
    /// Open or create the database at `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, DbError> {
        let db = Arc::new(DB::open_default(path)?);
        let trades = DbTree {
            db: db.clone(),
            namespace: "trades",
        };
        let portfolio = DbTree {
            db: db.clone(),
            namespace: "portfolio",
        };
        let metadata = DbTree {
            db: db.clone(),
            namespace: "metadata",
        };
        let telemetry = DbTree {
            db: db.clone(),
            namespace: "telemetry",
        };

        // Write schema version if not present; validate it if present.
        if let Some(raw) = metadata.get(b"schema_version")? {
            let stored: SchemaVersion = bincode::deserialize(raw.as_ref())
                .map_err(|e| DbError::Serialization(e.to_string()))?;
            let current = SchemaVersion::default();
            if stored.major != current.major {
                return Err(DbError::IncompatibleSchema {
                    found: format!("{}.{}", stored.major, stored.minor),
                    supported: format!("{}.{}", current.major, current.minor),
                });
            }
        } else {
            let version = SchemaVersion::default();
            let encoded =
                bincode::serialize(&version).map_err(|e| DbError::Serialization(e.to_string()))?;
            metadata.insert(b"schema_version", encoded)?;
        }

        Ok(Self {
            db,
            trades,
            portfolio,
            metadata,
            telemetry,
            #[cfg(test)]
            fail_writes: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// Flush all writes to disk.
    pub fn flush(&self) -> Result<(), DbError> {
        self.db.flush()?;
        Ok(())
    }

    /// Create a consistent RocksDB checkpoint using this open database handle.
    ///
    /// This must be called by the process that owns the database lock. A
    /// second process cannot safely open the same live RocksDB to make a copy.
    pub fn create_checkpoint(&self, destination: impl AsRef<Path>) -> Result<(), DbError> {
        self.db.flush()?;
        let checkpoint = Checkpoint::new(self.db.as_ref())?;
        checkpoint.create_checkpoint(destination)?;
        Ok(())
    }

    /// Persist opaque application recovery state in the database metadata tree.
    pub fn write_runtime_state(&self, key: &str, value: &[u8]) -> Result<(), DbError> {
        self.ensure_writable()?;
        if key.is_empty() || key.contains(['\n', '\r']) {
            return Err(DbError::Corrupt {
                key: "runtime state key must be non-empty and single-line".into(),
            });
        }
        self.metadata
            .insert(format!("runtime_state|{key}"), value)?;
        Ok(())
    }

    /// Load opaque application recovery state from the database metadata tree.
    pub fn read_runtime_state(&self, key: &str) -> Result<Option<Vec<u8>>, DbError> {
        if key.is_empty() || key.contains(['\n', '\r']) {
            return Err(DbError::Corrupt {
                key: "runtime state key must be non-empty and single-line".into(),
            });
        }
        Ok(self.metadata.get(format!("runtime_state|{key}"))?)
    }

    /// Return whether indexed trade or portfolio records exist for a filter.
    /// This avoids loading an entire session just to detect legacy state.
    pub fn has_session_records(&self, filter: &QueryFilter) -> Result<bool, DbError> {
        Ok(
            self.has_indexed_record(&self.trades, Self::trade_index_prefix(filter))?
                || self
                    .has_indexed_record(&self.portfolio, Self::portfolio_index_prefix(filter))?,
        )
    }

    fn has_indexed_record(&self, tree: &DbTree, prefix: Option<String>) -> Result<bool, DbError> {
        let Some(prefix) = prefix else {
            return Ok(tree.iter().next().transpose()?.is_some());
        };
        let prefix = prefix.into_bytes();
        match tree.range(prefix.clone()..).next() {
            Some(Ok((key, _))) => Ok(key.starts_with(&prefix)),
            Some(Err(error)) => Err(error.into()),
            None => Ok(false),
        }
    }

    // ------- Daily partition carry-forward -------

    /// Metadata entries whose key starts with `prefix` (namespace stripped).
    fn metadata_entries(&self, prefix: &[u8]) -> Result<Vec<(Vec<u8>, Vec<u8>)>, DbError> {
        let mut entries = Vec::new();
        for result in self.metadata.range(prefix.to_vec()..) {
            let (key, value) = result?;
            if !key.starts_with(prefix) {
                break;
            }
            entries.push((key, value));
        }
        Ok(entries)
    }

    /// Newest primary record (by key order) of a tree whose primary keys start
    /// with `primary_prefix` (`trades|` / `portfolio|`). Index keys (`ix|`) are
    /// skipped because they sort before primary keys in the same tree.
    fn newest_primary_record(
        &self,
        tree: &DbTree,
        primary_prefix: &str,
    ) -> Result<Option<(Vec<u8>, Vec<u8>)>, DbError> {
        let lower = format!("{}/{}", tree.namespace, primary_prefix).into_bytes();
        let mut upper = lower.clone();
        if let Some(last) = upper.last_mut() {
            *last += 1;
        }
        let mut iter = self
            .db
            .iterator(IteratorMode::From(&upper, Direction::Reverse));
        match iter.next() {
            Some(Ok((key, value))) if key.starts_with(&lower) => Ok(Some((
                key[tree.namespace.len() + 1..].to_vec(),
                value.to_vec(),
            ))),
            Some(Err(error)) => Err(error.into()),
            _ => Ok(None),
        }
    }

    /// Copy the state a restarted worker needs into the new day's portfolio
    /// database. Trade records remain in the day on which they were executed.
    ///
    /// Called by the single writer thread at the daily swap, after the last write
    /// to `previous`, so the new day is self-contained and the previous day can be
    /// archived and deleted without breaking account recovery.
    pub fn carry_state_forward_from(&self, previous: &UetsDb) -> Result<(), DbError> {
        let mut metadata = DbBatch::default();
        for prefix in [&b"runtime_state|"[..], &b"session|"[..]] {
            for (key, value) in previous.metadata_entries(prefix)? {
                metadata.insert(key, value);
            }
        }
        if !metadata.0.is_empty() {
            self.metadata.apply_batch(metadata)?;
        }

        if let Some((key, value)) =
            previous.newest_primary_record(&previous.portfolio, "portfolio|")?
        {
            let record: PortfolioRecord = bincode::deserialize(value.as_slice())
                .map_err(|e| DbError::Serialization(e.to_string()))?;
            let mut batch = DbBatch::default();
            batch.insert(Self::portfolio_index_key(&record), key.clone());
            batch.insert(key, value);
            self.portfolio.apply_batch(batch)?;
        }
        Ok(())
    }

    /// Shut down the database cleanly.
    pub fn shutdown(self) -> Result<(), DbError> {
        // Flush before dropping the database handle.
        self.db.flush()?;
        Ok(())
    }

    // ------- Trades -------

    /// Insert a trade record (record + index atomically, same tree).
    pub fn write_trade(&self, record: &TradeRecord) -> Result<(), DbError> {
        self.ensure_writable()?;
        let key = Self::trade_key(record);
        let encoded =
            bincode::serialize(record).map_err(|e| DbError::Serialization(e.to_string()))?;
        let ikey = Self::trade_index_key(record);

        let mut batch = DbBatch::default();
        batch.insert(key.clone(), encoded);
        batch.insert(ikey, key);
        self.trades.apply_batch(batch)?;
        Ok(())
    }

    /// Query trade records matching the filter.
    ///
    /// Uses the session/instance index prefix when a session is specified;
    /// falls back to a full scan otherwise.
    pub fn query_trades(&self, filter: &QueryFilter) -> Result<Vec<TradeRecord>, DbError> {
        let mut results = Vec::new();

        if let Some(prefix) = Self::trade_index_prefix(filter) {
            let prefix_bytes = prefix.into_bytes();
            for result in self.trades.range(prefix_bytes.clone()..) {
                let (key, value) = result?;
                if !key.starts_with(&prefix_bytes) {
                    break;
                }
                // Index value holds the primary record key.
                if let Some(raw) = self.trades.get(&value)? {
                    let record: TradeRecord = bincode::deserialize(raw.as_ref())
                        .map_err(|e| DbError::Serialization(e.to_string()))?;
                    if Self::matches_trade_filter(&record, filter) {
                        results.push(record);
                    }
                }
            }
        } else {
            for result in self.trades.iter() {
                let (key, value) = result?;
                if Self::is_index_key(&key) {
                    continue;
                }
                let record: TradeRecord = bincode::deserialize(value.as_ref())
                    .map_err(|e| DbError::Serialization(e.to_string()))?;
                if Self::matches_trade_filter(&record, filter) {
                    results.push(record);
                }
            }
        }

        Ok(results)
    }

    // ------- Portfolio -------

    /// Insert a portfolio record (record + index atomically, same tree).
    pub fn write_portfolio(&self, record: &PortfolioRecord) -> Result<(), DbError> {
        self.ensure_writable()?;
        let key = Self::portfolio_key(record);
        let encoded =
            bincode::serialize(record).map_err(|e| DbError::Serialization(e.to_string()))?;
        let ikey = Self::portfolio_index_key(record);

        let mut batch = DbBatch::default();
        batch.insert(key.clone(), encoded);
        batch.insert(ikey, key);
        self.portfolio.apply_batch(batch)?;
        Ok(())
    }

    /// Query portfolio records matching the filter (indexed when possible).
    pub fn query_portfolio(&self, filter: &QueryFilter) -> Result<Vec<PortfolioRecord>, DbError> {
        let mut results = Vec::new();

        if let Some(prefix) = Self::portfolio_index_prefix(filter) {
            let prefix_bytes = prefix.into_bytes();
            for result in self.portfolio.range(prefix_bytes.clone()..) {
                let (key, value) = result?;
                if !key.starts_with(&prefix_bytes) {
                    break;
                }
                if let Some(raw) = self.portfolio.get(&value)? {
                    let record: PortfolioRecord = bincode::deserialize(raw.as_ref())
                        .map_err(|e| DbError::Serialization(e.to_string()))?;
                    if Self::matches_portfolio_filter(&record, filter) {
                        results.push(record);
                    }
                }
            }
        } else {
            for result in self.portfolio.iter() {
                let (key, value) = result?;
                if Self::is_index_key(&key) {
                    continue;
                }
                let record: PortfolioRecord = bincode::deserialize(value.as_ref())
                    .map_err(|e| DbError::Serialization(e.to_string()))?;
                if Self::matches_portfolio_filter(&record, filter) {
                    results.push(record);
                }
            }
        }

        Ok(results)
    }

    /// Store one session-wide telemetry snapshot, keyed by its sample time.
    pub fn write_telemetry(&self, record: &TelemetryRecord) -> Result<(), DbError> {
        self.ensure_writable()?;
        let encoded =
            bincode::serialize(record).map_err(|e| DbError::Serialization(e.to_string()))?;
        self.telemetry.insert(
            format!("{}|{:020}", record.session_id, record.timestamp_ms),
            encoded,
        )?;
        Ok(())
    }

    /// Read telemetry snapshots for a session in timestamp order.
    pub fn query_telemetry(&self, session_id: &str) -> Result<Vec<TelemetryRecord>, DbError> {
        let prefix = format!("{}|", session_id);
        let mut records = Vec::new();
        for result in self.telemetry.range(prefix.as_bytes()..) {
            let (key, value) = result?;
            if !key.starts_with(prefix.as_bytes()) {
                break;
            }
            records.push(decode_telemetry_record(value.as_ref())?);
        }
        Ok(records)
    }

    /// Read all telemetry snapshots, regardless of session.
    pub fn query_all_telemetry(&self) -> Result<Vec<TelemetryRecord>, DbError> {
        let mut records = Vec::new();
        for result in self.telemetry.iter() {
            let (_, value) = result?;
            records.push(decode_telemetry_record(value.as_ref())?);
        }
        Ok(records)
    }

    // ------- Batched writes -------

    /// Atomically write multiple trade and portfolio records in one batch.
    ///
    /// Records and their index entries are applied atomically per domain
    /// (trades and portfolio are separate logical trees).
    pub fn write_batch(
        &self,
        trades: &[TradeRecord],
        portfolios: &[PortfolioRecord],
    ) -> Result<(), DbError> {
        self.ensure_writable()?;
        if trades.is_empty() && portfolios.is_empty() {
            return Ok(());
        }

        if !trades.is_empty() {
            let mut batch = DbBatch::default();
            for record in trades {
                let key = Self::trade_key(record);
                let encoded = bincode::serialize(record)
                    .map_err(|e| DbError::Serialization(e.to_string()))?;
                let ikey = Self::trade_index_key(record);
                batch.insert(key.clone(), encoded);
                batch.insert(ikey, key);
            }
            self.trades.apply_batch(batch)?;
        }

        if !portfolios.is_empty() {
            let mut batch = DbBatch::default();
            for record in portfolios {
                let key = Self::portfolio_key(record);
                let encoded = bincode::serialize(record)
                    .map_err(|e| DbError::Serialization(e.to_string()))?;
                let ikey = Self::portfolio_index_key(record);
                batch.insert(key.clone(), encoded);
                batch.insert(ikey, key);
            }
            self.portfolio.apply_batch(batch)?;
        }

        Ok(())
    }

    /// Replace all trade records atomically while preserving their indexes.
    pub fn replace_trades(&self, trades: &[TradeRecord]) -> Result<(), DbError> {
        self.ensure_writable()?;
        let mut batch = WriteBatch::default();
        for result in self.trades.iter() {
            let (key, _) = result?;
            batch.delete(self.trades.key(key));
        }
        for record in trades {
            let key = Self::trade_key(record);
            let encoded =
                bincode::serialize(record).map_err(|e| DbError::Serialization(e.to_string()))?;
            let index_key = Self::trade_index_key(record);
            batch.put(self.trades.key(key.clone()), encoded);
            batch.put(self.trades.key(index_key), self.trades.key(key));
        }
        self.db.write(batch)?;
        Ok(())
    }

    // ------- Sessions -------

    fn session_key(id: &str) -> Vec<u8> {
        format!("session|{}", id).into_bytes()
    }

    fn summary_key(id: &str) -> Vec<u8> {
        format!("summary|{}", id).into_bytes()
    }

    /// Create a new session. Fails if the id already exists.
    pub fn create_session(&self, id: impl Into<String>) -> Result<SessionMeta, DbError> {
        let id = id.into();
        let key = Self::session_key(&id);
        if self.metadata.get(&key)?.is_some() {
            return Err(DbError::SessionExists { id });
        }
        let meta = SessionMeta {
            id,
            started_at: Utc::now(),
            ended_at: None,
            active: true,
        };
        let encoded =
            bincode::serialize(&meta).map_err(|e| DbError::Serialization(e.to_string()))?;
        self.metadata.insert(key, encoded)?;
        Ok(meta)
    }

    /// Look up one session by id.
    pub fn get_session(&self, id: &str) -> Result<Option<SessionMeta>, DbError> {
        match self.metadata.get(Self::session_key(id))? {
            Some(raw) => {
                let meta: SessionMeta = bincode::deserialize(raw.as_ref())
                    .map_err(|e| DbError::Serialization(e.to_string()))?;
                Ok(Some(meta))
            }
            None => Ok(None),
        }
    }

    /// All sessions, ordered by id.
    pub fn list_sessions(&self) -> Result<Vec<SessionMeta>, DbError> {
        let prefix = b"session|";
        let mut sessions = Vec::new();
        for result in self.metadata.range(prefix.as_slice()..) {
            let (key, value) = result?;
            if !key.starts_with(prefix) {
                break;
            }
            let meta: SessionMeta = bincode::deserialize(value.as_ref())
                .map_err(|e| DbError::Serialization(e.to_string()))?;
            sessions.push(meta);
        }
        Ok(sessions)
    }

    /// Finalize a session: mark it inactive and persist the session summary.
    /// Metadata + summary are written atomically (metadata tree batch).
    pub fn finalize_session(&self, summary: &SessionSummary) -> Result<SessionMeta, DbError> {
        self.ensure_writable()?;
        let id = &summary.session_id;
        let raw = self
            .metadata
            .get(Self::session_key(id))?
            .ok_or_else(|| DbError::SessionNotFound { id: id.clone() })?;
        let mut meta: SessionMeta = bincode::deserialize(raw.as_ref())
            .map_err(|e| DbError::Serialization(e.to_string()))?;
        meta.active = false;
        meta.ended_at = Some(summary.finalized_at);

        let mut batch = DbBatch::default();
        let meta_encoded =
            bincode::serialize(&meta).map_err(|e| DbError::Serialization(e.to_string()))?;
        let sum_encoded =
            bincode::serialize(summary).map_err(|e| DbError::Serialization(e.to_string()))?;
        batch.insert(Self::session_key(id), meta_encoded);
        batch.insert(Self::summary_key(id), sum_encoded);
        self.metadata.apply_batch(batch)?;
        Ok(meta)
    }

    /// The final summary of a session, if it was finalized.
    pub fn session_summary(&self, id: &str) -> Result<Option<SessionSummary>, DbError> {
        match self.metadata.get(Self::summary_key(id))? {
            Some(raw) => {
                let summary: SessionSummary = bincode::deserialize(raw.as_ref())
                    .map_err(|e| DbError::Serialization(e.to_string()))?;
                Ok(Some(summary))
            }
            None => Ok(None),
        }
    }

    // ------- Integrity -------

    /// Scan all records for decodability. Corruption is reported explicitly,
    /// never hidden: `IntegrityReport.corrupt_keys` lists every bad key.
    pub fn integrity_check(&self) -> Result<IntegrityReport, DbError> {
        let mut report = IntegrityReport::default();

        for result in self.trades.iter() {
            let (key, value) = result?;
            if Self::is_index_key(&key) {
                continue;
            }
            match bincode::deserialize::<TradeRecord>(value.as_ref()) {
                Ok(_) => report.trade_records += 1,
                Err(_) => report
                    .corrupt_keys
                    .push(format!("trades:{}", String::from_utf8_lossy(&key))),
            }
        }

        for result in self.portfolio.iter() {
            let (key, value) = result?;
            if Self::is_index_key(&key) {
                continue;
            }
            match bincode::deserialize::<PortfolioRecord>(value.as_ref()) {
                Ok(_) => report.portfolio_records += 1,
                Err(_) => report
                    .corrupt_keys
                    .push(format!("portfolio:{}", String::from_utf8_lossy(&key))),
            }
        }

        report.active_sessions = self.list_sessions()?.iter().filter(|s| s.active).count();
        Ok(report)
    }

    // ------- Private helpers -------

    /// Test-only: toggle injected storage failures (all record writes fail).
    #[cfg(test)]
    pub fn inject_write_failure(&self, on: bool) {
        self.fail_writes
            .store(on, std::sync::atomic::Ordering::Relaxed);
    }

    fn ensure_writable(&self) -> Result<(), DbError> {
        #[cfg(test)]
        if self.fail_writes.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(DbError::Injected);
        }
        #[cfg(not(test))]
        {
            Ok(())
        }
        #[cfg(test)]
        {
            Ok(())
        }
    }

    fn trade_key(record: &TradeRecord) -> Vec<u8> {
        let ts = record.event_time.timestamp_nanos_opt().unwrap_or(0);
        format!(
            "trades|{}|{}|{}|{:020}",
            record.session_id,
            record.instance.composite(),
            record.symbol,
            ts
        )
        .into_bytes()
    }

    fn portfolio_key(record: &PortfolioRecord) -> Vec<u8> {
        let ts = record.timestamp.timestamp_nanos_opt().unwrap_or(0);
        format!(
            "portfolio|{}|{}|{}|{:020}",
            record.session_id,
            record.instance.composite(),
            record.asset_id,
            ts
        )
        .into_bytes()
    }

    /// In-tree index key for a trade record: `ix|{session}|{composite}|{ts}`.
    /// Value = primary record key. Lives in the same tree so record + index
    /// writes are atomic.
    fn trade_index_key(record: &TradeRecord) -> Vec<u8> {
        let ts = record.event_time.timestamp_nanos_opt().unwrap_or(0);
        format!(
            "ix|{}|{}|{:020}",
            record.session_id,
            record.instance.composite(),
            ts
        )
        .into_bytes()
    }

    fn portfolio_index_key(record: &PortfolioRecord) -> Vec<u8> {
        let ts = record.timestamp.timestamp_nanos_opt().unwrap_or(0);
        format!(
            "ix|{}|{}|{:020}",
            record.session_id,
            record.instance.composite(),
            ts
        )
        .into_bytes()
    }

    fn is_index_key(key: &[u8]) -> bool {
        key.starts_with(b"ix|")
    }

    /// Index prefix for narrowing trade candidates from a filter.
    fn trade_index_prefix(filter: &QueryFilter) -> Option<String> {
        match (
            filter.session_id.as_ref(),
            filter.strategy_id.as_ref(),
            filter.asset_id.as_ref(),
        ) {
            (Some(s), Some(st), Some(a)) => Some(format!("ix|{}|{}@{}|", s, st, a)),
            (Some(s), Some(st), None) => Some(format!("ix|{}|{}@", s, st)),
            (Some(s), None, _) => Some(format!("ix|{}|", s)),
            _ => None,
        }
    }

    fn portfolio_index_prefix(filter: &QueryFilter) -> Option<String> {
        Self::trade_index_prefix(filter)
    }

    fn matches_trade_filter(record: &TradeRecord, filter: &QueryFilter) -> bool {
        if let Some(ref sid) = filter.session_id
            && record.session_id != *sid
        {
            return false;
        }
        if let Some(ref strat) = filter.strategy_id
            && record.instance.strategy_id != *strat
        {
            return false;
        }
        if let Some(ref asset) = filter.asset_id
            && record.instance.asset_id != *asset
            && record.symbol != *asset
        {
            return false;
        }
        if let Some(start) = filter.start_time
            && record.event_time < start
        {
            return false;
        }
        if let Some(end) = filter.end_time
            && record.event_time > end
        {
            return false;
        }
        true
    }

    fn matches_portfolio_filter(record: &PortfolioRecord, filter: &QueryFilter) -> bool {
        if let Some(ref sid) = filter.session_id
            && record.session_id != *sid
        {
            return false;
        }
        if let Some(ref strat) = filter.strategy_id
            && record.instance.strategy_id != *strat
        {
            return false;
        }
        if let Some(ref asset) = filter.asset_id
            && record.asset_id != *asset
        {
            return false;
        }
        if let Some(start) = filter.start_time
            && record.timestamp < start
        {
            return false;
        }
        if let Some(end) = filter.end_time
            && record.timestamp > end
        {
            return false;
        }
        true
    }
}

impl PartitionStore for UetsDb {
    type Error = DbError;

    fn open_at(path: &Path) -> Result<Self, DbError> {
        UetsDb::open(path)
    }

    fn carry_forward_from(&self, previous: &Self) -> Result<(), DbError> {
        self.carry_state_forward_from(previous)
    }

    fn flush_all(&self) -> Result<(), DbError> {
        self.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::TradeIntent;
    use crate::schema::{PortfolioRecord, SchemaVersion, SessionSummary, StrategyInstance};
    use chrono::{TimeZone, Utc};
    use std::env;
    use std::fs;

    fn temp_db_path() -> std::path::PathBuf {
        // Unique per call so parallel tests never share (or delete) each other's DB.
        env::temp_dir().join(format!(
            "uets_db_test_{}_{:x}",
            std::process::id(),
            uuid::Uuid::new_v4().as_u128()
        ))
    }

    fn sample_trade() -> TradeRecord {
        TradeRecord {
            schema: SchemaVersion::default(),
            session_id: "session_1".to_string(),
            instance: StrategyInstance::new("ofmr", "btcusdt"),
            symbol: "BTCUSDT".to_string(),
            event_time: Utc.with_ymd_and_hms(2026, 1, 1, 0, 0, 0).unwrap(),
            feature_inputs: serde_json::json!({"price": 100.0}).to_string(),
            decision: TradeIntent::Long,
            decision_metadata: serde_json::json!({}).to_string(),
            intent: TradeIntent::Long,
            order_events: Vec::new(),
            entry_price: Some(100.0),
            exit_price: None,
            tp_price: Some(100.5),
            sl_price: Some(99.5),
            vertical_time: Some(Utc.with_ymd_and_hms(2026, 1, 1, 0, 5, 0).unwrap()),
            fill_qty: 1.0,
            fees: 0.1,
            realized_pnl: 0.0,
            model_version: "v1.0".to_string(),
            config_id: "config_1".to_string(),
        }
    }

    fn sample_portfolio_at(ts: chrono::DateTime<Utc>) -> PortfolioRecord {
        PortfolioRecord {
            schema: SchemaVersion::default(),
            session_id: "session_1".to_string(),
            instance: StrategyInstance::new("ofmr", "btcusdt"),
            asset_id: "btcusdt".to_string(),
            timestamp: ts,
            allocated_capital: 10_000.0,
            cash: 9_000.0,
            equity: 10_500.0,
            realized_pnl: 0.0,
            unrealized_pnl: 500.0,
            cumulative_return: 0.05,
            sortino: 1.5,
            drawdown: 0.02,
            max_drawdown: 0.02,
            gross_exposure: 1_500.0,
            net_exposure: 1_500.0,
            margin_used: 0.0,
            available_margin: 9_000.0,
            effective_leverage: 0.15,
            fees_paid: 0.0,
            trade_count: 1,
            win_count: 0,
            loss_count: 0,
            win_rate: 0.0,
        }
    }

    #[test]
    fn carry_forward_copies_recovery_state_and_latest_portfolio_but_not_trades() {
        let (old_path, new_path) = (temp_db_path(), temp_db_path());
        let old = UetsDb::open(&old_path).unwrap();
        let new = UetsDb::open(&new_path).unwrap();

        old.create_session("session_1").unwrap();
        old.write_runtime_state("ofmr", b"open long 1.5").unwrap();
        let trade = sample_trade();
        old.write_trade(&trade).unwrap();
        let newest_ts = Utc.with_ymd_and_hms(2026, 1, 1, 0, 0, 0).unwrap();
        old.write_portfolio(&sample_portfolio_at(
            newest_ts - chrono::Duration::seconds(5),
        ))
        .unwrap();
        old.write_portfolio(&sample_portfolio_at(newest_ts))
            .unwrap();

        new.carry_state_forward_from(&old).unwrap();

        assert_eq!(
            new.read_runtime_state("ofmr").unwrap().as_deref(),
            Some(&b"open long 1.5"[..])
        );
        assert!(new.get_session("session_1").unwrap().is_some());
        let filter = QueryFilter::new().session("session_1");
        assert!(new.query_trades(&filter).unwrap().is_empty());
        let portfolios = new.query_portfolio(&filter).unwrap();
        assert_eq!(
            portfolios.len(),
            1,
            "only the newest portfolio record is carried"
        );
        assert_eq!(portfolios[0].timestamp, newest_ts);
        // The previous day is left untouched.
        assert_eq!(old.query_trades(&filter).unwrap().len(), 1);

        // An empty previous day carries nothing and does not fail.
        let empty_path = temp_db_path();
        let empty = UetsDb::open(&empty_path).unwrap();
        new.carry_state_forward_from(&empty).unwrap();

        let _ = old.shutdown();
        let _ = new.shutdown();
        let _ = empty.shutdown();
        let _ = fs::remove_dir_all(&old_path);
        let _ = fs::remove_dir_all(&new_path);
        let _ = fs::remove_dir_all(&empty_path);
    }

    #[test]
    fn open_and_write_trade() {
        let path = temp_db_path();
        let db = UetsDb::open(&path).unwrap();
        let trade = sample_trade();
        db.write_trade(&trade).unwrap();
        db.flush().unwrap();

        let filter = QueryFilter::new().session("session_1");
        let results = db.query_trades(&filter).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].symbol, "BTCUSDT");
        assert_eq!(results[0].entry_price, Some(100.0));

        let _ = db.shutdown();
        let _ = fs::remove_dir_all(&path);
    }

    #[test]
    fn write_and_query_portfolio() {
        let path = temp_db_path();
        let db = UetsDb::open(&path).unwrap();
        let record = PortfolioRecord {
            schema: SchemaVersion::default(),
            session_id: "session_1".to_string(),
            instance: StrategyInstance::new("ofmr", "btcusdt"),
            asset_id: "btcusdt".to_string(),
            timestamp: Utc.with_ymd_and_hms(2026, 1, 1, 0, 0, 0).unwrap(),
            allocated_capital: 10_000.0,
            cash: 10_000.0,
            equity: 10_500.0,
            realized_pnl: 0.0,
            unrealized_pnl: 500.0,
            cumulative_return: 0.05,
            sortino: 1.5,
            drawdown: 0.02,
            max_drawdown: 0.02,
            gross_exposure: 0.0,
            net_exposure: 0.0,
            margin_used: 0.0,
            available_margin: 10_500.0,
            effective_leverage: 0.0,
            fees_paid: 0.0,
            trade_count: 0,
            win_count: 0,
            loss_count: 0,
            win_rate: 0.0,
        };
        db.write_portfolio(&record).unwrap();
        db.flush().unwrap();

        let filter = QueryFilter::new().session("session_1");
        let results = db.query_portfolio(&filter).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].equity, 10_500.0);

        let _ = db.shutdown();
        let _ = fs::remove_dir_all(&path);
    }

    #[test]
    fn batch_write() {
        let path = temp_db_path();
        let db = UetsDb::open(&path).unwrap();
        let trade = sample_trade();
        db.write_batch(&[trade], &[]).unwrap();
        db.flush().unwrap();

        let filter = QueryFilter::new().session("session_1");
        let results = db.query_trades(&filter).unwrap();
        assert_eq!(results.len(), 1);

        let _ = db.shutdown();
        let _ = fs::remove_dir_all(&path);
    }

    #[test]
    fn session_lifecycle_create_finalize_query() {
        let path = temp_db_path();
        let db = UetsDb::open(&path).unwrap();

        let meta = db.create_session("session_1").unwrap();
        assert!(meta.active);
        assert!(db.get_session("session_1").unwrap().is_some());

        // Duplicate id rejected — sessions are never overwritten silently.
        assert!(matches!(
            db.create_session("session_1"),
            Err(DbError::SessionExists { .. })
        ));

        let summary = SessionSummary {
            schema: SchemaVersion::default(),
            session_id: "session_1".to_string(),
            finalized_at: Utc::now(),
            trade_count: 3,
            portfolio_snapshots: 10,
            final_equity: 10_500.0,
            cumulative_return: 0.05,
            sortino: 1.2,
            max_drawdown: 0.02,
        };
        let finalized = db.finalize_session(&summary).unwrap();
        assert!(!finalized.active);
        assert!(finalized.ended_at.is_some());

        let stored = db.session_summary("session_1").unwrap().unwrap();
        assert_eq!(stored.trade_count, 3);
        assert!(!db.get_session("session_1").unwrap().unwrap().active);
        assert_eq!(db.list_sessions().unwrap().len(), 1);

        // Finalizing an unknown session is an explicit error, not a no-op.
        assert!(matches!(
            db.finalize_session(&SessionSummary {
                session_id: "missing".to_string(),
                ..summary
            }),
            Err(DbError::SessionNotFound { .. })
        ));

        let _ = db.shutdown();
        let _ = fs::remove_dir_all(&path);
    }

    #[test]
    fn combo_filters_return_correct_records() {
        let path = temp_db_path();
        let db = UetsDb::open(&path).unwrap();

        let base = Utc.with_ymd_and_hms(2026, 1, 1, 0, 0, 0).unwrap();
        let mut trades = Vec::new();
        for (sess, strat, asset, sym, minute) in [
            ("session_1", "ofmr", "btcusdt", "BTCUSDT", 0),
            ("session_1", "ofmr", "ethusdt", "ETHUSDT", 1),
            ("session_1", "moe", "btcusdt", "BTCUSDT", 2),
            ("session_2", "ofmr", "btcusdt", "BTCUSDT", 0),
        ] {
            let mut t = sample_trade();
            t.session_id = sess.to_string();
            t.instance = StrategyInstance::new(strat, asset);
            t.symbol = sym.to_string();
            t.event_time = base + chrono::Duration::minutes(minute);
            trades.push(t);
        }
        db.write_batch(&trades, &[]).unwrap();

        // Session only (indexed prefix scan).
        let r = db
            .query_trades(&QueryFilter::new().session("session_1"))
            .unwrap();
        assert_eq!(r.len(), 3);

        // Session + strategy.
        let r = db
            .query_trades(&QueryFilter::new().session("session_1").strategy("ofmr"))
            .unwrap();
        assert_eq!(r.len(), 2);

        // Session + strategy + asset.
        let r = db
            .query_trades(
                &QueryFilter::new()
                    .session("session_1")
                    .strategy("ofmr")
                    .asset("btcusdt"),
            )
            .unwrap();
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].symbol, "BTCUSDT");

        // Asset only (no session -> full scan path).
        let r = db
            .query_trades(&QueryFilter::new().asset("btcusdt"))
            .unwrap();
        assert_eq!(r.len(), 3);

        // Strategy only (crosses sessions).
        let r = db
            .query_trades(&QueryFilter::new().strategy("ofmr"))
            .unwrap();
        assert_eq!(r.len(), 3);

        // Time range within a session.
        let r = db
            .query_trades(&QueryFilter::new().session("session_1").time_range(
                base + chrono::Duration::minutes(1),
                base + chrono::Duration::minutes(2),
            ))
            .unwrap();
        assert_eq!(r.len(), 2);

        let _ = db.shutdown();
        let _ = fs::remove_dir_all(&path);
    }

    #[test]
    fn restart_recovers_written_records() {
        let path = temp_db_path();
        {
            let db = UetsDb::open(&path).unwrap();
            db.write_trade(&sample_trade()).unwrap();
            db.create_session("session_1").unwrap();
            db.flush().unwrap();
            db.shutdown().unwrap();
        }

        // Reopen: records, indexes and sessions survive.
        let db = UetsDb::open(&path).unwrap();
        let results = db
            .query_trades(&QueryFilter::new().session("session_1"))
            .unwrap();
        assert_eq!(results.len(), 1);
        assert!(db.get_session("session_1").unwrap().unwrap().active);

        let report = db.integrity_check().unwrap();
        assert!(report.is_clean());
        assert_eq!(report.trade_records, 1);
        assert_eq!(report.active_sessions, 1);

        let _ = db.shutdown();
        let _ = fs::remove_dir_all(&path);
    }

    #[test]
    fn telemetry_round_trip_persists_rtt_summaries() {
        let path = temp_db_path();
        let db = UetsDb::open(&path).unwrap();
        let record = TelemetryRecord {
            schema: SchemaVersion { major: 1, minor: 1 },
            session_id: "rtt_session".to_string(),
            timestamp_ms: 456,
            connection_count: 1,
            total_ram_mb: 10.0,
            total_cpu_percent: 5.0,
            latency_mean_ms: Some(0.5),
            latency_sum_ms: 1.0,
            latency_observations: 2,
            connections: vec![crate::schema::ConnectionTelemetry {
                strategy_id: "ofmr".to_string(),
                asset_id: "btcusdt".to_string(),
                ram_mb: Some(10.0),
                cpu_percent: Some(5.0),
                latency_mean_ms: Some(0.5),
                latency_sum_ms: 1.0,
                latency_observations: 2,
                latency_p95_ms: Some(0.8),
                latency_p99_ms: Some(0.9),
                public_ping_rtt_ms: Some(42.0),
                public_ping_rtt_mean_ms: Some(40.0),
                public_ping_rtt_p95_ms: Some(45.0),
                public_ping_rtt_samples: 10,
                order_ack_rtt_ms: Some(80.0),
                order_ack_rtt_mean_ms: Some(75.0),
                order_ack_rtt_p95_ms: Some(85.0),
                order_ack_rtt_samples: 3,
            }],
        };
        db.write_telemetry(&record).unwrap();

        let records = db.query_telemetry("rtt_session").unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].schema.minor, 1);
        assert_eq!(records[0].connections[0].public_ping_rtt_ms, Some(42.0));
        assert_eq!(records[0].connections[0].public_ping_rtt_samples, 10);
        assert_eq!(records[0].connections[0].order_ack_rtt_p95_ms, Some(85.0));
        assert_eq!(records[0].connections[0].order_ack_rtt_samples, 3);

        let _ = db.shutdown();
        let _ = fs::remove_dir_all(&path);
    }

    #[test]
    fn checkpoint_reopens_and_preserves_telemetry() {
        let path = temp_db_path();
        let checkpoint_path = temp_db_path();
        let db = UetsDb::open(&path).unwrap();
        let record = TelemetryRecord {
            schema: SchemaVersion::default(),
            session_id: "checkpoint_session".to_string(),
            timestamp_ms: 123,
            connection_count: 0,
            total_ram_mb: 1.0,
            total_cpu_percent: 2.0,
            latency_mean_ms: None,
            latency_sum_ms: 0.0,
            latency_observations: 0,
            connections: Vec::new(),
        };
        db.write_telemetry(&record).unwrap();
        db.create_checkpoint(&checkpoint_path).unwrap();

        let restored = UetsDb::open(&checkpoint_path).unwrap();
        let records = restored.query_telemetry("checkpoint_session").unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].timestamp_ms, record.timestamp_ms);
        assert_eq!(records[0].total_ram_mb, record.total_ram_mb);

        let _ = restored.shutdown();
        let _ = db.shutdown();
        let _ = fs::remove_dir_all(&path);
        let _ = fs::remove_dir_all(&checkpoint_path);
    }

    #[test]
    fn query_telemetry_reads_legacy_records_without_rtt_fields() {
        let path = temp_db_path();
        let db = UetsDb::open(&path).unwrap();
        let legacy = LegacyTelemetryRecord {
            schema: SchemaVersion::default(),
            session_id: "legacy_session".to_string(),
            timestamp_ms: 123,
            connection_count: 1,
            total_ram_mb: 10.0,
            total_cpu_percent: 5.0,
            latency_mean_ms: Some(0.5),
            latency_sum_ms: 1.0,
            latency_observations: 2,
            connections: vec![LegacyConnectionTelemetry {
                strategy_id: "ofmr".to_string(),
                asset_id: "btcusdt".to_string(),
                ram_mb: Some(10.0),
                cpu_percent: Some(5.0),
                latency_mean_ms: Some(0.5),
                latency_sum_ms: 1.0,
                latency_observations: 2,
                latency_p95_ms: Some(0.8),
                latency_p99_ms: Some(0.9),
            }],
        };
        db.telemetry
            .insert(
                b"legacy_session|00000000000000000123",
                bincode::serialize(&legacy).unwrap(),
            )
            .unwrap();

        let records = db.query_telemetry("legacy_session").unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].connections[0].latency_p95_ms, Some(0.8));
        assert_eq!(records[0].connections[0].public_ping_rtt_ms, None);
        assert_eq!(records[0].connections[0].order_ack_rtt_samples, 0);

        let _ = db.shutdown();
        let _ = fs::remove_dir_all(&path);
    }

    #[test]
    fn integrity_reports_corrupt_records() {
        let path = temp_db_path();
        let db = UetsDb::open(&path).unwrap();
        db.write_trade(&sample_trade()).unwrap();

        // Write garbage directly (bypassing the API) to simulate corruption.
        db.trades
            .insert(
                &b"trades|session_1|ofmr@btcusdt|BTCUSDT|99"[..],
                &b"not-a-valid-record"[..],
            )
            .unwrap();

        let report = db.integrity_check().unwrap();
        assert_eq!(report.trade_records, 1);
        assert_eq!(report.corrupt_keys.len(), 1, "corruption must be reported");
        assert!(!report.is_clean());

        let _ = db.shutdown();
        let _ = fs::remove_dir_all(&path);
    }
}
