//! `uets_db` — persistence layer for the UETS trading system.
//!
//! Owns the embedded RocksDB key-value store, record
//! schemas, serialization, CRUD operations, indexed queries, batched writes,
//! session management, schema versioning, and recovery.
//!
//! Logical structure (daily RocksDB instances, session-aware record keys):
//! ```text
//! live_db/
//!   YYYY-MM-DD/
//!     telemetry/                   -> one telemetry database for the day
//!     portfolio/<strategy@asset>/  -> per-instance recovery and snapshots
//!     trades/aggregate/            -> all executions for the day
//!     trades/<strategy@asset>/     -> per-instance executions
//! ```
//!
//! Other components must use this API and must not open or manipulate the
//! store directly.

pub mod migration;
pub mod partition;
pub mod persistence;
pub mod schema;
pub mod store;

pub use persistence::{
    PersistError, PersistItem, PersistStats, PersistenceConfig, PersistenceHandle, StatsHandle,
    SubmitOutcome,
};
pub use schema::{
    ConnectionTelemetry, IntegrityReport, OrderEvent, OrderStatus, PortfolioRecord, QueryFilter,
    SchemaVersion, SessionMeta, SessionSummary, StrategyInstance, TelemetryRecord, TradeIntent,
    TradeRecord,
};
pub use store::{DbError, UetsDb};
