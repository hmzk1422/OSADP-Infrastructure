//! Playback mode: historical market-data sources for the trading system.
//!
//! Playback is an execution mode, not a separate tool. The live pipeline
//! (`executor/replay.rs`) feeds recorded captures through the same strategy
//! sockets as `live-test`; this module holds the historical **Parquet**
//! sources used by the offline research evaluation that playback mode runs
//! (`dev_test playback`, PWF/MC/CPCV folds):
//!
//! - [`crypto_l2`] decodes the ingest merged CryptoL2 table into ordered,
//!   canonical market rows.
//! - [`ofmr`] evaluates those rows with the same OFMR feature/model/barrier
//!   pipeline the live worker uses, one model per purged walk-forward fold.

use std::collections::BTreeMap;

use chrono::{DateTime, Utc};

pub mod crypto_l2;
pub mod ofmr;

/// One ordered item in a deterministic market-data replay.
///
/// Kept local to the playback module so the historical sources depend only on
/// the trading crate they are compiled into, never on the Python-facing
/// trading library.
#[derive(Clone, Debug)]
pub struct MarketEvent {
    pub timestamp: DateTime<Utc>,
    pub marks: BTreeMap<String, f64>,
}
