//! Offline migration from session-oriented live databases to daily partitions.

use crate::partition::{self, DbKind};
use crate::schema::{PortfolioRecord, QueryFilter, StrategyInstance, TelemetryRecord, TradeRecord};
use crate::store::UetsDb;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

const ACCOUNT_STATE_KEY: &str = "ofmr_account_v1";
const MARKET_STATE_KEY: &str = "ofmr_market_state_v1";

#[derive(Debug, Default)]
pub struct MigrationReport {
    pub trades: usize,
    pub portfolios: usize,
    pub telemetry: usize,
    pub stores: usize,
    pub aggregates: usize,
    pub backup_dir: Option<PathBuf>,
}

#[derive(Default)]
struct MigrationData {
    trades: BTreeMap<(String, String), Vec<TradeRecord>>,
    portfolios: BTreeMap<(String, String), Vec<PortfolioRecord>>,
    telemetry: BTreeMap<String, Vec<TelemetryRecord>>,
    account_states: BTreeMap<String, Vec<u8>>,
    market_states: BTreeMap<String, Vec<u8>>,
    account_candidates: BTreeMap<String, RecoveryCandidate>,
    market_candidates: BTreeMap<String, RecoveryCandidate>,
    latest_day: BTreeMap<String, String>,
    latest_timestamp_by_store: BTreeMap<String, i64>,
    store_instances: BTreeMap<String, BTreeSet<String>>,
    sources: Vec<(PathBuf, PathBuf)>,
}

struct RecoveryCandidate {
    timestamp: i64,
    source: String,
    state: Vec<u8>,
}

/// Migrate legacy root-level per-session stores and nested per-session
/// telemetry stores. Source RocksDB directories are retained in a sibling
/// backup directory until every destination record and recovery key verifies.
pub fn migrate_legacy_stores(root: &Path) -> Result<MigrationReport, String> {
    migrate_legacy_stores_with_hints(root, &BTreeMap::new())
}

/// Migrate legacy stores using identities recovered from saved dashboard
/// configuration for worker stores that contain runtime state but no records.
pub fn migrate_legacy_stores_with_hints(
    root: &Path,
    instance_hints: &BTreeMap<String, StrategyInstance>,
) -> Result<MigrationReport, String> {
    let data = prepare_migration(root, instance_hints)?;
    if data.sources.is_empty() {
        return Ok(MigrationReport::default());
    }

    let backup_dir = root.parent().unwrap_or(root).join(format!(
        "live_db_legacy_backup_{}_{}_{}",
        partition::unix_now(),
        std::process::id(),
        uuid::Uuid::new_v4()
    ));
    if backup_dir.exists() {
        return Err(format!(
            "migration backup already exists: {}",
            backup_dir.display()
        ));
    }
    write_daily_data(root, &data)?;
    let aggregate_days = rebuild_daily_trade_aggregates(root, &data)?;
    verify_daily_data(root, &data)?;

    for (source, relative_backup) in &data.sources {
        let destination = backup_dir.join(relative_backup);
        let parent = destination
            .parent()
            .ok_or_else(|| format!("invalid backup path: {}", destination.display()))?;
        fs::create_dir_all(parent)
            .map_err(|error| format!("create {}: {error}", parent.display()))?;
        fs::rename(source, &destination).map_err(|error| {
            format!(
                "preserve legacy database {} at {}: {error}",
                source.display(),
                destination.display()
            )
        })?;
    }
    remove_empty_legacy_roots(root)?;

    Ok(migration_report(&data, Some(backup_dir), aggregate_days))
}

/// Read and validate legacy stores without writing or moving any data.
pub fn inspect_legacy_stores(root: &Path) -> Result<MigrationReport, String> {
    inspect_legacy_stores_with_hints(root, &BTreeMap::new())
}

/// Validate legacy stores without writing or moving any data.
pub fn inspect_legacy_stores_with_hints(
    root: &Path,
    instance_hints: &BTreeMap<String, StrategyInstance>,
) -> Result<MigrationReport, String> {
    let data = prepare_migration(root, instance_hints)?;
    let aggregate_days = aggregate_candidate_days(root, &data)?.len();
    Ok(migration_report(&data, None, aggregate_days))
}

/// Compare every record and recovery key in a preserved legacy backup with
/// the migrated daily stores without modifying either tree.
pub fn verify_legacy_backup(
    root: &Path,
    backup: &Path,
    instance_hints: &BTreeMap<String, StrategyInstance>,
) -> Result<MigrationReport, String> {
    let mut data = MigrationData::default();
    let trade_sources = legacy_store_dirs(backup, DbKind::Trades)?;
    let portfolio_sources = legacy_store_dirs(backup, DbKind::Portfolio)?;
    let telemetry_sources = legacy_telemetry_dirs(backup)?;
    for (session, path) in &trade_sources {
        data.sources
            .push((path.clone(), PathBuf::from("trades").join(session)));
    }
    for (session, path) in &portfolio_sources {
        data.sources
            .push((path.clone(), PathBuf::from("portfolio").join(session)));
    }
    for (day, session, path) in &telemetry_sources {
        data.sources.push((
            path.clone(),
            PathBuf::from(day).join("telemetry").join(session),
        ));
    }
    if data.sources.is_empty() {
        return Err(format!(
            "legacy backup contains no source databases: {}",
            backup.display()
        ));
    }

    read_legacy_trades(&trade_sources, &mut data)?;
    read_legacy_portfolios(&portfolio_sources, instance_hints, &mut data)?;
    read_legacy_telemetry(&telemetry_sources, &mut data)?;
    finalize_recovery_states(&mut data);
    validate_source_records(&data)?;
    validate_required_recovery_states(&data)?;
    validate_existing_records(root, &data)?;
    verify_daily_data(root, &data)?;
    let aggregates = verify_daily_aggregates(root)?;
    Ok(migration_report(&data, None, aggregates))
}

fn prepare_migration(
    root: &Path,
    instance_hints: &BTreeMap<String, StrategyInstance>,
) -> Result<MigrationData, String> {
    let mut data = MigrationData::default();
    let trade_sources = legacy_store_dirs(root, DbKind::Trades)?;
    let portfolio_sources = legacy_store_dirs(root, DbKind::Portfolio)?;
    for (session, path) in &trade_sources {
        data.sources
            .push((path.clone(), PathBuf::from("trades").join(session)));
    }
    for (session, path) in &portfolio_sources {
        data.sources
            .push((path.clone(), PathBuf::from("portfolio").join(session)));
    }

    let telemetry_sources = legacy_telemetry_dirs(root)?;
    for (day, session, path) in &telemetry_sources {
        data.sources.push((
            path.clone(),
            PathBuf::from(day).join("telemetry").join(session),
        ));
    }

    if data.sources.is_empty() {
        return Ok(data);
    }

    ensure_all_stores_closed(root, &data.sources)?;
    read_legacy_trades(&trade_sources, &mut data)?;
    read_legacy_portfolios(&portfolio_sources, instance_hints, &mut data)?;
    read_legacy_telemetry(&telemetry_sources, &mut data)?;
    finalize_recovery_states(&mut data);
    validate_source_records(&data)?;
    validate_days_and_recovery_state(root, &data)?;
    validate_existing_records(root, &data)?;
    validate_existing_recovery_state(root, &data)?;
    Ok(data)
}

fn migration_report(
    data: &MigrationData,
    backup_dir: Option<PathBuf>,
    aggregates: usize,
) -> MigrationReport {
    MigrationReport {
        trades: data.trades.values().map(Vec::len).sum(),
        portfolios: data.portfolios.values().map(Vec::len).sum(),
        telemetry: data.telemetry.values().map(Vec::len).sum(),
        stores: data.sources.len(),
        aggregates,
        backup_dir,
    }
}

fn legacy_store_dirs(root: &Path, kind: DbKind) -> Result<Vec<(String, PathBuf)>, String> {
    let store_root = root.join(kind.dir_name());
    if store_root.join("CURRENT").is_file() {
        return Err(format!(
            "unsupported root-level {} database; expected one database per session under {}",
            kind.dir_name(),
            store_root.display()
        ));
    }
    let entries = match fs::read_dir(&store_root) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(format!("list {}: {error}", store_root.display())),
    };
    let mut stores = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|error| format!("list {}: {error}", store_root.display()))?;
        let file_type = entry
            .file_type()
            .map_err(|error| format!("inspect {}: {error}", entry.path().display()))?;
        if !file_type.is_dir() {
            return Err(format!(
                "unexpected non-directory in legacy {} store: {}",
                kind.dir_name(),
                entry.path().display()
            ));
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if !safe_component(&name) {
            return Err(format!(
                "unsafe legacy store name in {}: {name}",
                store_root.display()
            ));
        }
        stores.push((name, entry.path()));
    }
    stores.sort_by(|left, right| left.0.cmp(&right.0));
    Ok(stores)
}

fn legacy_telemetry_dirs(root: &Path) -> Result<Vec<(String, String, PathBuf)>, String> {
    let mut stores = Vec::new();
    for day in
        partition::list_days(root).map_err(|error| format!("list daily partitions: {error}"))?
    {
        for (kind, session, path) in partition::db_dirs_in_day(root, &day)
            .map_err(|error| format!("list stores for {day}: {error}"))?
        {
            if kind == DbKind::Telemetry && !session.is_empty() {
                if !safe_component(&session) {
                    return Err(format!(
                        "unsafe legacy telemetry store name for {day}: {session}"
                    ));
                }
                stores.push((day.clone(), session, path));
            }
        }
    }
    Ok(stores)
}

fn ensure_all_stores_closed(root: &Path, sources: &[(PathBuf, PathBuf)]) -> Result<(), String> {
    let mut paths = BTreeSet::new();
    for (source, _) in sources {
        paths.insert(source.clone());
    }
    for day in
        partition::list_days(root).map_err(|error| format!("list daily partitions: {error}"))?
    {
        for (_, _, path) in partition::db_dirs_in_day(root, &day)
            .map_err(|error| format!("list stores for {day}: {error}"))?
        {
            paths.insert(path);
        }
    }
    for path in paths {
        let db = UetsDb::open(&path).map_err(|error| {
            format!(
                "cannot safely migrate while database is locked or unreadable at {}: {error}",
                path.display()
            )
        })?;
        db.shutdown()
            .map_err(|error| format!("close preflight database {}: {error}", path.display()))?;
    }
    Ok(())
}

fn read_legacy_trades(
    sources: &[(String, PathBuf)],
    data: &mut MigrationData,
) -> Result<(), String> {
    for (session, path) in sources {
        let db = UetsDb::open(path)
            .map_err(|error| format!("open legacy trades {}: {error}", path.display()))?;
        let records = db
            .query_trades(&QueryFilter::new())
            .map_err(|error| format!("read legacy trades {}: {error}", path.display()))?;
        db.shutdown()
            .map_err(|error| format!("close legacy trades {}: {error}", path.display()))?;
        for record in records {
            let instance = record.instance.composite();
            validate_identity(&record.instance)?;
            let day = partition::utc_day(record.event_time.timestamp());
            update_latest_timestamp(
                &mut data.latest_timestamp_by_store,
                session,
                record.event_time.timestamp_nanos_opt().unwrap_or_default(),
            );
            data.latest_day
                .entry(instance.clone())
                .and_modify(|latest| {
                    if day > *latest {
                        *latest = day.clone();
                    }
                })
                .or_insert_with(|| day.clone());
            data.store_instances
                .entry(session.clone())
                .or_default()
                .insert(instance.clone());
            data.trades.entry((day, instance)).or_default().push(record);
        }
    }
    Ok(())
}

fn read_legacy_portfolios(
    sources: &[(String, PathBuf)],
    instance_hints: &BTreeMap<String, StrategyInstance>,
    data: &mut MigrationData,
) -> Result<(), String> {
    for (session, path) in sources {
        let db = UetsDb::open(path)
            .map_err(|error| format!("open legacy portfolio {}: {error}", path.display()))?;
        let records = db
            .query_portfolio(&QueryFilter::new())
            .map_err(|error| format!("read legacy portfolio {}: {error}", path.display()))?;
        let account_state = db
            .read_runtime_state(ACCOUNT_STATE_KEY)
            .map_err(|error| format!("read account recovery state {}: {error}", path.display()))?;
        let market_state = db
            .read_runtime_state(MARKET_STATE_KEY)
            .map_err(|error| format!("read market recovery state {}: {error}", path.display()))?;
        db.shutdown()
            .map_err(|error| format!("close legacy portfolio {}: {error}", path.display()))?;

        for record in records {
            let instance = record.instance.composite();
            validate_identity(&record.instance)?;
            let day = partition::utc_day(record.timestamp.timestamp());
            update_latest_timestamp(
                &mut data.latest_timestamp_by_store,
                session,
                record.timestamp.timestamp_nanos_opt().unwrap_or_default(),
            );
            data.latest_day
                .entry(instance.clone())
                .and_modify(|latest| {
                    if day > *latest {
                        *latest = day.clone();
                    }
                })
                .or_insert_with(|| day.clone());
            data.store_instances
                .entry(session.clone())
                .or_default()
                .insert(instance.clone());
            data.portfolios
                .entry((day, instance))
                .or_default()
                .push(record);
        }

        if account_state.is_some() || market_state.is_some() {
            let instances = data
                .store_instances
                .get(session)
                .cloned()
                .unwrap_or_default();
            let instance = match instances.len() {
                1 => {
                    let instance = instances.into_iter().next().unwrap();
                    if let Some(hint) = instance_hints.get(session) {
                        if hint.composite() != instance {
                            return Err(format!(
                                "dashboard identity {} conflicts with records in legacy portfolio store {session}",
                                hint.composite()
                            ));
                        }
                    }
                    instance
                }
                0 => instance_hints
                    .get(session)
                    .map(StrategyInstance::composite)
                    .ok_or_else(|| {
                        format!(
                            "cannot map recovery state in legacy portfolio store {session}: no records or saved dashboard identity"
                        )
                    })?,
                count => {
                    return Err(format!(
                        "cannot map recovery state in legacy portfolio store {session}: found {count} strategy instances"
                    ));
                }
            };
            let timestamp = data
                .latest_timestamp_by_store
                .get(session)
                .copied()
                .or_else(|| {
                    instance_hints
                        .get(session)
                        .and_then(|instance| worker_session_timestamp(session, instance))
                })
                .ok_or_else(|| {
                    format!("cannot date recovery state in legacy portfolio store {session}")
                })?;
            let state_day = partition::utc_day(timestamp.div_euclid(1_000_000_000));
            data.latest_day
                .entry(instance.clone())
                .and_modify(|latest| {
                    if state_day > *latest {
                        *latest = state_day.clone();
                    }
                })
                .or_insert(state_day);
            if let Some(state) = account_state {
                insert_recovery_candidate(
                    &mut data.account_candidates,
                    &instance,
                    state,
                    session,
                    timestamp,
                )?;
            }
            if let Some(state) = market_state {
                insert_recovery_candidate(
                    &mut data.market_candidates,
                    &instance,
                    state,
                    session,
                    timestamp,
                )?;
            }
        }
    }
    Ok(())
}

fn worker_session_timestamp(session: &str, instance: &StrategyInstance) -> Option<i64> {
    let suffix = format!("_{}_{}", instance.strategy_id, instance.asset_id);
    let run_session = session.strip_suffix(&suffix)?;
    let mut parts = run_session.strip_prefix("live_")?.split('_');
    let timestamp = parts.next()?.parse::<i64>().ok()?;
    let _process_id = parts.next()?.parse::<u32>().ok()?;
    if parts.next().is_some() || timestamp <= 0 {
        return None;
    }
    Some(timestamp)
}

fn read_legacy_telemetry(
    sources: &[(String, String, PathBuf)],
    data: &mut MigrationData,
) -> Result<(), String> {
    for (_, _, path) in sources {
        let db = UetsDb::open(path)
            .map_err(|error| format!("open legacy telemetry {}: {error}", path.display()))?;
        let records = db
            .query_all_telemetry()
            .map_err(|error| format!("read legacy telemetry {}: {error}", path.display()))?;
        db.shutdown()
            .map_err(|error| format!("close legacy telemetry {}: {error}", path.display()))?;
        for record in records {
            let record_day = partition::utc_day((record.timestamp_ms / 1000) as i64);
            data.telemetry.entry(record_day).or_default().push(record);
        }
    }
    Ok(())
}

fn update_latest_timestamp(timestamps: &mut BTreeMap<String, i64>, session: &str, timestamp: i64) {
    timestamps
        .entry(session.to_string())
        .and_modify(|latest| *latest = (*latest).max(timestamp))
        .or_insert(timestamp);
}

fn insert_recovery_candidate(
    candidates: &mut BTreeMap<String, RecoveryCandidate>,
    instance: &str,
    state: Vec<u8>,
    source: &str,
    timestamp: i64,
) -> Result<(), String> {
    match candidates.get(instance) {
        Some(existing) if existing.timestamp == timestamp && existing.state != state => {
            Err(format!(
                "conflicting recovery states for {instance} at the same timestamp in {} and {source}",
                existing.source
            ))
        }
        Some(existing) if existing.timestamp > timestamp => Ok(()),
        _ => {
            candidates.insert(
                instance.to_string(),
                RecoveryCandidate {
                    timestamp,
                    source: source.to_string(),
                    state,
                },
            );
            Ok(())
        }
    }
}

fn finalize_recovery_states(data: &mut MigrationData) {
    data.account_states = std::mem::take(&mut data.account_candidates)
        .into_iter()
        .map(|(instance, candidate)| (instance, candidate.state))
        .collect();
    data.market_states = std::mem::take(&mut data.market_candidates)
        .into_iter()
        .map(|(instance, candidate)| (instance, candidate.state))
        .collect();
}

fn validate_source_records(data: &MigrationData) -> Result<(), String> {
    for ((day, instance), records) in &data.trades {
        validate_record_conflicts(
            records,
            &[],
            |record| {
                (
                    record.session_id.clone(),
                    record.instance.composite(),
                    record.symbol.clone(),
                    record.event_time.timestamp_nanos_opt().unwrap_or_default(),
                )
            },
            &format!("legacy trades for {instance} on {day}"),
        )?;
    }
    for ((day, instance), records) in &data.portfolios {
        validate_record_conflicts(
            records,
            &[],
            |record| {
                (
                    record.session_id.clone(),
                    record.instance.composite(),
                    record.asset_id.clone(),
                    record.timestamp.timestamp_nanos_opt().unwrap_or_default(),
                )
            },
            &format!("legacy portfolio for {instance} on {day}"),
        )?;
    }
    for (day, records) in &data.telemetry {
        validate_record_conflicts(
            records,
            &[],
            |record| (record.session_id.clone(), record.timestamp_ms),
            &format!("legacy telemetry on {day}"),
        )?;
    }
    Ok(())
}

fn validate_existing_records(root: &Path, data: &MigrationData) -> Result<(), String> {
    for ((day, instance), expected) in &data.trades {
        let path = partition::db_path(root, day, DbKind::Trades, instance);
        if !path.exists() {
            continue;
        }
        let db = UetsDb::open(&path)
            .map_err(|error| format!("open existing trades {}: {error}", path.display()))?;
        let existing = db
            .query_trades(&QueryFilter::new())
            .map_err(|error| format!("read existing trades {}: {error}", path.display()))?;
        db.shutdown()
            .map_err(|error| format!("close existing trades {}: {error}", path.display()))?;
        validate_record_conflicts(
            expected,
            &existing,
            |record| {
                (
                    record.session_id.clone(),
                    record.instance.composite(),
                    record.symbol.clone(),
                    record.event_time.timestamp_nanos_opt().unwrap_or_default(),
                )
            },
            &format!("daily trades for {instance} on {day}"),
        )?;
    }
    for ((day, instance), expected) in &data.portfolios {
        let path = partition::db_path(root, day, DbKind::Portfolio, instance);
        if !path.exists() {
            continue;
        }
        let db = UetsDb::open(&path)
            .map_err(|error| format!("open existing portfolio {}: {error}", path.display()))?;
        let existing = db
            .query_portfolio(&QueryFilter::new())
            .map_err(|error| format!("read existing portfolio {}: {error}", path.display()))?;
        db.shutdown()
            .map_err(|error| format!("close existing portfolio {}: {error}", path.display()))?;
        validate_record_conflicts(
            expected,
            &existing,
            |record| {
                (
                    record.session_id.clone(),
                    record.instance.composite(),
                    record.asset_id.clone(),
                    record.timestamp.timestamp_nanos_opt().unwrap_or_default(),
                )
            },
            &format!("daily portfolio for {instance} on {day}"),
        )?;
    }
    for (day, expected) in &data.telemetry {
        let path = partition::db_path(root, day, DbKind::Telemetry, "");
        if !path.exists() {
            continue;
        }
        let db = UetsDb::open(&path)
            .map_err(|error| format!("open existing telemetry {}: {error}", path.display()))?;
        let existing = db
            .query_all_telemetry()
            .map_err(|error| format!("read existing telemetry {}: {error}", path.display()))?;
        db.shutdown()
            .map_err(|error| format!("close existing telemetry {}: {error}", path.display()))?;
        validate_record_conflicts(
            expected,
            &existing,
            |record| (record.session_id.clone(), record.timestamp_ms),
            &format!("daily telemetry on {day}"),
        )?;
    }
    Ok(())
}

fn validate_record_conflicts<T, K>(
    expected: &[T],
    existing: &[T],
    key: impl Fn(&T) -> K,
    description: &str,
) -> Result<(), String>
where
    T: serde::Serialize,
    K: Ord + std::fmt::Debug,
{
    let mut records = BTreeMap::new();
    for record in existing.iter().chain(expected) {
        let record_key = key(record);
        let encoded = bincode::serialize(record)
            .map_err(|error| format!("serialize {description} record: {error}"))?;
        if let Some(previous) = records.insert(record_key, encoded.clone()) {
            if previous != encoded {
                return Err(format!(
                    "conflicting records with the same key in {description}"
                ));
            }
        }
    }
    Ok(())
}

fn validate_days_and_recovery_state(root: &Path, data: &MigrationData) -> Result<(), String> {
    for day in data
        .trades
        .keys()
        .map(|(day, _)| day)
        .chain(data.portfolios.keys().map(|(day, _)| day))
        .chain(data.telemetry.keys())
    {
        if partition::is_sealed(root, day) {
            return Err(format!(
                "cannot migrate records into sealed UTC day {day}; unseal and re-archive that day explicitly"
            ));
        }
    }
    validate_required_recovery_states(data)
}

fn validate_required_recovery_states(data: &MigrationData) -> Result<(), String> {
    for instance in data.latest_day.keys() {
        if !data.account_states.contains_key(instance) {
            return Err(format!(
                "legacy history for {instance} has no persisted account recovery state; source stores were left untouched"
            ));
        }
    }
    Ok(())
}

fn validate_existing_recovery_state(root: &Path, data: &MigrationData) -> Result<(), String> {
    for (instance, account_state) in &data.account_states {
        let day = data.latest_day.get(instance).ok_or_else(|| {
            format!("cannot determine latest UTC day for recovery state {instance}")
        })?;
        let path = partition::db_path(root, day, DbKind::Portfolio, instance);
        if !path.exists() {
            continue;
        }
        let db = UetsDb::open(&path)
            .map_err(|error| format!("open destination portfolio {}: {error}", path.display()))?;
        let existing = db.read_runtime_state(ACCOUNT_STATE_KEY).map_err(|error| {
            format!(
                "read destination recovery state {}: {error}",
                path.display()
            )
        })?;
        let existing_market = db.read_runtime_state(MARKET_STATE_KEY).map_err(|error| {
            format!("read destination market state {}: {error}", path.display())
        })?;
        db.shutdown()
            .map_err(|error| format!("close destination portfolio {}: {error}", path.display()))?;
        if existing
            .as_ref()
            .is_some_and(|state| state != account_state)
        {
            return Err(format!(
                "destination account recovery state conflicts for {instance} on {day}"
            ));
        }
        if let Some(market_state) = data.market_states.get(instance) {
            if existing_market
                .as_ref()
                .is_some_and(|state| state != market_state)
            {
                return Err(format!(
                    "destination market recovery state conflicts for {instance} on {day}"
                ));
            }
        }
    }
    Ok(())
}

fn write_daily_data(root: &Path, data: &MigrationData) -> Result<(), String> {
    for ((day, instance), records) in &data.trades {
        let path = partition::db_path(root, day, DbKind::Trades, instance);
        let db = open_destination(&path)?;
        db.write_batch(records, &[])
            .map_err(|error| format!("write trades to {}: {error}", path.display()))?;
        db.shutdown()
            .map_err(|error| format!("close destination trades {}: {error}", path.display()))?;
    }
    for ((day, instance), records) in &data.portfolios {
        let path = partition::db_path(root, day, DbKind::Portfolio, instance);
        let db = open_destination(&path)?;
        db.write_batch(&[], records)
            .map_err(|error| format!("write portfolio to {}: {error}", path.display()))?;
        db.shutdown()
            .map_err(|error| format!("close destination portfolio {}: {error}", path.display()))?;
    }
    for (day, records) in &data.telemetry {
        let path = partition::db_path(root, day, DbKind::Telemetry, "");
        let db = open_destination(&path)?;
        for record in records {
            db.write_telemetry(record)
                .map_err(|error| format!("write telemetry to {}: {error}", path.display()))?;
        }
        db.shutdown()
            .map_err(|error| format!("close destination telemetry {}: {error}", path.display()))?;
    }
    for (instance, account_state) in &data.account_states {
        let day = data.latest_day.get(instance).ok_or_else(|| {
            format!("cannot determine latest UTC day for recovery state {instance}")
        })?;
        let path = partition::db_path(root, day, DbKind::Portfolio, instance);
        let db = open_destination(&path)?;
        db.write_runtime_state(ACCOUNT_STATE_KEY, account_state)
            .map_err(|error| format!("write account recovery state {}: {error}", path.display()))?;
        if let Some(market_state) = data.market_states.get(instance) {
            db.write_runtime_state(MARKET_STATE_KEY, market_state)
                .map_err(|error| {
                    format!("write market recovery state {}: {error}", path.display())
                })?;
        }
        db.shutdown()
            .map_err(|error| format!("close recovery state {}: {error}", path.display()))?;
    }
    Ok(())
}

fn aggregate_candidate_days(root: &Path, data: &MigrationData) -> Result<BTreeSet<String>, String> {
    let mut days: BTreeSet<String> = partition::list_days(root)
        .map_err(|error| format!("list daily partitions for trade aggregates: {error}"))?
        .into_iter()
        .collect();
    days.extend(data.trades.keys().map(|(day, _)| day.clone()));
    days.retain(|day| !partition::is_sealed(root, day));
    Ok(days)
}

fn rebuild_daily_trade_aggregates(root: &Path, data: &MigrationData) -> Result<usize, String> {
    let days = aggregate_candidate_days(root, data)?;
    for day in &days {
        let stores = partition::db_dirs_in_day(root, day)
            .map_err(|error| format!("list stores for {day}: {error}"))?;
        let mut trades = Vec::new();
        for (kind, store, path) in stores {
            if kind != DbKind::Trades || store == "aggregate" {
                continue;
            }
            let db = UetsDb::open(&path)
                .map_err(|error| format!("open instance trades {}: {error}", path.display()))?;
            trades
                .extend(db.query_trades(&QueryFilter::new()).map_err(|error| {
                    format!("read instance trades {}: {error}", path.display())
                })?);
            db.shutdown()
                .map_err(|error| format!("close instance trades {}: {error}", path.display()))?;
        }

        let aggregate_path = partition::db_path(root, day, DbKind::Trades, "aggregate");
        let aggregate = open_destination(&aggregate_path)?;
        aggregate
            .replace_trades(&trades)
            .map_err(|error| format!("replace daily aggregate trades for {day}: {error}"))?;
        aggregate
            .shutdown()
            .map_err(|error| format!("close daily aggregate trades for {day}: {error}"))?;

        let aggregate = UetsDb::open(&aggregate_path)
            .map_err(|error| format!("verify daily aggregate trades for {day}: {error}"))?;
        let actual = aggregate
            .query_trades(&QueryFilter::new())
            .map_err(|error| format!("read daily aggregate trades for {day}: {error}"))?;
        aggregate
            .shutdown()
            .map_err(|error| format!("close daily aggregate verification for {day}: {error}"))?;
        if actual.len() != trades.len() {
            return Err(format!(
                "aggregate trade count mismatch for {day}: expected {}, got {}",
                trades.len(),
                actual.len()
            ));
        }
        ensure_records_present(&trades, &actual, &aggregate_path)?;
    }
    Ok(days.len())
}

fn verify_daily_data(root: &Path, data: &MigrationData) -> Result<(), String> {
    for ((day, instance), expected) in &data.trades {
        let path = partition::db_path(root, day, DbKind::Trades, instance);
        let db = UetsDb::open(&path)
            .map_err(|error| format!("verify trades {}: {error}", path.display()))?;
        let actual = db
            .query_trades(&QueryFilter::new())
            .map_err(|error| format!("read migrated trades {}: {error}", path.display()))?;
        db.shutdown()
            .map_err(|error| format!("close migrated trades {}: {error}", path.display()))?;
        ensure_records_present(expected, &actual, &path)?;
    }
    for ((day, instance), expected) in &data.portfolios {
        let path = partition::db_path(root, day, DbKind::Portfolio, instance);
        let db = UetsDb::open(&path)
            .map_err(|error| format!("verify portfolio {}: {error}", path.display()))?;
        let actual = db
            .query_portfolio(&QueryFilter::new())
            .map_err(|error| format!("read migrated portfolio {}: {error}", path.display()))?;
        db.shutdown()
            .map_err(|error| format!("close migrated portfolio {}: {error}", path.display()))?;
        ensure_records_present(expected, &actual, &path)?;
    }
    for (day, expected) in &data.telemetry {
        let path = partition::db_path(root, day, DbKind::Telemetry, "");
        let db = UetsDb::open(&path)
            .map_err(|error| format!("verify telemetry {}: {error}", path.display()))?;
        let actual = db
            .query_all_telemetry()
            .map_err(|error| format!("read migrated telemetry {}: {error}", path.display()))?;
        db.shutdown()
            .map_err(|error| format!("close migrated telemetry {}: {error}", path.display()))?;
        ensure_records_present(expected, &actual, &path)?;
    }
    for (instance, expected) in &data.account_states {
        let day = data
            .latest_day
            .get(instance)
            .ok_or_else(|| format!("cannot verify recovery state without a day for {instance}"))?;
        let path = partition::db_path(root, day, DbKind::Portfolio, instance);
        let db = UetsDb::open(&path)
            .map_err(|error| format!("verify recovery state {}: {error}", path.display()))?;
        let actual = db
            .read_runtime_state(ACCOUNT_STATE_KEY)
            .map_err(|error| format!("read migrated recovery state {}: {error}", path.display()))?;
        db.shutdown()
            .map_err(|error| format!("close recovery state {}: {error}", path.display()))?;
        if actual.as_ref() != Some(expected) {
            return Err(format!(
                "account recovery state verification failed for {instance} on {day}"
            ));
        }
    }
    for (instance, expected) in &data.market_states {
        let day = data
            .latest_day
            .get(instance)
            .ok_or_else(|| format!("cannot verify market state without a day for {instance}"))?;
        let path = partition::db_path(root, day, DbKind::Portfolio, instance);
        let db = UetsDb::open(&path)
            .map_err(|error| format!("verify market state {}: {error}", path.display()))?;
        let actual = db
            .read_runtime_state(MARKET_STATE_KEY)
            .map_err(|error| format!("read migrated market state {}: {error}", path.display()))?;
        db.shutdown()
            .map_err(|error| format!("close market state {}: {error}", path.display()))?;
        if actual.as_ref() != Some(expected) {
            return Err(format!(
                "market recovery state verification failed for {instance} on {day}"
            ));
        }
    }
    Ok(())
}

fn verify_daily_aggregates(root: &Path) -> Result<usize, String> {
    let mut verified = 0;
    for day in partition::list_days(root)
        .map_err(|error| format!("list daily partitions for aggregate verification: {error}"))?
    {
        let stores = partition::db_dirs_in_day(root, &day)
            .map_err(|error| format!("list stores for {day}: {error}"))?;
        let aggregate_path = partition::db_path(root, &day, DbKind::Trades, "aggregate");
        let has_instance_stores = stores
            .iter()
            .any(|(kind, store, _)| *kind == DbKind::Trades && store != "aggregate");
        if !aggregate_path.exists() {
            if has_instance_stores {
                return Err(format!("daily trade aggregate is missing for {day}"));
            }
            continue;
        }

        let mut expected = Vec::new();
        for (kind, store, path) in stores {
            if kind != DbKind::Trades || store == "aggregate" {
                continue;
            }
            let db = UetsDb::open(&path)
                .map_err(|error| format!("open instance trades {}: {error}", path.display()))?;
            expected
                .extend(db.query_trades(&QueryFilter::new()).map_err(|error| {
                    format!("read instance trades {}: {error}", path.display())
                })?);
            db.shutdown()
                .map_err(|error| format!("close instance trades {}: {error}", path.display()))?;
        }
        let aggregate = UetsDb::open(&aggregate_path).map_err(|error| {
            format!(
                "open daily aggregate trades {}: {error}",
                aggregate_path.display()
            )
        })?;
        let actual = aggregate
            .query_trades(&QueryFilter::new())
            .map_err(|error| {
                format!(
                    "read daily aggregate trades {}: {error}",
                    aggregate_path.display()
                )
            })?;
        aggregate.shutdown().map_err(|error| {
            format!(
                "close daily aggregate trades {}: {error}",
                aggregate_path.display()
            )
        })?;
        if expected.len() != actual.len() {
            return Err(format!(
                "aggregate trade count mismatch for {day}: expected {}, got {}",
                expected.len(),
                actual.len()
            ));
        }
        ensure_records_present(&expected, &actual, &aggregate_path)?;
        verified += 1;
    }
    Ok(verified)
}

fn ensure_records_present<T: serde::Serialize>(
    expected: &[T],
    actual: &[T],
    path: &Path,
) -> Result<(), String> {
    let mut available = HashSet::new();
    for record in actual {
        available.insert(
            bincode::serialize(record)
                .map_err(|error| format!("serialize verification record: {error}"))?,
        );
    }
    for record in expected {
        let encoded = bincode::serialize(record)
            .map_err(|error| format!("serialize expected migration record: {error}"))?;
        if !available.contains(&encoded) {
            return Err(format!("record verification failed in {}", path.display()));
        }
    }
    Ok(())
}

fn open_destination(path: &Path) -> Result<UetsDb, String> {
    let parent = path
        .parent()
        .ok_or_else(|| format!("invalid destination path: {}", path.display()))?;
    fs::create_dir_all(parent).map_err(|error| format!("create {}: {error}", parent.display()))?;
    UetsDb::open(path).map_err(|error| format!("open destination {}: {error}", path.display()))
}

fn validate_identity(instance: &StrategyInstance) -> Result<(), String> {
    if !safe_component(&instance.strategy_id) || !safe_component(&instance.asset_id) {
        return Err(format!(
            "unsafe strategy instance identity: {}",
            instance.composite()
        ));
    }
    Ok(())
}

fn safe_component(value: &str) -> bool {
    !value.is_empty()
        && value != "."
        && value != ".."
        && value.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '-')
        })
}

fn remove_empty_legacy_roots(root: &Path) -> Result<(), String> {
    for kind in [DbKind::Trades, DbKind::Portfolio] {
        remove_if_empty(&root.join(kind.dir_name()))?;
    }
    for day in partition::list_days(root)
        .map_err(|error| format!("list daily partitions after migration: {error}"))?
    {
        remove_if_empty(&root.join(day).join("telemetry"))?;
    }
    Ok(())
}

fn remove_if_empty(path: &Path) -> Result<(), String> {
    match fs::remove_dir(path) {
        Ok(()) => Ok(()),
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::DirectoryNotEmpty
            ) =>
        {
            Ok(())
        }
        Err(error) => Err(format!(
            "remove empty directory {}: {error}",
            path.display()
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{OrderEvent, SchemaVersion, TradeIntent};
    use chrono::{TimeZone, Utc};

    fn temp_root() -> PathBuf {
        std::env::temp_dir().join(format!(
            "uets_migration_test_{}_{:x}",
            std::process::id(),
            uuid::Uuid::new_v4().as_u128()
        ))
    }

    fn sample_trade(
        session: &str,
        instance: StrategyInstance,
        timestamp: chrono::DateTime<Utc>,
    ) -> TradeRecord {
        TradeRecord {
            schema: SchemaVersion::default(),
            session_id: session.to_string(),
            symbol: instance.asset_id.to_uppercase(),
            instance,
            event_time: timestamp,
            feature_inputs: "{}".to_string(),
            decision: TradeIntent::Long,
            decision_metadata: "{}".to_string(),
            intent: TradeIntent::Long,
            order_events: Vec::<OrderEvent>::new(),
            entry_price: Some(100.0),
            exit_price: None,
            tp_price: Some(110.0),
            sl_price: Some(99.0),
            vertical_time: None,
            fill_qty: 1.0,
            fees: 0.1,
            realized_pnl: 0.0,
            model_version: "test".to_string(),
            config_id: "test".to_string(),
        }
    }

    fn sample_portfolio(
        session: &str,
        instance: StrategyInstance,
        timestamp: chrono::DateTime<Utc>,
    ) -> PortfolioRecord {
        PortfolioRecord {
            schema: SchemaVersion::default(),
            session_id: session.to_string(),
            asset_id: instance.asset_id.clone(),
            instance,
            timestamp,
            allocated_capital: 10_000.0,
            cash: 9_900.0,
            equity: 10_100.0,
            realized_pnl: 100.0,
            unrealized_pnl: 0.0,
            cumulative_return: 0.01,
            sortino: 1.0,
            drawdown: 0.0,
            max_drawdown: 0.0,
            gross_exposure: 100.0,
            net_exposure: 100.0,
            margin_used: 10.0,
            available_margin: 9_890.0,
            effective_leverage: 0.01,
            fees_paid: 1.0,
            trade_count: 2,
            win_count: 1,
            loss_count: 1,
            win_rate: 0.5,
        }
    }

    fn sample_telemetry(session: &str, timestamp_ms: u64) -> TelemetryRecord {
        TelemetryRecord {
            schema: SchemaVersion::default(),
            session_id: session.to_string(),
            timestamp_ms,
            connection_count: 1,
            total_ram_mb: 10.0,
            total_cpu_percent: 1.0,
            latency_mean_ms: Some(2.0),
            latency_sum_ms: 2.0,
            latency_observations: 1,
            connections: Vec::new(),
        }
    }

    #[test]
    fn migrates_records_recovery_state_and_telemetry_and_retains_sources() {
        let root = temp_root();
        let session = "live_session_ofmr_btcusdt";
        let instance = StrategyInstance::new("ofmr", "btcusdt");
        let day_one = Utc.with_ymd_and_hms(2026, 1, 1, 23, 59, 0).unwrap();
        let day_two = Utc.with_ymd_and_hms(2026, 1, 2, 0, 1, 0).unwrap();

        let legacy_trade_path = root.join("trades").join(session);
        fs::create_dir_all(legacy_trade_path.parent().unwrap()).unwrap();
        let legacy_trades = UetsDb::open(&legacy_trade_path).unwrap();
        let trade = sample_trade(session, instance.clone(), day_one);
        legacy_trades.write_trade(&trade).unwrap();
        legacy_trades.shutdown().unwrap();

        let legacy_portfolio_path = root.join("portfolio").join(session);
        fs::create_dir_all(legacy_portfolio_path.parent().unwrap()).unwrap();
        let legacy_portfolio = UetsDb::open(&legacy_portfolio_path).unwrap();
        let portfolio = sample_portfolio(session, instance.clone(), day_two);
        legacy_portfolio.write_portfolio(&portfolio).unwrap();
        legacy_portfolio
            .write_runtime_state(ACCOUNT_STATE_KEY, b"open-position-and-pnl")
            .unwrap();
        legacy_portfolio
            .write_runtime_state(MARKET_STATE_KEY, b"market-context")
            .unwrap();
        legacy_portfolio.shutdown().unwrap();

        let old_telemetry_path = root.join("2026-01-01").join("telemetry").join(session);
        fs::create_dir_all(old_telemetry_path.parent().unwrap()).unwrap();
        let old_telemetry = UetsDb::open(&old_telemetry_path).unwrap();
        let telemetry = sample_telemetry(session, day_one.timestamp_millis() as u64);
        old_telemetry.write_telemetry(&telemetry).unwrap();
        old_telemetry.shutdown().unwrap();

        let report = migrate_legacy_stores(&root).unwrap();
        assert_eq!(report.trades, 1);
        assert_eq!(report.portfolios, 1);
        assert_eq!(report.telemetry, 1);
        assert_eq!(report.stores, 3);
        assert_eq!(report.aggregates, 2);

        let trade_path = partition::db_path(&root, "2026-01-01", DbKind::Trades, "ofmr@btcusdt");
        let daily_trades = UetsDb::open(&trade_path).unwrap();
        let migrated_trades = daily_trades.query_trades(&QueryFilter::new()).unwrap();
        assert_eq!(migrated_trades.len(), 1);
        assert_eq!(
            bincode::serialize(&migrated_trades[0]).unwrap(),
            bincode::serialize(&trade).unwrap()
        );
        daily_trades.shutdown().unwrap();

        let daily_aggregate = UetsDb::open(partition::db_path(
            &root,
            "2026-01-01",
            DbKind::Trades,
            "aggregate",
        ))
        .unwrap();
        assert_eq!(
            daily_aggregate
                .query_trades(&QueryFilter::new())
                .unwrap()
                .len(),
            1
        );
        daily_aggregate.shutdown().unwrap();

        let portfolio_path =
            partition::db_path(&root, "2026-01-02", DbKind::Portfolio, "ofmr@btcusdt");
        let daily_portfolio = UetsDb::open(&portfolio_path).unwrap();
        assert_eq!(
            daily_portfolio
                .query_portfolio(&QueryFilter::new())
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            daily_portfolio
                .read_runtime_state(ACCOUNT_STATE_KEY)
                .unwrap()
                .as_deref(),
            Some(b"open-position-and-pnl".as_slice())
        );
        assert_eq!(
            daily_portfolio
                .read_runtime_state(MARKET_STATE_KEY)
                .unwrap()
                .as_deref(),
            Some(b"market-context".as_slice())
        );
        daily_portfolio.shutdown().unwrap();

        let daily_telemetry = UetsDb::open(partition::db_path(
            &root,
            "2026-01-01",
            DbKind::Telemetry,
            "",
        ))
        .unwrap();
        let migrated_telemetry = daily_telemetry.query_all_telemetry().unwrap();
        assert_eq!(migrated_telemetry.len(), 1);
        assert_eq!(
            bincode::serialize(&migrated_telemetry[0]).unwrap(),
            bincode::serialize(&telemetry).unwrap()
        );
        daily_telemetry.shutdown().unwrap();

        let backup = report.backup_dir.unwrap();
        let verified = verify_legacy_backup(&root, &backup, &BTreeMap::new()).unwrap();
        assert_eq!(verified.trades, 1);
        assert_eq!(verified.portfolios, 1);
        assert_eq!(verified.telemetry, 1);
        assert_eq!(verified.aggregates, 2);
        assert!(
            backup
                .join("trades")
                .join(session)
                .join("CURRENT")
                .is_file()
        );
        assert!(
            backup
                .join("portfolio")
                .join(session)
                .join("CURRENT")
                .is_file()
        );
        assert!(
            backup
                .join("2026-01-01")
                .join("telemetry")
                .join(session)
                .join("CURRENT")
                .is_file()
        );
        assert!(!root.join("trades").join(session).exists());
        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(backup);
    }

    #[test]
    fn refuses_ambiguous_or_missing_account_recovery_state_without_moving_sources() {
        let root = temp_root();
        let session = "shared_session";
        let trades_path = root.join("trades").join(session);
        fs::create_dir_all(trades_path.parent().unwrap()).unwrap();
        let db = UetsDb::open(&trades_path).unwrap();
        db.write_trade(&sample_trade(
            session,
            StrategyInstance::new("ofmr", "btcusdt"),
            Utc.with_ymd_and_hms(2026, 1, 1, 0, 0, 0).unwrap(),
        ))
        .unwrap();
        db.shutdown().unwrap();

        let error = migrate_legacy_stores(&root).unwrap_err();
        assert!(error.contains("no persisted account recovery state"));
        assert!(trades_path.join("CURRENT").is_file());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn dry_run_validates_without_writing_or_moving_sources() {
        let root = temp_root();
        let session = "live_session_ofmr_btcusdt";
        let instance = StrategyInstance::new("ofmr", "btcusdt");
        let timestamp = Utc.with_ymd_and_hms(2026, 1, 1, 0, 0, 0).unwrap();
        let trades_path = root.join("trades").join(session);
        fs::create_dir_all(trades_path.parent().unwrap()).unwrap();
        let trades = UetsDb::open(&trades_path).unwrap();
        trades
            .write_trade(&sample_trade(session, instance.clone(), timestamp))
            .unwrap();
        trades.shutdown().unwrap();

        let portfolio_path = root.join("portfolio").join(session);
        fs::create_dir_all(portfolio_path.parent().unwrap()).unwrap();
        let portfolio = UetsDb::open(&portfolio_path).unwrap();
        portfolio
            .write_portfolio(&sample_portfolio(session, instance, timestamp))
            .unwrap();
        portfolio
            .write_runtime_state(ACCOUNT_STATE_KEY, b"preserve-me")
            .unwrap();
        portfolio.shutdown().unwrap();

        let report = inspect_legacy_stores(&root).unwrap();
        assert_eq!(report.trades, 1);
        assert_eq!(report.portfolios, 1);
        assert!(report.backup_dir.is_none());
        assert!(trades_path.join("CURRENT").is_file());
        assert!(portfolio_path.join("CURRENT").is_file());
        assert!(!partition::db_path(&root, "2026-01-01", DbKind::Trades, "ofmr@btcusdt").exists());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn refuses_conflicting_destination_record_without_moving_legacy_store() {
        let root = temp_root();
        let session = "live_session_ofmr_btcusdt";
        let instance = StrategyInstance::new("ofmr", "btcusdt");
        let timestamp = Utc.with_ymd_and_hms(2026, 1, 1, 0, 0, 0).unwrap();
        let legacy_trade = sample_trade(session, instance.clone(), timestamp);

        let daily_path = partition::db_path(&root, "2026-01-01", DbKind::Trades, "ofmr@btcusdt");
        fs::create_dir_all(daily_path.parent().unwrap()).unwrap();
        let daily = UetsDb::open(&daily_path).unwrap();
        let mut conflicting = legacy_trade.clone();
        conflicting.realized_pnl = 9.0;
        daily.write_trade(&conflicting).unwrap();
        daily.shutdown().unwrap();

        let legacy_trade_path = root.join("trades").join(session);
        fs::create_dir_all(legacy_trade_path.parent().unwrap()).unwrap();
        let trades = UetsDb::open(&legacy_trade_path).unwrap();
        trades.write_trade(&legacy_trade).unwrap();
        trades.shutdown().unwrap();

        let legacy_portfolio_path = root.join("portfolio").join(session);
        fs::create_dir_all(legacy_portfolio_path.parent().unwrap()).unwrap();
        let portfolio = UetsDb::open(&legacy_portfolio_path).unwrap();
        portfolio
            .write_portfolio(&sample_portfolio(session, instance, timestamp))
            .unwrap();
        portfolio
            .write_runtime_state(ACCOUNT_STATE_KEY, b"preserve-me")
            .unwrap();
        portfolio.shutdown().unwrap();

        let error = migrate_legacy_stores(&root).unwrap_err();
        assert!(error.contains("conflicting records with the same key"));
        assert!(legacy_trade_path.join("CURRENT").is_file());
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn keeps_recovery_state_from_latest_legacy_instance_snapshot() {
        let root = temp_root();
        let instance = StrategyInstance::new("ofmr", "btcusdt");
        let sessions = [
            (
                "older_session",
                Utc.with_ymd_and_hms(2026, 1, 1, 0, 0, 0).unwrap(),
                b"older-state".as_slice(),
            ),
            (
                "newer_session",
                Utc.with_ymd_and_hms(2026, 1, 2, 0, 0, 0).unwrap(),
                b"latest-open-position".as_slice(),
            ),
        ];
        for (session, timestamp, state) in sessions {
            let path = root.join("portfolio").join(session);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            let db = UetsDb::open(path).unwrap();
            db.write_portfolio(&sample_portfolio(session, instance.clone(), timestamp))
                .unwrap();
            db.write_runtime_state(ACCOUNT_STATE_KEY, state).unwrap();
            db.shutdown().unwrap();
        }

        migrate_legacy_stores(&root).unwrap();

        let path = partition::db_path(&root, "2026-01-02", DbKind::Portfolio, "ofmr@btcusdt");
        let db = UetsDb::open(path).unwrap();
        assert_eq!(
            db.read_runtime_state(ACCOUNT_STATE_KEY).unwrap().as_deref(),
            Some(b"latest-open-position".as_slice())
        );
        db.shutdown().unwrap();
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn migrates_runtime_only_worker_state_using_saved_instance_identity() {
        let root = temp_root();
        let instance = StrategyInstance::new("ofmr", "btcusdt");
        let timestamp = Utc.with_ymd_and_hms(2026, 1, 2, 0, 0, 0).unwrap();
        let worker_session = format!(
            "live_{}_7_ofmr_btcusdt",
            timestamp.timestamp_nanos_opt().unwrap()
        );
        let legacy_path = root.join("portfolio").join(&worker_session);
        fs::create_dir_all(legacy_path.parent().unwrap()).unwrap();
        let legacy = UetsDb::open(&legacy_path).unwrap();
        legacy
            .write_runtime_state(ACCOUNT_STATE_KEY, b"open-position-without-snapshot")
            .unwrap();
        legacy.shutdown().unwrap();
        let hints = BTreeMap::from([(worker_session.clone(), instance)]);

        let report = migrate_legacy_stores_with_hints(&root, &hints).unwrap();
        assert_eq!(report.portfolios, 0);
        let day = partition::utc_day(timestamp.timestamp());
        let path = partition::db_path(&root, &day, DbKind::Portfolio, "ofmr@btcusdt");
        let migrated = UetsDb::open(path).unwrap();
        assert_eq!(
            migrated
                .read_runtime_state(ACCOUNT_STATE_KEY)
                .unwrap()
                .as_deref(),
            Some(b"open-position-without-snapshot".as_slice())
        );
        migrated.shutdown().unwrap();
        let _ = fs::remove_dir_all(root);
    }
}
