//! Example strategy UDS adapter using the shared execution and barrier policy.

#[cfg(any(unix, test))]
#[derive(serde::Deserialize, serde::Serialize)]
struct ExampleRecoveryState {
    version: u32,
    position: crate::core::strategy::Position,
    barriers: Option<crate::worker::barriers::ActiveBarriers>,
    policy: crate::worker::policy::PersistedPolicyState,
    quantity: f64,
    order_sequence: u64,
}

#[cfg(unix)]
pub fn run(socket_path: &str, symbol: &str) -> Result<(), String> {
    use crate::core::strategy::{Decision, MarketState, Position};
    use crate::strategy::ComputeFeatures;
    use crate::strategy::StateBuilder;
    use crate::strategy::warmup::HistorySeedGate;
    use crate::worker::barriers::ActiveBarriers;
    use crate::worker::executor::{ExecutionLimits, OrderExecutor};
    use crate::worker::policy::{PersistedPolicyState, apply_execution_policy};
    use crate::worker::socket::{WorkerEvent, decode_feature_row};
    use std::time::{SystemTime, UNIX_EPOCH};

    let settings = super::Settings::try_load()?;
    let mut features = super::features::ExampleFeatures::with_settings(&settings)?;
    let strategy = super::strategy::ExampleRules::with_settings(&settings)?;
    let mut executor = OrderExecutor::from_env(ExecutionLimits {
        max_position_usd: settings.risk.max_position_usd,
        min_order_size: settings.risk.min_order_size,
    })?;
    let session_id = std::env::var("UETS_SESSION_ID")
        .ok()
        .filter(|id| !id.trim().is_empty())
        .unwrap_or_else(crate::strategy::live_db::new_session_id);
    let live_db_root = std::env::var("UETS_LIVE_DB")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| crate::strategy::live_db::default_live_db_root());
    let live_db = crate::strategy::live_db::LiveDb::open(
        &live_db_root,
        &session_id,
        "example_strategy",
        symbol,
    );
    let (mut position, mut barriers, mut policy) = match live_db.read_recovery_state()? {
        Some(bytes) => {
            let state: ExampleRecoveryState = serde_json::from_slice(&bytes)
                .map_err(|error| format!("decode example strategy recovery: {error}"))?;
            if state.version != 1 || (state.position == Position::Flat) != state.barriers.is_none()
            {
                return Err("inconsistent example strategy recovery state".into());
            }
            executor.restore_position(state.quantity, state.order_sequence);
            (state.position, state.barriers, state.policy)
        }
        None => {
            if live_db.has_persisted_history()? {
                return Err(format!(
                    "session {session_id} has example strategy history but no recovery state; refusing to reset its position"
                ));
            }
            let initial = ExampleRecoveryState {
                version: 1,
                position: Position::Flat,
                barriers: None,
                policy: PersistedPolicyState::default(),
                quantity: 0.0,
                order_sequence: 0,
            };
            let encoded = serde_json::to_vec(&initial)
                .map_err(|error| format!("encode example strategy recovery: {error}"))?;
            live_db.write_recovery_state(&encoded)?;
            (Position::Flat, None, PersistedPolicyState::default())
        }
    };
    let mut history_seed_gate = HistorySeedGate::default();

    crate::worker::socket::serve(socket_path, |event: WorkerEvent<'_>| match event {
        WorkerEvent::Heartbeat => Ok(()),
        WorkerEvent::Frame(payload) => {
            let row = decode_feature_row(payload)?;
            if !history_seed_gate.consume(&row, &mut features)? {
                return Ok(());
            }
            let computed = features.compute_features(&row)?;
            let timestamp_ms = row
                .get("event_time_ms")
                .filter(|time| time.is_finite() && *time >= 0.0)
                .map(|time| time as i64)
                .unwrap_or_else(|| {
                    SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .unwrap_or_default()
                        .as_millis() as i64
                });
            let price = row
                .get("price")
                .or_else(|| {
                    row.get("bid_price")
                        .zip(row.get("ask_price"))
                        .map(|(b, a)| (b + a) / 2.0)
                })
                .filter(|value| value.is_finite() && *value > 0.0)
                .ok_or_else(|| {
                    "example strategy row has no valid price or bid/ask midpoint".to_string()
                })?;
            let state = MarketState {
                features: computed,
                position,
                sequence: 0,
            };
            let signal = strategy.strategy(&state);
            let barrier_hit = barriers.is_some_and(|active| active.hit(price));
            let decision = apply_execution_policy(
                signal,
                position,
                &mut policy,
                timestamp_ms,
                barrier_hit,
                settings.risk.lockout_seconds,
                settings.risk.max_trades_per_hour,
                settings.risk.max_hold_seconds,
            );
            let fills = executor.act(
                symbol,
                decision,
                &mut position,
                price,
                row.get("bid_price"),
                row.get("ask_price"),
            )?;
            match decision {
                Decision::EnterLong | Decision::EnterShort if !fills.is_empty() => {
                    let entry =
                        fills.iter().map(|fill| fill.price).sum::<f64>() / fills.len() as f64;
                    barriers = Some(ActiveBarriers::new(
                        entry,
                        position,
                        settings.risk.stop_loss_pct,
                        settings.risk.take_profit_pct,
                    ));
                    policy.entry_timestamp_ms = Some(timestamp_ms);
                    policy.trades_this_hour = policy.trades_this_hour.saturating_add(1);
                }
                Decision::Exit if !fills.is_empty() => {
                    barriers = None;
                    policy.entry_timestamp_ms = None;
                    policy.last_exit_timestamp_ms = timestamp_ms;
                }
                _ => {}
            }
            let recovery = ExampleRecoveryState {
                version: 1,
                position,
                barriers,
                policy,
                quantity: executor.quantity,
                order_sequence: executor.sequence,
            };
            let encoded = serde_json::to_vec(&recovery)
                .map_err(|error| format!("encode example strategy recovery: {error}"))?;
            live_db.write_recovery_state(&encoded)?;
            Ok(())
        }
    })
}

#[cfg(not(unix))]
pub fn run(_socket_path: &str, _symbol: &str) -> Result<(), String> {
    Err("Unix-domain strategy workers are supported only on Unix".into())
}
