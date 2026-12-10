//! Shared lockout, trade-cap, timeout, and barrier execution policy.

use crate::core::strategy::{Decision, Position};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct PersistedPolicyState {
    pub entry_timestamp_ms: Option<i64>,
    pub last_exit_timestamp_ms: i64,
    pub current_hour: Option<i64>,
    pub trades_this_hour: u32,
}

impl PersistedPolicyState {
    pub fn advance_to(&mut self, timestamp_ms: i64) {
        let hour = timestamp_ms.div_euclid(3_600_000);
        if self.current_hour != Some(hour) {
            self.current_hour = Some(hour);
            self.trades_this_hour = 0;
        }
    }
}

pub fn apply_execution_policy(
    decision: Decision,
    position: Position,
    policy: &mut PersistedPolicyState,
    timestamp_ms: i64,
    barrier_hit: bool,
    lockout_seconds: f64,
    max_trades_per_hour: u32,
    max_hold_seconds: u64,
) -> Decision {
    policy.advance_to(timestamp_ms);
    if barrier_hit {
        return Decision::Exit;
    }

    if position != Position::Flat {
        let timeout_ms = i64::try_from(max_hold_seconds.saturating_mul(1_000)).unwrap_or(i64::MAX);
        let timed_out = policy.entry_timestamp_ms.is_some_and(|entry_timestamp_ms| {
            timestamp_ms.saturating_sub(entry_timestamp_ms) > timeout_ms
        });
        return if timed_out { Decision::Exit } else { decision };
    }

    let is_entry = matches!(decision, Decision::EnterLong | Decision::EnterShort);
    let lockout_ms = lockout_seconds * 1_000.0;
    let locked_out =
        (timestamp_ms.saturating_sub(policy.last_exit_timestamp_ms) as f64) < lockout_ms;
    if is_entry && (locked_out || policy.trades_this_hour >= max_trades_per_hour) {
        Decision::Hold
    } else {
        decision
    }
}
