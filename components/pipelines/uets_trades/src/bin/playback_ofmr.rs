use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use arrow::array::{
    Array, BooleanArray, Float64Array, Int32Array, Int64Array, LargeStringArray, StringArray,
    TimestampMicrosecondArray, UInt64Array,
};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use uets::core::feature::FeatureRow;
use uets::core::strategy::{Decision, MarketState, Position};
use uets::strategy::ofmr::{
    features::OfmrFeatures,
    settings::Settings,
    strategy::{
        OfmrStrategy, execution_barrier_fractions_from_features,
    },
};
use uets::strategy::{ComputeFeatures, StateBuilder};
use uets_trades::playback::crypto_l2::{
    BookLevel, EventType, MergedRow, load_merged_parquet, prepare_playback,
};

const STATE_SPACE_FEATURES: [&str; 15] = [
    "spread_bps_z",
    "ma_slope_5",
    "rsi_x_ma",
    "ma_accel",
    "price_roc_3",
    "rsi_2",
    "sma_14",
    "ofi_z",
    "cvd_delta_z",
    "cvd_slope_z",
    "absorption_z",
    "tick_autocorr",
    "inst_ratio",
    "delta_divergence_z",
    "depth_imbalance_z",
];

struct StateSpaceRow {
    timestamp_ms: i64,
    session_id: i32,
    price: f64,
    volume: f64,
    bar_vol_std: f64,
    features: [f64; 15],
}

struct FoldSpec {
    start_ms: i64,
    end_ms: i64,
    model_path: PathBuf,
    expected_test_rows: Option<usize>,
    expected_train_rows: Option<usize>,
}

struct FoldModel {
    start_ms: i64,
    end_ms: i64,
    strategy: OfmrStrategy,
    expected_test_rows: Option<usize>,
    expected_train_rows: Option<usize>,
}

#[derive(Clone, Copy)]
struct ActiveBarriers {
    stop: f64,
    target: f64,
    risk_fraction: f64,
    long: bool,
}

impl ActiveBarriers {
    fn new(entry: f64, position: Position, stop_fraction: f64, target_fraction: f64) -> Self {
        let long = position == Position::Long;
        Self {
            stop: if long {
                entry * (1.0 - stop_fraction)
            } else {
                entry * (1.0 + stop_fraction)
            },
            target: if long {
                entry * (1.0 + target_fraction)
            } else {
                entry * (1.0 - target_fraction)
            },
            risk_fraction: stop_fraction,
            long,
        }
    }

    fn hit(self, price: f64) -> bool {
        if self.long {
            price <= self.stop || price >= self.target
        } else {
            price >= self.stop || price <= self.target
        }
    }
}

struct ParityTradeState {
    position: Position,
    entry_price: f64,
    entry_timestamp_ms: i64,
    last_exit_time_ms: i64,
    trades_this_hour: u32,
    current_hour: Option<i64>,
}

impl Default for ParityTradeState {
    fn default() -> Self {
        Self {
            position: Position::Flat,
            entry_price: 0.0,
            entry_timestamp_ms: 0,
            last_exit_time_ms: 0,
            trades_this_hour: 0,
            current_hour: None,
        }
    }
}

fn parity_update(
    strategy: &OfmrStrategy,
    state: &mut ParityTradeState,
    features: &FeatureRow,
    timestamp_ms: i64,
    price: f64,
    settings: &Settings,
) -> (i32, f64) {
    let hour = timestamp_ms.div_euclid(3_600_000);
    if state.current_hour != Some(hour) {
        state.trades_this_hour = 0;
        state.current_hour = Some(hour);
    }

    match state.position {
        Position::Flat => {
            if timestamp_ms - state.last_exit_time_ms
                < (settings.trade.lockout_seconds * 1_000.0) as i64
                || state.trades_this_hour >= settings.trade.max_trades_per_hour
            {
                return (0, 0.0);
            }
            let market = MarketState {
                features: features.clone(),
                position: Position::Flat,
                sequence: timestamp_ms.div_euclid(1_000) as u64,
            };
            if strategy.strategy(&market) != Decision::EnterLong {
                return (0, 0.0);
            }
            let (stop_fraction, _) =
                execution_barrier_fractions_from_features(features, settings);
            state.position = Position::Long;
            state.entry_price = price;
            state.entry_timestamp_ms = timestamp_ms;
            state.trades_this_hour += 1;
            (1, stop_fraction)
        }
        Position::Long => {
            let entry_price = state.entry_price;
            let (stop_fraction, target_fraction) =
                execution_barrier_fractions_from_features(features, settings);
            let stop_price = entry_price * (1.0 - stop_fraction);
            let target_price = entry_price * (1.0 + target_fraction);
            let barrier_hit = price <= stop_price || price >= target_price;
            let timeout = timestamp_ms - state.entry_timestamp_ms
                > settings.feature.htf_timeframe_secs as i64 * 1_000;
            if barrier_hit || timeout {
                state.position = Position::Flat;
                state.entry_price = 0.0;
                state.entry_timestamp_ms = 0;
                state.last_exit_time_ms = timestamp_ms;
                (2, 0.0)
            } else {
                (0, stop_fraction)
            }
        }
        Position::Short => (0, 0.0),
    }
}

fn fold_at(models: &[FoldModel], timestamp_ms: i64) -> Option<usize> {
    models
        .iter()
        .position(|model| model.start_ms <= timestamp_ms && timestamp_ms <= model.end_ms)
}

fn read_state_space(path: &PathBuf) -> Result<Vec<StateSpaceRow>, Box<dyn std::error::Error>> {
    let file = File::open(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let schema = builder.schema();
    let indices = |name: &str| {
        schema.index_of(name).map_err(|error| {
            format!("state-space Parquet is missing required column {name}: {error}")
        })
    };
    let datetime_index = indices("datetime")?;
    let session_index = indices("session_id")?;
    let price_index = indices("execution_price")?;
    let volume_index = indices("volume")?;
    let volatility_index = indices("bar_vol_std")?;
    let feature_indices = STATE_SPACE_FEATURES
        .iter()
        .map(|name| indices(name))
        .collect::<Result<Vec<_>, _>>()?;
    let mut reader = builder.with_batch_size(65_536).build()?;
    let mut rows = Vec::new();
    for batch in &mut reader {
        let batch = batch?;
        let timestamps = batch
            .column(datetime_index)
            .as_any()
            .downcast_ref::<TimestampMicrosecondArray>()
            .ok_or("state-space datetime must be timestamp[us]")?;
        let sessions = batch
            .column(session_index)
            .as_any()
            .downcast_ref::<Int32Array>()
            .ok_or("state-space session_id must be int32")?;
        let prices = batch
            .column(price_index)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or("state-space execution_price must be float64")?;
        let volumes = batch
            .column(volume_index)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or("state-space volume must be float64")?;
        let volatility = batch
            .column(volatility_index)
            .as_any()
            .downcast_ref::<Float64Array>()
            .ok_or("state-space bar_vol_std must be float64")?;
        let features = feature_indices
            .iter()
            .map(|index| {
                batch
                    .column(*index)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| format!("state-space feature {} must be float64", *index))
            })
            .collect::<Result<Vec<_>, _>>()?;

        for row_index in 0..batch.num_rows() {
            if timestamps.is_null(row_index)
                || sessions.is_null(row_index)
                || prices.is_null(row_index)
                || volumes.is_null(row_index)
                || volatility.is_null(row_index)
                || features.iter().any(|column| column.is_null(row_index))
            {
                return Err(format!(
                    "state-space Parquet contains a null required value at batch row {row_index}"
                )
                .into());
            }
            let mut row_features = [0.0; 15];
            for (index, column) in features.iter().enumerate() {
                row_features[index] = column.value(row_index);
            }
            rows.push(StateSpaceRow {
                timestamp_ms: timestamps.value(row_index).div_euclid(1_000),
                session_id: sessions.value(row_index),
                price: prices.value(row_index),
                volume: volumes.value(row_index),
                bar_vol_std: volatility.value(row_index),
                features: row_features,
            });
        }
    }
    if rows.is_empty() {
        return Err(format!("state-space Parquet contains no rows: {}", path.display()).into());
    }
    if rows
        .windows(2)
        .any(|pair| pair[0].timestamp_ms > pair[1].timestamp_ms)
    {
        return Err("state-space Parquet rows must be ordered by datetime".into());
    }
    Ok(rows)
}

fn research_candidates(rows: &[StateSpaceRow], settings: &Settings) -> Vec<(i64, usize)> {
    let interval_ms = settings.feature.htf_timeframe_secs as i64 * 1_000;
    let mut candidates = Vec::new();
    let mut active_bucket: Option<i64> = None;
    let mut last_volume_row: Option<usize> = None;

    for (index, row) in rows.iter().enumerate() {
        if row.volume <= 0.0 {
            continue;
        }
        let bucket = row.timestamp_ms.div_euclid(interval_ms) * interval_ms;
        if active_bucket.is_some_and(|previous| previous != bucket) {
            if let (Some(previous_bucket), Some(previous_index)) =
                (active_bucket, last_volume_row.take())
            {
                candidates.push((previous_bucket, previous_index));
            }
        }
        active_bucket = Some(bucket);
        last_volume_row = Some(index);
    }
    if let (Some(bucket), Some(index)) = (active_bucket, last_volume_row) {
        candidates.push((bucket, index));
    }

    let mut session_ends = BTreeMap::new();
    for (index, row) in rows.iter().enumerate() {
        session_ends.insert(row.session_id, index + 1);
    }
    let horizon = settings.trade.label_horizon_seconds as usize;
    candidates
        .into_iter()
        .filter(|(_, index)| {
            let row = &rows[*index];
            let Some(session_end) = session_ends.get(&row.session_id) else {
                return false;
            };
            index.saturating_add(horizon) < *session_end
                && row.features[5] < settings.trade.rsi_filter_threshold
        })
        .collect()
}

#[derive(Clone, Copy)]
struct ExecutedTrade {
    entry_index: usize,
    exit_index: usize,
    side: f64,
    risk_fraction: f64,
}

#[derive(Clone, Copy)]
struct PathMetrics {
    cumulative_return: f64,
    expectancy_per_trade: f64,
    max_drawdown: f64,
    sortino: f64,
    trades: usize,
}

fn evaluate_state_space_fold(
    rows: &[StateSpaceRow],
    candidates: &[(i64, usize)],
    session_ends: &BTreeMap<i32, usize>,
    fold: &FoldModel,
    fold_index: usize,
    settings: &Settings,
    starting_capital: f64,
    fee_bps: f64,
    periods_per_year: f64,
) -> Result<PathMetrics, Box<dyn std::error::Error>> {
    if !starting_capital.is_finite() || starting_capital <= 0.0 {
        return Err("starting capital must be positive and finite".into());
    }
    let fold_candidates: Vec<_> = candidates
        .iter()
        .filter(|(timestamp_ms, _)| fold.start_ms <= *timestamp_ms && *timestamp_ms <= fold.end_ms)
        .copied()
        .collect();
    if let Some(expected) = fold.expected_test_rows
        && fold_candidates.len() != expected
    {
        return Err(format!(
            "state-space fold {} contains {} eligible test rows, expected {} from the fold catalog; data/catalog mismatch",
            fold_index + 1,
            fold_candidates.len(),
            expected
        )
        .into());
    }
    if fold_candidates.is_empty() {
        return Err(format!(
            "state-space data has no eligible research rows for fold {}",
            fold_index + 1
        )
        .into());
    }
    if fold_candidates[0].0 != fold.start_ms
        || fold_candidates.last().map(|candidate| candidate.0) != Some(fold.end_ms)
    {
        return Err(format!(
            "state-space fold {} timestamps do not match the catalog window {}..{}",
            fold_index + 1,
            fold.start_ms,
            fold.end_ms
        )
        .into());
    }

    let mut trades = Vec::new();
    let mut next_available_ms = i64::MIN;
    for (candidate_time_ms, entry_index) in fold_candidates {
        if candidate_time_ms < next_available_ms {
            continue;
        }
        let row = &rows[entry_index];
        if row.features.iter().any(|value| !value.is_finite()) {
            return Err(format!(
                "state-space candidate at row {entry_index} contains a non-finite model feature"
            )
            .into());
        }
        let stop_fraction = if row.bar_vol_std.is_finite() && row.bar_vol_std > 0.0 {
            row.bar_vol_std
        } else {
            0.001
        }
        .max(0.001)
            * 0.3;
        if !(settings.trade.min_barrier_pct..=settings.trade.max_barrier_pct)
            .contains(&stop_fraction)
        {
            continue;
        }
        let mut feature_row = FeatureRow::new();
        for (index, value) in row.features.iter().enumerate() {
            feature_row.insert(format!("Column_{index}"), *value);
        }
        let market = MarketState {
            features: feature_row,
            position: Position::Flat,
            sequence: candidate_time_ms.max(0) as u64,
        };
        let side = match fold.strategy.strategy(&market) {
            Decision::EnterLong => 1.0,
            Decision::EnterShort => -1.0,
            _ => continue,
        };
        if !row.price.is_finite() || row.price <= 0.0 {
            return Err(format!("invalid state-space execution_price at row {entry_index}").into());
        }
        let target_fraction = stop_fraction * 10.0;
        let target = row.price * (1.0 + side * target_fraction);
        let stop = row.price * (1.0 - side * stop_fraction);
        let session_end = *session_ends
            .get(&row.session_id)
            .ok_or("state-space candidate has no session end")?;
        let exit_limit = entry_index
            .saturating_add(settings.trade.label_horizon_seconds as usize)
            .min(session_end.saturating_sub(1));
        if exit_limit <= entry_index {
            continue;
        }
        let mut exit_index = exit_limit;
        for (future_index, future) in rows
            .iter()
            .enumerate()
            .take(exit_limit + 1)
            .skip(entry_index + 1)
        {
            let hit_target = if side > 0.0 {
                future.price >= target
            } else {
                future.price <= target
            };
            let hit_stop = if side > 0.0 {
                future.price <= stop
            } else {
                future.price >= stop
            };
            if hit_target || hit_stop {
                exit_index = future_index;
                break;
            }
        }
        trades.push(ExecutedTrade {
            entry_index,
            exit_index,
            side,
            risk_fraction: stop_fraction,
        });
        let duration_seconds = rows[exit_index]
            .timestamp_ms
            .saturating_sub(row.timestamp_ms)
            .max(0);
        next_available_ms = candidate_time_ms
            .saturating_add(duration_seconds)
            .saturating_add(1_000);
    }

    let first_index = rows.partition_point(|row| row.timestamp_ms < fold.start_ms);
    let last_candidate_index = candidates
        .iter()
        .filter(|(timestamp_ms, _)| fold.start_ms <= *timestamp_ms && *timestamp_ms <= fold.end_ms)
        .map(|(_, index)| *index)
        .max()
        .unwrap_or(first_index);
    let last_index = trades
        .iter()
        .map(|trade| trade.exit_index)
        .max()
        .unwrap_or(last_candidate_index)
        .max(last_candidate_index);
    if last_index <= first_index {
        return Err(format!(
            "fold {} has fewer than two state-space prices",
            fold_index + 1
        )
        .into());
    }

    let fee_rate = fee_bps / 10_000.0;
    let mut equity = starting_capital;
    let mut peak = starting_capital;
    let mut max_drawdown = 0.0_f64;
    let mut daily_returns: Vec<f64> = Vec::new();
    let mut day_start_equity = starting_capital;
    let mut current_day = rows[first_index].timestamp_ms.div_euclid(86_400_000);
    let mut trade_returns = Vec::with_capacity(trades.len());
    for trade in &trades {
        let entry_price = rows[trade.entry_index].price;
        let exit_price = rows[trade.exit_index].price;
        let price_return = checked_relative_return(exit_price, entry_price, "trade price")?;
        if !trade.risk_fraction.is_finite() || trade.risk_fraction <= 0.0 {
            return Err("trade risk fraction must be positive and finite".into());
        }
        let net_return = trade.side * price_return - 2.0 * fee_rate;
        trade_returns.push(net_return / trade.risk_fraction);
    }
    let mut active_side = 0.0;
    let mut trade_cursor = 0;
    let mut previous_price = rows[first_index].price;
    if !previous_price.is_finite() || previous_price <= 0.0 {
        return Err(format!("invalid state-space price at row {first_index}").into());
    }
    for index in first_index + 1..=last_index {
        let day = rows[index].timestamp_ms.div_euclid(86_400_000);
        if day != current_day {
            daily_returns.push(checked_relative_return(
                equity,
                day_start_equity,
                "daily equity",
            )?);
            day_start_equity = equity;
            current_day = day;
        }
        let mut current_side = active_side;
        if trade_cursor < trades.len() && trades[trade_cursor].entry_index == index {
            current_side = trades[trade_cursor].side;
        }
        if trade_cursor < trades.len() && trades[trade_cursor].exit_index == index {
            current_side = 0.0;
        }
        let price = rows[index].price;
        if !price.is_finite() || price <= 0.0 {
            return Err(format!("invalid state-space price at row {index}").into());
        }
        let asset_return = if active_side != 0.0 {
            active_side * checked_relative_return(price, previous_price, "market price")?
        } else {
            0.0
        };
        let turnover = (current_side - active_side).abs();
        let portfolio_return = (asset_return - turnover * fee_rate).max(-0.999_999);
        equity *= 1.0 + portfolio_return;
        peak = peak.max(equity);
        max_drawdown = max_drawdown.max((peak - equity) / peak);
        previous_price = price;
        active_side = current_side;
        if trade_cursor < trades.len() && trades[trade_cursor].exit_index == index {
            trade_cursor += 1;
        }
    }
    if active_side != 0.0 {
        equity *= 1.0 - fee_rate;
    }
    daily_returns.push(checked_relative_return(
        equity,
        day_start_equity,
        "daily equity",
    )?);
    let downside_square_sum: f64 = daily_returns
        .iter()
        .map(|daily_return| daily_return.min(0.0).powi(2))
        .sum();
    let mean_return = daily_returns.iter().sum::<f64>() / daily_returns.len().max(1) as f64;
    let downside_deviation = (downside_square_sum / daily_returns.len().max(1) as f64).sqrt();
    let sortino = if downside_deviation > 0.0 {
        mean_return / downside_deviation * periods_per_year.sqrt()
    } else if mean_return > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };
    let expectancy = if trade_returns.is_empty() {
        0.0
    } else {
        trade_returns.iter().sum::<f64>() / trade_returns.len() as f64
    };
    Ok(PathMetrics {
        cumulative_return: checked_relative_return(equity, starting_capital, "starting capital")?,
        expectancy_per_trade: expectancy,
        max_drawdown,
        sortino,
        trades: trade_returns.len(),
    })
}

fn checked_relative_return(
    value: f64,
    base: f64,
    label: &str,
) -> Result<f64, Box<dyn std::error::Error>> {
    if !value.is_finite() || value <= 0.0 || !base.is_finite() || base <= 0.0 {
        return Err(
            format!("{label} numerator and denominator must be positive and finite").into(),
        );
    }
    let result = value / base - 1.0;
    if !result.is_finite() {
        return Err(format!("{label} return is not finite").into());
    }
    Ok(result)
}

fn run_state_space(
    path: &PathBuf,
    models: &[FoldModel],
    settings: &Settings,
) -> Result<(), Box<dyn std::error::Error>> {
    let rows = read_state_space(path)?;
    let candidates = research_candidates(&rows, settings);
    if models
        .iter()
        .any(|model| model.expected_train_rows.is_some())
    {
        let purge_window_seconds = settings
            .trade
            .label_horizon_seconds
            .checked_add(settings.trade.embargo_seconds)
            .and_then(|seconds| i64::try_from(seconds).ok())
            .and_then(|seconds| seconds.checked_mul(1_000))
            .ok_or("walk-forward purge window overflows milliseconds")?;
        let test_rows = models
            .first()
            .and_then(|model| model.expected_test_rows)
            .ok_or("fold catalog must include test_rows to validate purged splits")?;
        if models
            .iter()
            .any(|model| model.expected_test_rows != Some(test_rows))
        {
            return Err("state-space purged WF requires equal test_rows per fold".into());
        }
        let initial_train = (candidates.len() as f64 * 0.35) as usize;
        let available_test = candidates
            .len()
            .saturating_sub(initial_train)
            .saturating_sub(test_rows);
        if available_test == 0 {
            return Err("state-space data is too narrow for catalogued walk-forward folds".into());
        }
        let step = available_test / models.len();
        for (fold_index, model) in models.iter().enumerate() {
            let start = initial_train + fold_index * step;
            let end = start + test_rows;
            let test = candidates
                .get(start..end)
                .ok_or("state-space data does not contain the catalogued test split")?;
            if test.first().map(|candidate| candidate.0) != Some(model.start_ms)
                || test.last().map(|candidate| candidate.0) != Some(model.end_ms)
            {
                return Err(format!(
                    "state-space fold {} does not match its chronological split window; fold models may be stale",
                    fold_index + 1
                )
                .into());
            }
            let test_start = test[0].0;
            let purged_train_rows = candidates[..start]
                .iter()
                .filter(|(timestamp_ms, _)| {
                    timestamp_ms.saturating_add(purge_window_seconds) < test_start
                })
                .count();
            if model.expected_train_rows != Some(purged_train_rows) {
                return Err(format!(
                    "state-space fold {} has {} purged training rows; catalog expects {:?}; models and dataset do not match",
                    fold_index + 1,
                    purged_train_rows,
                    model.expected_train_rows
                )
                .into());
            }
        }
    }
    let mut session_ends = BTreeMap::new();
    for (index, row) in rows.iter().enumerate() {
        session_ends.insert(row.session_id, index + 1);
    }
    let starting_capital = std::env::var("UETS_STARTING_CAPITAL")
        .unwrap_or_else(|_| "10000".into())
        .parse::<f64>()?;
    let fee_bps = std::env::var("UETS_FEE_BPS")
        .unwrap_or_else(|_| "4".into())
        .parse::<f64>()?;
    let periods_per_year = std::env::var("UETS_PERIODS_PER_YEAR")
        .unwrap_or_else(|_| "252".into())
        .parse::<f64>()?;
    if !starting_capital.is_finite()
        || starting_capital <= 0.0
        || !fee_bps.is_finite()
        || fee_bps < 0.0
        || !periods_per_year.is_finite()
        || periods_per_year <= 0.0
    {
        return Err("invalid state-space playback capital, fees, or annualization periods".into());
    }
    for (index, model) in models.iter().enumerate() {
        let metrics = evaluate_state_space_fold(
            &rows,
            &candidates,
            &session_ends,
            model,
            index,
            settings,
            starting_capital,
            fee_bps,
            periods_per_year,
        )?;
        println!("{}", serde_json::json!({
            "fold": index + 1,
            "cumulative_return": metrics.cumulative_return,
            "expectancy_per_trade": metrics.expectancy_per_trade,
            "max_drawdown": metrics.max_drawdown,
            "sortino": metrics.sortino,
            "trades": metrics.trades,
        }));
    }
    Ok(())
}

fn load_matched_parquet(
    path: &Path,
) -> Result<Vec<(i64, u64, MergedRow)>, Box<dyn std::error::Error>> {
    let file = File::open(path)?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let mut reader = builder.with_batch_size(65_536).build()?;
    let mut rows = Vec::new();

    for batch in &mut reader {
        rows.extend(decode_matched_batch(&batch?)?);
    }
    Ok(rows)
}

fn decode_matched_batch(
    batch: &RecordBatch,
) -> Result<Vec<(i64, u64, MergedRow)>, std::io::Error> {
    let timestamps = required_i64(batch, "timestamp")?;
    let sequences = required_u64(batch, "event_sequence")?;
    let event_types = required_array(batch, "event_type")?;
    let bid_prices = required_f64(batch, "book_state__best_bid_price")?;
    let bid_quantities = required_f64(batch, "book_state__best_bid_qty")?;
    let ask_prices = required_f64(batch, "book_state__best_ask_price")?;
    let ask_quantities = required_f64(batch, "book_state__best_ask_qty")?;
    let trade_ids = required_i64(batch, "agg__agg_trade_id")?;
    let trade_prices = required_f64(batch, "agg__price")?;
    let trade_quantities = required_f64(batch, "agg__quantity")?;
    let buyer_makers = required_bool(batch, "agg__is_buyer_maker")?;
    let level_columns = (2..=20)
        .map(|level| {
            Ok((
                required_f64(batch, &format!("book_state__bid_price_{level}"))?,
                required_f64(batch, &format!("book_state__bid_qty_{level}"))?,
                required_f64(batch, &format!("book_state__ask_price_{level}"))?,
                required_f64(batch, &format!("book_state__ask_qty_{level}"))?,
            ))
        })
        .collect::<Result<Vec<_>, std::io::Error>>()?;

    let mut rows = Vec::with_capacity(batch.num_rows());
    for index in 0..batch.num_rows() {
        if timestamps.is_null(index) || sequences.is_null(index) {
            return Err(invalid_data(
                "matched row has a null timestamp or event_sequence",
            ));
        }
        let timestamp_ns = timestamps.value(index);
        if timestamp_ns < 0 {
            return Err(invalid_data("matched row has a negative timestamp"));
        }
        let raw_event_type = string_value(event_types, index)?;
        let event_type = match raw_event_type.as_str() {
            "LOB" => EventType::Lob,
            "TRADE" => EventType::Trade,
            "BOOKDEPTH" => EventType::Depth,
            other => {
                return Err(invalid_data(format!(
                    "unsupported matched event_type {other:?}"
                )));
            }
        };
        let row = MergedRow {
            timestamp_ms: timestamp_ns.div_euclid(1_000_000),
            event_type: Some(event_type),
            event_type_raw: raw_event_type,
            best_bid_price: optional_f64(bid_prices, index),
            best_bid_qty: optional_f64(bid_quantities, index),
            best_ask_price: optional_f64(ask_prices, index),
            best_ask_qty: optional_f64(ask_quantities, index),
            agg_trade_id: optional_i64(trade_ids, index),
            trade_price: optional_f64(trade_prices, index),
            trade_qty: optional_f64(trade_quantities, index),
            is_buyer_maker: optional_bool(buyer_makers, index),
            levels: level_columns
                .iter()
                .map(|(bid_price, bid_qty, ask_price, ask_qty)| BookLevel {
                    bid_price: optional_f64(bid_price, index),
                    bid_qty: optional_f64(bid_qty, index),
                    ask_price: optional_f64(ask_price, index),
                    ask_qty: optional_f64(ask_qty, index),
                })
                .collect(),
            ..MergedRow::default()
        };
        rows.push((timestamp_ns, sequences.value(index), row));
    }
    Ok(rows)
}

fn required_array<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a dyn Array, std::io::Error> {
    batch
        .column_by_name(name)
        .map(|column| column.as_ref())
        .ok_or_else(|| invalid_data(format!("matched Parquet is missing column {name:?}")))
}

fn required_f64<'a>(
    batch: &'a RecordBatch,
    name: &str,
) -> Result<&'a Float64Array, std::io::Error> {
    required_array(batch, name)?
        .as_any()
        .downcast_ref::<Float64Array>()
        .ok_or_else(|| invalid_data(format!("matched column {name:?} must be Float64")))
}

fn required_i64<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a Int64Array, std::io::Error> {
    required_array(batch, name)?
        .as_any()
        .downcast_ref::<Int64Array>()
        .ok_or_else(|| invalid_data(format!("matched column {name:?} must be Int64")))
}

fn required_u64<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a UInt64Array, std::io::Error> {
    required_array(batch, name)?
        .as_any()
        .downcast_ref::<UInt64Array>()
        .ok_or_else(|| invalid_data(format!("matched column {name:?} must be UInt64")))
}

fn required_bool<'a>(
    batch: &'a RecordBatch,
    name: &str,
) -> Result<&'a BooleanArray, std::io::Error> {
    required_array(batch, name)?
        .as_any()
        .downcast_ref::<BooleanArray>()
        .ok_or_else(|| invalid_data(format!("matched column {name:?} must be Boolean")))
}

fn string_value(array: &dyn Array, index: usize) -> Result<String, std::io::Error> {
    if let Some(values) = array.as_any().downcast_ref::<StringArray>() {
        return if values.is_null(index) {
            Err(invalid_data("matched row has a null event_type"))
        } else {
            Ok(values.value(index).to_string())
        };
    }
    if let Some(values) = array.as_any().downcast_ref::<LargeStringArray>() {
        return if values.is_null(index) {
            Err(invalid_data("matched row has a null event_type"))
        } else {
            Ok(values.value(index).to_string())
        };
    }
    Err(invalid_data(
        "matched column \"event_type\" must be String or LargeString",
    ))
}

fn optional_f64(array: &Float64Array, index: usize) -> Option<f64> {
    (!array.is_null(index)).then(|| array.value(index))
}

fn optional_i64(array: &Int64Array, index: usize) -> Option<i64> {
    (!array.is_null(index)).then(|| array.value(index))
}

fn optional_bool(array: &BooleanArray, index: usize) -> Option<bool> {
    (!array.is_null(index)).then(|| array.value(index))
}

fn invalid_data(message: impl Into<String>) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidData, message.into())
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mut current_symbol = std::env::var("PARITY_SYMBOL")
        .ok()
        .filter(|value| !value.is_empty())
        .map(|value| value.to_ascii_uppercase());
    let mut files: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
    let mut state_space_path = None;
    let mut fold_specs: Vec<FoldSpec> = Vec::new();
    let mut single_model: Option<PathBuf> = None;
    let mut matched_root = std::env::var("PARITY_DATA_PATH")
        .ok()
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    let mut tag = std::env::var("PARITY_TAG")
        .ok()
        .filter(|value| !value.is_empty());
    let mut output_path = std::env::var("PARITY_RUST_OUT")
        .ok()
        .filter(|value| !value.is_empty())
        .map(PathBuf::from);
    let mut is_matched_input = false;
    while let Some(argument) = args.next() {
        match argument.as_str() {
            "--state-space" => {
                state_space_path = Some(PathBuf::from(
                    args.next().ok_or("--state-space requires a Parquet path")?,
                ));
            }
            "--matched-root" => {
                matched_root = Some(PathBuf::from(
                    args.next().ok_or("--matched-root requires a directory")?,
                ));
            }
            "--tag" => {
                tag = Some(args.next().ok_or("--tag requires a tag")?);
            }
            "--output" => {
                output_path = Some(PathBuf::from(
                    args.next().ok_or("--output requires a JSONL path")?,
                ));
            }
            "--model" => {
                single_model = Some(PathBuf::from(
                    args.next()
                        .ok_or("--model requires a LightGBM model path")?,
                ));
            }
            "--symbol" => {
                let symbol = args.next().ok_or("--symbol requires a symbol")?;
                current_symbol = Some(symbol.to_ascii_uppercase());
            }
            "--file" => {
                let path = args.next().ok_or("--file requires a Parquet path")?;
                let symbol = current_symbol
                    .as_ref()
                    .ok_or("--symbol must precede each --file group")?;
                files
                    .entry(symbol.clone())
                    .or_default()
                    .push(PathBuf::from(path));
            }
            "--fold-model" => {
                let start_ms = args
                    .next()
                    .ok_or("--fold-model requires START_MS END_MS MODEL_PATH")?
                    .parse::<i64>()?;
                let end_ms = args
                    .next()
                    .ok_or("--fold-model requires START_MS END_MS MODEL_PATH")?
                    .parse::<i64>()?;
                let model_path = args
                    .next()
                    .ok_or("--fold-model requires START_MS END_MS MODEL_PATH")?;
                if start_ms > end_ms {
                    return Err(
                        format!("invalid fold model interval: {start_ms} > {end_ms}").into(),
                    );
                }
                fold_specs.push(FoldSpec {
                    start_ms,
                    end_ms,
                    model_path: PathBuf::from(model_path),
                    expected_test_rows: None,
                    expected_train_rows: None,
                });
            }
            "--fold-test-rows" => {
                let expected = args.next().ok_or("--fold-test-rows requires a count")?;
                let last_fold = fold_specs
                    .last_mut()
                    .ok_or("--fold-test-rows must follow --fold-model")?;
                last_fold.expected_test_rows = Some(expected.parse::<usize>()?);
            }
            "--fold-train-rows" => {
                let expected = args.next().ok_or("--fold-train-rows requires a count")?;
                let last_fold = fold_specs
                    .last_mut()
                    .ok_or("--fold-train-rows must follow --fold-model")?;
                last_fold.expected_train_rows = Some(expected.parse::<usize>()?);
            }
            other => return Err(format!("unknown argument {other:?}").into()),
        }
    }
    if let Some(model_path) = single_model {
        if !fold_specs.is_empty() {
            return Err("--model cannot be combined with --fold-model".into());
        }
        fold_specs.push(FoldSpec {
            start_ms: i64::MIN,
            end_ms: i64::MAX,
            model_path,
            expected_test_rows: None,
            expected_train_rows: None,
        });
    }
    if let Some(root) = matched_root {
        is_matched_input = true;
        if state_space_path.is_some() {
            return Err("--matched-root cannot be combined with --state-space".into());
        }
        if !files.is_empty() {
            return Err("--matched-root cannot be combined with --file".into());
        }
        let symbol = current_symbol
            .as_ref()
            .ok_or("--symbol or PARITY_SYMBOL is required with --matched-root")?;
        let symbol_dir = if root
            .file_name()
            .is_some_and(|name| name.to_string_lossy().eq_ignore_ascii_case(symbol))
        {
            root
        } else {
            root.join(symbol)
        };
        let entries = fs::read_dir(&symbol_dir)
            .map_err(|error| format!("read matched directory {}: {error}", symbol_dir.display()))?;
        let mut matched_files = Vec::new();
        for entry in entries {
            let path = entry
                .map_err(|error| format!("read entry under {}: {error}", symbol_dir.display()))?
                .path();
            let matches = path.is_file()
                && path.file_name().is_some_and(|name| {
                    let name = name.to_string_lossy();
                    name.starts_with("merged_")
                        && name.ends_with(".parquet")
                        && tag.as_ref().is_none_or(|value| name.contains(value))
                });
            if matches {
                matched_files.push(path);
            }
        }
        matched_files.sort();
        if matched_files.is_empty() {
            return Err(format!(
                "no merged_*.parquet files for symbol {symbol:?}, tag {tag:?} under {}",
                symbol_dir.display()
            )
            .into());
        }
        files.insert(symbol.clone(), matched_files);
    }
    if fold_specs.is_empty() {
        return Err("provide a purged --fold-model or an explicit parity --model".into());
    }
    if state_space_path.is_none() && files.is_empty() {
        return Err("usage: playback_ofmr (--state-space PATH | --symbol SYMBOL --file PATH [--file PATH ...]) --fold-model START_MS END_MS MODEL_PATH [...]".into());
    }
    if state_space_path.is_some() && !files.is_empty() {
        return Err(
            "choose either --state-space or CryptoL2 --symbol/--file input, not both".into(),
        );
    }
    if state_space_path.is_some() && output_path.is_some() {
        return Err("--output is supported only for raw matched input".into());
    }
    fold_specs.sort_by_key(|fold| fold.start_ms);
    for pair in fold_specs.windows(2) {
        if pair[1].start_ms <= pair[0].end_ms {
            return Err(format!(
                "walk-forward model windows overlap: {}..{} and {}..{}",
                pair[0].start_ms, pair[0].end_ms, pair[1].start_ms, pair[1].end_ms
            )
            .into());
        }
    }

    let settings = Settings::try_load().map_err(|error| format!("load OFMR settings: {error}"))?;
    let mut models = Vec::with_capacity(fold_specs.len());
    for fold in fold_specs {
        let mut fold_settings = settings.clone();
        fold_settings.model.path = fold.model_path.to_string_lossy().into_owned();
        let strategy = OfmrStrategy::try_with_settings(fold_settings).map_err(|error| {
            format!(
                "load purged fold model {}: {error}",
                fold.model_path.display()
            )
        })?;
        models.push(FoldModel {
            start_ms: fold.start_ms,
            end_ms: fold.end_ms,
            strategy,
            expected_test_rows: fold.expected_test_rows,
            expected_train_rows: fold.expected_train_rows,
        });
    }
    if let Some(path) = state_space_path {
        return run_state_space(&path, &models, &settings);
    }
    let emit_stdout = output_path.is_none();
    let parity_mode = !emit_stdout;
    let mut parity_output = if let Some(path) = output_path {
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent)?;
        }
        Some(BufWriter::new(File::create(&path)?))
    } else {
        None
    };

    for (symbol, paths) in files {
        let rows = if is_matched_input {
            let mut ordered = Vec::new();
            for path in paths {
                ordered.extend(load_matched_parquet(&path)?);
            }
            ordered.sort_by_key(|(timestamp_ns, sequence, _)| (*timestamp_ns, *sequence));
            ordered
                .into_iter()
                .map(|(_, _, row)| row)
                .collect::<Vec<_>>()
        } else {
            let mut rows = Vec::new();
            for path in paths {
                rows.extend(load_merged_parquet(&path, &symbol)?);
            }
            prepare_playback(rows, &symbol).rows
        };
        let rows = if parity_mode && is_matched_input {
            densify_seconds(rows)
        } else {
            rows
        };
        let mut features = OfmrFeatures::with_settings(settings.clone());
        if parity_mode && is_matched_input {
            if let Some(last_orderbook_time_ms) = rows
                .iter()
                .filter(|row| row.event_type == Some(EventType::Lob))
                .map(|row| row.timestamp_ms)
                .max()
            {
                features.set_terminal_orderbook_time_ms(last_orderbook_time_ms);
            }
        }
        let mut position = Position::Flat;
        let mut last_reported_position = Position::Flat;
        let mut parity_state = ParityTradeState::default();
        let mut barriers: Option<ActiveBarriers> = None;
        let mut active_fold: Option<usize> = None;
        let mut entry_timestamp_ms: Option<i64> = None;
        let mut last_bid_price = None;
        let mut last_bid_amount = None;
        let mut last_ask_price = None;
        let mut last_ask_amount = None;
        let mut last_trade_price = None;
        let mut current_second = None;
        let mut bar_features: Option<FeatureRow> = None;
        let mut bar_mid = 0.0;
        let mut bar_exit_price: Option<f64> = None;

        for row in &rows {
            if row.event_type == Some(EventType::Lob) {
                if row.best_bid_price.is_some() {
                    last_bid_price = row.best_bid_price;
                }
                if row.best_bid_qty.is_some() {
                    last_bid_amount = row.best_bid_qty;
                }
                if row.best_ask_price.is_some() {
                    last_ask_price = row.best_ask_price;
                }
                if row.best_ask_qty.is_some() {
                    last_ask_amount = row.best_ask_qty;
                }
            }

            let second = row.timestamp_ms.div_euclid(1_000);
            if current_second.is_some_and(|previous| previous != second) {
                let bar_second =
                    current_second.ok_or("previous bar timestamp missing while closing a bar")?;
                if let (Some(computed), Some(fold_index)) = (
                    bar_features.take(),
                    current_second.and_then(|ms| fold_at(&models, ms * 1_000)),
                ) && features_ready(&computed)
                {
                    if active_fold != Some(fold_index) {
                        position = Position::Flat;
                        parity_state.position = Position::Flat;
                        parity_state.entry_price = 0.0;
                        parity_state.entry_timestamp_ms = 0;
                        barriers = None;
                        entry_timestamp_ms = None;
                        active_fold = Some(fold_index);
                    }
                    let report_price = if parity_mode {
                        last_trade_price.unwrap_or(bar_mid)
                    } else {
                        bar_exit_price.unwrap_or(bar_mid)
                    };
                    let (action, risk) = if parity_mode {
                        let (action, risk) = parity_update(
                            &models[fold_index].strategy,
                            &mut parity_state,
                            &computed,
                            bar_second * 1_000,
                            report_price,
                            &settings,
                        );
                        position = parity_state.position;
                        (action, risk)
                    } else {
                        let state = MarketState {
                            features: computed.clone(),
                            position,
                            sequence: second as u64,
                        };
                        let decision = if bar_exit_price.is_none() {
                            models[fold_index].strategy.strategy(&state)
                        } else {
                            Decision::Hold
                        };
                        let (stop_fraction, target_fraction) =
                            execution_barrier_fractions_from_features(&computed, &settings);
                        let entry_allowed = computed
                            .get("Column_5")
                            .is_some_and(|rsi| rsi < settings.trade.rsi_filter_threshold);
                        let barrier_allowed = (settings.trade.min_barrier_pct
                            ..=settings.trade.max_barrier_pct)
                            .contains(&stop_fraction);
                        match (position, decision) {
                            (Position::Flat, Decision::EnterLong)
                                if entry_allowed && barrier_allowed =>
                            {
                                position = Position::Long;
                                entry_timestamp_ms = Some(bar_second * 1_000);
                                barriers = Some(ActiveBarriers::new(
                                    bar_mid,
                                    position,
                                    stop_fraction,
                                    target_fraction,
                                ));
                            }
                            (Position::Flat, Decision::EnterShort)
                                if entry_allowed && barrier_allowed =>
                            {
                                position = Position::Short;
                                entry_timestamp_ms = Some(bar_second * 1_000);
                                barriers = Some(ActiveBarriers::new(
                                    bar_mid,
                                    position,
                                    stop_fraction,
                                    target_fraction,
                                ));
                            }
                            (Position::Long | Position::Short, Decision::Exit) => {
                                position = Position::Flat;
                                barriers = None;
                                entry_timestamp_ms = None;
                            }
                            _ => {}
                        }
                        (
                            transition_code(last_reported_position, position),
                            barriers.map_or(0.0, |active| active.risk_fraction),
                        )
                    };
                    let side = match position {
                        Position::Flat => 0,
                        Position::Long => 1,
                        Position::Short => -1,
                    };
                    if emit_stdout {
                        println!("{}", serde_json::json!({
                            "symbol": symbol,
                            "fold": fold_index + 1,
                            "timestamp_ms": bar_second * 1_000,
                            "price": report_price,
                            "position": side,
                            "risk_fraction": risk,
                        }));
                    }
                    if let Some(writer) = parity_output.as_mut() {
                        write_parity_row(
                            writer,
                            bar_second * 1_000,
                            report_price,
                            action,
                            side,
                            risk,
                            &computed,
                        )?;
                    }
                    last_reported_position = position;
                } else {
                    position = Position::Flat;
                    parity_state.position = Position::Flat;
                    parity_state.entry_price = 0.0;
                    parity_state.entry_timestamp_ms = 0;
                    barriers = None;
                    active_fold = None;
                    entry_timestamp_ms = None;
                }
                bar_exit_price = None;
            }
            current_second = Some(second);
            if let Some(price) = row.trade_price {
                last_trade_price = Some(price);
            }

            let mut raw = FeatureRow::new();
            raw.insert("event_time_ms", row.timestamp_ms as f64);
            raw.insert(
                "is_lob_event",
                if row.event_type == Some(EventType::Lob) {
                    1.0
                } else {
                    0.0
                },
            );
            if let Some(value) = last_bid_price {
                raw.insert("bid_price", value);
            }
            if let Some(value) = last_bid_amount {
                raw.insert("bid_amount", value);
            }
            if let Some(value) = last_ask_price {
                raw.insert("ask_price", value);
            }
            if let Some(value) = last_ask_amount {
                raw.insert("ask_amount", value);
            }
            if let Some(value) = row.trade_price {
                raw.insert("price", value);
            }
            if let Some(value) = row.trade_qty {
                raw.insert("amount", value);
            }
            if let Some(value) = row.is_buyer_maker {
                raw.insert("is_buyer_maker", if value { 1.0 } else { 0.0 });
            }
            let computed = features.compute_features(&raw).map_err(|error| {
                format!("OFMR feature computation failed for {symbol}: {error}")
            })?;
            let Some((bid, ask)) = last_bid_price.zip(last_ask_price) else {
                continue;
            };
            let mid = (bid + ask) / 2.0;
            if !mid.is_finite() || mid <= 0.0 {
                return Err(format!(
                    "invalid CryptoL2 mid price for {symbol} at {}",
                    row.timestamp_ms
                )
                .into());
            }
            bar_mid = mid;
            bar_features = Some(computed);

            if let Some(fold_index) = fold_at(&models, row.timestamp_ms) {
                if active_fold != Some(fold_index) {
                    position = Position::Flat;
                    parity_state.position = Position::Flat;
                    parity_state.entry_price = 0.0;
                    parity_state.entry_timestamp_ms = 0;
                    barriers = None;
                    entry_timestamp_ms = None;
                    active_fold = Some(fold_index);
                }
                if !parity_mode {
                    let price = row.trade_price.unwrap_or(mid);
                    let barrier_hit = barriers.is_some_and(|active| active.hit(price));
                    let horizon_hit = entry_timestamp_ms.is_some_and(|entry_ms| {
                        row.timestamp_ms.saturating_sub(entry_ms)
                            >= settings.trade.label_horizon_seconds as i64 * 1_000
                    });
                    if barrier_hit || horizon_hit {
                        position = Position::Flat;
                        barriers = None;
                        entry_timestamp_ms = None;
                        bar_exit_price = Some(price);
                    }
                }
            } else {
                position = Position::Flat;
                parity_state.position = Position::Flat;
                parity_state.entry_price = 0.0;
                parity_state.entry_timestamp_ms = 0;
                barriers = None;
                active_fold = None;
                entry_timestamp_ms = None;
                bar_exit_price = None;
            }
        }
        if let (Some(computed), Some(second), Some(fold_index)) = (
            bar_features,
            current_second,
            current_second.and_then(|ms| fold_at(&models, ms * 1_000)),
        ) && features_ready(&computed)
        {
            if active_fold != Some(fold_index) {
                position = Position::Flat;
                parity_state.position = Position::Flat;
                parity_state.entry_price = 0.0;
                parity_state.entry_timestamp_ms = 0;
                barriers = None;
            }
            let report_price = if parity_mode {
                last_trade_price.unwrap_or(bar_mid)
            } else {
                bar_exit_price.or(last_trade_price).unwrap_or(bar_mid)
            };
            let (action, risk) = if parity_mode {
                let (action, risk) = parity_update(
                    &models[fold_index].strategy,
                    &mut parity_state,
                    &computed,
                    second * 1_000,
                    report_price,
                    &settings,
                );
                position = parity_state.position;
                (action, risk)
            } else {
                let state = MarketState {
                    features: computed.clone(),
                    position,
                    sequence: second as u64,
                };
                let decision = if bar_exit_price.is_none() {
                    models[fold_index].strategy.strategy(&state)
                } else {
                    Decision::Hold
                };
                let entry_allowed = computed
                    .get("Column_5")
                    .is_some_and(|rsi| rsi < settings.trade.rsi_filter_threshold);
                let (stop_fraction, target_fraction) =
                    execution_barrier_fractions_from_features(&computed, &settings);
                let barrier_allowed = (settings.trade.min_barrier_pct
                    ..=settings.trade.max_barrier_pct)
                    .contains(&stop_fraction);
                match (position, decision) {
                    (Position::Flat, Decision::EnterLong) if entry_allowed && barrier_allowed => {
                        position = Position::Long;
                        barriers = Some(ActiveBarriers::new(
                            bar_mid,
                            position,
                            stop_fraction,
                            target_fraction,
                        ));
                    }
                    (Position::Flat, Decision::EnterShort) if entry_allowed && barrier_allowed => {
                        position = Position::Short;
                        barriers = Some(ActiveBarriers::new(
                            bar_mid,
                            position,
                            stop_fraction,
                            target_fraction,
                        ));
                    }
                    (Position::Long | Position::Short, Decision::Exit) => {
                        position = Position::Flat;
                        barriers = None;
                    }
                    _ => {}
                }
                (
                    transition_code(last_reported_position, position),
                    barriers.map_or(0.0, |active| active.risk_fraction),
                )
            };
            let side = match position {
                Position::Flat => 0,
                Position::Long => 1,
                Position::Short => -1,
            };
            if emit_stdout {
                println!("{}", serde_json::json!({
                    "symbol": symbol,
                    "fold": fold_index + 1,
                    "timestamp_ms": second * 1_000,
                    "price": report_price,
                    "position": side,
                    "risk_fraction": risk,
                }));
            }
            if let Some(writer) = parity_output.as_mut() {
                write_parity_row(
                    writer,
                    second * 1_000,
                    report_price,
                    action,
                    side,
                    risk,
                    &computed,
                )?;
            }
        }
    }
    if let Some(writer) = parity_output.as_mut() {
        writer.flush()?;
    }
    Ok(())
}

fn transition_code(previous: Position, current: Position) -> i32 {
    match (previous, current) {
        (Position::Flat, Position::Long) => 1,
        (Position::Flat, Position::Short) => -1,
        (Position::Long | Position::Short, Position::Flat) => 2,
        _ => 0,
    }
}

fn features_ready(features: &FeatureRow) -> bool {
    (0..15).all(|index| {
        features
            .get(&format!("Column_{index}"))
            .is_some_and(f64::is_finite)
    })
}

fn densify_seconds(rows: Vec<MergedRow>) -> Vec<MergedRow> {
    let mut dense = Vec::with_capacity(rows.len());
    let mut previous_second: Option<i64> = None;
    for row in rows {
        let second = row.timestamp_ms.div_euclid(1_000);
        if let Some(previous) = previous_second {
            for missing_second in previous.saturating_add(1)..second {
                dense.push(MergedRow {
                    timestamp_ms: missing_second.saturating_mul(1_000),
                    ..MergedRow::default()
                });
            }
        }
        dense.push(row);
        previous_second = Some(second);
    }
    dense
}

fn write_parity_row(
    writer: &mut BufWriter<File>,
    timestamp_ms: i64,
    price: f64,
    decision: i32,
    position: i32,
    risk_fraction: f64,
    features: &FeatureRow,
) -> Result<(), std::io::Error> {
    let mut row = serde_json::json!({
        "timestamp_ms": timestamp_ms,
        "price": price,
        "decision": decision,
        "position": position,
        "risk_fraction": risk_fraction,
    });
    for index in 0..15 {
        let value = features.get(&format!("Column_{index}")).unwrap_or(0.0);
        row.as_object_mut()
            .expect("parity row is a JSON object")
            .insert(format!("Column_{index}"), serde_json::json!(value));
    }
    serde_json::to_writer(&mut *writer, &row).map_err(std::io::Error::other)?;
    writer.write_all(b"\n")
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("OFMR CryptoL2 playback failed: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{ArrayRef, StringArray};
    use arrow::datatypes::{DataType, Field, Schema};
    use std::sync::Arc;

    #[test]
    fn matched_rows_preserve_all_twenty_book_levels() {
        let mut fields = Vec::new();
        let mut columns: Vec<ArrayRef> = Vec::new();
        let mut add_column = |name: String, data_type: DataType, values: ArrayRef| {
            fields.push(Field::new(name, data_type, true));
            columns.push(values);
        };
        add_column(
            "timestamp".into(),
            DataType::Int64,
            Arc::new(Int64Array::from(vec![1_750_000_000_000_000_000_i64])),
        );
        add_column(
            "event_sequence".into(),
            DataType::UInt64,
            Arc::new(UInt64Array::from(vec![0_u64])),
        );
        add_column(
            "event_type".into(),
            DataType::Utf8,
            Arc::new(StringArray::from(vec!["LOB"])),
        );
        for (name, value) in [
            ("book_state__best_bid_price", 100.0),
            ("book_state__best_bid_qty", 1.0),
            ("book_state__best_ask_price", 101.0),
            ("book_state__best_ask_qty", 1.5),
        ] {
            add_column(
                name.into(),
                DataType::Float64,
                Arc::new(Float64Array::from(vec![Some(value)])),
            );
        }
        add_column(
            "agg__agg_trade_id".into(),
            DataType::Int64,
            Arc::new(Int64Array::from(vec![None])),
        );
        add_column(
            "agg__price".into(),
            DataType::Float64,
            Arc::new(Float64Array::from(vec![None])),
        );
        add_column(
            "agg__quantity".into(),
            DataType::Float64,
            Arc::new(Float64Array::from(vec![None])),
        );
        add_column(
            "agg__is_buyer_maker".into(),
            DataType::Boolean,
            Arc::new(BooleanArray::from(vec![None])),
        );
        for level in 2..=20 {
            for (field, value) in [
                ("bid_price", 100.0 - level as f64),
                ("bid_qty", level as f64),
                ("ask_price", 101.0 + level as f64),
                ("ask_qty", level as f64 + 0.5),
            ] {
                add_column(
                    format!("book_state__{field}_{level}"),
                    DataType::Float64,
                    Arc::new(Float64Array::from(vec![Some(value)])),
                );
            }
        }
        let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
        let decoded = decode_matched_batch(&batch).unwrap();

        assert_eq!(decoded.len(), 1);
        let levels = &decoded[0].2.levels;
        assert_eq!(levels.len(), 19);
        assert_eq!(levels[0].bid_price, Some(98.0));
        assert_eq!(levels[0].ask_qty, Some(2.5));
        assert_eq!(levels[18].bid_price, Some(80.0));
        assert_eq!(levels[18].ask_price, Some(121.0));
    }
}
