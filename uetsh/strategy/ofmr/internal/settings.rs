//! OFMR runtime configuration.
//!
//! Loads the bundle's `trade.yaml` instead of silently using hard-coded values. Search order:
//! `OFMR_SETTINGS_PATH`, then the configured UETS package directory.

use serde::Deserialize;
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[derive(Default)]
pub struct Settings {
    pub preset: bool,
    pub model: ModelSettings,
    pub feature: FeatureSettings,
    pub trade: TradeSettings,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelSettings {
    pub path: String,
    pub threshold: f64,
    pub trade_direction: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FeatureSettings {
    /// Macro grid: seconds per higher-timeframe bar. Mirrors research
    /// `BAR_FREQ = f"{timeframe_barrier_secs}s"` (uetsc/strategy/ofmr/trade.yaml).
    pub htf_timeframe_secs: u64,
    /// Micro grid: seconds per lower-timeframe bar. Mirrors research
    /// `micro_barrier_secs` (the 1-second decision grid).
    pub ltf_timeframe_secs: u64,
    pub rsi_14_window: usize,
    pub rsi_2_window: usize,
    pub sma_14_window: usize,
    pub ma_slope_window: usize,
    pub price_roc_window_3: usize,
    pub price_roc_window_5: usize,
    pub rsi_z_window: usize,
    pub deeplob_z_window: usize,
    pub orderflow_z_window: usize,
    pub rsi_roc_window_3: usize,
    pub rsi_roc_window_5: usize,
    pub barrier_vol_bar_window: usize,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TradeSettings {
    pub max_position_usd: f64,
    pub min_order_size: f64,
    pub max_hold_seconds: u64,
    pub label_horizon_seconds: u64,
    pub embargo_seconds: u64,
    pub lockout_seconds: f64,
    pub max_trades_per_hour: u32,
    pub rsi_filter_threshold: f64,
    pub min_barrier_pct: f64,
    pub max_barrier_pct: f64,
    /// Fixed stop-loss width, in basis points of entry price (mirrors
    /// `config.py` `STOP_LOSS_BPS` / `uetsc/strategy/ofmr/trade.yaml`).
    pub stop_loss_bps: f64,
    /// Fixed take-profit width, in basis points of entry price (mirrors
    /// `config.py` `TAKE_PROFIT_BPS` / `uetsc/strategy/ofmr/trade.yaml`).
    pub take_profit_bps: f64,
    pub barrier_multiplier: f64,
    pub rr_ratio: f64,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
struct ResearchSettings {
    model_path: Option<String>,
    confidence_threshold: Option<f64>,
    trade_direction_is_long: Option<bool>,
    micro_barrier_secs: Option<u64>,
    timeframe_barrier_secs: Option<u64>,
    lookahead_seconds: Option<u64>,
    embargo_seconds: Option<u64>,
    barrier_multiplier: Option<f64>,
    rr_ratio: Option<f64>,
    lockout_seconds: Option<f64>,
    max_position_usd: Option<f64>,
    min_order_size: Option<f64>,
    max_trades_per_hour: Option<u32>,
    rsi_filter_threshold: Option<f64>,
    min_barrier_pct: Option<f64>,
    max_barrier_pct: Option<f64>,
    stop_loss_bps: Option<f64>,
    take_profit_bps: Option<f64>,
    rsi_14_window: Option<usize>,
    rsi_2_window: Option<usize>,
    sma_14_window: Option<usize>,
    deeplob_z_window: Option<usize>,
    rsi_z_window: Option<usize>,
    ma_slope_window: Option<usize>,
    price_roc_window_3: Option<usize>,
    price_roc_window_5: Option<usize>,
    rsi_roc_window_3: Option<usize>,
    rsi_roc_window_5: Option<usize>,
    barrier_vol_bar_window: Option<usize>,
    orderflow_z_window: Option<usize>,
}

impl ResearchSettings {
    fn apply(self, settings: &mut Settings) {
        macro_rules! assign {
            ($source:expr, $target:expr) => {
                if let Some(value) = $source {
                    $target = value;
                }
            };
        }
        assign!(self.model_path, settings.model.path);
        assign!(self.confidence_threshold, settings.model.threshold);
        if let Some(is_long) = self.trade_direction_is_long {
            settings.model.trade_direction = if is_long { "long" } else { "short" }.into();
        }
        assign!(self.micro_barrier_secs, settings.feature.ltf_timeframe_secs);
        assign!(
            self.timeframe_barrier_secs,
            settings.feature.htf_timeframe_secs
        );
        assign!(self.lookahead_seconds, settings.trade.label_horizon_seconds);
        assign!(self.embargo_seconds, settings.trade.embargo_seconds);
        assign!(self.timeframe_barrier_secs, settings.trade.max_hold_seconds);
        assign!(self.barrier_multiplier, settings.trade.barrier_multiplier);
        assign!(self.rr_ratio, settings.trade.rr_ratio);
        assign!(self.lockout_seconds, settings.trade.lockout_seconds);
        assign!(self.max_position_usd, settings.trade.max_position_usd);
        assign!(self.min_order_size, settings.trade.min_order_size);
        assign!(self.max_trades_per_hour, settings.trade.max_trades_per_hour);
        assign!(
            self.rsi_filter_threshold,
            settings.trade.rsi_filter_threshold
        );
        assign!(self.min_barrier_pct, settings.trade.min_barrier_pct);
        assign!(self.max_barrier_pct, settings.trade.max_barrier_pct);
        assign!(self.stop_loss_bps, settings.trade.stop_loss_bps);
        assign!(self.take_profit_bps, settings.trade.take_profit_bps);
        assign!(self.rsi_14_window, settings.feature.rsi_14_window);
        assign!(self.rsi_2_window, settings.feature.rsi_2_window);
        assign!(self.sma_14_window, settings.feature.sma_14_window);
        assign!(self.deeplob_z_window, settings.feature.deeplob_z_window);
        assign!(self.rsi_z_window, settings.feature.rsi_z_window);
        assign!(self.ma_slope_window, settings.feature.ma_slope_window);
        assign!(self.price_roc_window_3, settings.feature.price_roc_window_3);
        assign!(self.price_roc_window_5, settings.feature.price_roc_window_5);
        assign!(self.rsi_roc_window_3, settings.feature.rsi_roc_window_3);
        assign!(self.rsi_roc_window_5, settings.feature.rsi_roc_window_5);
        assign!(
            self.barrier_vol_bar_window,
            settings.feature.barrier_vol_bar_window
        );
        assign!(self.orderflow_z_window, settings.feature.orderflow_z_window);
    }
}

impl Default for ModelSettings {
    fn default() -> Self {
        Self {
            path: "uetsh/models/ofmr/trader.txt".into(),
            threshold: 0.25,
            trade_direction: "long".into(),
        }
    }
}
impl Default for FeatureSettings {
    fn default() -> Self {
        Self {
            htf_timeframe_secs: 300,
            ltf_timeframe_secs: 1,
            rsi_14_window: 14,
            rsi_2_window: 2,
            sma_14_window: 14,
            ma_slope_window: 5,
            price_roc_window_3: 3,
            price_roc_window_5: 5,
            rsi_z_window: 20,
            deeplob_z_window: 10,
            orderflow_z_window: 10,
            rsi_roc_window_3: 3,
            rsi_roc_window_5: 5,
            barrier_vol_bar_window: 20,
        }
    }
}
impl Default for TradeSettings {
    fn default() -> Self {
        Self {
            max_position_usd: 10_000.0,
            min_order_size: 0.001,
            max_hold_seconds: 300,
            lockout_seconds: 1000.0,
            label_horizon_seconds: 6000,
            embargo_seconds: 6000,
            max_trades_per_hour: 300,
            rsi_filter_threshold: 30.0,
            min_barrier_pct: 0.00015,
            max_barrier_pct: 0.05,
            stop_loss_bps: 5.0,
            take_profit_bps: 5.0,
            barrier_multiplier: 0.3,
            rr_ratio: 10.0,
        }
    }
}

impl Settings {
    /// Compatibility helper for old call sites. Prefer `try_load()` in runtime startup.
    /// This deliberately fails loudly instead of running a different strategy than configured.
    pub fn load() -> Self {
        Self::try_load().unwrap_or_else(|e| panic!("OFMR settings load failed: {e}"))
    }

    pub fn try_load() -> Result<Self, String> {
        let path = Self::find_path()?;
        let source = fs::read_to_string(&path)
            .map_err(|e| format!("read OFMR settings {}: {e}", path.display()))?;
        let mut settings: Self = serde_yaml::from_str(&source)
            .map_err(|e| format!("parse OFMR settings {}: {e}", path.display()))?;
        if settings.preset {
            let research_path = crate::runtime_paths::workspace_root()
                .join("uetsc")
                .join("strategy")
                .join("ofmr")
                .join("trade.yaml");
            if !research_path.is_file() {
                return Err(format!(
                    "canonical OFMR settings not found: {}",
                    research_path.display()
                ));
            }
            let research_source = fs::read_to_string(&research_path).map_err(|error| {
                format!(
                    "read canonical OFMR settings {}: {error}",
                    research_path.display()
                )
            })?;
            let research: ResearchSettings =
                serde_yaml::from_str(&research_source).map_err(|error| {
                    format!(
                        "parse canonical OFMR settings {}: {error}",
                        research_path.display()
                    )
                })?;
            research.apply(&mut settings);
        }
        if let Ok(value) = std::env::var("UETS_CONFIDENCE_THRESHOLD") {
            if let Ok(parsed) = value.parse::<f64>() {
                settings.model.threshold = parsed;
            }
        }
        if !Path::new(&settings.model.path).is_absolute() {
            settings.model.path = crate::runtime_paths::workspace_root()
                .join(&settings.model.path)
                .display()
                .to_string();
        }
        settings
            .validate()
            .map_err(|e| format!("invalid OFMR settings {}: {e}", path.display()))?;
        eprintln!("[ofmr] loaded settings from {}", path.display());
        Ok(settings)
    }

    fn find_path() -> Result<PathBuf, String> {
        if let Some(value) = std::env::var_os("OFMR_SETTINGS_PATH") {
            let path = PathBuf::from(value);
            if path.is_file() {
                return Ok(path);
            }
            return Err(format!(
                "OFMR_SETTINGS_PATH points to missing file {}",
                path.display()
            ));
        }
        let candidates = [crate::runtime_paths::package_dir()
            .join("strategy")
            .join("ofmr")
            .join("trade.yaml")];
        candidates
            .iter()
            .find(|p| p.is_file())
            .cloned()
            .ok_or_else(|| {
                format!(
                    "OFMR trade.yaml not found; checked: {} (or set OFMR_SETTINGS_PATH)",
                    candidates
                        .iter()
                        .map(|p| p.display().to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.feature.htf_timeframe_secs == 0 {
            return Err("feature.htf_timeframe_secs must be > 0".into());
        }
        if self.feature.ltf_timeframe_secs == 0 {
            return Err("feature.ltf_timeframe_secs must be > 0".into());
        }
        if self.feature.ltf_timeframe_secs > self.feature.htf_timeframe_secs {
            return Err(format!(
                "feature.ltf_timeframe_secs ({}) must be <= feature.htf_timeframe_secs ({})",
                self.feature.ltf_timeframe_secs, self.feature.htf_timeframe_secs
            ));
        }
        let positive_windows = [
            ("feature.rsi_14_window", self.feature.rsi_14_window),
            ("feature.rsi_2_window", self.feature.rsi_2_window),
            ("feature.sma_14_window", self.feature.sma_14_window),
            ("feature.ma_slope_window", self.feature.ma_slope_window),
            (
                "feature.price_roc_window_3",
                self.feature.price_roc_window_3,
            ),
            (
                "feature.price_roc_window_5",
                self.feature.price_roc_window_5,
            ),
            ("feature.rsi_z_window", self.feature.rsi_z_window),
            ("feature.deeplob_z_window", self.feature.deeplob_z_window),
            (
                "feature.orderflow_z_window",
                self.feature.orderflow_z_window,
            ),
            ("feature.rsi_roc_window_3", self.feature.rsi_roc_window_3),
            ("feature.rsi_roc_window_5", self.feature.rsi_roc_window_5),
            (
                "feature.barrier_vol_bar_window",
                self.feature.barrier_vol_bar_window,
            ),
        ];
        for (name, value) in positive_windows {
            if value == 0 {
                return Err(format!("{name} must be > 0"));
            }
        }
        if self.model.path.trim().is_empty() {
            return Err("model.path must not be empty".into());
        }
        if !self.model.threshold.is_finite() || !(0.0..=1.0).contains(&self.model.threshold) {
            return Err("model.threshold must be finite and between 0 and 1".into());
        }
        if !matches!(
            self.model.trade_direction.as_str(),
            "long" | "short" | "both"
        ) {
            return Err("model.trade_direction must be 'long', 'short', or 'both'".into());
        }
        if !self.trade.max_position_usd.is_finite() || self.trade.max_position_usd <= 0.0 {
            return Err("trade.max_position_usd must be positive and finite".into());
        }
        if !self.trade.min_order_size.is_finite() || self.trade.min_order_size <= 0.0 {
            return Err("trade.min_order_size must be positive and finite".into());
        }
        if self.trade.max_hold_seconds == 0 {
            return Err("trade.max_hold_seconds must be > 0".into());
        }
        if !self.trade.barrier_multiplier.is_finite() || self.trade.barrier_multiplier <= 0.0 {
            return Err("trade.barrier_multiplier must be positive and finite".into());
        }
        if !self.trade.rr_ratio.is_finite() || self.trade.rr_ratio <= 0.0 {
            return Err("trade.rr_ratio must be positive and finite".into());
        }
        if !self.trade.stop_loss_bps.is_finite() || self.trade.stop_loss_bps <= 0.0 {
            return Err("trade.stop_loss_bps must be positive and finite".into());
        }
        if !self.trade.take_profit_bps.is_finite() || self.trade.take_profit_bps <= 0.0 {
            return Err("trade.take_profit_bps must be positive and finite".into());
        }
        if !self.trade.lockout_seconds.is_finite() || self.trade.lockout_seconds < 0.0 {
            return Err("trade.lockout_seconds must be finite and >= 0".into());
        }
        if self.trade.max_trades_per_hour == 0 {
            return Err("trade.max_trades_per_hour must be > 0".into());
        }
        if self.trade.label_horizon_seconds == 0 {
            return Err("trade.label_horizon_seconds must be > 0".into());
        }
        if !self.trade.rsi_filter_threshold.is_finite()
            || !(0.0..=100.0).contains(&self.trade.rsi_filter_threshold)
        {
            return Err("trade.rsi_filter_threshold must be between 0 and 100".into());
        }
        if !self.trade.min_barrier_pct.is_finite()
            || self.trade.min_barrier_pct <= 0.0
            || !self.trade.max_barrier_pct.is_finite()
            || self.trade.max_barrier_pct < self.trade.min_barrier_pct
        {
            return Err("trade barrier percentage bounds are invalid".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ofmr_yaml_contains_loadable_settings() {
        let mut settings: Settings = serde_yaml::from_str(include_str!("../trade.yaml")).unwrap();
        assert!(settings.preset);
        let research: ResearchSettings =
            serde_yaml::from_str(include_str!("../../../../uetsc/strategy/ofmr/trade.yaml"))
                .unwrap();
        let expected_lockout = research.lockout_seconds.unwrap();
        research.apply(&mut settings);
        settings.validate().unwrap();
        assert_eq!(settings.model.threshold, 0.2);
        assert_eq!(settings.trade.max_position_usd, 100.0);
        assert_eq!(settings.trade.lockout_seconds, expected_lockout);
        assert_eq!(settings.trade.barrier_multiplier, 0.3);
        assert_eq!(settings.feature.ltf_timeframe_secs, 1);
    }

    #[test]
    fn preset_false_keeps_uetsh_yaml_values() {
        let yaml = r#"
preset: false
model:
  path: "uetsh/models/ofmr/trader.txt"
  threshold: 0.35
  trade_direction: "long"
feature:
  htf_timeframe_secs: 300
  ltf_timeframe_secs: 1
  rsi_14_window: 14
  rsi_2_window: 2
  sma_14_window: 14
  ma_slope_window: 5
  price_roc_window_3: 3
  price_roc_window_5: 5
  rsi_z_window: 20
  deeplob_z_window: 10
  orderflow_z_window: 10
  rsi_roc_window_3: 3
  rsi_roc_window_5: 5
  barrier_vol_bar_window: 20
trade:
  max_position_usd: 50000.0
  min_order_size: 0.001
  max_hold_seconds: 300
  lockout_seconds: 45.0
  max_trades_per_hour: 300
"#;
        let mut settings: Settings = serde_yaml::from_str(yaml).unwrap();
        assert!(!settings.preset);
        if settings.preset {
            let research: ResearchSettings =
                serde_yaml::from_str(include_str!("../../../../uetsc/strategy/ofmr/trade.yaml"))
                    .unwrap();
            research.apply(&mut settings);
        }
        assert_eq!(settings.model.threshold, 0.35);
        assert_eq!(settings.trade.max_position_usd, 50_000.0);
        assert_eq!(settings.trade.lockout_seconds, 45.0);
    }

    #[test]
    fn preset_is_the_only_supported_selector() {
        let settings: Settings = serde_yaml::from_str("preset: true").unwrap();
        assert!(settings.preset);
        assert!(serde_yaml::from_str::<Settings>("original: true").is_err());
    }

    #[test]
    fn parses_the_supplied_yaml_schema() {
        let yaml = r#"
model:
  path: "uetsh/models/ofmr/trader.txt"
  threshold: 0.25
  trade_direction: "long"
feature:
  htf_timeframe_secs: 300
  ltf_timeframe_secs: 1
  rsi_14_window: 14
  rsi_2_window: 2
  sma_14_window: 14
  ma_slope_window: 5
  price_roc_window_3: 3
  price_roc_window_5: 5
  rsi_z_window: 20
  deeplob_z_window: 10
  orderflow_z_window: 10
  rsi_roc_window_3: 3
  rsi_roc_window_5: 5
  barrier_vol_bar_window: 20
trade:
  max_position_usd: 10000.0
  min_order_size: 0.001
  max_hold_seconds: 300
  lockout_seconds: 1000.0
  max_trades_per_hour: 300
"#;
        let settings: Settings = serde_yaml::from_str(yaml).unwrap();
        settings.validate().unwrap();
        assert_eq!(settings.feature.rsi_2_window, 2);
        assert_eq!(settings.model.trade_direction, "long");
    }
}
