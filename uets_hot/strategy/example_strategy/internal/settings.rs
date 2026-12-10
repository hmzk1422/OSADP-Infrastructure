use serde::Deserialize;
use std::fs;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub preset: bool,
    pub strategy: StrategySettings,
    pub feature: FeatureSettings,
    pub rules: RulesSettings,
    pub risk: RiskSettings,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StrategySettings {
    pub name: String,
    pub version: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeatureSettings {
    pub window: usize,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RulesSettings {
    pub feature: String,
    pub long_above: f64,
    pub short_below: f64,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RiskSettings {
    pub max_position: f64,
    pub max_position_usd: f64,
    pub min_order_size: f64,
    pub stop_loss_pct: f64,
    pub take_profit_pct: f64,
    pub lockout_seconds: f64,
    pub max_trades_per_hour: u32,
    pub max_hold_seconds: u64,
}

impl Settings {
    pub fn try_load() -> Result<Self, String> {
        let path = crate::runtime_paths::package_dir()
            .join("strategy")
            .join("example_strategy")
            .join("trade.yaml");
        let content = fs::read_to_string(&path)
            .map_err(|error| format!("read trade.yaml {}: {error}", path.display()))?;
        let settings: Self = serde_yaml::from_str(&content)
            .map_err(|error| format!("parse trade.yaml {}: {error}", path.display()))?;
        settings.validate()?;
        Ok(settings)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.strategy.name.trim().is_empty() || self.strategy.version.trim().is_empty() {
            return Err("strategy.name and strategy.version must be non-empty".into());
        }
        if self.feature.window == 0 {
            return Err("feature.window must be positive".into());
        }
        if self.rules.feature.trim().is_empty()
            || !self.rules.long_above.is_finite()
            || !self.rules.short_below.is_finite()
            || self.rules.short_below >= self.rules.long_above
        {
            return Err("rules require a feature and finite short_below < long_above".into());
        }
        if !self.risk.max_position.is_finite()
            || self.risk.max_position <= 0.0
            || !self.risk.max_position_usd.is_finite()
            || self.risk.max_position_usd <= 0.0
            || !self.risk.min_order_size.is_finite()
            || self.risk.min_order_size <= 0.0
            || !self.risk.stop_loss_pct.is_finite()
            || self.risk.stop_loss_pct <= 0.0
            || !self.risk.take_profit_pct.is_finite()
            || self.risk.take_profit_pct <= 0.0
            || !self.risk.lockout_seconds.is_finite()
            || self.risk.lockout_seconds < 0.0
            || self.risk.max_trades_per_hour == 0
            || self.risk.max_hold_seconds == 0
        {
            return Err("risk values must be positive and finite".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn example_trade_yaml_matches_the_runtime_schema() {
        let settings: Settings = serde_yaml::from_str(include_str!("../trade.yaml")).unwrap();
        settings.validate().unwrap();
        assert_eq!(settings.strategy.name, "example_strategy");
        assert_eq!(settings.rules.feature, "dz");
    }

    #[test]
    fn rejects_reversed_thresholds() {
        let mut settings: Settings = serde_yaml::from_str(include_str!("../trade.yaml")).unwrap();
        settings.rules.short_below = settings.rules.long_above;
        assert!(settings.validate().is_err());
    }
}
