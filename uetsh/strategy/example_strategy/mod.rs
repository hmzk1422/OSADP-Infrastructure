//! Minimal live strategy bundle used as the reference implementation.

pub mod feature;
pub mod features;
mod internal;
pub mod strategy;
pub mod worker;

pub use internal::settings::{RulesSettings, Settings};

/// Create a fresh isolated strategy runtime from this bundle's `trade.yaml`.
pub fn load() -> Result<crate::strategy::LiveStrategy, String> {
    let settings = Settings::try_load()?;
    Ok(crate::strategy::LiveStrategy {
        name: settings.strategy.name.clone(),
        computer: Box::new(features::ExampleFeatures::with_settings(&settings)?),
        builder: Box::new(strategy::ExampleRules::with_settings(&settings)?),
    })
}
