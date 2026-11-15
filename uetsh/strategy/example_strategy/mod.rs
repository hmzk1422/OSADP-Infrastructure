//! Small reference bundle demonstrating the live strategy contracts.

pub mod features;
pub mod strategy;

use super::{LiveStrategy, traits};

/// Fresh bundle with independent state.
pub fn load() -> Result<LiveStrategy, String> {
    Ok(LiveStrategy {
        name: "example_strategy".to_string(),
        computer: Box::new(features::ExampleFeatures::new()),
        builder: Box::new(strategy::ExampleRules::new()),
    })
}

pub use traits::{ComputeFeatures, StateBuilder};
