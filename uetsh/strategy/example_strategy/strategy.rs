//! Threshold rules for the reference strategy.
//!
//! Pure: computed features in, `Decision` out. Static rules today; read your
//! own `model.onnx` here in Phase 2 (load once in `new()`, score in
//! `decide()`, hold on `Missing`).

use crate::core::strategy::{Decision, MarketState, Position};
use crate::strategy::StateBuilder;

pub struct ExampleRules {
    pub feature: String,
    pub long_above: f64,
    pub short_below: f64,
}

impl ExampleRules {
    pub fn new() -> Self {
        Self {
            feature: "dz".to_string(),
            long_above: 1.0,
            short_below: -1.0,
        }
    }

    pub fn with_settings(settings: &super::Settings) -> Result<Self, String> {
        if settings.rules.feature != "dz" {
            return Err(format!(
                "example strategy emits only 'dz', but trade.yaml selects '{}'",
                settings.rules.feature
            ));
        }
        Ok(Self {
            feature: settings.rules.feature.clone(),
            long_above: settings.rules.long_above,
            short_below: settings.rules.short_below,
        })
    }
}

impl Default for ExampleRules {
    fn default() -> Self {
        Self::new()
    }
}

impl StateBuilder for ExampleRules {
    fn strategy(&self, state: &MarketState) -> Decision {
        let Some(value) = state.features.get(&self.feature) else {
            return Decision::Hold;
        };
        let signal = if value > self.long_above {
            Decision::EnterLong
        } else if value < self.short_below {
            Decision::EnterShort
        } else {
            Decision::Hold
        };
        match (signal, state.position) {
            (Decision::EnterLong | Decision::EnterShort, Position::Flat) => signal,
            (Decision::EnterLong | Decision::EnterShort, _) => Decision::Hold,
            (Decision::Exit, Position::Flat) => Decision::Hold,
            (Decision::Exit, _) => Decision::Exit,
            (Decision::Hold, _) => Decision::Hold,
        }
    }
}

/// Strategy bundle worker entry point; socket framing and order execution are
/// delegated to the shared worker runtime.
pub fn worker(socket_path: &str, symbol: &str) -> Result<(), String> {
    super::worker::run(socket_path, symbol)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::feature::FeatureRow;

    fn state(value: Option<f64>) -> MarketState {
        let mut features = FeatureRow::new();
        match value {
            Some(v) => features.insert("dz", v),
            None => features.insert_missing("dz"),
        }
        MarketState {
            features,
            position: Position::Flat,
            sequence: 1,
        }
    }

    #[test]
    fn signals_on_deviation() {
        let r = ExampleRules::new();
        assert_eq!(r.strategy(&state(Some(2.0))), Decision::EnterLong);
        assert_eq!(r.strategy(&state(Some(-2.0))), Decision::EnterShort);
        assert_eq!(r.strategy(&state(Some(0.0))), Decision::Hold);
        assert_eq!(r.strategy(&state(None)), Decision::Hold);
    }

    #[test]
    fn does_not_stack_an_entry_while_a_position_is_open() {
        assert_eq!(
            ExampleRules::new().strategy(&MarketState {
                features: state(Some(2.0)).features,
                position: Position::Long,
                sequence: 2,
            }),
            Decision::Hold
        );
    }
}
