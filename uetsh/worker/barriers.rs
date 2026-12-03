//! Shared price-based stop and target barriers.

use crate::core::strategy::Position;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
pub struct ActiveBarriers {
    pub stop_price: f64,
    pub target_price: f64,
    pub is_long: bool,
}

impl ActiveBarriers {
    pub fn new(
        entry_price: f64,
        position: Position,
        stop_fraction: f64,
        target_fraction: f64,
    ) -> Self {
        let is_long = position == Position::Long;
        Self {
            stop_price: if is_long {
                entry_price * (1.0 - stop_fraction)
            } else {
                entry_price * (1.0 + stop_fraction)
            },
            target_price: if is_long {
                entry_price * (1.0 + target_fraction)
            } else {
                entry_price * (1.0 - target_fraction)
            },
            is_long,
        }
    }

    pub fn hit(self, price: f64) -> bool {
        if self.is_long {
            price <= self.stop_price || price >= self.target_price
        } else {
            price >= self.stop_price || price <= self.target_price
        }
    }
}
