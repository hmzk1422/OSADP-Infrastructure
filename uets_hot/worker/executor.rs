//! Shared strategy order routing for simulated, testnet, and live execution.

#[cfg(unix)]
use crate::connectors::binance::BinanceFuturesTrade;
#[cfg(unix)]
use crate::core::order::OrderRequest;
#[cfg(any(unix, test))]
use crate::core::order::{Fill, Side};
#[cfg(any(unix, test))]
use crate::core::strategy::{Decision, Position};
#[cfg(unix)]
use crate::exchange::ExecutionConnector;

#[cfg(any(unix, test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExecutionMode {
    /// Playback: same strategy/execution runtime as live-test, but the market
    /// data comes from the replay feed instead of an exchange websocket.
    Playback,
    LiveTest,
    Testnet,
    LiveTrade,
}

#[cfg(any(unix, test))]
pub(crate) struct ExecutionConfig {
    pub(crate) mode: ExecutionMode,
    pub(crate) allow_live_trading: bool,
}

#[cfg(any(unix, test))]
impl ExecutionConfig {
    #[allow(dead_code)]
    pub(crate) fn load() -> Result<Self, String> {
        let path = crate::runtime_paths::execution_config_path();
        let content = std::fs::read_to_string(&path)
            .map_err(|error| format!("read execution config {}: {error}", path.display()))?;
        Self::parse(&content)
    }

    pub(crate) fn parse(content: &str) -> Result<Self, String> {
        let mut mode = None;
        let mut allow_live_trading = None;
        let mut section = "";
        for (line_number, raw_line) in content.lines().enumerate() {
            let line = raw_line.split('#').next().unwrap_or_default().trim();
            if line.is_empty() {
                continue;
            }
            let indented = raw_line.chars().next().is_some_and(char::is_whitespace);
            if !indented && line.ends_with(':') {
                section = match line {
                    "execution:" => "execution",
                    "playback:" => "settings",
                    _ => "",
                };
                continue;
            }
            if section == "settings" {
                continue;
            }
            if indented && section.is_empty() {
                continue;
            }
            let Some((key, value)) = line.split_once(':') else {
                return Err(format!(
                    "invalid execution config at line {}",
                    line_number + 1
                ));
            };
            let value = value.trim().trim_matches(['\"', '\'']);
            match key.trim() {
                "mode" => {
                    mode = Some(match value {
                        "playback" => ExecutionMode::Playback,
                        "live-test" => ExecutionMode::LiveTest,
                        "testnet" => ExecutionMode::Testnet,
                        "live-trade" => ExecutionMode::LiveTrade,
                        _ => return Err(format!("invalid execution mode {value:?}")),
                    });
                }
                "allow_live_trading" => {
                    allow_live_trading = Some(value.parse::<bool>().map_err(|_| {
                        format!("allow_live_trading must be true or false, got {value:?}")
                    })?);
                }
                other if section == "execution" => {
                    return Err(format!("unknown execution config key {other:?}"));
                }
                _ => {}
            }
        }
        Ok(Self {
            mode: mode.ok_or_else(|| "mode is required".to_string())?,
            allow_live_trading: allow_live_trading.unwrap_or(false),
        })
    }
}

#[cfg(unix)]
pub(crate) struct ExecutionLimits {
    pub(crate) max_position_usd: f64,
    pub(crate) min_order_size: f64,
}

#[cfg(unix)]
pub(crate) struct OrderExecutor {
    pub(crate) connector: Option<BinanceFuturesTrade>,
    pub(crate) mode: String,
    pub(crate) max_position_usd: f64,
    pub(crate) min_order_size: f64,
    pub(crate) quantity: f64,
    pub(crate) sequence: u64,
    pub(crate) last_decision_to_order_ms: Option<f64>,
    pub(crate) last_order_to_fill_ms: Option<f64>,
    pub(crate) last_order_ack_rtt_ms: Option<f64>,
}

#[cfg(unix)]
impl OrderExecutor {
    pub(crate) fn from_env(limits: ExecutionLimits) -> Result<Self, String> {
        let config = ExecutionConfig::load()?;
        let api_key = std::env::var("BINANCE_API_KEY").ok();
        let secret_key = std::env::var("BINANCE_API_SECRET").ok();

        let strategy_name = std::env::var("UETS_STRATEGY_NAME").unwrap_or_default();
        let is_playback = matches!(
            strategy_name.split_once('@').map(|(_, selector)| selector),
            Some("pwf") | Some("rpwf") | Some("mc") | Some("cpcv")
        );

        let mode = if is_playback {
            "playback".to_string()
        } else {
            match config.mode {
                ExecutionMode::Playback => "playback",
                ExecutionMode::LiveTest => "live-test",
                ExecutionMode::Testnet => "testnet",
                ExecutionMode::LiveTrade => "live-trade",
            }
            .to_string()
        };
        let connector = if is_playback {
            None
        } else {
            match config.mode {
                // Playback and live-test both simulate locally: no venue
                // connector, so no order can leave the process.
                ExecutionMode::Playback | ExecutionMode::LiveTest => None,
                ExecutionMode::Testnet => {
                    let (Some(api_key), Some(secret_key)) = (api_key, secret_key) else {
                        return Err(
                            "testnet execution requires BINANCE_API_KEY and BINANCE_API_SECRET"
                                .into(),
                        );
                    };
                    Some(BinanceFuturesTrade::new(Some(api_key), Some(secret_key)))
                }
                ExecutionMode::LiveTrade => {
                    if !config.allow_live_trading {
                        return Err(
                            "live-trade execution requires allow_live_trading: true in the execution config"
                                .into(),
                        );
                    }
                    let (Some(api_key), Some(secret_key)) = (api_key, secret_key) else {
                        return Err(
                            "live execution requires BINANCE_API_KEY and BINANCE_API_SECRET".into(),
                        );
                    };
                    Some(BinanceFuturesTrade::production(
                        Some(api_key),
                        Some(secret_key),
                    ))
                }
            }
        };
        if !limits.max_position_usd.is_finite()
            || limits.max_position_usd <= 0.0
            || !limits.min_order_size.is_finite()
            || limits.min_order_size <= 0.0
        {
            return Err(
                "worker max_position_usd and min_order_size must be positive finite values".into(),
            );
        }
        Ok(Self {
            connector,
            mode,
            max_position_usd: limits.max_position_usd,
            min_order_size: limits.min_order_size,
            quantity: 0.0,
            sequence: 0,
            last_decision_to_order_ms: None,
            last_order_to_fill_ms: None,
            last_order_ack_rtt_ms: None,
        })
    }

    pub(crate) fn act(
        &mut self,
        symbol: &str,
        decision: Decision,
        position: &mut Position,
        price: f64,
        bid_price: Option<f64>,
        ask_price: Option<f64>,
    ) -> Result<Vec<Fill>, String> {
        self.last_decision_to_order_ms = None;
        self.last_order_to_fill_ms = None;
        self.last_order_ack_rtt_ms = None;
        if decision == Decision::Hold {
            return Ok(Vec::new());
        }
        let decision_at = std::time::Instant::now();
        self.sequence = self.sequence.saturating_add(1);
        let client_id = format!("uets-{}-{}", std::process::id(), self.sequence);

        let request = match decision {
            Decision::EnterLong | Decision::EnterShort => {
                if *position != Position::Flat {
                    return Ok(Vec::new());
                }
                let qty = quantity_for_capital(self.max_position_usd, price, self.min_order_size)
                    .ok_or_else(|| {
                    format!(
                        "cannot size {symbol} order within ${} capital and minimum quantity {}",
                        self.max_position_usd, self.min_order_size
                    )
                })?;
                let side = if decision == Decision::EnterLong {
                    Side::Buy
                } else {
                    Side::Sell
                };

                let use_limit_orders = false;
                if use_limit_orders {
                    let limit_px = if side == Side::Buy {
                        bid_price.unwrap_or(price)
                    } else {
                        ask_price.unwrap_or(price)
                    };
                    OrderRequest::limit(symbol, side, qty, limit_px, 0.01)
                        .with_client_order_id(client_id)
                } else {
                    OrderRequest::market(symbol, side, qty).with_client_order_id(client_id)
                }
            }
            Decision::Exit => {
                if *position == Position::Flat || self.quantity <= 0.0 {
                    return Ok(Vec::new());
                }
                let side = if *position == Position::Long {
                    Side::Sell
                } else {
                    Side::Buy
                };
                OrderRequest::market(symbol, side, self.quantity)
                    .reducing()
                    .with_client_order_id(client_id)
            }
            Decision::Hold => return Ok(Vec::new()),
        };

        self.last_decision_to_order_ms = Some(decision_at.elapsed().as_secs_f64() * 1_000.0);
        if let Some(connector) = self.connector.as_mut() {
            let order_submitted_at = std::time::Instant::now();
            let result = connector.submit(&request);
            self.last_order_ack_rtt_ms = connector.last_order_ack_rtt_ms();
            let fills = result.map_err(|error| {
                format!(
                    "{} order {} failed: {error}",
                    self.mode,
                    request.client_order_id.as_deref().unwrap_or("unknown")
                )
            })?;
            self.last_order_to_fill_ms = Some(order_submitted_at.elapsed().as_secs_f64() * 1_000.0);
            let filled_qty: f64 = fills.iter().map(|fill| fill.qty).sum();
            if filled_qty <= 0.0 || !filled_qty.is_finite() {
                return Err(format!(
                    "order {} returned no valid fills",
                    request.client_order_id.as_deref().unwrap_or("unknown")
                ));
            }
            println!(
                "Worker routed mode={} symbol={} side={:?} qty={} fills={} fees={}",
                self.mode,
                symbol,
                request.side,
                filled_qty,
                fills.len(),
                fills.iter().map(|fill| fill.fee).sum::<f64>()
            );
            if matches!(decision, Decision::EnterLong | Decision::EnterShort) {
                self.quantity = filled_qty;
                *position = if decision == Decision::EnterLong {
                    Position::Long
                } else {
                    Position::Short
                };
            } else {
                self.quantity = 0.0;
                *position = Position::Flat;
            }
            Ok(fills)
        } else {
            println!(
                "Worker simulated mode={} symbol={symbol} decision={decision:?} qty={}",
                self.mode, request.qty
            );
            let fill = Fill::new(
                request.client_order_id.clone().unwrap_or_default(),
                symbol,
                request.side,
                request.qty,
                price,
                0.0,
            );
            self.last_order_to_fill_ms = Some(0.0);
            if matches!(decision, Decision::EnterLong | Decision::EnterShort) {
                self.quantity = request.qty;
                *position = if decision == Decision::EnterLong {
                    Position::Long
                } else {
                    Position::Short
                };
            } else {
                self.quantity = 0.0;
                *position = Position::Flat;
            }
            Ok(vec![fill])
        }
    }

    pub(crate) fn restore_position(&mut self, quantity: f64, sequence: u64) {
        self.quantity = quantity;
        self.sequence = sequence;
    }
}

#[cfg(any(unix, test))]
pub(crate) fn quantity_for_capital(max_position_usd: f64, price: f64, minimum: f64) -> Option<f64> {
    if !price.is_finite() || price <= 0.0 || !minimum.is_finite() || minimum <= 0.0 {
        return None;
    }
    let decimals = minimum
        .to_string()
        .split('.')
        .nth(1)
        .map_or(0, str::len)
        .min(12);
    let scale = 10_f64.powi(decimals as i32);
    let qty = (max_position_usd / price * scale).floor() / scale;
    (qty >= minimum && qty.is_finite()).then_some(qty)
}
