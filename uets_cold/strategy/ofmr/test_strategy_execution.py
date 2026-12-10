from uets_cold.strategy.ofmr.strategy import OfmrStrategy, TradeDecision


def test_target_uses_volatility_barrier_times_reward_risk_ratio() -> None:
    strategy = OfmrStrategy()
    strategy._predict_proba = lambda _: 1.0
    features = [0.0] * 15
    entry_price = 100.0

    decision, entry = strategy.update(features, 3_600_000, entry_price, 0.001)
    assert decision is TradeDecision.ENTER_LONG
    assert abs(entry["stop_price"] - 99.97) < 1e-12
    assert abs(entry["target_price"] - 100.3) < 1e-12

    decision, _ = strategy.update(features, 3_601_000, 100.1, 0.001)
    assert decision is TradeDecision.HOLD

    decision, result = strategy.update(features, 3_602_000, 100.31, 0.001)
    assert decision is TradeDecision.EXIT
    assert result["hit_target"]


def test_stop_uses_volatility_barrier_without_fixed_bps_floor() -> None:
    strategy = OfmrStrategy()
    strategy._predict_proba = lambda _: 1.0
    features = [0.0] * 15

    decision, _ = strategy.update(features, 3_600_000, 100.0, 0.001)
    assert decision is TradeDecision.ENTER_LONG

    decision, result = strategy.update(features, 3_601_000, 99.96, 0.001)
    assert decision is TradeDecision.EXIT
    assert result["hit_stop"]
