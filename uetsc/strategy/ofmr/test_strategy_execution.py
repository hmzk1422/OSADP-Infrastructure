from uetsc.strategy.ofmr.strategy import OfmrStrategy, TradeDecision


def test_fixed_stop_floor_is_used_consistently_after_entry() -> None:
    strategy = OfmrStrategy()
    strategy._predict_proba = lambda _: 1.0
    features = [0.0] * 15
    entry_price = 100.0

    decision, _ = strategy.update(features, 3_600_000, entry_price, 0.00091)
    assert decision is TradeDecision.ENTER_LONG

    decision, _ = strategy.update(features, 3_601_000, 99.96, 0.00091)
    assert decision is TradeDecision.HOLD

    decision, _ = strategy.update(features, 3_602_000, 99.94, 0.00091)
    assert decision is TradeDecision.EXIT
