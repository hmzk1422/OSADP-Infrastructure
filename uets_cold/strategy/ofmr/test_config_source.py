from uets_cold.strategy.ofmr.config import _selected_settings


def test_preset_true_selects_research_settings() -> None:
    research = {"confidence_threshold": 0.2}
    assert _selected_settings({"preset": True}, research) is research


def test_preset_false_maps_uets_hot_settings() -> None:
    local = _selected_settings(
        {
            "preset": False,
            "model": {"threshold": 0.25, "trade_direction": "long"},
            "feature": {"htf_timeframe_secs": 300, "ltf_timeframe_secs": 1},
            "trade": {
                "barrier_multiplier": 0.4,
                "rr_ratio": 8,
                "lockout_seconds": 10,
            },
        },
        {"confidence_threshold": 0.2},
    )
    assert local["confidence_threshold"] == 0.25
    assert local["timeframe_barrier_secs"] == 300
    assert local["micro_barrier_secs"] == 1
    assert local["barrier_multiplier"] == 0.4
    assert local["rr_ratio"] == 8
    assert local["lockout_seconds"] == 10
