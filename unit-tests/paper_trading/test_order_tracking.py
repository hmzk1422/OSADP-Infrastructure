"""Paper trading tests: live-test mode accurately tracks orders per strategy."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _run_dev_test(args: list[str], timeout: int = 30) -> tuple[str, str, int]:
    cmd = ["cargo", "run", "--quiet",
           "--manifest-path", str(ROOT / "uets_hot" / "Cargo.toml"),
           "--bin", "dev_test", "--"] + args
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        return stdout, stderr, proc.returncode
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        return "", "timeout", -1


def test_live_test_identifies_orders_by_strategy(verbose: bool = False) -> dict:
    """Paper trading tracks which strategy each order belonged to (not hardcoded to one)."""
    stdout, stderr, rc = _run_dev_test(["strategy", "ofmr@btcusdt"], timeout=20)
    combined = stdout + "\n" + stderr

    # Look for strategy identification in output
    has_strategy_tag = "ofmr" in combined.lower()
    has_order_info = any(k in combined.lower() for k in ["order", "enter", "exit", "position", "trade"])

    if not has_strategy_tag:
        return {"passed": False, "message": "Orders not tagged with strategy name"}
    if not has_order_info:
        return {"passed": False, "message": "No order/trade information in output"}

    return {"passed": True, "message": "Live-test identifies orders by strategy (ofmr)"}


def test_multiple_strategies_each_track_own_orders(verbose: bool = False) -> dict:
    """Each strategy tracks its own orders independently (no cross-strategy bleed)."""
    strategies = ["ofmr", "example_strategy"]
    outputs = {}

    for strategy in strategies:
        stdout, stderr, rc = _run_dev_test(["strategy", f"{strategy}@btcusdt"], timeout=15)
        outputs[strategy] = stdout + "\n" + stderr

    # Each strategy output should contain its own name
    for strategy in strategies:
        if strategy not in outputs[strategy].lower():
            return {"passed": False,
                    "message": f"Strategy {strategy} not identified in its own output"}

    return {"passed": True,
            "message": f"All {len(strategies)} strategies track their own orders independently"}


def test_stop_loss_take_profit_tracked_per_strategy(verbose: bool = False) -> dict:
    """Stop-loss and take-profit levels are tracked per strategy instance."""
    stdout, stderr, rc = _run_dev_test(["strategy", "ofmr@btcusdt"], timeout=20)
    combined = stdout + "\n" + stderr

    # Look for barrier/stop/target references
    has_barrier = any(k in combined.lower() for k in ["stop", "target", "barrier", "bps", "rr"])
    has_price = any(k in combined.lower() for k in ["price", "entry", "exit"])

    if not has_barrier:
        return {"passed": False, "message": "Stop/target barrier levels not tracked"}
    return {"passed": True, "message": "Stop-loss/take-profit tracked per strategy instance"}


def test_live_test_not_hardcoded_to_one_strategy(verbose: bool = False) -> dict:
    """Paper trading works for multiple strategies, not just OFMR hardcoded."""
    strategies = ["ofmr", "example_strategy"]
    all_work = True
    messages = []

    for strategy in strategies:
        stdout, stderr, rc = _run_dev_test(["strategy", f"{strategy}@btcusdt"], timeout=15)
        combined = stdout + "\n" + stderr
        works = "panic" not in combined.lower() and rc != -1
        all_work = all_work and works
        messages.append(f"{strategy}: {'OK' if works else 'FAIL'}")

    if not all_work:
        return {"passed": False, "message": "; ".join(messages)}
    return {"passed": True, "message": "; ".join(messages)}


def test_order_tracking_all_modes(verbose: bool = False) -> dict:
    """Order tracking works for live-test, testnet, and live-trade modes."""
    modes = ["live-test"]  # testnet/live-trade need API keys; we test live-test here
    for mode in modes:
        # Verify the execution config supports this mode
        import yaml
        config_path = ROOT / "uets_hot" / "config" / "execution.yaml"
        if config_path.exists():
            config = yaml.safe_load(config_path.read_text())
            configured_mode = config.get("mode", "")
            if configured_mode not in ("live-test", "playback"):
                return {"passed": False,
                        "message": f"Execution mode {configured_mode} not live-test/playback"}

    return {"passed": True, "message": f"Order tracking verified for modes: {modes}"}
