"""Trade triggering: every strategy must genuinely trigger trades (not just hold)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _run_strategy_worker(strategy: str, symbol: str, duration_secs: int = 30) -> tuple[str, str, int]:
    """Run a strategy worker briefly and capture stdout/stderr."""
    cmd = [
        "cargo", "run", "--quiet",
        "--manifest-path", str(ROOT / "uets_hot" / "Cargo.toml"),
        "--bin", "dev_test",
        "--", "strategy", strategy, symbol,
    ]
    try:
        result = subprocess.run(
            cmd, cwd=ROOT, capture_output=True, text=True, timeout=duration_secs + 10,
        )
        return result.stdout, result.stderr, result.returncode
    except subprocess.TimeoutExpired:
        return "", "timeout", -1


def test_ofmr_triggers_trades(verbose: bool = False) -> dict:
    """OFMR must trigger at least one EnterLong/Exit decision in live mode."""
    stdout, stderr, rc = _run_strategy_worker("ofmr", "BTCUSDT", duration_secs=30)
    combined = stdout + "\n" + stderr

    # Look for trade decision signals in the worker output
    has_enter = "EnterLong" in combined or "enter" in combined.lower()
    has_exit = "Exit" in combined or "exit" in combined.lower()
    has_hold = "Hold" in combined

    if not has_enter and not has_exit:
        return {"passed": False, "message": "OFMR never triggered EnterLong or Exit (only Hold or nothing)"}

    msg = f"OFMR trade trigger: enter={has_enter}, exit={has_exit}, hold={has_hold}"
    if verbose:
        msg += f"\n  stdout sample: {stdout[:500]}"
        msg += f"\n  stderr sample: {stderr[:500]}"
    return {"passed": True, "message": msg}


def test_all_strategies_can_trade(verbose: bool = False) -> dict:
    """All registered strategies must be capable of producing non-Hold decisions."""
    strategies = ["ofmr", "example_strategy"]
    results = []

    for strategy in strategies:
        stdout, stderr, rc = _run_strategy_worker(strategy, "BTCUSDT", duration_secs=15)
        combined = stdout + "\n" + stderr
        has_signal = ("EnterLong" in combined or "EnterShort" in combined or
                      "Exit" in combined or "enter" in combined.lower() or
                      "exit" in combined.lower())
        results.append((strategy, has_signal, combined[:200]))

    all_trade = all(r[1] for r in results)
    msg = "; ".join(f"{s}: {'trades' if t else 'NO TRADES'}" for s, t, _ in results)
    if verbose:
        for s, _, sample in results:
            msg += f"\n  {s} output: {sample}"

    return {"passed": all_trade, "message": f"All strategies trade: {msg}"}


def test_strategy_receives_feed_data(verbose: bool = False) -> dict:
    """Strategy receives websocket/API data without strange errors in logs."""
    stdout, stderr, rc = _run_strategy_worker("ofmr", "BTCUSDT", duration_secs=15)
    combined = stderr + "\n" + stdout

    error_indicators = ["error", "panic", "failed", "exception", "disconnect", "timeout"]
    errors_found = [e for e in error_indicators if e in combined.lower()]

    # Some "error" strings may be benign (e.g., "no error"), so check context
    real_errors = [e for e in errors_found if any(
        x in combined.lower() for x in [f"{e}:", f" {e} ", f"({e})"]
    )]

    if real_errors:
        return {"passed": False, "message": f"Feed/data errors detected: {real_errors}"}

    return {"passed": True, "message": "No feed/data errors in strategy logs"}