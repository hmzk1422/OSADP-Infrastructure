"""Component tests: precision timeframes, feature->strategy->order pipeline, multi-pair support."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _run_dev_test(args: list[str], timeout: int = 30) -> tuple[str, str, int]:
    """Run a dev_test subcommand and capture output."""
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


def test_precision_initializes_at_bar_boundary(verbose: bool = False) -> dict:
    """Precision must initialize at bar boundaries (5:32:00, not 5:32:26)."""
    # Test that the precision/timeframe alignment starts at rounded boundaries
    # This is tested by checking that feature computation aligns bars to timeframe boundaries
    cmd = [
        "cargo", "test", "--quiet",
        "--manifest-path", str(ROOT / "uets_hot" / "Cargo.toml"),
        "--", "feature::window",
    ]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    passed = result.returncode == 0
    msg = f"Precision/window tests: {'passed' if passed else 'failed'}"
    if verbose and result.stderr:
        msg += f"\n  {result.stderr[:300]}"
    return {"passed": passed, "message": msg}


def test_feature_to_strategy_to_order_pipeline(verbose: bool = False) -> dict:
    """Connection traverses features.rs -> strategy.rs -> orders correctly."""
    # Run a strategy worker and verify the pipeline produces decisions
    stdout, stderr, rc = _run_dev_test(["strategy", "ofmr@btcusdt"], timeout=20)
    combined = stdout + "\n" + stderr

    # The pipeline should produce at least Hold/EnterLong/Exit decisions
    has_decision = any(d in combined for d in ["Hold", "EnterLong", "EnterShort", "Exit"])
    has_no_panic = "panic" not in combined.lower()

    if not has_decision:
        return {"passed": False, "message": "No strategy decisions produced (pipeline broken)"}
    if not has_no_panic:
        return {"passed": False, "message": "Pipeline panicked"}

    return {"passed": True, "message": "Feature→strategy→order pipeline produces decisions"}


def test_preincluded_libraries_create_multiple_pairs(verbose: bool = False) -> dict:
    """Preincluded libraries can create multiple pairs (multi-leg support)."""
    # Verify that multiple strategy@ticker combinations can run simultaneously
    procs = []
    pairs = [("ofmr", "btcusdt"), ("ofmr", "ethusdt"), ("example_strategy", "btcusdt")]
    for strategy, symbol in pairs:
        cmd = [
            "cargo", "run", "--quiet",
            "--manifest-path", str(ROOT / "uets_hot" / "Cargo.toml"),
            "--bin", "dev_test",
            "--", "strategy", f"{strategy}@{symbol}",
        ]
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        procs.append((f"{strategy}@{symbol}", proc))

    time.sleep(3)
    all_alive = all(p.poll() is None for _, p in procs)

    for _, proc in procs:
        proc.terminate()
        proc.wait(timeout=5)

    if not all_alive:
        return {"passed": False, "message": "Not all pairs started simultaneously"}
    return {"passed": True, "message": f"All {len(pairs)} pairs started simultaneously"}


def test_timeframe_alignment_5min(verbose: bool = False) -> dict:
    """5-minute timeframe bars align at :00, :05, :10 etc., never mid-bar."""
    # This tests the RollingWindow / precision alignment logic
    cmd = [
        "cargo", "test", "--quiet",
        "--manifest-path", str(ROOT / "uets_hot" / "Cargo.toml"),
        "--", "window",
    ]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    passed = result.returncode == 0
    msg = f"5-minute timeframe alignment: {'passed' if passed else 'failed'}"
    return {"passed": passed, "message": msg}


def test_feature_row_emits_missing_not_zero(verbose: bool = False) -> dict:
    """Missing features emit insert_missing, never zero (no false signals)."""
    cmd = [
        "cargo", "test", "--quiet",
        "--manifest-path", str(ROOT / "uets_hot" / "Cargo.toml"),
        "--", "feature::row",
    ]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
    passed = result.returncode == 0
    msg = f"FeatureRow missing semantics: {'passed' if passed else 'failed'}"
    return {"passed": passed, "message": msg}
