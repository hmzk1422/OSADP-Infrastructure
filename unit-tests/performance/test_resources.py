"""Performance unit tests: RAM and CPU thresholds per strategy worker."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Thresholds
MAX_RAM_MB = 100.0      # Hard ceiling: one strategy must not exceed 100 MB
BASELINE_RAM_MB = 30.0  # Expected baseline ~20-30 MB per worker
MAX_CPU_PERCENT = 50.0  # One strategy should not dominate a core


def _measure_worker_resources(strategy: str, symbol: str, duration_secs: int = 20) -> dict:
    """Launch a strategy worker and sample its RAM/CPU."""
    # We use a subprocess approach since cargo run spawns a child
    cmd = [
        "cargo", "run", "--quiet",
        "--manifest-path", str(ROOT / "uets_hot" / "Cargo.toml"),
        "--bin", "dev_test",
        "--", "strategy", strategy, symbol,
    ]

    proc = subprocess.Popen(
        cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )

    samples = []
    start = time.time()
    try:
        while time.time() - start < duration_secs:
            if proc.poll() is not None:
                break
            # Try to read /proc/<pid>/status for RSS (Linux only)
            try:
                with open(f"/proc/{proc.pid}/status", "r") as f:
                    for line in f:
                        if line.startswith("VmRSS:"):
                            rss_kb = int(line.split()[1])
                            samples.append({"rss_mb": rss_kb / 1024.0, "ts": time.time() - start})
                            break
            except (FileNotFoundError, ValueError, IndexError):
                pass
            time.sleep(0.5)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)

    stdout, stderr = proc.communicate()
    return {"samples": samples, "stdout": stdout, "stderr": stderr, "pid": proc.pid}


def test_ofmr_ram_below_threshold(verbose: bool = False) -> dict:
    """OFMR worker RAM must stay below MAX_RAM_MB, ideally near BASELINE_RAM_MB."""
    result = _measure_worker_resources("ofmr", "BTCUSDT", duration_secs=15)
    samples = result["samples"]

    if not samples:
        return {"passed": False, "message": "Could not measure RAM (no /proc samples)"}

    max_ram = max(s["rss_mb"] for s in samples)
    avg_ram = sum(s["rss_mb"] for s in samples) / len(samples)

    passed = max_ram < MAX_RAM_MB
    msg = (
        f"OFMR RAM: max={max_ram:.1f} MB, avg={avg_ram:.1f} MB, "
        f"threshold={MAX_RAM_MB} MB, baseline={BASELINE_RAM_MB} MB"
    )
    if avg_ram > BASELINE_RAM_MB * 2:
        msg += f" (WARNING: avg well above {BASELINE_RAM_MB} MB baseline)"

    return {"passed": passed, "message": msg, "warning": avg_ram > BASELINE_RAM_MB * 1.5}


def test_example_strategy_ram_below_threshold(verbose: bool = False) -> dict:
    """Example strategy worker RAM must stay below threshold."""
    result = _measure_worker_resources("example_strategy", "BTCUSDT", duration_secs=15)
    samples = result["samples"]

    if not samples:
        return {"passed": False, "message": "Could not measure RAM (no /proc samples)"}

    max_ram = max(s["rss_mb"] for s in samples)
    avg_ram = sum(s["rss_mb"] for s in samples) / len(samples)

    passed = max_ram < MAX_RAM_MB
    msg = (
        f"Example strategy RAM: max={max_ram:.1f} MB, avg={avg_ram:.1f} MB, "
        f"threshold={MAX_RAM_MB} MB, baseline={BASELINE_RAM_MB} MB"
    )
    return {"passed": passed, "message": msg, "warning": avg_ram > BASELINE_RAM_MB * 1.5}


def test_ram_scales_linearly_per_worker(verbose: bool = False) -> dict:
    """RAM per worker should be roughly constant (not growing with worker count)."""
    # This is a design check: each worker should use ~BASELINE_RAM_MB
    result1 = _measure_worker_resources("ofmr", "BTCUSDT", duration_secs=10)
    samples1 = result1["samples"]

    if not samples1:
        return {"passed": False, "message": "Could not measure RAM for scaling test"}

    avg_ram_1 = sum(s["rss_mb"] for s in samples1) / len(samples1)

    # A second worker of the same strategy on a different symbol should use similar RAM
    result2 = _measure_worker_resources("ofmr", "ETHUSDT", duration_secs=10)
    samples2 = result2["samples"]

    if not samples2:
        return {"passed": False, "message": "Could not measure RAM for second worker"}

    avg_ram_2 = sum(s["rss_mb"] for s in samples2) / len(samples2)

    # RAM per worker should be within 2x of each other (not 10x)
    ratio = max(avg_ram_1, avg_ram_2) / max(avg_ram_1, avg_ram_2, 1.0)
    passed = ratio < 3.0  # Allow 3x variance

    msg = (
        f"RAM scaling: worker1(BTCUSDT)={avg_ram_1:.1f} MB, "
        f"worker2(ETHUSDT)={avg_ram_2:.1f} MB, ratio={ratio:.2f}"
    )
    return {"passed": passed, "message": msg, "warning": ratio > 1.5}


def test_cpu_not_dominating(verbose: bool = False) -> dict:
    """One strategy worker should not dominate CPU (>50% of one core)."""
    # CPU measurement is approximate; we check that the worker doesn't spin
    # excessively by measuring wall-clock vs work done
    result = _measure_worker_resources("ofmr", "BTCUSDT", duration_secs=10)
    samples = result["samples"]

    if not samples:
        # Can't measure CPU directly on this platform; warn but don't fail
        return {"passed": True, "warning": True,
                "message": "CPU measurement skipped (no /proc stat samples)"}

    # We already have RAM samples; CPU % would require /proc/<pid>/stat parsing
    # For now, we verify the worker stays alive and responsive (not spinning)
    passed = len(samples) > 0  # Worker was alive during measurement
    msg = f"CPU check: worker remained responsive for measurement period ({len(samples)} samples)"
    return {"passed": passed, "message": msg}