"""Live-test parity: Rust strategy mirrors Python counterpart exactly."""

from __future__ import annotations

import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _run_rust_parity(strategy: str, data_path: Path, symbol: str, tag: str) -> Path:
    """Run the Rust parity binary and return the output CSV path."""
    out_dir = ROOT / "build" / "production_check" / strategy
    out_dir.mkdir(parents=True, exist_ok=True)
    rust_out = out_dir / f"rust_{strategy}.csv"

    # The parity test reads its inputs from PARITY_* environment variables
    # (see uets_hot/tests/example_strategy_parity.rs); it takes no CLI flags.
    cargo_cmd = [
        "cargo", "test", "--quiet",
        "--manifest-path", str(ROOT / "uets_hot" / "Cargo.toml"),
        "--test", "example_strategy_parity", "--", "--nocapture",
    ]
    env = {
        **os.environ,
        "PARITY_DATA_PATH": str(data_path),
        "PARITY_RUST_OUT": str(rust_out),
        "PARITY_SYMBOL": symbol,
        "PARITY_TAG": tag,
        "PARITY_PYTHON_OUT": str(out_dir / f"python_{strategy}.csv"),
    }
    result = subprocess.run(
        cargo_cmd, cwd=ROOT, capture_output=True, text=True, timeout=300, env=env
    )
    if result.returncode != 0:
        raise RuntimeError(f"Rust parity failed: {result.stderr}")
    return rust_out


def _compare_csvs(python_path: Path, rust_path: Path, threshold: float = 0.9999) -> tuple[bool, str]:
    """Compare Python and Rust parity CSVs. Returns (passed, message)."""
    with python_path.open(newline="", encoding="utf-8") as f:
        python_rows = list(csv.DictReader(f))
    with rust_path.open(newline="", encoding="utf-8") as f:
        rust_rows = list(csv.DictReader(f))

    if len(python_rows) != len(rust_rows):
        return False, f"row count mismatch: Python={len(python_rows)}, Rust={len(rust_rows)}"

    mismatches = 0
    for i, (prow, rrow) in enumerate(zip(python_rows, rust_rows)):
        for col in prow:
            if col not in rrow:
                mismatches += 1
                continue
            try:
                pv = float(prow[col])
                rv = float(rrow[col])
                if abs(pv - rv) > 1e-5:
                    mismatches += 1
            except (ValueError, TypeError):
                if str(prow[col]) != str(rrow[col]):
                    mismatches += 1

    total_cells = len(python_rows) * len(python_rows[0]) if python_rows else 0
    match_ratio = 1.0 - (mismatches / total_cells) if total_cells else 0.0

    if match_ratio >= threshold:
        return True, f"match ratio {match_ratio:.4f} >= {threshold}"
    return False, f"match ratio {match_ratio:.4f} < {threshold} (mismatches={mismatches})"


def test_ofmr_parity(verbose: bool = False) -> dict:
    """OFMR Rust strategy matches Python counterpart.

    OFMR parity needs the matched-parquet fold models and the playback mode's
    `dev_test playback --folds` invocation, so it is driven through
    `unit-tests/production_check/run_strategy_parity.py`, which owns that Rust
    command and the CSV schema both sides write.
    """
    data_path = ROOT / "uets_db" / "matched"
    if not data_path.exists():
        return {"passed": False, "message": f"data path not found: {data_path}"}

    script = ROOT / "unit-tests" / "production_check" / "run_strategy_parity.py"
    if not script.exists():
        return {"passed": False, "message": f"parity driver not found: {script}"}

    try:
        result = subprocess.run(
            [sys.executable, str(script), "--strategy", "ofmr"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=1800,
            check=False,
        )
    except Exception as exc:
        return {"passed": False, "message": f"OFMR parity error: {exc}"}

    output = (result.stdout + result.stderr).strip().splitlines()
    detail = " | ".join(line.strip() for line in output[-3:]) if output else "no output"
    return {
        "passed": result.returncode == 0,
        "message": f"OFMR parity (run_strategy_parity): {detail}",
    }


def test_example_strategy_parity(verbose: bool = False) -> dict:
    """Example strategy Rust matches Python counterpart."""
    fixture = ROOT / "unit-tests" / "production_check" / "fixtures" / "example_strategy.csv"
    if not fixture.exists():
        return {"passed": False, "message": f"fixture not found: {fixture}"}

    try:
        rust_out = _run_rust_parity("example_strategy", fixture, "EXAMPLE", "smoke")
        python_out = ROOT / "build" / "production_check" / "example_strategy" / "python_example_strategy.csv"
        if not python_out.exists():
            py_script = ROOT / "uets_cold" / "strategy" / "example_strategy" / "parity.py"
            if py_script.exists():
                env = {**os.environ,
                       "PARITY_DATA_PATH": str(fixture),
                       "PARITY_PYTHON_OUT": str(python_out),
                       "PARITY_SYMBOL": "EXAMPLE"}
                subprocess.run([sys.executable, str(py_script)], cwd=ROOT, env=env, check=True, timeout=300)
            else:
                return {"passed": False, "message": "Python parity script not found"}

        passed, message = _compare_csvs(python_out, rust_out)
        return {"passed": passed, "message": f"Example strategy parity: {message}"}
    except Exception as exc:
        return {"passed": False, "message": f"Example strategy parity error: {exc}"}