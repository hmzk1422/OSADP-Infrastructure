"""Python side of the `example_strategy` live parity check.

Mirrors the compiled `uets_hot/strategy/example_strategy` bundle: the settings
come from this bundle's `trade.yaml`, the feature is `feature.ExampleFeatures`
and the rule is `strategy.ExampleStrategy`.

Input is a `timestamp_ms,price` CSV (`PARITY_DATA_PATH`); output is a
`timestamp_ms,dz,decision,position` CSV (`PARITY_PYTHON_OUT`). The Rust
counterpart, `uets_hot/tests/example_strategy_parity.rs`, speaks the same
schema so `unit-tests/production_check` can diff the two row by row.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

BUNDLE_DIR = Path(__file__).resolve().parent
if str(BUNDLE_DIR) not in sys.path:
    sys.path.insert(0, str(BUNDLE_DIR))

from feature import ExampleFeatures  # noqa: E402
from strategy import ExampleStrategy  # noqa: E402

import yaml  # noqa: E402

INPUT_COLUMNS = ["timestamp_ms", "price"]
OUTPUT_COLUMNS = ["timestamp_ms", "dz", "decision", "position"]


def load_bundle() -> tuple[ExampleFeatures, ExampleStrategy]:
    bundle = yaml.safe_load((BUNDLE_DIR / "trade.yaml").read_text(encoding="utf-8"))
    features = ExampleFeatures(window=int(bundle["feature"]["window"]))
    strategy = ExampleStrategy(
        long_above=float(bundle["rules"]["long_above"]),
        short_below=float(bundle["rules"]["short_below"]),
    )
    return features, strategy


def main() -> None:
    input_path = Path(os.environ["PARITY_DATA_PATH"])
    output_path = Path(os.environ["PARITY_PYTHON_OUT"])
    symbol = os.environ.get("PARITY_SYMBOL", "example")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    features, strategy = load_bundle()
    position = 0
    with input_path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != INPUT_COLUMNS:
            raise ValueError("input CSV must have timestamp_ms,price columns")
        with output_path.open("w", newline="", encoding="utf-8") as destination:
            writer = csv.writer(destination)
            writer.writerow(OUTPUT_COLUMNS)
            for row in reader:
                timestamp_ms = int(row["timestamp_ms"])
                price = float(row["price"])
                computed = features.compute_features({"price": price})
                decision, position = strategy.strategy(computed, position)
                writer.writerow([timestamp_ms, computed["dz"], decision, position])
    print(f"Python example strategy processed {input_path} for {symbol}")


if __name__ == "__main__":
    main()
