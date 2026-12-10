"""Stateful example feature implementation used by research and parity tests."""

from collections import deque


class ExampleFeatures:
    def __init__(self, window: int = 5) -> None:
        if window < 1:
            raise ValueError("feature.window must be positive")
        self._prices: deque[float] = deque(maxlen=window)

    def compute_features(self, row: dict[str, float]) -> dict[str, float | None]:
        price = float(row["price"])
        if not (price > 0.0 and price < float("inf")):
            raise ValueError("price must be positive and finite")
        self._prices.append(price)
        return {"dz": price - sum(self._prices) / len(self._prices)}
