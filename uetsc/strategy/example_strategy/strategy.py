"""Pure example decision rule mirroring the compiled UETS-H bundle."""


class ExampleStrategy:
    def __init__(self, long_above: float = 1.0, short_below: float = -1.0) -> None:
        if short_below >= long_above:
            raise ValueError("rules require short_below < long_above")
        self.long_above = float(long_above)
        self.short_below = float(short_below)

    def strategy(self, features: dict[str, float | None], position: int) -> tuple[int, int]:
        """Return (decision, resulting position); decisions are 1/-1/0/2."""
        dz = features.get("dz")
        if position == 0 and dz is not None:
            if dz > self.long_above:
                return 1, 1
            if dz < self.short_below:
                return -1, -1
        return 0, position
