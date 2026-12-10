"""Runtime configuration for the SODOM backend.

Every path is derived from the repository root so the service can be started
from any working directory. Nothing here writes into UETS.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path


def _repo_root() -> Path:
    # sodom_backend/config.py -> parents[1] is the repository root.
    return Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    root: Path = field(default_factory=_repo_root)

    @property
    def db_root(self) -> Path:
        return Path(os.environ.get("SODOM_DB_ROOT", self.root / "uets_db"))

    @property
    def parquet_root(self) -> Path:
        """Root of the ingest_parquet tree (``uets_db/ingest_parquet``)."""
        return self.db_root / "ingest_parquet"

    @property
    def matched_root(self) -> Path:
        """Root of the pre-merged L2/trade tables written by event_merger."""
        return self.db_root / "matched"

    @property
    def playback_root(self) -> Path:
        return self.db_root / "playback"

    @property
    def live_db_root(self) -> Path:
        return self.db_root / "live_db"

    @property
    def playback_db_root(self) -> Path:
        """Daily runtime stores written by `mode: playback` (`uets_db/playback_db`)."""
        return self.db_root / "playback_db"

    @property
    def live_control_root(self) -> Path:
        return self.db_root / "live_control"

    @property
    def state_dir(self) -> Path:
        path = Path(os.environ.get("SODOM_STATE_DIR", self.root / "sodom_backend" / ".state"))
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def python(self) -> str:
        override = os.environ.get("SODOM_PYTHON")
        if override:
            return override
        for candidate in (
            self.root / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python"),
            self.root / "venv" / "bin" / "python",
        ):
            if candidate.exists():
                return str(candidate)
        return sys.executable

    @property
    def cargo(self) -> str:
        return os.environ.get("SODOM_CARGO", "cargo")

    @property
    def lob_replay(self) -> Path | None:
        override = os.environ.get("SODOM_LOB_REPLAY")
        if override:
            return Path(override)
        exe = "lob_replay.exe" if os.name == "nt" else "lob_replay"
        candidate = self.root / "uets_tools" / "target" / "debug" / exe
        return candidate if candidate.exists() else None

    @staticmethod
    def tick_size(symbol: str) -> float:
        """Exchange tick size used for LOB reconstruction (Binance BTCUSDT = 0.1)."""
        return 0.1 if symbol.upper().startswith("BTC") else 0.01


settings = Settings()
