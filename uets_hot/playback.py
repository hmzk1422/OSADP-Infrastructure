#!/usr/bin/env python3
"""CLI shim for UETS playback."""
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from uets_tools.pipelines.uets_trades.src.playback_online import main

if __name__ == "__main__":
    sys.exit(main())
