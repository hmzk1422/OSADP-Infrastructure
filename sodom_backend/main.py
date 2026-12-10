"""Entry point: ``python -m sodom_backend`` or ``python sodom_backend/main.py``."""

from __future__ import annotations

import argparse
import os
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="SODOM backend")
    parser.add_argument("--host", default=os.environ.get("SODOM_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SODOM_PORT", "8787")))
    parser.add_argument("--reload", action="store_true", help="reload on source changes (development)")
    args = parser.parse_args()

    import uvicorn

    # Import after argparse so `--help` never pays for the heavy imports.
    if args.reload:
        uvicorn.run("sodom_backend.api:app", host=args.host, port=args.port, reload=True)
    else:
        from .api import app

        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())