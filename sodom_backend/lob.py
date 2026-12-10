"""Order-book state for a given moment.

Four sources are supported, in order of fidelity:

1. ``book_state`` — UETS ``lob_replay`` output: a full 20-level ladder per event.
   Read directly; only the hour file containing the requested timestamp is
   touched.
2. ``merged`` — event_merger output with the 20-level ladder attached to each
   row. Only present for hours that were merged.
3. ``orderbook-replay`` — reconstructed here from the raw L2 diff stream by
   applying every absolute level update from the start of the UTC hour up to
   the requested timestamp and keeping the latest quantity per price. This is
   the same input UETS' ``lob_replay`` consumes; the response states that the
   warm start is the hour boundary and that update-id continuity was not
   verified.
4. ``volume-profile`` — **derived** from trades. This is *not* an order book:
   it is the traded volume at each price over a short window, used only when no
   book reconstruction exists, and is labelled as such in the response so the
   UI can show the limitation instead of pretending to have depth.
"""

from __future__ import annotations

import math
import subprocess
import tempfile
import threading
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .catalog import catalog
from .config import settings
from .series import DataError, Window, _files_for_window, _trades, iso

LEVELS = 20
LADDER_COLUMNS = [f"bid_price_{i}" if i == 1 else f"bid_price_{i}" for i in range(1, LEVELS + 1)]


def _ladder_from_row(row: dict[str, Any], time_key: str) -> dict[str, Any]:
    bids, asks = [], []
    for level in range(1, LEVELS + 1):
        if level == 1:
            bp, bq = row.get("best_bid_price"), row.get("best_bid_qty")
            ap, aq = row.get("best_ask_price"), row.get("best_ask_qty")
        else:
            bp, bq = row.get(f"bid_price_{level}"), row.get(f"bid_qty_{level}")
            ap, aq = row.get(f"ask_price_{level}"), row.get(f"ask_qty_{level}")
        if bp is not None:
            bids.append([float(bp), float(bq or 0.0)])
        if ap is not None:
            asks.append([float(ap), float(aq or 0.0)])
    return {
        "t": int(row[time_key]),
        "bids": bids,
        "asks": asks,
        "source": "book",
    }


def _read_at(dataset_id: str, ts_ms: int) -> dict[str, Any] | None:
    """Return the last row at or before ``ts_ms`` from a book dataset."""
    dataset = catalog.dataset(dataset_id)
    if dataset is None:
        return None
    window = Window(ts_ms - 1, ts_ms + 1)
    files = _files_for_window(dataset, window)
    if not files:
        # Fall back one hour earlier so a timestamp just after an hour boundary
        # still shows the last known state.
        window = Window(ts_ms - 3_600_000, ts_ms + 1)
        files = _files_for_window(dataset, window)
    for path in reversed(files):
        try:
            table = pq.read_table(path)
        except Exception:
            continue
        time_col = dataset.time_column
        col = table.column(time_col)
        mask = pc.less_equal(col, pa.scalar(ts_ms, type=col.type))
        if "event_type" in table.column_names and dataset.kind == "merged":
            # merged rows are tagged LOB | TRADE | DEPTH.
            mask = pc.and_(mask, pc.equal(table.column("event_type"), pa.scalar("LOB")))
        eligible = table.filter(mask)
        if eligible.num_rows == 0:
            continue
        row = eligible.slice(eligible.num_rows - 1, 1).to_pylist()[0]
        if row.get("best_bid_price") is None and row.get("best_ask_price") is None:
            continue
        return _ladder_from_row(row, time_col)
    return None


# --------------------------------------------------------------------------- #
# Reconstruct from the raw L2 diff stream (orderbook dataset)
# --------------------------------------------------------------------------- #

_REPLAY_CACHE: "OrderedDict[tuple[str, int], dict[str, Any]]" = OrderedDict()
_REPLAY_LOCK = threading.Lock()
_REPLAY_CACHE_SIZE = 48
_MAX_REPLAY_ROWS = 6_000_000


def _orderbook_hour_file(symbol: str, ts_ms: int) -> tuple[Path, Any] | None:
    dataset = catalog.dataset(f"orderbook:{symbol}")
    if dataset is None:
        return None
    window = Window(ts_ms - 1, ts_ms + 1)
    files = _files_for_window(dataset, window)
    if not files:
        window = Window(ts_ms - 3_600_000, ts_ms + 1)
        files = _files_for_window(dataset, window)
    if not files:
        return None
    return files[-1], dataset


def _replay_orderbook(symbol: str, ts_ms: int, levels: int = LEVELS) -> dict[str, Any] | None:
    """Book from every L2 level update in the UTC hour up to ``ts_ms``.

    The raw dataset stores absolute quantity per price (``0`` removes the
    level), so the book at a moment is the last update per (side, price). The
    file is chronological, therefore the last occurrence wins. This mirrors the
    input of UETS' ``lob_replay`` but does **not** verify update-id continuity
    and warm-starts at the hour boundary; both are reported to the caller.
    """
    found = _orderbook_hour_file(symbol, ts_ms)
    if found is None:
        return None
    path, dataset = found
    cache_key = (str(path), ts_ms // 1000)
    with _REPLAY_LOCK:
        cached = _REPLAY_CACHE.get(cache_key)
        if cached is not None:
            _REPLAY_CACHE.move_to_end(cache_key)
            return cached

    try:
        # Push the timestamp bound into the scan so only matching rows are
        # materialised (an hour holds 2–5 million diffs).
        table = pq.read_table(
            path,
            columns=["event_time", "side", "price", "quantity"],
            filters=[("event_time", "<=", int(ts_ms))],
        )
    except Exception:
        return None
    if table.num_rows == 0 or table.num_rows > _MAX_REPLAY_ROWS:
        return None

    frame = table.select(["side", "price", "quantity"]).to_pandas()
    if frame.empty:
        return None
    frame["price"] = frame["price"].astype(float)
    frame["quantity"] = frame["quantity"].astype(float)
    # Keep the last absolute quantity observed for each price level.
    latest = frame.groupby(["side", "price"], sort=False, as_index=False).tail(1)
    latest = latest[latest["quantity"] > 0.0]
    bids = latest[latest["side"] == "bid"].nlargest(levels, "price")
    asks = latest[latest["side"] == "ask"].nsmallest(levels, "price")
    bid_levels = [[float(p), float(q)] for p, q in zip(bids["price"], bids["quantity"])]
    ask_levels = [[float(p), float(q)] for p, q in zip(asks["price"], asks["quantity"])]
    if not bid_levels or not ask_levels:
        return None
    result = {
        "t": int(ts_ms),
        "bids": bid_levels,
        "asks": ask_levels,
        "source": "orderbook-replay",
        "hour_file": str(path.relative_to(settings.root)) if path.is_relative_to(settings.root) else str(path),
        "events_applied": int(table.num_rows),
    }
    with _REPLAY_LOCK:
        _REPLAY_CACHE[cache_key] = result
        _REPLAY_CACHE.move_to_end(cache_key)
        while len(_REPLAY_CACHE) > _REPLAY_CACHE_SIZE:
            _REPLAY_CACHE.popitem(last=False)
    return result


def _derive_from_trades(ts_ms: int, window_ms: int, tick: float, bounded: bool) -> dict[str, Any] | None:
    """Traded-volume-by-price over a short trailing window (not an order book)."""
    window = Window(ts_ms - window_ms, ts_ms + 1)
    try:
        table, source = _trades("BTCUSDT", window)
    except DataError:
        return None
    if table.num_rows == 0:
        return None
    price = table.column("price").to_numpy(zero_copy_only=False)
    qty = table.column("qty").to_numpy(zero_copy_only=False)
    maker = table.column("buyer_is_maker").to_numpy(zero_copy_only=False).astype(bool)
    ticks = np.rint(price / tick).astype(np.int64)
    # Price-weighted bounds would be reconstructed by callers; here we only need
    # the levels that traded, plus a synthetic hull built from their notional.
    levels: dict[int, dict[str, float]] = {}
    for tk, q, m in zip(ticks, qty, maker):
        cell = levels.setdefault(int(tk), {"buy": 0.0, "sell": 0.0})
        cell["sell" if m else "buy"] += float(q)
    return {
        "t": ts_ms,
        "kind": "volume-profile",
        "bids": [],
        "asks": [],
        "boundedToWindowMs": window_ms,
        "labels": {
            "buy": "buy-side aggressed volume at price",
            "sell": "sell-side aggressed volume at price",
        },
        "levels": [
            {"p": round(tk * tick, 8), "buy": v["buy"], "sell": v["sell"]}
            for tk, v in sorted(levels.items())
        ],
        "source": source,
        "limitation": (
            "No reconstructed order book exists at this timestamp. These are traded "
            "volumes at price, not resting bid/ask depth."
        ),
    }


def book_at(symbol: str, ts_ms: int, profile_window_ms: int | None = None, tick: float | None = None) -> dict[str, Any]:
    tick = tick or settings.tick_size(symbol)
    ts_ms = int(ts_ms)

    for dataset_id, label in ((f"book_state:{symbol}", "book_state"), (f"merged:{symbol}", "merged")):
        snapshot = _read_at(dataset_id, ts_ms)
        if snapshot is not None:
            bid_vol = sum(q for _p, q in snapshot["bids"])
            ask_vol = sum(q for _p, q in snapshot["asks"])
            return {
                "symbol": symbol,
                "requested_ts": ts_ms,
                "state_ts": snapshot["t"],
                "stale_ms": ts_ms - snapshot["t"],
                "kind": "book",
                "origin": label,
                "bids": snapshot["bids"],
                "asks": snapshot["asks"],
                "totals": {"bid_qty": bid_vol, "ask_qty": ask_vol},
                "levels_returned": min(len(snapshot["bids"]), len(snapshot["asks"])),
                "spread": (
                    round(snapshot["asks"][0][0] - snapshot["bids"][0][0], 8)
                    if snapshot["bids"] and snapshot["asks"]
                    else None
                ),
                "mid": (
                    round((snapshot["asks"][0][0] + snapshot["bids"][0][0]) / 2.0, 8)
                    if snapshot["bids"] and snapshot["asks"]
                    else None
                ),
                "limitation": (
                    f"Reconstructed by UETS lob_replay from the L2 diff stream ({label}). "
                    "Depth beyond level 20 is not part of this dataset."
                ),
            }

    replay = _replay_orderbook(symbol, ts_ms)
    if replay is not None:
        bid_vol = sum(q for _p, q in replay["bids"])
        ask_vol = sum(q for _p, q in replay["asks"])
        best_bid, best_ask = replay["bids"][0][0], replay["asks"][0][0]
        return {
            "symbol": symbol,
            "requested_ts": ts_ms,
            "state_ts": replay["t"],
            "stale_ms": 0,
            "kind": "book",
            "origin": "orderbook-replay",
            "bids": replay["bids"],
            "asks": replay["asks"],
            "totals": {"bid_qty": bid_vol, "ask_qty": ask_vol},
            "levels_returned": min(len(replay["bids"]), len(replay["asks"])),
            "spread": round(best_ask - best_bid, 8),
            "mid": round((best_ask + best_bid) / 2.0, 8),
            "events_applied": replay["events_applied"],
            "hour_file": replay["hour_file"],
            "warm_start": "UTC hour boundary (book starts empty)",
            "continuity_verified": False,
            "limitation": (
                "Reconstructed from the raw L2 diff stream: every level update from the "
                "start of the UTC hour to this timestamp was applied, keeping the last "
                "absolute quantity per price. Exchange update-id continuity is not "
                "re-verified here; run UETS lob_replay for a continuity-checked book. "
                "Depth beyond 20 levels is not included."
            ),
        }

    if profile_window_ms:
        profile = _derive_from_trades(ts_ms, profile_window_ms, tick, bounded=False)
        if profile is not None:
            return {"symbol": symbol, "requested_ts": ts_ms, "state_ts": profile["t"], "stale_ms": 0, **profile}

    return {
        "symbol": symbol,
        "requested_ts": ts_ms,
        "kind": "unavailable",
        "bids": [],
        "asks": [],
        "limitation": (
            "No order-book state available at this timestamp: no book_state/merged row "
            "and no raw L2 hour file was found for this time. The raw orderbook dataset "
            "ends 2026-09-01; LOB reconstruction requires a file covering the timestamp."
        ),
    }


def book_range(symbol: str, start_ms: int, end_ms: int, max_states: int = 4000) -> dict[str, Any]:
    """Return a time-ordered list of book top-of-book states inside a window."""
    dataset = catalog.dataset(f"book_state:{symbol}") or catalog.dataset(f"merged:{symbol}")
    if dataset is None:
        raise DataError(f"no reconstructed book dataset for {symbol}. Run UETS lob_replay first.")
    files = _files_for_window(dataset, Window(start_ms, end_ms))
    if not files:
        raise DataError("no book files in window")
    rows: list[dict[str, Any]] = []
    for path in files:
        table = pq.read_table(path)
        col = table.column(dataset.time_column)
        mask = pc.and_(
            pc.greater_equal(col, pa.scalar(start_ms, type=col.type)),
            pc.less(col, pa.scalar(end_ms, type=col.type)),
        )
        if "event_type" in table.column_names and dataset.kind == "merged":
            mask = pc.and_(mask, pc.equal(table.column("event_type"), pa.scalar("LOB")))
        filtered = table.filter(mask)
        if filtered.num_rows > max_states // max(1, len(files)) + 1:
            filtered = filtered.slice(0, max_states // max(1, len(files)) + 1)
        for row in filtered.to_pylist():
            rows.append(
                {
                    "t": int(row[dataset.time_column]),
                    "bid": row.get("best_bid_price"),
                    "bid_qty": row.get("best_bid_qty"),
                    "ask": row.get("best_ask_price"),
                    "ask_qty": row.get("best_ask_qty"),
                }
            )
    rows.sort(key=lambda r: r["t"])
    return {"symbol": symbol, "source": dataset.kind, "states": rows[:max_states]}


# --------------------------------------------------------------------------- #
# Optional: run the canonical UETS replay binary
# --------------------------------------------------------------------------- #


def lob_replay_available() -> dict[str, Any]:
    binary = settings.lob_replay
    return {
        "available": binary is not None,
        "path": str(binary) if binary else None,
        "usage": "lob_replay columnar --input <hour.parquet> --output <out.parquet> --tick-size <t> --levels 20 --snapshot-policy every_event",
    }


def reconstruct_hour(symbol: str, day: str, hour: int, tick: float | None = None) -> dict[str, Any]:
    """Run ``lob_replay columnar`` for one hour and report the produced file.

    Long-running by nature (millions of diffs per hour); the endpoint is exposed
    for completeness but the main chart relies on precomputed ``book_state``.
    """
    binary = settings.lob_replay
    if binary is None:
        raise DataError(
            "lob_replay binary not found; build uets_tools/pipelines/lob_builder "
            "(cargo build --release --bin lob_replay) or set SODOM_LOB_REPLAY"
        )
    source = settings.parquet_root / symbol / "orderbook" / day / f"{hour:02d}.parquet"
    if not source.exists():
        raise DataError(f"source hour file not found: {source}")
    out_dir = settings.state_dir / "lob"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{symbol}_{day}_{hour:02d}.parquet"
    command = [
        str(binary),
        "columnar",
        "--input",
        str(source),
        "--output",
        str(out),
        "--tick-size",
        str(tick or settings.tick_size(symbol)),
        "--levels",
        str(LEVELS),
        "--snapshot-policy",
        "every_event",
    ]
    started = datetime.now(timezone.utc)
    completed = subprocess.run(command, capture_output=True, text=True, timeout=1_800, cwd=str(settings.root))
    if completed.returncode != 0:
        raise DataError(f"lob_replay failed: {completed.stderr[-2000:]}")
    return {
        "output": str(out),
        "started": started.isoformat(),
        "command": command,
        "stdout": completed.stdout[-2000:],
    }