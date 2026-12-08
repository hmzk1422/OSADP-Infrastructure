import { useEffect, useState } from "react";
import { api, fmt, type RawRecordResponse, type TradesResponse } from "../api";
import { useStore } from "../store";
import type { FootprintHover } from "./FootprintPane";

/**
 * Underlying records for the selected instant.
 *
 * Left: the exact rows the chart is built from (trades from the active dataset).
 * Right: the unmodified source record straight out of the parquet file.
 */
export function DataInspector({ hover }: { hover: FootprintHover | null }) {
  const { selectedTs, candles, source, book, setLayout } = useStore();
  const [trades, setTrades] = useState<TradesResponse | null>(null);
  const [raw, setRaw] = useState<RawRecordResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!selectedTs || !source) return;
    let alive = true;
    setBusy(true);
    setError(null);
    const startMs = selectedTs - 2000;
    const endMs = selectedTs + 8000;
    const datasetId = source.id;
    const handle = window.setTimeout(async () => {
      try {
        const [tradePayload, rawPayload] = await Promise.all([
          api.trades({
            symbol: source.symbol ?? "BTCUSDT",
            start: new Date(startMs).toISOString(),
            end: new Date(endMs).toISOString(),
            limit: 40,
          }),
          api.record({ dataset_id: datasetId, ts: Math.round(selectedTs), limit: 1 }).catch(() => null),
        ]);
        if (!alive) return;
        setTrades(tradePayload);
        setRaw(rawPayload);
      } catch (err) {
        if (alive) setError(err instanceof Error ? err.message : String(err));
      } finally {
        if (alive) setBusy(false);
      }
    }, 120);
    return () => {
      alive = false;
      window.clearTimeout(handle);
    };
  }, [selectedTs, source]);

  const bar = candles?.bars.find((b) => b.t === Math.floor((selectedTs ?? 0) / (candles.interval_seconds * 1000)) * candles.interval_seconds * 1000);

  return (
    <div className="inspector" style={{ height: 176 }}>
      <div className="inspector-head">
        <span className="title" style={{ color: "var(--text-0)" }}>
          Data inspector
        </span>
        <span className="faint">
          {selectedTs ? `${fmt.dateTime(selectedTs)} UTC` : "no selection"}
        </span>
        {busy ? <span className="spinner" /> : null}
        <div className="grow" />
        <button className="btn ghost sm" onClick={() => setLayout({ inspectorOpen: false })} title="Hide (i)">
          ✕
        </button>
      </div>

      <div className="inspector-body">
        <div className="inspector-section">
          <h4>Selected bar / cell</h4>
          {hover ? (
            <dl className="kv">
              <dt>Footprint level</dt>
              <dd>{fmt.price(hover.price)}</dd>
              <dt>Buy / sell</dt>
              <dd>
                <span className="buy">{fmt.qty(hover.buy)}</span> /{" "}
                <span className="sell">{fmt.qty(hover.sell)}</span>
              </dd>
              <dt>Imbalance</dt>
              <dd className={hover.imbalance >= 0 ? "buy" : "sell"}>
                {(hover.imbalance * 100).toFixed(1)}%
              </dd>
              <dt>Trades at level</dt>
              <dd>{hover.n}</dd>
            </dl>
          ) : bar ? (
            <dl className="kv">
              <dt>OHLC</dt>
              <dd>
                {fmt.price(bar.o)} / {fmt.price(bar.h)} / {fmt.price(bar.l)} / {fmt.price(bar.c)}
              </dd>
              <dt>Volume</dt>
              <dd>{fmt.qty(bar.v)}</dd>
              <dt>Buy / sell vol</dt>
              <dd>
                <span className="buy">{fmt.qty(bar.buyV)}</span> /{" "}
                <span className="sell">{fmt.qty(bar.sellV)}</span>
              </dd>
              <dt>Trades</dt>
              <dd>{bar.n.toLocaleString("en-US")}</dd>
              <dt>Book</dt>
              <dd>
                {book?.kind === "book"
                  ? `${book.bids?.[0]?.[0] ?? "—"} / ${book.asks?.[0]?.[0] ?? "—"} (Δ${book.stale_ms ?? 0}ms)`
                  : (book?.kind ?? "—")}
              </dd>
            </dl>
          ) : (
            <div className="faint">Hover the chart to inspect a bar or price level.</div>
          )}

          <h4 style={{ marginTop: 8 }}>Raw source record</h4>
          {error ? <div className="note err">{error}</div> : null}
          {raw ? (
            <>
              <div className="faint" style={{ fontSize: 10, marginBottom: 4 }}>
                {raw.dataset} · {raw.source_file.split("/").slice(-2).join("/")}
              </div>
              <pre className="code" style={{ maxHeight: 74 }}>
                {JSON.stringify(raw.rows[0] ?? {}, null, 1)}
              </pre>
            </>
          ) : (
            <div className="faint" style={{ fontSize: 10.5 }}>
              No row at this instant in the active dataset.
            </div>
          )}
        </div>

        <div className="inspector-section">
          <h4>
            Trades near selection{" "}
            {trades ? <span className="badge-count">{trades.total_in_window}</span> : null}
          </h4>
          {trades ? (
            <table className="data">
              <thead>
                <tr>
                  <th>time</th>
                  <th style={{ textAlign: "right" }}>price</th>
                  <th style={{ textAlign: "right" }}>qty</th>
                  <th>aggressor</th>
                </tr>
              </thead>
              <tbody>
                {trades.rows.slice(0, 12).map((row) => (
                  <tr key={row.agg_trade_id}>
                    <td className="num">{fmt.time(row.ts, true)}</td>
                    <td className="num">{fmt.price(row.price)}</td>
                    <td className="num">{fmt.qty(row.qty)}</td>
                    <td className={row.buyer_is_maker ? "sell" : "buy"}>
                      {row.buyer_is_maker ? "sell" : "buy"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <div className="faint">{busy ? "loading…" : "no trades loaded"}</div>
          )}
        </div>
      </div>
    </div>
  );
}
