import { useEffect, useMemo, useRef } from "react";
import { fmt } from "../api";
import { useStore } from "../store";

/** Order-book ladder for the selected instant, plus a top-of-book history strip. */
export function LobPane() {
  const { book, bookLoading, bookRange, selectedTs } = useStore();

  const maxQty = useMemo(() => {
    if (!book) return 1;
    const all = [...(book.bids ?? []), ...(book.asks ?? [])].map(([, q]) => q);
    return all.length ? Math.max(...all) : 1;
  }, [book]);

  const spread = useMemo(() => {
    if (!book || book.kind !== "book") return null;
    const bestBid = (book.bids ?? [])[0]?.[0];
    const bestAsk = (book.asks ?? [])[0]?.[0];
    if (bestBid === undefined || bestAsk === undefined) return null;
    return { abs: bestAsk - bestBid, bps: ((bestAsk - bestBid) / bestBid) * 10_000 };
  }, [book]);

  if (bookLoading && !book) {
    return (
      <div className="loading-line" style={{ padding: 12 }}>
        <span className="spinner" /> loading book…
      </div>
    );
  }

  if (!book) {
    return (
      <div className="note" style={{ margin: 8 }}>
        Select a timestamp on the chart to inspect book state.
      </div>
    );
  }

  if (book.kind === "unavailable") {
    return (
      <div style={{ padding: 8, display: "flex", flexDirection: "column", gap: 8 }}>
        <div className="note warn">{book.limitation}</div>
        {bookRange && bookRange.states.length > 0 ? (
          <TopOfBookHistory states={bookRange.states} selectedTs={selectedTs} />
        ) : null}
      </div>
    );
  }

  if (book.kind === "volume-profile") {
    const levels = [...(book.levels ?? [])].sort((a, b) => b.p - a.p);
    const max = Math.max(1, ...levels.map((l) => l.buy + l.sell));
    return (
      <div style={{ display: "flex", flexDirection: "column", height: "100%", minHeight: 0 }}>
        <div className="note warn" style={{ margin: 6 }}>
          {book.limitation}
        </div>
        <div className="lob-ladder grow">
          {levels.map((level) => (
            <div className="lob-row" key={level.p}>
              <div className="bar" style={{ right: 0, width: `${((level.buy + level.sell) / max) * 100}%` }} />
              <span className="px">{fmt.price(level.p)}</span>
              <span className="qty">
                <span className="buy">{fmt.qty(level.buy)}</span> / <span className="sell">{fmt.qty(level.sell)}</span>
              </span>
            </div>
          ))}
        </div>
      </div>
    );
  }

  const asks = [...(book.asks ?? [])].sort((a, b) => b[0] - a[0]);
  const bids = [...(book.bids ?? [])].sort((a, b) => b[0] - a[0]);
  const stale = book.stale_ms ?? 0;

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "100%", minHeight: 0 }}>
      <div
        className="row spread"
        style={{ padding: "3px 8px", borderBottom: "1px solid var(--line)", fontFamily: "var(--mono)", fontSize: 10 }}
      >
        <span className="faint">
          {book.origin ?? book.source ?? "book"} · {book.levels_returned ?? asks.length} lv
        </span>
        <span className={stale > 1000 ? "warn" : "faint"}>
          {selectedTs ? fmt.time(selectedTs, true) : ""} · Δ{stale}ms
        </span>
      </div>

      <div className="lob-ladder grow">
        <div className="lob-side">
          {asks.map(([price, qty], index) => (
            <div className={`lob-row ask${index === asks.length - 1 ? " best" : ""}`} key={`a${price}`}>
              <div className="bar" style={{ right: 0, width: `${(qty / maxQty) * 100}%` }} />
              <span className="px">{fmt.price(price)}</span>
              <span className="qty">{fmt.qty(qty)}</span>
            </div>
          ))}
        </div>

        <div className="lob-spread">
          <span>
            {spread ? `spread ${fmt.price(spread.abs, 2)}` : "spread —"}
            {spread ? ` · ${spread.bps.toFixed(2)} bps` : ""}
          </span>
          <span>
            Σb {fmt.qty(book.totals?.bid_qty)} / Σa {fmt.qty(book.totals?.ask_qty)}
          </span>
        </div>

        <div className="lob-side">
          {bids.map(([price, qty], index) => (
            <div className={`lob-row bid${index === 0 ? " best" : ""}`} key={`b${price}`}>
              <div className="bar" style={{ right: 0, width: `${(qty / maxQty) * 100}%` }} />
              <span className="px">{fmt.price(price)}</span>
              <span className="qty">{fmt.qty(qty)}</span>
            </div>
          ))}
        </div>
      </div>

      {bookRange && bookRange.states.length > 1 ? (
        <div style={{ borderTop: "1px solid var(--line)", padding: 4, height: 58, flex: "0 0 auto" }}>
          <TopOfBookHistory states={bookRange.states} selectedTs={selectedTs} compact />
        </div>
      ) : null}
    </div>
  );
}

function TopOfBookHistory({
  states,
  selectedTs,
  compact,
}: {
  states: { t: number; bid: number | null; ask: number | null }[];
  selectedTs: number | null;
  compact?: boolean;
}) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  const width = compact ? 320 : 300;
  const height = compact ? 48 : 80;

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = rect.width || width;
    const h = rect.height || height;
    canvas.width = w * dpr;
    canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const valid = states.filter((s) => s.bid !== null && s.ask !== null);
    if (valid.length < 2) {
      ctx.fillStyle = "#6f7c8a";
      ctx.font = "10px Inter, sans-serif";
      ctx.fillText("no top-of-book history", 4, h / 2);
      return;
    }
    const prices = valid.flatMap((s) => [s.bid as number, s.ask as number]);
    const min = Math.min(...prices);
    const max = Math.max(...prices);
    const y = (p: number) => h - 4 - ((p - min) / (max - min || 1)) * (h - 8);
    const t0 = valid[0].t;
    const t1 = valid[valid.length - 1].t;
    const x = (t: number) => ((t - t0) / (t1 - t0 || 1)) * w;

    for (const [key, color] of [
      ["bid", "#3fb950"],
      ["ask", "#e05252"],
    ] as const) {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.beginPath();
      valid.forEach((s, i) => {
        const px = x(s.t);
        const py = y((s[key] as number) ?? min);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }

    if (selectedTs) {
      ctx.strokeStyle = "rgba(76,158,255,0.7)";
      ctx.beginPath();
      ctx.moveTo(x(selectedTs), 0);
      ctx.lineTo(x(selectedTs), h);
      ctx.stroke();
    }

    ctx.fillStyle = "#5c6773";
    ctx.font = "9px JetBrains Mono, monospace";
    ctx.fillText(`${valid.length} states`, 3, 9);
  }, [states, selectedTs, width, height]);

  return <canvas ref={ref} style={{ width: "100%", height: "100%", display: "block" }} />;
}
