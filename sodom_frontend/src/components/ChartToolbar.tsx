import { fmt } from "../api";
import { TIMEFRAMES, useStore } from "../store";

/** Source selector, timeframe, navigation and panel toggles. */
export function ChartToolbar() {
  const {
    sources,
    sourceId,
    selectSource,
    source,
    interval,
    setInterval,
    candles,
    hoveredBar,
    layout,
    setLayout,
    loading,
    reload,
    shiftWindow,
    range,
  } = useStore();

  const lastBar = hoveredBar ?? candles?.bars.at(-1) ?? null;
  const prev = candles?.bars.at(-2) ?? null;
  const change = lastBar && prev ? lastBar.c - prev.c : 0;
  const changePct = lastBar && prev && prev.c ? (change / prev.c) * 100 : 0;

  const market = sources?.market ?? [];
  const totalSources = market.length + (sources?.playbacks.length ?? 0) + (sources?.sessions.length ?? 0);

  return (
    <div className="chart-toolbar">
      <select
        className="select"
        value={sourceId ?? ""}
        onChange={(event) => selectSource(event.target.value)}
        title="Data source"
        style={{ maxWidth: 340 }}
      >
        {market.length > 0 ? (
          <optgroup label="Market datasets">
            {market.map((option) => (
              <option key={option.id} value={option.id}>
                {option.symbol} · {option.label.replace(/^.*?·\s*/, "")}
              </option>
            ))}
          </optgroup>
        ) : null}
        {sources?.playbacks.length ? (
          <optgroup label={`Playback studies (${sources.playbacks.length}) — results only`}>
            {sources.playbacks.slice(0, 60).map((option) => (
              <option key={option.id} value={`playback:${option.id}`} disabled>
                {option.strategy} · {option.method} · {option.created_at_utc?.slice(0, 10) ?? ""}
              </option>
            ))}
          </optgroup>
        ) : null}
        {sources?.sessions.length ? (
          <optgroup label={`Live sessions (${sources.sessions.length})`}>
            {sources.sessions.map((option) => (
              <option key={option.id} value={`live:${option.id}`} disabled>
                {option.label} · chart unavailable
              </option>
            ))}
          </optgroup>
        ) : null}
      </select>

      <div className="group">
        {TIMEFRAMES.map((tf) => (
          <button
            key={tf.seconds}
            className={`tf${interval === tf.seconds ? " active" : ""}`}
            onClick={() => setInterval(tf.seconds)}
            title={`${tf.label} candles`}
          >
            {tf.label}
          </button>
        ))}
      </div>

      <div className="sep" />

      <div className="group">
        <button className="btn ghost sm" onClick={() => shiftWindow(-1)} title="Previous window (←)">
          ◀◀
        </button>
        <button className="btn ghost sm" onClick={() => shiftWindow(-0.5)} title="Back half a window">
          ◀
        </button>
        <button className="btn ghost sm" onClick={() => shiftWindow(0.5)} title="Forward half a window">
          ▶
        </button>
        <button className="btn ghost sm" onClick={() => shiftWindow(1)} title="Next window (→)">
          ▶▶
        </button>
        <button className="btn ghost sm" onClick={reload} title="Reload (r)">
          ↻
        </button>
      </div>

      <div className="sep" />

      <div className="group">
        <button
          className={`btn sm${layout.footprintOpen ? " active" : ""}`}
          onClick={() => setLayout({ footprintOpen: !layout.footprintOpen })}
          title="Toggle footprint (f)"
        >
          Footprint
        </button>
        <button
          className={`btn sm${layout.lobOpen ? " active" : ""}`}
          onClick={() => setLayout({ lobOpen: !layout.lobOpen })}
          title="Toggle book (o)"
        >
          Book
        </button>
        <button
          className={`btn sm${layout.inspectorOpen ? " active" : ""}`}
          onClick={() => setLayout({ inspectorOpen: !layout.inspectorOpen })}
          title="Toggle inspector (i)"
        >
          Inspector
        </button>
      </div>

      <div className="grow" />

      <div className="ohlc">
        {lastBar ? (
          <>
            <span>
              <span className="k">O</span> <span className="v">{fmt.price(lastBar.o)}</span>
            </span>
            <span>
              <span className="k">H</span> <span className="v">{fmt.price(lastBar.h)}</span>
            </span>
            <span>
              <span className="k">L</span> <span className="v">{fmt.price(lastBar.l)}</span>
            </span>
            <span>
              <span className="k">C</span>{" "}
              <span className={`v ${change >= 0 ? "up" : "down"}`}>{fmt.price(lastBar.c)}</span>
            </span>
            <span className={change >= 0 ? "up" : "down"}>
              {change >= 0 ? "+" : ""}
              {fmt.price(change, 1)} ({changePct >= 0 ? "+" : ""}
              {changePct.toFixed(3)}%)
            </span>
            <span>
              <span className="k">V</span> <span className="v">{fmt.compact(lastBar.v)}</span>
            </span>
            <span>
              <span className="k">Δ</span>{" "}
              <span className="v">
                <span className="buy">{fmt.compact(lastBar.buyV)}</span>/
                <span className="sell">{fmt.compact(lastBar.sellV)}</span>
              </span>
            </span>
          </>
        ) : (
          <span className="faint">no bar</span>
        )}
      </div>

      <div className="pill" title="Loaded window (UTC)">
        {range ? `${fmt.dateTime(range.start)} → ${fmt.dateTime(range.end)}` : "—"}
        <span className="faint"> · {totalSources} sources</span>
        {loading ? " · …" : ""}
        {source?.coverage ? ` · ${source.coverage.start}..${source.coverage.end}` : ""}
      </div>
    </div>
  );
}
