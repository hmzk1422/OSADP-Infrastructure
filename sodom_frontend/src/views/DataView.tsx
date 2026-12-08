import { useEffect, useMemo, useState } from "react";
import {
  api,
  fmt,
  type Dataset,
  type LiveSessionDetail,
  type PlaybackDetail,
  type SourceOption,
} from "../api";
import { useStore } from "../store";

type Tab = "markets" | "live" | "playbacks";

export function DataView() {
  const { datasets, sources, selectSource, setView } = useStore();
  const [tab, setTab] = useState<Tab>("markets");

  return (
    <div className="view">
      <div className="view-head">
        <h1>Data</h1>
        <p>
          Discovered from <span className="mono">uets_db</span>. Only sources present on disk are listed;
          capabilities reflect each dataset's actual schema.
        </p>
      </div>

      <div className="tabs">
        <button className={tab === "markets" ? "active" : ""} onClick={() => setTab("markets")}>
          Market datasets <span className="badge-count">{datasets.length}</span>
        </button>
        <button className={tab === "live" ? "active" : ""} onClick={() => setTab("live")}>
          Live sessions <span className="badge-count">{sources?.sessions.length ?? 0}</span>
        </button>
        <button className={tab === "playbacks" ? "active" : ""} onClick={() => setTab("playbacks")}>
          Playbacks <span className="badge-count">{sources?.playbacks.length ?? 0}</span>
        </button>
      </div>

      {tab === "markets" ? (
        <Markets onOpen={(id) => { selectSource(id); setView("chart"); }} />
      ) : null}
      {tab === "live" ? <LiveSessions /> : null}
      {tab === "playbacks" ? <Playbacks onOpen={() => setView("chart")} /> : null}
    </div>
  );
}

function Markets({ onOpen }: { onOpen: (id: string) => void }) {
  const { datasets, sourceId, selectSource } = useStore();
  const [selectedId, setSelectedId] = useState<string | null>(datasets[0]?.id ?? null);

  useEffect(() => {
    if (!selectedId && datasets.length) setSelectedId(datasets[0].id);
  }, [datasets, selectedId]);

  const selected: Dataset | undefined = datasets.find((d) => d.id === selectedId);

  return (
    <div className="grid-side">
      <div className="panel">
        <div className="panel-head">
          Market datasets
          <div className="grow" />
          <span className="faint">instrument · source · coverage</span>
        </div>
        <table className="data">
          <thead>
            <tr>
              <th>dataset</th>
              <th>instrument</th>
              <th>source</th>
              <th>coverage (UTC)</th>
              <th style={{ textAlign: "right" }}>days</th>
              <th>capabilities</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {datasets.map((dataset) => (
              <tr
                key={dataset.id}
                className={`clickable${dataset.id === selectedId ? " selected" : ""}`}
                onClick={() => setSelectedId(dataset.id)}
              >
                <td>{dataset.label}</td>
                <td className="mono">{dataset.symbol}</td>
                <td className="mono faint">{dataset.source}</td>
                <td className="num">
                  {dataset.coverage.start} → {dataset.coverage.end}
                </td>
                <td className="num">{dataset.coverage.days_available}</td>
                <td>
                  {dataset.capabilities
                    .filter((c) => ["candles", "footprint", "lob", "depth-profile"].includes(c))
                    .map((capability) => (
                      <span className="tag" key={capability} style={{ marginRight: 3 }}>
                        {capability}
                      </span>
                    ))}
                </td>
                <td>
                  {dataset.capabilities.includes("candles") ? (
                    <button
                      className={`btn sm${sourceId === dataset.id ? " active" : ""}`}
                      onClick={(event) => {
                        event.stopPropagation();
                        selectSource(dataset.id);
                        onOpen(dataset.id);
                      }}
                    >
                      {sourceId === dataset.id ? "on chart" : "open"}
                    </button>
                  ) : (
                    <span className="faint" style={{ fontSize: 10 }}>
                      chart: needs book
                    </span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {datasets.length === 0 ? (
          <div className="note warn" style={{ margin: 10 }}>
            No datasets discovered under uets_db/ingest_parquet.
          </div>
        ) : null}
      </div>

      <div className="panel">
        <div className="panel-head">Dataset detail</div>
        {selected ? (
          <div className="panel-body col" style={{ gap: 10 }}>
            <dl className="kv">
              <dt>id</dt>
              <dd>{selected.id}</dd>
              <dt>instrument</dt>
              <dd>{selected.symbol}</dd>
              <dt>source</dt>
              <dd>{selected.source}</dd>
              <dt>layout</dt>
              <dd>{selected.layout}</dd>
              <dt>files</dt>
              <dd>{selected.file_count.toLocaleString("en-US")}</dd>
              <dt>known records</dt>
              <dd>{selected.record_count ? selected.record_count.toLocaleString("en-US") : "not counted"}</dd>
              <dt>time column</dt>
              <dd>
                {selected.time_column} ({selected.time_unit}, UTC)
              </dd>
              <dt>validation</dt>
              <dd>
                <span className={`tag ${selected.validation.status === "ok" ? "ok" : "warn"}`}>
                  {selected.validation.status}
                </span>{" "}
                <span className="faint">{selected.validation.sampled_file.split(/[\\/]/).slice(-2).join("/")}</span>
              </dd>
              {selected.coverage.days_missing_in_range.length ? (
                <>
                  <dt>gaps</dt>
                  <dd>
                    {selected.coverage.days_missing_in_range.length} day(s) missing, first{" "}
                    {selected.coverage.days_missing_in_range[0]}
                  </dd>
                </>
              ) : null}
            </dl>

            <div>
              <h4 style={{ margin: "0 0 4px", fontSize: 10, color: "var(--text-2)", letterSpacing: "0.08em" }}>
                SCHEMA
              </h4>
              <div style={{ maxHeight: 170, overflow: "auto", border: "1px solid var(--line)" }}>
                <table className="data">
                  <tbody>
                    {selected.schema.map((column) => (
                      <tr key={column.name}>
                        <td className="mono">{column.name}</td>
                        <td className="mono faint" style={{ textAlign: "right" }}>
                          {column.type}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="note">{selected.notes}</div>
            {selected.validation.problems.length ? (
              <div className="note warn">{selected.validation.problems.join("; ")}</div>
            ) : null}
          </div>
        ) : null}
      </div>
    </div>
  );
}

function LiveSessions() {
  const { sources } = useStore();
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<LiveSessionDetail | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      return;
    }
    let alive = true;
    api
      .session(selectedId)
      .then((payload) => alive && setDetail(payload))
      .catch((err) => alive && setError(String(err)));
    return () => {
      alive = false;
    };
  }, [selectedId]);

  const sessions = sources?.sessions ?? [];

  return (
    <div className="grid-side">
      <div className="panel">
        <div className="panel-head">Recorded live sessions</div>
        <table className="data">
          <thead>
            <tr>
              <th>session</th>
              <th>instances</th>
              <th style={{ textAlign: "right" }}>trades</th>
              <th style={{ textAlign: "right" }}>snapshots</th>
              <th>decoded</th>
            </tr>
          </thead>
          <tbody>
            {sessions.map((session) => (
              <tr
                key={session.id}
                className={`clickable${session.id === selectedId ? " selected" : ""}`}
                onClick={() => setSelectedId(session.id)}
              >
                <td className="mono">{session.id}</td>
                <td className="mono faint">{(session.instances ?? []).join(", ")}</td>
                <td className="num">{session.trade_count ?? "—"}</td>
                <td className="num">{session.portfolio_count?.toLocaleString("en-US") ?? "—"}</td>
                <td>
                  {session.chart_available ? (
                    <span className="tag ok">rocksdb · bincode</span>
                  ) : (
                    <span className="tag warn">reader unavailable</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {sessions.length === 0 ? (
          <div className="note warn" style={{ margin: 10 }}>
            No session stores found under uets_db/live_db.
          </div>
        ) : null}
      </div>

      <div className="panel">
        <div className="panel-head">Session detail</div>
        {error ? <div className="note err" style={{ margin: 10 }}>{error}</div> : null}
        {detail ? (
          <div className="panel-body col" style={{ gap: 10 }}>
            <dl className="kv">
              <dt>session</dt>
              <dd>{detail.session_id}</dd>
              <dt>day</dt>
              <dd>{detail.day}</dd>
              <dt>instances</dt>
              <dd>{detail.instances.join(", ") || "—"}</dd>
              <dt>storage</dt>
              <dd>{detail.storage}</dd>
              <dt>decoded trades</dt>
              <dd>{(detail.counts?.trades ?? detail.trade_count ?? 0).toLocaleString("en-US")}</dd>
              <dt>equity snapshots</dt>
              <dd>{(detail.counts?.portfolios ?? detail.portfolio_count ?? 0).toLocaleString("en-US")}</dd>
              <dt>telemetry</dt>
              <dd>{(detail.counts?.telemetry ?? detail.telemetry_count ?? 0).toLocaleString("en-US")}</dd>
            </dl>
            {detail.decode_error ? <div className="note err">{detail.decode_error}</div> : null}
            {detail.decode_errors?.length ? (
              <div className="note warn">
                {detail.decode_errors.map((item) => `${item.store}: ${item.error}`).join("; ")}
              </div>
            ) : null}
            {detail.equity?.length ? (
              <div className="note">
                Equity path: {(detail.equity[0]?.equity ?? 0).toFixed(2)} →{" "}
                {(detail.equity[detail.equity.length - 1]?.equity ?? 0).toFixed(2)} across{" "}
                {detail.equity.length.toLocaleString("en-US")} sampled snapshots
                {detail.start_ms && detail.end_ms
                  ? ` (${new Date(detail.start_ms).toISOString()} → ${new Date(detail.end_ms).toISOString()})`
                  : ""}
                .
              </div>
            ) : null}
            {detail.trades?.length ? (
              <div>
                <h4 style={{ margin: "0 0 4px", fontSize: 10, color: "var(--text-2)" }}>
                  TRADES ({detail.trades.length} shown)
                </h4>
                <div className="scroll-y" style={{ maxHeight: 220, border: "1px solid var(--line)" }}>
                  <table className="data">
                    <thead>
                      <tr>
                        <th>time</th>
                        <th>decision</th>
                        <th style={{ textAlign: "right" }}>entry</th>
                        <th style={{ textAlign: "right" }}>exit</th>
                        <th style={{ textAlign: "right" }}>qty</th>
                        <th style={{ textAlign: "right" }}>pnl</th>
                      </tr>
                    </thead>
                    <tbody>
                      {detail.trades.slice(-200).map((trade, index) => (
                        <tr key={`${trade.event_time.ms}-${index}`}>
                          <td className="mono faint">{trade.event_time.iso}</td>
                          <td className="mono">{trade.decision}</td>
                          <td className="num">{trade.entry_price?.toFixed(2) ?? "—"}</td>
                          <td className="num">{trade.exit_price?.toFixed(2) ?? "—"}</td>
                          <td className="num">{trade.fill_qty}</td>
                          <td className="num">{trade.realized_pnl.toFixed(2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            ) : null}
            <table className="data">
              <thead>
                <tr>
                  <th>store</th>
                  <th>instance</th>
                  <th style={{ textAlign: "right" }}>files</th>
                  <th style={{ textAlign: "right" }}>size</th>
                </tr>
              </thead>
              <tbody>
                {detail.stores.map((store) => (
                  <tr key={`${store.category}/${store.instance}`}>
                    <td className="mono">{store.category}</td>
                    <td className="mono">{store.instance}</td>
                    <td className="num">{store.files}</td>
                    <td className="num">{fmt.bytes(store.bytes)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            {detail.chart_unavailable_reason ? (
              <div className="note warn">{detail.chart_unavailable_reason}</div>
            ) : null}
            {detail.control_files.length ? (
              <div>
                <h4 style={{ margin: "0 0 4px", fontSize: 10, color: "var(--text-2)" }}>CONTROL FILES</h4>
                <pre className="code" style={{ maxHeight: 150 }}>
                  {detail.control_files.map((file) => `# ${file.file}\n${file.content}`).join("\n\n")}
                </pre>
              </div>
            ) : null}
          </div>
        ) : (
          <div className="panel-body faint">Select a session to inspect its stores.</div>
        )}
      </div>
    </div>
  );
}

function Playbacks({ onOpen }: { onOpen: () => void }) {
  const { sources } = useStore();
  const [filter, setFilter] = useState("");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<PlaybackDetail | null>(null);
  const [error, setError] = useState<string | null>(null);

  const playbacks: SourceOption[] = sources?.playbacks ?? [];
  const filtered = useMemo(
    () =>
      playbacks.filter(
        (p) =>
          !filter ||
          p.id.toLowerCase().includes(filter.toLowerCase()) ||
          (p.strategy ?? "").toLowerCase().includes(filter.toLowerCase()) ||
          (p.method ?? "").toLowerCase().includes(filter.toLowerCase()),
      ),
    [playbacks, filter],
  );

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      return;
    }
    let alive = true;
    setError(null);
    api
      .playback(selectedId)
      .then((payload) => alive && setDetail(payload))
      .catch((err) => alive && setError(String(err)));
    return () => {
      alive = false;
    };
  }, [selectedId]);

  return (
    <div className="grid-side">
      <div className="panel" style={{ display: "flex", flexDirection: "column", minHeight: 0 }}>
        <div className="panel-head">
          Playback studies
          <div className="grow" />
          <input
            className="input"
            placeholder="filter run / strategy / method"
            value={filter}
            onChange={(event) => setFilter(event.target.value)}
            style={{ width: 240, padding: "2px 6px", fontSize: 11 }}
          />
        </div>
        <div className="scroll-y" style={{ maxHeight: "62vh" }}>
          <table className="data">
            <thead>
              <tr>
                <th>run</th>
                <th>method</th>
                <th>strategy</th>
                <th style={{ textAlign: "right" }}>trades</th>
                <th style={{ textAlign: "right" }}>cum. return</th>
                <th style={{ textAlign: "right" }}>MDD</th>
              </tr>
            </thead>
            <tbody>
              {filtered.slice(0, 400).map((playback) => (
                <tr
                  key={playback.id}
                  className={`clickable${playback.id === selectedId ? " selected" : ""}`}
                  onClick={() => setSelectedId(playback.id)}
                >
                  <td className="mono">{playback.id}</td>
                  <td className="mono faint">{playback.method}</td>
                  <td className="mono">{playback.strategy}</td>
                  <td className="num">{playback.total_trades ?? "—"}</td>
                  <td className="num">{playback.cumulative_return_mean === null ? "—" : fmt.pct(playback.cumulative_return_mean)}</td>
                  <td className="num">{playback.max_drawdown_mean === null ? "—" : fmt.pct(playback.max_drawdown_mean, 1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="note" style={{ margin: 8 }}>
          {filtered.length} of {playbacks.length} runs shown.
        </div>
      </div>

      <div className="panel">
        <div className="panel-head">
          Run detail
          <div className="grow" />
          <button
            className="btn sm"
            disabled
            title={
              detail?.chart_available
                ? "Timeline is in the run detail; candle overlay is not wired to the chart view yet"
                : "This run has no per-bar timeline"
            }
            onClick={onOpen}
          >
            Load into chart
          </button>
        </div>
        {error ? <div className="note err" style={{ margin: 10 }}>{error}</div> : null}
        {detail ? (
          <div className="panel-body col" style={{ gap: 10 }}>
            <dl className="kv">
              <dt>run</dt>
              <dd>{detail.run_id}</dd>
              <dt>method</dt>
              <dd>{detail.method}</dd>
              <dt>strategy</dt>
              <dd>{detail.strategy}</dd>
              <dt>source</dt>
              <dd>{detail.source ?? "—"}</dd>
              <dt>created</dt>
              <dd>{detail.created_at_utc ?? "—"}</dd>
              <dt>paths</dt>
              <dd>{detail.paths_run ?? "—"}</dd>
              <dt>trades</dt>
              <dd>{detail.total_trades ?? "—"}</dd>
              <dt>equity points</dt>
              <dd>{detail.equity.length.toLocaleString("en-US")}</dd>
              <dt>timeline bars</dt>
              <dd>{detail.timeline.length.toLocaleString("en-US")}</dd>
            </dl>
            {detail.metrics.length ? (
              <table className="data">
                <thead>
                  <tr>
                    {Object.keys(detail.metrics[0]).map((key) => (
                      <th key={key} style={{ textAlign: "right" }}>
                        {key}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {detail.metrics.map((row, index) => (
                    <tr key={index}>
                      {Object.keys(detail.metrics[0]).map((key) => (
                        <td key={key} className="num">
                          {typeof row[key] === "number" ? (row[key] as number).toFixed(4) : String(row[key] ?? "—")}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            ) : null}
            {detail.report ? <pre className="code" style={{ maxHeight: 140 }}>{detail.report}</pre> : null}
            {detail.chart_unavailable_reason ? (
              <div className="note warn">{detail.chart_unavailable_reason}</div>
            ) : (
              <div className="note">
                Per-bar timeline recorded: entries, exits and position changes can be
                overlaid on market candles for this window.
              </div>
            )}
          </div>
        ) : (
          <div className="panel-body faint">Select a run to inspect its metrics and report.</div>
        )}
      </div>
    </div>
  );
}
