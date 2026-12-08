import { useCallback, useEffect, useState } from "react";
import { api, fmt, type CenterStatus } from "../api";

export function CenterView() {
  const [status, setStatus] = useState<CenterStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [openLog, setOpenLog] = useState<string | null>(null);

  const load = useCallback(async (refresh = false) => {
    try {
      const payload = refresh ? await api.refreshCenter() : await api.center();
      setStatus(payload);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  useEffect(() => {
    void load();
    const timer = window.setInterval(() => void load(), 5000);
    return () => window.clearInterval(timer);
  }, [load]);

  if (!status) {
    return (
      <div className="view">
        <div className="loading-line">
          <span className="spinner" /> reading system status…
        </div>
        {error ? <div className="note err">{error}</div> : null}
      </div>
    );
  }

  const ramPct = status.resources.ram_percent;
  const cpuPct = status.resources.cpu_percent;

  return (
    <div className="view">
      <div className="view-head">
        <h1>Center</h1>
        <p>
          Operational status of the underlying infrastructure. Values are measured on this host; anything
          that cannot be determined is reported as unknown rather than assumed healthy.
        </p>
        <div className="grow" />
        <span className="faint mono" style={{ fontSize: 10 }}>
          updated {fmt.time(Date.parse(status.generated_at))} UTC · {status.host.response_ms} ms
        </span>
        <button className="btn" onClick={() => void load(true)}>
          Refresh
        </button>
      </div>

      {error ? <div className="note err">{error}</div> : null}

      <div className="grid-3">
        <ComponentCard
          title="UETSH (Rust hot path)"
          state={status.components.uetsh.state}
          detail={status.components.uetsh.detail}
          processes={status.components.uetsh.processes}
        />
        <ComponentCard
          title="UETSC (Python research)"
          state={status.components.uetsc.state}
          detail={status.components.uetsc.detail}
          processes={status.components.uetsc.processes}
        />
        <div className="panel">
          <div className="panel-head">
            UETS_DB
            <div className="grow" />
            <span className={`tag ${status.components.uets_db.state === "available" ? "ok" : "warn"}`}>
              {status.components.uets_db.state}
            </span>
          </div>
          <div className="panel-body">
            <dl className="kv">
              <dt>datasets</dt>
              <dd>{status.components.uets_db.datasets}</dd>
              <dt>playbacks</dt>
              <dd>{status.components.uets_db.playbacks}</dd>
              <dt>live sessions</dt>
              <dd>{status.components.uets_db.live_sessions}</dd>
              <dt>store size</dt>
              <dd>{status.storage.uets_db_gib.toFixed(1)} GiB</dd>
              <dt>lob_replay</dt>
              <dd>
                <span className={`tag ${status.components.lob_replay.available ? "ok" : "warn"}`}>
                  {status.components.lob_replay.available ? "binary present" : "not built"}
                </span>
              </dd>
            </dl>
            <div className="note" style={{ marginTop: 8 }}>
              {status.components.uets_db.detail}
            </div>
          </div>
        </div>
      </div>

      <div className="grid-3">
        <div className="panel">
          <div className="panel-head">CPU</div>
          <div className="panel-body">
            <div className="row spread" style={{ marginBottom: 5 }}>
              <span className="mono" style={{ fontSize: 20 }}>
                {cpuPct.toFixed(1)}%
              </span>
              <span className="faint">{status.resources.cpu_count} threads</span>
            </div>
            <div className={`progress${cpuPct > 85 ? " warn" : ""}`}>
              <i style={{ width: `${Math.min(100, cpuPct)}%` }} />
            </div>
            <div className="faint" style={{ marginTop: 6, fontSize: 10.5 }}>
              {status.processes.length} tracked UETS processes
            </div>
          </div>
        </div>
        <div className="panel">
          <div className="panel-head">Memory</div>
          <div className="panel-body">
            <div className="row spread" style={{ marginBottom: 5 }}>
              <span className="mono" style={{ fontSize: 20 }}>
                {ramPct.toFixed(1)}%
              </span>
              <span className="faint">
                {status.resources.ram_used_gib.toFixed(1)} / {status.resources.ram_total_gib.toFixed(1)} GiB
              </span>
            </div>
            <div className={`progress${ramPct > 90 ? " err" : ramPct > 75 ? " warn" : ""}`}>
              <i style={{ width: `${Math.min(100, ramPct)}%` }} />
            </div>
            <div className="faint" style={{ marginTop: 6, fontSize: 10.5 }}>
              {status.resources.ram_available_gib.toFixed(2)} GiB available for experiments
            </div>
          </div>
        </div>
        <div className="panel">
          <div className="panel-head">Storage</div>
          <div className="panel-body">
            <div className="row spread" style={{ marginBottom: 5 }}>
              <span className="mono" style={{ fontSize: 20 }}>
                {status.storage.disk_percent.toFixed(0)}%
              </span>
              <span className="faint">
                {status.storage.disk_used_gib.toFixed(0)} / {status.storage.disk_total_gib.toFixed(0)} GiB
              </span>
            </div>
            <div className={`progress${status.storage.disk_percent > 90 ? " err" : ""}`}>
              <i style={{ width: `${Math.min(100, status.storage.disk_percent)}%` }} />
            </div>
            <div className="faint" style={{ marginTop: 6, fontSize: 10.5 }}>
              uets_db {status.storage.uets_db_gib.toFixed(1)} GiB · playback{" "}
              {status.storage.playback_gib.toFixed(2)} GiB
            </div>
          </div>
        </div>
      </div>

      <div className="grid-side">
        <div className="panel">
          <div className="panel-head">
            Processes
            <div className="grow" />
            <span className="faint">matched by cmdline</span>
          </div>
          <table className="data">
            <thead>
              <tr>
                <th style={{ textAlign: "right" }}>pid</th>
                <th>command</th>
                <th style={{ textAlign: "right" }}>rss MiB</th>
                <th>started</th>
              </tr>
            </thead>
            <tbody>
              {status.processes.map((process) => (
                <tr key={process.pid}>
                  <td className="num">{process.pid}</td>
                  <td className="mono" style={{ maxWidth: 520, overflow: "hidden", textOverflow: "ellipsis" }}>
                    {process.command}
                  </td>
                  <td className="num">{process.rss_mib.toFixed(1)}</td>
                  <td className="mono faint">{process.started_at.slice(11, 19)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {status.processes.length === 0 ? (
            <div className="note" style={{ margin: 10 }}>
              No UETS processes are running on this host right now.
            </div>
          ) : null}

          <div className="panel-head" style={{ borderTop: "1px solid var(--line)" }}>
            Recent experiments
          </div>
          <table className="data">
            <thead>
              <tr>
                <th>id</th>
                <th>strategy</th>
                <th>method</th>
                <th>status</th>
                <th style={{ textAlign: "right" }}>peak GiB</th>
              </tr>
            </thead>
            <tbody>
              {status.experiments.recent.map((experiment) => (
                <tr key={experiment.id}>
                  <td className="mono">{experiment.id}</td>
                  <td>{experiment.strategy}</td>
                  <td className="mono faint">{experiment.method}</td>
                  <td>
                    <span
                      className={`tag ${
                        experiment.status === "completed"
                          ? "ok"
                          : experiment.status === "failed"
                            ? "err"
                            : experiment.status === "running"
                              ? "accent"
                              : "warn"
                      }`}
                    >
                      {experiment.status}
                    </span>
                  </td>
                  <td className="num">{experiment.peak_rss_gib ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="panel">
          <div className="panel-head">
            Logs
            <div className="grow" />
            <span className="faint">{status.logs.length} streams</span>
          </div>
          <div style={{ maxHeight: "58vh", overflow: "auto" }}>
            {status.logs.map((log) => {
              const key = `${log.stream}/${log.file}`;
              const open = openLog === key;
              return (
                <div key={key} style={{ borderBottom: "1px solid var(--line)" }}>
                  <div
                    className="row spread"
                    style={{ padding: "5px 9px", cursor: "pointer" }}
                    onClick={() => setOpenLog(open ? null : key)}
                  >
                    <span className="mono" style={{ fontSize: 10.5 }}>
                      {key}
                    </span>
                    <span className="row" style={{ gap: 8 }}>
                      {log.error_lines.length ? <span className="tag err">{log.error_lines.length} err</span> : null}
                      <span className="faint" style={{ fontSize: 10 }}>
                        {fmt.bytes(log.size)} · {log.modified.slice(11, 19)}
                      </span>
                    </span>
                  </div>
                  {open ? (
                    <pre className="code" style={{ maxHeight: 200, border: 0, borderTop: "1px solid var(--line)" }}>
                      {log.tail.join("\n") || "(empty)"}
                    </pre>
                  ) : null}
                </div>
              );
            })}
            {status.logs.length === 0 ? (
              <div className="note" style={{ margin: 10 }}>
                No log files found under logs/.
              </div>
            ) : null}
          </div>
        </div>
      </div>

      <div className="note">
        Host {status.host.name} · {status.host.platform} · python {status.host.python} · backend up{" "}
        {Math.round(status.host.backend_uptime_seconds)}s
      </div>
    </div>
  );
}

function ComponentCard({
  title,
  state,
  detail,
  processes,
}: {
  title: string;
  state: string;
  detail: string | null;
  processes: CenterStatus["processes"];
}) {
  const healthy = state === "running";
  return (
    <div className="panel">
      <div className="panel-head">
        {title}
        <div className="grow" />
        <span className={`tag ${healthy ? "ok" : ""}`}>{state}</span>
      </div>
      <div className="panel-body">
        <div className="faint" style={{ fontSize: 11 }}>
          {detail ?? `${processes.length} process(es) matched`}
        </div>
        {processes.length ? (
          <table className="data" style={{ marginTop: 6 }}>
            <tbody>
              {processes.slice(0, 5).map((process) => (
                <tr key={process.pid}>
                  <td className="num">{process.pid}</td>
                  <td className="mono" style={{ fontSize: 10 }}>
                    {process.command.slice(0, 60)}
                  </td>
                  <td className="num">{process.rss_mib.toFixed(0)} MiB</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : null}
      </div>
    </div>
  );
}
