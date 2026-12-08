import { useEffect, useState } from "react";
import { api, type CenterStatus } from "../api";
import { useStore, type View } from "../store";

const NAV: { id: View; label: string }[] = [
  { id: "strategy", label: "Strategy" },
  { id: "research", label: "Research" },
  { id: "data", label: "Data" },
  { id: "center", label: "Center" },
];

export function TopBar() {
  const { view, setView, source, symbol, candles, loading } = useStore();
  const [status, setStatus] = useState<CenterStatus | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    const poll = async () => {
      try {
        const payload = await api.center();
        if (alive) {
          setStatus(payload);
          setBackendError(null);
        }
      } catch (err) {
        if (alive) setBackendError(err instanceof Error ? err.message : String(err));
      }
    };
    void poll();
    const handle = window.setInterval(poll, 8000);
    return () => {
      alive = false;
      window.clearInterval(handle);
    };
  }, []);

  const lastBar = candles?.bars.at(-1);
  const previous = candles?.bars.at(-2);
  const pct = lastBar && previous && previous.c ? ((lastBar.c - previous.c) / previous.c) * 100 : null;

  return (
    <header className="topbar">
      <div className="brand" onClick={() => setView("chart")} style={{ cursor: "pointer" }} title="Main chart">
        <span className="dot" />
        SODOM
      </div>

      <nav className="nav">
        <button className={view === "chart" ? "active" : ""} onClick={() => setView("chart")}>
          Chart
        </button>
        {NAV.map((item) => (
          <button
            key={item.id}
            className={view === item.id ? "active" : ""}
            onClick={() => setView(item.id)}
          >
            {item.label}
          </button>
        ))}
      </nav>

      <div className="topbar-right">
        {lastBar ? (
          <span className="pill" title="Last bar in the loaded window">
            {symbol} <span className="num">{lastBar.c.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 })}</span>{" "}
            <span className={pct && pct >= 0 ? "up" : "down"}>
              {pct === null ? "—" : `${pct >= 0 ? "+" : ""}${pct.toFixed(2)}%`}
            </span>
          </span>
        ) : null}
        <span className="pill" title="Selected source">
          {source ? `${source.type} · ${source.id.split(":")[0]}` : "no source"}
          {loading ? " · …" : ""}
        </span>
        {backendError ? (
          <span className="pill err" title={backendError}>
            backend offline
          </span>
        ) : (
          <>
            <span className={`pill ${status?.components.uets_db.state === "available" ? "ok" : "warn"}`}>
              DB {status?.components.uets_db.state ?? "…"}
            </span>
            <span className={`pill ${status?.components.uetsh.state === "running" ? "ok" : ""}`}>
              UETSH {status?.components.uetsh.state ?? "…"}
            </span>
            <span className="pill">
              CPU {status ? status.resources.cpu_percent.toFixed(0) : "—"}% · RAM{" "}
              {status ? status.resources.ram_percent.toFixed(0) : "—"}%
            </span>
          </>
        )}
      </div>
    </header>
  );
}
