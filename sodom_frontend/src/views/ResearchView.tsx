import { useCallback, useEffect, useMemo, useState } from "react";
import {
  api,
  type Experiment,
  type ExperimentDetail,
  type ResearchOptions,
} from "../api";
import { Modal } from "../components/Modal";

export function ResearchView() {
  const [options, setOptions] = useState<ResearchOptions | null>(null);
  const [experiments, setExperiments] = useState<Experiment[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<ExperimentDetail | null>(null);
  const [dialog, setDialog] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [optionPayload, experimentPayload] = await Promise.all([
        api.researchOptions(),
        api.experiments(),
      ]);
      setOptions(optionPayload);
      setExperiments(experimentPayload.experiments);
      setError(null);
      if (!selectedId && experimentPayload.experiments.length) {
        setSelectedId(experimentPayload.experiments[0].id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [selectedId]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  // Poll the selected experiment while it is live.
  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      return;
    }
    let alive = true;
    let timer: number | undefined;

    const poll = async () => {
      try {
        const payload = await api.experiment(selectedId);
        if (!alive) return;
        setDetail(payload);
        if (payload.status === "running" || payload.status === "queued") {
          timer = window.setTimeout(poll, 2000);
        } else {
          setExperiments((prev) => prev.map((item) => (item.id === payload.id ? { ...item, ...payload } : item)));
        }
      } catch (err) {
        if (alive) setError(err instanceof Error ? err.message : String(err));
      }
    };
    void poll();
    return () => {
      alive = false;
      if (timer) window.clearTimeout(timer);
    };
  }, [selectedId]);

  const active = experiments.filter((e) => e.status === "running" || e.status === "queued");

  return (
    <div className="view">
      <div className="view-head">
        <h1>Research</h1>
        <p>
          Stress tests run on the existing UETS research engine. Only parameters the engine actually reads
          are exposed; each run records its strategy version, config hash, seed and memory budget.
        </p>
        <div className="grow" />
        <button className="btn" onClick={() => void refresh()}>
          Refresh
        </button>
        <button className="btn primary" onClick={() => setDialog(true)} disabled={!options}>
          New stress test
        </button>
      </div>

      {error ? <div className="note err">{error}</div> : null}

      {options ? (
        <div className="grid-3">
          <div className="stat">
            <span className="label">Eligible strategies</span>
            <span className="value">{options.eligible_strategies.length}</span>
            <span className="faint" style={{ fontSize: 10 }}>
              {options.ineligible_strategies.length} UETSC strategies excluded
            </span>
          </div>
          <div className="stat">
            <span className="label">Available RAM</span>
            <span className="value">
              {options.resources.ram_available_gib.toFixed(1)}
              <span className="faint"> / {options.resources.ram_total_gib.toFixed(1)} GiB</span>
            </span>
            <span className="faint" style={{ fontSize: 10 }}>
              suggested budget {options.resources.suggested_budget_gib.toFixed(2)} GiB ·{" "}
              {options.resources.cpu_count} threads
            </span>
          </div>
          <div className="stat">
            <span className="label">Active experiments</span>
            <span className="value">{active.length}</span>
            <span className="faint" style={{ fontSize: 10 }}>
              {experiments.length} recorded
            </span>
          </div>
        </div>
      ) : null}

      <div className="grid-side">
        <div className="panel">
          <div className="panel-head">Experiments</div>
          <table className="data">
            <thead>
              <tr>
                <th>id</th>
                <th>strategy</th>
                <th>method</th>
                <th>status</th>
                <th style={{ textAlign: "right" }}>peak / budget</th>
                <th>started</th>
              </tr>
            </thead>
            <tbody>
              {experiments.map((experiment) => (
                <tr
                  key={experiment.id}
                  className={`clickable${selectedId === experiment.id ? " selected" : ""}`}
                  onClick={() => setSelectedId(experiment.id)}
                >
                  <td className="mono">{experiment.id}</td>
                  <td>{experiment.strategy_name}</td>
                  <td className="mono faint">{experiment.method}</td>
                  <td>
                    <StatusTag status={experiment.status} />
                  </td>
                  <td className="num">
                    {experiment.peak_rss_gib ?? "—"} / {experiment.memory_budget_gib.toFixed(2)} GiB
                  </td>
                  <td className="mono faint">{experiment.started_at?.slice(11, 19) ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {experiments.length === 0 ? (
            <div className="note" style={{ margin: 10 }}>
              No experiments yet. Create a stress test for a Rust/UETSH strategy.
            </div>
          ) : null}
        </div>

        <div className="panel">
          <div className="panel-head">
            Experiment
            <div className="grow" />
            {detail && (detail.status === "running" || detail.status === "queued") ? (
              <button
                className="btn sm danger"
                onClick={async () => {
                  await api.cancelExperiment(detail.id);
                  setSelectedId(detail.id);
                }}
              >
                Cancel
              </button>
            ) : null}
            {detail?.result_run_id ? <span className="tag ok">result {detail.result_run_id.slice(0, 15)}…</span> : null}
          </div>
          {detail ? <ExperimentDetailPanel detail={detail} /> : <div className="panel-body faint">Select an experiment.</div>}
        </div>
      </div>

      {dialog && options ? (
        <StressTestDialog
          options={options}
          onClose={() => setDialog(false)}
          onCreated={async (experiment) => {
            setDialog(false);
            setSelectedId(experiment.id);
            await refresh();
          }}
        />
      ) : null}
    </div>
  );
}

function StatusTag({ status }: { status: string }) {
  const className =
    status === "completed" ? "ok" : status === "failed" ? "err" : status === "running" ? "accent" : "warn";
  return <span className={`tag ${className}`}>{status}</span>;
}

function ExperimentDetailPanel({ detail }: { detail: ExperimentDetail }) {
  const memory = detail.memory;
  const utilisation = Math.min(1, memory.utilization || 0);
  return (
    <div className="panel-body col" style={{ gap: 10 }}>
      <dl className="kv">
        <dt>id</dt>
        <dd>{detail.id}</dd>
        <dt>strategy</dt>
        <dd>
          {detail.strategy_name} v{detail.strategy_version} · {detail.strategy_hash}
        </dd>
        <dt>runtime</dt>
        <dd>
          {detail.runtime} → {detail.toolchain}
        </dd>
        <dt>method</dt>
        <dd>
          {detail.method_label} <span className="faint">({detail.runner})</span>
        </dd>
        <dt>instrument</dt>
        <dd>{detail.symbol}</dd>
        <dt>range</dt>
        <dd>
          {detail.start_date} → {detail.end_date} <span className="faint">({detail.source})</span>
        </dd>
        <dt>seed</dt>
        <dd>{detail.seed ?? "n/a"}</dd>
        <dt>config sha</dt>
        <dd>{detail.config_sha256?.slice(0, 24)}…</dd>
        <dt>pid</dt>
        <dd>{detail.pid ?? "—"}</dd>
        <dt>exit</dt>
        <dd>{detail.exit_code ?? "—"}</dd>
      </dl>

      <div>
        <div className="row spread" style={{ marginBottom: 3 }}>
          <span className="faint" style={{ fontSize: 10 }}>
            MEMORY {memory.rss_gib.toFixed(3)} / {memory.budget_gib.toFixed(2)} GiB
            {memory.peak_gib !== null ? ` · peak ${memory.peak_gib.toFixed(3)}` : ""}
          </span>
          <span className="faint" style={{ fontSize: 10 }}>
            {(utilisation * 100).toFixed(1)}%
          </span>
        </div>
        <div className={`progress${detail.budget_exceeded ? " err" : utilisation > 0.85 ? " warn" : ""}`}>
          <i style={{ width: `${Math.max(2, utilisation * 100)}%` }} />
        </div>
      </div>

      {detail.error ? <div className="note err" style={{ whiteSpace: "pre-wrap" }}>{detail.error}</div> : null}

      <div>
        <h4 style={{ margin: "0 0 4px", fontSize: 10, color: "var(--text-2)" }}>PARAMETERS</h4>
        <pre className="code" style={{ maxHeight: 90 }}>{JSON.stringify(detail.parameters, null, 2)}</pre>
      </div>

      {detail.config_text ? (
        <div>
          <h4 style={{ margin: "0 0 4px", fontSize: 10, color: "var(--text-2)" }}>GENERATED CONFIG (reproducible)</h4>
          <pre className="code" style={{ maxHeight: 150 }}>{detail.config_text}</pre>
        </div>
      ) : null}

      <div>
        <h4 style={{ margin: "0 0 4px", fontSize: 10, color: "var(--text-2)" }}>LOG</h4>
        <pre className="code" style={{ maxHeight: 190 }}>
          {detail.log.lines.length ? detail.log.lines.join("\n") : "no log output yet"}
        </pre>
      </div>
    </div>
  );
}

const PARAM_FIELDS: Record<string, { key: string; label: string; kind: "int" | "float"; min?: number; max?: number; help?: string }[]> = {
  cpcv: [
    { key: "n_splits", label: "Number of folds", kind: "int", min: 2, max: 64 },
    { key: "n_test_splits", label: "Test folds per combination", kind: "int", min: 1, max: 32 },
    { key: "purge_bars", label: "Purge (bars)", kind: "int", min: 0, max: 500, help: "engine key: purge_bars" },
    { key: "max_paths", label: "Max paths", kind: "int", min: 1 },
    { key: "max_abs_correlation", label: "Max |correlation| between splits", kind: "float", min: 0, max: 1 },
  ],
  pwf: [
    { key: "folds", label: "Purged folds", kind: "int", min: 2, max: 128 },
    { key: "seed", label: "Random seed", kind: "int", min: 0 },
    { key: "min_chunk_bars", label: "Min chunk bars", kind: "int", min: 10 },
    { key: "max_chunk_bars", label: "Max chunk bars", kind: "int", min: 10 },
  ],
  mc: [
    { key: "n_bootstrap", label: "Bootstrap paths", kind: "int", min: 1, max: 100_000 },
    { key: "max_paths", label: "Max paths", kind: "int", min: 1 },
    { key: "seed", label: "Random seed", kind: "int", min: 0 },
  ],
};

const DEFAULTS: Record<string, Record<string, number>> = {
  cpcv: { n_splits: 6, n_test_splits: 2, purge_bars: 10, max_paths: 100_000, max_abs_correlation: 0.5 },
  pwf: { folds: 16, seed: 84, min_chunk_bars: 60, max_chunk_bars: 180 },
  mc: { n_bootstrap: 20, max_paths: 50, seed: 84 },
};

function StressTestDialog({
  options,
  onClose,
  onCreated,
}: {
  options: ResearchOptions;
  onClose: () => void;
  onCreated: (experiment: Experiment) => void;
}) {
  const [strategyId, setStrategyId] = useState(options.eligible_strategies[0]?.id ?? "");
  const [method, setMethod] = useState<"cpcv" | "pwf" | "mc">("pwf");
  const [source, setSource] = useState<string>(
    options.coverage.cryptol2_offline?.available ? "cryptol2_offline" : "synthetic",
  );
  const [symbol, setSymbol] = useState(options.symbols[0] ?? "BTCUSDT");
  const [params, setParams] = useState<Record<string, number>>(DEFAULTS.pwf);
  const [startDate, setStartDate] = useState("");
  const [endDate, setEndDate] = useState("");
  const [budget, setBudget] = useState(options.resources.suggested_budget_gib);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const coverage = options.coverage[source];
  const methodSpec = options.methods.find((m) => m.id === method);
  const fields = PARAM_FIELDS[method];

  useEffect(() => {
    if (!coverage?.start || !coverage?.end) {
      setStartDate("");
      setEndDate("");
      return;
    }
    setStartDate(coverage.start);
    setEndDate(coverage.end);
  }, [coverage?.start, coverage?.end]);

  useEffect(() => {
    setParams(DEFAULTS[method]);
  }, [method]);

  const rangeError = useMemo(() => {
    if (coverage?.synthetic) return null;
    if (!coverage?.start || !coverage?.end) return "selected source has no date coverage";
    if (!startDate || !endDate) return "select both dates";
    if (startDate < coverage.start || endDate > coverage.end)
      return `${source} covers ${coverage.start} … ${coverage.end}; the range is validated, not shortened`;
    if (endDate < startDate) return "end must not precede start";
    return null;
  }, [coverage, endDate, source, startDate]);

  const budgetError =
    budget > options.resources.max_recommended_budget_gib
      ? `above the recommended maximum ${options.resources.max_recommended_budget_gib.toFixed(2)} GiB`
      : budget <= 0
        ? "must be positive"
        : null;

  const canSubmit =
    !!strategyId && !rangeError && !budgetError && !busy && (coverage?.synthetic || !!startDate);

  const submit = async () => {
    if (!canSubmit) return;
    setBusy(true);
    setError(null);
    try {
      const fallbackStart = startDate || new Date().toISOString().slice(0, 10);
      const fallbackEnd = endDate || fallbackStart;
      const experiment = await api.createExperiment({
        strategy_id: strategyId,
        method,
        symbol,
        source,
        start_date: fallbackStart,
        end_date: fallbackEnd,
        parameters: params,
        memory_budget_gib: budget,
      });
      onCreated(experiment);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Modal
      title="New stress test"
      wide
      onClose={onClose}
      footer={
        <>
          <button className="btn" onClick={onClose} disabled={busy}>
            Cancel
          </button>
          <button className="btn primary" onClick={submit} disabled={!canSubmit}>
            {busy ? "Submitting…" : "Run experiment"}
          </button>
        </>
      }
    >
      <div className="form-grid">
        <label className="field full">
          <span>Strategy</span>
          <select
            className="input"
            value={strategyId}
            onChange={(event) => setStrategyId(event.target.value)}
          >
            {options.eligible_strategies.length === 0 ? (
              <option value="">no Rust/UETSH strategies registered</option>
            ) : null}
            {options.eligible_strategies.map((strategy) => (
              <option key={strategy.id} value={strategy.id}>
                {strategy.name} · {strategy.toolchain} v{strategy.version}
              </option>
            ))}
          </select>
          {options.ineligible_strategies.length ? (
            <small>
              {options.ineligible_strategies.map((s) => s.name).join(", ")} excluded — UETSC (Python) strategies
              are not eligible for this workflow.
            </small>
          ) : null}
        </label>

        <div className="field full">
          <span style={{ color: "var(--text-1)", fontSize: 10.5, letterSpacing: "0.04em", textTransform: "uppercase" }}>
            Method
          </span>
          <div className="method-tabs">
            {options.methods.map((option) => (
              <button
                key={option.id}
                className={method === option.id ? "active" : ""}
                onClick={() => setMethod(option.id)}
              >
                {option.id.toUpperCase()}
              </button>
            ))}
          </div>
          <small>{methodSpec?.label} · engine: {methodSpec?.engine}</small>
        </div>

        {fields.map((field) => (
          <label className="field" key={field.key}>
            <span>{field.label}</span>
            <input
              className="input"
              type="number"
              min={field.min}
              max={field.max}
              step={field.kind === "float" ? 0.05 : 1}
              value={params[field.key] ?? ""}
              onChange={(event) => {
                const value = field.kind === "float" ? Number.parseFloat(event.target.value) : Number.parseInt(event.target.value, 10);
                setParams((prev) => ({ ...prev, [field.key]: Number.isNaN(value) ? 0 : value }));
              }}
            />
            {field.help ? <small>{field.help}</small> : null}
          </label>
        ))}

        {methodSpec && Object.keys(methodSpec.unsupported).length ? (
          <div className="full note warn">
            <b>Not exposed (engine does not support them):</b>{" "}
            {Object.entries(methodSpec.unsupported)
              .map(([key, why]) => `${key} — ${why}`)
              .join("; ")}
          </div>
        ) : null}

        <label className="field">
          <span>Source</span>
          <select className="input" value={source} onChange={(event) => setSource(event.target.value)}>
            {Object.entries(options.coverage).map(([key, value]) => (
              <option key={key} value={key} disabled={!value.available}>
                {value.label}
                {value.available ? "" : " (unavailable)"}
              </option>
            ))}
          </select>
          {coverage?.reason ? <small className="field-invalid">{coverage.reason}</small> : null}
        </label>

        <label className="field">
          <span>Instrument</span>
          <select className="input" value={symbol} onChange={(event) => setSymbol(event.target.value)}>
            {options.symbols.map((item) => (
              <option key={item} value={item}>
                {item}
              </option>
            ))}
          </select>
          <small>
            {coverage?.symbols?.[symbol]
              ? `data ${coverage.symbols[symbol].start} … ${coverage.symbols[symbol].end}`
              : (coverage?.start && coverage?.end ? `coverage ${coverage.start} … ${coverage.end}` : "no coverage")}
          </small>
        </label>

        <label className="field">
          <span>Historical start (UTC)</span>
          <input
            className="input"
            type="date"
            value={startDate}
            min={coverage?.start ?? undefined}
            max={coverage?.end ?? undefined}
            disabled={!!coverage?.synthetic}
            onChange={(event) => setStartDate(event.target.value)}
          />
        </label>
        <label className="field">
          <span>Historical end (UTC, inclusive)</span>
          <input
            className="input"
            type="date"
            value={endDate}
            min={coverage?.start ?? undefined}
            max={coverage?.end ?? undefined}
            disabled={!!coverage?.synthetic}
            onChange={(event) => setEndDate(event.target.value)}
          />
        </label>
        {rangeError ? <div className="full field-invalid">{rangeError}</div> : null}

        <div className="field full">
          <span style={{ color: "var(--text-1)", fontSize: 10.5, letterSpacing: "0.04em", textTransform: "uppercase" }}>
            Memory budget
          </span>
          <div className="row" style={{ gap: 10 }}>
            <input
              type="range"
              min={0.5}
              max={Math.max(0.5, Math.round(options.resources.max_recommended_budget_gib * 10) / 10)}
              step={0.1}
              value={budget}
              onChange={(event) => setBudget(Number.parseFloat(event.target.value))}
              style={{ flex: 1 }}
            />
            <input
              className={`input${budgetError ? " invalid" : ""}`}
              type="number"
              step={0.1}
              min={0.1}
              value={budget}
              onChange={(event) => setBudget(Number.parseFloat(event.target.value) || 0)}
              style={{ width: 90 }}
            />
            <span className="faint">GiB</span>
          </div>
          <small>
            Detected {options.resources.ram_available_gib.toFixed(2)} GiB available of{" "}
            {options.resources.ram_total_gib.toFixed(2)} GiB; suggested{" "}
            {options.resources.suggested_budget_gib.toFixed(2)} GiB. The limit is passed to the engine and
            enforced by the supervisor.
          </small>
          {budgetError ? <small className="field-invalid">{budgetError}</small> : null}
        </div>
      </div>

      {error ? <div className="note err">{error}</div> : null}

      <div className="note">
        Reproducibility record: strategy id + version + content hash, generated config (SHA-256), source,
        date range, seed and memory budget are stored with the run. Nothing is written into UETS source
        trees.
      </div>
    </Modal>
  );
}
