import { useCallback, useEffect, useState } from "react";
import {
  api,
  type Strategy,
  type StrategyDetail,
  type StrategyList,
} from "../api";
import { Modal } from "../components/Modal";

export function StrategyView() {
  const [list, setList] = useState<StrategyList | null>(null);
  const [includeArchived, setIncludeArchived] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<StrategyDetail | null>(null);
  const [creating, setCreating] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const payload = await api.strategies(includeArchived);
      setList(payload);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, [includeArchived]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      return;
    }
    let alive = true;
    api
      .strategy(selectedId)
      .then((payload) => alive && setDetail(payload))
      .catch((err) => alive && setError(String(err)));
    return () => {
      alive = false;
    };
  }, [selectedId]);

  const strategies = list?.strategies ?? [];

  const archive = async (strategy: Strategy, archived: boolean) => {
    if (!archived && !window.confirm(`Archive "${strategy.name}"? Source and run history are kept; the strategy is excluded from new experiments.`)) {
      return;
    }
    try {
      if (archived) await api.restoreStrategy(strategy.id);
      else await api.archiveStrategy(strategy.id);
      await refresh();
      setSelectedId(strategy.id);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="view">
      <div className="view-head">
        <h1>Strategy</h1>
        <p>
          Python strategies run on <b>UETSC</b>; Rust strategies run on <b>UETSH</b>. The assignment is
          enforced by the backend, not a dropdown preference.
        </p>
        <div className="grow" />
        <label className="row faint" style={{ gap: 5, fontSize: 11 }}>
          <input
            type="checkbox"
            checked={includeArchived}
            onChange={(event) => setIncludeArchived(event.target.checked)}
          />
          include archived
        </label>
        <button className="btn primary" onClick={() => setCreating(true)}>
          New strategy
        </button>
      </div>

      {error ? <div className="note err">{error}</div> : null}

      <div className="grid-side">
        <div className="panel">
          <div className="panel-head">
            Registry
            <div className="grow" />
            <span className="faint">{strategies.length} records</span>
          </div>
          <table className="data">
            <thead>
              <tr>
                <th>name</th>
                <th>runtime</th>
                <th>version</th>
                <th>instruments</th>
                <th>created</th>
                <th style={{ textAlign: "right" }}>runs</th>
                <th>state</th>
              </tr>
            </thead>
            <tbody>
              {strategies.map((strategy) => (
                <tr
                  key={strategy.id}
                  className={`clickable${selectedId === strategy.id ? " selected" : ""}`}
                  onClick={() => setSelectedId(strategy.id)}
                >
                  <td>
                    {strategy.name}{" "}
                    {strategy.origin === "uets" ? (
                      <span className="tag faint" title={strategy.install_target}>
                        uets
                      </span>
                    ) : null}
                  </td>
                  <td>
                    <span className={`tag ${strategy.runtime === "rust" ? "accent" : ""}`}>
                      {strategy.toolchain}
                    </span>
                  </td>
                  <td className="mono">{strategy.version}</td>
                  <td className="mono faint">{strategy.instruments.join(", ")}</td>
                  <td className="mono faint">{strategy.created_at.slice(0, 10)}</td>
                  <td className="num">{strategy.runs.length}</td>
                  <td>
                    {strategy.archived ? <span className="tag warn">archived</span> : <span className="tag ok">active</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {strategies.length === 0 ? (
            <div className="note" style={{ margin: 10 }}>
              No strategies found in <span className="mono">uets_hot/strategy</span> or{" "}
              <span className="mono">uets_cold/strategy</span>, and none have been registered here.
            </div>
          ) : null}
        </div>

        <div className="panel">
          <div className="panel-head">
            Strategy detail
            <div className="grow" />
            {detail && detail.read_only ? (
              <span className="tag faint" title="Discovered in a UETS source tree; SODOM only reads it.">
                read-only · uets
              </span>
            ) : detail ? (
              <button className={`btn sm ${detail.archived ? "" : "danger"}`} onClick={() => archive(detail, detail.archived)}>
                {detail.archived ? "Restore" : "Archive"}
              </button>
            ) : null}
          </div>
          {detail ? (
            <div className="panel-body col" style={{ gap: 10 }}>
              <dl className="kv">
                <dt>name</dt>
                <dd>{detail.name}</dd>
                <dt>description</dt>
                <dd style={{ fontFamily: "var(--sans)" }}>{detail.description || "—"}</dd>
                <dt>runtime</dt>
                <dd>
                  {detail.runtime} → {detail.toolchain}
                </dd>
                <dt>template</dt>
                <dd>{detail.template}</dd>
                <dt>version</dt>
                <dd>
                  {detail.version} · {detail.content_hash}
                </dd>
                <dt>location</dt>
                <dd>
                  {detail.versioned_location}{" "}
                  {detail.read_only ? <span className="tag faint">read from disk</span> : null}
                </dd>
                <dt>install target</dt>
                <dd>
                  {detail.installed.path}{" "}
                  <span className={`tag ${detail.installed.present ? "ok" : "warn"}`}>
                    {detail.installed.present ? "present" : "not installed"}
                  </span>
                </dd>
                <dt>capabilities</dt>
                <dd>
                  {Object.entries(detail.capabilities).map(([key, value]) => (
                    <span className={`tag ${value ? "ok" : "err"}`} key={key} style={{ marginRight: 4 }}>
                      {key}: {value ? "yes" : "no"}
                    </span>
                  ))}
                </dd>
                <dt>runs</dt>
                <dd>{detail.runs.length ? detail.runs.join(", ") : "none"}</dd>
              </dl>

              <div className="note">{detail.installed.note}</div>

              <div>
                <h4 style={{ margin: "0 0 4px", fontSize: 10, color: "var(--text-2)" }}>BUNDLE FILES</h4>
                <div className="row" style={{ flexWrap: "wrap", gap: 4, marginBottom: 6 }}>
                  {Object.keys(detail.files).map((file) => (
                    <span className="tag" key={file}>
                      {file}
                    </span>
                  ))}
                </div>
                <pre className="code" style={{ maxHeight: 220 }}>
                  {Object.entries(detail.files)
                    .map(([file, content]) => `// ── ${file}\n${content}`)
                    .join("\n")}
                </pre>
              </div>
            </div>
          ) : (
            <div className="panel-body faint">Select a strategy to inspect it.</div>
          )}
        </div>
      </div>

      {creating ? (
        <CreateStrategyDialog
          list={list}
          onClose={() => setCreating(false)}
          onCreated={async (strategy) => {
            setCreating(false);
            await refresh();
            setSelectedId(strategy.id);
          }}
        />
      ) : null}
    </div>
  );
}

const NAME_RE = /^[a-z][a-z0-9_]{2,47}$/;

function CreateStrategyDialog({
  list,
  onClose,
  onCreated,
}: {
  list: StrategyList | null;
  onClose: () => void;
  onCreated: (strategy: Strategy) => void;
}) {
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [runtime, setRuntime] = useState<"python" | "rust">("rust");
  const [template, setTemplate] = useState<"single_asset">("single_asset");
  const [instrument, setInstrument] = useState("BTCUSDT");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const slug = name.trim().toLowerCase().replace(/\s+/g, "_");
  const nameError =
    slug.length === 0
      ? null
      : !NAME_RE.test(slug)
        ? "3–48 chars: lowercase letters, digits, underscores; must start with a letter"
        : null;

  const submit = async () => {
    if (nameError || !slug) return;
    setBusy(true);
    setError(null);
    try {
      const strategy = await api.createStrategy({
        name: slug,
        description,
        runtime,
        template,
        instruments: [instrument],
      });
      onCreated(strategy);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <Modal
      title="New strategy"
      onClose={onClose}
      footer={
        <>
          <button className="btn" onClick={onClose} disabled={busy}>
            Cancel
          </button>
          <button className="btn primary" onClick={submit} disabled={busy || !slug || !!nameError}>
            {busy ? "Creating…" : "Create"}
          </button>
        </>
      }
    >
      <div className="form-grid">
        <label className="field full">
          <span>Name</span>
          <input
            className={`input${nameError ? " invalid" : ""}`}
            value={name}
            autoFocus
            placeholder="e.g. ofmr_reversal"
            onChange={(event) => setName(event.target.value)}
          />
          {nameError ? <small className="field-invalid">{nameError}</small> : <small>stored as {slug || "…"}</small>}
        </label>

        <label className="field full">
          <span>Description</span>
          <textarea
            className="input"
            value={description}
            placeholder="Short thesis: what edge does this strategy try to capture?"
            onChange={(event) => setDescription(event.target.value)}
          />
        </label>

        <div className="field full">
          <span style={{ color: "var(--text-1)", fontSize: 10.5, letterSpacing: "0.04em", textTransform: "uppercase" }}>
            Language / runtime
          </span>
          <div className="radio-cards">
            {(list?.runtimes ?? []).map((option) => (
              <button
                key={option.id}
                className={`radio-card${runtime === option.id ? " selected" : ""}`}
                onClick={() => setRuntime(option.id as "python" | "rust")}
              >
                <strong>
                  {option.id === "rust" ? "Rust" : "Python"} → {option.toolchain}
                </strong>
                <small>{option.description}</small>
              </button>
            ))}
          </div>
        </div>

        <div className="field full">
          <span style={{ color: "var(--text-1)", fontSize: 10.5, letterSpacing: "0.04em", textTransform: "uppercase" }}>
            Template
          </span>
          <div className="radio-cards">
            {(list?.templates ?? []).map((option) => (
              <button
                key={option.id}
                className={`radio-card${template === option.id ? " selected" : ""}`}
                disabled={!option.enabled}
                onClick={() => option.enabled && setTemplate(option.id as "single_asset")}
                title={option.reason}
                style={!option.enabled ? { opacity: 0.45, cursor: "not-allowed" } : undefined}
              >
                <strong>
                  {option.label} {!option.enabled ? <span className="tag warn">planned</span> : null}
                </strong>
                <small>{option.enabled ? "one instrument per run" : (option.reason ?? "not available")}</small>
              </button>
            ))}
          </div>
        </div>

        <label className="field">
          <span>Instrument</span>
          <select className="input" value={instrument} onChange={(event) => setInstrument(event.target.value)}>
            <option value="BTCUSDT">BTCUSDT</option>
          </select>
          <small>instrument must have a dataset in uets_db</small>
        </label>
      </div>

      {error ? <div className="note err">{error}</div> : null}
      <div className="note">
        Creating a strategy generates a bundle in the SODOM state directory
        (<span className="mono">sodom_backend/.state/strategies</span>) with the
        version and content hash that every experiment records. Installing it into{" "}
        <span className="mono">uets_hot/</span> or <span className="mono">uets_cold/</span> changes UETS
        source, so it is left as an explicit step (see <span className="mono">sodom_backend/INTEGRATION.md</span>).
      </div>
    </Modal>
  );
}
