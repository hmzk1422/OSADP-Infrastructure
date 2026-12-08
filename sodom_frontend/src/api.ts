/** Typed client for the SODOM backend. Every shape here mirrors an actual
 *  response from `sodom_backend/api.py` — nothing is inferred client-side. */

// The Tauri window is served from tauri.localhost, where a relative "/api"
// would hit the asset protocol instead of the backend, so the default is the
// loopback endpoint in every mode. The dev server and the backend both allow
// it through CORS/CSP.
const BASE = import.meta.env.VITE_SODOM_API ?? "http://127.0.0.1:8787";

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${BASE}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    });
  } catch (error) {
    throw new ApiError(
      `Backend unreachable at ${BASE || "http://127.0.0.1:8787"} — start it with "python -m sodom_backend" (${String(error)})`,
      0,
    );
  }
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = (await response.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(detail, response.status);
  }
  return (await response.json()) as T;
}

const qs = (params: Record<string, string | number | boolean | null | undefined>) => {
  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value !== null && value !== undefined && value !== "") search.set(key, String(value));
  }
  return search.toString();
};

/* ------------------------------------------------------------------ catalog */

export interface Coverage {
  start: string;
  end: string;
  days_available: number;
  days_missing_in_range: string[];
}

export interface Dataset {
  id: string;
  kind: string;
  label: string;
  symbol: string;
  source: string;
  capabilities: string[];
  coverage: Coverage;
  file_count: number;
  record_count: number | null;
  schema: { name: string; type: string }[];
  validation: { status: string; sampled_file: string; problems: string[]; sample_rows: number };
  notes: string;
  time_column: string;
  time_unit: string;
  layout: string;
}

export interface SourceOption {
  id: string;
  type: "market" | "playback" | "live";
  label: string;
  symbol: string | null;
  coverage?: Coverage;
  capabilities?: string[];
  created_at_utc?: string | null;
  method?: string;
  strategy?: string;
  total_trades?: number | null;
  cumulative_return_mean?: number | null;
  max_drawdown_mean?: number | null;
  expectancy_per_trade_mean?: number | null;
  sortino_mean?: number | null;
  has_report?: boolean;
  has_timeline?: boolean;
  instances?: string[];
  chart_available?: boolean;
  reason?: string;
  trade_count?: number;
  portfolio_count?: number;
}

export interface SourcesResponse {
  default: string | null;
  market: SourceOption[];
  playbacks: SourceOption[];
  sessions: SourceOption[];
}

/* -------------------------------------------------------------------- chart */

export interface Bar {
  t: number;
  o: number;
  h: number;
  l: number;
  c: number;
  v: number;
  buyV: number;
  sellV: number;
  n: number;
}

export interface CandleResponse {
  symbol: string;
  source: string;
  interval_seconds: number;
  timezone: string;
  aggressor: string;
  window: { start: number; end: number };
  bars: Bar[];
}

export interface FootprintLevel {
  p: number;
  buy: number;
  sell: number;
  n: number;
  imbalance: number;
  rel: number;
  buyRel: number;
  sellRel: number;
}

export interface FootprintResponse {
  symbol: string;
  source: string;
  interval_seconds: number;
  tick: number;
  classification: string;
  bars: { t: number; levels: FootprintLevel[] }[];
}

export interface BookResponse {
  symbol: string;
  requested_ts: number;
  state_ts?: number;
  stale_ms?: number;
  kind: "book" | "volume-profile" | "unavailable";
  origin?: string;
  bids: [number, number][];
  asks: [number, number][];
  totals?: { bid_qty: number; ask_qty: number };
  levels_returned?: number;
  levels?: { p: number; buy: number; sell: number }[];
  limitation?: string;
  labels?: Record<string, string>;
  source?: string;
}

export interface BookRangeResponse {
  symbol: string;
  source: string;
  states: { t: number; bid: number | null; bid_qty: number | null; ask: number | null; ask_qty: number | null }[];
}

export interface TradeRow {
  ts: number;
  price: number;
  qty: number;
  buyer_is_maker: boolean;
  agg_trade_id: number;
  first_trade_id: number;
  last_trade_id: number;
}

export interface TradesResponse {
  symbol: string;
  source: string;
  columns: string[];
  rows: TradeRow[];
  truncated: boolean;
  total_in_window: number;
}

export interface RawRecordResponse {
  dataset: string;
  source_file: string;
  time_column: string;
  rows: Record<string, unknown>[];
  note: string;
}

/* ---------------------------------------------------------------- playbacks */

export interface Playback {
  run_id: string;
  method: string;
  strategy: string;
  source: string | null;
  created_at_utc: string | null;
  paths_run: number | null;
  total_trades: number | null;
  cumulative_return_mean: number | null;
  expectancy_per_trade_mean: number | null;
  max_drawdown_mean: number | null;
  sortino_mean: number | null;
  has_report: boolean;
  has_equity_paths: boolean;
  metrics: Record<string, number | string | null>[];
}

export interface PlaybackDetail extends Playback {
  report: string | null;
  equity: { path: number; step: number; equity: number }[];
  timeline: { fold: number | string | null; t: number | null; price: number | null; position: number | null; risk: number | null }[];
  symbol: string;
  chart_available: boolean;
  chart_unavailable_reason: string | null;
}

/* ----------------------------------------------------------------- sessions */

export interface LiveSession {
  session_id: string;
  day: string;
  instances: string[];
  sizes_bytes: Record<string, number>;
  store_present: boolean;
  storage: string;
  chart_available: boolean;
  chart_unavailable_reason: string | null;
  trade_count?: number;
  portfolio_count?: number;
  telemetry_count?: number;
  error?: string | null;
}

export interface LiveTrade {
  session_id: string;
  instance: string;
  symbol: string;
  event_time: { ms: number; iso: string };
  decision: string;
  entry_price: number | null;
  exit_price: number | null;
  fill_qty: number;
  fees: number;
  realized_pnl: number;
  decision_metadata: unknown;
  feature_inputs: unknown;
}

export interface LiveSessionDetail extends LiveSession {
  stores: { category: string; instance: string; bytes: number; files: number }[];
  control_files: { file: string; content: string }[];
  counts?: { trades: number; portfolios: number; telemetry: number };
  trades?: LiveTrade[];
  equity?: {
    t: number;
    iso: string;
    equity: number | null;
    cash: number | null;
    cumulative_return: number | null;
    drawdown: number | null;
    instance: string;
  }[];
  telemetry?: Record<string, unknown>[];
  decode_errors?: { store: string; error: string }[];
  decode_error?: string;
  symbol?: string;
  start_ms?: number;
  end_ms?: number;
  market_source?: string;
  reader?: { available: boolean; path: string | null; root: string; build: string | null };
}

/* --------------------------------------------------------------- strategies */

export interface Strategy {
  id: string;
  name: string;
  description: string;
  runtime: "python" | "rust";
  template: string;
  version: string;
  created_at: string;
  instruments: string[];
  archived: boolean;
  archived_at: string | null;
  source_files: string[];
  install_target: string;
  capabilities: Record<string, boolean>;
  content_hash: string;
  toolchain: string;
  versioned_location: string;
  origin?: "sodom" | "uets";
  read_only?: boolean;
}

export interface StrategyList {
  strategies: (Strategy & { runs: string[] })[];
  runtimes: { id: string; toolchain: string; description: string }[];
  templates: { id: string; label: string; enabled: boolean; reason?: string }[];
}

export interface StrategyDetail extends Strategy {
  files: Record<string, string>;
  runs: string[];
  installed: { path: string; present: boolean; note: string };
}

export interface CreateStrategyPayload {
  name: string;
  description: string;
  runtime: "python" | "rust";
  template: "single_asset";
  instruments: string[];
}

/* ----------------------------------------------------------------- research */

export interface ExperimentMethod {
  id: "cpcv" | "pwf" | "mc";
  label: string;
  engine: string;
  supported: string[];
  unsupported: Record<string, string>;
}

export interface ResearchResources {
  cpu_count: number;
  physical_cores: number | null;
  ram_total_gib: number;
  ram_available_gib: number;
  ram_used_gib: number;
  suggested_budget_gib: number;
  max_recommended_budget_gib: number;
}

export interface ResearchCoverage {
  label: string;
  start?: string | null;
  end?: string | null;
  available: boolean;
  reason?: string | null;
  synthetic?: boolean;
  symbols?: Record<string, { start: string; end: string }>;
}

export interface ResearchOptions {
  methods: ExperimentMethod[];
  eligible_strategies: Strategy[];
  ineligible_strategies: (Strategy & { reason: string })[];
  resources: ResearchResources;
  coverage: Record<string, ResearchCoverage>;
  symbols: string[];
}

export interface Experiment {
  id: string;
  strategy_id: string;
  strategy_name: string;
  strategy_version: string;
  strategy_hash: string;
  runtime: string;
  toolchain: string;
  method: string;
  method_label: string;
  symbol: string;
  source: string;
  start_date: string;
  end_date: string;
  parameters: Record<string, unknown>;
  memory_budget_gib: number;
  seed: number | null;
  created_at: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  pid: number | null;
  runner: string;
  config_path: string | null;
  config_sha256: string | null;
  output_dir: string | null;
  started_at: string | null;
  finished_at: string | null;
  exit_code: number | null;
  error: string | null;
  peak_rss_gib: number | null;
  budget_exceeded: boolean;
  result_run_id: string | null;
  config_text?: string;
}

export interface ExperimentDetail extends Experiment {
  memory: ExperimentMemory;
  log: { lines: string[]; size: number };
}

export interface ExperimentMemory {
  id: string;
  status: string;
  rss_gib: number;
  budget_gib: number;
  peak_gib: number | null;
  utilization: number;
}

/* ------------------------------------------------------------------- center */

export interface CenterStatus {
  host: {
    name: string;
    platform: string;
    python: string;
    root: string;
    backend_uptime_seconds: number;
    response_ms: number;
  };
  resources: ResearchResources & { cpu_percent: number; ram_percent: number };
  components: {
    uetsh: Component;
    uetsc: Component;
    uets_db: {
      state: string;
      path: string;
      detail: string;
      live_sessions: number;
      playbacks: number;
      datasets: number;
    };
    lob_replay: { available: boolean; path: string | null; usage: string };
  };
  processes: ProcessInfo[];
  experiments: {
    total: number;
    active: string[];
    queued: string[];
    recent: {
      id: string;
      strategy: string;
      method: string;
      status: string;
      started_at: string | null;
      peak_rss_gib: number | null;
      budget_gib: number;
    }[];
  };
  storage: {
    disk_total_gib: number;
    disk_used_gib: number;
    disk_percent: number;
    uets_db_gib: number;
    playback_gib: number;
  };
  logs: LogEntry[];
  generated_at: string;
}

export interface Component {
  state: string;
  processes: ProcessInfo[];
  detail: string | null;
}

export interface ProcessInfo {
  pid: number;
  name: string | null;
  command: string;
  started_at: string;
  rss_mib: number;
  cpu_percent: number;
}

export interface LogEntry {
  stream: string;
  file: string;
  size: number;
  modified: string;
  tail: string[];
  error_lines: string[];
}

/* --------------------------------------------------------------------- api */

export const api = {
  health: () => request<{ ok: boolean; root: string; db_root: string }>("/api/health"),

  datasets: () => request<{ datasets: Dataset[] }>("/api/catalog/datasets"),
  dataset: (id: string) => request<Dataset>(`/api/catalog/datasets/${encodeURIComponent(id)}`),
  sources: () => request<SourcesResponse>("/api/catalog/sources"),

  candles: (p: { symbol: string; start: string; end: string; interval: number }) =>
    request<CandleResponse>(`/api/chart/candles?${qs(p)}`),
  footprint: (p: { symbol: string; start: string; end: string; interval: number; tick: number }) =>
    request<FootprintResponse>(`/api/chart/footprint?${qs(p)}`),
  depth: (p: { symbol: string; start: string; end: string; buckets?: number }) =>
    request<{
      symbol: string;
      source: string;
      percentages: number[];
      unit: string;
      snapshots: { t: number; levels: Record<string, { depth: number; notional: number }> }[];
    }>(`/api/chart/depth?${qs(p)}`),
  book: (p: { symbol: string; ts: number; profile_window_ms?: number; tick?: number }) =>
    request<BookResponse>(`/api/chart/book?${qs(p)}`),
  bookRange: (p: { symbol: string; start: string; end: string }) =>
    request<BookRangeResponse>(`/api/chart/book/range?${qs(p)}`),
  trades: (p: { symbol: string; start: string; end: string; limit?: number }) =>
    request<TradesResponse>(`/api/chart/trades?${qs(p)}`),
  record: (p: { dataset_id: string; ts: number; limit?: number }) =>
    request<RawRecordResponse>(`/api/chart/record?${qs(p)}`),

  playbacks: () => request<{ playbacks: Playback[] }>("/api/playbacks"),
  playback: (id: string) => request<PlaybackDetail>(`/api/playbacks/${encodeURIComponent(id)}`),

  sessions: () => request<{ sessions: LiveSession[] }>("/api/sessions"),
  session: (id: string) => request<LiveSessionDetail>(`/api/sessions/${encodeURIComponent(id)}`),

  strategies: (includeArchived = false) =>
    request<StrategyList>(`/api/strategies?${qs({ include_archived: includeArchived })}`),
  strategy: (id: string) => request<StrategyDetail>(`/api/strategies/${id}`),
  createStrategy: (payload: CreateStrategyPayload) =>
    request<Strategy>("/api/strategies", { method: "POST", body: JSON.stringify(payload) }),
  archiveStrategy: (id: string) =>
    request<Strategy>(`/api/strategies/${id}/archive`, { method: "POST" }),
  restoreStrategy: (id: string) =>
    request<Strategy>(`/api/strategies/${id}/restore`, { method: "POST" }),

  researchOptions: () => request<ResearchOptions>("/api/research/options"),
  experiments: () => request<{ experiments: Experiment[] }>("/api/research/experiments"),
  experiment: (id: string) => request<ExperimentDetail>(`/api/research/experiments/${id}`),
  experimentLog: (id: string, tail = 400) =>
    request<{ lines: string[]; size: number }>(`/api/research/experiments/${id}/log?${qs({ tail })}`),
  experimentMemory: (id: string) =>
    request<ExperimentMemory>(`/api/research/experiments/${id}/memory`),
  createExperiment: (payload: {
    strategy_id: string;
    method: string;
    symbol: string;
    source: string;
    start_date: string;
    end_date: string;
    parameters: Record<string, number | string>;
    memory_budget_gib: number;
  }) => request<Experiment>("/api/research/experiments", { method: "POST", body: JSON.stringify(payload) }),
  cancelExperiment: (id: string) =>
    request<Experiment>(`/api/research/experiments/${id}/cancel`, { method: "POST" }),

  center: () => request<CenterStatus>("/api/center/status"),
  refreshCenter: () => request<CenterStatus>("/api/center/refresh", { method: "POST" }),
};

/* ------------------------------------------------------------------ helpers */

export const fmt = {
  price: (value: number | null | undefined, digits = 1) =>
    value === null || value === undefined || Number.isNaN(value)
      ? "—"
      : value.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits }),
  qty: (value: number | null | undefined, digits = 3) =>
    value === null || value === undefined || Number.isNaN(value)
      ? "—"
      : value.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits }),
  compact: (value: number | null | undefined) => {
    if (value === null || value === undefined || Number.isNaN(value)) return "—";
    const abs = Math.abs(value);
    if (abs >= 1e9) return `${(value / 1e9).toFixed(2)}B`;
    if (abs >= 1e6) return `${(value / 1e6).toFixed(2)}M`;
    if (abs >= 1e3) return `${(value / 1e3).toFixed(1)}k`;
    return value.toFixed(abs < 1 ? 3 : 0);
  },
  pct: (value: number | null | undefined, digits = 2) =>
    value === null || value === undefined || Number.isNaN(value)
      ? "—"
      : `${(value * 100).toFixed(digits)}%`,
  bytes: (value: number | null | undefined) => {
    if (!value) return "—";
    const units = ["B", "KB", "MB", "GB", "TB"];
    let v = value;
    let i = 0;
    while (v >= 1024 && i < units.length - 1) {
      v /= 1024;
      i += 1;
    }
    return `${v.toFixed(v < 10 ? 1 : 0)} ${units[i]}`;
  },
  time: (ms: number, withMillis = false) => {
    const d = new Date(ms);
    const base = d.toISOString().slice(11, withMillis ? 23 : 19);
    return base;
  },
  dateTime: (ms: number) => {
    const d = new Date(ms);
    return `${d.toISOString().slice(0, 10)} ${d.toISOString().slice(11, 19)}`;
  },
  /** UTC 'YYYY-MM-DD' for an epoch-ms value. */
  day: (ms: number) => new Date(ms).toISOString().slice(0, 10),
};

export const toIso = (ms: number) => new Date(ms).toISOString();
