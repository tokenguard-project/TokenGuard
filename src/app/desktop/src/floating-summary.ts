export type FloatingPanelMode = "orb" | "left-panel" | "right-menu";
export type FloatingStatusLevel = "idle" | "normal" | "warm" | "hot" | "offline" | "error";
export type FloatingConstraintLevel = "L1" | "L2" | "L3" | "L4" | "L5";
export type FloatingAnalysisStatus =
  | "not_started"
  | "running"
  | "complete"
  | "partial"
  | "failed";
export type FloatingTokenState = "observed" | "pending" | "idle";

export interface FloatingTaskSummary {
  mode: "running" | "latest" | "empty" | "error";
  session_id: string | null;
  title: string;
  estimated_cost: number | null;
  finding_count: number | null;
  status: string | null;
  updated_at: string;
  error_message: string | null;
}

export interface FloatingPressureSummary {
  pressure_pct: number;
  status_level: FloatingStatusLevel;
  status_label: string;
  latest_session_id: string | null;
  total_input_tokens: number;
  total_output_tokens: number;
  total_cache_read_tokens: number;
  total_cache_write_tokens: number;
  current_window_seconds: number;
  current_token_state: FloatingTokenState;
  current_total_tokens: number;
  current_input_tokens: number;
  current_output_tokens: number;
  current_cache_read_tokens: number;
  current_cache_write_tokens: number;
  token_input_per_min: number | null;
  token_output_per_min: number | null;
  cpu_percent: number | null;
  disk_rw_mbps: number | null;
  memory_percent: number | null;
  sampled_at: string;
}

export interface FloatingMetricCard {
  key: "current" | "cpu" | "disk";
  label: string;
  value: string;
  state_label: string;
  tone: "ok" | "warn" | "danger" | "muted";
}

export interface FloatingCostEstimate {
  amount: number;
  currency: "CNY";
  pricing_version: string;
}

export interface FloatingRedundancyFinding {
  finding_id: string;
  session_id: string;
  node_id: string;
  span_id: string | null;
  display_label: string;
  category: string;
  decided_by: "structural" | "llm" | "agent" | string;
  rationale: string;
  criteria: Record<string, unknown>;
  evidence: Record<string, unknown>;
  chain_signature: string | null;
  token_usage: {
    total: number | null;
    input: number | null;
    output: number | null;
    cache_read: number | null;
    cache_write: number | null;
  };
  current_execution: {
    status: "running_external" | "not_running" | "constrain_only" | "unavailable" | "ambiguous";
    reason_code: string;
    process_count: number;
    can_kill_now: boolean;
    observed_at: string | null;
  };
  can_constrain_future: boolean;
}

export interface FloatingCategorySpanSummary {
  category: string;
  category_label: string;
  span_count: number;
  finding_count: number;
}

export interface FloatingSpanComposition {
  key: string;
  label: string;
  span_count: number;
}

export interface FloatingSpanSummary {
  total_span_count: number;
  normal_span_count: number;
  redundant_span_count: number;
  utilization_score: number | null;
  unbound_finding_count: number;
  unmatched_finding_span_count: number;
  category_filters: FloatingCategorySpanSummary[];
  composition: FloatingSpanComposition[];
}

export interface FloatingRedundancyState {
  session_id: string;
  analysis: {
    status: FloatingAnalysisStatus;
    provider_available: boolean | null;
    graph_node_count: number;
    graph_edge_count: number;
    candidate_count: number;
    finding_count: number;
    undecidable_count: number;
    error_code: string | null;
    error_message: string | null;
    last_success_at: string | null;
    updated_at: string | null;
    span_summary: FloatingSpanSummary;
  };
  findings: FloatingRedundancyFinding[];
}

export interface FloatingCurrentPreview {
  preview_id: string | null;
  session_id: string;
  expires_at: string | null;
  items: Array<{
    finding_id: string;
    display_label: string;
    action: "kill" | "not_running" | "constrain_only" | "no_longer_redundant" | "undecidable";
    reason_path: string;
    visibility: string;
    process_count: number;
    executable: boolean;
    reason_code: string;
    message: string;
  }>;
  executable_count: number;
  non_executable_count: number;
}

export interface FloatingCurrentExecution {
  preview_id: string;
  status: "complete" | "partial";
  items: Array<{
    finding_id: string;
    status: "killed" | "skipped_not_running" | "skipped_constrain_only" | "no_longer_redundant" | "undecidable" | "failed";
    reason_code: string;
    message: string;
  }>;
  killed_count: number;
  skipped_count: number;
  no_longer_redundant_count: number;
  undecidable_count: number;
  failed_count: number;
}

export interface FloatingDetailData {
  mode: "active" | "empty" | "error";
  pressure: FloatingPressureSummary;
  metric_cards: FloatingMetricCard[];
  analysis: FloatingRedundancyState["analysis"] | null;
  redundancy_findings: FloatingRedundancyFinding[];
  redundancy_error_message: string | null;
  saving_label: string;
  updated_at: string;
  error_message: string | null;
}

interface PressureApiResponse {
  pressure_pct: number;
  status_level: FloatingStatusLevel;
  status_label: string;
  latest_session_id: string | null;
  total_input_tokens?: number | null;
  total_output_tokens?: number | null;
  total_cache_read_tokens?: number | null;
  total_cache_write_tokens?: number | null;
  current_window_seconds?: number;
  current_token_state?: FloatingTokenState;
  current_total_tokens?: number | null;
  current_input_tokens?: number | null;
  current_output_tokens?: number | null;
  current_cache_read_tokens?: number | null;
  current_cache_write_tokens?: number | null;
  token_input_per_min: number | null;
  token_output_per_min: number | null;
  cpu_percent: number | null;
  disk_rw_mbps: number | null;
  memory_percent: number | null;
  sampled_at: string;
}

function emptyPressure(statusLevel: FloatingStatusLevel = "idle", message = "空闲"): FloatingPressureSummary {
  return {
    pressure_pct: 0,
    status_level: statusLevel,
    status_label: message,
    latest_session_id: null,
    total_input_tokens: 0,
    total_output_tokens: 0,
    total_cache_read_tokens: 0,
    total_cache_write_tokens: 0,
    current_window_seconds: 10,
    current_token_state: "idle",
    current_total_tokens: 0,
    current_input_tokens: 0,
    current_output_tokens: 0,
    current_cache_read_tokens: 0,
    current_cache_write_tokens: 0,
    token_input_per_min: null,
    token_output_per_min: null,
    cpu_percent: null,
    disk_rw_mbps: null,
    memory_percent: null,
    sampled_at: new Date().toISOString(),
  };
}

export class FloatingApiError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.name = "FloatingApiError";
    this.status = status;
    this.code = code;
  }
}

interface JsonRequestOptions {
  method?: "GET" | "POST" | "PUT" | "DELETE";
  body?: unknown;
}

export async function requestJson<T>(
  url: string,
  options: JsonRequestOptions = {},
  timeoutMs = 5000,
): Promise<T> {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(url, {
      method: options.method ?? "GET",
      signal: controller.signal,
      ...(options.body === undefined
        ? {}
        : {
            headers: { "content-type": "application/json" },
            body: JSON.stringify(options.body),
          }),
    });
    let payload: unknown = null;
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
    if (!response.ok) {
      const detail =
        payload && typeof payload === "object" && "detail" in payload
          ? (payload as { detail?: unknown }).detail
          : null;
      const detailObject = detail && typeof detail === "object"
        ? detail as Record<string, unknown>
        : {};
      const code = typeof detailObject.code === "string"
        ? detailObject.code
        : `HTTP_${response.status}`;
      const message = typeof detailObject.message === "string"
        ? detailObject.message
        : `API returned ${response.status}`;
      throw new FloatingApiError(response.status, code, message);
    }
    return payload as T;
  } finally {
    clearTimeout(timeout);
  }
}

function fetchJsonWithTimeout<T>(url: string, timeoutMs: number): Promise<T> {
  return requestJson<T>(url, {}, timeoutMs);
}

function formatTokenCompact(tokens: number): string {
  if (tokens >= 1_000_000) return `${(tokens / 1_000_000).toFixed(1)}M`;
  if (tokens >= 1_000) return `${(tokens / 1_000).toFixed(1)}K`;
  return String(tokens);
}

function formatRate(rate: number | null): string {
  return rate === null ? "--" : `${formatTokenCompact(rate)}/min`;
}

function normalizePressure(raw: PressureApiResponse): FloatingPressureSummary {
  return {
    ...raw,
    total_input_tokens: raw.total_input_tokens ?? 0,
    total_output_tokens: raw.total_output_tokens ?? 0,
    total_cache_read_tokens: raw.total_cache_read_tokens ?? 0,
    total_cache_write_tokens: raw.total_cache_write_tokens ?? 0,
    current_window_seconds: raw.current_window_seconds ?? 10,
    current_token_state: raw.current_token_state ?? (raw.current_total_tokens ? "observed" : "idle"),
    current_total_tokens: raw.current_total_tokens ?? 0,
    current_input_tokens: raw.current_input_tokens ?? 0,
    current_output_tokens: raw.current_output_tokens ?? 0,
    current_cache_read_tokens: raw.current_cache_read_tokens ?? 0,
    current_cache_write_tokens: raw.current_cache_write_tokens ?? 0,
  };
}

function resourceTone(value: number | null, warnAt: number, dangerAt: number): FloatingMetricCard["tone"] {
  if (value === null) return "muted";
  if (value >= dangerAt) return "danger";
  if (value >= warnAt) return "warn";
  return "ok";
}

function cpuStateLabel(cpuPercent: number | null): string {
  if (cpuPercent === null) return "读取中";
  if (cpuPercent >= 85) return "高占用";
  if (cpuPercent >= 60) return "偏高";
  return "正常";
}

function buildMetricCards(pressure: FloatingPressureSummary): FloatingMetricCard[] {
  const isPending = pressure.current_token_state === "pending";
  return [
    {
      key: "current",
      label: "当前 Token",
      value: isPending ? "--" : formatTokenCompact(pressure.current_total_tokens),
      state_label: isPending ? "统计中" : `${pressure.current_window_seconds}秒窗口`,
      tone: pressure.current_total_tokens > 0 ? "warn" : isPending ? "muted" : "ok",
    },
    {
      key: "cpu",
      label: "CPU占用",
      value: pressure.cpu_percent === null ? "--" : `${pressure.cpu_percent.toFixed(2)}%`,
      state_label: cpuStateLabel(pressure.cpu_percent),
      tone: resourceTone(pressure.cpu_percent, 60, 85),
    },
    {
      key: "disk",
      label: "磁盘读写",
      value: pressure.disk_rw_mbps === null ? "--" : `${pressure.disk_rw_mbps.toFixed(1)}MB/s`,
      state_label: pressure.disk_rw_mbps === null ? "读取中" : pressure.disk_rw_mbps > 8 ? "较高" : "正常",
      tone: pressure.disk_rw_mbps === null ? "muted" : pressure.disk_rw_mbps > 8 ? "warn" : "ok",
    },
  ];
}

function buildSavingLabel(findings: FloatingRedundancyFinding[]): string {
  const tokenValues = findings
    .map((finding) => finding.token_usage.total)
    .filter((value): value is number => typeof value === "number");
  if (tokenValues.length === 0) return "Token 估算不可用";
  const totalTokens = tokenValues.reduce((sum, value) => sum + value, 0);
  if (totalTokens <= 0) return "预计减少：当前无确认冗余项";
  return `预计减少：${formatTokenCompact(totalTokens)} tokens`;
}

const lastFreshDetailBySession = new Map<string, FloatingDetailData>();
const lastSessionByBackend = new Map<string, string>();

function detailCacheKey(backendUrl: string, sessionId: string): string {
  return `${backendUrl}\u0000${sessionId}`;
}

function withRefreshError(detail: FloatingDetailData, error: unknown): FloatingDetailData {
  const message = error instanceof Error ? error.message : "无法读取悬浮球数据";
  return {
    ...detail,
    error_message: message,
    saving_label: detail.saving_label || "可省资源：沿用上次数据",
  };
}

function sessionPath(backendUrl: string, sessionId: string, suffix = ""): string {
  return `${backendUrl}/api/sessions/${encodeURIComponent(sessionId)}/redundancy${suffix}`;
}

function isNonNegativeNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0;
}

function isSpanSummary(value: unknown): value is FloatingSpanSummary {
  if (!value || typeof value !== "object") return false;
  const summary = value as Record<string, unknown>;
  const score = summary.utilization_score;
  return (
    isNonNegativeNumber(summary.total_span_count) &&
    isNonNegativeNumber(summary.normal_span_count) &&
    isNonNegativeNumber(summary.redundant_span_count) &&
    (score === null || (isNonNegativeNumber(score) && score <= 100)) &&
    isNonNegativeNumber(summary.unbound_finding_count) &&
    isNonNegativeNumber(summary.unmatched_finding_span_count) &&
    Array.isArray(summary.category_filters) &&
    Array.isArray(summary.composition)
  );
}

const currentExecutionStatuses = new Set([
  "running_external", "not_running", "constrain_only", "unavailable", "ambiguous",
]);
const previewActions = new Set([
  "kill", "not_running", "constrain_only", "no_longer_redundant", "undecidable",
]);
const executionItemStatuses = new Set([
  "killed", "skipped_not_running", "skipped_constrain_only",
  "no_longer_redundant", "undecidable", "failed",
]);

function isCurrentExecution(value: unknown): boolean {
  if (!value || typeof value !== "object") return false;
  const execution = value as Record<string, unknown>;
  return (
    typeof execution.status === "string" && currentExecutionStatuses.has(execution.status) &&
    typeof execution.reason_code === "string" &&
    isNonNegativeNumber(execution.process_count) &&
    typeof execution.can_kill_now === "boolean" &&
    (execution.observed_at === null || typeof execution.observed_at === "string") &&
    execution.can_kill_now === (
      execution.status === "running_external" && Number(execution.process_count) > 0
    )
  );
}

function isRedundancyFinding(value: unknown): value is FloatingRedundancyFinding {
  if (!value || typeof value !== "object") return false;
  const finding = value as Record<string, unknown>;
  return (
    typeof finding.finding_id === "string" &&
    typeof finding.can_constrain_future === "boolean" &&
    isCurrentExecution(finding.current_execution) &&
    !("can_preview_current" in finding)
  );
}

function invalidContract(code: string, message: string): never {
  throw new FloatingApiError(502, code, message);
}

function hasExactKeys(value: Record<string, unknown>, keys: string[]): boolean {
  const actual = Object.keys(value).sort();
  return actual.length === keys.length &&
    actual.every((key, index) => key === [...keys].sort()[index]);
}

function validatePreview(value: unknown): FloatingCurrentPreview {
  if (!value || typeof value !== "object") {
    return invalidContract("INVALID_REDUNDANCY_PREVIEW", "Invalid redundancy preview");
  }
  const preview = value as Record<string, unknown>;
  if (!Array.isArray(preview.items) || !preview.items.every((raw) => {
    if (!raw || typeof raw !== "object") return false;
    const item = raw as Record<string, unknown>;
    return typeof item.action === "string" && previewActions.has(item.action) &&
      typeof item.reason_code === "string" && typeof item.executable === "boolean";
  })) {
    return invalidContract("INVALID_REDUNDANCY_PREVIEW", "Invalid redundancy preview");
  }
  return value as FloatingCurrentPreview;
}

function validateExecution(value: unknown): FloatingCurrentExecution {
  if (!value || typeof value !== "object") {
    return invalidContract("INVALID_REDUNDANCY_EXECUTION", "Invalid redundancy execution");
  }
  const report = value as Record<string, unknown>;
  if (!Array.isArray(report.items) || !report.items.every((raw) => {
    if (!raw || typeof raw !== "object") return false;
    const item = raw as Record<string, unknown>;
    return typeof item.status === "string" && executionItemStatuses.has(item.status) &&
      typeof item.reason_code === "string";
  })) {
    return invalidContract("INVALID_REDUNDANCY_EXECUTION", "Invalid redundancy execution");
  }
  return value as FloatingCurrentExecution;
}

function emptySpanSummary(): FloatingSpanSummary {
  return {
    total_span_count: 0,
    normal_span_count: 0,
    redundant_span_count: 0,
    utilization_score: null,
    unbound_finding_count: 0,
    unmatched_finding_span_count: 0,
    category_filters: [],
    composition: [],
  };
}

export async function fetchFloatingPressure(
  backendUrl: string,
): Promise<FloatingPressureSummary> {
  const pressureRaw = await fetchJsonWithTimeout<PressureApiResponse>(
    `${backendUrl}/api/metrics/pressure?include_redundant=false`,
    1500,
  );
  return normalizePressure(pressureRaw);
}

/**
 * Pressure fetch that degrades to an "offline" reading instead of throwing.
 *
 * The floating orb polls pressure on a timer; while the backend is starting
 * up (or is stopped) the fetch fails with ECONNREFUSED. Surfacing that as a
 * rejected IPC handler produces an alarming "Error occurred in handler" log
 * for what is a normal transient state, so callers driving the UI use this
 * variant to show "未连接" — mirroring how `fetchFloatingDetail` already
 * handles an unreachable backend. `fetchFloatingPressure` stays strict because
 * `fetchFloatingDetail` relies on its throw to enter its own error branch.
 */
export async function fetchFloatingPressureOrOffline(
  backendUrl: string,
): Promise<FloatingPressureSummary> {
  try {
    return await fetchFloatingPressure(backendUrl);
  } catch {
    return emptyPressure("error", "未连接");
  }
}

export function analyzeFloatingRedundancy(
  backendUrl: string,
  sessionId: string,
): Promise<FloatingRedundancyState> {
  return requestJson<FloatingRedundancyState>(
    sessionPath(backendUrl, sessionId, "/analyze"),
    { method: "POST" },
  );
}

/**
 * 当前状态预览：wire body 固定为三键对象（Phase 11 §1.1）。
 * policyRevision 缺失、非字符串或空白时在 fetch 之前拒绝——绝不发送
 * 缺 revision 的请求，也绝不在这里补一个默认值。
 */
export async function previewFloatingCurrentState(
  backendUrl: string,
  sessionId: string,
  findingIds: string[],
  policyRevision?: string,
): Promise<FloatingCurrentPreview> {
  if (typeof policyRevision !== "string" || policyRevision.trim().length === 0) {
    throw new FloatingApiError(
      0,
      "CLAUDE_POLICY_REVISION_REQUIRED",
      "缺少服务端导出的策略修订号，无法发起预览",
    );
  }
  const value = await requestJson<unknown>(
    sessionPath(backendUrl, sessionId, "/current-state/preview"),
    {
      method: "POST",
      body: {
        finding_ids: findingIds,
        adapter_variant: "legacy",
        policy_revision: policyRevision,
      },
    },
  );
  return validatePreview(value);
}

export async function executeFloatingCurrentState(
  backendUrl: string,
  sessionId: string,
  previewId: string,
): Promise<FloatingCurrentExecution> {
  const value = await requestJson<unknown>(
    sessionPath(backendUrl, sessionId, "/current-state/execute"),
    { method: "POST", body: { preview_id: previewId } },
  );
  return validateExecution(value);
}

export interface FloatingHookBlockResult {
  id: string;
  action: string;
  actor: string;
  result:
    | {
        action: string;
        session_id: string;
        reason: string;
        targets: Array<{
          tool: string;
          target: string;
          finding_id: string;
          category: string;
        }>;
      }
    | null;
}

function validateHookBlockResult(value: unknown): FloatingHookBlockResult {
  if (!value || typeof value !== "object") {
    return invalidContract("INVALID_HOOK_BLOCK_RESULT", "Invalid hook block result");
  }
  const summary = value as Record<string, unknown>;
  if (typeof summary.id !== "string" || typeof summary.action !== "string") {
    return invalidContract("INVALID_HOOK_BLOCK_RESULT", "Invalid hook block result");
  }
  return value as FloatingHookBlockResult;
}

export async function recordHookBlock(
  backendUrl: string,
  sessionId: string,
  findingIds: string[],
): Promise<FloatingHookBlockResult> {
  const value = await requestJson<unknown>(`${backendUrl}/api/interventions`, {
    method: "POST",
    body: {
      action: "hook_block",
      session_id: sessionId,
      finding_ids: findingIds,
    },
  });
  return validateHookBlockResult(value);
}

function failedRedundancyAnalysis(
  message: string,
  code: string,
): FloatingRedundancyState["analysis"] {
  return {
    status: "failed",
    provider_available: null,
    graph_node_count: 0,
    graph_edge_count: 0,
    candidate_count: 0,
    finding_count: 0,
    undecidable_count: 0,
    error_code: code,
    error_message: message,
    last_success_at: null,
    updated_at: null,
    span_summary: emptySpanSummary(),
  };
}

export async function fetchFloatingDetail(backendUrl: string): Promise<FloatingDetailData> {
  const updatedAt = new Date().toISOString();

  try {
    const pressure = await fetchFloatingPressure(backendUrl);

    if (!pressure.latest_session_id) {
      const detail: FloatingDetailData = {
        mode: "empty",
        pressure,
        metric_cards: buildMetricCards(pressure),
        analysis: null,
        redundancy_findings: [],
        redundancy_error_message: null,
        saving_label: "Token 估算不可用",
        updated_at: updatedAt,
        error_message: null,
      };
      lastSessionByBackend.delete(backendUrl);
      return detail;
    }
    lastSessionByBackend.set(backendUrl, pressure.latest_session_id);

    let analysis: FloatingRedundancyState["analysis"];
    let findings: FloatingRedundancyFinding[] = [];
    let redundancyErrorMessage: string | null = null;
    try {
      const state = await requestJson<FloatingRedundancyState>(
        sessionPath(backendUrl, pressure.latest_session_id),
        {},
        5000,
      );
      if (
        !state ||
        !state.analysis ||
        !isSpanSummary(state.analysis.span_summary) ||
        !Array.isArray(state.findings) ||
        !state.findings.every(isRedundancyFinding)
      ) {
        throw new FloatingApiError(502, "INVALID_REDUNDANCY_STATE", "Invalid redundancy state");
      }
      analysis = state.analysis;
      findings = state.findings;
    } catch (error) {
      const typedError = error instanceof FloatingApiError
        ? error
        : new FloatingApiError(502, "REDUNDANCY_STATE_UNAVAILABLE", "Redundancy state unavailable");
      analysis = failedRedundancyAnalysis(typedError.message, typedError.code);
      redundancyErrorMessage = typedError.message;
    }

    const detail: FloatingDetailData = {
      mode: "active",
      pressure,
      metric_cards: buildMetricCards(pressure),
      analysis,
      redundancy_findings: findings,
      redundancy_error_message: redundancyErrorMessage,
      saving_label: buildSavingLabel(findings),
      updated_at: updatedAt,
      error_message: redundancyErrorMessage,
    };
    lastFreshDetailBySession.set(
      detailCacheKey(backendUrl, pressure.latest_session_id),
      detail,
    );
    return detail;
  } catch (error) {
    const lastSessionId = lastSessionByBackend.get(backendUrl);
    const lastFreshDetail = lastSessionId
      ? lastFreshDetailBySession.get(detailCacheKey(backendUrl, lastSessionId))
      : null;
    if (lastFreshDetail) {
      return withRefreshError(lastFreshDetail, error);
    }
    const pressure = emptyPressure("error", "未连接");
    return {
      mode: "error",
      pressure,
      metric_cards: buildMetricCards(pressure),
      analysis: null,
      redundancy_findings: [],
      redundancy_error_message: null,
      saving_label: "Token 估算不可用",
      updated_at: updatedAt,
      error_message: error instanceof Error ? error.message : "无法读取悬浮球数据",
    };
  }
}

export async function fetchFloatingSummary(backendUrl: string): Promise<FloatingTaskSummary> {
  const detail = await fetchFloatingDetail(backendUrl);
  if (detail.mode === "error") {
    return {
      mode: "error",
      session_id: null,
      title: "",
      estimated_cost: null,
      finding_count: null,
      status: null,
      updated_at: detail.updated_at,
      error_message: detail.error_message,
    };
  }

  return {
    mode: detail.mode === "active" ? "latest" : "empty",
    session_id: detail.pressure.latest_session_id,
    title: detail.pressure.latest_session_id || "",
    estimated_cost: null,
    finding_count: detail.redundancy_findings.length,
    status: detail.pressure.status_level,
    updated_at: detail.updated_at,
    error_message: null,
  };
}

export async function saveConstraintAssist(
  backendUrl: string,
  enabled: boolean,
): Promise<boolean> {
  const payload = await requestJson<{ hermes_context_mode?: unknown }>(
    `${backendUrl}/api/settings/runtime`,
    { method: "PUT", body: { hermes_context_mode: enabled ? "normal" : "off" } },
  );
  return payload.hermes_context_mode !== "off";
}
