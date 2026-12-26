import { API_BASE_URL } from "./constants";

class ApiError extends Error {
  code: string;
  details: Record<string, unknown> | null;

  constructor(code: string, message: string, details: Record<string, unknown> | null = null) {
    super(message);
    this.code = code;
    this.details = details;
  }
}

async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const url = `${API_BASE_URL}${path}`;
  const res = await fetch(url, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...options?.headers,
    },
  });

  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new ApiError(body.code || "UNKNOWN", body.message || res.statusText, body.details);
  }

  return res.json();
}

export interface PaginatedResponse<T> {
  items: T[];
  total: number;
}

export interface CostEstimate {
  amount: number;
  currency: string;
  pricing_version: string;
}

export interface LiveMetricsSummary {
  session_count: number;
  running_session_count: number;
  total_tokens: number;
  estimated_cost: CostEstimate;
  latest_session_id: string | null;
  // OTel receiver health (Task 6+)
  receiver_connected?: boolean;
  last_otel_received_at?: string | null;
  ingested_span_count?: number;
  ingested_log_count?: number;
  ingested_metric_count?: number;
  decode_error_count?: number;
}

export interface SessionFlag {
  code: string;
  severity: "info" | "warning" | "critical";
  value?: number | string | boolean;
  threshold?: number | string;
  evidence_span_ids: string[];
  evidence_log_ids: string[];
  reason: string;
}

export interface SessionSummary {
  id: string;
  source_kind: string; // "otel" | "jsonl_legacy" | "fixture"
  display_title: string;
  source_label: string | null;
  source_path: string | null;
  trace_id: string | null;
  span_id: string | null;
  turn_count: number;
  started_at: string | null;
  ended_at: string | null;
  status: string | null;
  total_tokens: number;
  estimated_cost: number;
  finding_count: number;
  estimated_saving_tokens: number;
  total_input_tokens: number;
  total_output_tokens: number;
  total_cache_read_tokens: number;
  total_cache_write_tokens: number;
  // Step 2: outcome + flags (backend already serves these)
  outcome?: string | null; // "done" | "partial" | "failed" | "blocked" | "unclear"
  outcome_confidence?: number | null;
  flags: SessionFlag[];
}

export interface ToolProfile {
  tool_name: string;
  call_count: number;
  error_count: number;
  error_rate: number;
  retry_count: number;
  same_error_repeat_count: number;
  avg_duration_ms: number | null;
  max_duration_ms: number | null;
  empty_result_rate: number | null;
  empty_result_source?: "events_json" | "unknown" | string | null;
}

export interface ContextComposition {
  session_id: string;
  system_tokens: number | null;
  developer_tokens: number | null;
  skill_body_tokens: number | null;
  tool_listing_tokens: number | null;
  user_tokens: number | null;
  assistant_tokens: number | null;
  tool_result_tokens: number | null;
  cache_read_tokens: number | null;
  cache_write_tokens: number | null;
  context_final_tokens: number | null;
  unknown_tokens: number | null;
}

export interface NoProgressCandidate {
  candidate_id: string;
  session_id: string;
  trace_id?: string | null;
  span_ids: string[];
  total_tokens: number;
  duration_ms?: number | null;
  tool_call_count: number;
  error_count: number;
  progress_signal_count: number;
  reason_code: string;
  evidence_level: "high" | "medium" | "low";
  detectability:
    | "otel_only"
    | "otel_plus_logs"
    | "requires_content"
    | "requires_memory_file"
    | "human_only";
  token_attribution_method:
    | "direct_span_usage"
    | "proportional_parent_usage"
    | "model_estimate"
    | "unknown";
}

export interface SessionDetail extends SessionSummary {
  total_input_tokens: number;
  total_output_tokens: number;
  total_cache_read_tokens: number;
  total_cache_write_tokens: number;
  tool_profiles?: ToolProfile[];
  context_composition?: ContextComposition | null;
  candidate_window_count?: number;
}

export interface TreeNode {
  id: string;
  type: "session" | "turn" | "agent_run" | "segment" | "api_call" | "action" | "response";
  label: string;
  total_tokens: number;
  input_tokens: number;
  output_tokens: number;
  cache_read_tokens: number;
  cache_write_tokens: number;
  finding_count: number;
  prompt_summary: string | null;
  segment_type: string | null;
  boundary_source: string | null;
  api_call_count: number | null;
  action_count: number | null;
  children: TreeNode[];
}

export interface FindingSummary {
  id: string;
  session_id: string;
  segment_id: string | null;
  action_id: string | null;
  finding_type: string;
  severity: string;
  confidence: number;
  title: string;
  description: string;
  wasted_tokens_estimate: number;
  evidence: Record<string, unknown> | null;
  evidence_event_ids: string[] | null;
  sequence_label: string | null;
  risk_level: string;
  rule_version: string | null;
  created_at: string | null;
}

export interface TaskBreakdown {
  input: number;
  output: number;
  cache_read: number;
  cache_write: number;
  total: number;
}

export interface UserTaskNode {
  id: string; // "task-node-1" 等
  name: string; // 任务描述，如 "环境与依赖初始化"
  status: "completed" | "in_progress" | "failed";
  description: string | null; // 任务详细，如 "加载工作路径、前置依赖验证及工具安装准备阶段"
  token_breakdown: TaskBreakdown;
  estimated_cost_cny: number;
  key_actions: string[]; // 顶层调用的主要功能/日志标签
  execution_node_ids: string[]; // 关联的所有 element/segment_id
  started_at: string | null;
  ended_at: string | null;
}

export interface TaskFlow {
  session_id: string;
  tasks: UserTaskNode[];
}

export type OtelEvidenceLevel = "basic" | "higher" | "highest";
export type InterventionLevel = "L0" | "L1" | "L2";

export interface MonitoringSettingsResponse {
  sessions_dir: string | null;
  resolved_sessions_dir: string | null;
  uses_default_sessions_dir: boolean;
  auto_import_on_startup: boolean;
  redact_sensitive: boolean;
  refresh_interval_seconds: number;
  enable_background_monitoring: boolean;
  enable_file_watcher: boolean;
  otel_evidence_level: OtelEvidenceLevel;
  intervention_level: InterventionLevel;
}

export interface MonitoringSettingsUpdate {
  sessions_dir?: string | null;
  auto_import_on_startup?: boolean;
  redact_sensitive?: boolean;
  refresh_interval_seconds?: number;
  enable_background_monitoring?: boolean;
  enable_file_watcher?: boolean;
  otel_evidence_level?: OtelEvidenceLevel;
  intervention_level?: InterventionLevel | null;
}

export interface EvidenceLevelInfo {
  level: OtelEvidenceLevel;
  label: string;
  description: string;
  claude_code_env: Record<string, string>;
  openclaw_config: Record<string, boolean>;
}

export interface EvidenceLevelsResponse {
  current: OtelEvidenceLevel;
  levels: EvidenceLevelInfo[];
}

export interface MonitoringScanRunSummary {
  id: string;
  trigger: "startup" | "manual" | "interval";
  status: "running" | "completed" | "failed";
  started_at: string;
  finished_at: string | null;
  discovered_file_count: number;
  candidate_file_count: number;
  completed_count: number;
  replaced_count: number;
  skipped_count: number;
  failed_count: number;
  ignored_count: number;
  error_message: string | null;
}

export interface MonitoringStatusResponse {
  is_scanning: boolean;
  effective_sessions_dir: string | null;
  refresh_interval_seconds: number;
  background_monitoring_enabled: boolean;
  file_watcher_enabled: boolean;
  watcher_available: boolean;
  watcher_status: "running" | "degraded" | "disabled";
  last_run: MonitoringScanRunSummary | null;
}

export interface MonitoringRefreshItem {
  display_path: string;
  status: "completed" | "replaced" | "skipped_existing" | "failed";
  session_id: string | null;
  error_message: string | null;
}

export interface MonitoringRefreshResponse {
  run: MonitoringScanRunSummary;
  items: MonitoringRefreshItem[];
}

export interface TelemetrySource {
  type: string; // "otel" | "jsonl_legacy"
  status: string; // "active" | "idle" | "error"
  last_seen: string | null;
  session_count: number;
  error_message: string | null;
}

export interface TelemetryStatusResponse {
  receiver_connected: boolean;
  last_received_at: string | null;
  ingested_span_count: number;
  ingested_log_count: number;
  ingested_metric_count: number;
  decode_error_count: number;
  sources: TelemetrySource[];
}

export const api = {
  sessions: {
    list: (limit = 50, offset = 0) =>
      request<PaginatedResponse<SessionSummary>>(`/api/sessions?limit=${limit}&offset=${offset}`),
    get: (id: string) => request<SessionDetail>(`/api/sessions/${id}`),
    tree: (id: string) => request<TreeNode>(`/api/sessions/${id}/tree`),
    findings: (id: string, severity?: string, limit = 50, offset = 0) => {
      const params = new URLSearchParams({ limit: String(limit), offset: String(offset) });
      if (severity) params.set("severity", severity);
      return request<PaginatedResponse<FindingSummary>>(
        `/api/sessions/${id}/findings?${params}`,
      );
    },
    suggestions: (id: string, limit = 50, offset = 0) =>
      request<PaginatedResponse<Record<string, unknown>>>(
        `/api/sessions/${id}/suggestions?limit=${limit}&offset=${offset}`,
      ),
    tools: (id: string) => request<ToolProfile[]>(`/api/sessions/${id}/tools`),
    context: (id: string) => request<ContextComposition>(`/api/sessions/${id}/context`),
    candidates: (id: string) => request<NoProgressCandidate[]>(`/api/sessions/${id}/candidates`),
    taskflow: (id: string) =>
      request<TaskFlow>(`/api/sessions/${id}/taskflow`),
  },
  liveMetrics: () => request<LiveMetricsSummary>("/api/metrics/live"),
  interventions: {
    create: (data: { suggestion_id: string; action: string; note?: string }) =>
      request<Record<string, unknown>>("/api/interventions", {
        method: "POST",
        body: JSON.stringify(data),
      }),
  },
  settings: {
    get: () => request<MonitoringSettingsResponse>("/api/settings"),
    evidenceLevels: () => request<EvidenceLevelsResponse>("/api/settings/evidence-levels"),
    update: (data: MonitoringSettingsUpdate) =>
      request<MonitoringSettingsResponse>("/api/settings", {
        method: "PUT",
        body: JSON.stringify(data),
      }),
  },
  monitoring: {
    status: () => request<MonitoringStatusResponse>("/api/monitoring/status"),
    refresh: () =>
      request<MonitoringRefreshResponse>("/api/monitoring/refresh", {
        method: "POST",
      }),
  },
  telemetry: {
    status: () => request<TelemetryStatusResponse>("/api/telemetry/status"),
    sources: () =>
      request<{ sources: TelemetrySource[] }>("/api/telemetry/sources"),
  },
};

export { ApiError };
