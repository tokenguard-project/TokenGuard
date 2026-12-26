/**
 * BackendLiveDataSource — pure document builder (plan-16 T3.1).
 *
 * Maps backend HTTP responses (pressure + live-snapshot + per-session
 * redundancy state) into the schema v2 live-consumption document that the
 * v5 floating shell renders. Honesty rules (plan-16 §3): missing data is
 * null (never a fabricated 0), rates only exist when the 10s window is
 * "observed", token totals are recomputed from components so the
 * view-model sum invariant holds by construction.
 */

interface ComponentCost {
  tokens: number;
  cost_cny: number | null;
}

interface SnapshotTokenUsage {
  total: ComponentCost;
  input: ComponentCost;
  output: ComponentCost;
  cache_read: ComponentCost;
  cache_write: ComponentCost;
}

interface SnapshotResources {
  cpu_percent: number | null;
  memory_used_bytes: number | null;
  memory_total_bytes: number | null;
  disk_read_bytes_per_second: number | null;
  disk_write_bytes_per_second: number | null;
  observed_at: string;
}

export interface SnapshotSession {
  session_id: string;
  display_title: string;
  source_kind: string;
  started_at: string | null;
  system_resources: SnapshotResources;
  token_usage: SnapshotTokenUsage;
}

export interface LiveSnapshotResponse {
  observed_at: string;
  pricing: {
    provider: string;
    model_profile: string;
    currency: string;
    pricing_version: string;
    source_url: string;
  };
  global_resources: SnapshotResources;
  sessions: SnapshotSession[];
  cumulative_cleanup?: {
    confirmed_reduced_tokens: number;
    confirmed_cleanup_count: number;
    estimated_saved_cny?: number | null;
  } | null;
}

export interface PressureResponse {
  latest_session_id?: string | null;
  sampled_at?: string;
  current_window_seconds?: number;
  current_token_state?: "observed" | "pending" | "idle";
  current_total_tokens?: number;
  current_input_tokens?: number;
  current_output_tokens?: number;
  current_cache_read_tokens?: number;
  current_cache_write_tokens?: number;
  current_total_cost_cny?: number;
  current_input_cost_cny?: number;
  current_output_cost_cny?: number;
  current_cache_read_cost_cny?: number;
  current_cache_write_cost_cny?: number;
}

interface RedundancyFinding {
  finding_id: string;
  session_id: string;
  can_constrain_future: boolean;
  display_label: string;
  category: string;
  token_usage?: { total?: number | null };
  current_execution?: {
    can_kill_now?: boolean;
    observed_at?: string | null;
  };
}

/** 服务端 analysis 状态里与本壳子相关的唯一事实：legacy 策略修订号（§1.1）。 */
export interface RedundancyAnalysis {
  legacy_policy_revision?: unknown;
}

export interface RedundancyState {
  analysis?: RedundancyAnalysis;
  findings?: RedundancyFinding[];
  constraint_suggestions?: Array<{
    suggestion_key: string;
    prompt_hint: string;
    triggered_finding_ids: string[];
    recommended_level?: string;
    category_labels?: string[];
  }>;
}

export interface ResolvedConstraintGroup {
  session_id: string;
  finding_ids: string[];
  constraint_keys: string[];
}

interface TrustedConstraintEntry {
  sessionId: string;
  findingIds: string[];
  itemKeys: string[];
  constraintKey: string;
  promptHint: string;
  categoryLabels: string[];
}

interface TrustedConstraintIndex {
  constraints: Map<string, TrustedConstraintEntry[]>;
  items: Map<string, Array<{ sessionId: string; findingId: string }>>;
}

interface PublishedTrustedView {
  snapshotIdentity: string;
  redundancyBySession: Record<string, RedundancyState | null | undefined>;
  constraintDeliveryBySession: Record<string, PublicConstraintDelivery | undefined>;
  constraintIndex: TrustedConstraintIndex;
}

interface PublicConstraintDelivery {
  host_kind: "claude" | null;
  delivery_state:
    | "prepared"
    | "launched"
    | "observe"
    | "injected_soft"
    | "advisory"
    | "shadow"
    | "pending_restart"
    | "enforced"
    | "unsupported"
    | "failed"
    | "removed";
  scope: "cwd" | null;
  removable: boolean;
  message: string;
}

export interface InjectionRecord {
  timestamp: string;
  title: string;
  result: string;
}

export interface LiveSourceState {
  now: string;
  pressure: PressureResponse | null;
  lastObservedPressure?: PressureResponse | null;
  snapshot: LiveSnapshotResponse | null;
  redundancyBySession: Record<string, RedundancyState | null | undefined>;
  injectionRecords: InjectionRecord[];
  settings: {
    orbVariant?: "rate" | "energy";
    interventionLevel?: string | null;
  };
  constraintDeliveryBySession?: Record<string, PublicConstraintDelivery | undefined>;
  trustedConstraintIndex?: TrustedConstraintIndex | null;
  /**
   * 最近一次写操作的执行结果（plan-17 阶段 C）。壳子每 2.5s 用文档整体覆盖
   * model，结果不在这里带上就会被冲掉；无结果时留空即回落到 idle。
   */
  executionFlow?: Record<string, unknown> | null;
  flavor?: string;
  cleanupRecords?: CleanupRecordView[];
  constraintAssistEnabled?: boolean;
}

type LiveState = "active" | "recent" | "empty" | "unavailable";

const CATEGORY_LABELS: Record<string, string> = {
  goal_inflation: "任务范围膨胀",
  idle_loop: "空转循环",
  irrelevant_read: "无关读取",
  high_token_low_output: "高 Token 低产出",
};

/** One cleanup the user confirmed, ready to render — no raw identities. */
export interface CleanupRecordView {
  session_key: string;
  session_display_title: string;
  title: string;
  category_label: string;
  confirmed_at: string | null;
  blocked_count: number;
}

interface RawCleanupRecord {
  target: string;
  tool: string;
  category: string | null;
  confirmed_at: string | null;
  blocked_count: number;
}

/** Turn an internal target identity into something a person can read.
 *
 * `artifact:<kind>:<name>#<hash>` → `<name>`; a path → its last segment;
 * anything else → a trimmed, length-capped copy of the string itself.
 */
export function readableTargetName(target: string): string {
  if (target.startsWith("artifact:")) {
    const afterPrefix = target.slice("artifact:".length);
    const kindColon = afterPrefix.indexOf(":");
    const rest = kindColon >= 0 ? afterPrefix.slice(kindColon + 1) : "";
    const hashIndex = rest.lastIndexOf("#");
    const candidate = hashIndex >= 0 ? rest.slice(0, hashIndex) : rest;
    if (candidate.length > 0) return capName(candidate);
    return capName(target);
  }
  const withoutTrailingSeparators = target.replace(/[\/\\]+$/, "");
  const lastSeparator = Math.max(
    withoutTrailingSeparators.lastIndexOf("/"),
    withoutTrailingSeparators.lastIndexOf("\\"),
  );
  const candidate =
    lastSeparator >= 0
      ? withoutTrailingSeparators.slice(lastSeparator + 1)
      : withoutTrailingSeparators;
  if (candidate.length > 0) return capName(candidate);
  return capName(target);
}

function capName(value: string): string {
  const trimmed = value.trim();
  return trimmed.length > 40 ? `${trimmed.slice(0, 39)}…` : trimmed;
}

const SOURCE_LABELS: Record<string, string> = {
  otel_raw: "Claude Code",
  otel_claude_code: "Claude Code",
  taowork_diagnostics: "历史 TaoWork（只读）",
  jsonl_legacy: "OpenClaw",
  otel_openclaw: "OpenClaw",
  hermes_diagnostics: "码客龙",
};

const NAVIGATION = {
  current_route: "live",
  items: [
    { route: "live", label: "实况" },
    { route: "details", label: "明细" },
    { route: "execution", label: "执行" },
    { route: "settings", label: "设置" },
  ],
};

const FALLBACK_PRICING = {
  provider: "DeepSeek",
  model_profile: "deepseek-v4-flash",
  currency: "CNY",
  pricing_version: "deepseek_v4_flash_official_2026_06",
  source_url: "https://api-docs.deepseek.com/zh-cn/quick_start/pricing/",
};

const IDLE_EXECUTION_FLOW = {
  state: "idle",
  items: [],
  result: {
    status: "idle",
    success_count: 0,
    failure_count: 0,
    unconfirmed_count: 0,
    reduced_tokens: null,
    reduced_cost_cny: null,
  },
};

const MAX_INJECTION_RECORDS = 50;

function savingLevel(interventionLevel: string | null | undefined): "温和" | "均衡" | "积极" {
  if (interventionLevel === "L1" || interventionLevel === "L2") return "温和";
  if (interventionLevel === "L4" || interventionLevel === "L5") return "积极";
  return "均衡";
}

function component(raw: ComponentCost | undefined): ComponentCost {
  const tokens = raw && Number.isFinite(raw.tokens) ? Math.max(0, Math.trunc(raw.tokens)) : 0;
  const cost = raw && typeof raw.cost_cny === "number" && raw.cost_cny >= 0 ? raw.cost_cny : null;
  return { tokens, cost_cny: cost };
}

function usageFromComponents(parts: {
  input: ComponentCost;
  output: ComponentCost;
  cache_hit_input: ComponentCost;
  cache_hit_output: ComponentCost;
}) {
  const ordered = [parts.input, parts.output, parts.cache_hit_input, parts.cache_hit_output];
  const tokens = ordered.reduce((sum, part) => sum + part.tokens, 0);
  const costs = ordered.map((part) => part.cost_cny);
  const totalCost = costs.every((cost) => cost !== null)
    ? (costs as number[]).reduce((sum, cost) => sum + cost, 0)
    : null;
  return {
    total: { tokens, cost_cny: totalCost },
    input: parts.input,
    output: parts.output,
    cache_hit_input: parts.cache_hit_input,
    cache_hit_output: parts.cache_hit_output,
  };
}

/** cache_read → 缓存读取槽位, cache_write → 缓存创建槽位 (labels fixed in renderer). */
function toV2Usage(raw: SnapshotTokenUsage) {
  return usageFromComponents({
    input: component(raw.input),
    output: component(raw.output),
    cache_hit_input: component(raw.cache_read),
    cache_hit_output: component(raw.cache_write),
  });
}

function toV2CurrentUsage(raw: PressureResponse) {
  return usageFromComponents({
    input: component({
      tokens: raw.current_input_tokens || 0,
      cost_cny: raw.current_input_cost_cny ?? null,
    }),
    output: component({
      tokens: raw.current_output_tokens || 0,
      cost_cny: raw.current_output_cost_cny ?? null,
    }),
    cache_hit_input: component({
      tokens: raw.current_cache_read_tokens || 0,
      cost_cny: raw.current_cache_read_cost_cny ?? null,
    }),
    cache_hit_output: component({
      tokens: raw.current_cache_write_tokens || 0,
      cost_cny: raw.current_cache_write_cost_cny ?? null,
    }),
  });
}

function sanitizeResources(raw: SnapshotResources | undefined, fallbackObservedAt: string): SnapshotResources {
  return {
    cpu_percent: raw && typeof raw.cpu_percent === "number" ? raw.cpu_percent : null,
    memory_used_bytes: raw && typeof raw.memory_used_bytes === "number" ? raw.memory_used_bytes : null,
    memory_total_bytes: raw && typeof raw.memory_total_bytes === "number" ? raw.memory_total_bytes : null,
    disk_read_bytes_per_second:
      raw && typeof raw.disk_read_bytes_per_second === "number" ? raw.disk_read_bytes_per_second : null,
    disk_write_bytes_per_second:
      raw && typeof raw.disk_write_bytes_per_second === "number" ? raw.disk_write_bytes_per_second : null,
    observed_at: raw && raw.observed_at ? raw.observed_at : fallbackObservedAt,
  };
}

function sanitizeInjectionRecords(records: InjectionRecord[]): InjectionRecord[] {
  return records
    .filter((record) => record && record.timestamp && record.title && record.result)
    .slice(0, MAX_INJECTION_RECORDS)
    .map((record) => ({
      timestamp: record.timestamp,
      title: record.title,
      result: record.result,
    }));
}

export interface BackendLiveDataSourceDeps {
  backendUrl: string;
  fetchJson: (url: string, timeoutMs: number) => Promise<unknown>;
  readInjectionRecords: () => InjectionRecord[];
  getSettings: () => LiveSourceState["settings"];
  getExecutionFlow?: () => Record<string, unknown> | null;
  getFlavor?: () => string;
  refreshConstraintDeliveries?: (sessions: SnapshotSession[]) => Promise<void>;
  getConstraintDeliveryBySession?: (
    sessionKey: string,
  ) => PublicConstraintDelivery | null;
  now?: () => string;
  fastIntervalMs?: number;
  slowIntervalMs?: number;
}

const FAST_TIMEOUT_MS = 1500;
// live-snapshot 在 4.9GB 真实库高负载下会超过 1.5s（T3.5 实测），单独放宽；
// pressure 维持 plan-9 §3.5 的 1.5s 契约不变。
const SNAPSHOT_TIMEOUT_MS = 5000;
const SLOW_TIMEOUT_MS = 5000;
const DEFAULT_FAST_INTERVAL_MS = 2000;
const DEFAULT_SLOW_INTERVAL_MS = 10000;
const LAST_OBSERVED_TTL_MS = 60_000;

function isUsableObservedPressure(raw: PressureResponse): boolean {
  if (
    raw.current_token_state !== "observed"
    || typeof raw.latest_session_id !== "string"
    || !raw.latest_session_id
    || !Number.isFinite(Date.parse(raw.sampled_at || ""))
  ) {
    return false;
  }
  return toV2CurrentUsage(raw).total.tokens > 0;
}

function recentPressureFor(state: LiveSourceState): PressureResponse | null {
  const current = state.pressure;
  const observed = state.lastObservedPressure;
  if (
    !current
    || !observed
    || !current.latest_session_id
    || current.latest_session_id !== observed.latest_session_id
  ) {
    return null;
  }
  const observedAtMs = Date.parse(observed.sampled_at || "");
  const nowMs = Date.parse(state.now);
  if (
    !Number.isFinite(observedAtMs)
    || !Number.isFinite(nowMs)
    || nowMs < observedAtMs
    || nowMs - observedAtMs > LAST_OBSERVED_TTL_MS
  ) {
    return null;
  }
  return observed;
}

function buildTrustedConstraintIndex(
  sessions: SnapshotSession[],
  redundancyBySession: Record<string, RedundancyState | null | undefined>,
): TrustedConstraintIndex {
  const constraints = new Map<string, TrustedConstraintEntry[]>();
  const items = new Map<string, Array<{ sessionId: string; findingId: string }>>();

  for (const session of sessions) {
    const redundancy = redundancyBySession[session.session_id];
    if (!redundancy) continue;
    const eligibleFindings = new Map(
      (redundancy.findings || [])
        .filter(
          (finding) =>
            finding.can_constrain_future === true &&
            finding.session_id === session.session_id,
        )
        .map((finding) => [finding.finding_id, finding]),
    );
    for (const findingId of eligibleFindings.keys()) {
      const candidates = items.get(findingId) || [];
      candidates.push({ sessionId: session.session_id, findingId });
      items.set(findingId, candidates);
    }
    const categoryLabels = Array.from(
      new Set(
        (redundancy.findings || []).map(
          (finding) => CATEGORY_LABELS[finding.category] || finding.category,
        ),
      ),
    );

    for (const suggestion of redundancy.constraint_suggestions || []) {
      const findingIds = Array.from(new Set(suggestion.triggered_finding_ids || [])).sort();
      if (
        !/^[0-9a-f]{64}$/.test(suggestion.suggestion_key) ||
        typeof suggestion.prompt_hint !== "string" ||
        suggestion.prompt_hint.trim().length === 0 ||
        findingIds.length === 0 ||
        findingIds.some((findingId) => !eligibleFindings.has(findingId))
      ) {
        continue;
      }
      const entry: TrustedConstraintEntry = {
        sessionId: session.session_id,
        findingIds,
        itemKeys: findingIds,
        constraintKey: suggestion.suggestion_key,
        promptHint: suggestion.prompt_hint.trim(),
        categoryLabels,
      };
      const candidates = constraints.get(entry.constraintKey) || [];
      candidates.push(entry);
      constraints.set(entry.constraintKey, candidates);
    }
  }
  return { constraints, items };
}

function selectLatestDetailSessions(
  sessions: SnapshotSession[],
  pressure: PressureResponse | null,
): SnapshotSession[] {
  const latestSessionId = pressure?.latest_session_id;
  if (!latestSessionId) return sessions;
  const latestSessions = sessions.filter((session) => session.session_id === latestSessionId);
  // The two endpoints are polled independently. During the short interval where
  // pressure has advanced but live-snapshot has not, retain the previous evidence
  // instead of showing an empty details panel.
  return latestSessions.length > 0 ? latestSessions : sessions;
}

function restrictTrustedConstraintIndex(
  index: TrustedConstraintIndex,
  sessions: SnapshotSession[],
): TrustedConstraintIndex {
  const allowedSessionIds = new Set(sessions.map((session) => session.session_id));
  const constraints = new Map<string, TrustedConstraintEntry[]>();
  for (const [constraintKey, candidates] of index.constraints.entries()) {
    const visibleCandidates = candidates.filter((candidate) => allowedSessionIds.has(candidate.sessionId));
    if (visibleCandidates.length > 0) constraints.set(constraintKey, visibleCandidates);
  }
  const items = new Map<string, Array<{ sessionId: string; findingId: string }>>();
  for (const [itemKey, candidates] of index.items.entries()) {
    const visibleCandidates = candidates.filter((candidate) => allowedSessionIds.has(candidate.sessionId));
    if (visibleCandidates.length > 0) items.set(itemKey, visibleCandidates);
  }
  return { constraints, items };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

const CONSTRAINT_DELIVERY_STATES = new Set([
  "prepared",
  "launched",
  "observe",
  "injected_soft",
  "advisory",
  "shadow",
  "pending_restart",
  "enforced",
  "unsupported",
  "failed",
  "removed",
]);

function cloneDelivery(delivery: PublicConstraintDelivery): PublicConstraintDelivery {
  return {
    host_kind: delivery.host_kind,
    delivery_state: delivery.delivery_state,
    scope: delivery.scope,
    removable: delivery.removable,
    message: delivery.message,
  };
}

function cloneDeliveryMap(
  deliveries: Record<string, PublicConstraintDelivery | undefined>,
): Record<string, PublicConstraintDelivery | undefined> {
  return Object.fromEntries(
    Object.entries(deliveries).map(([sessionId, delivery]) => [
      sessionId,
      delivery ? cloneDelivery(delivery) : undefined,
    ]),
  );
}

function sanitizeConstraintDelivery(value: unknown): PublicConstraintDelivery | null {
  if (!isRecord(value)) return null;
  const hostKind = value.host_kind;
  const deliveryState = value.delivery_state;
  if (hostKind !== null && hostKind !== "claude") return null;
  if (typeof deliveryState !== "string" || !CONSTRAINT_DELIVERY_STATES.has(deliveryState)) {
    return null;
  }
  if (value.scope !== null && value.scope !== "cwd") return null;
  if (typeof value.removable !== "boolean" || typeof value.message !== "string") return null;
  if (
    (["shadow", "pending_restart", "removed"].includes(deliveryState) &&
      value.removable !== false) ||
    (deliveryState === "enforced" && value.removable !== true)
  ) {
    return null;
  }
  return cloneDelivery({
    host_kind: hostKind,
    delivery_state: deliveryState as PublicConstraintDelivery["delivery_state"],
    scope: value.scope,
    removable: value.removable,
    message: value.message,
  });
}

function markConstraintDeliveryUnverified(
  delivery: PublicConstraintDelivery,
): PublicConstraintDelivery {
  return {
    ...delivery,
    delivery_state: delivery.delivery_state === "enforced" ? "failed" : delivery.delivery_state,
    removable: false,
    message: `${delivery.message}（状态复核失败，暂不可移除）`,
  };
}

function isComponentCost(value: unknown): value is ComponentCost {
  return (
    isRecord(value) &&
    typeof value.tokens === "number" &&
    Number.isInteger(value.tokens) &&
    value.tokens >= 0 &&
    (value.cost_cny === null ||
      (typeof value.cost_cny === "number" &&
        Number.isFinite(value.cost_cny) &&
        value.cost_cny >= 0))
  );
}

function isNullableNonNegativeInteger(value: unknown): value is number | null {
  return (
    value === null ||
    (typeof value === "number" && Number.isInteger(value) && value >= 0)
  );
}

function isNullableNonNegativeNumber(value: unknown): value is number | null {
  return (
    value === null ||
    (typeof value === "number" && Number.isFinite(value) && value >= 0)
  );
}

function isNullableCpuPercent(value: unknown): value is number | null {
  return (
    value === null ||
    (typeof value === "number" &&
      Number.isFinite(value) &&
      value >= 0 &&
      value <= 100)
  );
}

function isSnapshotResources(value: unknown): value is SnapshotResources {
  return (
    isRecord(value) &&
    isNullableCpuPercent(value.cpu_percent) &&
    isNullableNonNegativeInteger(value.memory_used_bytes) &&
    isNullableNonNegativeInteger(value.memory_total_bytes) &&
    isNullableNonNegativeNumber(value.disk_read_bytes_per_second) &&
    isNullableNonNegativeNumber(value.disk_write_bytes_per_second) &&
    isRfc3339DateTime(value.observed_at)
  );
}

function isSnapshotSession(value: unknown): value is SnapshotSession {
  if (!isRecord(value) || !isRecord(value.token_usage)) return false;
  return (
    isNonBlankString(value.session_id) &&
    isNonBlankString(value.display_title) &&
    isNonBlankString(value.source_kind) &&
    (value.started_at === null || isRfc3339DateTime(value.started_at)) &&
    isSnapshotResources(value.system_resources) &&
    isComponentCost(value.token_usage.total) &&
    isComponentCost(value.token_usage.input) &&
    isComponentCost(value.token_usage.output) &&
    isComponentCost(value.token_usage.cache_read) &&
    isComponentCost(value.token_usage.cache_write)
  );
}

function isAbsoluteHttpUrl(value: unknown): value is string {
  if (
    !isNonBlankString(value) ||
    !/^https?:\/\/[^\\\s]+$/i.test(value)
  ) {
    return false;
  }
  try {
    const parsed = new URL(value);
    return (
      (parsed.protocol === "http:" || parsed.protocol === "https:") &&
      parsed.hostname.length > 0
    );
  } catch {
    return false;
  }
}

function isSnapshotPricing(value: unknown): value is LiveSnapshotResponse["pricing"] {
  return (
    isRecord(value) &&
    isNonBlankString(value.provider) &&
    isNonBlankString(value.model_profile) &&
    value.currency === "CNY" &&
    isNonBlankString(value.pricing_version) &&
    isAbsoluteHttpUrl(value.source_url)
  );
}

function isCumulativeCleanup(
  value: unknown,
): value is LiveSnapshotResponse["cumulative_cleanup"] {
  return (
    value === undefined ||
    value === null ||
    (isRecord(value) &&
      typeof value.confirmed_reduced_tokens === "number" &&
      Number.isInteger(value.confirmed_reduced_tokens) &&
      value.confirmed_reduced_tokens >= 0)
  );
}

function isLiveSnapshotResponse(value: unknown): value is LiveSnapshotResponse {
  if (
    !isRecord(value) ||
    !isSnapshotPricing(value.pricing) ||
    !isSnapshotResources(value.global_resources)
  ) {
    return false;
  }
  return (
    isRfc3339DateTime(value.observed_at) &&
    Array.isArray(value.sessions) &&
    value.sessions.every(isSnapshotSession) &&
    isCumulativeCleanup(value.cumulative_cleanup)
  );
}

function isNonBlankString(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function isFindingTokenUsage(value: unknown): boolean {
  if (value === undefined) return true;
  if (!isRecord(value)) return false;
  return (
    value.total === undefined ||
    value.total === null ||
    (typeof value.total === "number" &&
      Number.isFinite(value.total) &&
      value.total >= 0)
  );
}

function isRfc3339DateTime(value: unknown): value is string {
  if (typeof value !== "string") return false;
  const match =
    /^(\d{4})-(\d{2})-(\d{2})[Tt ](\d{2}):(\d{2}):(\d{2}(?:\.\d+)?)(?:[Zz]|([+-])(\d{2})(?::?(\d{2}))?)$/.exec(
      value,
    );
  if (!match) return false;

  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  const hour = Number(match[4]);
  const minute = Number(match[5]);
  const second = Number(match[6]);
  const offsetSign = match[7] === "-" ? -1 : 1;
  const offsetHour = Number(match[8] || 0);
  const offsetMinute = Number(match[9] || 0);
  const leapYear = year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0);
  const daysInMonth = [
    0,
    31,
    leapYear ? 29 : 28,
    31,
    30,
    31,
    30,
    31,
    31,
    30,
    31,
    30,
    31,
  ];
  if (
    month < 1 ||
    month > 12 ||
    day < 1 ||
    day > daysInMonth[month] ||
    offsetHour > 23 ||
    offsetMinute > 59
  ) {
    return false;
  }
  if (hour <= 23 && minute <= 59 && second < 60) return true;

  // Match ajv-formats' RFC3339 leap-second rule after applying the offset.
  const utcMinute = minute - offsetMinute * offsetSign;
  const utcHour = hour - offsetHour * offsetSign - (utcMinute < 0 ? 1 : 0);
  return (
    (utcHour === 23 || utcHour === -1) &&
    (utcMinute === 59 || utcMinute === -1) &&
    second >= 60 &&
    second < 61
  );
}

function isCurrentExecution(value: unknown): boolean {
  if (value === undefined) return true;
  if (!isRecord(value)) return false;
  return (
    (value.can_kill_now === undefined || typeof value.can_kill_now === "boolean") &&
    (value.observed_at === undefined ||
      value.observed_at === null ||
      isRfc3339DateTime(value.observed_at))
  );
}

function isRedundancyFinding(value: unknown): value is RedundancyFinding {
  return (
    isRecord(value) &&
    isNonBlankString(value.finding_id) &&
    isNonBlankString(value.session_id) &&
    typeof value.can_constrain_future === "boolean" &&
    isNonBlankString(value.display_label) &&
    isNonBlankString(value.category) &&
    isFindingTokenUsage(value.token_usage) &&
    isCurrentExecution(value.current_execution)
  );
}

function isConstraintSuggestion(
  value: unknown,
): value is NonNullable<RedundancyState["constraint_suggestions"]>[number] {
  return (
    isRecord(value) &&
    typeof value.suggestion_key === "string" &&
    /^[0-9a-f]{64}$/.test(value.suggestion_key) &&
    isNonBlankString(value.prompt_hint) &&
    Array.isArray(value.triggered_finding_ids) &&
    value.triggered_finding_ids.length > 0 &&
    value.triggered_finding_ids.every(isNonBlankString) &&
    new Set(value.triggered_finding_ids).size === value.triggered_finding_ids.length &&
    (value.recommended_level === undefined || isNonBlankString(value.recommended_level)) &&
    (value.category_labels === undefined ||
      (Array.isArray(value.category_labels) &&
        value.category_labels.every(isNonBlankString)))
  );
}

/** 旧后端没有 analysis 字段；新后端给了就必须是对象，revision 只能是字符串或空。 */
function isLegacyAnalysis(value: unknown): value is RedundancyAnalysis {
  if (value === undefined) return true;
  if (!isRecord(value)) return false;
  return (
    value.legacy_policy_revision === undefined ||
    value.legacy_policy_revision === null ||
    typeof value.legacy_policy_revision === "string"
  );
}

export function isRedundancyState(value: unknown): value is RedundancyState {
  if (
    !isRecord(value) ||
    !Array.isArray(value.findings) ||
    !Array.isArray(value.constraint_suggestions) ||
    !isLegacyAnalysis(value.analysis)
  ) {
    return false;
  }
  return (
    value.findings.every(isRedundancyFinding) &&
    value.constraint_suggestions.every(isConstraintSuggestion)
  );
}

/**
 * 服务端导出的 legacy 策略修订号：只接受非空字符串并原样透传。
 * 缺失、非字符串、空白一律投影为 null（不可选择、不可发送）——绝不以当前
 * 时间、session key 或 finding id 本地拼造一个默认 revision（Phase 11 §1.1）。
 */
export function legacyPolicyRevision(
  redundancy: RedundancyState | null | undefined,
): string | null {
  const revision = redundancy ? redundancy.analysis?.legacy_policy_revision : undefined;
  return typeof revision === "string" && revision.trim().length > 0 ? revision : null;
}

function isRawCleanupRecordArray(value: unknown): value is RawCleanupRecord[] {
  return (
    Array.isArray(value) &&
    value.every(
      (item) =>
        item !== null &&
        typeof item === "object" &&
        typeof (item as RawCleanupRecord).target === "string" &&
        (item as RawCleanupRecord).target.length > 0 &&
        typeof (item as RawCleanupRecord).tool === "string" &&
        typeof (item as RawCleanupRecord).blocked_count === "number" &&
        Number.isFinite((item as RawCleanupRecord).blocked_count),
    )
  );
}

function snapshotAuthorizationFingerprint(snapshot: LiveSnapshotResponse): string {
  return JSON.stringify(
    {
      provider: snapshot.pricing.provider,
      model_profile: snapshot.pricing.model_profile,
      sessions: snapshot.sessions
        .map((session) => ({
          session_id: session.session_id,
          source_kind: session.source_kind,
          started_at: session.started_at,
        }))
        .sort((left, right) => left.session_id.localeCompare(right.session_id)),
    },
  );
}

function snapshotIdentity(snapshot: LiveSnapshotResponse): string {
  return JSON.stringify({
    observed_at: snapshot.observed_at,
    authorization: snapshotAuthorizationFingerprint(snapshot),
  });
}

/**
 * plan-9 §3.5 double-channel polling: fast (2s) pressure + live-snapshot,
 * slow (10s) per-session redundancy. Channels degrade independently — a
 * fast-channel failure makes the document unavailable; a slow-channel
 * failure only drops the redundant-action list.
 */
export function createBackendLiveDataSource(deps: BackendLiveDataSourceDeps) {
  const now = deps.now || (() => new Date().toISOString());
  let pressure: PressureResponse | null = null;
  let lastObservedPressure: PressureResponse | null = null;
  let snapshot: LiveSnapshotResponse | null = null;
  let currentSnapshotIdentity: string | null = null;
  let currentAuthorizationFingerprint: string | null = null;
  let snapshotFailureVersion = 0;
  let publishedTrustedView: PublishedTrustedView | null = null;
  let lastVerifiedDeliveryBySession: Record<string, PublicConstraintDelivery | undefined> = {};
  let fastInFlight = false;
  let slowInFlight = false;
  let cleanupRecords: CleanupRecordView[] = [];
  let constraintAssistEnabled = true;
  let fastTimer: NodeJS.Timeout | null = null;
  let slowTimer: NodeJS.Timeout | null = null;

  function revokeSnapshotTrust(): void {
    snapshot = null;
    currentSnapshotIdentity = null;
    currentAuthorizationFingerprint = null;
    snapshotFailureVersion += 1;
    publishedTrustedView = null;
  }

  async function tickFast(): Promise<void> {
    if (fastInFlight) return;
    fastInFlight = true;
    try {
      const [pressureResult, snapshotResult] = await Promise.allSettled([
        deps.fetchJson(`${deps.backendUrl}/api/metrics/pressure?include_redundant=false`, FAST_TIMEOUT_MS),
        deps.fetchJson(`${deps.backendUrl}/api/metrics/live-snapshot`, SNAPSHOT_TIMEOUT_MS),
      ]);
      pressure =
        pressureResult.status === "fulfilled" ? (pressureResult.value as PressureResponse) : null;
      if (pressure && isUsableObservedPressure(pressure)) {
        lastObservedPressure = pressure;
      } else if (
        pressure
        && lastObservedPressure
        && pressure.latest_session_id !== lastObservedPressure.latest_session_id
      ) {
        lastObservedPressure = null;
      }
      if (
        snapshotResult.status === "fulfilled" &&
        isLiveSnapshotResponse(snapshotResult.value)
      ) {
        const nextSnapshot = snapshotResult.value;
        const nextIdentity = snapshotIdentity(nextSnapshot);
        const nextAuthorization = snapshotAuthorizationFingerprint(nextSnapshot);
        if (
          publishedTrustedView &&
          currentAuthorizationFingerprint === nextAuthorization
        ) {
          publishedTrustedView = {
            ...publishedTrustedView,
            snapshotIdentity: nextIdentity,
          };
        } else if (nextAuthorization !== currentAuthorizationFingerprint) {
          publishedTrustedView = null;
        }
        snapshot = nextSnapshot;
        currentSnapshotIdentity = nextIdentity;
        currentAuthorizationFingerprint = nextAuthorization;
      } else {
        revokeSnapshotTrust();
      }
    } catch {
      pressure = null;
      revokeSnapshotTrust();
    } finally {
      fastInFlight = false;
    }
  }

  async function tickSlow(): Promise<void> {
    if (slowInFlight) return;
    slowInFlight = true;
    try {
      const slowSnapshot = snapshot;
      const slowAuthorization = slowSnapshot
        ? snapshotAuthorizationFingerprint(slowSnapshot)
        : null;
      const slowFailureVersion = snapshotFailureVersion;
      const sessionIds = slowSnapshot
        ? slowSnapshot.sessions.map((session) => session.session_id)
        : [];
      const next: Record<string, RedundancyState | null | undefined> = {};
      // 串行拉取：并发轮询会挤占后端线程池/GIL，饿死 /health 触发 watchdog 错杀。
      for (const sessionId of sessionIds) {
        try {
          const response = await deps.fetchJson(
            `${deps.backendUrl}/api/sessions/${encodeURIComponent(sessionId)}/redundancy`,
            SLOW_TIMEOUT_MS,
          );
          next[sessionId] = isRedundancyState(response) ? response : undefined;
        } catch {
          // Slow-channel failure: keep live data, just no findings for it.
          next[sessionId] = undefined;
        }
      }
      const nextCleanupRecords: CleanupRecordView[] = [];
      for (const session of slowSnapshot ? slowSnapshot.sessions : []) {
        if (session.source_kind !== "hermes_diagnostics") continue;
        try {
          const raw = await deps.fetchJson(
            `${deps.backendUrl}/api/interventions/cleanup-records`
              + `?session_id=${encodeURIComponent(session.session_id)}`,
            SLOW_TIMEOUT_MS,
          );
          if (!isRawCleanupRecordArray(raw)) continue;
          for (const record of raw) {
            nextCleanupRecords.push({
              session_key: session.session_id,
              session_display_title: session.display_title,
              title: readableTargetName(record.target),
              category_label:
                (record.category && CATEGORY_LABELS[record.category]) || "重复动作",
              confirmed_at:
                typeof record.confirmed_at === "string" ? record.confirmed_at : null,
              blocked_count: record.blocked_count,
            });
          }
        } catch {
          // 慢通道取不到就这一轮没有记录，不影响实时数据。
        }
      }
      nextCleanupRecords.sort((left, right) =>
        (right.confirmed_at || "").localeCompare(left.confirmed_at || ""),
      );
      cleanupRecords = nextCleanupRecords;

      try {
        const runtime = await deps.fetchJson(
          `${deps.backendUrl}/api/settings/runtime`,
          SLOW_TIMEOUT_MS,
        );
        if (runtime && typeof runtime === "object") {
          const mode = (runtime as { hermes_context_mode?: unknown }).hermes_context_mode;
          if (typeof mode === "string") constraintAssistEnabled = mode !== "off";
        }
      } catch {
        // 取不到就沿用上一次已知的开关位置，不要凭空翻转它。
      }
      let nextDeliveries: Record<string, PublicConstraintDelivery | undefined> = {};
      let deliveryVerificationSucceeded = false;
      if (
        slowSnapshot &&
        deps.refreshConstraintDeliveries &&
        deps.getConstraintDeliveryBySession
      ) {
        try {
          await deps.refreshConstraintDeliveries(slowSnapshot.sessions);
          for (const session of slowSnapshot.sessions) {
            const delivery = sanitizeConstraintDelivery(
              deps.getConstraintDeliveryBySession(session.session_id),
            );
            if (delivery && delivery.delivery_state !== "removed") {
              nextDeliveries[session.session_id] = delivery;
            }
          }
          deliveryVerificationSucceeded = true;
        } catch {
          const currentSessionIds = new Set(sessionIds);
          nextDeliveries = Object.fromEntries(
            Object.entries(lastVerifiedDeliveryBySession)
              .filter(
                ([sessionId, delivery]) =>
                  currentSessionIds.has(sessionId) && delivery !== undefined,
              )
              .map(([sessionId, delivery]) => [
                sessionId,
                markConstraintDeliveryUnverified(delivery!),
              ]),
          );
        }
      }
      if (
        slowSnapshot &&
        snapshot &&
        currentSnapshotIdentity &&
        snapshotFailureVersion === slowFailureVersion &&
        snapshotAuthorizationFingerprint(snapshot) === slowAuthorization
      ) {
        if (deliveryVerificationSucceeded) {
          lastVerifiedDeliveryBySession = cloneDeliveryMap(nextDeliveries);
        }
        publishedTrustedView = {
          snapshotIdentity: currentSnapshotIdentity,
          redundancyBySession: next,
          constraintDeliveryBySession: cloneDeliveryMap(nextDeliveries),
          constraintIndex: buildTrustedConstraintIndex(snapshot.sessions, next),
        };
      }
    } catch {
      publishedTrustedView = null;
    } finally {
      slowInFlight = false;
    }
  }

  function getDocument(): Record<string, unknown> {
    const trustedView =
      publishedTrustedView &&
      currentSnapshotIdentity === publishedTrustedView.snapshotIdentity
        ? publishedTrustedView
        : null;
    return buildLiveConsumptionDocument({
      now: now(),
      pressure,
      lastObservedPressure,
      snapshot,
      redundancyBySession: trustedView ? trustedView.redundancyBySession : {},
      constraintDeliveryBySession: trustedView
        ? cloneDeliveryMap(trustedView.constraintDeliveryBySession)
        : {},
      injectionRecords: deps.readInjectionRecords(),
      settings: deps.getSettings(),
      trustedConstraintIndex: trustedView ? trustedView.constraintIndex : null,
      executionFlow: deps.getExecutionFlow ? deps.getExecutionFlow() : null,
      flavor: deps.getFlavor ? deps.getFlavor() : "full",
      cleanupRecords,
      constraintAssistEnabled,
    });
  }

  function resolveConstraintKeys(keys: string[]): ResolvedConstraintGroup[] {
    const trustedConstraintIndex =
      publishedTrustedView &&
      currentSnapshotIdentity === publishedTrustedView.snapshotIdentity
        ? publishedTrustedView.constraintIndex
        : null;
    if (!trustedConstraintIndex) {
      throw new Error("Constraint key index is stale or unavailable");
    }
    const entries: TrustedConstraintEntry[] = [];
    for (const key of Array.from(new Set(keys))) {
      const candidates = trustedConstraintIndex.constraints.get(key);
      if (!candidates || candidates.length === 0) {
        throw new Error(`Constraint key is stale or unknown: ${key}`);
      }
      if (candidates.length !== 1) {
        throw new Error(`Constraint key is ambiguous: ${key}`);
      }
      entries.push(candidates[0]);
    }

    const groups = new Map<string, { findingIds: Set<string>; constraintKeys: Set<string> }>();
    for (const entry of entries) {
      const group = groups.get(entry.sessionId) || {
        findingIds: new Set<string>(),
        constraintKeys: new Set<string>(),
      };
      entry.findingIds.forEach((findingId) => group.findingIds.add(findingId));
      group.constraintKeys.add(entry.constraintKey);
      groups.set(entry.sessionId, group);
    }
    return Array.from(groups.entries())
      .sort(([left], [right]) => left.localeCompare(right))
      .map(([sessionId, group]) => ({
        session_id: sessionId,
        finding_ids: Array.from(group.findingIds).sort(),
        constraint_keys: Array.from(group.constraintKeys).sort(),
      }));
  }

  function start(): void {
    if (fastTimer || slowTimer) return;
    void tickFast().then(() => tickSlow()).catch(() => revokeSnapshotTrust());
    fastTimer = setInterval(() => {
      void tickFast().catch(() => revokeSnapshotTrust());
    }, deps.fastIntervalMs || DEFAULT_FAST_INTERVAL_MS);
    slowTimer = setInterval(() => {
      void tickSlow().catch(() => {
        publishedTrustedView = null;
      });
    }, deps.slowIntervalMs || DEFAULT_SLOW_INTERVAL_MS);
  }

  function stop(): void {
    if (fastTimer) {
      clearInterval(fastTimer);
      fastTimer = null;
    }
    if (slowTimer) {
      clearInterval(slowTimer);
      slowTimer = null;
    }
  }

  return { getDocument, resolveConstraintKeys, tickFast, tickSlow, start, stop };
}

export function buildLiveConsumptionDocument(state: LiveSourceState): Record<string, unknown> {
  const now = state.now;
  const pressure = state.pressure;
  const snapshot = state.snapshot;
  const available = pressure !== null && snapshot !== null;
  const sessions = available ? snapshot!.sessions : [];
  const detailSessions = selectLatestDetailSessions(sessions, pressure);

  let liveState: LiveState;
  if (!available) {
    liveState = "unavailable";
  } else if (sessions.length === 0) {
    liveState = "empty";
  } else if (pressure!.current_token_state === "observed") {
    liveState = "active";
  } else {
    liveState = "recent";
  }

  const orbVariant = state.settings.orbVariant === "energy" ? "energy" : "rate";
  const level = savingLevel(state.settings.interventionLevel);
  const interventionLevel = /^L[1-5]$/.test(state.settings.interventionLevel || "")
    ? state.settings.interventionLevel
    : null;
  const windowSeconds =
    pressure && typeof pressure.current_window_seconds === "number" && pressure.current_window_seconds > 0
      ? pressure.current_window_seconds
      : 10;

  const sessionUsages = detailSessions.map((session) => toV2Usage(session.token_usage));
  const liveUsage =
    liveState === "active"
      ? toV2CurrentUsage(pressure!)
      : liveState === "recent"
        ? (() => {
            const recentPressure = recentPressureFor(state);
            return recentPressure ? toV2CurrentUsage(recentPressure) : null;
          })()
        : null;

  const runningSessions = detailSessions.map((session, index) => {
    const redundancy = state.redundancyBySession[session.session_id] || {};
    const findings = redundancy.findings || [];
    const constraintDelivery =
      state.constraintDeliveryBySession?.[session.session_id];
    // 每个可选择 action 必须携带服务端导出的 revision；没有它的 finding
    // 一律不可选择（预览控件置灰），绝不本地拼造 revision（Phase 11 §1.1）。
    const policyRevision = legacyPolicyRevision(redundancy);
    const actions = findings.map((finding) => ({
      item_key: finding.finding_id,
      session_key: session.session_id,
      session_source_kind: session.source_kind,
      session_display_title: session.display_title,
      title: finding.display_label,
      category_label: CATEGORY_LABELS[finding.category] || finding.category,
      occurred_at:
        (finding.current_execution && finding.current_execution.observed_at) || now,
      tokens: Math.max(0, Math.trunc((finding.token_usage && finding.token_usage.total) || 0)),
      // 冗余项 token 无输入/输出构成信息，无法按官方单价计价——诚实置 null。
      cost_cny: null,
      policy_revision: policyRevision,
      selectable:
        policyRevision !== null &&
        (Boolean(finding.current_execution && finding.current_execution.can_kill_now) ||
          (session.source_kind === "hermes_diagnostics" &&
            Boolean(finding.can_constrain_future))),
      selected: false,
    }));
    return {
      session_key: session.session_id,
      display_title: session.display_title,
      source_label: SOURCE_LABELS[session.source_kind] || session.source_kind,
      status: "running",
      started_at: session.started_at || now,
      observed_at: (session.system_resources && session.system_resources.observed_at) || now,
      ended_at: null,
      token_usage: sessionUsages[index],
      system_resources: sanitizeResources(session.system_resources, now),
      redundant_actions: actions,
      ...(constraintDelivery
        ? {
            constraint_delivery: cloneDelivery(constraintDelivery),
          }
        : {}),
    };
  });
  const publicConstraintIndex =
    state.trustedConstraintIndex === undefined
      ? buildTrustedConstraintIndex(detailSessions, state.redundancyBySession)
      : state.trustedConstraintIndex === null
        ? null
        : restrictTrustedConstraintIndex(state.trustedConstraintIndex, detailSessions);
  const futureSuggestions = Array.from(publicConstraintIndex?.constraints.entries() || [])
    .filter(([, candidates]) => candidates.length === 1)
    .sort(([left], [right]) => left.localeCompare(right))
    .map(([, [suggestion]]) => ({
      constraint_key: suggestion.constraintKey,
      title: "未来约束建议",
      description: suggestion.promptHint.slice(0, 240),
      triggered_by_item_keys: suggestion.itemKeys,
      category_labels: suggestion.categoryLabels,
      selected: false,
      available: true,
    }));

  // I5：live 列表 = 各会话列表 concat，一致性由构造保证。
  // The live cleanup surface is executable-only; details retains every finding as evidence.
  const liveActions = runningSessions
    .flatMap((session) => session.redundant_actions)
    .filter((action) => action.selectable === true);

  const observedRates = available && liveState === "active";
  const orb = {
    variant: orbVariant,
    status:
      liveState === "active"
        ? "active"
        : liveState === "recent"
          ? "recent"
          : liveState === "empty"
            ? "idle"
            : "unavailable",
    total_tokens: liveUsage ? liveUsage.total.tokens : null,
    input_tokens_per_second: observedRates
      ? (pressure!.current_input_tokens || 0) / windowSeconds
      : null,
    output_tokens_per_second: observedRates
      ? (pressure!.current_output_tokens || 0) / windowSeconds
      : null,
    rate_window_seconds: observedRates ? windowSeconds : null,
  };

  let costUnavailableReason: string | null = null;
  if (!available) {
    costUnavailableReason = "暂时无法获取实时数据";
  } else if (liveState === "empty") {
    costUnavailableReason = "当前没有可计费的 Token 数据";
  } else if (liveUsage && liveUsage.total.cost_cny === null) {
    costUnavailableReason = "当前 Token 费用暂无法按官方价计算";
  }

  const pricingBase = available ? snapshot!.pricing : FALLBACK_PRICING;
  const pricing = {
    provider: pricingBase.provider,
    model_profile: pricingBase.model_profile,
    currency: "CNY",
    pricing_version: pricingBase.pricing_version,
    source_url: pricingBase.source_url,
    cost_unavailable_reason: costUnavailableReason,
  };
  const rawCumulativeCleanup = available ? snapshot!.cumulative_cleanup : null;
  const estimatedSavedCny = rawCumulativeCleanup?.estimated_saved_cny;
  const cumulativeCleanup =
    rawCumulativeCleanup &&
    Number.isInteger(rawCumulativeCleanup.confirmed_reduced_tokens) &&
    rawCumulativeCleanup.confirmed_reduced_tokens >= 0 &&
    Number.isInteger(rawCumulativeCleanup.confirmed_cleanup_count) &&
    rawCumulativeCleanup.confirmed_cleanup_count >= 0 &&
    (estimatedSavedCny === undefined ||
      estimatedSavedCny === null ||
      (typeof estimatedSavedCny === "number" &&
        Number.isFinite(estimatedSavedCny) &&
        estimatedSavedCny >= 0))
      ? {
          confirmed_reduced_tokens: rawCumulativeCleanup.confirmed_reduced_tokens,
          confirmed_cleanup_count: rawCumulativeCleanup.confirmed_cleanup_count,
          estimated_saved_cny: estimatedSavedCny ?? null,
        }
      : null;

  return {
    schema_version: 2,
    scenario: liveState,
    source: "backend",
    observed_at: now,
    collection_metadata: { window_seconds: windowSeconds },
    orb,
    navigation: NAVIGATION,
    live: {
      state: liveState,
      // 仅在后端提供完整且校验通过的累计上下文时展示，否则整卡为 null。
      cumulative_cleanup: cumulativeCleanup,
      token_usage: liveUsage,
      system_resources:
        liveState === "active" || liveState === "recent"
          ? sanitizeResources(snapshot!.global_resources, now)
          : null,
      redundant_actions: liveActions,
      selection: {
        selected_count: 0,
        selected_tokens: 0,
        selected_cost_cny: 0,
        cost_complete: true,
      },
    },
    details: { running_sessions: runningSessions },
    execution_flow: state.executionFlow || IDLE_EXECUTION_FLOW,
    future_constraints: {
      current_mode: "手动确认",
      saving_level: level,
      save_state: "idle",
      suggestions: futureSuggestions,
    },
    settings: {
      saving_level: level,
      ...(interventionLevel ? { intervention_level: interventionLevel } : {}),
      rules: [],
      mode: "手动确认",
      orb_variant: orbVariant,
      injection_records: sanitizeInjectionRecords(state.injectionRecords),
    },
    flavor: state.flavor || "full",
    constraint_assist_enabled: state.constraintAssistEnabled !== false,
    cleanup_records: state.cleanupRecords || [],
    pricing,
  };
}
