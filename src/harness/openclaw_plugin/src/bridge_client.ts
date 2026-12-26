// Phase 8A correlation transport for the OpenClaw typed plugin.
//
// The client sends exactly one authenticated identity pair to the bridge —
// the host-provided `sessionId` and `toolCallId` — and answers with either a
// `pending`/`bound` reply or a `TransientFailure` the hook degrades on. The
// correlation request never transports tool params, prompts, trace ids, run
// ids, session keys or agent ids. Tool name/params/results travel only on
// the versioned `openclaw-tool-events-v1` request of an already registered
// call, and the gate asks only by call id (`openclaw-tool-check-v1`). The
// client keeps no queue, timer or module-global state, honours the host's
// abort signal, and never retries on its own.

import { createHash } from "node:crypto";

export class OpenClawPluginContractError extends Error {
  readonly code: string;
  /** The bridge's decoded error body on a 401/422 rejection, when readable. */
  readonly bridgeBody?: unknown;

  constructor(code: string, detail = "", bridgeBody?: unknown) {
    super(detail ? `${code}: ${detail}` : code);
    this.name = "OpenClawPluginContractError";
    this.code = code;
    if (bridgeBody !== undefined) this.bridgeBody = bridgeBody;
  }
}

export interface OpenClawPluginConfig {
  readonly bridgeUrl: string;
  readonly token: string;
  readonly timeoutMs: number;
  readonly hostVersion: string;
}

export interface CorrelationReply {
  readonly state: "pending" | "bound";
  readonly sessionId: string;
  readonly toolCallId: string;
}

export interface TransientFailure {
  readonly transient: true;
  readonly code: string;
}

export interface GateReply {
  readonly decision: "allow" | "block";
  readonly message: string | null;
}

export interface ToolEventPayload {
  readonly toolCallId: string;
  readonly phase: "before" | "after";
  readonly toolName: string;
  readonly params: Record<string, unknown>;
  readonly hostSequence: number;
  readonly workspaceDir?: string | null;
  readonly toolKind?: string | null;
  readonly toolInputKind?: string | null;
  readonly status?: string | null;
  readonly exitCode?: number | null;
  readonly durationMs?: number | null;
  readonly output?: string | null;
  readonly error?: string | null;
}

export interface ToolEventReply {
  readonly state: "pending" | "bound";
  readonly recorded: boolean;
}

/** A tool event the backend refused with a designed-for, expected 422 —
 * the event is dropped without disturbing the host's tool result. */
export interface ToolEventDropped {
  readonly dropped: true;
  readonly code: string;
}

export function isToolEventDropped(value: unknown): value is ToolEventDropped {
  return (
    typeof value === "object" &&
    value !== null &&
    (value as ToolEventDropped).dropped === true &&
    typeof (value as ToolEventDropped).code === "string"
  );
}

export type ToolCheckDecision = "allow" | "deny" | "ask" | "annotate" | "unsupported";

export interface ToolCheckReply {
  readonly decision: ToolCheckDecision;
  readonly interventionStatus: string;
  readonly hostReply: Record<string, unknown> | null;
  readonly contextText: string | null;
  readonly reasonCode: string | null;
}

export interface UserTurnReply {
  /** Whether the session observes; the boundary itself carries no content. */
  readonly observed: boolean;
}

export interface ContextReply {
  readonly status: "not_ready" | "empty" | "prompt" | "error";
  readonly analysisRevision: number;
  readonly promptText: string | null;
  readonly promptSha256: string | null;
  readonly errorCode: string | null;
}

const GATE_PATH = "/api/openclaw-bridge/sessions";
const HEALTH_PATH = "/api/openclaw-bridge/health";
const GATE_HEALTH_TRANSIENT_CODE = "OPENCLAW_BRIDGE_UNAVAILABLE";
const HEX64 = /^[0-9a-f]{64}$/;

const MIN_NODE_VERSION = [24, 16, 0] as const;
const MIN_HOST_VERSION = [2026, 9, 2] as const;
const EXCLUSIVE_MAX_HOST_VERSION = [2027, 0, 0] as const;
const DEFAULT_TIMEOUT_MS = 5000;
const ALLOWED_CONFIG_KEYS = ["bridgeUrl", "token", "timeoutMs", "hostVersion"];
const CORRELATION_PATH = "/api/openclaw-bridge/correlations";
const SCHEMA_VERSION = "openclaw-bridge-v1";
const TRANSIENT_CODE = "OPENCLAW_CORRELATION_BACKEND_UNAVAILABLE";
const TRANSIENT_STATUSES = new Set([502, 503, 504]);
const TOOL_EVENTS_SCHEMA = "openclaw-tool-events-v1";
const TOOL_CHECK_SCHEMA = "openclaw-tool-check-v1";
const USER_TURN_SCHEMA = "openclaw-user-turn-v1";
const INTERVENTION_STATUSES = new Set(["none", "disabled", "not_ready", "stale", "active"]);
// Designed-for, expected refusals of an after event: the backend has no
// open correlation for the call (its registration degraded earlier) or the
// correlation is already terminal.  Both drop the event; nothing else on
// this route does.
const DROPPABLE_EVENT_CODES = new Set([
  "OPENCLAW_TOOL_EVENT_CORRELATION_REQUIRED",
  "OPENCLAW_TOOL_EVENT_CORRELATION_TERMINAL",
]);

function droppedEventCode(bridgeBody: unknown): string | null {
  if (typeof bridgeBody !== "object" || bridgeBody === null) return null;
  const detail = (bridgeBody as Record<string, unknown>).detail;
  if (typeof detail !== "object" || detail === null) return null;
  const code = (detail as Record<string, unknown>).code;
  return typeof code === "string" && DROPPABLE_EVENT_CODES.has(code) ? code : null;
}

// Phase 11 §1.4: only strict three-segment integer versions are parseable —
// no empty segments, no leading zeros, no NaN, no trailing characters, no
// fourth segment, no prefix.  Each converted segment must be a safe integer.
const VERSION_PATTERN = /^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$/;

function parseVersion(version: string, invalidCode: string): number[] {
  const match = VERSION_PATTERN.exec(version);
  if (match === null) {
    throw contractError(
      invalidCode,
      `version must be strict x.y.z integers without leading zeros: ${version}`,
    );
  }
  const parts = [Number(match[1]), Number(match[2]), Number(match[3])];
  for (const part of parts) {
    if (!Number.isSafeInteger(part)) {
      throw contractError(
        invalidCode,
        `version segment is not a safe integer: ${version}`,
      );
    }
  }
  return parts;
}

function compareVersions(left: number[], right: number[]): number {
  for (let index = 0; index < right.length; index += 1) {
    const a = left[index] ?? 0;
    const b = right[index] ?? 0;
    if (a !== b) return a < b ? -1 : 1;
  }
  return 0;
}

function contractError(code: string, detail = ""): OpenClawPluginContractError {
  return new OpenClawPluginContractError(code, detail);
}

function isNonblankString(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

export function readPluginConfig(raw: unknown): OpenClawPluginConfig {
  // Runtime compatibility is validated at the earliest entry point: the Node
  // version before anything else, the host version before any config field
  // is trusted.  A malformed version is INVALID, a well-formed one outside
  // the supported range stays UNSUPPORTED.
  const nodeVersion = parseVersion(
    process.versions.node,
    "OPENCLAW_PLUGIN_NODE_VERSION_INVALID",
  );
  if (compareVersions(nodeVersion, [...MIN_NODE_VERSION]) < 0) {
    throw contractError(
      "OPENCLAW_PLUGIN_NODE_UNSUPPORTED",
      `Node ${process.versions.node} is below the required >=24.16.0`,
    );
  }
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) {
    throw contractError(
      "OPENCLAW_PLUGIN_CONFIG_INVALID",
      "plugin config must be an object",
    );
  }
  const record = raw as Record<string, unknown>;
  for (const key of Object.keys(record)) {
    if (!ALLOWED_CONFIG_KEYS.includes(key)) {
      throw contractError(
        "OPENCLAW_PLUGIN_CONFIG_INVALID",
        `unknown config field ${key}`,
      );
    }
  }

  const bridgeUrl = record.bridgeUrl;
  if (!isNonblankString(bridgeUrl)) {
    throw contractError("OPENCLAW_PLUGIN_CONFIG_INVALID", "bridgeUrl is required");
  }
  let parsedUrl: URL;
  try {
    parsedUrl = new URL(bridgeUrl);
  } catch {
    throw contractError("OPENCLAW_PLUGIN_CONFIG_INVALID", "bridgeUrl must be a URL");
  }
  if (parsedUrl.protocol !== "http:" && parsedUrl.protocol !== "https:") {
    throw contractError(
      "OPENCLAW_PLUGIN_CONFIG_INVALID",
      "bridgeUrl must be http(s)",
    );
  }

  const token = record.token;
  if (!isNonblankString(token)) {
    throw contractError("OPENCLAW_PLUGIN_CONFIG_INVALID", "token is required");
  }

  const rawTimeout = record.timeoutMs;
  let timeoutMs = DEFAULT_TIMEOUT_MS;
  if (rawTimeout !== undefined) {
    if (
      typeof rawTimeout !== "number" ||
      !Number.isFinite(rawTimeout) ||
      !Number.isInteger(rawTimeout) ||
      rawTimeout <= 0
    ) {
      throw contractError(
        "OPENCLAW_PLUGIN_CONFIG_INVALID",
        "timeoutMs must be a positive integer",
      );
    }
    timeoutMs = rawTimeout;
  }

  const hostVersion = record.hostVersion;
  if (!isNonblankString(hostVersion)) {
    throw contractError("OPENCLAW_PLUGIN_CONFIG_INVALID", "hostVersion is required");
  }
  const host = parseVersion(hostVersion, "OPENCLAW_PLUGIN_HOST_VERSION_INVALID");
  if (
    compareVersions(host, [...MIN_HOST_VERSION]) < 0 ||
    compareVersions(host, [...EXCLUSIVE_MAX_HOST_VERSION]) >= 0
  ) {
    throw contractError(
      "OPENCLAW_PLUGIN_HOST_UNSUPPORTED",
      `OpenClaw ${hostVersion} is outside the supported >=2026.9.2 <2027 range`,
    );
  }

  return Object.freeze({
    bridgeUrl,
    token,
    timeoutMs,
    hostVersion,
  });
}

export class OpenClawBridgeClient {
  readonly #config: OpenClawPluginConfig;
  readonly #fetch: typeof fetch;
  readonly #instanceId: string;
  #failedCount = 0;

  constructor(
    config: OpenClawPluginConfig,
    dependencies?: { fetch?: typeof fetch },
  ) {
    this.#config = config;
    this.#fetch = dependencies?.fetch ?? fetch.bind(globalThis);
    this.#instanceId =
      typeof crypto !== "undefined" && "randomUUID" in crypto
        ? crypto.randomUUID()
        : `client-${Date.now()}-${Math.random().toString(16).slice(2)}`;
  }

  /** Locally armed transient failures not yet reported to the bridge. */
  get pendingFailedRequestCount(): number {
    return this.#failedCount;
  }

  async registerCorrelation(
    sessionId: string,
    toolCallId: string,
  ): Promise<CorrelationReply | TransientFailure> {
    if (!isNonblankString(sessionId) || !isNonblankString(toolCallId)) {
      throw contractError(
        "OPENCLAW_PLUGIN_IDENTITY_UNAVAILABLE",
        "sessionId and toolCallId must be nonblank strings",
      );
    }
    const controller = new AbortController();
    const timer = setTimeout(
      () => controller.abort(new DOMException("timeout", "AbortError")),
      this.#config.timeoutMs,
    );
    let response: Response;
    try {
      response = await this.#fetch(
        `${this.#config.bridgeUrl}${CORRELATION_PATH}`,
        {
          method: "POST",
          headers: {
            authorization: `Bearer ${this.#config.token}`,
            "content-type": "application/json",
          },
          body: JSON.stringify({
            schema_version: SCHEMA_VERSION,
            session_id: sessionId,
            tool_call_id: toolCallId,
          }),
          signal: controller.signal,
        },
      );
    } catch (error) {
      if (
        error instanceof TypeError ||
        (error instanceof DOMException && error.name === "AbortError")
      ) {
        // Phase 11 §1.4: a correlation transport transient arms the pending
        // failure counter exactly like a gate/context transient, while the
        // caller still sees the correlation-coded transient result.
        return this.#armFailure(TRANSIENT_CODE);
      }
      throw error;
    } finally {
      clearTimeout(timer);
    }

    if (TRANSIENT_STATUSES.has(response.status)) {
      return this.#armFailure(TRANSIENT_CODE);
    }
    if (response.status === 401 || response.status === 422) {
      throw contractError(
        "OPENCLAW_PLUGIN_BRIDGE_REJECTED",
        `bridge answered ${response.status}`,
      );
    }
    if (response.status !== 200) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        `unexpected bridge status ${response.status}`,
      );
    }

    let body: unknown;
    try {
      body = await response.json();
    } catch (error) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        `bridge body is not JSON: ${(error as Error).message}`,
      );
    }
    return this.#parseCorrelationReply(body, sessionId, toolCallId);
  }

  #parseCorrelationReply(
    body: unknown,
    sessionId: string,
    toolCallId: string,
  ): CorrelationReply {
    if (typeof body !== "object" || body === null || Array.isArray(body)) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        "bridge reply must be an object",
      );
    }
    const record = body as Record<string, unknown>;
    for (const key of Object.keys(record)) {
      if (
        key !== "schema_version" &&
        key !== "session_id" &&
        key !== "tool_call_id" &&
        key !== "state"
      ) {
        throw contractError(
          "OPENCLAW_PLUGIN_RESPONSE_INVALID",
          `bridge reply carries unexpected field ${key}`,
        );
      }
    }
    if (record.schema_version !== SCHEMA_VERSION) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        "bridge reply schema_version mismatch",
      );
    }
    if (record.state !== "pending" && record.state !== "bound") {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        `unknown correlation state ${String(record.state)}`,
      );
    }
    if (record.session_id !== sessionId || record.tool_call_id !== toolCallId) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        "bridge reply ids do not echo the registration",
      );
    }
    return Object.freeze({
      state: record.state,
      sessionId,
      toolCallId,
    });
  }

  // ── phase 8: gate / context / health (same transport, one instance) ──

  #armFailure(code: string = GATE_HEALTH_TRANSIENT_CODE): TransientFailure {
    this.#failedCount += 1;
    return transientFailureWith(code);
  }

  async #send(
    method: "GET" | "POST",
    path: string,
    body?: unknown,
    armFailureOnTransient = true,
    hostSignal?: AbortSignal,
  ): Promise<unknown | TransientFailure> {
    const controller = new AbortController();
    const timer = setTimeout(
      () => controller.abort(new DOMException("timeout", "AbortError")),
      this.#config.timeoutMs,
    );
    // The host's own cancellation ends the request too; it is reported as
    // the same transient, never as a decision.
    const signal = hostSignal === undefined
      ? controller.signal
      : AbortSignal.any([controller.signal, hostSignal]);
    let response: Response;
    try {
      response = await this.#fetch(`${this.#config.bridgeUrl}${path}`, {
        method,
        headers: body === undefined
          ? { authorization: `Bearer ${this.#config.token}` }
          : {
              authorization: `Bearer ${this.#config.token}`,
              "content-type": "application/json",
            },
        ...(body === undefined ? {} : { body: JSON.stringify(body) }),
        signal,
      });
    } catch (error) {
      if (
        error instanceof TypeError ||
        (error instanceof DOMException && error.name === "AbortError")
      ) {
        return armFailureOnTransient
          ? this.#armFailure()
          : transientFailureWith(GATE_HEALTH_TRANSIENT_CODE);
      }
      throw error;
    } finally {
      clearTimeout(timer);
    }
    if (TRANSIENT_STATUSES.has(response.status)) {
      return armFailureOnTransient
        ? this.#armFailure()
        : transientFailureWith(GATE_HEALTH_TRANSIENT_CODE);
    }
    if (response.status === 401 || response.status === 422) {
      let bridgeBody: unknown;
      try {
        bridgeBody = await response.json();
      } catch {
        // An unreadable body keeps the plain rejection; nothing to attach.
      }
      throw new OpenClawPluginContractError(
        "OPENCLAW_PLUGIN_BRIDGE_REJECTED",
        `bridge answered ${response.status}`,
        bridgeBody,
      );
    }
    if (response.status !== 200) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        `unexpected bridge status ${response.status}`,
      );
    }
    try {
      return await response.json();
    } catch (error) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        `bridge body is not JSON: ${(error as Error).message}`,
      );
    }
  }

  async getToolGate(
    sessionId: string,
    actionIdentity: string,
  ): Promise<GateReply | TransientFailure> {
    requireNonblank("sessionId", sessionId);
    requireNonblank("actionIdentity", actionIdentity);
    const path =
      `${GATE_PATH}/${encodeURIComponent(sessionId)}/tool-gate` +
      `?action_identity=${encodeURIComponent(actionIdentity)}`;
    const wire = await this.#send("GET", path);
    if (isTransient(wire)) {
      return wire;
    }
    if (typeof wire !== "object" || wire === null || Array.isArray(wire)) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        "gate reply must be an object",
      );
    }
    const record = wire as Record<string, unknown>;
    strictKeys(
      record,
      ["schema_version", "session_id", "decision", "message"],
      "gate reply",
    );
    if (record.schema_version !== SCHEMA_VERSION) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        "gate reply schema_version mismatch",
      );
    }
    if (record.session_id !== sessionId) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        "gate reply does not echo the session id",
      );
    }
    const decision = record.decision;
    if (decision !== "allow" && decision !== "block") {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        `unknown gate decision ${String(decision)}`,
      );
    }
    const message = record.message;
    if (decision === "block") {
      if (!isNonblankString(message)) {
        throw contractError(
          "OPENCLAW_PLUGIN_RESPONSE_INVALID",
          "a block gate reply needs a nonblank message",
        );
      }
      return Object.freeze({ decision, message });
    }
    if (message !== null && message !== undefined) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        "an allow gate reply must not carry a message",
      );
    }
    return Object.freeze({ decision, message: null });
  }

  async postToolEvent(
    sessionId: string,
    event: ToolEventPayload,
    options: { signal?: AbortSignal } = {},
  ): Promise<ToolEventReply | ToolEventDropped | TransientFailure> {
    requireNonblank("sessionId", sessionId);
    requireNonblank("toolCallId", event.toolCallId);
    if (event.phase !== "before" && event.phase !== "after") {
      throw contractError("OPENCLAW_PLUGIN_EVENT_INVALID", `unknown phase ${String(event.phase)}`);
    }
    const body: Record<string, unknown> = {
      schema_version: TOOL_EVENTS_SCHEMA,
      tool_call_id: event.toolCallId,
      phase: event.phase,
      tool_name: event.toolName,
      params: event.params,
      host_sequence: event.hostSequence,
    };
    const optional: Array<[string, unknown]> = [
      ["workspace_dir", event.workspaceDir],
      ["tool_kind", event.toolKind],
      ["tool_input_kind", event.toolInputKind],
      ["status", event.status],
      ["exit_code", event.exitCode],
      ["duration_ms", event.durationMs],
      ["output", event.output],
      ["error", event.error],
    ];
    for (const [key, value] of optional) {
      if (value !== undefined && value !== null) body[key] = value;
    }
    let wire: unknown | TransientFailure;
    try {
      wire = await this.#send(
        "POST",
        `${GATE_PATH}/${encodeURIComponent(sessionId)}/tool-events`,
        body,
        true,
        options.signal,
      );
    } catch (error) {
      if (error instanceof OpenClawPluginContractError &&
          error.code === "OPENCLAW_PLUGIN_BRIDGE_REJECTED") {
        const code = droppedEventCode(error.bridgeBody);
        if (code !== null) return Object.freeze({ dropped: true, code });
      }
      throw error;
    }
    if (isTransient(wire)) return wire;
    const record = replyObject(wire, "tool-event reply");
    strictKeys(
      record,
      ["schema_version", "session_id", "tool_call_id", "phase", "state", "recorded"],
      "tool-event reply",
    );
    if (
      record.schema_version !== TOOL_EVENTS_SCHEMA ||
      record.session_id !== sessionId ||
      record.tool_call_id !== event.toolCallId ||
      record.phase !== event.phase
    ) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        "tool-event reply does not echo the event",
      );
    }
    if ((record.state !== "pending" && record.state !== "bound") ||
        typeof record.recorded !== "boolean") {
      throw contractError("OPENCLAW_PLUGIN_RESPONSE_INVALID", "tool-event reply is malformed");
    }
    return Object.freeze({ state: record.state, recorded: record.recorded });
  }

  async postToolCheck(
    sessionId: string,
    toolCallId: string,
    options: { signal?: AbortSignal } = {},
  ): Promise<ToolCheckReply | TransientFailure> {
    requireNonblank("sessionId", sessionId);
    requireNonblank("toolCallId", toolCallId);
    const wire = await this.#send(
      "POST",
      `${GATE_PATH}/${encodeURIComponent(sessionId)}/tool-check`,
      { schema_version: TOOL_CHECK_SCHEMA, tool_call_id: toolCallId },
      true,
      options.signal,
    );
    if (isTransient(wire)) return wire;
    const record = replyObject(wire, "tool-check reply");
    strictKeys(
      record,
      [
        "schema_version", "session_id", "tool_call_id", "decision", "intervention_status",
        "host_reply", "context_text", "reason_code",
      ],
      "tool-check reply",
    );
    if (
      record.schema_version !== TOOL_CHECK_SCHEMA ||
      record.session_id !== sessionId ||
      record.tool_call_id !== toolCallId
    ) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        "tool-check reply does not echo the call",
      );
    }
    const decision = record.decision;
    const status = record.intervention_status;
    if (typeof status !== "string" || !INTERVENTION_STATUSES.has(status)) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        `unknown intervention status ${String(status)}`,
      );
    }
    const hostReply = record.host_reply ?? null;
    const contextText = record.context_text ?? null;
    const reasonCode = record.reason_code ?? null;
    if (decision === "deny") {
      const reply = hostReply as Record<string, unknown> | null;
      if (
        reply === null || typeof reply !== "object" ||
        Object.keys(reply).sort().join(",") !== "block,blockReason" ||
        reply.block !== true || !isNonblankString(reply.blockReason)
      ) {
        throw contractError("OPENCLAW_PLUGIN_RESPONSE_INVALID", "a deny needs block/blockReason");
      }
    } else if (decision === "ask") {
      const approval = (hostReply as Record<string, unknown> | null)?.requireApproval as
        | Record<string, unknown>
        | undefined;
      if (
        hostReply === null || Object.keys(hostReply as object).join(",") !== "requireApproval" ||
        approval === undefined || !isNonblankString(approval.title) ||
        !isNonblankString(approval.description) ||
        JSON.stringify(approval.allowedDecisions) !== JSON.stringify(["allow-once", "deny"])
      ) {
        throw contractError(
          "OPENCLAW_PLUGIN_RESPONSE_INVALID",
          "an ask needs a one-call requireApproval",
        );
      }
    } else if (decision === "annotate") {
      if (hostReply !== null || !isNonblankString(contextText)) {
        throw contractError("OPENCLAW_PLUGIN_RESPONSE_INVALID", "an annotate needs context text");
      }
    } else if (decision === "allow" || decision === "unsupported") {
      if (hostReply !== null || contextText !== null) {
        throw contractError(
          "OPENCLAW_PLUGIN_RESPONSE_INVALID",
          `an ${decision} reply carries no host reply or context`,
        );
      }
    } else {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        `unknown tool-check decision ${String(decision)}`,
      );
    }
    return Object.freeze({
      decision,
      interventionStatus: status,
      hostReply: hostReply as Record<string, unknown> | null,
      contextText: isNonblankString(contextText) ? contextText : null,
      reasonCode: isNonblankString(reasonCode) ? reasonCode : null,
    });
  }

  async postUserTurn(
    sessionId: string,
    options: { signal?: AbortSignal } = {},
  ): Promise<UserTurnReply | TransientFailure> {
    requireNonblank("sessionId", sessionId);
    const wire = await this.#send(
      "POST",
      `${GATE_PATH}/${encodeURIComponent(sessionId)}/user-turns`,
      { schema_version: USER_TURN_SCHEMA },
      true,
      options.signal,
    );
    if (isTransient(wire)) return wire;
    const record = replyObject(wire, "user-turn reply");
    strictKeys(record, ["schema_version", "session_id", "observed"], "user-turn reply");
    if (
      record.schema_version !== USER_TURN_SCHEMA ||
      record.session_id !== sessionId ||
      typeof record.observed !== "boolean"
    ) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        "user-turn reply does not echo the session",
      );
    }
    return Object.freeze({ observed: record.observed });
  }

  async getContext(sessionId: string): Promise<ContextReply | TransientFailure> {
    requireNonblank("sessionId", sessionId);
    const wire = await this.#send(
      "GET",
      `${GATE_PATH}/${encodeURIComponent(sessionId)}/context`,
    );
    if (isTransient(wire)) {
      return wire;
    }
    if (typeof wire !== "object" || wire === null || Array.isArray(wire)) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        "context reply must be an object",
      );
    }
    const record = wire as Record<string, unknown>;
    strictKeys(
      record,
      [
        "schema_version",
        "session_id",
        "analysis_revision",
        "status",
        "prompt_text",
        "prompt_sha256",
        "error_code",
      ],
      "context reply",
    );
    if (record.schema_version !== SCHEMA_VERSION) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        "context reply schema_version mismatch",
      );
    }
    if (record.session_id !== sessionId) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        "context reply does not echo the session id",
      );
    }
    const status = record.status;
    if (
      status !== "not_ready" &&
      status !== "empty" &&
      status !== "prompt" &&
      status !== "error"
    ) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        `unknown context status ${String(status)}`,
      );
    }
    const revision = record.analysis_revision;
    if (typeof revision !== "number" || !Number.isInteger(revision) || revision < 0) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        "analysis_revision must be a non-negative integer",
      );
    }
    const promptText = record.prompt_text ?? null;
    const promptSha = record.prompt_sha256 ?? null;
    const errorCode = record.error_code ?? null;
    if (status === "prompt") {
      if (
        !isNonblankString(promptText) ||
        !isNonblankString(promptSha) ||
        !HEX64.test(promptSha)
      ) {
        throw contractError(
          "OPENCLAW_PLUGIN_RESPONSE_INVALID",
          "a prompt context reply needs nonblank text and a sha256",
        );
      }
    } else if (promptText !== null || promptSha !== null) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        `a ${status} context reply must not carry prompt text`,
      );
    }
    if (status === "error" && !isNonblankString(errorCode)) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        "an error context reply needs a nonblank error code",
      );
    }
    return Object.freeze({
      status,
      analysisRevision: revision,
      promptText: isNonblankString(promptText) ? promptText : null,
      promptSha256: isNonblankString(promptSha) ? promptSha : null,
      errorCode: isNonblankString(errorCode) ? errorCode : null,
    });
  }

  async reportPendingHealth(): Promise<void | TransientFailure> {
    if (this.#failedCount === 0) {
      // Nothing to report: no request, no state change.
      return undefined;
    }
    const wire = await this.#send(
      "POST",
      HEALTH_PATH,
      {
        schema_version: SCHEMA_VERSION,
        client_instance_id: this.#instanceId,
        status: "degraded",
        reason_code: GATE_HEALTH_TRANSIENT_CODE,
        failed_request_count: this.#failedCount,
      },
      false,
    );
    if (isTransient(wire)) {
      return wire;
    }
    if (typeof wire !== "object" || wire === null || Array.isArray(wire)) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        "health reply must be an object",
      );
    }
    const record = wire as Record<string, unknown>;
    strictKeys(
      record,
      ["schema_version", "accepted", "adapter_health_status", "adapter_health_reason_code"],
      "health reply",
    );
    if (record.schema_version !== SCHEMA_VERSION) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        "health reply schema_version mismatch",
      );
    }
    // Phase 11 §1.4: the count clears ONLY after a complete, semantically
    // valid 200 reply — exactly the four keys, accepted === true, a known
    // adapter status, and a reason that pairs with it.  Every malformed
    // reply is a contract error and leaves the failure count untouched.
    if (record.accepted !== true) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        `health reply not accepted: ${String(record.accepted)}`,
      );
    }
    const status = record.adapter_health_status;
    if (
      status !== "healthy" &&
      status !== "degraded" &&
      status !== "unavailable"
    ) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        `unknown adapter health status ${String(status)}`,
      );
    }
    const reason = record.adapter_health_reason_code;
    if (status === "healthy") {
      if (reason !== null) {
        throw contractError(
          "OPENCLAW_PLUGIN_RESPONSE_INVALID",
          "a healthy health reply must carry a null reason_code",
        );
      }
    } else if (!isNonblankString(reason)) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        `a ${status} health reply needs a nonblank reason_code`,
      );
    }
    this.#failedCount = 0;
    return undefined;
  }
}

function replyObject(wire: unknown, what: string): Record<string, unknown> {
  if (typeof wire !== "object" || wire === null || Array.isArray(wire)) {
    throw contractError("OPENCLAW_PLUGIN_RESPONSE_INVALID", `${what} must be an object`);
  }
  return wire as Record<string, unknown>;
}

function transientFailureWith(code: string): TransientFailure {
  return Object.freeze({ transient: true, code });
}

function isTransient(
  value: unknown,
): value is TransientFailure {
  return (
    typeof value === "object" &&
    value !== null &&
    (value as TransientFailure).transient === true
  );
}

export function openclawActionIdentity(
  sessionId: string,
  toolCallId: string,
): string {
  if (!isNonblankString(sessionId) || !isNonblankString(toolCallId)) {
    throw contractError(
      "OPENCLAW_PLUGIN_IDENTITY_UNAVAILABLE",
      "action identity needs nonblank session and tool call ids",
    );
  }
  const payload = Buffer.concat([
    Buffer.from("openclaw-tool-action-v1\x00", "utf8"),
    Buffer.from(sessionId, "utf8"),
    Buffer.from("\x00", "utf8"),
    Buffer.from(toolCallId, "utf8"),
  ]);
  return (
    "openclaw:action:v1:" + createHash("sha256").update(payload).digest("hex")
  );
}

function requireNonblank(name: string, value: string): string {
  if (!isNonblankString(value)) {
    throw contractError(
      "OPENCLAW_PLUGIN_IDENTITY_UNAVAILABLE",
      `${name} must be a nonblank string`,
    );
  }
  return value;
}

function strictKeys(
  record: Record<string, unknown>,
  allowed: readonly string[],
  what: string,
): void {
  for (const key of Object.keys(record)) {
    if (!allowed.includes(key)) {
      throw contractError(
        "OPENCLAW_PLUGIN_RESPONSE_INVALID",
        `${what} carries unexpected field ${key}`,
      );
    }
  }
}
