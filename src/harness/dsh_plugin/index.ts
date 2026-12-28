// DSH 0.2.3-alpha.3 host-native plugin (C42 / AD19, AD20, AD22, AD26, AD27).
//
// The host owns one tool waterfall and one session event stream:
//
//   pre(exec, next)             -> PreToolDecision
//   post(exec, result, next)    -> PostToolDecision
//   terminal(exec, result)      -> undefined (synchronous)
//   preStep(input, next)        -> PreStepDecision
//   llmStream(options, next)    -> Stream (synchronous waterfall)
//   ctx.on("session/event", ...)
//
// The plugin registers those five listeners through `apply(ctx)`, forwards
// admitted facts over the shared C39 BridgeClient (epoch + request-id
// correlated, absolute interpreter path, no shell) and never rewrites the
// host's frozen tool input.  Only a valid denial from the governor may turn
// a native allow into a deny; an ask or deny keeps its own meaning, and a
// missing identity, mapping or bridge answers the downstream decision
// unchanged after exactly one `next()` call.
//
// The tool waterfall is the only interception point.  There is no in-flight
// control on this path: no execute wrapper, no in-flight frame, no signal
// returned from `pre`.  The retired `agent/turn-end` and `session/end`
// subscriptions are gone; the real boundaries come from `session/event`,
// where `turn/end` hands the turn to the runner and `disposed` clears only
// this process's local state.

import { readFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { BridgeClient, BridgeClientConfigError } from "../bridge_client.ts";
import type { BridgeModule, Frame, Reply } from "../bridge_client.ts";

export const DSH_PLUGIN_ID = "rq4";

/** The six host-native listeners this plugin installs. */
export const DSH_PLUGIN_EVENTS = [
  "tools/pre-execute",
  "tools/post-execute",
  "tools/result",
  "agent/pre-step",
  "llm/stream",
  "session/event",
] as const;

export type DshPluginEventName = (typeof DSH_PLUGIN_EVENTS)[number];

const HOST = "dsh";
const MODULE = "src.harness.dsh_bridge" as const;
const PYTHON_BIN_ENV = "RQ4_PYTHON_BIN";
const TIMEOUT_ENV = "RQ4_BRIDGE_TIMEOUT_MS";
/** Set only for policies that read the step's reasoning. */
const REASONING_ENV = "RQ4_FORWARD_REASONING";
const MAX_REASONING_CHARS = 20_000;
const REPO_ROOT_ENV = "RQ4_REPO_ROOT";
const RUN_ID_ENV = "RQ4_RUN_ID";
const NATIVE_ROOT_ENV = "RQ4_NATIVE_ROOT";
const STATE_DIR_ENV = "RQ4_STATE_DIR";
const USER_PLUGIN_ENV = "TOKENGUARD_USER_PLUGIN";
const USER_CONFIG_PATH_ENV = "TOKENGUARD_CONFIG_PATH";
const USER_STATE_DIR_ENV = "TOKENGUARD_STATE_DIR";
const USER_PIPE_NAME_ENV = "TOKENGUARD_PIPE_NAME";
const PLUGIN_CONFIG_FILENAME = "plugin_config.json";
const DEFAULT_TIMEOUT_MS = 7000;
const REQUEST_DEADLINE_MS = 7000;
const GUIDANCE_SOURCE_KIND = "rq4-guidance";

const PLUGIN_ABORTED = "DSH_PLUGIN_ABORTED";
const PLUGIN_DEADLINE = "DSH_PLUGIN_DEADLINE";
const PLUGIN_TRANSPORT_FAILED = "DSH_PLUGIN_TRANSPORT_FAILED";
const PLUGIN_REPLY_UNKNOWN = "DSH_PLUGIN_REPLY_UNKNOWN";
const PLUGIN_DENY_REASON_MISSING = "DSH_PLUGIN_DENY_REASON_MISSING";
const PLUGIN_TERMINAL_UNKNOWN = "DSH_PLUGIN_TERMINAL_UNKNOWN";
const PLUGIN_TERMINAL_REJECTED = "DSH_PLUGIN_TERMINAL_REJECTED";
const PLUGIN_LIFECYCLE_UNATTRIBUTED = "DSH_PLUGIN_LIFECYCLE_UNATTRIBUTED";

/** The owner of one process-local abort channel; never serialised. */
export interface AbortLike {
  readonly aborted: boolean;
  addEventListener?(
    type: "abort",
    listener: () => void,
    options?: { once?: boolean },
  ): void;
  removeEventListener?(type: "abort", listener: () => void): void;
}

/** The host-owned tool execution view handed to `pre` / `post`. */
export interface ToolExecution {
  readonly sessionID?: string;
  readonly sessionId?: string;
  readonly session?: { readonly id?: string } | null;
  readonly runID?: string;
  readonly runId?: string;
  readonly turnID?: string;
  readonly turnId?: string;
  readonly callId?: string;
  readonly rootCallId?: string;
  readonly name?: string;
  readonly toolName?: string;
  /** The host deep-freezes this value; the plugin only reads it. */
  readonly arguments?: unknown;
  readonly cwd?: string;
  readonly agent?: { readonly id?: string } | null;
  /** Process-local only. */
  readonly signal?: AbortLike;
  /** Process-local only. */
  readonly token?: unknown;
}

/** The independent second argument of `post` and `terminal`. */
export interface ToolExecutionResult {
  readonly isError?: boolean;
  readonly content?: unknown;
  readonly meta?: unknown;
  readonly additionalContexts?: unknown;
  readonly value?: unknown;
  readonly error?: {
    readonly message?: unknown;
    readonly info?: unknown;
  } | null;
}

export interface PreToolDecision {
  readonly kind?: string;
  readonly reason?: string;
  readonly [key: string]: unknown;
}

export interface PostToolDecision {
  readonly accept?: boolean;
  readonly block?: unknown;
  readonly contexts?: unknown;
  readonly error?: unknown;
  readonly [key: string]: unknown;
}

/** The source the host's MessageSourceMap declares for our guidance. */
export interface Rq4GuidanceSource {
  readonly kind: "rq4-guidance";
}

/**
 * The local declaration of the host MessageSourceMap entry
 * (``packages/llm/llm/src/message.ts:135-161``): a synthetic guidance source
 * is a first-class message source, never a forged human one.
 */
export interface MessageSourceMap {
  readonly "rq4-guidance": Rq4GuidanceSource;
}

export interface Rq4GuidanceMessage {
  readonly id: string;
  readonly role: "user";
  readonly content: ReadonlyArray<{
    readonly type: "text";
    readonly text: string;
  }>;
  readonly source: Rq4GuidanceSource;
}

export interface PreStepInput {
  readonly sessionID?: string;
  readonly sessionId?: string;
  readonly session?: { readonly id?: string } | null;
  readonly runID?: string;
  readonly runId?: string;
  readonly turn?: string;
  readonly step?: string;
  readonly messages?: readonly unknown[];
  readonly agent?: { readonly id?: string } | null;
  readonly signal?: AbortLike;
  readonly modelSelection?: unknown;
}

export interface PreStepDecision {
  readonly kind?: string;
  readonly reason?: string;
  readonly messages?: readonly unknown[];
  readonly startsRequestSeries?: boolean;
  readonly [key: string]: unknown;
}

export interface HookRegistration {
  dispose(): void | Promise<void>;
}

/** The structural slice of the host context the plugin installs on. */
export interface Context {
  on(
    name: DshPluginEventName,
    handler: (...args: any[]) => unknown,
  ): HookRegistration | void;
}

/** The structural slice of the shared C39 client the plugin relies on. */
export interface BridgeClientLike {
  readonly timeoutMs?: number;
  request(frame: Frame, deadlineMs: number): Promise<Reply>;
  close(): Promise<void>;
}

export interface ClientOptions {
  readonly python: string;
  readonly root: string;
  readonly module: typeof MODULE;
  readonly timeoutMs: number;
  readonly env?: Readonly<Record<string, string | undefined>>;
}

export interface DshGap {
  readonly error_code: string;
  readonly reason: string;
  readonly session?: string;
}

export interface DshSessionSnapshot {
  readonly seq: number;
  readonly run: string | null;
  readonly actor: string | null;
  readonly turn: string | null;
  readonly step: string | null;
  readonly reason: string | null;
  readonly userSources: readonly unknown[];
  readonly assistantTexts: readonly string[];
  readonly usage: readonly unknown[];
}

export type Cleanup = () => Promise<void>;

export interface DshPluginHandle {
  readonly cleanup: Cleanup;
  readonly gaps: readonly DshGap[];
  snapshot(sessionID: string): DshSessionSnapshot | null;
}

function readEnv(
  env: Record<string, string | undefined>,
  name: string,
): string | undefined {
  const value = env[name];
  return typeof value === "string" && value.trim().length > 0
    ? value.trim()
    : undefined;
}

function positiveInteger(value: string | undefined): number | null {
  if (value === undefined) return null;
  const parsed = Number(value);
  return Number.isSafeInteger(parsed) && parsed > 0 ? parsed : null;
}

function repoRoot(): string {
  try {
    const here = new URL(import.meta.url);
    const rel = here.pathname.replace(/\\/g, "/").endsWith("/dsh-plugin/index.mjs")
      ? "../"
      : "../../../";
    return fileURLToPath(new URL(rel, here));
  } catch {
    return process.cwd();
  }
}

function trimmedNonBlank(value: unknown): string | null {
  if (typeof value !== "string") return null;
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : null;
}

function userConfigPathFromEnv(
  env: Record<string, string | undefined>,
): string {
  const explicit = readEnv(env, USER_CONFIG_PATH_ENV);
  if (explicit !== undefined) return explicit;
  const stateDir =
    readEnv(env, USER_STATE_DIR_ENV) ?? join(homedir(), ".tokenguard");
  return join(stateDir, PLUGIN_CONFIG_FILENAME);
}

function readUserPluginClientOptions(
  env: Record<string, string | undefined>,
  defaultRoot: string,
  defaultTimeoutMs: number,
): ClientOptions | null {
  const configPath = userConfigPathFromEnv(env);
  let cfg: unknown;
  try {
    cfg = JSON.parse(readFileSync(configPath, "utf8"));
  } catch {
    return null;
  }
  if (!isRecord(cfg)) return null;
  if (typeof cfg.mode === "string" && cfg.mode.trim().toLowerCase() === "off") {
    return null;
  }
  if (Array.isArray(cfg.hosts_enabled) && !cfg.hosts_enabled.includes(HOST)) {
    return null;
  }
  const python = trimmedNonBlank(cfg.python_exe);
  if (python === null) return null;
  const root = trimmedNonBlank(cfg.repo_root) ?? defaultRoot;
  const stateDir =
    trimmedNonBlank(cfg.state_dir) ??
    readEnv(env, USER_STATE_DIR_ENV) ??
    dirname(configPath);
  const pipeName = trimmedNonBlank(cfg.pipe_name);
  const cfgHookTimeout =
    typeof cfg.hook_timeout_ms === "number" &&
    Number.isSafeInteger(cfg.hook_timeout_ms) &&
    cfg.hook_timeout_ms > 0
      ? cfg.hook_timeout_ms
      : null;
  const cfgSemanticTimeout =
    typeof cfg.semantic_timeout_ms === "number" &&
    Number.isSafeInteger(cfg.semantic_timeout_ms) &&
    cfg.semantic_timeout_ms > 0
      ? cfg.semantic_timeout_ms
      : null;
  const semanticFloor =
    cfgSemanticTimeout !== null
      ? cfgSemanticTimeout + 1000
      : DEFAULT_TIMEOUT_MS;
  const effectiveCfgTimeout =
    cfgHookTimeout !== null
      ? Math.max(cfgHookTimeout, semanticFloor)
      : Math.max(defaultTimeoutMs, semanticFloor);
  const timeoutMs =
    positiveInteger(readEnv(env, TIMEOUT_ENV)) ?? effectiveCfgTimeout;
  const childEnv: Record<string, string | undefined> = {
    [USER_PLUGIN_ENV]: "1",
    [USER_STATE_DIR_ENV]: stateDir,
    [USER_CONFIG_PATH_ENV]: configPath,
  };
  if (pipeName !== null) {
    childEnv[USER_PIPE_NAME_ENV] = pipeName;
  }
  return { python, root, module: MODULE, timeoutMs, env: childEnv };
}

// The interpreter is one absolute path, never word-split: a path such as
// "C:/Program Files/Python/python.exe" reaches spawn as a single command
// (AD27).  The shared client rejects a missing, relative or unusable path
// before anything is spawned.
export function clientOptionsFromEnv(
  env: Record<string, string | undefined> = process.env,
): ClientOptions {
  const rawPython = env[PYTHON_BIN_ENV];
  const python = typeof rawPython === "string" ? rawPython : "";
  const root = readEnv(env, REPO_ROOT_ENV) ?? repoRoot();
  const timeoutMs =
    positiveInteger(readEnv(env, TIMEOUT_ENV)) ?? DEFAULT_TIMEOUT_MS;
  // RQ4 isolation (P0-7): never fall back to user plugin_config.json when
  // RQ4_RUN_ID is set or when explicit RQ4 bridge env vars are present.
  const inRq4 = readEnv(env, RUN_ID_ENV) !== undefined;
  const hasExplicitRq4Env =
    readEnv(env, PYTHON_BIN_ENV) !== undefined ||
    readEnv(env, NATIVE_ROOT_ENV) !== undefined ||
    readEnv(env, STATE_DIR_ENV) !== undefined;
  if (inRq4 || hasExplicitRq4Env) {
    return { python, root, module: MODULE, timeoutMs };
  }
  return (
    readUserPluginClientOptions(env, root, timeoutMs) ?? {
      python: "",
      root,
      module: MODULE,
      timeoutMs,
    }
  );
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function nonBlank(value: unknown): string | null {
  return typeof value === "string" && value.trim().length > 0 ? value : null;
}

function firstString(...values: unknown[]): string | null {
  for (const value of values) {
    const text = nonBlank(value);
    if (text !== null) return text;
  }
  return null;
}

function turnOrStepId(...values: unknown[]): string | null {
  for (const value of values) {
    const text = nonBlank(value);
    if (text !== null) return text;
    if (typeof value === "number" && Number.isSafeInteger(value) && value >= 0) {
      return String(value);
    }
  }
  return null;
}

function recordOf(value: unknown): Record<string, unknown> | null {
  return isRecord(value) ? value : null;
}

function sessionRecordOf(
  value: Record<string, unknown> | null,
): Record<string, unknown> | null {
  if (value === null) return null;
  const direct = recordOf(value.session);
  if (direct !== null) return direct;
  const agent = recordOf(value.agent);
  return agent !== null ? recordOf(agent.session) : null;
}

function actorOf(value: Record<string, unknown> | null): string | null {
  if (value === null) return null;
  const agent = recordOf(value.agent);
  const nested = agent !== null ? nonBlank(agent.id) : null;
  if (nested !== null) return nested;
  const direct = firstString(value.agentId, value.agent_id);
  if (direct !== null) return direct;
  return nonBlank(value.agent);
}

function sessionOf(value: Record<string, unknown>): string | null {
  const session = sessionRecordOf(value);
  const header = session !== null ? recordOf(session.header) : null;
  return firstString(
    value.sessionID,
    value.sessionId,
    value.session_id,
    session !== null ? session.id : undefined,
    header !== null ? header.id : undefined,
  );
}

function parentSessionOf(value: Record<string, unknown> | null): string | null {
  if (value === null) return null;
  const session = sessionRecordOf(value);
  const header = session !== null ? recordOf(session.header) : null;
  const directHeader = recordOf(value.header);
  return firstString(
    value.parentSession,
    value.parent_session_id,
    value.parentSessionId,
    session !== null ? session.parentSession : undefined,
    header !== null ? header.parentSession : undefined,
    directHeader !== null ? directHeader.parentSession : undefined,
  );
}

function originOf(value: Record<string, unknown> | null): string | null {
  if (value === null) return null;
  const session = sessionRecordOf(value);
  const header = session !== null ? recordOf(session.header) : null;
  const directHeader = recordOf(value.header);
  return firstString(
    value.origin,
    session !== null ? session.origin : undefined,
    header !== null ? header.origin : undefined,
    directHeader !== null ? directHeader.origin : undefined,
  );
}

const DELEGATED_SOURCE_KINDS = new Set([
  "subagent",
  "delegated",
  "delegated_prompt",
  "delegation",
  "task",
  "agent",
]);
const NON_DELEGATED_SOURCE_KINDS = new Set([
  "system",
  "system-reminder",
  "tool",
  "notification",
  "reminder",
  GUIDANCE_SOURCE_KIND,
]);

function messageSourceKind(message: Record<string, unknown>): string | null {
  const sourceObj = recordOf(message.source);
  return sourceObj !== null
    ? firstString(sourceObj.kind, sourceObj.type)
    : firstString(message.source);
}

function isSystemReminderText(text: string): boolean {
  return text.trimStart().startsWith("<system-reminder>");
}

function isDelegatedSourceKind(sourceKind: string | null): boolean {
  return (
    sourceKind !== null &&
    DELEGATED_SOURCE_KINDS.has(sourceKind.toLowerCase())
  );
}

function isNonDelegatedSourceKind(sourceKind: string | null): boolean {
  return (
    sourceKind !== null &&
    NON_DELEGATED_SOURCE_KINDS.has(sourceKind.toLowerCase())
  );
}

function isSubSession(
  parentSession: string | null,
  origin: string | null,
): boolean {
  return (
    parentSession !== null ||
    (origin !== null && origin.toLowerCase() === "subagent")
  );
}

function extractDelegatedPrompt(
  messages: readonly unknown[],
): {
  readonly text: string;
  readonly messageId: string | null;
  readonly sourceKind: string | null;
} | null {
  for (const raw of messages) {
    const msg = recordOf(raw);
    if (msg === null || msg.role !== "user") continue;
    const text = visibleText(msg);
    if (text === null) continue;
    const sourceKind = messageSourceKind(msg);
    const msgId = firstString(msg.id, msg.messageId, msg.message_id);
    const isGuidance =
      (msgId !== null && msgId.startsWith(`${GUIDANCE_SOURCE_KIND}:`)) ||
      sourceKind === GUIDANCE_SOURCE_KIND;
    if (
      isGuidance ||
      isSystemReminderText(text) ||
      isNonDelegatedSourceKind(sourceKind)
    ) {
      continue;
    }
    return { text, messageId: msgId, sourceKind };
  }
  return null;
}

function cloneValue(value: unknown): unknown {
  if (value === null || typeof value !== "object") return value;
  try {
    return structuredClone(value);
  } catch {
    // A value the runtime cannot clone keeps its reference; it is never
    // mutated by this plugin.
    return value;
  }
}

interface DeniedCall {
  readonly session: string;
  readonly run: string;
  readonly actor: string;
  readonly callId: string;
  readonly reason: string;
}

interface LeasedGuidance {
  readonly session: string;
  readonly run: string;
  readonly actor: string;
  readonly lease: string;
  readonly deliveryId: string;
  readonly text: string;
}

function deniedCallKey(session: string, callId: string): string {
  return JSON.stringify([session, callId]);
}

function leasedGuidanceKey(session: string, lease: string): string {
  return JSON.stringify([session, lease]);
}

function pendingKey(session: string, actor: string): string {
  return JSON.stringify([session, actor]);
}

/**
 * Extract the call identity of a real native tool-result message
 * (`role: "tool"`, `source: {kind: "tool", callId}`, `toolCallId`).  Any
 * other role or a conflicting identity is not a match.
 */
function toolResultCallId(message: Record<string, unknown>): string | null {
  if (message.role !== "tool") return null;
  const source = recordOf(message.source);
  if (source !== null && source.kind !== undefined && source.kind !== "tool") {
    return null;
  }
  const direct = firstString(message.toolCallId, message.tool_call_id);
  const sourced = source !== null ? firstString(source.callId, source.call_id) : null;
  if (direct !== null && sourced !== null && direct !== sourced) return null;
  return direct ?? sourced;
}

/**
 * Only the plugin's own denial renders as `Error: <reason>` with isError true
 * in the host tool-result message; require that exact reason.
 */
function toolResultCarriesReason(
  message: Record<string, unknown>,
  reason: string,
): boolean {
  if (message.isError !== true) return false;
  if (!Array.isArray(message.content)) return false;
  const expected = `Error: ${reason}`;
  for (const block of message.content) {
    if (!isRecord(block) || block.type !== "text") continue;
    const text = nonBlank(block.text);
    if (text !== null && (text === expected || text === reason)) return true;
  }
  return false;
}

function localFailure(code: string, reason: string): Reply {
  return {
    v: 2,
    epoch: 0,
    request_id: "",
    ok: false,
    error_code: code,
    error: reason,
  };
}

interface ExecIdentity {
  readonly session: string;
  readonly run: string;
  readonly actor: string;
  readonly callId: string | null;
  readonly rootCallId: string | null;
  readonly turn: string | null;
  readonly step: string | null;
  readonly toolName: string | null;
  readonly parentSession: string | null;
  readonly origin: string | null;
}

interface SessionState {
  seq: number;
  run: string | null;
  actor: string | null;
  turn: string | null;
  step: string | null;
  reason: string | null;
  parentSession: string | null;
  origin: string | null;
  delegatedPromptForwarded: boolean;
  readonly userSources: unknown[];
  readonly assistantTexts: string[];
  readonly usage: unknown[];
}

function contentBlocksOf(data: Record<string, unknown>): readonly unknown[] | null {
  const message = recordOf(data.message);
  if (Array.isArray(data.content)) return data.content;
  if (message !== null && Array.isArray(message.content)) return message.content;
  return null;
}

function visibleText(data: Record<string, unknown>): string | null {
  const direct = nonBlank(data.text);
  if (direct !== null) return direct;
  const content = contentBlocksOf(data);
  if (content === null) return null;
  const parts: string[] = [];
  for (const block of content) {
    if (!isRecord(block) || block.type !== "text") continue;
    const text = nonBlank(block.text);
    if (text !== null) parts.push(text);
  }
  return parts.length > 0 ? parts.join("\n") : null;
}

/** The end of the step's reasoning, where the agent settles what to do. */
function reasoningText(data: Record<string, unknown>): string | null {
  const parts: string[] = [];
  for (const block of contentBlocksOf(data) ?? []) {
    if (!isRecord(block) || block.type !== "reasoning") continue;
    const text = nonBlank(block.text);
    if (text !== null) parts.push(text);
  }
  return parts.length > 0 ? parts.join("\n").slice(-MAX_REASONING_CHARS) : null;
}

function countToolCallBlocks(data: Record<string, unknown>): number {
  return (contentBlocksOf(data) ?? []).filter(
    (block) =>
      isRecord(block) &&
      (block.type === "tool-call" || block.type === "toolCall"),
  ).length;
}

function assistantMessageFailed(data: Record<string, unknown>): boolean {
  const message = recordOf(data.message);
  const records = message !== null ? [data, message] : [data];
  const failedStates = new Set([
    "error",
    "failed",
    "cancelled",
    "canceled",
    "aborted",
    "interrupted",
  ]);
  for (const record of records) {
    if (record.isError === true || record.ok === false) return true;
    if (record.error !== undefined && record.error !== null && record.error !== false) {
      return true;
    }
    if (
      record.cancelled === true ||
      record.canceled === true ||
      record.aborted === true
    ) {
      return true;
    }
    for (const field of [
      record.status,
      record.stopReason,
      record.stop_reason,
      record.finishReason,
      record.finish_reason,
    ]) {
      if (typeof field === "string" && failedStates.has(field.toLowerCase())) {
        return true;
      }
    }
  }
  return false;
}

interface ChannelTask {
  cancelled: boolean;
  settled: boolean;
  timer: ReturnType<typeof setTimeout> | null;
  settle(reply: Reply): void;
}

/**
 * One serial write channel per session.
 *
 * Sequence numbers are assigned when the caller enqueues, so the wire order
 * equals the host's callback order: a terminal snapshot captured before the
 * next `pre` is written first.  Every task is bounded by the request
 * deadline and the caller's signal; an expired or cancelled task is skipped
 * instead of sending a stale fact, and its waiter resolves with a local
 * failure rather than a fabricated allow.
 */
class SessionChannel {
  #seq = 0;
  #tail: Promise<void> = Promise.resolve();
  readonly #sendFrame: (frame: Frame, deadlineMs: number) => Promise<Reply>;

  constructor(
    sendFrame: (frame: Frame, deadlineMs: number) => Promise<Reply>,
  ) {
    this.#sendFrame = sendFrame;
  }

  enqueue(
    ids: ExecIdentity,
    event: Record<string, unknown>,
    options: {
      readonly signal?: AbortLike;
      readonly deadlineMs?: number;
    } = {},
  ): Promise<Reply> {
    const seq = this.#seq + 1;
    this.#seq = seq;
    const deadlineMs =
      typeof options.deadlineMs === "number" && options.deadlineMs > 0
        ? options.deadlineMs
        : REQUEST_DEADLINE_MS;
    const signal = options.signal;
    let deliver!: (reply: Reply) => void;
    let onAbort: (() => void) | null = null;
    const reply = new Promise<Reply>((resolve) => {
      deliver = resolve;
    });
    const task: ChannelTask = {
      cancelled: false,
      settled: false,
      timer: null,
      settle: (value: Reply) => {
        if (task.settled) return;
        task.settled = true;
        if (task.timer !== null) {
          clearTimeout(task.timer);
          task.timer = null;
        }
        if (onAbort !== null && typeof signal?.removeEventListener === "function") {
          signal.removeEventListener("abort", onAbort);
        }
        deliver(value);
      },
    };
    if (signal?.aborted === true) {
      task.settle(localFailure(PLUGIN_ABORTED, "caller is aborted"));
      return reply;
    }
    if (typeof signal?.addEventListener === "function") {
      onAbort = () => {
        task.cancelled = true;
        task.settle(localFailure(PLUGIN_ABORTED, "caller aborted"));
      };
      signal.addEventListener("abort", onAbort, { once: true });
    }
    task.timer = setTimeout(() => {
      task.cancelled = true;
      task.settle(localFailure(PLUGIN_DEADLINE, "session write deadline"));
    }, deadlineMs);
    const previous = this.#tail;
    this.#tail = (async () => {
      await previous;
      if (task.settled || task.cancelled || signal?.aborted === true) {
        task.settle(
          localFailure(
            signal?.aborted === true ? PLUGIN_ABORTED : PLUGIN_DEADLINE,
            "queued write was cancelled",
          ),
        );
        return;
      }
      let frame: Frame;
      try {
        frame = buildFrame(seq, ids, event);
      } catch {
        task.settle(
          localFailure(PLUGIN_TRANSPORT_FAILED, "frame is not serialisable"),
        );
        return;
      }
      task.settle(await this.#sendFrame(frame, deadlineMs));
    })();
    return reply;
  }
}

function buildFrame(
  seq: number,
  ids: ExecIdentity,
  event: Record<string, unknown>,
): Frame {
  // Scope order is fixed by the cross-end consensus: host, run, session,
  // actor, generation.
  const scope: Record<string, unknown> = {
    host: HOST,
    run: ids.run,
    session: ids.session,
    actor: ids.actor,
    generation: 0,
  };
  const name = firstString(event.name) ?? "event";
  // The business identity is stable for one fact; a repeated identical fact
  // is replayed in memory and never receives a second sequence number.
  const msgId = firstString(event.message_id);
  const identity =
    ids.callId !== null
      ? ids.callId
      : msgId !== null
        ? msgId
        : [ids.actor, ids.turn, ids.step].filter((v) => v !== null).join(":") ||
          String(seq);
  return {
    seq,
    event_id: `${HOST}:${ids.session}:${name}:${identity}`,
    scope,
    event,
  };
}

function identityEvent(
  kind: string,
  name: string,
  ids: ExecIdentity,
): Record<string, unknown> {
  const event: Record<string, unknown> = { kind, name };
  if (ids.callId !== null) event.call_id = ids.callId;
  if (ids.rootCallId !== null) event.root_call_id = ids.rootCallId;
  if (ids.toolName !== null) event.tool_name = ids.toolName;
  if (ids.turn !== null) event.turn_id = ids.turn;
  if (ids.step !== null) event.step_id = ids.step;
  if (ids.parentSession !== null) event.parent_session_id = ids.parentSession;
  if (ids.origin !== null) event.origin = ids.origin;
  return event;
}

function cwdOf(exec: Record<string, unknown>): string | null {
  const session = sessionRecordOf(exec);
  const header = session !== null ? recordOf(session.header) : null;
  return firstString(
    exec.cwd,
    exec.directory,
    exec.workspaceDir,
    session !== null ? session.cwd : undefined,
    header !== null ? header.cwd : undefined,
  );
}

function preEvent(
  exec: Record<string, unknown>,
  ids: ExecIdentity,
  visibleDeniedCallIds: readonly string[] = [],
  visibleGuidanceDeliveryIds: readonly string[] = [],
): Record<string, unknown> {
  const event = identityEvent("tool", "tools/pre-execute", ids);
  // The host deep-freezes arguments; the very same value is forwarded and
  // never rewritten.
  if (exec.arguments !== undefined) event.tool_input = exec.arguments;
  const cwd = cwdOf(exec);
  if (cwd !== null) event.cwd = cwd;
  if (visibleDeniedCallIds.length > 0) {
    event.visible_denied_call_ids = [...visibleDeniedCallIds];
  }
  if (visibleGuidanceDeliveryIds.length > 0) {
    event.visible_guidance_delivery_ids = [...visibleGuidanceDeliveryIds];
  }
  return event;
}

function transientOf(result: unknown): Record<string, unknown> {
  const record = recordOf(result);
  const fields: Record<string, unknown> = {};
  if (record === null) return fields;
  if (typeof record.isError === "boolean") fields.isError = record.isError;
  if (record.content !== undefined) {
    fields.content = cloneValue(record.content);
  }
  if (record.meta !== undefined) fields.meta = cloneValue(record.meta);
  if (record.additionalContexts !== undefined) {
    fields.additionalContexts = cloneValue(record.additionalContexts);
  }
  if (record.value !== undefined) fields.value = cloneValue(record.value);
  if (record.exitCode !== undefined) {
    fields.exitCode = cloneValue(record.exitCode);
  }
  if (record.exit_code !== undefined) {
    fields.exit_code = cloneValue(record.exit_code);
  }
  const error = recordOf(record.error);
  if (error !== null) {
    const mapped: Record<string, unknown> = {};
    if (error.message !== undefined) {
      mapped.message = cloneValue(error.message);
    }
    if (error.info !== undefined) mapped.info = cloneValue(error.info);
    if (Object.keys(mapped).length > 0) fields.error = mapped;
  }
  return fields;
}

function postEvent(
  exec: Record<string, unknown>,
  transient: Record<string, unknown>,
  ids: ExecIdentity,
  downstream: { readonly kind: unknown; readonly hasValue: boolean },
): Record<string, unknown> {
  const event = identityEvent("tool", "tools/post-execute", ids);
  if (exec.arguments !== undefined) event.tool_input = exec.arguments;
  Object.assign(event, transient);
  event.downstream_decision_kind = downstream.kind;
  event.downstream_has_value = downstream.hasValue;
  // A post observation is transient: only the terminal result settles the
  // call's final error state.
  event.transient = true;
  return event;
}

function terminalEvent(
  ids: ExecIdentity,
  result: unknown,
): Record<string, unknown> {
  const event = identityEvent("terminal", "tools/result", ids);
  Object.assign(event, transientOf(result));
  const record = recordOf(result);
  // The frozen snapshot keeps isError even when content or value is present.
  event.isError = record !== null && record.isError === true;
  return event;
}

function denialReasonOf(
  reply: Reply,
  ids: ExecIdentity,
  recordGap: (code: string, reason: string, session?: string) => void,
): string | null {
  if (reply.ok !== true) {
    recordGap(
      reply.error_code ?? PLUGIN_TRANSPORT_FAILED,
      "the pre reply was not a success",
      ids.session,
    );
    return null;
  }
  const result = recordOf(reply.result);
  if (result === null) {
    recordGap(PLUGIN_REPLY_UNKNOWN, "the pre reply has no result", ids.session);
    return null;
  }
  if (result.decision === "deny") {
    const reason = nonBlank(result.reason);
    if (reason === null) {
      recordGap(
        PLUGIN_DENY_REASON_MISSING,
        "a denial without a non-blank reason is not effective",
        ids.session,
      );
      return null;
    }
    return reason;
  }
  if (result.decision === "allow" || result.decision === "ask") return null;
  const decisions = result.decisions;
  if (!Array.isArray(decisions)) return null;
  for (const item of decisions) {
    const decision = recordOf(item);
    if (decision === null || decision.allow_execution !== false) continue;
    const payload = recordOf(decision.payload);
    const balance = recordOf(decision.balance);
    const reason = firstString(payload?.message, balance?.reason);
    if (reason !== null) return reason;
  }
  return null;
}

interface Guidance {
  readonly lease: string;
  readonly text: string;
  readonly deliveryId: string | null;
}

function deliveryIdFromLease(lease: string, session: string): string | null {
  const prefix = "dsh-lease:";
  if (!lease.startsWith(prefix)) return null;
  const suffix = `:${session}`;
  if (!lease.endsWith(suffix)) return null;
  const deliveryId = lease.slice(
    prefix.length,
    lease.length - suffix.length,
  );
  return nonBlank(deliveryId);
}

function guidanceOf(reply: Reply): Guidance | null {
  if (reply.ok !== true) return null;
  const result = recordOf(reply.result);
  if (result === null) return null;
  const guidance = recordOf(result.guidance);
  const inject = recordOf(result.inject);
  // Only an unexpired lease issued for this step authorises an injection.
  const lease = firstString(
    result.lease,
    guidance !== null ? guidance.lease : undefined,
    inject !== null ? inject.lease : undefined,
  );
  if (lease === null) return null;
  const deliveryId = firstString(
    result.delivery_id,
    result.deliveryId,
    guidance !== null ? guidance.delivery_id : undefined,
    guidance !== null ? guidance.deliveryId : undefined,
    inject !== null ? inject.delivery_id : undefined,
    inject !== null ? inject.deliveryId : undefined,
  );
  const texts: string[] = [];
  if (Array.isArray(result.additionalContexts)) {
    for (const item of result.additionalContexts) {
      const text = nonBlank(item);
      if (text !== null) texts.push(text);
    }
  }
  for (const nested of [guidance, inject]) {
    const text = nested !== null ? nonBlank(nested.text) : null;
    if (text !== null) texts.push(text);
  }
  const text = texts.join("\n\n").trim();
  if (text.length === 0) return null;
  return { lease, text, deliveryId };
}

function guidanceMessage(guidance: Guidance): Rq4GuidanceMessage {
  // MessageSourceMap declares this source in the host's llm message module;
  // the synthetic guidance is always identifiable and never a human source.
  return Object.freeze({
    id: `${GUIDANCE_SOURCE_KIND}:${guidance.lease}`,
    role: "user" as const,
    content: Object.freeze([
      Object.freeze({ type: "text" as const, text: guidance.text }),
    ]),
    source: Object.freeze({ kind: GUIDANCE_SOURCE_KIND }),
  });
}

/**
 * Return the delivery id of a real `llm/stream` request message that carries
 * an exact leased `rq4-guidance` body for this session/actor/run, else null.
 * Only the synthetic source (or a user-role message with the exact leased id)
 * and the exact injected text qualify.
 */
function visibleGuidanceDeliveryId(
  message: Record<string, unknown>,
  leased: ReadonlyMap<string, LeasedGuidance>,
  session: string,
  actor: string,
  run: string | null,
): string | null {
  const source = recordOf(message.source);
  const sourceKind =
    source !== null
      ? firstString(source.kind, source.type)
      : firstString(message.source);
  const isGuidanceSource = sourceKind === GUIDANCE_SOURCE_KIND;
  if (message.role !== "user" && !isGuidanceSource) return null;
  if (
    sourceKind !== null &&
    sourceKind !== GUIDANCE_SOURCE_KIND &&
    sourceKind !== "user"
  ) {
    return null;
  }
  const id = firstString(message.id, message.messageId, message.message_id);
  if (id === null) return null;
  const idPrefix = `${GUIDANCE_SOURCE_KIND}:`;
  if (!id.startsWith(idPrefix)) return null;
  const lease = id.slice(idPrefix.length);
  if (lease.length === 0) return null;
  const entry = leased.get(leasedGuidanceKey(session, lease));
  if (entry === undefined) return null;
  if (entry.session !== session || entry.actor !== actor) return null;
  if (entry.lease !== lease) return null;
  if (run !== null && entry.run !== run) return null;
  const text = visibleText(message);
  if (text === null || !text.includes(entry.text)) return null;
  return entry.deliveryId;
}

/**
 * Install the five native listeners on ``ctx`` and return one idempotent
 * cleanup plus a read-only view of the session state for diagnostics.
 * Registration is synchronous: the DSH host expects ``apply`` to finish in
 * the same turn.
 */
export function install(
  ctx: Context,
  client: BridgeClientLike,
  deadlineMsOverride?: number,
): DshPluginHandle {
  const requestDeadlineMs =
    (typeof deadlineMsOverride === "number" &&
    Number.isSafeInteger(deadlineMsOverride) &&
    deadlineMsOverride > 0
      ? deadlineMsOverride
      : null) ??
    (typeof client.timeoutMs === "number" &&
    Number.isSafeInteger(client.timeoutMs) &&
    client.timeoutMs > 0
      ? client.timeoutMs
      : null) ??
    positiveInteger(readEnv(process.env, TIMEOUT_ENV)) ??
    REQUEST_DEADLINE_MS;
  const states = new Map<string, SessionState>();
  const runs = new Map<string, string>();
  const channels = new Map<string, SessionChannel>();
  const callPositions = new Map<
    string,
    { readonly turn: string | null; readonly step: string | null }
  >();
  const facts = new Map<
    string,
    { readonly session: string; readonly promise: Promise<Reply> }
  >();
  const deniedCalls = new Map<string, DeniedCall>();
  const leasedGuidance = new Map<string, LeasedGuidance>();
  const pendingVisible = new Map<
    string,
    {
      readonly session: string;
      readonly actor: string;
      readonly callIds: readonly string[];
      readonly guidanceDeliveryIds: readonly string[];
    }
  >();
  const pendingToolVisible = new Map<
    string,
    {
      readonly session: string;
      readonly callIds: readonly string[];
      readonly guidanceDeliveryIds: readonly string[];
    }
  >();
  interface PendingUserMessage {
    readonly msgId: string;
    readonly msgTurn: string | null;
    readonly msgStep: string | null;
    readonly text: string;
    readonly sourceKind: string | null;
    readonly isGuidance: boolean;
    readonly isSystem: boolean;
    readonly isDelegated: boolean;
    readonly msgOrigin: "human" | "system" | "delegated_prompt";
  }
  const pendingUserMessages = new Map<string, PendingUserMessage[]>();
  const forwardsReasoning = readEnv(process.env, REASONING_ENV) === "1";
  // What the model settled in this step, for its first tool call.
  const pendingStep = new Map<
    string,
    {
      readonly session: string;
      readonly reasoning: string | null;
      readonly toolCalls: number;
    }
  >();
  const gaps: DshGap[] = [];
  const disposers: Array<() => void | Promise<void>> = [];
  let closed = false;

  const recordGap = (
    code: string,
    reason: string,
    session?: string,
  ): void => {
    gaps.push(
      session === undefined
        ? { error_code: code, reason }
        : { error_code: code, reason, session },
    );
  };

  const sendFrame = async (
    frame: Frame,
    deadlineMs: number,
  ): Promise<Reply> => {
    try {
      return await client.request(frame, deadlineMs);
    } catch {
      const session =
        typeof frame.scope.session === "string"
          ? frame.scope.session
          : undefined;
      recordGap(
        PLUGIN_TRANSPORT_FAILED,
        "the bridge request threw",
        session,
      );
      return localFailure(PLUGIN_TRANSPORT_FAILED, "bridge request threw");
    }
  };

  const channelFor = (session: string): SessionChannel => {
    let channel = channels.get(session);
    if (channel === undefined) {
      channel = new SessionChannel(sendFrame);
      channels.set(session, channel);
    }
    return channel;
  };

  const bindRun = (session: string, candidate: string | null): string => {
    const bound = runs.get(session);
    if (bound !== undefined) return bound;
    const envRun = readEnv(process.env, RUN_ID_ENV) ?? null;
    const effective = candidate ?? envRun;
    const run = effective ?? session;
    if (effective !== null) runs.set(session, effective);
    return run;
  };

  const stateFor = (session: string): SessionState => {
    let state = states.get(session);
    if (state === undefined) {
      state = {
        seq: 0,
        run: runs.get(session) ?? null,
        actor: null,
        turn: null,
        step: null,
        reason: null,
        parentSession: null,
        origin: null,
        delegatedPromptForwarded: false,
        userSources: [],
        assistantTexts: [],
        usage: [],
      };
      states.set(session, state);
    }
    return state;
  };

  const execIdentity = (exec: unknown): ExecIdentity | null => {
    if (!isRecord(exec)) return null;
    const session = sessionOf(exec);
    if (session === null) return null;
    const actor = actorOf(exec);
    if (actor === null) return null;
    const explicitRun = firstString(exec.runID, exec.runId, exec.run_id);
    const callId = firstString(exec.callId, exec.call_id, exec.id);
    const state = states.get(session);
    const callKey = callId !== null ? `${session}:${callId}` : null;
    const frozen = callKey !== null ? callPositions.get(callKey) : undefined;
    const turn =
      frozen !== undefined
        ? frozen.turn
        : turnOrStepId(exec.turnID, exec.turnId, exec.turn_id, exec.turn, state?.turn ?? null);
    const step =
      frozen !== undefined
        ? frozen.step
        : turnOrStepId(exec.stepID, exec.stepId, exec.step_id, exec.step, state?.step ?? null);
    if (callKey !== null && frozen === undefined) {
      callPositions.set(callKey, { turn, step });
    }
    return {
      session,
      run: bindRun(session, explicitRun),
      actor,
      callId,
      rootCallId: firstString(exec.rootCallId, exec.root_call_id),
      turn,
      step,
      toolName: firstString(exec.name, exec.toolName, exec.tool_name),
      parentSession: parentSessionOf(exec) ?? state?.parentSession ?? null,
      origin: originOf(exec) ?? state?.origin ?? null,
    };
  };

  const dispatch = (
    ids: ExecIdentity,
    event: Record<string, unknown>,
    options: {
      readonly signal?: AbortLike;
      readonly deadlineMs?: number;
    } = {},
  ): Promise<Reply> => {
    const name = firstString(event.name) ?? "event";
    const key = JSON.stringify([
      ids.session,
      ids.run,
      ids.actor,
      name,
      ids.turn,
      ids.step,
      ids.callId,
      ids.rootCallId,
      firstString(event.message_id),
    ]);
    const cached = facts.get(key);
    if (cached !== undefined) return cached.promise;
    const promise = channelFor(ids.session).enqueue(ids, event, options);
    facts.set(key, { session: ids.session, promise });
    return promise;
  };

  const sendUserMessage = (
    sessionId: string,
    state: SessionState,
    item: PendingUserMessage,
    run: string,
    actor: string,
  ): void => {
    const promotedToDelegated =
      !item.isGuidance &&
      !item.isSystem &&
      !item.isDelegated &&
      isSubSession(state.parentSession, state.origin);
    const effectiveDelegated = item.isDelegated || promotedToDelegated;
    const effectiveOrigin = effectiveDelegated
      ? "delegated_prompt"
      : item.msgOrigin;
    const ids: ExecIdentity = {
      session: sessionId,
      run,
      actor,
      callId: null,
      rootCallId: null,
      turn: item.msgTurn,
      step: item.msgStep,
      toolName: null,
      parentSession: state.parentSession,
      origin: effectiveOrigin,
    };
    const eventPayload: Record<string, unknown> = {
      kind: "lifecycle",
      name: "user/message",
      role: "user",
      origin: effectiveOrigin,
      message_origin: effectiveOrigin,
      message_id: item.msgId,
      visible_text: item.text,
      content: item.text,
    };
    if (item.sourceKind !== null) {
      eventPayload.source_kind = item.sourceKind;
    }
    if (effectiveDelegated) {
      eventPayload.is_delegated = true;
      eventPayload.delegated_prompt = item.text;
      state.delegatedPromptForwarded = true;
    }
    if (item.msgTurn !== null) eventPayload.turn_id = item.msgTurn;
    if (state.parentSession !== null) {
      eventPayload.parent_session_id = state.parentSession;
    }
    void dispatch(ids, eventPayload, { deadlineMs: requestDeadlineMs });
  };

  const flushPendingUserMessages = (
    sessionId: string,
    state: SessionState,
    run: string,
    actor: string,
  ): void => {
    const queued = pendingUserMessages.get(sessionId);
    if (queued === undefined || queued.length === 0) return;
    pendingUserMessages.delete(sessionId);
    for (const item of queued) {
      sendUserMessage(sessionId, state, item, run, actor);
    }
  };

  const clearPendingForSession = (session: string): void => {
    for (const [key, entry] of [...pendingVisible]) {
      if (entry.session === session) pendingVisible.delete(key);
    }
    for (const [key, entry] of [...pendingToolVisible]) {
      if (entry.session === session) pendingToolVisible.delete(key);
    }
    for (const [key, entry] of [...pendingStep]) {
      if (entry.session === session) pendingStep.delete(key);
    }
  };

  // The native `llm/stream(options, next)` waterfall carries the real request
  // messages after `next()` succeeds.  It is strictly read-only: the host
  // stream is returned untouched and never inspected.
  const observeLlmStream = (options: unknown): void => {
    if (!isRecord(options)) return;
    const signal = recordOf(options.signal);
    if (signal !== null && signal.aborted === true) return;
    const session = sessionOf(options);
    if (session === null) return;
    // The real host llm/stream options carry only sessionId, signal, messages,
    // toolHistory, header.config and tools.  The actor therefore comes from
    // the session's unique state; an explicit actor that conflicts with that
    // state is rejected, and a missing session identity is never attributed.
    const state = states.get(session);
    const stateActor = state !== undefined ? state.actor : null;
    if (stateActor === null) return;
    const explicitActor = actorOf(options);
    if (explicitActor !== null && explicitActor !== stateActor) return;
    const actor = stateActor;
    const messages = Array.isArray(options.messages) ? options.messages : null;
    if (messages === null) return;
    const explicitRun = firstString(options.runID, options.runId, options.run_id);
    const run = explicitRun ?? runs.get(session) ?? null;
    const matched: string[] = [];
    const seen = new Set<string>();
    const matchedGuidance: string[] = [];
    const seenGuidance = new Set<string>();
    for (const raw of messages) {
      const message = recordOf(raw);
      if (message === null) continue;
      const callId = toolResultCallId(message);
      if (callId !== null && !seen.has(callId)) {
        const entry = deniedCalls.get(deniedCallKey(session, callId));
        if (
          entry !== undefined &&
          entry.session === session &&
          entry.actor === actor &&
          (run === null || entry.run === run) &&
          toolResultCarriesReason(message, entry.reason)
        ) {
          seen.add(callId);
          matched.push(callId);
        }
      }
      const guidanceDeliveryId = visibleGuidanceDeliveryId(
        message,
        leasedGuidance,
        session,
        actor,
        run,
      );
      if (
        guidanceDeliveryId !== null &&
        !seenGuidance.has(guidanceDeliveryId)
      ) {
        seenGuidance.add(guidanceDeliveryId);
        matchedGuidance.push(guidanceDeliveryId);
      }
    }
    pendingVisible.set(pendingKey(session, actor), {
      session,
      actor,
      callIds: matched,
      guidanceDeliveryIds: matchedGuidance,
    });
  };

  const llmStream = (options: unknown, next: () => unknown): unknown => {
    // Every request boundary supersedes any earlier visibility match, so a
    // failed or unrelated request never leaves a stale match to be reused.
    if (isRecord(options)) {
      const session = sessionOf(options);
      if (session !== null) clearPendingForSession(session);
    }
    let stream: unknown;
    try {
      stream = next();
    } catch (error) {
      // A failed native request propagates unchanged and confirms nothing.
      throw error;
    }
    try {
      observeLlmStream(options);
    } catch {
      // Observation must never disturb the host request or its stream.
    }
    return stream;
  };

  const pre = async (
    exec: ToolExecution,
    next: () => Promise<PreToolDecision>,
  ): Promise<PreToolDecision> => {
    // The downstream decision runs exactly once.  Its rejection propagates
    // untouched; the bridge is never consulted for a call the host already
    // asked about or denied.
    const decision = await next();
    if (!isRecord(decision) || decision.kind !== "allow") return decision;
    const ids = execIdentity(exec);
    if (ids === null) return decision;
    if (exec.signal?.aborted === true) return decision;
    const execRecord = recordOf(exec) ?? {};
    const deferredKey = pendingKey(ids.session, ids.actor);
    const deferred = pendingToolVisible.get(deferredKey);
    let visibleDeniedCallIds: string[] = [];
    let visibleGuidanceDeliveryIds: string[] = [];
    if (deferred !== undefined) {
      pendingToolVisible.delete(deferredKey);
      visibleDeniedCallIds = [...deferred.callIds];
      visibleGuidanceDeliveryIds = [...deferred.guidanceDeliveryIds];
    }
    const event = preEvent(
      execRecord,
      ids,
      visibleDeniedCallIds,
      visibleGuidanceDeliveryIds,
    );
    const settled = pendingStep.get(deferredKey);
    if (settled !== undefined) {
      pendingStep.delete(deferredKey);
      event.step_tool_calls = settled.toolCalls;
      if (settled.reasoning !== null) event.reasoning = settled.reasoning;
    }
    const reply = await dispatch(
      ids,
      event,
      { signal: exec.signal, deadlineMs: requestDeadlineMs },
    );
    const reason = denialReasonOf(reply, ids, recordGap);
    if (reason === null) return decision;
    if (ids.callId !== null) {
      deniedCalls.set(deniedCallKey(ids.session, ids.callId), {
        session: ids.session,
        run: ids.run,
        actor: ids.actor,
        callId: ids.callId,
        reason,
      });
    }
    return { kind: "deny", reason };
  };

  const post = async (
    exec: ToolExecution,
    result: Readonly<ToolExecutionResult>,
    next: () => Promise<PostToolDecision>,
  ): Promise<PostToolDecision> => {
    // Capture the independent result argument synchronously; only this
    // transient is recorded, never a success derived from the call view.
    const transient = transientOf(result);
    const ids = execIdentity(exec);
    const decision = await next();
    const downstreamHasValue = Object.prototype.hasOwnProperty.call(
      decision,
      "value",
    );
    const canAcceptContentReplace =
      decision.kind === "accept" && !downstreamHasValue;
    let reply: Reply | null = null;
    if (ids !== null) {
      const execRecord = recordOf(exec) ?? {};
      reply = await dispatch(
        ids,
        postEvent(execRecord, transient, ids, {
          kind: decision.kind,
          hasValue: downstreamHasValue,
        }),
        { deadlineMs: requestDeadlineMs },
      );
    }
    if (
      canAcceptContentReplace &&
      reply !== null &&
      reply.ok === true
    ) {
      const res = recordOf(reply.result);
      const replacement = nonBlank(res?.replacement_content);
      if (replacement !== null) {
        return {
          kind: "accept",
          content: [{ type: "text", text: replacement }],
          ...(decision.additionalContexts !== undefined
            ? { additionalContexts: decision.additionalContexts }
            : {}),
        };
      }
    }
    // accept/block, contexts and error are returned by identity.
    return decision;
  };

  const terminal = (
    exec: Readonly<ToolExecution>,
    result: Readonly<ToolExecutionResult>,
  ): undefined => {
    const ids = execIdentity(exec);
    if (ids === null) {
      const execRecord = recordOf(exec);
      recordGap(
        PLUGIN_TERMINAL_UNKNOWN,
        "a terminal snapshot needs an agent identity",
        execRecord !== null ? sessionOf(execRecord) ?? undefined : undefined,
      );
      return undefined;
    }
    const record = recordOf(result);
    if (record === null || typeof record.isError !== "boolean") {
      // An unknown outcome is a gap, never a synthetic success.
      recordGap(
        PLUGIN_TERMINAL_UNKNOWN,
        "a terminal snapshot needs a boolean isError",
        ids.session,
      );
      return undefined;
    }
    // The snapshot is cloned here, synchronously, before the queued write.
    const event = terminalEvent(ids, result);
    const promise = dispatch(
      ids,
      event,
      { deadlineMs: requestDeadlineMs },
    );
    void promise.then((reply) => {
      if (reply.ok !== true) {
        recordGap(
          PLUGIN_TERMINAL_REJECTED,
          reply.error_code ?? "the terminal fact was rejected",
          ids.session,
        );
      }
    });
    return undefined;
  };

  const preStep = async (
    input: PreStepInput,
    next: () => Promise<PreStepDecision>,
  ): Promise<PreStepDecision> => {
    // The downstream decision runs first and its rejection propagates.
    const decision = await next();
    if (!isRecord(decision) || decision.kind !== "enter") return decision;
    if (!isRecord(input)) return decision;
    const session = sessionOf(input);
    if (session === null) return decision;
    const actor = actorOf(input);
    if (actor === null) return decision;
    const rawSignal = input.signal;
    const signal: AbortLike | undefined =
      typeof rawSignal === "object" &&
      rawSignal !== null &&
      !Array.isArray(rawSignal)
        ? (rawSignal as AbortLike)
        : undefined;
    if (signal?.aborted === true) return decision;
    const explicitRun = firstString(input.runID, input.runId, input.run_id);
    const state = stateFor(session);
    const boundRun = bindRun(session, explicitRun);
    state.run = boundRun;
    state.actor = actor;
    const parentSession = parentSessionOf(input);
    if (parentSession !== null) state.parentSession = parentSession;
    const origin = originOf(input);
    if (origin !== null) state.origin = origin;
    flushPendingUserMessages(session, state, boundRun, actor);
    const turn =
      turnOrStepId(input.turn, input.turnID, input.turnId, state.turn);
    const step = turnOrStepId(input.step, input.stepID, input.stepId);
    if (step !== null) state.step = step;
    if (turn !== null) state.turn = turn;
    const ids: ExecIdentity = {
      session,
      run: boundRun,
      actor,
      callId: null,
      rootCallId: null,
      turn,
      step,
      toolName: null,
      parentSession: state.parentSession,
      origin: state.origin,
    };
    const messages = Array.isArray(decision.messages)
      ? decision.messages
      : Array.isArray(input.messages)
        ? input.messages
        : [];
    const event: Record<string, unknown> = {
      kind: "lifecycle",
      name: "agent/pre-step",
      message_count: messages.length,
    };
    if (turn !== null) event.turn_id = turn;
    if (step !== null) event.step_id = step;
    if (state.parentSession !== null) {
      event.parent_session_id = state.parentSession;
    }
    if (state.origin !== null) event.origin = state.origin;
    const last = messages.length > 0 ? recordOf(messages[messages.length - 1]) : null;
    const lastRole = last !== null ? firstString(last.role) : null;
    if (lastRole !== null) event.last_role = lastRole;
    if (
      isSubSession(state.parentSession, state.origin) &&
      !state.delegatedPromptForwarded
    ) {
      const delegated = extractDelegatedPrompt(messages);
      if (delegated !== null) {
        event.delegated_prompt = delegated.text;
        event.is_delegated = true;
        event.message_origin = "delegated_prompt";
        if (delegated.messageId !== null) {
          event.delegated_message_id = delegated.messageId;
        }
        if (delegated.sourceKind !== null) {
          event.delegated_source_kind = delegated.sourceKind;
        }
        state.delegatedPromptForwarded = true;
      }
    }
    // Visibility is confirmed only by the native llm/stream request boundary
    // and reported on the session's subsequent assistant/message event.
    // The queued write waits behind every earlier terminal fact of this
    // session, so guidance cannot overtake a pending snapshot.
    const reply = await dispatch(ids, event, {
      signal,
      deadlineMs: requestDeadlineMs,
    });
    if (reply.ok !== true) {
      recordGap(
        reply.error_code ?? PLUGIN_TRANSPORT_FAILED,
        "the pre-step query was not a success",
        session,
      );
      return decision;
    }
    const guidance = guidanceOf(reply);
    if (guidance === null) return decision;
    const base = Array.isArray(decision.messages)
      ? decision.messages
      : Array.isArray(input.messages)
        ? input.messages
        : [];
    const deliveryId =
      guidance.deliveryId ?? deliveryIdFromLease(guidance.lease, session);
    if (deliveryId !== null) {
      leasedGuidance.set(leasedGuidanceKey(session, guidance.lease), {
        session,
        run: ids.run,
        actor: ids.actor,
        lease: guidance.lease,
        deliveryId,
        text: guidance.text,
      });
    }
    // All downstream fields, including startsRequestSeries, survive.
    return {
      ...decision,
      messages: [...base, guidanceMessage(guidance)],
    };
  };

  const settleTurn = (
    session: string,
    state: SessionState,
    turn: string | null,
    reason: string | null,
  ): void => {
    if (turn === null) {
      recordGap(
        PLUGIN_LIFECYCLE_UNATTRIBUTED,
        "turn/end carries no turn",
        session,
      );
      return;
    }
    if (state.actor === null) {
      recordGap(
        PLUGIN_LIFECYCLE_UNATTRIBUTED,
        "turn/end has no actor binding",
        session,
      );
      return;
    }
    const ids: ExecIdentity = {
      session,
      run: state.run ?? bindRun(session, null),
      actor: state.actor,
      callId: null,
      rootCallId: null,
      turn,
      step: null,
      toolName: null,
      parentSession: state.parentSession,
      origin: state.origin,
    };
    const event: Record<string, unknown> = {
      kind: "lifecycle",
      name: "agent/turn-end",
      turn_id: turn,
    };
    if (reason !== null) event.reason = reason;
    const promise = dispatch(ids, event, {
      deadlineMs: requestDeadlineMs,
    });
    void promise.then((reply) => {
      if (reply.ok !== true) {
        recordGap(
          PLUGIN_LIFECYCLE_UNATTRIBUTED,
          reply.error_code ?? "the turn-end fact was rejected",
          session,
        );
      }
    });
  };

  const disposeSession = (session: string): void => {
    states.delete(session);
    channels.delete(session);
    clearPendingForSession(session);
    const prefix = `${session}:`;
    for (const key of [...callPositions.keys()]) {
      if (key.startsWith(prefix)) callPositions.delete(key);
    }
    for (const [key, entry] of [...facts]) {
      if (entry.session === session) facts.delete(key);
    }
    for (const [key, entry] of [...deniedCalls]) {
      if (entry.session === session) deniedCalls.delete(key);
    }
    for (const [key, entry] of [...leasedGuidance]) {
      if (entry.session === session) leasedGuidance.delete(key);
    }
    pendingUserMessages.delete(session);
  };

  const onSessionEvent = (session: unknown, event: unknown): void => {
    const eventRecord = recordOf(event);
    if (eventRecord === null) return;
    const type = firstString(
      eventRecord.type,
      eventRecord.event,
      eventRecord.name,
    );
    if (type === null) return;
    const sessionRecord = recordOf(session);
    // The session argument names itself with `id`; an exec's `id` remains a
    // call id, so this fallback is scoped to the session/event listener.
    const sessionId =
      sessionRecord !== null
        ? sessionOf(sessionRecord) ?? nonBlank(sessionRecord.id)
        : nonBlank(session);
    if (sessionId === null) return;
    if (type === "disposed") {
      // Local resources only: the runner owns the real end.
      disposeSession(sessionId);
      return;
    }
    const state = stateFor(sessionId);
    const seq = eventRecord.seq;
    if (typeof seq === "number") {
      if (!Number.isSafeInteger(seq) || seq <= state.seq) return;
      state.seq = seq;
    }
    const data = recordOf(eventRecord.data) ?? {};
    const explicitRun = firstString(
      data.run,
      data.runID,
      data.run_id,
      sessionRecord !== null ? sessionRecord.runID : undefined,
      sessionRecord !== null ? sessionRecord.run : undefined,
    );
    if (explicitRun !== null) {
      state.run = bindRun(sessionId, explicitRun);
    }
    const sessionActor =
      sessionRecord !== null ? actorOf(sessionRecord) : null;
    if (sessionActor !== null) state.actor = sessionActor;
    const sessionParent = parentSessionOf(sessionRecord);
    if (sessionParent !== null) state.parentSession = sessionParent;
    const sessionOrigin = originOf(sessionRecord);
    if (sessionOrigin !== null) state.origin = sessionOrigin;
    const dataParent = parentSessionOf(data);
    if (dataParent !== null) state.parentSession = dataParent;
    const dataOrigin = originOf(data);
    if (dataOrigin !== null) state.origin = dataOrigin;
    const dataActor = actorOf(data);
    if (dataActor !== null) state.actor = dataActor;
    if (state.actor !== null) {
      flushPendingUserMessages(
        sessionId,
        state,
        state.run ?? bindRun(sessionId, null),
        state.actor,
      );
    }
    if (
      type !== "assistant/message" &&
      type !== "assistant/attempt" &&
      type.startsWith("assistant/") &&
      /(error|cancel|abort|fail)/i.test(type)
    ) {
      clearPendingForSession(sessionId);
      return;
    }
    switch (type) {
      case "turn/start": {
        const turn = turnOrStepId(data.turn, data.turnID, data.turnId);
        if (turn !== null) state.turn = turn;
        state.step = null;
        clearPendingForSession(sessionId);
        return;
      }
      case "step/start": {
        const turn = turnOrStepId(data.turn, data.turnID, data.turnId);
        if (turn !== null) state.turn = turn;
        const step = turnOrStepId(
          data.step,
          data.stepID,
          data.stepId,
          data.id,
        );
        if (step !== null) state.step = step;
        for (const [key, entry] of [...pendingStep]) {
          if (entry.session === sessionId) pendingStep.delete(key);
        }
        return;
      }
      case "user/message": {
        // The host's real source is preserved exactly; a missing source
        // stays missing instead of being invented.
        state.userSources.push(
          data.source === undefined ? null : data.source,
        );
        const text = visibleText(data);
        if (text !== null) {
          const sourceKind = messageSourceKind(data);
          const msgTurn = turnOrStepId(
            data.turn,
            data.turnID,
            data.turnId,
            state.turn,
          );
          if (msgTurn !== null) state.turn = msgTurn;
          const msgId =
            firstString(data.id, data.messageId, data.message_id) ??
            `user-${state.seq || 0}-${state.userSources.length}`;
          const isGuidance =
            msgId.startsWith(`${GUIDANCE_SOURCE_KIND}:`) ||
            sourceKind === GUIDANCE_SOURCE_KIND;
          const isSystem =
            isSystemReminderText(text) || isNonDelegatedSourceKind(sourceKind);
          const isDelegated =
            !isGuidance &&
            !isSystem &&
            (isDelegatedSourceKind(sourceKind) ||
              isSubSession(state.parentSession, state.origin));
          const isHumanSource =
            !isGuidance &&
            !isSystem &&
            !isDelegated &&
            (data.source === undefined ||
              data.source === null ||
              sourceKind === "user");
          const msgOrigin: "human" | "system" | "delegated_prompt" =
            isDelegated ? "delegated_prompt" : isHumanSource ? "human" : "system";
          const item: PendingUserMessage = {
            msgId,
            msgTurn,
            msgStep: state.step,
            text,
            sourceKind,
            isGuidance,
            isSystem,
            isDelegated,
            msgOrigin,
          };
          if (state.actor === null) {
            const queue = pendingUserMessages.get(sessionId);
            if (queue !== undefined) queue.push(item);
            else pendingUserMessages.set(sessionId, [item]);
          } else {
            sendUserMessage(
              sessionId,
              state,
              item,
              state.run ?? bindRun(sessionId, null),
              state.actor,
            );
          }
        }
        return;
      }
      case "assistant/message": {
        const text = visibleText(data);
        const failed = assistantMessageFailed(data);
        const visibilityKey =
          state.actor !== null ? pendingKey(sessionId, state.actor) : null;
        if (visibilityKey !== null) {
          const toolCalls = failed ? 0 : countToolCallBlocks(data);
          if (toolCalls > 0) {
            pendingStep.set(visibilityKey, {
              session: sessionId,
              reasoning: forwardsReasoning ? reasoningText(data) : null,
              toolCalls,
            });
          } else {
            pendingStep.delete(visibilityKey);
          }
        }
        let visibleDeniedCallIds: string[] = [];
        let visibleGuidanceDeliveryIds: string[] = [];
        if (visibilityKey !== null) {
          const pending = pendingVisible.get(visibilityKey);
          if (failed) {
            pendingVisible.delete(visibilityKey);
            pendingToolVisible.delete(visibilityKey);
          } else if (text !== null) {
            pendingToolVisible.delete(visibilityKey);
            if (pending !== undefined) {
              pendingVisible.delete(visibilityKey);
              visibleDeniedCallIds = [...pending.callIds];
              visibleGuidanceDeliveryIds = [
                ...pending.guidanceDeliveryIds,
              ];
            }
          } else if (countToolCallBlocks(data) > 0) {
            pendingVisible.delete(visibilityKey);
            if (pending !== undefined) {
              pendingToolVisible.set(visibilityKey, {
                session: sessionId,
                callIds: [...pending.callIds],
                guidanceDeliveryIds: [
                  ...pending.guidanceDeliveryIds,
                ],
              });
            } else {
              pendingToolVisible.delete(visibilityKey);
            }
          } else {
            pendingVisible.delete(visibilityKey);
            pendingToolVisible.delete(visibilityKey);
          }
        }
        if (text !== null) {
          state.assistantTexts.push(text);
          const msgTurn = turnOrStepId(
            data.turn,
            data.turnID,
            data.turnId,
            state.turn,
          );
          if (msgTurn !== null) state.turn = msgTurn;
          const msgId =
            firstString(data.id, data.messageId, data.message_id) ??
            `ast-${state.seq || 0}-${state.assistantTexts.length}`;
          const ids: ExecIdentity = {
            session: sessionId,
            run: state.run ?? bindRun(sessionId, null),
            actor: state.actor ?? "main",
            callId: null,
            rootCallId: null,
            turn: msgTurn,
            step: state.step,
            toolName: null,
            parentSession: state.parentSession,
            origin: state.origin,
          };
          const eventPayload: Record<string, unknown> = {
            kind: "lifecycle",
            name: "assistant/message",
            role: "assistant",
            origin: "assistant",
            message_id: msgId,
            visible_text: text,
            content: text,
          };
          if (msgTurn !== null) eventPayload.turn_id = msgTurn;
          if (state.parentSession !== null) {
            eventPayload.parent_session_id = state.parentSession;
          }
          if (visibleDeniedCallIds.length > 0) {
            eventPayload.visible_denied_call_ids = visibleDeniedCallIds;
          }
          if (visibleGuidanceDeliveryIds.length > 0) {
            eventPayload.visible_guidance_delivery_ids =
              visibleGuidanceDeliveryIds;
          }
          void dispatch(ids, eventPayload, { deadlineMs: requestDeadlineMs });
        }
        return;
      }
      case "assistant/attempt": {
        // Attempts are usage only; their text never becomes visible.
        if (data.usage !== undefined) {
          state.usage.push(data.usage);
        } else if (Array.isArray(data.stream)) {
          for (let idx = data.stream.length - 1; idx >= 0; idx -= 1) {
            const entry = recordOf(data.stream[idx]);
            if (entry !== null && entry.usage !== undefined) {
              state.usage.push(entry.usage);
              break;
            }
          }
        } else {
          const stream = recordOf(data.stream);
          if (stream !== null && stream.usage !== undefined) {
            state.usage.push(stream.usage);
          }
        }
        return;
      }
      case "turn/end": {
        const turn =
          turnOrStepId(data.turn, data.turnID, data.turnId) ?? state.turn;
        if (turn !== null) state.turn = turn;
        const reasonObj = recordOf(data.reason);
        const reason = firstString(
          data.reason,
          reasonObj !== null ? reasonObj.kind : undefined,
        );
        if (reason !== null) state.reason = reason;
        clearPendingForSession(sessionId);
        settleTurn(sessionId, state, turn, reason);
        return;
      }
      case "turn-stopping": {
        // An intent to stop is never the end of the turn.
        return;
      }
      default:
        return;
    }
  };

  const cleanup: Cleanup = async () => {
    if (closed) return;
    closed = true;
    for (let index = disposers.length - 1; index >= 0; index -= 1) {
      try {
        await disposers[index]();
      } catch {
        // Keep unwinding so one bad dispose cannot strand the rest.
      }
    }
    states.clear();
    runs.clear();
    channels.clear();
    callPositions.clear();
    facts.clear();
    deniedCalls.clear();
    leasedGuidance.clear();
    pendingVisible.clear();
    pendingToolVisible.clear();
    pendingStep.clear();
    pendingUserMessages.clear();
    try {
      await client.close();
    } catch {
      // The host-native route continues regardless of a failed close.
    }
  };

  const register = (
    name: DshPluginEventName,
    handler: (...args: any[]) => unknown,
  ): void => {
    const registration = ctx.on(name, handler);
    if (
      registration !== undefined &&
      registration !== null &&
      typeof registration.dispose === "function"
    ) {
      disposers.push(() => registration.dispose());
    }
  };

  try {
    register("tools/pre-execute", pre);
    register("tools/post-execute", post);
    register("tools/result", terminal);
    register("agent/pre-step", preStep);
    register("llm/stream", llmStream);
    register("session/event", onSessionEvent);
  } catch (error) {
    void cleanup();
    throw error;
  }

  return {
    cleanup,
    gaps,
    snapshot: (sessionId: string): DshSessionSnapshot | null => {
      const state = states.get(sessionId);
      if (state === undefined) return null;
      return {
        seq: state.seq,
        run: state.run ?? runs.get(sessionId) ?? null,
        actor: state.actor,
        turn: state.turn,
        step: state.step,
        reason: state.reason,
        userSources: [...state.userSources],
        assistantTexts: [...state.assistantTexts],
        usage: [...state.usage],
      };
    },
  };
}

/**
 * The DSH host entry point.  A missing, relative or unusable interpreter
 * refuses only the experiment cell; the host keeps its native permission and
 * this function still returns normally.
 */
export function apply(ctx: Context): void {
  const bypass = readEnv(process.env, "TOKENGUARD_BYPASS")?.toLowerCase() ?? "";
  if (
    ["1", "true", "yes", "on"].includes(bypass) ||
    process.env.TOKENGUARD_ROLE === "semantic_judge" ||
    Number(process.env.TOKENGUARD_JUDGE_DEPTH) >= 1
  ) {
    return;
  }

  let client: BridgeClient;
  let options: ClientOptions;
  try {
    options = clientOptionsFromEnv();
    client = new BridgeClient(options);
  } catch (error) {
    if (error instanceof BridgeClientConfigError) return;
    throw error;
  }
  const handle = install(ctx, client, options.timeoutMs);
  const ctxEffect = (
    ctx as { effect?: (fn: () => () => void) => unknown }
  ).effect;
  if (typeof ctxEffect === "function") {
    ctxEffect(() => () => {
      void handle.cleanup();
    });
  }
  process.once("beforeExit", () => {
    void handle.cleanup();
  });
}

export default {
  id: DSH_PLUGIN_ID,
  apply,
};
