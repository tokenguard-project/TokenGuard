// OpenCode V2.1.2 native plugin: one host-shaped hook module over the shared
// generation-aware BridgeClient (C39/C40).
//
// The host's module contract is the default export `{ id, setup }`; the real
// work lives in the exported `install`, so tests can inject a minimal Context
// and a fake client without importing any host-private module.  Every callback
// is `(event) => Promise<void>`: a decision is expressed by mutating the
// original event object in place, never by returning a replacement payload.
//
// The plugin subscribes to the six slash-separated V2 domain hooks, awaits each
// registration, and tears them down in reverse order plus `client.close()` on
// load failure and on normal uninstall.  There is no native `session/end`
// registration: idle is observed, never finished, and the runner settles the
// final accounting.

import { fileURLToPath } from "node:url";

import { BridgeClient, BridgeClientConfigError } from "../bridge_client";
import type { Frame, Reply } from "../bridge_client";

export const OPENCODE_V2_EVENTS = [
  "permission/evaluate",
  "tool/execute.before",
  "tool/execute.after",
  "session/context",
  "session/prompt",
  "session/end",
] as const;

export type OpenCodeV2EventName = (typeof OPENCODE_V2_EVENTS)[number];

const HOST = "opencode";
const MODULE = "src.harness.opencode_v2_bridge" as const;
const PYTHON_BIN_ENV = "RQ4_PYTHON_BIN";
const TIMEOUT_ENV = "RQ4_BRIDGE_TIMEOUT_MS";
const REPO_ROOT_ENV = "RQ4_REPO_ROOT";
const DEFAULT_TIMEOUT_MS = 4000;
const REQUEST_DEADLINE_MS = 4000;

/** A host-owned message object; the plugin never fabricates one itself. */
export type Message = unknown;
export type MakeUser = (text: string) => Message;
export type Cleanup = () => Promise<void>;

export interface HookRegistration {
  dispose(): void | Promise<void>;
}

/** The per-domain hook surface the host hands to `setup`. */
export interface DomainHook {
  hook<E>(
    name: string,
    handler: (event: E) => Promise<void>,
  ): HookRegistration | Promise<HookRegistration>;
}

export interface Context {
  readonly tool: DomainHook;
  readonly permission: DomainHook;
  readonly session: DomainHook;
  /** An approved factory, if the host exposes one; otherwise absent. */
  readonly messages?: { readonly user?: MakeUser };
  readonly makeUser?: MakeUser;
}

/** The structural slice of the shared BridgeClient the plugin relies on. */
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
}

export interface ToolExecuteBeforeInput {
  readonly sessionID?: string;
  readonly agent?: string;
  readonly messageID?: string;
  readonly id?: string;
  readonly tool?: string;
  readonly input?: unknown;
}

export interface ToolExecuteAfterInput {
  readonly sessionID?: string;
  readonly agent?: string;
  readonly messageID?: string;
  readonly id?: string;
  readonly tool?: string;
  readonly status?: string;
  readonly result?: {
    readonly content?: unknown;
    readonly output?: unknown;
    readonly metadata?: unknown;
  } | null;
  readonly error?: { readonly message?: string } | null;
}

export interface PermissionEvaluateInput {
  readonly sessionID?: string;
  readonly agent?: string;
  readonly messageID?: string;
  readonly id?: string;
  effect?: string;
  message?: string;
  readonly action?: unknown;
  readonly resources?: unknown;
  readonly source?: {
    readonly type?: string;
    readonly messageID?: string;
    readonly id?: string;
    readonly [key: string]: unknown;
  } | null;
}

export interface SessionPromptInput {
  readonly sessionID?: string;
  readonly agent?: string;
  readonly messageID?: string;
  readonly prompt?: { readonly text?: string } | null;
  readonly files?: unknown;
  readonly agents?: unknown;
  readonly skills?: unknown;
  readonly delivery?: unknown;
}

export interface SessionContextInput {
  readonly sessionID?: string;
  readonly agent?: string;
  readonly messageID?: string;
  readonly messages?: Message[];
}

export interface SessionObserveInput {
  readonly sessionID?: string;
  readonly messageID?: string;
  readonly type?: string;
  readonly role?: string;
  readonly status?: unknown;
  readonly message?: { readonly role?: string } | null;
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
    return fileURLToPath(new URL("../../../", import.meta.url));
  } catch {
    return process.cwd();
  }
}

// The interpreter is one absolute path, never word-split: a path such as
// "C:/Program Files/Python/python.exe" reaches spawn as a single command.
export function clientOptionsFromEnv(
  env: Record<string, string | undefined> = process.env,
): ClientOptions {
  const rawPython = env[PYTHON_BIN_ENV];
  const python = typeof rawPython === "string" ? rawPython : "";
  const root = readEnv(env, REPO_ROOT_ENV) ?? repoRoot();
  const timeoutMs =
    positiveInteger(readEnv(env, TIMEOUT_ENV)) ?? DEFAULT_TIMEOUT_MS;
  return { python, root, module: MODULE, timeoutMs };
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

function scopeFor(
  sessionID: string,
  agent: string | null,
): Record<string, unknown> {
  const scope: Record<string, unknown> = {
    host: HOST,
    run: sessionID,
    session: sessionID,
    generation: 0,
  };
  if (agent !== null) scope.actor = agent;
  return scope;
}

function readMakeUser(ctx: Context): MakeUser | undefined {
  const factory = ctx.messages?.user;
  if (typeof factory === "function") return factory;
  if (typeof ctx.makeUser === "function") return ctx.makeUser;
  return undefined;
}

function toolOutput(event: ToolExecuteAfterInput): Record<string, unknown> {
  // Explicit field mapping preserves the host's original value types; a
  // missing field is simply absent, never stringified and never invented.
  const mapped: Record<string, unknown> = {};
  const result = isRecord(event.result) ? event.result : null;
  if (result === null) return mapped;
  if (result.content !== undefined) mapped.content = result.content;
  if (result.output !== undefined) mapped.output = result.output;
  if (result.metadata !== undefined) mapped.metadata = result.metadata;
  return mapped;
}

/**
 * Register the six V2 domain hooks on ``ctx`` and return one idempotent
 * cleanup.  A load failure disposes whatever was already registered in
 * reverse and closes the client before it surfaces.
 */
export async function install(
  ctx: Context,
  client: BridgeClientLike,
  makeUserArg?: MakeUser,
  deadlineMsOverride?: number,
): Promise<Cleanup> {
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
  const makeUser: MakeUser | undefined =
    typeof makeUserArg === "function" ? makeUserArg : undefined;
  const seqBySession = new Map<string, number>();
  const ctxSeqBySession = new Map<string, number>();
  const openCalls = new Map<string, Set<string>>();
  const callAgents = new Map<string, Set<string>>();
  const injected = new Set<string>();
  const lastRole = new Map<string, string>();
  const pendingAssistantMessages = new Map<
    string,
    Array<{ readonly message_id: string; readonly text: string }>
  >();
  const seenAssistantMsgKeys = new Set<string>();
  const disposers: Array<() => Promise<void>> = [];
  let closed = false;

  const extractAssistantVisible = (
    event: SessionObserveInput,
  ): { readonly message_id: string | null; readonly text: string } | null => {
    const rec = event as Record<string, unknown>;
    const props = isRecord(rec.properties) ? rec.properties : null;
    const part = isRecord(rec.part)
      ? rec.part
      : props !== null && isRecord(props.part)
        ? props.part
        : null;
    const msgObj = isRecord(rec.message)
      ? rec.message
      : props !== null && isRecord(props.info)
        ? props.info
        : null;
    const role = firstString(
      rec.role,
      msgObj !== null ? msgObj.role : undefined,
      part !== null ? part.role : undefined,
    );
    const type = firstString(rec.type);
    const isAssistant =
      role === "assistant" ||
      type === "message.assistant" ||
      (part !== null && part.type === "text" && role !== "user");
    if (!isAssistant) return null;
    if (part !== null && part.type === "reasoning") return null;
    const messageID = firstString(
      rec.messageID,
      part !== null ? part.messageID : undefined,
      msgObj !== null ? msgObj.id : undefined,
    );
    const direct = firstString(
      rec.text,
      part !== null && part.type === "text" ? part.text : undefined,
      msgObj !== null ? msgObj.text : undefined,
    );
    if (direct !== null) return { message_id: messageID, text: direct };
    const content =
      rec.content ??
      (msgObj !== null ? msgObj.content : undefined) ??
      rec.parts;
    if (Array.isArray(content)) {
      const texts: string[] = [];
      for (const item of content) {
        if (isRecord(item) && item.type === "text") {
          const text = nonBlank(item.text);
          if (text !== null) texts.push(text);
        }
      }
      const joined = texts.join("\n").trim();
      if (joined.length > 0) return { message_id: messageID, text: joined };
    }
    return null;
  };

  const buildFallbackUserMessage = (
    messages: Message[],
    text: string,
    sessionID: string,
    agent: string | null,
  ): Message | null => {
    if (messages.length === 0) return null;
    const first = messages[0];
    if (!isRecord(first) || !isRecord(first.info)) return null;
    const msgId = `rq4-inject-${Date.now()}-${messages.length}`;
    return {
      info: {
        id: msgId,
        sessionID,
        role: "user",
        time: { created: Date.now() },
        ...(agent !== null ? { agent } : {}),
      },
      parts: [{ id: `${msgId}-p0`, sessionID, messageID: msgId, type: "text", text }],
    };
  };

  const send = async (frame: Frame): Promise<Reply> => {
    try {
      return await client.request(frame, requestDeadlineMs);
    } catch {
      // A local transport failure never fabricates a decision; the caller
      // treats it exactly like an ``ok:false`` reply.
      return {
        v: 2,
        epoch: 0,
        request_id: "",
        ok: false,
        error_code: "BRIDGE_TRANSPORT_FAILED",
        error: "request threw",
      };
    }
  };

  const buildFrame = (
    eventName: OpenCodeV2EventName,
    sessionID: string,
    agent: string | null,
    identity: string,
    event: Record<string, unknown>,
  ): Frame => {
    const seq = (seqBySession.get(sessionID) ?? 0) + 1;
    seqBySession.set(sessionID, seq);
    return {
      seq,
      event_id: `${HOST}:${sessionID}:${eventName}:${identity}`,
      scope: scopeFor(sessionID, agent),
      event,
    };
  };

  const finishTurn = (sessionID: string): void => {
    openCalls.delete(sessionID);
    ctxSeqBySession.delete(sessionID);
    pendingAssistantMessages.delete(sessionID);
    const prefix = `${sessionID}|`;
    for (const key of [...callAgents.keys()]) {
      if (key.startsWith(prefix)) callAgents.delete(key);
    }
    for (const key of [...injected]) {
      if (key.startsWith(prefix)) injected.delete(key);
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
    try {
      await client.close();
    } catch {
      // The host-native route continues regardless of a failed close.
    }
  };

  async function register<E>(
    domain: DomainHook,
    name: string,
    handler: (event: E) => Promise<void>,
  ): Promise<void> {
    const registration = await domain.hook<E>(name, handler);
    disposers.push(async () => {
      await registration.dispose();
    });
  }

  const beforeHandler = async (
    event: ToolExecuteBeforeInput,
  ): Promise<void> => {
    const sessionID = nonBlank(event.sessionID);
    if (sessionID === null) return;
    const agent = nonBlank(event.agent);
    const messageID = nonBlank(event.messageID);
    const callId = nonBlank(event.id);
    if (messageID !== null && callId !== null) {
      const callKey = `${sessionID}|${messageID}|${callId}`;
      const open = openCalls.get(sessionID) ?? new Set<string>();
      open.add(`${messageID}|${callId}`);
      openCalls.set(sessionID, open);
      if (agent !== null) {
        const agents = callAgents.get(callKey) ?? new Set<string>();
        agents.add(agent);
        callAgents.set(callKey, agents);
      }
    }
    // Report only the call identity and its tool/input; the host owns any
    // other field and none of them is forwarded.
    const payload: Record<string, unknown> = {
      event: "tool/execute.before",
      session_id: sessionID,
    };
    if (agent !== null) payload.agent = agent;
    if (messageID !== null) payload.message_id = messageID;
    if (callId !== null) payload.call_id = callId;
    if (typeof event.tool === "string") payload.tool_name = event.tool;
    if (event.input !== undefined) payload.tool_input = event.input;
    await send(
      buildFrame(
        "tool/execute.before",
        sessionID,
        agent,
        `${messageID ?? ""}:${callId ?? ""}`,
        payload,
      ),
    );
  };

  const afterHandler = async (
    event: ToolExecuteAfterInput,
  ): Promise<void> => {
    const sessionID = nonBlank(event.sessionID);
    if (sessionID === null) return;
    const agent = nonBlank(event.agent);
    const messageID = nonBlank(event.messageID);
    const callId = nonBlank(event.id);
    if (messageID !== null && callId !== null) {
      const open = openCalls.get(sessionID);
      if (open !== undefined) {
        open.delete(`${messageID}|${callId}`);
        if (open.size === 0) openCalls.delete(sessionID);
      }
    }
    const payload: Record<string, unknown> = {
      event: "tool/execute.after",
      session_id: sessionID,
    };
    if (agent !== null) payload.agent = agent;
    if (messageID !== null) payload.message_id = messageID;
    if (callId !== null) payload.call_id = callId;
    if (typeof event.tool === "string") payload.tool_name = event.tool;
    // The host status is the only success discriminator; a result is merely
    // evidence attached to it, so a missing result can never mean success.
    if (event.status === "completed") {
      payload.outcome = "completed";
      const mapped = toolOutput(event);
      if (Object.keys(mapped).length > 0) payload.result = mapped;
      payload.is_error = false;
    } else if (event.status === "error") {
      const message = isRecord(event.error)
        ? nonBlank(event.error.message)
        : null;
      payload.outcome = "error";
      payload.error = { message: message ?? "" };
      payload.is_error = true;
    } else {
      payload.outcome = "unknown";
    }
    await send(
      buildFrame(
        "tool/execute.after",
        sessionID,
        agent,
        `${messageID ?? ""}:${callId ?? ""}`,
        payload,
      ),
    );
  };

  const evaluateHandler = async (
    event: PermissionEvaluateInput,
  ): Promise<void> => {
    const source = isRecord(event.source) ? event.source : null;
    if (source === null || source.type !== "tool") return;
    const sourceMessage = nonBlank(source.messageID);
    const sourceId = nonBlank(source.id);
    if (sourceMessage === null || sourceId === null) return;
    // The permission source and the call identity must agree before the event
    // can be attributed to this tool call.
    const eventMessage = nonBlank(event.messageID);
    const eventId = nonBlank(event.id);
    if (eventMessage !== null && eventMessage !== sourceMessage) return;
    if (eventId !== null && eventId !== sourceId) return;
    const sessionID = nonBlank(event.sessionID);
    if (sessionID === null) return;
    const rawAgent = nonBlank(event.agent);
    const callKey = `${sessionID}|${sourceMessage}|${sourceId}`;
    const recordedAgents = callAgents.get(callKey);
    let agent: string | null = rawAgent;
    let agentConflict = false;
    if (rawAgent !== null) {
      if (
        recordedAgents !== undefined &&
        (recordedAgents.size > 1 ||
          (recordedAgents.size === 1 && !recordedAgents.has(rawAgent)))
      ) {
        agentConflict = true;
      }
    } else if (recordedAgents !== undefined) {
      if (recordedAgents.size === 1) {
        agent = [...recordedAgents][0];
      } else if (recordedAgents.size > 1) {
        agentConflict = true;
      }
    }
    const rawEffect = nonBlank(event.effect);
    const payload: Record<string, unknown> = {
      event: "permission/evaluate",
      session_id: sessionID,
      message_id: sourceMessage,
      call_id: sourceId,
      effect: rawEffect ?? "unknown",
      source: { ...source, messageID: sourceMessage, id: sourceId },
    };
    if (agent !== null) payload.agent = agent;
    if (agentConflict) payload.agent_conflict = true;
    if (event.action !== undefined) payload.action = event.action;
    if (event.resources !== undefined) payload.resources = event.resources;
    const reply = await send(
      buildFrame(
        "permission/evaluate",
        sessionID,
        agent,
        `${sourceMessage}:${sourceId}`,
        payload,
      ),
    );
    const decision =
      reply.ok === true && isRecord(reply.result) ? reply.result : null;
    const message = decision !== null ? nonBlank(decision.message) : null;
    if (decision === null || decision.decision !== "deny" || message === null) {
      return;
    }
    // Only an ordinarily-allowed call may be turned into a denial.  A host
    // ``ask`` or an existing ``deny`` keeps its own effect and message.
    if (event.effect !== "allow") return;
    event.effect = "deny";
    event.message = message;
  };

  const promptHandler = async (event: SessionPromptInput): Promise<void> => {
    const sessionID = nonBlank(event.sessionID);
    if (sessionID === null) return;
    const agent = nonBlank(event.agent);
    const messageID = nonBlank(event.messageID);
    // A new delivered prompt closes the old turn first, so any stale tool
    // pair or prior injection cannot leak into the new turn.
    finishTurn(sessionID);
    const text = isRecord(event.prompt) ? nonBlank(event.prompt.text) : null;
    if (text === null) return;
    const payload: Record<string, unknown> = {
      event: "session/prompt",
      session_id: sessionID,
      prompt: { text },
    };
    if (messageID !== null) payload.message_id = messageID;
    if (event.files !== undefined) payload.files = event.files;
    if (event.agents !== undefined) payload.agents = event.agents;
    if (event.skills !== undefined) payload.skills = event.skills;
    if (event.delivery !== undefined) payload.delivery = event.delivery;
    await send(
      buildFrame(
        "session/prompt",
        sessionID,
        agent,
        messageID ?? "",
        payload,
      ),
    );
  };

  const contextHandler = async (
    event: SessionContextInput,
  ): Promise<void> => {
    const sessionID = nonBlank(event.sessionID);
    if (sessionID === null) return;
    const agent = nonBlank(event.agent);
    let messageID = nonBlank(event.messageID);
    if (messageID === null) {
      const ctxSeq = (ctxSeqBySession.get(sessionID) ?? 0) + 1;
      ctxSeqBySession.set(sessionID, ctxSeq);
      messageID = `ctx-${ctxSeq}`;
    }
    const messages = Array.isArray(event.messages) ? event.messages : [];
    const injectionKey = `${sessionID}|${messageID}`;
    if (injected.has(injectionKey)) return;
    const open = openCalls.get(sessionID);
    const tailOpen = open !== undefined && open.size > 0;
    const pendingAst = pendingAssistantMessages.get(sessionID) ?? [];
    pendingAssistantMessages.delete(sessionID);
    const assistantMessages: Array<{
      readonly message_id: string;
      readonly text: string;
    }> = [...pendingAst];
    for (let idx = 0; idx < messages.length; idx += 1) {
      const msg = messages[idx];
      if (!isRecord(msg)) continue;
      const info = isRecord(msg.info) ? msg.info : null;
      const msgRole = firstString(msg.role, info?.role);
      if (msgRole !== "assistant") continue;
      const mid =
        firstString(msg.id, info?.id, msg.messageID) ?? `msg-ast-${idx}`;
      const dedupKey = `${sessionID}|${mid}`;
      if (seenAssistantMsgKeys.has(dedupKey)) continue;
      let text = firstString(msg.text);
      if (text === null && typeof msg.content === "string") {
        text = nonBlank(msg.content);
      }
      const parts = Array.isArray(msg.parts)
        ? msg.parts
        : Array.isArray(msg.content)
          ? msg.content
          : null;
      if (text === null && parts !== null) {
        const chunks: string[] = [];
        for (const p of parts) {
          if (isRecord(p) && p.type === "text") {
            const t = nonBlank(p.text);
            if (t !== null) chunks.push(t);
          }
        }
        const joined = chunks.join("\n").trim();
        if (joined.length > 0) text = joined;
      }
      if (text !== null) {
        seenAssistantMsgKeys.add(dedupKey);
        assistantMessages.push({ message_id: mid, text });
      }
    }
    let lossReason: string | null = null;
    const canFallbackAppend =
      makeUser === undefined &&
      messages.length > 0 &&
      isRecord(messages[0]) &&
      isRecord(messages[0].info);
    if (tailOpen) {
      lossReason = "tail_open";
    } else if (makeUser === undefined && !canFallbackAppend) {
      lossReason = "no_message_factory";
    }
    const projection = {
      message_count: messages.length,
      last_role: lastRole.get(sessionID) ?? null,
    };
    const payload: Record<string, unknown> = {
      event: "session/context",
      session_id: sessionID,
      message_id: messageID,
      source: { session: sessionID, message: messageID },
      projection,
      tail_closed: lossReason === null,
    };
    if (assistantMessages.length > 0) {
      payload.assistant_messages = assistantMessages;
    }
    if (lossReason !== null) payload.loss_reason = lossReason;
    const reply = await send(
      buildFrame(
        "session/context",
        sessionID,
        agent,
        messageID,
        payload,
      ),
    );
    if (lossReason !== null) return;
    if (reply.ok !== true || !isRecord(reply.result)) return;
    const inject = isRecord(reply.result.inject) ? reply.result.inject : null;
    const text = inject !== null ? nonBlank(inject.text) : null;
    if (text === null) return;
    // The main request appends exactly one host-built user message in place;
    // it never returns an ``additionalContext`` replacement.
    if (makeUser !== undefined) {
      messages.push(makeUser(text));
    } else {
      const built = buildFallbackUserMessage(messages, text, sessionID, agent);
      if (built === null) return;
      messages.push(built);
    }
    injected.add(injectionKey);
  };

  const observeHandler = async (
    event: SessionObserveInput,
  ): Promise<void> => {
    const sessionID = nonBlank(event.sessionID);
    if (sessionID === null) return;
    const role = firstString(
      event.role,
      isRecord(event.message) ? event.message.role : undefined,
    );
    if (role !== null) lastRole.set(sessionID, role);
    const extracted = extractAssistantVisible(event);
    if (extracted !== null) {
      const list = pendingAssistantMessages.get(sessionID) ?? [];
      const mid =
        extracted.message_id ?? `obs-ast-${sessionID}-${list.length + 1}`;
      const dedupKey = `${sessionID}|${mid}|${extracted.text}`;
      if (!seenAssistantMsgKeys.has(dedupKey)) {
        seenAssistantMsgKeys.add(dedupKey);
        list.push({ message_id: mid, text: extracted.text });
        pendingAssistantMessages.set(sessionID, list);
      }
    }
    // An idle status is observed only: it never finishes the turn and never
    // registers the retired ``session/end`` hook.  The runner settles it.
  };

  try {
    await register<ToolExecuteBeforeInput>(
      ctx.tool,
      "execute.before",
      beforeHandler,
    );
    await register<ToolExecuteAfterInput>(
      ctx.tool,
      "execute.after",
      afterHandler,
    );
    await register<PermissionEvaluateInput>(
      ctx.permission,
      "evaluate",
      evaluateHandler,
    );
    await register<SessionPromptInput>(
      ctx.session,
      "prompt",
      promptHandler,
    );
    await register<SessionContextInput>(
      ctx.session,
      "context",
      contextHandler,
    );
    await register<SessionObserveInput>(
      ctx.session,
      "event",
      observeHandler,
    );
  } catch (error) {
    await cleanup();
    throw error;
  }
  return cleanup;
}

export default {
  id: "rq4",
  async setup(ctx: Context): Promise<Cleanup> {
    let client: BridgeClient;
    let options: ClientOptions;
    try {
      options = clientOptionsFromEnv();
      client = new BridgeClient(options);
    } catch (error) {
      if (error instanceof BridgeClientConfigError) {
        // No usable interpreter: refuse the experiment cell and leave the
        // host on its native route instead of throwing into the host.
        return async () => undefined;
      }
      throw error;
    }
    return install(ctx, client, readMakeUser(ctx), options.timeoutMs);
  },
};
