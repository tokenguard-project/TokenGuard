// Typed hooks: identity attestation, tool evidence, gate and context.
//
// `before_tool_call` runs the fixed order — validate the host identity pair,
// register the correlation, report pending health, forward the call's
// before evidence (tool name, params, host order, workspace and code-mode
// discriminators), then ask the bridge's `tool-check` for this call id —
// and answers with the host reply the shared evaluator produced, verbatim:
// deny -> block/blockReason, ask -> a one-call requireApproval, annotate ->
// no block and the text queued for the next `before_prompt_build`.
// `after_tool_call` forwards the host's result facts (status, exit code,
// duration, output, error) for the same call and never decides anything.
// `before_prompt_build` remembers the session workspace, injects the
// derived context text plus any queued annotation, and throws an error
// status with its own code — never rewritten into an empty injection. A
// standing guidance the caller supplies for the session goes, verbatim, to
// the system prompt (`appendSystemContext`). `before_agent_run` reports one
// user message's run boundary and never gates the run.
//
// Any transient backend failure marks the local degraded state and lets the
// agent continue; contract errors are never caught here. The handlers never
// read the prompt, the conversation, trace ids, run ids, session keys or
// agent ids, and this module never imports the OpenClaw SDK: the SDK glue
// lives in `index.ts` alone.

import type {
  CorrelationReply,
  OpenClawBridgeClient,
  TransientFailure,
} from "./bridge_client.ts";
import {
  OpenClawPluginContractError,
  isToolEventDropped,
} from "./bridge_client.ts";

export interface OpenClawHookApi {
  on(name: string, handler: (event: unknown, ctx: unknown) => unknown): void;
}

export interface OpenClawHookOptions {
  /** Standing system-prompt guidance for a session, or `null` for none. */
  standingGuidance?(sessionId: string): string | null;
}

export interface OpenClawHookHandle {
  readonly hookNames: readonly string[];
  /** Local degraded marker for observability; `null` while healthy. */
  degradedReason(): string | null;
  /** After events the backend dropped as an expected, designed-for 422;
   * counted for observability, never raised to the host. `recent` keeps
   * only the last {@link DROPPED_AFTER_RECENT_MAX}. */
  droppedAfterEvents(): {
    count: number;
    recent: ReadonlyArray<{ toolCallId: string; code: string }>;
  };
}

const DROPPED_AFTER_RECENT_MAX = 50;

type ToolEvent = {
  toolName?: unknown;
  params?: unknown;
  toolKind?: unknown;
  toolInputKind?: unknown;
  result?: unknown;
  durationMs?: unknown;
  error?: unknown;
};

type ToolContext = {
  sessionId?: unknown;
  toolCallId?: unknown;
  abortSignal?: unknown;
  toolKind?: unknown;
  toolInputKind?: unknown;
};

function isNonblankString(value: unknown): value is string {
  return typeof value === "string" && value.trim().length > 0;
}

function optionalString(value: unknown): string | null {
  return typeof value === "string" ? value : null;
}

function identityError(): OpenClawPluginContractError {
  return new OpenClawPluginContractError(
    "OPENCLAW_HOOK_IDENTITY_UNAVAILABLE",
    "the host did not provide a nonblank sessionId and toolCallId",
  );
}

function isTransientFailure(
  value: unknown,
): value is TransientFailure {
  return (
    typeof value === "object" &&
    value !== null &&
    (value as TransientFailure).transient === true
  );
}

function toolIdentity(ctx: unknown): { sessionId: string; toolCallId: string; signal?: AbortSignal } {
  const context = (ctx ?? {}) as ToolContext;
  if (!isNonblankString(context.sessionId) || !isNonblankString(context.toolCallId)) {
    throw identityError();
  }
  const signal = context.abortSignal instanceof AbortSignal ? context.abortSignal : undefined;
  return { sessionId: context.sessionId, toolCallId: context.toolCallId, signal };
}

function resultOutput(result: Record<string, unknown>): string | null {
  const details = (result.details ?? {}) as Record<string, unknown>;
  if (typeof details.aggregated === "string") return details.aggregated;
  if (!Array.isArray(result.content)) return null;
  const texts = result.content
    .filter((block) => typeof block === "object" && block !== null &&
      (block as Record<string, unknown>).type === "text" &&
      typeof (block as Record<string, unknown>).text === "string")
    .map((block) => (block as Record<string, unknown>).text as string);
  return texts.length ? texts.join("\n") : null;
}

function promptBuildResult(
  context: string[],
  guidance: string | null,
): Record<string, string> | undefined {
  const result: Record<string, string> = {};
  if (context.length) result.appendContext = context.join("\n");
  if (guidance !== null) result.appendSystemContext = guidance;
  return Object.keys(result).length ? result : undefined;
}

export function registerOpenClawHooks(
  api: OpenClawHookApi,
  bridgeClient: OpenClawBridgeClient,
  options: OpenClawHookOptions = {},
): OpenClawHookHandle {
  let degradedReason: string | null = null;
  let hostSequence = 0;
  const workspaceBySession = new Map<string, string>();
  const pendingContext = new Map<string, string[]>();
  // The backend re-normalizes each event on its own and compares the two
  // action identities, so the after event must carry the same workspace
  // discriminators the before event carried for that call.
  const eventFactsByCall = new Map<
    string,
    { workspaceDir: string | null; toolKind: string | null; toolInputKind: string | null }
  >();
  let droppedAfterCount = 0;
  const droppedAfterRecent: Array<{ toolCallId: string; code: string }> = [];

  api.on("before_tool_call", async (event: unknown, ctx: unknown) => {
    const { sessionId, toolCallId, signal } = toolIdentity(ctx);
    const tool = (event ?? {}) as ToolEvent;
    const context = (ctx ?? {}) as ToolContext;

    const registration: CorrelationReply | TransientFailure =
      await bridgeClient.registerCorrelation(sessionId, toolCallId);
    if (isTransientFailure(registration)) {
      degradedReason = registration.code;
      return undefined;
    }

    // Report armed failures first. The degraded marker clears ONLY after a
    // real reportPendingHealth() succeeded and the armed count is back at 0.
    const health = await bridgeClient.reportPendingHealth();
    if (isTransientFailure(health)) {
      degradedReason = health.code;
    } else if (bridgeClient.pendingFailedRequestCount === 0) {
      degradedReason = null;
    }

    hostSequence += 1;
    const eventFacts = {
      workspaceDir: workspaceBySession.get(sessionId) ?? null,
      toolKind: optionalString(tool.toolKind ?? context.toolKind),
      toolInputKind: optionalString(tool.toolInputKind ?? context.toolInputKind),
    };
    eventFactsByCall.set(toolCallId, eventFacts);
    const recorded = await bridgeClient.postToolEvent(
      sessionId,
      {
        toolCallId,
        phase: "before",
        toolName: isNonblankString(tool.toolName) ? tool.toolName : "",
        params:
          typeof tool.params === "object" && tool.params !== null && !Array.isArray(tool.params)
            ? (tool.params as Record<string, unknown>)
            : {},
        hostSequence,
        workspaceDir: eventFacts.workspaceDir,
        toolKind: eventFacts.toolKind,
        toolInputKind: eventFacts.toolInputKind,
      },
      { signal },
    );
    if (isTransientFailure(recorded)) {
      degradedReason = recorded.code;
      return undefined;
    }

    const check = await bridgeClient.postToolCheck(sessionId, toolCallId, { signal });
    if (isTransientFailure(check)) {
      degradedReason = check.code;
      return undefined;
    }
    if (check.decision === "deny" || check.decision === "ask") {
      return check.hostReply ?? undefined;
    }
    if (check.decision === "annotate" && check.contextText !== null) {
      pendingContext.set(sessionId, [...(pendingContext.get(sessionId) ?? []), check.contextText]);
    }
    return undefined;
  });

  api.on("after_tool_call", async (event: unknown, ctx: unknown) => {
    const { sessionId, toolCallId, signal } = toolIdentity(ctx);
    const tool = (event ?? {}) as ToolEvent;
    const context = (ctx ?? {}) as ToolContext;
    const result = (typeof tool.result === "object" && tool.result !== null
      ? tool.result
      : {}) as Record<string, unknown>;
    const details = (result.details ?? {}) as Record<string, unknown>;
    const error = optionalString(tool.error);
    hostSequence += 1;
    // Facts remembered from the before event keep the two sides of the call
    // identical for the backend's identity comparison; without one (the
    // before hook degraded before reporting) fall back to what the host
    // reports here and to the session workspace.
    const beforeFacts = eventFactsByCall.get(toolCallId);
    eventFactsByCall.delete(toolCallId);
    const recorded = await bridgeClient.postToolEvent(
      sessionId,
      {
        toolCallId,
        phase: "after",
        toolName: isNonblankString(tool.toolName) ? tool.toolName : "",
        params:
          typeof tool.params === "object" && tool.params !== null && !Array.isArray(tool.params)
            ? (tool.params as Record<string, unknown>)
            : {},
        hostSequence,
        workspaceDir: beforeFacts
          ? beforeFacts.workspaceDir
          : (workspaceBySession.get(sessionId) ?? null),
        toolKind: beforeFacts
          ? beforeFacts.toolKind
          : optionalString(tool.toolKind ?? context.toolKind),
        toolInputKind: beforeFacts
          ? beforeFacts.toolInputKind
          : optionalString(tool.toolInputKind ?? context.toolInputKind),
        status: typeof details.status === "string"
          ? details.status
          : error !== null ? "error" : "completed",
        exitCode: typeof details.exitCode === "number" ? details.exitCode : null,
        durationMs: typeof tool.durationMs === "number" ? tool.durationMs : null,
        output: resultOutput(result),
        error,
      },
      { signal },
    );
    if (isToolEventDropped(recorded)) {
      // A designed-for refusal (no open correlation, or a terminal one):
      // observable on the handle, never an error and never a degradation —
      // that marker means the backend was unreachable, which this is not.
      droppedAfterCount += 1;
      droppedAfterRecent.push({ toolCallId, code: recorded.code });
      if (droppedAfterRecent.length > DROPPED_AFTER_RECENT_MAX) droppedAfterRecent.shift();
    } else if (isTransientFailure(recorded)) {
      degradedReason = recorded.code;
    }
    return undefined;
  });

  api.on("before_prompt_build", async (event: unknown, ctx: unknown) => {
    void event;
    const context = (ctx ?? {}) as { sessionId?: unknown; workspaceDir?: unknown };
    if (!isNonblankString(context.sessionId)) {
      throw identityError();
    }
    if (isNonblankString(context.workspaceDir)) {
      workspaceBySession.set(context.sessionId, context.workspaceDir);
    }
    const queued = pendingContext.get(context.sessionId) ?? [];
    pendingContext.delete(context.sessionId);
    const guidance = options.standingGuidance?.(context.sessionId) ?? null;
    const reply = await bridgeClient.getContext(context.sessionId);
    if (isTransientFailure(reply)) {
      degradedReason = reply.code;
      return promptBuildResult(queued, guidance);
    }
    if (reply.status === "error") {
      throw new OpenClawPluginContractError(
        reply.errorCode ?? "OPENCLAW_CONTEXT_ERROR",
        "the bridge reported a context error",
      );
    }
    const parts = reply.status === "prompt" && reply.promptText !== null
      ? [reply.promptText, ...queued]
      : queued;
    return promptBuildResult(parts, guidance);
  });

  // One user message's run boundary, for balance followup's turn. The hook
  // is a host input gate but only observes: it reads the session id alone,
  // forwards no conversation content, and never throws or blocks the run —
  // any failure, contract errors included, is left on the degraded marker.
  api.on("before_agent_run", async (event: unknown, ctx: unknown) => {
    void event;
    const context = (ctx ?? {}) as { sessionId?: unknown };
    if (!isNonblankString(context.sessionId)) {
      degradedReason = identityError().code;
      return undefined;
    }
    try {
      const reply = await bridgeClient.postUserTurn(context.sessionId);
      if (isTransientFailure(reply)) degradedReason = reply.code;
    } catch (error) {
      degradedReason = error instanceof OpenClawPluginContractError
        ? error.code
        : "OPENCLAW_USER_TURN_FAILED";
    }
    return undefined;
  });

  return {
    hookNames: ["before_tool_call", "after_tool_call", "before_prompt_build", "before_agent_run"],
    degradedReason: () => degradedReason,
    droppedAfterEvents: () => ({ count: droppedAfterCount, recent: [...droppedAfterRecent] }),
  };
}
