"""C40: OpenCode V2 native load and mutable domain objects.

Every case runs the real TypeScript plugin under the local Bun runtime.  The
pytest side injects a fake ``Context`` that only exposes the domain hook
registrations and a fake ``BridgeClient`` that answers from an in-test table.
No real bridge process, host session, model request, network or raw trajectory
is used.

The plugin must expose ``export default { id, setup }`` and a named
``install(ctx, client, makeUser)``, register each domain hook with ``await``,
hand back ``undefined`` from every callback, mutate only the original event
objects it is allowed to touch, and tear registrations down in reverse.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLUGIN = ROOT / "src" / "harness" / "opencode_v2_plugin" / "index.ts"
BUN = shutil.which("bun")

_BUN_SCRIPT = r'''
import assert from "node:assert/strict";
import { mkdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const mod = await import(process.env.PLUGIN_URL as string);
const plugin = mod.default;
const install = mod.install;
const clientOptionsFromEnv = mod.clientOptionsFromEnv;

const ROOT = process.env.TEST_REPO_ROOT as string;
const TMP = process.env.TEST_TMP as string;

function makeCtx(opts: any = {}) {
  const registered: any[] = [];
  let ordinal = 0;
  let disposed = 0;
  const mk = (domain: string) => ({
    hook: async (name: string, handler: any) => {
      ordinal += 1;
      const at = ordinal;
      if (opts.failAt === at) {
        throw new Error("register " + domain + "." + name + " failed");
      }
      const rec = { domain, name, handler, ordinal: at, disposedAt: 0 };
      registered.push(rec);
      return {
        dispose: async () => {
          rec.disposedAt = ++disposed;
        },
      };
    },
  });
  const ctx: any = {
    tool: mk("tool"),
    permission: mk("permission"),
    session: mk("session"),
  };
  if (opts.makeUser !== undefined) {
    ctx.messages = { user: opts.makeUser };
  }
  return {
    ctx,
    registered,
    disposeSequence: () =>
      registered
        .slice()
        .sort((a, b) => a.disposedAt - b.disposedAt)
        .map((r) => r.domain + "." + r.name),
  };
}

function handlerFor(registered: any[], domain: string, name: string) {
  const rec = registered.find((item) => item.domain === domain && item.name === name);
  assert.ok(rec, "missing hook " + domain + "." + name);
  return rec.handler;
}

function makeClient(reply?: (frame: any, count: number) => any) {
  const requests: any[] = [];
  let closes = 0;
  return {
    requests,
    get closes() {
      return closes;
    },
    async request(frame: any, deadline: number) {
      requests.push({ frame, deadline });
      return reply ? await reply(frame, requests.length) : ok({});
    },
    async close() {
      closes += 1;
    },
  };
}

const ok = (result: any, delivery: string[] = []) => ({
  v: 2,
  epoch: 1,
  request_id: "r",
  ok: true,
  result,
  delivery_ids: delivery,
});
const fail = (code: string) => ({
  v: 2,
  epoch: 1,
  request_id: "r",
  ok: false,
  error_code: code,
  error: "synthetic failure",
});

function contextRequest(requests: any[]) {
  const found = requests.find((r) => r.frame.event.event === "session/context");
  assert.ok(found, "no session/context frame was sent");
  return found.frame.event;
}
async function caseExportShape() {
  assert.equal(plugin.id, "rq4");
  assert.equal(typeof plugin.setup, "function");
  assert.equal(typeof install, "function");
  assert.equal(typeof clientOptionsFromEnv, "function");
}

async function caseRegistersAndCleanup() {
  const w = makeCtx();
  const client = makeClient();
  const cleanup = await install(w.ctx, client);
  assert.equal(typeof cleanup, "function");
  const names = w.registered.map((r) => r.domain + "." + r.name);
  assert.deepEqual(names, [
    "tool.execute.before",
    "tool.execute.after",
    "permission.evaluate",
    "session.prompt",
    "session.context",
    "session.event",
  ]);
  assert.equal(
    await handlerFor(w.registered, "tool", "execute.before")({
      sessionID: "s",
      messageID: "m",
      id: "c",
      tool: "read",
      input: {},
    }),
    undefined,
  );
  assert.equal(
    await handlerFor(w.registered, "tool", "execute.after")({
      sessionID: "s",
      messageID: "m",
      id: "c",
      status: "completed",
      result: { content: "a" },
    }),
    undefined,
  );
  assert.equal(
    await handlerFor(w.registered, "permission", "evaluate")({
      sessionID: "s",
      effect: "allow",
      action: "a",
      resources: {},
      source: { type: "tool", messageID: "m", id: "c" },
    }),
    undefined,
  );
  assert.equal(
    await handlerFor(w.registered, "session", "prompt")({
      sessionID: "s",
      messageID: "m",
      prompt: { text: "R" },
    }),
    undefined,
  );
  assert.equal(
    await handlerFor(w.registered, "session", "context")({
      sessionID: "s",
      messageID: "m",
      messages: [],
    }),
    undefined,
  );
  assert.equal(
    await handlerFor(w.registered, "session", "event")({
      sessionID: "s",
      type: "message.assistant",
      role: "assistant",
    }),
    undefined,
  );

  await cleanup();
  assert.equal(client.closes, 1);
  assert.deepEqual(w.disposeSequence(), [...names].reverse());
  await cleanup();
  assert.equal(client.closes, 1, "cleanup must be idempotent");
}

async function caseBeforeReportsOnlyAllowedFields() {
  const w = makeCtx();
  const client = makeClient();
  await install(w.ctx, client);
  const before = handlerFor(w.registered, "tool", "execute.before");
  const event = {
    sessionID: "s",
    agent: "a",
    messageID: "m",
    id: "c",
    tool: "read",
    input: { filePath: "x" },
    cwd: "/should/not/leak",
    output: "drop-me",
  };
  assert.equal(await before(event), undefined);
  assert.equal(client.requests.length, 1);
  const frame = client.requests[0].frame;
  assert.equal(frame.scope.host, "opencode");
  assert.equal(frame.scope.session, "s");
  assert.equal(frame.scope.actor, "a");
  const ev = frame.event;
  assert.equal(ev.event, "tool/execute.before");
  assert.equal(ev.session_id, "s");
  assert.equal(ev.message_id, "m");
  assert.equal(ev.call_id, "c");
  assert.equal(ev.tool_name, "read");
  assert.deepEqual(ev.tool_input, { filePath: "x" });
  assert.deepEqual(
    Object.keys(ev).sort(),
    ["agent", "call_id", "event", "message_id", "session_id", "tool_input", "tool_name"].sort(),
  );
}

async function casePermissionDenyMutatesOriginal() {
  const w = makeCtx();
  const client = makeClient(() => ok({ decision: "deny", message: "stop buying" }, ["d1"]));
  await install(w.ctx, client);
  const evaluate = handlerFor(w.registered, "permission", "evaluate");
  const event: any = {
    sessionID: "s",
    effect: "allow",
    action: "read",
    resources: { filePath: "a" },
    source: { type: "tool", messageID: "m", id: "c" },
  };
  assert.equal(await evaluate(event), undefined);
  assert.equal(event.effect, "deny");
  assert.equal(event.message, "stop buying");
  assert.equal(client.requests.length, 1);
  const ev = client.requests[0].frame.event;
  assert.equal(ev.event, "permission/evaluate");
  assert.deepEqual(ev.action, "read");
  assert.deepEqual(ev.resources, { filePath: "a" });
  assert.equal(ev.message_id, "m");
  assert.equal(ev.call_id, "c");
}

async function casePermissionAskAndPreDeniedUntouched() {
  const w = makeCtx();
  const client = makeClient(() => ok({ decision: "deny", message: "stop" }));
  await install(w.ctx, client);
  const evaluate = handlerFor(w.registered, "permission", "evaluate");

  const ask: any = {
    sessionID: "s",
    effect: "ask",
    action: "read",
    resources: {},
    source: { type: "tool", messageID: "m", id: "c" },
  };
  await evaluate(ask);
  assert.equal(ask.effect, "ask");
  assert.equal(ask.message, undefined);

  const denied: any = {
    sessionID: "s",
    effect: "deny",
    message: "pre-denied",
    action: "read",
    resources: {},
    source: { type: "tool", messageID: "m", id: "c" },
  };
  await evaluate(denied);
  assert.equal(denied.effect, "deny");
  assert.equal(denied.message, "pre-denied");
}

async function casePermissionNoSource() {
  const w = makeCtx();
  const client = makeClient(() => ok({ decision: "deny", message: "stop" }));
  await install(w.ctx, client);
  const evaluate = handlerFor(w.registered, "permission", "evaluate");
  const event: any = { sessionID: "s", effect: "allow", action: "read", resources: {} };
  assert.equal(await evaluate(event), undefined);
  assert.equal(client.requests.length, 0);
  assert.equal(event.effect, "allow");
  assert.equal(event.message, undefined);
}

async function casePermissionMisalignedMessage() {
  const w = makeCtx();
  const client = makeClient(() => ok({ decision: "deny", message: "stop" }));
  await install(w.ctx, client);
  const evaluate = handlerFor(w.registered, "permission", "evaluate");
  const event: any = {
    sessionID: "s",
    messageID: "m2",
    effect: "allow",
    action: "read",
    resources: {},
    source: { type: "tool", messageID: "m1", id: "c" },
  };
  assert.equal(await evaluate(event), undefined);
  assert.equal(client.requests.length, 0, "a misaligned message must not query");
  assert.equal(event.effect, "allow");
  assert.equal(event.message, undefined);
}

async function casePermissionOldGenerationFailOpen() {
  const w = makeCtx();
  const client = makeClient(() => fail("BRIDGE_EXIT"));
  await install(w.ctx, client);
  const evaluate = handlerFor(w.registered, "permission", "evaluate");
  const event: any = {
    sessionID: "s",
    effect: "allow",
    action: "read",
    resources: {},
    source: { type: "tool", messageID: "m", id: "c" },
  };
  assert.equal(await evaluate(event), undefined);
  assert.equal(client.requests.length, 1);
  assert.equal(event.effect, "allow");
  assert.equal(event.message, undefined);
}

async function caseAfterCompletedPreservesTypes() {
  const w = makeCtx();
  const client = makeClient();
  await install(w.ctx, client);
  const after = handlerFor(w.registered, "tool", "execute.after");
  const result = { content: ["a", "b"], output: 42, metadata: { k: 1 } };
  const event = { sessionID: "s", messageID: "m", id: "c", tool: "read", status: "completed", result };
  assert.equal(await after(event), undefined);
  const ev = client.requests[0].frame.event;
  assert.equal(ev.event, "tool/execute.after");
  assert.equal(ev.outcome, "completed");
  assert.deepEqual(ev.result.content, ["a", "b"]);
  assert.equal(ev.result.output, 42);
  assert.deepEqual(ev.result.metadata, { k: 1 });
  assert.equal(ev.is_error, false);
  assert.deepEqual(result, { content: ["a", "b"], output: 42, metadata: { k: 1 } });
}

async function caseAfterErrorKeepsMessage() {
  const w = makeCtx();
  const client = makeClient();
  await install(w.ctx, client);
  const after = handlerFor(w.registered, "tool", "execute.after");
  const event = {
    sessionID: "s",
    messageID: "m",
    id: "c",
    tool: "bash",
    status: "error",
    error: { message: "boom" },
    result: { content: "tempting-but-wrong" },
  };
  assert.equal(await after(event), undefined);
  const ev = client.requests[0].frame.event;
  assert.equal(ev.event, "tool/execute.after");
  assert.equal(ev.outcome, "error");
  assert.equal(ev.error.message, "boom");
  assert.equal(ev.is_error, true);
  assert.notEqual(ev.outcome, "completed");
}

async function caseAfterUnknownIsNotSuccess() {
  const w = makeCtx();
  const client = makeClient();
  await install(w.ctx, client);
  const after = handlerFor(w.registered, "tool", "execute.after");
  const event = { sessionID: "s", messageID: "m", id: "c", status: "weird" };
  await after(event);
  const ev = client.requests[0].frame.event;
  assert.equal(ev.outcome, "unknown");
  assert.notEqual(ev.is_error, false, "an unknown outcome must not claim success");
}

async function caseContextInjectsOnce() {
  const made: any[] = [];
  const makeUser = (text: string) => {
    const message = { role: "user", content: text, from: "factory" };
    made.push(message);
    return message;
  };
  const w = makeCtx({ makeUser });
  const client = makeClient(() =>
    ok({ inject: { text: "do not repeat", source: "opencode:s", projection: "2 messages" } }, ["d1"]),
  );
  await install(w.ctx, client, makeUser);
  const context = handlerFor(w.registered, "session", "context");
  const event: any = { sessionID: "s", messageID: "m", messages: [] };
  assert.equal(await context(event), undefined);
  assert.equal(event.messages.length, 1);
  assert.equal(event.messages[0], made[0]);
  assert.deepEqual(event.messages[0], { role: "user", content: "do not repeat", from: "factory" });
  assert.equal(
    Object.prototype.hasOwnProperty.call(event, "additionalContext"),
    false,
    "context must never answer with additionalContext",
  );
  const ev = contextRequest(client.requests);
  assert.equal(ev.tail_closed, true);
  assert.ok(ev.source, "the request records its source");
  assert.ok(ev.projection, "the request records a projection summary");

  assert.equal(await context(event), undefined);
  assert.equal(event.messages.length, 1);
  assert.equal(client.requests.length, 1);
}

async function caseContextNoFactory() {
  const w = makeCtx();
  const client = makeClient(() => ok({ inject: { text: "x" } }));
  await install(w.ctx, client);
  const context = handlerFor(w.registered, "session", "context");
  const event: any = { sessionID: "s", messageID: "m", messages: [] };
  assert.equal(await context(event), undefined);
  assert.equal(event.messages.length, 0);
  const ev = contextRequest(client.requests);
  assert.equal(ev.loss_reason, "no_message_factory");
}

async function caseContextTailOpen() {
  const makeUser = (text: string) => ({ role: "user", content: text });
  const w = makeCtx({ makeUser });
  const client = makeClient(() => ok({ inject: { text: "x" } }));
  await install(w.ctx, client, makeUser);
  const before = handlerFor(w.registered, "tool", "execute.before");
  const context = handlerFor(w.registered, "session", "context");
  await before({ sessionID: "s", messageID: "m", id: "c", tool: "read", input: {} });
  const event: any = { sessionID: "s", messageID: "m2", messages: [] };
  assert.equal(await context(event), undefined);
  assert.equal(event.messages.length, 0);
  assert.equal(contextRequest(client.requests).loss_reason, "tail_open");
}

async function caseContextMissingIdentity() {
  const makeUser = (text: string) => ({ role: "user", content: text });
  const w = makeCtx({ makeUser });
  const client = makeClient(() => ok({ inject: { text: "queued advice" } }));
  await install(w.ctx, client, makeUser);
  const context = handlerFor(w.registered, "session", "context");
  // Missing messageID generates stable synthetic ctx-1 and delivers when tailOpen=false!
  const noMessage: any = { sessionID: "s", messages: [] };
  await context(noMessage);
  assert.equal(noMessage.messages.length, 1);
  assert.equal(noMessage.messages[0].content, "queued advice");
  const ctxReq = contextRequest(client.requests);
  assert.equal(ctxReq.message_id, "ctx-1");
  assert.equal(ctxReq.loss_reason, undefined);

  const before = client.requests.length;
  const noSession: any = { messageID: "m", messages: [] };
  await context(noSession);
  assert.equal(noSession.messages.length, 0);
  assert.equal(client.requests.length, before, "an unattributable context is not sent");
}

async function caseContextTimeoutAndAssistantObserve() {
  const prevTimeout = process.env.RQ4_BRIDGE_TIMEOUT_MS;
  process.env.RQ4_BRIDGE_TIMEOUT_MS = "30000";
  try {
    const makeUser = (text: string) => ({ role: "user", content: text });
    const w = makeCtx({ makeUser });
    const client = makeClient(() => ok({ inject: { text: "stay on track" } }));
    const opts = clientOptionsFromEnv(process.env);
    assert.equal(opts.timeoutMs, 30000);
    await install(w.ctx, { ...client, timeoutMs: opts.timeoutMs }, makeUser);
    const observe = handlerFor(w.registered, "session", "event");
    const context = handlerFor(w.registered, "session", "context");
    await observe({
      sessionID: "s",
      messageID: "m-ast-1",
      type: "message.part.updated",
      role: "assistant",
      part: { type: "text", text: "Visible assistant analysis." },
    });
    await observe({
      sessionID: "s",
      messageID: "m-ast-1",
      type: "message.part.updated",
      role: "assistant",
      part: { type: "reasoning", text: "Secret chain of thought." },
    });
    const ctxEvent: any = { sessionID: "s", messages: [] };
    await context(ctxEvent);
    assert.equal(client.requests[0].deadline, 30000);
    const ctxReq = contextRequest(client.requests);
    assert.equal(ctxReq.message_id, "ctx-1");
    assert.deepEqual(ctxReq.assistant_messages, [
      { message_id: "m-ast-1", text: "Visible assistant analysis." },
    ]);
    assert.equal(ctxEvent.messages.length, 1);
  } finally {
    if (prevTimeout === undefined) delete process.env.RQ4_BRIDGE_TIMEOUT_MS;
    else process.env.RQ4_BRIDGE_TIMEOUT_MS = prevTimeout;
  }
}

async function caseContextFailOpen() {
  const makeUser = (text: string) => ({ role: "user", content: text });
  const w = makeCtx({ makeUser });
  const client = makeClient(() => fail("BRIDGE_RESET"));
  await install(w.ctx, client, makeUser);
  const context = handlerFor(w.registered, "session", "context");
  const event: any = { sessionID: "s", messageID: "m", messages: [] };
  assert.equal(await context(event), undefined);
  assert.equal(event.messages.length, 0);
}

async function casePromptForwardsFields() {
  const w = makeCtx();
  const client = makeClient();
  await install(w.ctx, client);
  const prompt = handlerFor(w.registered, "session", "prompt");
  const delivery = { id: "del-1", at: 3 };
  const event = {
    sessionID: "s",
    messageID: "m",
    prompt: { text: "R" },
    files: ["f"],
    agents: ["a"],
    skills: ["k"],
    delivery,
  };
  assert.equal(await prompt(event), undefined);
  const ev = client.requests[0].frame.event;
  assert.equal(ev.event, "session/prompt");
  assert.equal(ev.prompt.text, "R");
  assert.deepEqual(ev.files, ["f"]);
  assert.deepEqual(ev.agents, ["a"]);
  assert.deepEqual(ev.skills, ["k"]);
  assert.deepEqual(ev.delivery, delivery);
  assert.equal(ev.message_id, "m");
}

async function casePromptFinishesOldTurn() {
  const makeUser = (text: string) => ({ role: "user", content: text });
  const w = makeCtx({ makeUser });
  const client = makeClient((frame: any) =>
    frame.event.event === "session/context"
      ? ok({ inject: { text: "ctx" } })
      : ok({}),
  );
  await install(w.ctx, client, makeUser);
  const before = handlerFor(w.registered, "tool", "execute.before");
  const context = handlerFor(w.registered, "session", "context");
  const prompt = handlerFor(w.registered, "session", "prompt");

  await before({ sessionID: "s", messageID: "m1", id: "c", tool: "read", input: {} });
  const oldContext: any = { sessionID: "s", messageID: "m1", messages: [] };
  await context(oldContext);
  assert.equal(oldContext.messages.length, 0);

  await prompt({ sessionID: "s", messageID: "m2", prompt: { text: "R" } });
  const newContext: any = { sessionID: "s", messageID: "m2", messages: [] };
  await context(newContext);
  assert.equal(newContext.messages.length, 1);
}

async function caseIdleDoesNotFinish() {
  const makeUser = (text: string) => ({ role: "user", content: text });
  const w = makeCtx({ makeUser });
  const client = makeClient(() => ok({ inject: { text: "x" } }));
  await install(w.ctx, client, makeUser);
  const before = handlerFor(w.registered, "tool", "execute.before");
  const observe = handlerFor(w.registered, "session", "event");
  const context = handlerFor(w.registered, "session", "context");

  await before({ sessionID: "s", messageID: "m", id: "c", tool: "read", input: {} });
  assert.equal(
    await observe({ sessionID: "s", type: "session.status", status: { type: "idle" } }),
    undefined,
  );
  const event: any = { sessionID: "s", messageID: "m", messages: [] };
  await context(event);
  assert.equal(event.messages.length, 0);
  assert.equal(contextRequest(client.requests).loss_reason, "tail_open");
}

async function caseAssistantObservedInProjection() {
  const makeUser = (text: string) => ({ role: "user", content: text });
  const w = makeCtx({ makeUser });
  const client = makeClient(() => ok({ inject: { text: "x" } }));
  await install(w.ctx, client, makeUser);
  const observe = handlerFor(w.registered, "session", "event");
  const context = handlerFor(w.registered, "session", "context");
  await observe({ sessionID: "s", type: "message.assistant", role: "assistant" });
  const event: any = { sessionID: "s", messageID: "m", messages: [] };
  await context(event);
  const ev = contextRequest(client.requests);
  assert.equal(ev.projection.last_role, "assistant");
}

async function caseLoadMidwayFailure() {
  const w = makeCtx({ failAt: 4 });
  const client = makeClient();
  let error: any = null;
  try {
    await install(w.ctx, client);
  } catch (caught) {
    error = caught;
  }
  assert.ok(error instanceof Error, "a failed registration must surface");
  assert.equal(w.registered.length, 3);
  assert.equal(client.closes, 1);
  assert.deepEqual(w.disposeSequence(), [
    "permission.evaluate",
    "tool.execute.after",
    "tool.execute.before",
  ]);
}

async function caseSetupRefusesInvalidPython() {
  const spaced = join(TMP, "Program Files", "Python 3.13", "python.exe");
  process.env.RQ4_PYTHON_BIN = spaced;
  process.env.RQ4_REPO_ROOT = ROOT;
  const w = makeCtx();
  const cleanup = await plugin.setup(w.ctx);
  assert.equal(typeof cleanup, "function");
  assert.equal(w.registered.length, 0, "an unusable interpreter registers nothing");
  await cleanup();

  delete process.env.RQ4_PYTHON_BIN;
  const w2 = makeCtx();
  const cleanup2 = await plugin.setup(w2.ctx);
  assert.equal(typeof cleanup2, "function");
  assert.equal(w2.registered.length, 0, "a missing interpreter refuses the cell");
  await cleanup2();
}

async function caseSetupSpacedPythonAccepted() {
  const spaced = join(TMP, "Program Files", "Python 3.13", "python.exe");
  mkdirSync(join(TMP, "Program Files", "Python 3.13"), { recursive: true });
  writeFileSync(spaced, "");
  process.env.RQ4_PYTHON_BIN = spaced;
  process.env.RQ4_REPO_ROOT = ROOT;

  const options = clientOptionsFromEnv();
  assert.equal(options.python, spaced, "the spaced path stays one command");
  assert.equal(options.module, "src.harness.opencode_v2_bridge");

  const w = makeCtx();
  const cleanup = await plugin.setup(w.ctx);
  assert.equal(typeof cleanup, "function");
  assert.equal(w.registered.length, 6, "a whole absolute path loads the plugin");
  await cleanup();
}

async function casePermissionForwardsAgentAndEffect() {
  const w = makeCtx();
  const client = makeClient(() => ok({ decision: "deny", message: "stop" }, ["d1"]));
  await install(w.ctx, client);
  const before = handlerFor(w.registered, "tool", "execute.before");
  const evaluate = handlerFor(w.registered, "permission", "evaluate");

  // 1. Explicit agent + effect="allow" forwards both payload.agent and payload.effect.
  await before({
    sessionID: "s",
    agent: "agent-a",
    messageID: "m1",
    id: "c1",
    tool: "read",
    input: { filePath: "a.py" },
  });
  const eval1: any = {
    sessionID: "s",
    agent: "agent-a",
    effect: "allow",
    action: "read",
    resources: {},
    source: { type: "tool", messageID: "m1", id: "c1" },
  };
  await evaluate(eval1);
  assert.equal(eval1.effect, "deny");
  const ev1 = client.requests[1].frame.event;
  assert.equal(client.requests[1].frame.scope.actor, "agent-a");
  assert.equal(ev1.agent, "agent-a");
  assert.equal(ev1.effect, "allow");

  // 2. Missing agent on permission/evaluate recovers unique matching agent from (m2, c2).
  await before({
    sessionID: "s",
    agent: "agent-b",
    messageID: "m2",
    id: "c2",
    tool: "read",
    input: { filePath: "b.py" },
  });
  const eval2: any = {
    sessionID: "s",
    effect: "allow",
    action: "read",
    resources: {},
    source: { type: "tool", messageID: "m2", id: "c2" },
  };
  await evaluate(eval2);
  assert.equal(eval2.effect, "deny");
  const frame2 = client.requests[3].frame;
  assert.equal(frame2.scope.actor, "agent-b");
  assert.equal(frame2.event.agent, "agent-b");
  assert.equal(frame2.event.effect, "allow");

  // 3. Conflicting agent on permission/evaluate marks agent_conflict without guessing.
  const eval3: any = {
    sessionID: "s",
    agent: "agent-wrong",
    effect: "allow",
    action: "read",
    resources: {},
    source: { type: "tool", messageID: "m2", id: "c2" },
  };
  await evaluate(eval3);
  const ev3 = client.requests[4].frame.event;
  assert.equal(ev3.agent, "agent-wrong");
  assert.equal(ev3.agent_conflict, true);

  // 4. Original ask/missing effect are forwarded as-is ("ask" / "unknown").
  const eval4: any = {
    sessionID: "s",
    agent: "agent-b",
    effect: "ask",
    action: "read",
    resources: {},
    source: { type: "tool", messageID: "m2", id: "c2" },
  };
  await evaluate(eval4);
  assert.equal(client.requests[5].frame.event.effect, "ask");
  assert.equal(eval4.effect, "ask");
}

const cases: Record<string, () => Promise<void>> = {
  export_shape: caseExportShape,
  registers_and_cleanup: caseRegistersAndCleanup,
  before_reports: caseBeforeReportsOnlyAllowedFields,
  permission_deny: casePermissionDenyMutatesOriginal,
  permission_forwards_agent_effect: casePermissionForwardsAgentAndEffect,
  permission_ask_predenied: casePermissionAskAndPreDeniedUntouched,
  permission_no_source: casePermissionNoSource,
  permission_misaligned: casePermissionMisalignedMessage,
  permission_old_generation: casePermissionOldGenerationFailOpen,
  after_completed: caseAfterCompletedPreservesTypes,
  after_error: caseAfterErrorKeepsMessage,
  after_unknown: caseAfterUnknownIsNotSuccess,
  context_injects: caseContextInjectsOnce,
  context_no_factory: caseContextNoFactory,
  context_tail_open: caseContextTailOpen,
  context_missing_identity: caseContextMissingIdentity,
  context_timeout_and_assistant_observe: caseContextTimeoutAndAssistantObserve,
  context_fail_open: caseContextFailOpen,
  prompt_forwards: casePromptForwardsFields,
  prompt_finishes_turn: casePromptFinishesOldTurn,
  idle_no_finish: caseIdleDoesNotFinish,
  assistant_projection: caseAssistantObservedInProjection,
  load_midway_failure: caseLoadMidwayFailure,
  setup_invalid_python: caseSetupRefusesInvalidPython,
  setup_spaced_python: caseSetupSpacedPythonAccepted,
};

const name = process.env.TEST_CASE as string;
const runner = cases[name];
if (runner === undefined) {
  throw new Error("unknown case " + name);
}
await runner();
console.log("CASE_OK " + name);
'''


def _bun_env(tmp_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "PLUGIN_URL": PLUGIN.as_uri(),
            "TEST_REPO_ROOT": str(ROOT),
            "TEST_PYTHON": str(Path(sys.executable)),
            "TEST_TMP": str(tmp_path),
        }
    )
    env.pop("TEST_CASE", None)
    env.pop("RQ4_PYTHON_BIN", None)
    env.pop("RQ4_REPO_ROOT", None)
    return env


def _run_case(tmp_path: Path, case: str) -> None:
    assert BUN is not None, (
        "the Bun runtime is required for the C40 TypeScript acceptance"
    )
    assert PLUGIN.is_file(), f"missing plugin: {PLUGIN}"
    env = _bun_env(tmp_path)
    env["TEST_CASE"] = case
    completed = subprocess.run(
        [BUN, "-e", _BUN_SCRIPT],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    assert completed.returncode == 0, (
        f"bun case {case} failed\n"
        f"STDOUT:\n{completed.stdout}\n"
        f"STDERR:\n{completed.stderr}"
    )
    assert f"CASE_OK {case}" in completed.stdout


def test_default_export_is_id_and_setup_with_named_install(tmp_path: Path) -> None:
    _run_case(tmp_path, "export_shape")


def test_each_hook_is_awaited_and_cleanup_reverses_and_closes(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "registers_and_cleanup")


def test_before_reports_only_session_agent_message_call_tool_input(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "before_reports")


def test_permission_deny_is_written_in_place_on_the_original_event(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "permission_deny")


def test_permission_ask_and_pre_denied_events_stay_untouched(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "permission_ask_predenied")


def test_permission_without_source_is_not_queried(tmp_path: Path) -> None:
    _run_case(tmp_path, "permission_no_source")


def test_permission_with_misaligned_message_is_not_queried(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "permission_misaligned")


def test_old_generation_error_fails_open_on_permission(tmp_path: Path) -> None:
    _run_case(tmp_path, "permission_old_generation")


def test_completed_after_preserves_result_types(tmp_path: Path) -> None:
    _run_case(tmp_path, "after_completed")


def test_error_after_keeps_error_message_and_is_not_success(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "after_error")


def test_unknown_after_does_not_claim_success(tmp_path: Path) -> None:
    _run_case(tmp_path, "after_unknown")


def test_context_pushes_one_message_into_the_original_array(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "context_injects")


def test_context_without_message_factory_counts_a_loss(tmp_path: Path) -> None:
    _run_case(tmp_path, "context_no_factory")


def test_context_with_an_open_tail_pair_counts_a_loss(tmp_path: Path) -> None:
    _run_case(tmp_path, "context_tail_open")


def test_context_with_incomplete_identity_does_not_inject(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "context_missing_identity")


def test_context_fails_open_on_a_generation_error(tmp_path: Path) -> None:
    _run_case(tmp_path, "context_fail_open")


def test_prompt_forwards_text_files_agents_skills_delivery_and_message(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "prompt_forwards")


def test_prompt_finishes_the_old_turn_before_accepting_the_new_one(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "prompt_finishes_turn")


def test_idle_is_observed_without_finishing_the_turn(tmp_path: Path) -> None:
    _run_case(tmp_path, "idle_no_finish")


def test_assistant_event_reaches_the_context_projection(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "assistant_projection")


def test_midway_load_failure_disposes_in_reverse_and_closes(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "load_midway_failure")


def test_setup_refuses_a_missing_or_nonexistent_interpreter(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "setup_invalid_python")


def test_setup_accepts_one_whole_absolute_path_with_spaces(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "setup_spaced_python")


def test_permission_forwards_agent_and_effect_and_recovers_unique_agent(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "permission_forwards_agent_effect")


def test_opencode_ts_to_python_adapter_permission_matching_and_effect_guard(
    tmp_path: Path,
) -> None:
    import json
    import queue
    import threading
    import time
    from src.engine.agent_adapters.native_session import Binding
    from src.engine.agent_adapters.opencode import OpenCodeOnlineBridge
    from src.engine.detection.redundancy.online_policy import AblationArm
    from src.engine.detection.redundancy.online_runtime import (
        POLICY_REVISION,
        SemanticRuntime,
    )
    from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
    from src.harness import opencode_v2_bridge

    assert BUN is not None
    assert PLUGIN.is_file()

    class _IntentProvider:
        is_available = True

        def __init__(self) -> None:
            self._model = "deepseek-chat"
            self.transport = object()

    class _F6Client:
        transport = object()

        def __init__(self) -> None:
            self.model_id = "deepseek-flash"

        def __call__(self, candidate):
            return {"verdict": "YES", "reason": "ok"}

    harness_script = r'''
import assert from "node:assert/strict";
import readline from "node:readline";

const mod = await import(process.env.PLUGIN_URL as string);
const pending = new Map<number, (reply: any) => void>();
let counter = 0;
const rl = readline.createInterface({ input: process.stdin });
rl.on("line", (line) => {
  if (!line.startsWith("RESP ")) return;
  const rest = line.slice(5);
  const at = rest.indexOf(" ");
  const id = Number(rest.slice(0, at));
  const reply = JSON.parse(rest.slice(at + 1));
  const settle = pending.get(id);
  if (settle !== undefined) {
    pending.delete(id);
    settle(reply);
  }
});
const client = {
  request(frame: any) {
    const id = ++counter;
    return new Promise((resolve) => {
      pending.set(id, resolve);
      process.stdout.write("REQ " + id + " " + JSON.stringify(frame) + "\n");
    });
  },
  close: async () => {},
};
const handlers = new Map<string, any>();
const mk = (d: string) => ({
  hook: async (n: string, h: any) => {
    handlers.set(d + "." + n, h);
    return { dispose: async () => {} };
  },
});
const cleanup = await mod.install(
  { tool: mk("tool"), permission: mk("permission"), session: mk("session") },
  client,
);
const target = process.env.TARGET_PATH as string;

// Prompt + first read (populates trusted read via execute.after)
await handlers.get("session.prompt")({ sessionID: "s-live", agent: "a", messageID: "m1", prompt: { text: "read" }, delivery: { id: "d0" } });
await handlers.get("tool.execute.before")({ sessionID: "s-live", agent: "a", messageID: "m1", id: "c1", tool: "read", input: { path: target } });
await handlers.get("tool.execute.after")({ sessionID: "s-live", agent: "a", messageID: "m1", id: "c1", tool: "read", status: "completed", result: { content: "hello" } });

// Second read with same agent="a", permission missing agent -> recovered & denied!
await handlers.get("tool.execute.before")({ sessionID: "s-live", agent: "a", messageID: "m2", id: "c2", tool: "read", input: { path: target } });
const perm2: any = { sessionID: "s-live", effect: "allow", action: "read", resources: { path: target }, source: { type: "tool", messageID: "m2", id: "c2" } };
await handlers.get("permission.evaluate")(perm2);
assert.equal(perm2.effect, "deny", "real python bridge matches recovered agent a and denies");

// Third read with effect="ask" -> untouched, not recorded as pending denial.
await handlers.get("tool.execute.before")({ sessionID: "s-live", agent: "a", messageID: "m3", id: "c3", tool: "read", input: { path: target } });
const perm3: any = { sessionID: "s-live", agent: "a", effect: "ask", action: "read", resources: { path: target }, source: { type: "tool", messageID: "m3", id: "c3" } };
await handlers.get("permission.evaluate")(perm3);
assert.equal(perm3.effect, "ask");
await handlers.get("tool.execute.after")({ sessionID: "s-live", agent: "a", messageID: "m3", id: "c3", tool: "read", status: "error", error: { message: "user declined" } });

// Fourth read: allow->deny, yet tool still completes (status=completed) -> denial revoked.
await handlers.get("tool.execute.before")({ sessionID: "s-live", agent: "a", messageID: "m4", id: "c4", tool: "read", input: { path: target } });
const perm4: any = { sessionID: "s-live", agent: "a", effect: "allow", action: "read", resources: { path: target }, source: { type: "tool", messageID: "m4", id: "c4" } };
await handlers.get("permission.evaluate")(perm4);
assert.equal(perm4.effect, "deny");
await handlers.get("tool.execute.after")({ sessionID: "s-live", agent: "a", messageID: "m4", id: "c4", tool: "read", status: "completed", result: { content: "hello" } });

await cleanup();
process.stdout.write("DONE\n");
rl.close();
'''
    target_file = tmp_path / "work" / "a.py"
    target_file.parent.mkdir(parents=True, exist_ok=True)
    target_file.write_text("hello\n", encoding="utf-8")

    semantic = SemanticRuntime(
        _IntentProvider(),
        _F6Client(),
        "deepseek-chat",
        "deepseek-flash",
        POLICY_REVISION,
        lambda: time.monotonic() + 60.0,
        lambda row: None,
        lambda: "attempt-1",
        test_only=True,
    )
    ledger = TrajectoryLedger(
        task_id="task-opencode-e2e",
        harness="opencode",
        model_id="deepseek-chat",
    )
    bridge = OpenCodeOnlineBridge(
        ablation_arm="full",
        semantic=semantic,
        ledger=ledger,
        path_platform="windows",
    )
    binding = Binding(
        scope=("opencode", "s-live", "s-live", "a", 0),
        version="2.1.2",
        arm=AblationArm.FULL,
        revision=POLICY_REVISION,
        ledger=ledger,
        audit_path=tmp_path / "audit.jsonl",
        semantic=semantic,
        capabilities=frozenset({"pre_tool_deny", "prompt_context"}),
        path_platform="windows",
    )

    from src.engine.balance.online_proof import canonical_request_digest
    from src.engine.modeling.observation.records import PendingCall

    target_str = target_file.as_posix().lower()
    cwd_str = target_file.parent.as_posix().lower()
    proof_call = PendingCall(
        call_id="c1",
        trace_id="s-live",
        original_call_id=None,
        message_index=0,
        call_index=0,
        tool_name_raw="read",
        arguments_raw=json.dumps(
            {"path": target_str}, ensure_ascii=False, sort_keys=True
        ),
        arguments={"path": target_str},
        argument_status="valid",
    )
    req_digest = canonical_request_digest(proof_call)
    assert req_digest is not None

    proof_flags = {
        "authorized": True,
        "recoverable": True,
        "effects_safe": True,
        "unchanged": True,
        "no_new_diagnostics": True,
        "explicit_repeat": False,
        "fresh_required": False,
        "uncertain_commit": False,
        "requires_new_effect": False,
        "deterministic_failure": False,
        "direct_feedback": False,
        "transient_fault": False,
        "diagnostics_equivalent": False,
        "visible": True,
        "transport": True,
    }

    def dispatch_with_facts(fact):
        enriched = dict(fact)
        ev_name = enriched.get("event")
        call_id = enriched.get("call_id")
        if ev_name == "tool/execute.after" and call_id == "c1":
            enriched["facts"] = {
                "target": target_str,
                "selector": "read",
                "operation": "file_read",
                "digest": req_digest,
                "ref": "ref_1",
                "status": "success",
                "actor": "a",
                "epoch": 0,
                "expires_at": time.time() + 3600.0,
                "ranges": [[0, 9]],
                "complete": True,
                "truncated": False,
                "inputs": [],
                "input_coverage": True,
                "source_id": "runner-verified",
                "call_succeeded": True,
                "tool_name": "read",
                "tool_input": {"path": target_str},
                "mutated_paths": [],
                "cwd": cwd_str,
            }
        elif ev_name == "tool/execute.before" and call_id in {"c2", "c3", "c4"}:
            enriched["facts"] = {
                "target": target_str,
                "selector": "read",
                "operation": "file_read",
                "producer": "c1",
                "required": [[0, 9]],
                "source_id": "runner-verified",
                "flags": proof_flags,
                "is_final_deliverable": False,
                "cwd": cwd_str,
            }
        return opencode_v2_bridge.bound_dispatch(bridge)(binding, enriched)

    in_q: queue.Queue[str | None] = queue.Queue()
    out_q: queue.Queue[str] = queue.Queue()

    class _QueueIn:
        def readline(self, size: int = -1) -> str:
            item = in_q.get()
            return "" if item is None else item

    class _QueueOut:
        def write(self, text: str) -> int:
            out_q.put(text)
            return len(text)

        def flush(self) -> None:
            pass

    server_thread = threading.Thread(
        target=opencode_v2_bridge.serve_frames,
        args=(_QueueIn(), _QueueOut()),
        kwargs={"host": "opencode", "dispatch": dispatch_with_facts},
        daemon=True,
    )
    server_thread.start()

    env = _bun_env(tmp_path)
    env["TARGET_PATH"] = target_str
    proc = subprocess.Popen(
        [BUN, "-e", harness_script],
        cwd=str(ROOT),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.stdin is not None and proc.stdout is not None
    seen_done = False
    while True:
        line = proc.stdout.readline()
        if not line:
            break
        line = line.rstrip("\r\n")
        if line == "DONE":
            seen_done = True
            break
        if line.startswith("REQ "):
            _, req_id, payload_json = line.split(" ", 2)
            payload_obj = json.loads(payload_json)
            payload_obj["v"] = 2
            payload_obj["epoch"] = 1
            payload_obj["request_id"] = req_id
            payload_obj["deadline_ms"] = 4000
            in_q.put(json.dumps(payload_obj) + "\n")
            resp_line = out_q.get(timeout=10).strip()
            proc.stdin.write(f"RESP {req_id} {resp_line}\n")
            proc.stdin.flush()
    in_q.put(None)
    server_thread.join(timeout=5)
    stdout_rest, stderr_rest = proc.communicate(timeout=30)
    assert proc.returncode == 0, f"STDERR:\n{stderr_rest}\nOUT:\n{stdout_rest}"
    assert seen_done

    assert ("s-live", "a", "m3", "c3") not in bridge._permission_denials
    assert ("s-live", "a", "m4", "c4") not in bridge._permission_denials
    assert ("s-live", "a", "m2", "c2") in bridge._permission_denials


def test_opencode_synthetic_ctx_timeout_assistant_observe_and_main_to_build_commit(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "context_timeout_and_assistant_observe")

    from src.engine.agent_adapters.harness_identity import EXPERIMENT_LOCKED_BINARY_SHA256
    from src.engine.agent_adapters.native_session import Binding
    from src.engine.detection.redundancy.online_policy import AblationArm
    from src.engine.detection.redundancy.online_runtime import POLICY_REVISION, SemanticRuntime
    from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
    from src.harness.native_session import stop_run, submit
    from src.harness.receipt_store import SessionKey
    from src.harness.rq4_native_runner import serve_rq4_run

    class _DummyProv:
        is_available = True
        _model = "deepseek-chat"

    class _DummyF6:
        model_id = "deepseek-flash"

        def __call__(self, *a, **k):
            return {"verdict": "NO", "reason": "ok"}

    run_dir = tmp_path / "oc_3c"
    key = SessionKey(
        host="opencode",
        run_id="run-oc-3c",
        session_id="pending-root",
        actor="main",
        generation=0,
        arm=AblationArm.FULL.value,
        revision=POLICY_REVISION,
        version="2.1.2",
    )
    ledger = TrajectoryLedger(task_id="t-oc-3c", harness="opencode", model_id="deepseek-flash")
    sem = SemanticRuntime(
        _DummyProv(),
        _DummyF6(),
        "deepseek-chat",
        "deepseek-flash",
        POLICY_REVISION,
        lambda: 1e12,
        lambda row: None,
        lambda: "attempt-1",
        test_only=True,
    )
    binding = Binding(
        scope=("opencode", "run-oc-3c", "pending-root", "main", 0),
        version="2.1.2",
        arm=AblationArm.FULL,
        revision=POLICY_REVISION,
        ledger=ledger,
        audit_path=run_dir / "audit.jsonl",
        semantic=sem,
        capabilities=frozenset({"pre_tool_deny", "prompt_context"}),
        path_platform="windows",
    )
    run = serve_rq4_run(
        run_dir,
        {key: binding},
        observed_versions={"opencode": "2.1.2"},
        observed_binary_digests={"opencode": EXPERIMENT_LOCKED_BINARY_SHA256["opencode"]},
        adopt_host_session_id=True,
    )
    try:
        # Pending prompt on `main` (no delivery field) -> committed when `build` calls session/context with ctx-1
        submit(
            run_dir,
            "opencode",
            {
                "event_id": "oc-p-1",
                "event": "session/prompt",
                "session_id": "ses-oc-3c",
                "agent": "main",
                "message_id": "msg-real-1",
                "prompt": {"text": "Audit auth flow."},
                "generation": 0,
            },
            timeout_ms=3000,
        )
        submit(
            run_dir,
            "opencode",
            {
                "event_id": "oc-ctx-1",
                "event": "session/context",
                "session_id": "ses-oc-3c",
                "agent": "build",
                "message_id": "ctx-1",
                "tail_closed": True,
                "assistant_messages": [
                    {"message_id": "m-ast-1", "text": "Checking OAuth handler."}
                ],
                "generation": 0,
            },
            timeout_ms=3000,
        )
        build_key = next(k for k in run.sessions if k.session_id == "ses-oc-3c" and k.actor == "build")
        observed = run.sessions[build_key].detection_session._builder.observed_events
        assert any(ev.kind == "message" and ev.role == "user" and "Audit auth flow." in (ev.content or "") for ev in observed)
        assert any(ev.kind == "message" and ev.role == "assistant" and "Checking OAuth handler." in (ev.content or "") for ev in observed)
        run.finish()
    finally:
        stop_run(run_dir)
