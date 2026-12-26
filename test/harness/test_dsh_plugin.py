"""C42: DSH host-native waterfall, pre-step guidance and terminal receipts.

Every case imports the real TypeScript plugin under the local Bun runtime,
registers it on a fake host whose listeners use the host-native signatures,
and drives real callbacks over an in-memory bridge client.  No real host
session, model request, bridge process or network is used: the pytest side
only accepts a clean exit plus the case marker.

The plugin contract under test:

* ``pre(exec, next)`` delegates exactly once and turns only a valid denial
  into ``{kind: "deny", reason}``;
* ``post(exec, result, next)`` observes the independent result argument and
  returns the downstream decision unchanged;
* ``terminal(exec, result)`` captures a frozen snapshot synchronously and
  queues it behind every earlier write of the same session;
* ``preStep(input, next)`` enters only after the downstream decision and
  appends one sourced ``rq4-guidance`` user message under a valid lease;
* ``session/event`` consumes real sources, visible text and usage by
  sequence, settles on ``turn/end`` only and clears state on ``disposed``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DSH_PLUGIN = ROOT / "src" / "harness" / "dsh_plugin" / "index.ts"
BUN = shutil.which("bun")

_PRELUDE = r'''
import assert from "node:assert/strict";

const mod = await import(process.env.DSH_PLUGIN_URL);
assert.equal(typeof mod.install, "function", "install is exported");
assert.equal(typeof mod.apply, "function", "apply is exported");
assert.equal(
  typeof mod.clientOptionsFromEnv,
  "function",
  "clientOptionsFromEnv is exported",
);
assert.deepEqual([...mod.DSH_PLUGIN_EVENTS], [
  "tools/pre-execute",
  "tools/post-execute",
  "tools/result",
  "agent/pre-step",
  "llm/stream",
  "session/event",
]);

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function deepFreeze(value) {
  if (value !== null && typeof value === "object" && !Object.isFrozen(value)) {
    for (const key of Object.keys(value)) deepFreeze(value[key]);
    Object.freeze(value);
  }
  return value;
}

const ok = (result) => ({
  v: 2,
  epoch: 1,
  request_id: "r",
  ok: true,
  result,
  delivery_ids: [],
});

function makeHost() {
  const handlers = new Map();
  const registrations = [];
  return {
    handlers,
    registrations,
    on(name, handler) {
      const list = handlers.get(name) ?? [];
      list.push(handler);
      handlers.set(name, list);
      const registration = {
        disposed: false,
        dispose() {
          this.disposed = true;
        },
      };
      registrations.push(registration);
      return registration;
    },
  };
}

function makeClient(responder) {
  const frames = [];
  const client = {
    frames,
    closeCount: 0,
    async request(frame, deadlineMs) {
      frames.push({ frame, deadlineMs });
      return await responder(frame, frames.length);
    },
    async close() {
      client.closeCount += 1;
    },
  };
  return client;
}

async function chain(handlers, args, downstream) {
  let index = -1;
  const next = async () => {
    index += 1;
    if (index < handlers.length) {
      return await handlers[index](...args, next);
    }
    return await downstream();
  };
  return await next();
}

const callPre = (host, exec, downstream) =>
  chain(host.handlers.get("tools/pre-execute") ?? [], [exec], downstream);

const callPost = (host, exec, result, downstream) =>
  chain(
    host.handlers.get("tools/post-execute") ?? [],
    [exec, result],
    downstream,
  );

const callPreStep = (host, input, downstream) =>
  chain(host.handlers.get("agent/pre-step") ?? [], [input], downstream);

function callTerminal(host, exec, result) {
  const handlers = host.handlers.get("tools/result") ?? [];
  assert.ok(handlers.length > 0, "terminal listener is registered");
  return handlers[0](exec, result);
}

function emitSession(host, session, event) {
  for (const handler of host.handlers.get("session/event") ?? []) {
    handler(session, event);
  }
}

const framesNamed = (client, name) =>
  client.frames.filter((item) => item.frame.event.name === name);

const framesForCall = (client, callId) =>
  client.frames.filter((item) => item.frame.event.call_id === callId);

const execBase = (extra = {}) =>
  deepFreeze({
    sessionID: "s",
    runID: "run-1",
    agent: { id: "actor-1" },
    name: "read",
    arguments: { path: "a.py" },
    ...extra,
  });
'''

_CASES = {
    "pre_gate": r'''
const host = makeHost();
const client = makeClient((frame) => {
  if (frame.event.call_id === "deny") {
    return ok({ decision: "deny", reason: "redundant read" });
  }
  if (frame.event.call_id === "empty") {
    return ok({ decision: "deny", reason: "   " });
  }
  return ok({ decision: "allow" });
});
mod.install(host, client);

assert.deepEqual(
  [...host.handlers.keys()].sort(),
  [
    "agent/pre-step",
    "llm/stream",
    "session/event",
    "tools/post-execute",
    "tools/pre-execute",
    "tools/result",
  ].sort(),
);

const signal = new AbortController().signal;
const exec = execBase({
  callId: "deny",
  rootCallId: "root-call",
  signal,
  token: "process-local-secret",
});
let downstreamCalls = 0;
const decision = await callPre(host, exec, async () => {
  downstreamCalls += 1;
  return { kind: "allow" };
});
assert.deepEqual(decision, { kind: "deny", reason: "redundant read" });
assert.equal(downstreamCalls, 1, "next runs exactly once");
assert.equal(client.frames.length, 1, "one pre fact is sent");
const frame = client.frames[0].frame;
assert.deepEqual(frame.scope, {
  host: "dsh",
  run: "run-1",
  session: "s",
  actor: "actor-1",
  generation: 0,
});
assert.equal(frame.event.kind, "tool");
assert.equal(frame.event.name, "tools/pre-execute");
assert.equal(frame.event.call_id, "deny");
assert.equal(frame.event.root_call_id, "root-call");
assert.equal(frame.event.tool_name, "read");
assert.deepEqual(frame.event.tool_input, { path: "a.py" });
assert.equal(frame.event.signal, undefined, "signal stays in-process");
assert.equal(frame.event.token, undefined, "token stays in-process");
assert.equal(
  JSON.stringify(frame).includes("process-local-secret"),
  false,
  "no secret crosses the bridge",
);
assert.deepEqual(exec.arguments, { path: "a.py" }, "frozen arguments kept");

// An identical fact is replayed from memory, not sent a second time.
let replayDownstream = 0;
const replay = await callPre(host, exec, async () => {
  replayDownstream += 1;
  return { kind: "allow" };
});
assert.deepEqual(replay, { kind: "deny", reason: "redundant read" });
assert.equal(client.frames.length, 1, "the same call is not duplicated");
assert.equal(replayDownstream, 1);

// No agent: no mapping, delegate unchanged without a frame.
const noAgent = deepFreeze({
  sessionID: "s",
  runID: "run-1",
  callId: "no-agent",
  name: "read",
  arguments: { path: "b.py" },
  signal,
});
const nativeAsk = { kind: "ask", reason: "native ask" };
assert.equal(
  await callPre(host, noAgent, async () => nativeAsk),
  nativeAsk,
);
assert.equal(client.frames.length, 1);

// Downstream ask/deny keep their original meaning and are not governed.
const nativeDeny = { kind: "deny", reason: "native deny" };
assert.equal(
  await callPre(
    host,
    execBase({ callId: "deny" }),
    async () => nativeDeny,
  ),
  nativeDeny,
);
assert.equal(client.frames.length, 1, "native ask/deny sends no frame");

// A broken bridge fails open, exactly one next call.
{
  const brokenHost = makeHost();
  const brokenClient = makeClient(() => {
    throw new Error("bridge down");
  });
  mod.install(brokenHost, brokenClient);
  const base = { kind: "allow" };
  let calls = 0;
  const ret = await callPre(
    brokenHost,
    execBase({ sessionID: "s2", runID: "run-2", callId: "c2" }),
    async () => {
      calls += 1;
      return base;
    },
  );
  assert.equal(ret, base);
  assert.equal(calls, 1);
  assert.equal(brokenClient.frames.length, 1, "one failed attempt");
}

// A caller cancellation stops before the bridge.
{
  const abortHost = makeHost();
  const abortClient = makeClient(() =>
    ok({ decision: "deny", reason: "too late" }),
  );
  mod.install(abortHost, abortClient);
  const controller = new AbortController();
  controller.abort();
  const base = { kind: "allow" };
  const ret = await callPre(
    abortHost,
    execBase({
      sessionID: "s3",
      runID: "run-3",
      callId: "c3",
      signal: controller.signal,
    }),
    async () => base,
  );
  assert.equal(ret, base);
  assert.equal(abortClient.frames.length, 0);
}

// A downstream exception propagates; next is never retried.
{
  const throwHost = makeHost();
  const throwClient = makeClient(() =>
    ok({ decision: "deny", reason: "never used" }),
  );
  mod.install(throwHost, throwClient);
  let calls = 0;
  await assert.rejects(
    () =>
      callPre(
        throwHost,
        execBase({ sessionID: "s4", runID: "run-4", callId: "c4" }),
        async () => {
          calls += 1;
          throw new Error("native boom");
        },
      ),
    /native boom/,
  );
  assert.equal(calls, 1, "the downstream decision runs once");
  assert.equal(throwClient.frames.length, 0);
}

// A denial without a reason is not an effective denial.
{
  const emptyHost = makeHost();
  const emptyClient = makeClient(() =>
    ok({ decision: "deny", reason: "  " }),
  );
  mod.install(emptyHost, emptyClient);
  const base = { kind: "allow" };
  const ret = await callPre(
    emptyHost,
    execBase({
      sessionID: "s5",
      runID: "run-5",
      callId: "empty",
    }),
    async () => base,
  );
  assert.equal(ret, base);
}

// The tool body runs zero times on deny and once on allow.
{
  const toolHost = makeHost();
  const toolClient = makeClient((frame) =>
    frame.event.call_id === "blocked"
      ? ok({ decision: "deny", reason: "no" })
      : ok({ decision: "allow" }),
  );
  mod.install(toolHost, toolClient);
  let bodyRuns = 0;
  const runTool = async (callId) => {
    const verdict = await callPre(
      toolHost,
      execBase({ sessionID: "s6", runID: "run-6", callId }),
      async () => ({ kind: "allow" }),
    );
    if (verdict.kind !== "deny") bodyRuns += 1;
    return verdict;
  };
  assert.equal((await runTool("blocked")).kind, "deny");
  assert.equal((await runTool("allowed")).kind, "allow");
  assert.equal(bodyRuns, 1, "denied tool body never runs");
}
console.log("CASE_OK pre_gate");
''',
    "post_terminal": r'''
const host = makeHost();
const client = makeClient(() => ok({}));
const handle = mod.install(host, client);

const exec = execBase({ callId: "call-1", rootCallId: "root-1" });
const result = deepFreeze({
  isError: false,
  content: "a\n",
  meta: { read_bytes: 2 },
  additionalContexts: ["context-1"],
  value: { ok: true },
});
const downstream = {
  accept: true,
  block: "keep-me",
  contexts: ["downstream-context"],
  error: null,
};
let downstreamCalls = 0;
const postRet = await callPost(host, exec, result, async () => {
  downstreamCalls += 1;
  return downstream;
});
assert.equal(postRet, downstream, "post returns downstream by identity");
assert.equal(downstreamCalls, 1);
assert.equal(client.frames.length, 1);
const postFrame = client.frames[0].frame;
assert.equal(postFrame.event.kind, "tool");
assert.equal(postFrame.event.name, "tools/post-execute");
assert.equal(postFrame.event.call_id, "call-1");
assert.equal(postFrame.event.isError, false);
assert.equal(postFrame.event.content, "a\n", "content comes from result");
assert.deepEqual(postFrame.event.meta, { read_bytes: 2 });
assert.deepEqual(postFrame.event.additionalContexts, ["context-1"]);
assert.deepEqual(postFrame.event.value, { ok: true });
assert.deepEqual(postFrame.event.tool_input, { path: "a.py" });

// terminal is synchronous and captures the snapshot before mutation.
const mutable = {
  isError: true,
  content: "partial",
  error: { message: "boom", info: { stage: "write" } },
  meta: { writes: 1 },
  additionalContexts: ["terminal-context"],
};
const terminalRet = callTerminal(host, exec, mutable);
assert.equal(terminalRet, undefined, "terminal returns undefined");
assert.equal(terminalRet instanceof Promise, false, "terminal is synchronous");
mutable.content = "mutated";
mutable.error.message = "mutated";
await sleep(20);
const terminals = framesNamed(client, "tools/result");
assert.equal(terminals.length, 1);
const terminalFrame = terminals[0].frame;
assert.equal(terminalFrame.event.kind, "terminal");
assert.equal(terminalFrame.event.isError, true);
assert.equal(terminalFrame.event.content, "partial");
assert.equal(terminalFrame.event.error.message, "boom");
assert.deepEqual(terminalFrame.event.error.info, { stage: "write" });
assert.deepEqual(terminalFrame.event.meta, { writes: 1 });
assert.deepEqual(terminalFrame.event.additionalContexts, [
  "terminal-context",
]);

// A repeated identical terminal fact is not sent twice.
callTerminal(host, exec, { isError: true, content: "again" });
await sleep(20);
assert.equal(framesNamed(client, "tools/result").length, 1);

// Early exit: a result-only call is still one terminal snapshot.
const early = execBase({ callId: "early" });
callTerminal(host, early, deepFreeze({ isError: false, value: 7 }));
await sleep(20);
const earlyFrames = framesForCall(client, "early");
assert.equal(earlyFrames.length, 1);
assert.equal(earlyFrames[0].frame.event.isError, false);
assert.equal(earlyFrames[0].frame.event.value, 7);

// A frozen terminal failure reverses an earlier post success.
const flip = execBase({ callId: "flip" });
await callPost(
  host,
  flip,
  deepFreeze({ isError: false, content: "success" }),
  async () => ({ accept: true }),
);
callTerminal(
  host,
  flip,
  deepFreeze({
    isError: true,
    error: { message: "late failure", info: { stage: "flush" } },
  }),
);
await sleep(20);
const flipFrames = framesForCall(client, "flip");
assert.deepEqual(
  flipFrames.map((item) => item.frame.event.name),
  ["tools/post-execute", "tools/result"],
);
assert.equal(flipFrames[1].frame.event.isError, true);
assert.equal(flipFrames[1].frame.event.error.message, "late failure");

// A post downstream error propagates; next runs once and no stale fact
// is recorded for that call.
let postCalls = 0;
await assert.rejects(
  () =>
    callPost(
      host,
      execBase({ callId: "post-error" }),
      deepFreeze({ isError: false }),
      async () => {
        postCalls += 1;
        throw new Error("post downstream");
      },
    ),
  /post downstream/,
);
assert.equal(postCalls, 1);
assert.equal(framesForCall(client, "post-error").length, 0);

// An unknown missing isError never becomes a synthetic success.
callTerminal(host, execBase({ callId: "unknown" }), { content: "x" });
await sleep(20);
assert.equal(framesForCall(client, "unknown").length, 0);
assert.ok(
  handle.gaps.some((gap) => gap.error_code.includes("TERMINAL")),
  "the unknown terminal state is recorded as a gap",
);

// A denied call still forwards its post and terminal receipts.
{
  const deniedHost = makeHost();
  const deniedClient = makeClient((frame) =>
    frame.event.name === "tools/pre-execute"
      ? ok({ decision: "deny", reason: "no" })
      : ok({}),
  );
  mod.install(deniedHost, deniedClient);
  const deniedExec = execBase({ callId: "denied-1" });
  const denyDecision = await callPre(
    deniedHost,
    deniedExec,
    async () => ({ kind: "allow" }),
  );
  assert.equal(denyDecision.kind, "deny");
  const postDecision = { accept: false, block: "denied" };
  assert.equal(
    await callPost(
      deniedHost,
      deniedExec,
      deepFreeze({ isError: false, content: "stdout" }),
      async () => postDecision,
    ),
    postDecision,
  );
  callTerminal(
    deniedHost,
    deniedExec,
    deepFreeze({ isError: true, error: { message: "denied result" } }),
  );
  await sleep(20);
  assert.deepEqual(
    framesForCall(deniedClient, "denied-1").map(
      (item) => item.frame.event.name,
    ),
    ["tools/pre-execute", "tools/post-execute", "tools/result"],
  );
}
console.log("CASE_OK post_terminal");
''',
    "pre_step": r'''
const host = makeHost();
const client = makeClient((frame) =>
  frame.event.name === "agent/pre-step"
    ? ok({
        lease: "lease-1",
        additionalContexts: ["avoid the duplicate read"],
      })
    : ok({}),
);
mod.install(host, client);

const rejectDecision = { kind: "reject", reason: "idle", marker: "keep" };
const rejectRet = await callPreStep(
  host,
  deepFreeze({
    sessionID: "s",
    runID: "run-1",
    agent: { id: "actor-1" },
    turn: "turn-1",
    step: "step-0",
    messages: [],
    signal: new AbortController().signal,
    modelSelection: { model: "test" },
  }),
  async () => rejectDecision,
);
assert.equal(rejectRet, rejectDecision);
assert.equal(client.frames.length, 0, "reject never queries guidance");

const original = deepFreeze([
  { id: "m1", role: "assistant", content: [{ type: "text", text: "prior" }] },
]);
const enterDecision = {
  kind: "enter",
  messages: original,
  startsRequestSeries: true,
  marker: "preserve",
};
const entered = await callPreStep(
  host,
  deepFreeze({
    sessionID: "s",
    runID: "run-1",
    agent: { id: "actor-1" },
    turn: "turn-1",
    step: "step-1",
    messages: original,
  }),
  async () => enterDecision,
);
assert.equal(entered.kind, "enter");
assert.equal(entered.marker, "preserve", "all downstream fields kept");
assert.equal(entered.startsRequestSeries, true);
assert.equal(entered.messages.length, 2);
const guidance = entered.messages[1];
assert.equal(guidance.role, "user");
assert.equal(guidance.source.kind, "rq4-guidance");
assert.deepEqual(guidance.content, [
  { type: "text", text: "avoid the duplicate read" },
]);
assert.equal(typeof guidance.id, "string");
assert.notEqual(guidance.id.length, 0);
assert.equal(original.length, 1, "the host message array is not rewritten");
const stepFrame = framesNamed(client, "agent/pre-step")[0].frame;
assert.equal(stepFrame.scope.actor, "actor-1");
assert.equal(stepFrame.event.kind, "lifecycle");
assert.equal(stepFrame.event.turn_id, "turn-1");
assert.equal(stepFrame.event.step_id, "step-1");
assert.equal(stepFrame.event.signal, undefined);
assert.equal(
  JSON.stringify(stepFrame).includes("modelSelection"),
  false,
  "model selection never crosses the bridge",
);

// Without a valid lease the guidance is not injected.
{
  const bareHost = makeHost();
  const bareClient = makeClient(() =>
    ok({ additionalContexts: ["unleased guidance"] }),
  );
  mod.install(bareHost, bareClient);
  const bareEnter = { kind: "enter", messages: [], startsRequestSeries: false };
  const ret = await callPreStep(
    bareHost,
    deepFreeze({
      sessionID: "s2",
      runID: "run-2",
      agent: { id: "actor-1" },
      turn: "turn-2",
      step: "step-a",
      messages: [],
    }),
    async () => bareEnter,
  );
  assert.equal(ret, bareEnter);
  assert.equal(ret.messages.length, 0);
}

// A rejecting downstream pre-step is not swallowed or retried.
{
  const rejectHost = makeHost();
  const rejectClient = makeClient(() =>
    ok({ lease: "lease-3", additionalContexts: ["never injected"] }),
  );
  mod.install(rejectHost, rejectClient);
  await assert.rejects(
    () =>
      callPreStep(
        rejectHost,
        deepFreeze({
          sessionID: "s3",
          runID: "run-3",
          agent: { id: "actor-1" },
          turn: "turn-3",
          step: "step-b",
          messages: [],
        }),
        async () => {
          throw new Error("pre-step rejected");
        },
      ),
    /pre-step rejected/,
  );
  assert.equal(rejectClient.frames.length, 0);
}
console.log("CASE_OK pre_step");
''',
    "queue_lifecycle": r'''
const host = makeHost();
let releaseTerminal;
const terminalGate = new Promise((resolve) => {
  releaseTerminal = resolve;
});
const client = makeClient(async (frame) => {
  if (frame.event.name === "tools/result") {
    await terminalGate;
    return ok({});
  }
  if (frame.event.name === "tools/pre-execute") {
    return ok({ decision: "deny", reason: "after settle" });
  }
  return ok({});
});
const handle = mod.install(host, client);

// A terminal queued first must settle before the next pre decision.
callTerminal(
  host,
  execBase({ callId: "c0" }),
  deepFreeze({ isError: false, value: "done" }),
);
await sleep(5);
assert.equal(client.frames.length, 1, "the terminal write started");
const prePromise = callPre(
  host,
  execBase({ callId: "c1", arguments: { path: "next.py" } }),
  async () => ({ kind: "allow" }),
);
await sleep(10);
assert.equal(
  client.frames.length,
  1,
  "pre waits behind the queued terminal write",
);
releaseTerminal();
const decision = await prePromise;
assert.deepEqual(decision, { kind: "deny", reason: "after settle" });
assert.equal(client.frames.length, 2);
assert.equal(client.frames[0].frame.event.name, "tools/result");
assert.equal(client.frames[1].frame.event.name, "tools/pre-execute");
assert.ok(
  client.frames[1].frame.seq > client.frames[0].frame.seq,
  "per-session sequence stays monotonic",
);

// Session events are consumed by seq; attempt text is usage only.
emitSession(host, { id: "s", runID: "run-1", agent: { id: "a" } }, {
  type: "step/start",
  seq: 1,
  data: { turn: "turn-1", step: "step-1" },
});
emitSession(host, { id: "s" }, {
  type: "user/message",
  seq: 2,
  data: {
    source: { kind: "human", id: "u1" },
    content: [{ type: "text", text: "hello" }],
  },
});
emitSession(host, { id: "s" }, {
  type: "assistant/message",
  seq: 3,
  data: {
    content: [
      { type: "text", text: "visible answer" },
      { type: "reasoning", text: "hidden reasoning" },
    ],
  },
});
emitSession(host, { id: "s" }, {
  type: "assistant/attempt",
  seq: 4,
  data: {
    text: "attempt text",
    usage: { input_tokens: 5, output_tokens: 7 },
  },
});
emitSession(host, { id: "s" }, {
  type: "assistant/message",
  seq: 2,
  data: { content: [{ type: "text", text: "stale" }] },
});
const snapshot = handle.snapshot("s");
assert.deepEqual(snapshot.userSources, [{ kind: "human", id: "u1" }]);
assert.deepEqual(snapshot.assistantTexts, ["visible answer"]);
assert.deepEqual(snapshot.usage, [{ input_tokens: 5, output_tokens: 7 }]);
assert.equal(snapshot.turn, "turn-1");
assert.equal(snapshot.step, "step-1");

// turn-stopping never settles the turn early.
emitSession(host, { id: "s" }, {
  type: "turn-stopping",
  seq: 5,
  data: { turn: "turn-1", reason: "stop" },
});
await sleep(5);
assert.equal(framesNamed(client, "agent/turn-end").length, 0);
assert.equal(handle.snapshot("s").reason, null);

// The real turn/end is handed to the runner once.
emitSession(host, { id: "s" }, {
  type: "turn/end",
  seq: 6,
  data: { turn: "turn-1", reason: "completed" },
});
await sleep(20);
const endings = framesNamed(client, "agent/turn-end");
assert.equal(endings.length, 1);
assert.equal(endings[0].frame.event.kind, "lifecycle");
assert.equal(endings[0].frame.event.turn_id, "turn-1");
assert.equal(endings[0].frame.event.reason, "completed");
assert.equal(handle.snapshot("s").reason, "completed");

// No fabricated session boundary: the retired hooks are never registered.
assert.equal(host.handlers.has("session/end"), false);
assert.equal(host.handlers.has("agent/turn-end"), false);
assert.equal(
  client.frames.some((item) => item.frame.event.name === "session/end"),
  false,
);

// disposed clears only the local session state.
emitSession(host, { id: "s" }, { type: "disposed", seq: 7, data: {} });
assert.equal(handle.snapshot("s"), null);
emitSession(host, { id: "s" }, {
  type: "user/message",
  seq: 1,
  data: { source: { kind: "human" } },
});
assert.deepEqual(handle.snapshot("s").userSources, [{ kind: "human" }]);

// Unloading disposes every registration and closes the client once.
await handle.cleanup();
await handle.cleanup();
assert.equal(client.closeCount, 1);
assert.ok(host.registrations.every((item) => item.disposed));
console.log("CASE_OK queue_lifecycle");
''',
    "apply_config": r'''
const spaced = "C:/Program Files/Python/python.exe";
const options = mod.clientOptionsFromEnv({
  RQ4_PYTHON_BIN: spaced,
  RQ4_REPO_ROOT: process.env.TEST_REPO_ROOT,
  RQ4_BRIDGE_TIMEOUT_MS: "1234",
});
assert.equal(
  options.python,
  spaced,
  "the interpreter path is one absolute command",
);
assert.equal(options.module, "src.harness.dsh_bridge");
assert.equal(options.root, process.env.TEST_REPO_ROOT);
assert.equal(options.timeoutMs, 1234);

// A missing or unusable interpreter refuses the experiment cell and leaves
// the host on its native route.
const missingHost = makeHost();
const previous = process.env.RQ4_PYTHON_BIN;
process.env.RQ4_PYTHON_BIN = process.env.TEST_MISSING_PYTHON;
mod.apply(missingHost);
assert.equal(missingHost.handlers.size, 0, "no listener without a bridge");
assert.equal(missingHost.registrations.length, 0);

// A real absolute executable registers the five native listeners only.
process.env.RQ4_PYTHON_BIN = process.env.TEST_PYTHON;
const usableHost = makeHost();
mod.apply(usableHost);
assert.deepEqual(
  [...usableHost.handlers.keys()].sort(),
  [
    "agent/pre-step",
    "llm/stream",
    "session/event",
    "tools/post-execute",
    "tools/pre-execute",
    "tools/result",
  ].sort(),
);
assert.equal(usableHost.handlers.has("tools/in-flight"), false);
assert.equal(usableHost.handlers.has("tools/execute"), false);
if (previous === undefined) {
  delete process.env.RQ4_PYTHON_BIN;
} else {
  process.env.RQ4_PYTHON_BIN = previous;
}
console.log("CASE_OK apply_config");
''',
    "pinned_real_objects": r'''
const prevRunId = process.env.RQ4_RUN_ID;
process.env.RQ4_RUN_ID = "run-launcher-99";
try {
  const host = makeHost();
  const client = makeClient((frame) => {
    if (frame.event.name === "tools/pre-execute" && frame.event.call_id === "c-deny") {
      return ok({ decision: "deny", reason: "already read in this turn" });
    }
    if (frame.event.name === "agent/pre-step" && frame.event.step_id === "1") {
      return ok({ lease: "lease-step-1", additionalContexts: ["check cached fact"] });
    }
    return ok({ decision: "allow" });
  });
  const handle = mod.install(host, client);

  const realSession = {
    id: "dsh-sess-real",
    header: {
      id: "dsh-sess-real",
      cwd: "E:/worktrees/demo",
    },
  };
  const realAgent = {
    id: "main-agent",
    session: realSession,
  };

  // Numeric turn=0 and step=0 must be accepted (0 is valid, not falsy).
  emitSession(host, realSession, {
    type: "turn/start",
    seq: 1,
    data: { turn: 0 },
  });
  emitSession(host, realSession, {
    type: "step/start",
    seq: 2,
    data: { turn: 0, step: 0 },
  });

  // Step 0 pre-step with numeric turn=0, step=0 and nested agent.session.
  const step0 = await callPreStep(
    host,
    deepFreeze({
      agent: realAgent,
      turn: 0,
      step: 0,
      messages: [],
      signal: new AbortController().signal,
    }),
    async () => ({ kind: "enter", messages: [] }),
  );
  assert.equal(step0.kind, "enter");

  // Step 1 pre-step in the SAME turn=0 must NOT collide on event_id or cache.
  emitSession(host, realSession, {
    type: "step/start",
    seq: 3,
    data: { turn: 0, step: 1 },
  });
  const step1 = await callPreStep(
    host,
    deepFreeze({
      agent: realAgent,
      turn: 0,
      step: 1,
      messages: [],
    }),
    async () => ({ kind: "enter", messages: [] }),
  );
  assert.equal(step1.messages.length, 1);
  assert.equal(step1.messages[0].source.kind, "rq4-guidance");

  const preSteps = framesNamed(client, "agent/pre-step");
  assert.equal(preSteps.length, 2, "two steps in turn 0 emit two distinct pre-step frames");
  assert.notEqual(preSteps[0].frame.event_id, preSteps[1].frame.event_id);
  assert.equal(preSteps[0].frame.event.turn_id, "0");
  assert.equal(preSteps[0].frame.event.step_id, "0");
  assert.equal(preSteps[1].frame.event.step_id, "1");
  assert.equal(preSteps[0].frame.scope.run, "run-launcher-99");

  // Real pinned ToolExecution object: NO top-level sessionID/runID/turnID/cwd!
  const pinnedExec = deepFreeze({
    agent: realAgent,
    callId: "c-deny",
    rootCallId: "rc-1",
    name: "read",
    arguments: { path: "README.md" },
    signal: new AbortController().signal,
  });
  const preVerdict = await callPre(host, pinnedExec, async () => ({ kind: "allow" }));
  assert.deepEqual(preVerdict, { kind: "deny", reason: "already read in this turn" });

  const preFrames = framesForCall(client, "c-deny");
  assert.equal(preFrames.length, 1);
  assert.equal(preFrames[0].frame.scope.session, "dsh-sess-real");
  assert.equal(preFrames[0].frame.scope.run, "run-launcher-99");
  assert.equal(preFrames[0].frame.scope.actor, "main-agent");
  assert.equal(preFrames[0].frame.event.turn_id, "0");
  assert.equal(preFrames[0].frame.event.step_id, "1");
  assert.equal(preFrames[0].frame.event.cwd, "E:/worktrees/demo");

  // Advance to turn=1, step=0 before late terminal arrives for c-deny.
  emitSession(host, realSession, {
    type: "step/start",
    seq: 4,
    data: { turn: 1, step: 0 },
  });
  callTerminal(host, pinnedExec, deepFreeze({ isError: false, content: "late" }));
  await sleep(20);
  const cDenyFrames = framesForCall(client, "c-deny");
  assert.equal(cDenyFrames.length, 2);
  assert.equal(cDenyFrames[1].frame.event.name, "tools/result");
  assert.equal(cDenyFrames[1].frame.event.turn_id, "0", "terminal keeps frozen start turn");
  assert.equal(cDenyFrames[1].frame.event.step_id, "1", "terminal keeps frozen start step");

  // Subagent exec with header.parentSession forwards parent_session_id.
  const subExec = deepFreeze({
    agent: {
      id: "sub-agent-1",
      session: {
        id: "dsh-sub-1",
        header: {
          id: "dsh-sub-1",
          parentSession: "dsh-sess-real",
          origin: "subagent",
          delegationDepth: 1,
          cwd: "E:/worktrees/demo",
        },
      },
    },
    callId: "c-sub",
    rootCallId: "rc-sub",
    name: "read",
    arguments: { path: "sub.py" },
    signal: new AbortController().signal,
  });
  await callPre(host, subExec, async () => ({ kind: "allow" }));
  const subFrames = framesForCall(client, "c-sub");
  assert.equal(subFrames.length, 1);
  assert.equal(subFrames[0].frame.scope.session, "dsh-sub-1");
  assert.equal(subFrames[0].frame.scope.actor, "sub-agent-1");
  assert.equal(subFrames[0].frame.scope.run, "run-launcher-99");
  assert.equal(subFrames[0].frame.event.parent_session_id, "dsh-sess-real");

  // Real DSH session events: message.content, stream.usage, object turn/end reason.
  emitSession(host, realSession, {
    type: "assistant/message",
    seq: 5,
    data: {
      turn: 0,
      step: 1,
      message: {
        content: [{ type: "text", text: "pinned visible text" }],
      },
    },
  });
  emitSession(host, realSession, {
    type: "assistant/attempt",
    seq: 6,
    data: {
      turn: 0,
      step: 1,
      stream: { usage: { input_tokens: 11, output_tokens: 22 } },
    },
  });
  emitSession(host, realSession, {
    type: "assistant/attempt",
    seq: 7,
    data: {
      turn: 0,
      step: 1,
      stream: [
        { type: "text_delta", text: "ignored" },
        { usage: { input_tokens: 33, output_tokens: 44 } },
      ],
    },
  });
  emitSession(host, realSession, {
    type: "turn/end",
    seq: 8,
    data: {
      turn: 0,
      reason: { kind: "completed" },
    },
  });
  await sleep(20);
  const snap = handle.snapshot("dsh-sess-real");
  assert.deepEqual(snap.assistantTexts, ["pinned visible text"]);
  assert.deepEqual(snap.usage, [
    { input_tokens: 11, output_tokens: 22 },
    { input_tokens: 33, output_tokens: 44 },
  ]);
  assert.equal(snap.reason, "completed");
  const endings = framesNamed(client, "agent/turn-end");
  assert.equal(endings.length, 1);
  assert.equal(endings[0].frame.event.turn_id, "0");
  assert.equal(endings[0].frame.event.reason, "completed");
} finally {
  if (prevRunId === undefined) {
    delete process.env.RQ4_RUN_ID;
  } else {
    process.env.RQ4_RUN_ID = prevRunId;
  }
}
console.log("CASE_OK pinned_real_objects");
''',
    "unref_exit_and_dispose": r'''
const { PassThrough } = await import("node:stream");
const bridgeMod = await import(new URL("../bridge_client.ts", process.env.DSH_PLUGIN_URL).href);
const calls = { childRef: 0, childUnref: 0, inRef: 0, inUnref: 0, outRef: 0, outUnref: 0, errRef: 0, errUnref: 0 };
const wrapStream = (kind, onWrite) => {
  const s = new PassThrough();
  if (onWrite) {
    s.write = (chunk, cb) => {
      onWrite(chunk);
      if (typeof cb === "function") cb(null);
      return true;
    };
  }
  s.ref = () => { calls[kind + "Ref"] += 1; };
  s.unref = () => { calls[kind + "Unref"] += 1; };
  return s;
};
const outStream = wrapStream("out");
const errStream = wrapStream("err");
const inStream = wrapStream("in", (chunk) => {
  const req = JSON.parse(String(chunk).trim());
  queueMicrotask(() => {
    outStream.push(JSON.stringify({ v: 2, epoch: req.epoch, request_id: req.request_id, ok: true, result: { action: "allow" }, delivery_ids: [] }) + "\n");
  });
});
const fakeChild = {
  stdin: inStream,
  stdout: outStream,
  stderr: errStream,
  killed: false,
  on() {},
  kill() { this.killed = true; },
  ref() { calls.childRef += 1; },
  unref() { calls.childUnref += 1; },
};
const bc = new bridgeMod.BridgeClient({
  python: process.env.TEST_PYTHON,
  root: process.env.TEST_REPO_ROOT,
  module: "src.harness.dsh_bridge",
  timeoutMs: 1000,
  spawnFn: () => fakeChild,
});
const reply = await bc.request({ seq: 1, event_id: "ev-ref-1", scope: { session: "s1", run: "r1" }, event: { name: "agent/pre-step" } }, 1000);
assert.equal(reply.ok, true);
assert.ok(calls.childRef >= 1 && calls.inRef >= 1 && calls.outRef >= 1 && calls.errRef >= 1);
assert.ok(calls.childUnref >= 1 && calls.inUnref >= 1 && calls.outUnref >= 1 && calls.errUnref >= 1);
await bc.close();

// Verify apply() registers effect disposal without polluting native ctx.on listeners.
const disposedHost = makeHost();
let effectDispose = null;
disposedHost.effect = (fn) => { effectDispose = fn(); };
const prevPy = process.env.RQ4_PYTHON_BIN;
process.env.RQ4_PYTHON_BIN = process.env.TEST_PYTHON;
try {
  mod.apply(disposedHost);
  assert.equal(typeof effectDispose, "function");
  assert.deepEqual([...disposedHost.handlers.keys()].sort(), [
    "agent/pre-step",
    "llm/stream",
    "session/event",
    "tools/post-execute",
    "tools/pre-execute",
    "tools/result",
  ]);
  effectDispose();
} finally {
  if (prevPy === undefined) delete process.env.RQ4_PYTHON_BIN;
  else process.env.RQ4_PYTHON_BIN = prevPy;
}
console.log("CASE_OK unref_exit_and_dispose");
''',
    "message_forwarding_and_timeout_budget": r'''
const prevTimeout = process.env.RQ4_BRIDGE_TIMEOUT_MS;
process.env.RQ4_BRIDGE_TIMEOUT_MS = "30000";
try {
  const client = makeClient(() => okReply({ action: "allow" }));
  const host = makeHost();
  const opts = mod.clientOptionsFromEnv(process.env);
  assert.equal(opts.timeoutMs, 30000);
  mod.install(host, { ...client, timeoutMs: opts.timeoutMs });

  emitSession(host, { id: "s-msg", runID: "r-msg", agent: { id: "dsh-main" } }, {
    type: "user/message",
    seq: 1,
    data: { id: "m-human", source: { kind: "user" }, content: [{ type: "text", text: "Fix bug now" }] },
  });
  emitSession(host, { id: "s-msg" }, {
    type: "user/message",
    seq: 2,
    data: { id: "m-sys", source: { kind: "system-reminder" }, content: [{ type: "text", text: "<system-reminder>ignore</system-reminder>" }] },
  });
  emitSession(host, { id: "s-msg" }, {
    type: "assistant/message",
    seq: 3,
    data: { id: "m-ast", content: [{ type: "text", text: "Checking files." }] },
  });
  await sleep(25);

  const userFrames = framesNamed(client, "user/message");
  assert.equal(userFrames.length, 2, "human and system user/message must forward");
  assert.equal(userFrames[0].deadlineMs, 30000);
  assert.equal(userFrames[0].frame.event.origin, "human");
  assert.equal(userFrames[0].frame.event.visible_text, "Fix bug now");
  assert.equal(userFrames[1].frame.event.origin, "system");

  const assistantFrames = framesNamed(client, "assistant/message");
  assert.equal(assistantFrames.length, 1);
  assert.equal(assistantFrames[0].deadlineMs, 30000);
  assert.equal(assistantFrames[0].frame.event.visible_text, "Checking files.");
} finally {
  if (prevTimeout === undefined) delete process.env.RQ4_BRIDGE_TIMEOUT_MS;
  else process.env.RQ4_BRIDGE_TIMEOUT_MS = prevTimeout;
}
console.log("CASE_OK message_forwarding_and_timeout_budget");
''',
    "visible_denied_results": r'''
const host = makeHost();
const client = makeClient((frame) => {
  if (frame.event.name === "tools/pre-execute" && (frame.event.call_id === "c-denied" || frame.event.call_id === "c-rel")) {
    return ok({ decision: "deny", reason: "redundant read of a.py" });
  }
  if (frame.event.name === "tools/pre-execute" && frame.event.call_id === "c-other") {
    return ok({ decision: "deny", reason: "duplicate write" });
  }
  return ok({});
});
const handle = mod.install(host, client);

const toolResult = (callId, reason, extra = {}) =>
  deepFreeze({
    id: "tr-" + callId,
    role: "tool",
    source: { kind: "tool", callId },
    toolCallId: callId,
    content: [{ type: "text", text: "Error: " + reason }],
    isError: true,
    ...extra,
  });

const streamOptions = (sessionID, actor, messages, extra = {}) =>
  deepFreeze({
    sessionID,
    runID: "run-1",
    agent: { id: actor },
    messages,
    signal: new AbortController().signal,
    ...extra,
  });

const opaqueStream = () =>
  new Proxy({}, {
    get() {
      throw new Error("the plugin must never read the native stream");
    },
  });

const callLlm = (options, downstream) => {
  const handlers = host.handlers.get("llm/stream") ?? [];
  assert.equal(handlers.length, 1, "one native llm/stream listener");
  let calls = 0;
  const next = () => {
    calls += 1;
    return downstream();
  };
  const ret = handlers[0](options, next);
  return { ret, calls };
};

let seq = 0;
const emitAssistant = async (sessionId, actor, text) => {
  seq += 1;
  emitSession(host, { id: sessionId, agent: { id: actor } }, {
    type: "assistant/message",
    seq,
    data: {
      id: `ast-${seq}`,
      content: [{ type: "text", text }],
    },
  });
  await sleep(20);
  const frames = framesNamed(client, "assistant/message");
  return frames[frames.length - 1].frame;
};

const exact = "redundant read of a.py";

// A plugin denial is recorded with its call identity and reason.
const deniedExec = execBase({ sessionID: "s-vis", callId: "c-denied" });
const denied = await callPre(host, deniedExec, async () => ({ kind: "allow" }));
assert.deepEqual(denied, { kind: "deny", reason: exact });

// Terminal and post receipts with error-looking content do not make it visible.
callTerminal(
  host,
  deniedExec,
  deepFreeze({
    isError: true,
    content: [{ type: "text", text: "Error: " + exact }],
    error: { message: exact },
  }),
);
const postDecision = await callPost(
  host,
  deniedExec,
  deepFreeze({
    isError: true,
    content: [{ type: "text", text: "Error: " + exact }],
  }),
  async () => ({ accept: true }),
);
assert.equal(postDecision.accept, true);
await sleep(10);
assert.equal(
  (await emitAssistant("s-vis", "actor-1", "no request yet")).event
    .visible_denied_call_ids,
  undefined,
  "post/terminal alone never reports visibility",
);

// Pre-step extraction is retired: enter messages alone never report.
{
  const enterMessages = deepFreeze([toolResult("c-denied", exact)]);
  const enterDecision = { kind: "enter", messages: enterMessages };
  const entered = await callPreStep(
    host,
    deepFreeze({
      sessionID: "s-vis",
      runID: "run-1",
      agent: { id: "actor-1" },
      turn: "turn-1",
      step: "step-1",
      messages: enterMessages,
    }),
    async () => enterDecision,
  );
  assert.equal(entered, enterDecision);
  const preStepFrames = framesNamed(client, "agent/pre-step");
  assert.equal(
    preStepFrames[preStepFrames.length - 1].frame.event
      .visible_denied_call_ids,
    undefined,
    "agent/pre-step is not proof of visibility",
  );
}

// Negative llm/stream requests: next runs once, the exact stream returns, and
// no visibility is attached to the following assistant/message.
const negativeCases = [
  [
    "wrong role",
    streamOptions("s-vis", "actor-1", [
      {
        id: "u1",
        role: "user",
        source: { kind: "tool", callId: "c-denied" },
        toolCallId: "c-denied",
        content: [{ type: "text", text: "Error: " + exact }],
        isError: true,
      },
    ]),
    "s-vis",
    "actor-1",
  ],
  [
    "wrong call id",
    streamOptions("s-vis", "actor-1", [
      toolResult("c-other", exact),
    ]),
    "s-vis",
    "actor-1",
  ],
  [
    "not an error result",
    streamOptions("s-vis", "actor-1", [
      toolResult("c-denied", exact, { isError: false }),
    ]),
    "s-vis",
    "actor-1",
  ],
  [
    "wrong reason",
    streamOptions("s-vis", "actor-1", [
      toolResult("c-denied", "ordinary failure"),
    ]),
    "s-vis",
    "actor-1",
  ],
  [
    "other session",
    streamOptions("s-other", "actor-1", [
      toolResult("c-denied", exact),
    ]),
    "s-other",
    "actor-1",
  ],
  [
    "wrong actor",
    streamOptions("s-vis", "actor-2", [
      toolResult("c-denied", exact),
    ]),
    "s-vis",
    "actor-2",
  ],
];
for (const [label, options, sessionId, actor] of negativeCases) {
  const stream = opaqueStream();
  const result = callLlm(options, () => stream);
  assert.equal(result.ret, stream, `${label}: stream returned by identity`);
  assert.equal(result.calls, 1, `${label}: next runs exactly once`);
  const assistant = await emitAssistant(sessionId, actor, label);
  assert.equal(
    assistant.event.visible_denied_call_ids,
    undefined,
    `${label}: never reports visibility`,
  );
}

// A native denial is not a plugin denial.
const nativeExec = execBase({ sessionID: "s-vis", callId: "c-native" });
const nativeVerdict = await callPre(host, nativeExec, async () => ({
  kind: "deny",
  reason: "native policy denial",
}));
assert.equal(nativeVerdict.reason, "native policy denial");
{
  const stream = opaqueStream();
  const result = callLlm(
    streamOptions("s-vis", "actor-1", [
      toolResult("c-native", "native policy denial"),
    ]),
    () => stream,
  );
  assert.equal(result.ret, stream);
  assert.equal(
    (await emitAssistant("s-vis", "actor-1", "native denial")).event
      .visible_denied_call_ids,
    undefined,
  );
}

// Cancelled request: next still runs once exactly and the stream is returned.
{
  const controller = new AbortController();
  controller.abort();
  const stream = opaqueStream();
  const result = callLlm(
    streamOptions(
      "s-vis",
      "actor-1",
      [toolResult("c-denied", exact)],
      { signal: controller.signal },
    ),
    () => stream,
  );
  assert.equal(result.ret, stream);
  assert.equal(result.calls, 1);
  assert.equal(
    (await emitAssistant("s-vis", "actor-1", "aborted request")).event
      .visible_denied_call_ids,
    undefined,
  );
}

// Failed request (next throws): the host error propagates unchanged, next ran
// once, and its matching tool result never becomes visible.
{
  const boom = new Error("native stream failure");
  let calls = 0;
  const handler = host.handlers.get("llm/stream")[0];
  assert.throws(
    () =>
      handler(
        streamOptions("s-vis", "actor-1", [toolResult("c-denied", exact)]),
        () => {
          calls += 1;
          throw boom;
        },
      ),
    /native stream failure/,
  );
  assert.equal(calls, 1);
  assert.equal(
    (await emitAssistant("s-vis", "actor-1", "failed request")).event
      .visible_denied_call_ids,
    undefined,
  );
}

// Positive: only the native llm/stream request boundary confirms visibility;
// the id rides on the session's subsequent assistant/message event.
{
  const messages = deepFreeze([
    { id: "a2", role: "assistant", content: [{ type: "text", text: "calling" }] },
    toolResult("c-denied", exact),
  ]);
  const options = streamOptions("s-vis", "actor-1", messages);
  const beforeFrames = client.frames.length;
  const stream = opaqueStream();
  const result = callLlm(options, () => stream);
  assert.equal(result.ret, stream, "the original stream is returned as-is");
  assert.equal(result.calls, 1, "next runs exactly once");
  assert.equal(client.frames.length, beforeFrames, "llm/stream sends no frame");
  assert.equal(options.messages, messages, "request options are not rewritten");
  const positive = await emitAssistant("s-vis", "actor-1", "visible answer");
  assert.deepEqual(positive.event.visible_denied_call_ids, ["c-denied"]);
  assert.equal(
    JSON.stringify(positive).includes(exact),
    false,
    "only call ids cross the bridge, never reason or raw messages",
  );
}

// The confirmation is consumed by one assistant/message, never replayed.
assert.equal(
  (await emitAssistant("s-vis", "actor-1", "next answer")).event
    .visible_denied_call_ids,
  undefined,
);

// Two denials: only exact reasons match, in message order, IDs only.
const otherExec = execBase({ sessionID: "s-vis", callId: "c-other" });
await callPre(host, otherExec, async () => ({ kind: "allow" }));
{
  const stream = opaqueStream();
  const result = callLlm(
    streamOptions("s-vis", "actor-1", [
      toolResult("c-other", "wrong reason"),
      toolResult("c-denied", exact),
      toolResult("c-other", "duplicate write"),
    ]),
    () => stream,
  );
  assert.equal(result.ret, stream);
  assert.equal(result.calls, 1);
  const two = await emitAssistant("s-vis", "actor-1", "two ids");
  assert.deepEqual(two.event.visible_denied_call_ids, [
    "c-denied",
    "c-other",
  ]);
}

// Expired: a match cleared by turn/end is not attached afterwards.
{
  const stream = opaqueStream();
  callLlm(
    streamOptions("s-vis", "actor-1", [toolResult("c-denied", exact)]),
    () => stream,
  );
  seq += 1;
  emitSession(host, { id: "s-vis", agent: { id: "actor-1" } }, {
    type: "turn/end",
    seq,
    data: { turn: "turn-1", reason: "completed" },
  });
  await sleep(20);
  assert.equal(
    (await emitAssistant("s-vis", "actor-1", "after turn end")).event
      .visible_denied_call_ids,
    undefined,
  );
}

// Wrong assistant actor never receives another actor's matched IDs.
{
  const stream = opaqueStream();
  callLlm(
    streamOptions("s-vis", "actor-1", [toolResult("c-denied", exact)]),
    () => stream,
  );
  assert.equal(
    (await emitAssistant("s-vis", "actor-2", "wrong actor")).event
      .visible_denied_call_ids,
    undefined,
  );
  seq += 1;
  emitSession(host, { id: "s-vis", agent: { id: "actor-1" } }, {
    type: "turn/end",
    seq,
    data: { turn: "turn-1", reason: "completed" },
  });
  await sleep(20);
}

// disposed clears pending matches and releases denied calls.
const relExec = execBase({ sessionID: "s-rel", callId: "c-rel" });
assert.deepEqual(
  await callPre(host, relExec, async () => ({ kind: "allow" })),
  { kind: "deny", reason: exact },
);
{
  const stream = opaqueStream();
  callLlm(
    streamOptions("s-rel", "actor-1", [toolResult("c-rel", exact)]),
    () => stream,
  );
  seq += 1;
  emitSession(host, { id: "s-rel", agent: { id: "actor-1" } }, {
    type: "disposed",
    seq,
    data: {},
  });
  assert.equal(
    (await emitAssistant("s-rel", "actor-1", "after dispose")).event
      .visible_denied_call_ids,
    undefined,
  );
}

await handle.cleanup();
console.log("CASE_OK visible_denied_results");
''',
    "native_llm_stream_identity": r'''
const host = makeHost();
const client = makeClient((frame) => {
  if (
    frame.event.name === "tools/pre-execute" &&
    (frame.event.call_id === "c-native" ||
      frame.event.call_id === "c-orphan" ||
      frame.event.call_id === "c-conflict" ||
      frame.event.call_id === "c-stale")
  ) {
    return ok({ decision: "deny", reason: "redundant native read" });
  }
  return ok({});
});
const handle = mod.install(host, client);

const exact = "redundant native read";
const toolResult = (callId, reason = exact) =>
  deepFreeze({
    id: "tr-" + callId,
    role: "tool",
    source: { kind: "tool", callId },
    toolCallId: callId,
    content: [{ type: "text", text: "Error: " + reason }],
    isError: true,
  });

// Strict upstream llm/stream options: only sessionId, signal, messages,
// toolHistory, header.config and tools (no agentId/actor/turn/step).
const nativeOptions = (sessionId, messages, extra = {}) =>
  deepFreeze({
    sessionId,
    signal: new AbortController().signal,
    messages,
    toolHistory: [],
    header: { config: { model: "deepseek-chat" } },
    tools: [],
    ...extra,
  });

const opaqueStream = () =>
  new Proxy({}, {
    get() {
      throw new Error("the plugin must never read the native stream");
    },
  });

const callLlm = (options, downstream) => {
  const handlers = host.handlers.get("llm/stream") ?? [];
  assert.equal(handlers.length, 1, "one native llm/stream listener");
  let calls = 0;
  const ret = handlers[0](options, () => {
    calls += 1;
    return downstream();
  });
  return { ret, calls };
};

let seq = 1;
const emitAssistant = async (sessionId, actor, text) => {
  seq += 1;
  emitSession(host, { id: sessionId, agent: { id: actor } }, {
    type: "assistant/message",
    seq,
    data: {
      id: `native-ast-${seq}-${text}`,
      content: [{ type: "text", text }],
    },
  });
  await sleep(20);
  const frames = framesNamed(client, "assistant/message");
  return frames[frames.length - 1].frame;
};

// Session state supplies the unique actor; the real llm/stream options carry
// no actor at all.
emitSession(host, { id: "s-native", agent: { id: "native-actor" } }, {
  type: "step/start",
  seq: 1,
  data: { turn: "turn-n", step: "step-n" },
});
const nativeExec = execBase({
  sessionID: "s-native",
  runID: "run-native",
  agent: { id: "native-actor" },
  callId: "c-native",
});
assert.deepEqual(
  await callPre(host, nativeExec, async () => ({ kind: "allow" })),
  { kind: "deny", reason: exact },
);
{
  const options = nativeOptions("s-native", [toolResult("c-native")]);
  const stream = opaqueStream();
  const result = callLlm(options, () => stream);
  assert.equal(result.ret, stream, "the original stream is returned as-is");
  assert.equal(result.calls, 1, "next runs exactly once");
  const visible = await emitAssistant(
    "s-native",
    "native-actor",
    "native answer",
  );
  assert.deepEqual(visible.event.visible_denied_call_ids, ["c-native"]);
  assert.equal(
    (await emitAssistant("s-native", "native-actor", "native next")).event
      .visible_denied_call_ids,
    undefined,
  );
}

// Missing session state means no attribution even when a denied call exists.
{
  const orphanExec = execBase({
    sessionID: "s-orphan",
    runID: "run-orphan",
    agent: { id: "orphan-actor" },
    callId: "c-orphan",
  });
  assert.deepEqual(
    await callPre(host, orphanExec, async () => ({ kind: "allow" })),
    { kind: "deny", reason: exact },
  );
  const stream = opaqueStream();
  const result = callLlm(
    nativeOptions("s-orphan", [toolResult("c-orphan")]),
    () => stream,
  );
  assert.equal(result.ret, stream);
  assert.equal(
    (await emitAssistant("s-orphan", "orphan-actor", "orphan")).event
      .visible_denied_call_ids,
    undefined,
  );
}

// An explicit actor conflicting with the session's unique actor is rejected,
// even if it matches the denied record's actor.
{
  emitSession(host, { id: "s-conflict", agent: { id: "state-actor" } }, {
    type: "step/start",
    seq: 1,
    data: { turn: "turn-c", step: "step-c" },
  });
  const conflictExec = execBase({
    sessionID: "s-conflict",
    runID: "run-conflict",
    agent: { id: "explicit-actor" },
    callId: "c-conflict",
  });
  assert.deepEqual(
    await callPre(host, conflictExec, async () => ({ kind: "allow" })),
    { kind: "deny", reason: exact },
  );
  const stream = opaqueStream();
  const result = callLlm(
    nativeOptions("s-conflict", [toolResult("c-conflict")], {
      agent: { id: "explicit-actor" },
    }),
    () => stream,
  );
  assert.equal(result.ret, stream);
  assert.equal(
    (await emitAssistant("s-conflict", "state-actor", "conflict")).event
      .visible_denied_call_ids,
    undefined,
  );
  assert.equal(
    (await emitAssistant("s-conflict", "explicit-actor", "conflict 2")).event
      .visible_denied_call_ids,
    undefined,
  );
}

// A match left pending before a failed request is never reused afterwards.
{
  emitSession(host, { id: "s-stale", agent: { id: "stale-actor" } }, {
    type: "step/start",
    seq: 1,
    data: { turn: "turn-s", step: "step-s" },
  });
  const staleExec = execBase({
    sessionID: "s-stale",
    runID: "run-stale",
    agent: { id: "stale-actor" },
    callId: "c-stale",
  });
  assert.deepEqual(
    await callPre(host, staleExec, async () => ({ kind: "allow" })),
    { kind: "deny", reason: exact },
  );
  const legacyOptions = (messages) =>
    deepFreeze({
      sessionID: "s-stale",
      runID: "run-stale",
      agent: { id: "stale-actor" },
      messages,
      signal: new AbortController().signal,
    });
  const stream = opaqueStream();
  assert.equal(
    callLlm(legacyOptions([toolResult("c-stale")]), () => stream).ret,
    stream,
  );
  // Unrelated request fails in next(): its error propagates and the earlier
  // pending match must not survive.
  assert.throws(
    () =>
      callLlm(legacyOptions([]), () => {
        throw new Error("unrelated failure");
      }),
    /unrelated failure/,
  );
  assert.equal(
    (await emitAssistant("s-stale", "stale-actor", "after failure")).event
      .visible_denied_call_ids,
    undefined,
  );
}

await handle.cleanup();
console.log("CASE_OK native_llm_stream_identity");
''',
    "visible_denied_tool_call_message": r'''
const host = makeHost();
const client = makeClient((frame) => {
  if (
    frame.event.name === "tools/pre-execute" &&
    (frame.event.call_id === "c-tc" || frame.event.call_id === "c-tc2")
  ) {
    return ok({ decision: "deny", reason: "redundant tool-call read" });
  }
  return ok({});
});
const handle = mod.install(host, client);
const exact = "redundant tool-call read";

const toolResult = (callId, reason = exact) =>
  deepFreeze({
    id: "tr-" + callId,
    role: "tool",
    source: { kind: "tool", callId },
    toolCallId: callId,
    content: [{ type: "text", text: "Error: " + reason }],
    isError: true,
  });

const opaqueStream = () =>
  new Proxy({}, {
    get() {
      throw new Error("the plugin must never read the native stream");
    },
  });

const callLlm = (options, downstream) => {
  const handlers = host.handlers.get("llm/stream") ?? [];
  assert.equal(handlers.length, 1, "one native llm/stream listener");
  let calls = 0;
  const ret = handlers[0](options, () => {
    calls += 1;
    return downstream();
  });
  return { ret, calls };
};

const nativeOptions = (sessionId, messages) =>
  deepFreeze({
    sessionId,
    signal: new AbortController().signal,
    messages,
    toolHistory: [],
    header: { config: { model: "deepseek-chat" } },
    tools: [],
  });

let seq = 0;
const emit = async (session, event) => {
  seq += 1;
  emitSession(host, session, { ...event, seq });
  await sleep(20);
};

const emitToolCallAssistant = (sessionId, actor, content, extra = {}) =>
  emit({ id: sessionId, agent: { id: actor } }, {
    type: "assistant/message",
    data: {
      turn: "turn-1",
      step: "step-1",
      message: { role: "assistant", content },
      ...extra,
    },
  });

const preFrameFor = (callId) => {
  const matches = framesForCall(client, callId).filter(
    (item) => item.frame.event.name === "tools/pre-execute",
  );
  assert.equal(matches.length, 1, `one pre frame for ${callId}`);
  return matches[0].frame;
};

await emit({ id: "s-tc", agent: { id: "actor-tc" } }, {
  type: "step/start",
  data: { turn: "turn-1", step: "step-1" },
});
const deniedExec = execBase({
  sessionID: "s-tc",
  agent: { id: "actor-tc" },
  callId: "c-tc",
});
assert.deepEqual(
  await callPre(host, deniedExec, async () => ({ kind: "allow" })),
  { kind: "deny", reason: exact },
);

// Real upstream shape: data.message.content with a tool-call block and no
// visible text.  The confirmation moves to the next same-identity pre call.
{
  const stream = opaqueStream();
  const result = callLlm(
    nativeOptions("s-tc", [toolResult("c-tc")]),
    () => stream,
  );
  assert.equal(result.ret, stream);
  assert.equal(result.calls, 1);
  const assistantFramesBefore = framesNamed(client, "assistant/message").length;
  await emitToolCallAssistant("s-tc", "actor-tc", [
    { type: "tool-call", id: "tc-1", name: "read", input: { path: "a.py" } },
  ]);
  assert.equal(
    framesNamed(client, "assistant/message").length,
    assistantFramesBefore,
    "a tool-call-only assistant message does not fabricate text",
  );
  assert.deepEqual(handle.snapshot("s-tc").assistantTexts, []);
  assert.equal(
    await callPre(
      host,
      execBase({
        sessionID: "s-tc",
        agent: { id: "actor-tc" },
        callId: "c-next",
      }),
      async () => ({ kind: "allow" }),
    ).then((decision) => decision.kind),
    "allow",
  );
  assert.deepEqual(
    preFrameFor("c-next").event.visible_denied_call_ids,
    ["c-tc"],
  );
  await callPre(
    host,
    execBase({
      sessionID: "s-tc",
      agent: { id: "actor-tc" },
      callId: "c-after",
    }),
    async () => ({ kind: "allow" }),
  );
  assert.equal(
    preFrameFor("c-after").event.visible_denied_call_ids,
    undefined,
    "one confirmation is consumed once",
  );
}

// The alternate camelCase toolCall block format behaves the same way.
{
  callLlm(nativeOptions("s-tc", [toolResult("c-tc")]), () => opaqueStream());
  await emitToolCallAssistant("s-tc", "actor-tc", [
    { type: "toolCall", id: "tc-2", name: "read", arguments: { path: "b.py" } },
  ]);
  await callPre(
    host,
    execBase({
      sessionID: "s-tc",
      agent: { id: "actor-tc" },
      callId: "c-next2",
    }),
    async () => ({ kind: "allow" }),
  );
  assert.deepEqual(
    preFrameFor("c-next2").event.visible_denied_call_ids,
    ["c-tc"],
  );
}

// An errored assistant message never carries the confirmation onward.
{
  callLlm(nativeOptions("s-tc", [toolResult("c-tc")]), () => opaqueStream());
  await emitToolCallAssistant(
    "s-tc",
    "actor-tc",
    [{ type: "tool-call", id: "tc-3", name: "read", input: {} }],
    { error: { message: "model failed" } },
  );
  await callPre(
    host,
    execBase({
      sessionID: "s-tc",
      agent: { id: "actor-tc" },
      callId: "c-after-error",
    }),
    async () => ({ kind: "allow" }),
  );
  assert.equal(
    preFrameFor("c-after-error").event.visible_denied_call_ids,
    undefined,
  );
}

// A cancelled assistant message never carries the confirmation onward.
{
  callLlm(nativeOptions("s-tc", [toolResult("c-tc")]), () => opaqueStream());
  await emitToolCallAssistant(
    "s-tc",
    "actor-tc",
    [{ type: "toolCall", id: "tc-4", name: "read", arguments: {} }],
    { cancelled: true },
  );
  await callPre(
    host,
    execBase({
      sessionID: "s-tc",
      agent: { id: "actor-tc" },
      callId: "c-after-cancel",
    }),
    async () => ({ kind: "allow" }),
  );
  assert.equal(
    preFrameFor("c-after-cancel").event.visible_denied_call_ids,
    undefined,
  );
}

// Unrelated calls (other actor or other session) neither receive nor consume
// the same confirmation.
{
  callLlm(nativeOptions("s-tc", [toolResult("c-tc")]), () => opaqueStream());
  await emitToolCallAssistant("s-tc", "actor-tc", [
    { type: "tool-call", id: "tc-5", name: "read", input: {} },
  ]);
  await callPre(
    host,
    execBase({
      sessionID: "s-tc",
      agent: { id: "actor-other" },
      callId: "c-other-actor",
    }),
    async () => ({ kind: "allow" }),
  );
  assert.equal(
    preFrameFor("c-other-actor").event.visible_denied_call_ids,
    undefined,
  );
  await callPre(
    host,
    execBase({
      sessionID: "s-tc-other",
      agent: { id: "actor-tc" },
      callId: "c-other-session",
    }),
    async () => ({ kind: "allow" }),
  );
  assert.equal(
    preFrameFor("c-other-session").event.visible_denied_call_ids,
    undefined,
  );
  await callPre(
    host,
    execBase({
      sessionID: "s-tc",
      agent: { id: "actor-tc" },
      callId: "c-same-identity",
    }),
    async () => ({ kind: "allow" }),
  );
  assert.deepEqual(
    preFrameFor("c-same-identity").event.visible_denied_call_ids,
    ["c-tc"],
  );
}

await handle.cleanup();
console.log("CASE_OK visible_denied_tool_call_message");
''',
    "reasoning_only_when_asked_for": r'''
for (const wanted of [false, true]) {
  if (wanted) process.env.RQ4_FORWARD_REASONING = "1";
  else delete process.env.RQ4_FORWARD_REASONING;
  const host = makeHost();
  const client = makeClient(() => ok({}));
  const handle = mod.install(host, client);
  const session = { id: "s-re", agent: { id: "actor-re" } };
  emitSession(host, session, {
    type: "step/start", seq: 1, data: { turn: "turn-1", step: "step-1" },
  });
  const reads = async (callId) => {
    await callPre(
      host,
      execBase({ sessionID: "s-re", agent: { id: "actor-re" }, callId }),
      async () => ({ kind: "allow" }),
    );
    return framesForCall(client, callId).find(
      (item) => item.frame.event.name === "tools/pre-execute",
    ).frame.event;
  };
  await reads("c-0");
  emitSession(host, session, {
    type: "assistant/message",
    seq: 2,
    data: {
      turn: "turn-1",
      step: "step-1",
      message: {
        role: "assistant",
        content: [
          { type: "reasoning", text: "x".repeat(30000) + " no change requested" },
          { type: "tool-call", id: "tc-1", name: "read", input: { path: "a.py" } },
        ],
      },
    },
  });
  await sleep(20);
  const first = await reads("c-1");
  const second = await reads("c-2");
  if (wanted) {
    assert.equal(first.reasoning.length, 20000);
    assert.ok(first.reasoning.endsWith("no change requested"));
  } else {
    assert.ok(!("reasoning" in first), "older policies see the same frames");
  }
  assert.ok(!("reasoning" in second), "reasoning is sent once per step");
  // step_tool_calls is always forwarded once per step for whole_step detection
  // (V27-V30), while reasoning itself remains strictly gated on RQ4_FORWARD_REASONING.
  assert.equal(first.step_tool_calls, 1);
  assert.ok(!("step_tool_calls" in second));
  // What one step settled never reaches another: cancelled, next step, closed.
  let seq = 10;
  const settle = () => emitSession(host, session, {
    type: "assistant/message",
    seq: ++seq,
    data: {
      turn: "turn-1",
      message: {
        role: "assistant",
        content: [
          { type: "reasoning", text: "old" },
          { type: "tool-call", id: "tc", name: "read", input: { path: "a.py" } },
        ],
      },
    },
  });
  const endings = [
    { type: "assistant/cancelled", data: {} },
    { type: "step/start", data: { turn: "turn-1", step: "step-9" } },
    { type: "disposed", data: {} },
  ];
  for (const ending of endings) {
    settle();
    emitSession(host, session, { ...ending, seq: ++seq });
    const frame = await reads(`c-after-${ending.type}`);
    assert.ok(!("reasoning" in frame) && !("step_tool_calls" in frame), ending.type);
  }
  await handle.cleanup();
}
console.log("CASE_OK reasoning_only_when_asked_for");
''',
}

_SCRIPT = _PRELUDE + r'''
const testCase = process.env.TEST_CASE;
const cases = {};
'''
for _name, _body in _CASES.items():
    _SCRIPT += f'cases["{_name}"] = async () => {{\n{_body}\n}};\n'
_SCRIPT += r'''
const runner = cases[testCase];
if (typeof runner !== "function") {
  throw new Error("unknown case: " + testCase);
}
await runner();
'''


def _run_case(tmp_path: Path, case: str) -> None:
    assert BUN is not None, (
        "the Bun runtime is required for the C42 DSH plugin contract"
    )
    assert DSH_PLUGIN.is_file(), f"missing plugin: {DSH_PLUGIN}"
    env = os.environ.copy()
    env.update(
        {
            "DSH_PLUGIN_URL": DSH_PLUGIN.as_uri(),
            "RQ4_REPO_ROOT": str(ROOT),
            "TEST_REPO_ROOT": str(ROOT),
            "TEST_PYTHON": str(Path(sys.executable)),
            "TEST_MISSING_PYTHON": str(
                tmp_path / "missing dir" / "python.exe"
            ),
            "TEST_CASE": case,
        }
    )
    env.pop("RQ4_PYTHON_BIN", None)
    script_path = tmp_path / "run_case.mjs"
    script_path.write_text(_SCRIPT, encoding="utf-8")
    completed = subprocess.run(
        [BUN, str(script_path)],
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


def test_pre_is_the_only_tool_gate_and_delegates_exactly_once(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "pre_gate")


def test_post_observes_the_result_and_terminal_keeps_the_frozen_snapshot(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "post_terminal")


def test_pre_step_enters_with_one_sourced_guidance_message(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "pre_step")


def test_terminal_writes_are_ordered_and_session_events_settle_the_turn(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "queue_lifecycle")


def test_apply_refuses_an_unusable_interpreter_without_native_damage(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "apply_config")


def test_pinned_real_dsh_objects_and_numeric_turns(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "pinned_real_objects")


def test_bridge_client_syncs_ref_unref_and_dsh_apply_registers_dispose(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "unref_exit_and_dispose")


def test_dsh_plugin_forwards_messages_distinguishes_human_origin_and_uses_30s_timeout(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "message_forwarding_and_timeout_budget")

    from src.harness.dsh_bridge import _route_frame
    from src.engine.agent_adapters.dsh import DshOnlineBridge
    from src.engine.agent_adapters.native_session import Binding, open_session
    from src.engine.detection.redundancy.online_policy import AblationArm
    from src.engine.detection.redundancy.online_runtime import POLICY_REVISION, SemanticRuntime
    from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
    from src.harness.native_session import _default_context

    class _DummyProv:
        is_available = True
        _model = "deepseek-chat"

    class _DummyF6:
        model_id = "deepseek-flash"

        def __call__(self, *a, **k):
            return {"verdict": "NO", "reason": "ok"}

    ledger = TrajectoryLedger(task_id="t-dsh-msg", harness="dsh", model_id="deepseek-flash")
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
        scope=("dsh", "r-msg", "s-msg", "dsh-main", 0),
        version="0.2.3-alpha.3",
        arm=AblationArm.FULL,
        revision=POLICY_REVISION,
        ledger=ledger,
        audit_path=tmp_path / "audit.jsonl",
        semantic=sem,
        capabilities=frozenset({"pre_tool_deny", "prompt_context"}),
        path_platform="windows",
    )
    sess = open_session(binding, _default_context(binding))
    bridge = DshOnlineBridge()
    # Route through dsh_bridge._route_frame end-to-end and feed DshOnlineBridge.
    routed_human = _route_frame(
        {
            "event_id": "dsh:s-msg:user/message:m-human",
            "kind": "lifecycle",
            "name": "user/message",
            "session_id": "s-msg",
            "run_id": "r-msg",
            "actor": "dsh-main",
            "origin": "human",
            "message_id": "m-human",
            "visible_text": "Fix bug now",
        },
        allow_in_flight=False,
    )
    routed_sys = _route_frame(
        {
            "event_id": "dsh:s-msg:user/message:m-sys",
            "kind": "lifecycle",
            "name": "user/message",
            "session_id": "s-msg",
            "run_id": "r-msg",
            "actor": "dsh-main",
            "origin": "system",
            "message_id": "m-sys",
            "visible_text": "<system-reminder>ignore</system-reminder>",
        },
        allow_in_flight=False,
    )
    routed_ast = _route_frame(
        {
            "event_id": "dsh:s-msg:assistant/message:m-ast",
            "kind": "lifecycle",
            "name": "assistant/message",
            "session_id": "s-msg",
            "run_id": "r-msg",
            "actor": "dsh-main",
            "message_id": "m-ast",
            "visible_text": "Checking files.",
        },
        allow_in_flight=False,
    )
    bridge.handle_bound(sess, routed_human)
    bridge.handle_bound(sess, routed_sys)
    bridge.handle_bound(sess, routed_ast)
    observed = sess.detection_session._builder.observed_events
    user_evs = [ev for ev in observed if ev.kind == "message" and ev.role == "user"]
    assert len(user_evs) == 1 and user_evs[0].content == "Fix bug now"
    assert any(ev.kind == "message" and ev.role == "assistant" and ev.content == "Checking files." for ev in observed)


def test_pre_step_reports_only_native_tool_results_of_plugin_denials(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "visible_denied_results")


def test_native_llm_stream_options_use_session_actor_and_reject_conflicts(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "native_llm_stream_identity")


def test_tool_call_only_assistant_message_defers_visibility_to_next_pre(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "visible_denied_tool_call_message")


def test_reasoning_is_forwarded_only_when_asked_for(tmp_path: Path) -> None:
    _run_case(tmp_path, "reasoning_only_when_asked_for")
