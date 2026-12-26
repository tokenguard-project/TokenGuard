"""C39: shared generation-aware bridge client for both plugin hosts.

Every case runs the real TypeScript module under the local Bun runtime with
an in-memory fake child process.  The Bun script asserts inside the process
and the pytest side only accepts a clean exit plus the case marker.  No real
bridge process, model request, host session, network or package install is
used.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BRIDGE_CLIENT = ROOT / "src" / "harness" / "bridge_client.ts"
BUN = shutil.which("bun")

_BUN_SCRIPT = r'''
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { PassThrough } from "node:stream";

const mod = await import(process.env.BRIDGE_CLIENT_URL as string);
const {
  BridgeClient,
  BridgeClientConfigError,
  BRIDGE_TIMEOUT,
  BRIDGE_WRITE_FAILED,
  BRIDGE_EXIT,
  BRIDGE_CLOSED,
  BRIDGE_BAD_FRAME,
  BRIDGE_UNKNOWN_ID,
  BRIDGE_INVALID_OPTIONS,
  BRIDGE_STREAM_ERROR,
  PROTOCOL_VERSION,
} = mod;

const ROOT = process.env.TEST_REPO_ROOT as string;
const PYTHON = process.env.TEST_PYTHON as string;
const SPACED_PYTHON = process.env.TEST_SPACED_PYTHON as string;
const MISSING_PYTHON = process.env.TEST_MISSING_PYTHON as string;
const DIRECTORY_PYTHON = process.env.TEST_DIRECTORY_PYTHON as string;
const MODULE = "src.harness.opencode_v2_bridge";
const DSH_MODULE = "src.harness.dsh_bridge";
const SCOPE = {
  run: "run-c39",
  session: "session-c39",
  actor: "actor-c39",
  generation: 0,
};
const EVENT = { event: "session/context", session_id: "session-c39" };

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

async function waitFor(
  cond: () => boolean,
  label: string,
  ms = 3000,
): Promise<void> {
  const start = Date.now();
  while (!cond()) {
    if (Date.now() - start > ms) {
      throw new Error("timed out waiting for " + label);
    }
    await sleep(2);
  }
}

let childSerial = 0;

class FakeChild extends EventEmitter {
  readonly pid: number;
  readonly stdin: PassThrough;
  readonly stdout: PassThrough;
  readonly stderr: PassThrough;
  readonly requests: any[] = [];
  killed = false;
  killSignal: string | null = null;
  #buffered = "";

  constructor() {
    super();
    this.pid = 2000 + ++childSerial;
    this.stdin = new PassThrough();
    this.stdout = new PassThrough();
    this.stderr = new PassThrough();
    this.stdin.on("error", () => undefined);
    this.stdout.on("error", () => undefined);
    this.stderr.on("error", () => undefined);
    this.stdin.on("data", (chunk: any) => this.#consume(chunk));
  }

  #consume(chunk: any): void {
    this.#buffered +=
      typeof chunk === "string" ? chunk : chunk.toString("utf8");
    let index = this.#buffered.indexOf("\n");
    while (index >= 0) {
      const line = this.#buffered.slice(0, index);
      this.#buffered = this.#buffered.slice(index + 1);
      if (line.trim().length > 0) {
        this.requests.push(JSON.parse(line));
      }
      index = this.#buffered.indexOf("\n");
    }
  }

  pushLine(payload: any): void {
    this.stdout.write(JSON.stringify(payload) + "\n");
  }

  pushRaw(text: string): void {
    this.stdout.write(text);
  }

  pushChunk(bytes: Uint8Array): void {
    this.stdout.write(Buffer.from(bytes));
  }

  kill(signal?: string): boolean {
    if (this.killed) return true;
    this.killed = true;
    this.killSignal = signal ?? "SIGTERM";
    this.emit("exit", null, this.killSignal);
    return true;
  }
}

function spawnRecorder(children: FakeChild[]) {
  const calls: any[] = [];
  const fn: any = (command: string, args: readonly string[], options: any) => {
    const child = children[calls.length];
    if (child === undefined) {
      throw new Error("spawn called more times than provisioned");
    }
    calls.push({ command, args: [...args], options, child });
    return child;
  };
  return { fn, calls };
}

function clientFor(spawnFn: any, overrides: any = {}) {
  return new BridgeClient({
    python: PYTHON,
    root: ROOT,
    module: MODULE,
    timeoutMs: 500,
    spawnFn,
    ...overrides,
  });
}

function frame(seq: number, eventId: string, extra: any = {}) {
  return {
    seq,
    event_id: eventId,
    scope: { ...SCOPE },
    event: { ...EVENT },
    ...extra,
  };
}

function okReply(req: any, result: any = { value: "ok" }) {
  return {
    v: 2,
    epoch: req.epoch,
    request_id: req.request_id,
    ok: true,
    result,
    delivery_ids: ["delivery-1"],
  };
}

function errReply(req: any, code = "OPENCODE_V2_INVALID") {
  return {
    v: 2,
    epoch: req.epoch,
    request_id: req.request_id,
    ok: false,
    error_code: code,
    error: "synthetic error",
  };
}

async function caseLaunch() {
  const child = new FakeChild();
  const rec = spawnRecorder([child]);
  const client = clientFor(rec.fn, { python: SPACED_PYTHON });
  const pending = client.request(frame(1, "event-1"), 500);
  await waitFor(() => child.requests.length === 1, "first request line");
  assert.equal(rec.calls.length, 1);
  const call = rec.calls[0];
  assert.equal(call.command, SPACED_PYTHON, "the path must stay one command");
  assert.deepEqual(call.args, ["-B", "-X", "utf8", "-m", MODULE]);
  assert.equal(call.options.shell, false, "no shell is allowed");
  assert.equal(call.options.cwd, ROOT, "the child gets its own cwd");
  assert.equal(call.options.windowsHide, true);
  assert.equal(call.options.stdio, "pipe");
  const wire = child.requests[0];
  assert.equal(wire.v, PROTOCOL_VERSION);
  assert.equal(wire.epoch, 1);
  assert.equal(wire.seq, 1);
  assert.equal(wire.event_id, "event-1");
  assert.equal(wire.deadline_ms, 500);
  assert.equal(typeof wire.request_id, "string");
  assert.ok(wire.request_id.length > 0);
  assert.deepEqual(wire.scope, SCOPE);
  child.pushLine(okReply(wire, { text: "yes" }));
  const reply = await pending;
  assert.equal(reply.ok, true);
  assert.equal(reply.result.text, "yes");
  assert.deepEqual(reply.delivery_ids, ["delivery-1"]);
  assert.equal(client.pending.size, 0);
  await client.close();
}

async function caseSplitMultibyte() {
  const child = new FakeChild();
  const client = clientFor(spawnRecorder([child]).fn);
  const pending = client.request(frame(1, "event-utf8"), 500);
  await waitFor(() => child.requests.length === 1, "utf8 request");
  const wire = child.requests[0];
  const line =
    JSON.stringify(okReply(wire, { text: "拒绝：中文" })) + "\n";
  const bytes = Buffer.from(line, "utf8");
  const at = bytes.indexOf(Buffer.from("拒", "utf8"));
  assert.ok(at >= 0);
  const cut = at + 1;
  child.pushChunk(bytes.subarray(0, cut));
  await sleep(5);
  child.pushChunk(bytes.subarray(cut));
  const reply = await pending;
  assert.equal(reply.ok, true);
  assert.equal(reply.result.text, "拒绝：中文");
  assert.equal(client.pending.size, 0);
  await client.close();
}

async function caseStickyLines() {
  const child = new FakeChild();
  const client = clientFor(spawnRecorder([child]).fn);
  const first = client.request(frame(1, "event-a"), 500);
  const second = client.request(frame(2, "event-b"), 500);
  await waitFor(() => child.requests.length === 2, "two request lines");
  const [wireA, wireB] = child.requests;
  const blob =
    JSON.stringify(okReply(wireA, { value: "a" })) +
    "\n" +
    JSON.stringify(okReply(wireB, { value: "b" })) +
    "\n";
  child.pushRaw(blob);
  const [replyA, replyB] = await Promise.all([first, second]);
  assert.equal(replyA.result.value, "a");
  assert.equal(replyB.result.value, "b");
  assert.equal(client.pending.size, 0);
  await client.close();
}

async function caseReverseOrder() {
  const child = new FakeChild();
  const client = clientFor(spawnRecorder([child]).fn);
  const first = client.request(frame(1, "event-a"), 500);
  const second = client.request(frame(2, "event-b"), 500);
  await waitFor(() => child.requests.length === 2, "two request lines");
  const [wireA, wireB] = child.requests;
  child.pushLine(okReply(wireB, { value: "b" }));
  const replyB = await second;
  assert.equal(replyB.result.value, "b");
  assert.equal(client.pending.size, 1, "the older request must keep waiting");
  child.pushLine(okReply(wireA, { value: "a" }));
  const replyA = await first;
  assert.equal(replyA.result.value, "a");
  assert.equal(client.pending.size, 0);
  await client.close();
}

async function caseBlankAndBad() {
  const child = new FakeChild();
  const client = clientFor(spawnRecorder([child]).fn);
  const pending = client.request(frame(1, "event-a"), 500);
  await waitFor(() => child.requests.length === 1, "request line");
  const wire = child.requests[0];
  child.pushRaw("\n   \nthis is not json\n");
  await waitFor(() => client.gaps.length >= 1, "bad frame gap");
  assert.equal(client.pending.size, 1, "a bad line must not settle a waiter");
  assert.ok(
    client.gaps.some((gap: any) => gap.error_code === BRIDGE_BAD_FRAME),
  );
  child.pushLine({
    v: 1,
    epoch: wire.epoch,
    request_id: wire.request_id,
    ok: true,
    result: { value: "wrong-version" },
    delivery_ids: [],
  });
  await waitFor(() => client.gaps.length >= 2, "version gap");
  assert.equal(
    client.pending.size,
    1,
    "a foreign version must not settle a waiter",
  );
  child.pushLine(okReply(wire, { value: "after-bad" }));
  const reply = await pending;
  assert.equal(reply.ok, true);
  assert.equal(reply.result.value, "after-bad");
  await client.close();
}

async function caseUnknownIdIsolated() {
  const child = new FakeChild();
  const client = clientFor(spawnRecorder([child]).fn);
  const pending = client.request(frame(1, "event-a"), 500);
  await waitFor(() => child.requests.length === 1, "request");
  const wire = child.requests[0];
  child.pushLine({
    v: 2,
    epoch: wire.epoch,
    request_id: "not-ours",
    ok: true,
    result: { value: "x" },
    delivery_ids: [],
  });
  await waitFor(() => client.gaps.length >= 1, "unknown id gap");
  assert.ok(
    client.gaps.some((gap: any) => gap.error_code === BRIDGE_UNKNOWN_ID),
  );
  assert.equal(client.pending.size, 1);
  child.pushLine(okReply(wire, { value: "ours" }));
  assert.equal((await pending).result.value, "ours");
  await client.close();
}

async function caseBusinessErrorIsolated() {
  const child = new FakeChild();
  const client = clientFor(spawnRecorder([child]).fn);
  const first = client.request(frame(1, "event-a"), 500);
  const second = client.request(frame(2, "event-b"), 500);
  await waitFor(() => child.requests.length === 2, "requests");
  const [wireA, wireB] = child.requests;
  child.pushLine(errReply(wireA, "OPENCODE_V2_SCOPE_INVALID"));
  const replyA = await first;
  assert.equal(replyA.ok, false);
  assert.equal(replyA.error_code, "OPENCODE_V2_SCOPE_INVALID");
  assert.equal(client.pending.size, 1, "a business error stays on its item");
  child.pushLine(okReply(wireB, { value: "b" }));
  assert.equal((await second).result.value, "b");
  await client.close();
}

async function caseRetransmitStableIds() {
  const child = new FakeChild();
  const client = clientFor(spawnRecorder([child]).fn);
  const sameFrame = frame(7, "event-stable");
  const first = client.request(sameFrame, 500);
  const second = client.request(sameFrame, 500);
  await waitFor(() => child.requests.length === 2, "retransmit requests");
  const [wireA, wireB] = child.requests;
  assert.equal(wireA.seq, wireB.seq);
  assert.equal(wireA.event_id, wireB.event_id);
  assert.equal(wireA.epoch, wireB.epoch);
  assert.notEqual(wireA.request_id, wireB.request_id);
  child.pushLine(okReply(wireA, { value: "first" }));
  child.pushLine(okReply(wireB, { value: "second" }));
  assert.equal((await first).result.value, "first");
  assert.equal((await second).result.value, "second");
  await client.close();
}

async function caseOldExitAfterNewGeneration() {
  const firstChild = new FakeChild();
  const secondChild = new FakeChild();
  const rec = spawnRecorder([firstChild, secondChild]);
  const client = clientFor(rec.fn);
  const first = client.request(frame(1, "event-a"), 60);
  await waitFor(() => firstChild.requests.length === 1, "first request");
  const firstReply = await first;
  assert.equal(firstReply.ok, false);
  assert.equal(firstReply.error_code, BRIDGE_TIMEOUT);
  assert.equal(firstReply.result, undefined);
  assert.equal(firstChild.killed, true);
  assert.ok(
    client.gaps.some(
      (gap: any) => gap.error_code === BRIDGE_TIMEOUT && gap.epoch === 1,
    ),
  );

  const second = client.request(frame(2, "event-b"), 500);
  await waitFor(() => secondChild.requests.length === 1, "second request");
  assert.equal(rec.calls.length, 2);
  assert.equal(secondChild.requests[0].epoch, 2);
  assert.equal(client.currentEpoch, 2);

  firstChild.emit("exit", 1, null);
  await sleep(10);
  assert.equal(
    client.pending.size,
    1,
    "the old exit must not settle the new generation",
  );
  assert.equal(secondChild.killed, false);
  assert.equal(client.currentEpoch, 2);

  client.reset(firstChild, 1, "late_exit");
  await sleep(5);
  assert.equal(client.pending.size, 1);
  assert.equal(secondChild.killed, false);

  secondChild.pushLine(okReply(secondChild.requests[0], { value: "b" }));
  const secondReply = await second;
  assert.equal(secondReply.ok, true);
  assert.equal(secondReply.result.value, "b");
  await client.close();
}

async function caseDuplicateReply() {
  const child = new FakeChild();
  const client = clientFor(spawnRecorder([child]).fn);
  const pending = client.request(frame(1, "event-a"), 500);
  await waitFor(() => child.requests.length === 1, "request");
  const wire = child.requests[0];
  const line = JSON.stringify(okReply(wire, { value: "once" })) + "\n";
  child.pushRaw(line + line);
  const reply = await pending;
  assert.equal(reply.result.value, "once");
  await waitFor(() => client.gaps.length >= 1, "duplicate gap");
  const unknown = client.gaps.filter(
    (gap: any) => gap.error_code === BRIDGE_UNKNOWN_ID,
  );
  assert.equal(
    unknown.length,
    1,
    "a duplicate reply is one gap, not a second delivery",
  );
  assert.equal(client.pending.size, 0);
  await client.close();
}

async function caseQueuedTimeout() {
  const child = new FakeChild();
  const client = clientFor(spawnRecorder([child]).fn);
  const first = client.request(frame(1, "event-a"), 60);
  const second = client.request(frame(2, "event-b"), 60);
  await waitFor(() => child.requests.length === 2, "queued requests");
  const [a, b] = await Promise.all([first, second]);
  assert.equal(a.ok, false);
  assert.equal(b.ok, false);
  assert.equal(a.error_code, BRIDGE_TIMEOUT);
  assert.equal(b.error_code, BRIDGE_TIMEOUT);
  assert.equal(client.pending.size, 0);
  assert.equal(child.killed, true);
  await client.close();
}

async function caseWriteFailure() {
  const child = new FakeChild();
  const client = clientFor(spawnRecorder([child]).fn);
  (child.stdin as any).write = () => {
    throw new Error("synthetic EPIPE");
  };
  const reply = await client.request(frame(1, "event-a"), 500);
  assert.equal(reply.ok, false);
  assert.equal(reply.error_code, BRIDGE_WRITE_FAILED);
  assert.equal(client.pending.size, 0);
  assert.equal(child.killed, true);
  assert.ok(
    client.gaps.some((gap: any) => gap.error_code === BRIDGE_WRITE_FAILED),
  );
  await client.close();

  // A short write reported through the write callback is the same gap.
  const shortChild = new FakeChild();
  const shortClient = clientFor(spawnRecorder([shortChild]).fn);
  (shortChild.stdin as any).write = (
    _chunk: unknown,
    callback?: (error?: Error | null) => void,
  ) => {
    callback?.(new Error("synthetic short write"));
    return true;
  };
  const shortReply = await shortClient.request(frame(1, "event-b"), 500);
  assert.equal(shortReply.ok, false);
  assert.equal(shortReply.error_code, BRIDGE_WRITE_FAILED);
  assert.equal(shortClient.pending.size, 0);
  assert.equal(shortChild.killed, true);
  assert.ok(
    shortClient.gaps.some(
      (gap: any) => gap.error_code === BRIDGE_WRITE_FAILED,
    ),
  );
  await shortClient.close();
}

async function caseStreamError() {
  const child = new FakeChild();
  const client = clientFor(spawnRecorder([child]).fn);
  const pending = client.request(frame(1, "event-a"), 500);
  await waitFor(() => child.requests.length === 1, "request");
  child.stdout.emit("error", new Error("synthetic stream failure"));
  const reply = await pending;
  assert.equal(reply.ok, false);
  assert.equal(reply.error_code, BRIDGE_STREAM_ERROR);
  assert.equal(child.killed, true);
  await client.close();
}

async function caseExitEvent() {
  const child = new FakeChild();
  const client = clientFor(spawnRecorder([child]).fn);
  const pending = client.request(frame(1, "event-a"), 500);
  await waitFor(() => child.requests.length === 1, "request");
  child.emit("exit", 1, null);
  const reply = await pending;
  assert.equal(reply.ok, false);
  assert.equal(reply.error_code, BRIDGE_EXIT);
  assert.equal(client.pending.size, 0);
  await client.close();
}

async function caseCloseTwice() {
  const child = new FakeChild();
  const rec = spawnRecorder([child]);
  const client = clientFor(rec.fn);
  const pending = client.request(frame(1, "event-a"), 500);
  await waitFor(() => child.requests.length === 1, "request");
  await Promise.all([client.close(), client.close()]);
  assert.equal(client.pending.size, 0);
  const reply = await pending;
  assert.equal(reply.ok, false);
  assert.equal(reply.error_code, BRIDGE_CLOSED);
  const after = await client.request(frame(2, "event-b"), 100);
  assert.equal(after.ok, false);
  assert.equal(after.error_code, BRIDGE_CLOSED);
  assert.equal(rec.calls.length, 1, "a closed client must not spawn again");
  await client.close();
  child.pushLine({
    v: 2,
    epoch: 1,
    request_id: "late",
    ok: true,
    result: {},
    delivery_ids: [],
  });
  await sleep(5);
  assert.equal(client.pending.size, 0);
}

function expectConfigError(build: () => unknown, label: string) {
  assert.throws(
    build,
    (error: any) => {
      assert.ok(
        error instanceof BridgeClientConfigError,
        label + ": expected BridgeClientConfigError",
      );
      assert.equal(error.code, BRIDGE_INVALID_OPTIONS, label + ": code");
      assert.ok(
        typeof error.message === "string" && error.message.length > 0,
        label + ": message",
      );
      return true;
    },
    label,
  );
}

async function caseConfigRejects() {
  const rec = spawnRecorder([]);
  const base = {
    python: PYTHON,
    root: ROOT,
    module: MODULE,
    timeoutMs: 500,
    spawnFn: rec.fn,
  };
  expectConfigError(
    () => new BridgeClient({ ...base, python: "python" }),
    "relative python",
  );
  expectConfigError(
    () => new BridgeClient({ ...base, python: MISSING_PYTHON }),
    "missing python",
  );
  expectConfigError(
    () => new BridgeClient({ ...base, python: DIRECTORY_PYTHON }),
    "directory python",
  );
  expectConfigError(
    () => new BridgeClient({ ...base, root: "relative/root" }),
    "relative root",
  );
  expectConfigError(
    () => new BridgeClient({ ...base, root: MISSING_PYTHON }),
    "missing root",
  );
  expectConfigError(
    () => new BridgeClient({ ...base, module: "src.harness.nope" }),
    "unknown module",
  );
  expectConfigError(
    () => new BridgeClient({ ...base, timeoutMs: 0 }),
    "zero timeout",
  );
  expectConfigError(
    () => new BridgeClient({ ...base, timeoutMs: 1.5 }),
    "fractional timeout",
  );
  assert.equal(rec.calls.length, 0, "rejected options must not spawn");
  const dsh = new BridgeClient({ ...base, module: DSH_MODULE });
  assert.equal(dsh.currentEpoch, 0);
  await dsh.close();
}

const cases: Record<string, () => Promise<void>> = {
  launch: caseLaunch,
  split_multibyte: caseSplitMultibyte,
  sticky_lines: caseStickyLines,
  reverse_order: caseReverseOrder,
  blank_and_bad: caseBlankAndBad,
  unknown_id_isolated: caseUnknownIdIsolated,
  business_error_isolated: caseBusinessErrorIsolated,
  retransmit_stable_ids: caseRetransmitStableIds,
  old_exit_after_new_generation: caseOldExitAfterNewGeneration,
  duplicate_reply: caseDuplicateReply,
  queued_timeout: caseQueuedTimeout,
  write_failure: caseWriteFailure,
  stream_error: caseStreamError,
  exit_event: caseExitEvent,
  close_twice: caseCloseTwice,
  config_rejects: caseConfigRejects,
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
    spaced = tmp_path / "Program Files" / "Python" / "python.exe"
    spaced.parent.mkdir(parents=True, exist_ok=True)
    spaced.write_bytes(b"")
    missing = tmp_path / "definitely missing" / "python.exe"
    env = os.environ.copy()
    env.update(
        {
            "BRIDGE_CLIENT_URL": BRIDGE_CLIENT.as_uri(),
            "TEST_REPO_ROOT": str(ROOT),
            "TEST_PYTHON": str(Path(sys.executable)),
            "TEST_SPACED_PYTHON": str(spaced),
            "TEST_MISSING_PYTHON": str(missing),
            "TEST_DIRECTORY_PYTHON": str(ROOT),
        }
    )
    env.pop("TEST_CASE", None)
    return env


def _run_case(tmp_path: Path, case: str) -> None:
    assert BUN is not None, (
        "the Bun runtime is required for the C39 TypeScript acceptance"
    )
    assert BRIDGE_CLIENT.is_file(), f"missing bridge client: {BRIDGE_CLIENT}"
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


def test_launches_explicit_absolute_python_without_shell_or_splitting(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "launch")


def test_utf8_codepoint_split_across_chunks_is_reassembled(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "split_multibyte")


def test_two_frames_in_one_chunk_keep_their_own_request(tmp_path: Path) -> None:
    _run_case(tmp_path, "sticky_lines")


def test_replies_may_arrive_out_of_order_and_are_matched_by_id(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "reverse_order")


def test_blank_lines_are_ignored_and_bad_lines_are_isolated(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "blank_and_bad")


def test_unknown_request_id_is_a_gap_and_not_a_delivery(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "unknown_id_isolated")


def test_known_id_business_error_affects_only_that_item(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "business_error_isolated")


def test_retransmission_keeps_seq_and_event_id_but_not_request_id(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "retransmit_stable_ids")


def test_old_exit_and_old_reset_never_touch_the_new_generation(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "old_exit_after_new_generation")


def test_duplicate_reply_is_one_delivery_and_one_gap(tmp_path: Path) -> None:
    _run_case(tmp_path, "duplicate_reply")


def test_queued_request_timeout_fails_the_generation_once(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "queued_timeout")


def test_write_failure_is_isolated_as_a_generation_gap(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "write_failure")


def test_stdout_stream_error_resets_the_generation(tmp_path: Path) -> None:
    _run_case(tmp_path, "stream_error")


def test_child_exit_fails_every_waiter_of_that_generation(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "exit_event")


def test_close_is_idempotent_and_stops_receiving_and_spawning(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "close_twice")


def test_constructor_rejects_relative_missing_or_non_file_python_and_bad_module(
    tmp_path: Path,
) -> None:
    _run_case(tmp_path, "config_rejects")
