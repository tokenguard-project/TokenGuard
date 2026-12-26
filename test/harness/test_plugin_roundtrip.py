"""C44: a live wire roundtrip between the TypeScript plugins and the C35/36
Python NDJSON servers.

The real TypeScript plugin runs under the local Bun runtime.  Its bridge
client is a thin line protocol owned by this test: every frame the plugin
wants to send is written to stdout, the test routes it through the real
C35 (OpenCode) or C36 (DSH) ``serve_frames`` implementation with a synthetic
test-owner dispatch, and the correlated reply is written back to the plugin.
No host, model, network, credential or real bridge child is used.

The observable facts are the ones a source-string pin cannot fake:

* the plugin mutates the *original* host event object in place (never a
  replacement object), and the host simulator executes only when that same
  object still permits it;
* the DSH waterfall delegates to the downstream decision exactly once and the
  host simulator executes only an allowed decision.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from src.harness import dsh_bridge, opencode_v2_bridge
from src.harness.receipt_store import Receipt

ROOT = Path(__file__).resolve().parents[2]
OPENCODE_PLUGIN = ROOT / "src" / "harness" / "opencode_v2_plugin" / "index.ts"
DSH_PLUGIN = ROOT / "src" / "harness" / "dsh_plugin" / "index.ts"
BUN = shutil.which("bun")

HOSTS = ("opencode", "dsh")


_BUN_SCRIPT = r'''
import assert from "node:assert/strict";
import readline from "node:readline";

const mod = await import(process.env.PLUGIN_URL);
const host = process.env.HOST;
assert.ok(host === "opencode" || host === "dsh");

// One request id per bridge call; the reply is matched by that id.
const pending = new Map();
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
  request(frame, deadlineMs) {
    const id = ++counter;
    return new Promise((resolve) => {
      pending.set(id, resolve);
      process.stdout.write(
        "REQ " + id + " " + JSON.stringify(frame) + "\n",
      );
    });
  },
  close: async () => {},
};

if (host === "opencode") {
  const handlers = new Map();
  const domain = (name) => ({
    hook: async (hookName, handler) => {
      handlers.set(name + "." + hookName, handler);
      return { dispose: async () => {} };
    },
  });
  const ctx = {
    tool: domain("tool"),
    permission: domain("permission"),
    session: domain("session"),
  };
  const cleanup = await mod.install(
    ctx,
    client,
    (text) => ({ role: "user", content: text }),
  );
  const permission = handlers.get("permission.evaluate");
  assert.equal(typeof permission, "function");
  const makeEvent = (effect, callId) => ({
    sessionID: "s",
    agent: "a",
    messageID: "m",
    id: callId,
    effect,
    action: "read",
    resources: {},
    source: { type: "tool", messageID: "m", id: callId },
  });
  const hostExecute = (event) => (event.effect === "allow" ? 1 : 0);

  // A matching, ordinarily-allowed call is denied in place.
  const denied = makeEvent("allow", "deny");
  const deniedRet = await permission(denied);
  assert.equal(deniedRet, undefined, "a hook callback returns void");
  assert.equal(denied.effect, "deny");
  assert.equal(denied.message, "rq4 blocked");
  assert.equal(hostExecute(denied), 0, "the host must not execute a deny");

  // The same input with an allow reply stays allowed and executes once.
  const allowed = makeEvent("allow", "allow");
  const allowedRet = await permission(allowed);
  assert.equal(allowedRet, undefined);
  assert.equal(allowed.effect, "allow");
  assert.equal(hostExecute(allowed), 1);

  // A host ``ask`` keeps its own effect even when the bridge denies.
  const asked = makeEvent("ask", "ask");
  const askedRet = await permission(asked);
  assert.equal(askedRet, undefined);
  assert.equal(asked.effect, "ask");
  assert.equal(asked.message, undefined);
  assert.equal(hostExecute(asked), 0);

  await cleanup();
} else {
  const handlers = new Map();
  const ctx = {
    on(name, handler) {
      handlers.set(name, handler);
      return { dispose() {} };
    },
  };
  const handle = mod.install(ctx, client);
  const pre = handlers.get("tools/pre-execute");
  assert.equal(typeof pre, "function");
  const makeExec = (callId) =>
    Object.freeze({
      sessionID: "s",
      runID: "r",
      callId,
      rootCallId: "root",
      turnID: "t",
      name: "read",
      arguments: Object.freeze({ path: "a.py" }),
      agent: Object.freeze({ id: "a" }),
      cwd: "/repo",
    });
  const run = async (exec) => {
    let nextCalls = 0;
    const decision = await pre(exec, async () => {
      nextCalls += 1;
      return { kind: "allow" };
    });
    return { decision, nextCalls };
  };

  const denied = await run(makeExec("deny"));
  assert.equal(denied.nextCalls, 1, "downstream is delegated exactly once");
  assert.equal(denied.decision.kind, "deny");
  assert.equal(denied.decision.reason, "rq4 blocked");
  assert.equal(denied.decision.kind === "allow" ? 1 : 0, 0);

  const allowed = await run(makeExec("allow"));
  assert.equal(allowed.nextCalls, 1);
  assert.equal(allowed.decision.kind, "allow");
  assert.equal(allowed.decision.kind === "allow" ? 1 : 0, 1);

  await handle.cleanup();
}

console.log("ROUNDTRIP_OK");
await new Promise((resolve) => setTimeout(resolve, 50));
process.exit(0);
'''


def _owner(host: str):
    """The synthetic test owner: a real C31 ``Receipt`` per admitted fact."""

    def dispatch(fact):
        call_id = fact.get("call_id")
        if host == "opencode":
            name = fact.get("event")
            if name == "permission/evaluate":
                body = (
                    {"decision": "deny", "message": "rq4 blocked"}
                    if call_id in {"deny", "ask"}
                    else {"decision": "allow"}
                )
            else:
                body = {}
        else:
            name = fact.get("name") or fact.get("event")
            if name == "tools/pre-execute":
                body = (
                    {"decision": "deny", "reason": "rq4 blocked"}
                    if call_id == "deny"
                    else {"decision": "allow"}
                )
            else:
                body = {}
        return Receipt(seq=0, body=body, delivery_ids=())

    return dispatch


def _serve(host: str, request_id: str, frame: dict) -> dict:
    envelope = {
        "v": 2,
        "epoch": 1,
        "request_id": request_id,
        "seq": frame["seq"],
        "event_id": frame["event_id"],
        "scope": frame["scope"],
        "event": frame["event"],
        "deadline_ms": 4000,
    }
    line = json.dumps(envelope, ensure_ascii=False)
    stdout = io.StringIO()
    if host == "opencode":
        code = opencode_v2_bridge.serve_frames(
            io.StringIO(line + "\n"),
            stdout,
            host="opencode",
            dispatch=_owner(host),
        )
    else:
        code = dsh_bridge.serve_frames(
            io.StringIO(line + "\n"),
            stdout,
            host="dsh",
            dispatch=_owner(host),
        )
    assert code == 0, f"the {host} NDJSON server reported a transport gap"
    text = stdout.getvalue().strip()
    assert text, f"the {host} NDJSON server wrote no reply"
    return json.loads(text)


def _plugin(host: str) -> Path:
    return OPENCODE_PLUGIN if host == "opencode" else DSH_PLUGIN


@pytest.mark.parametrize("host", HOSTS)
def test_wire_roundtrip(host: str) -> None:
    assert BUN is not None, (
        "the Bun runtime is required for the plugin roundtrip"
    )
    plugin = _plugin(host)
    assert plugin.is_file(), f"missing plugin: {plugin}"

    env = os.environ.copy()
    env["PLUGIN_URL"] = plugin.as_uri()
    env["HOST"] = host
    proc = subprocess.Popen(
        [BUN, "-e", _BUN_SCRIPT],
        cwd=str(ROOT),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    errors: list[str] = []

    def drain() -> None:
        errors.append(proc.stderr.read())

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()

    frames = 0
    finished = False
    try:
        while True:
            line = proc.stdout.readline()
            if not line:
                break
            line = line.strip()
            if line == "ROUNDTRIP_OK":
                finished = True
                break
            if not line.startswith("REQ "):
                errors.append(line)
                continue
            rest = line[4:]
            at = rest.index(" ")
            request_id = rest[:at]
            frame = json.loads(rest[at + 1 :])
            reply = _serve(host, request_id, frame)
            frames += 1
            assert proc.stdin is not None
            proc.stdin.write(
                f"RESP {int(request_id)} "
                f"{json.dumps(reply, ensure_ascii=False)}\n"
            )
            proc.stdin.flush()
    finally:
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
        proc.wait(timeout=120)
        reader.join(timeout=5)

    stderr = "".join(errors)
    assert proc.returncode == 0, (
        f"the {host} plugin roundtrip failed\nSTDERR:\n{stderr}"
    )
    assert finished and frames > 0, (
        f"the {host} plugin did not complete a roundtrip\nSTDERR:\n{stderr}"
    )
