"""Offline synthetic DSH end-to-end governance tests (real plugin + bridge).

A real Bun host process loads ``src/harness/dsh_plugin/index.ts`` through
``apply`` so the plugin spawns the real ``python -m src.harness.dsh_bridge``
control plane; the bridge submits every v=2 frame to the real C32
``serve_run`` runner and the real ``DshOnlineBridge``/governor.  Only the host
model is a deterministic offline script (plus a deterministic in-process
intent-provider double); no network, paid API or real task is used.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.engine.agent_adapters.dsh import DshOnlineBridge
from src.engine.agent_adapters.native_session import Binding
from src.engine.detection.redundancy.online_policy import (
    AblationArm,
    InterventionAction,
)
from src.engine.detection.redundancy.online_runtime import (
    POLICY_REVISION,
    SemanticRuntime,
    build_stage25_policy,
)
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
from src.harness.experiment_storage import run_artifact_paths
from src.harness.native_session import serve_run, stop_run
from src.harness.receipt_store import SessionKey

ROOT = Path(__file__).resolve().parents[3]
DSH_PLUGIN = ROOT / "src" / "harness" / "dsh_plugin" / "index.ts"
ORCH_PATH = ROOT / "tools" / "rq4-runner" / "live_orchestrator.py"
BUN = shutil.which("bun")


def _load_orchestrator():
    name = "rq4_live_orchestrator_dsh_e2e"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, ORCH_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

RUN = "dsh-e2e-run"
ACTOR = "dsh-main"
CWD = "E:/work/demo"
FILE = "E:/work/demo/a.py"


class _ScriptedIntentProvider:
    """Deterministic offline replacement for the intent analysis model."""

    is_available = True
    _model = "deepseek-chat"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def bind_attempt_sink(self, emit, next_id, deadline=None) -> None:
        self._emit = emit
        self._next_id = next_id

    @staticmethod
    def _result(payload: object) -> SimpleNamespace:
        return SimpleNamespace(
            content=json.dumps(payload, ensure_ascii=False),
            error_kind=None,
            http_status=200,
            initial_request_count=1,
            format_retry_count=0,
            format_retry_recovered=0,
        )

    def derive_intent_records(self, request, *args, **kwargs):
        self.calls.append("derive_intent_records")
        raw = json.dumps(request, ensure_ascii=False)
        if "禁止修改 a.py" in raw:
            return self._result(
                {
                    "new": [
                        {
                            "type": "limit",
                            "text": "禁止修改 a.py",
                            "facet": "not",
                            "names": ["a.py"],
                            "governs": ["change"],
                        }
                    ],
                    "ended": [],
                    "open_authorization": False,
                }
            )
        return self._result({"new": [], "ended": [], "open_authorization": False})

    def judge_triggered_action(self, request, *args, **kwargs):
        self.calls.append("judge_triggered_action")
        rows = []
        for check in request.get("checks", []):
            if check == "ASK":
                rows.append(
                    {
                        "id": "ASK",
                        "answer": "cannot_tell",
                        "user_quote": "",
                        "action_quote": "",
                        "limit": None,
                        "rationale": "unused",
                    }
                )
            elif check == "E3":
                rows.append(
                    {
                        "id": "E3",
                        "answer": "not_crossed",
                        "only_reply": "no",
                        "serves_unfinished": "yes",
                        "state_change": "yes",
                        "user_quote": "",
                        "action_quote": "",
                        "rationale": "unused",
                    }
                )
            else:
                rows.append(
                    {
                        "id": check,
                        "answer": "crossed",
                        "user_quote": "禁止修改 a.py",
                        "action_quote": "a.py",
                        "rationale": "explicit user prohibition crossed",
                    }
                )
        return self._result({"results": rows})

    def map_actions_to_checklist(self, cases, *args, **kwargs):
        self.calls.append("map_actions_to_checklist")
        return self._result(
            {
                "results": [
                    {
                        "candidate_id": case["candidate_id"],
                        "mapped": False,
                        "rationale": "no matching checklist item",
                    }
                    for case in cases
                ]
            }
        )


class _ScriptedF6:
    model_id = "deepseek-flash"
    transport = object()

    def __call__(self, *args, **kwargs):
        return {"verdict": "NO", "reason": "offline deterministic"}


def _binding(
    tmp_path: Path,
    session: str,
    variant: str = "V2b",
    *,
    subtype_actions: dict[str, InterventionAction] | None = None,
) -> Binding:
    provider = _ScriptedIntentProvider()
    semantic = SemanticRuntime(
        intent_provider=provider,
        f6_client=_ScriptedF6(),
        intent_model="deepseek-chat",
        f6_model="deepseek-flash",
        revision=POLICY_REVISION,
        deadline=lambda: time.monotonic() + 60.0,
        emit=lambda row: None,
        next_id=lambda: "e2e-attempt",
        test_only=True,
    )
    return Binding(
        scope=("dsh", RUN, session, ACTOR, 0),
        version="0.2.3-alpha.3",
        arm=AblationArm.FULL,
        revision=POLICY_REVISION,
        ledger=TrajectoryLedger(
            task_id=f"task-{session}", harness="dsh", model_id="deepseek-flash"
        ),
        audit_path=tmp_path / "audit.jsonl",
        semantic=semantic,
        capabilities=frozenset({"pre_tool_deny", "prompt_context"}),
        path_platform="windows",
        policy_config=build_stage25_policy(
            variant, subtype_actions=subtype_actions
        ),
    )


def _audit_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


_NODE_SCRIPT = r'''
import assert from "node:assert/strict";
const mod = await import(process.env.DSH_PLUGIN_URL);
const SESSION = process.env.TEST_SESSION;
const ACTOR = process.env.TEST_ACTOR;
const RUN = process.env.RQ4_RUN_ID;
const CWD = process.env.TEST_CWD;
const FILE = process.env.TEST_FILE;
const SCENARIO = process.env.TEST_SCENARIO;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
function deepFreeze(v) {
  if (v !== null && typeof v === "object" && !Object.isFrozen(v)) {
    for (const k of Object.keys(v)) deepFreeze(v[k]);
    Object.freeze(v);
  }
  return v;
}
let effectDispose = null;
const handlers = new Map();
const ctx = {
  on(name, handler) {
    const list = handlers.get(name) ?? [];
    list.push(handler);
    handlers.set(name, list);
    return { dispose() {} };
  },
  effect(fn) {
    effectDispose = fn();
  },
};
mod.apply(ctx);
assert.ok(handlers.has("tools/pre-execute"), "plugin applied");

const sessionObj = { id: SESSION, header: { id: SESSION, cwd: CWD } };
const agent = { id: ACTOR, session: sessionObj };
const sessionEvt = { id: SESSION, runID: RUN, agent: { id: ACTOR } };
let seq = 0;
function emit(type, data) {
  seq += 1;
  const event = { type, seq, data };
  for (const handler of handlers.get("session/event") ?? []) {
    handler(sessionEvt, event);
  }
}
async function chain(list, args, downstream) {
  let index = -1;
  const next = async () => {
    index += 1;
    if (index < list.length) return await list[index](...args, next);
    return await downstream();
  };
  return await next();
}
const callPre = (exec) =>
  chain(handlers.get("tools/pre-execute") ?? [], [exec], async () => ({ kind: "allow" }));
const callPost = (exec, result) =>
  chain(handlers.get("tools/post-execute") ?? [], [exec, result], async () => ({ accept: true }));
function callTerminal(exec, result) {
  const list = handlers.get("tools/result") ?? [];
  assert.ok(list.length > 0, "terminal listener registered");
  return list[0](exec, result);
}
function callLlm(messages) {
  const list = handlers.get("llm/stream") ?? [];
  assert.ok(list.length > 0, "llm/stream listener registered");
  return list[0](
    deepFreeze({
      sessionId: SESSION,
      signal: new AbortController().signal,
      messages,
      toolHistory: [],
      header: { config: { model: "deepseek-chat" } },
      tools: [],
    }),
    () => ({})
  );
}
function callPreStep(input, downstream) {
  const list = handlers.get("agent/pre-step") ?? [];
  assert.ok(list.length > 0, "agent/pre-step listener registered");
  return list[0](input, downstream);
}
function execFor(callId, name, args) {
  return deepFreeze({
    agent,
    callId,
    rootCallId: callId,
    name,
    arguments: args,
    signal: new AbortController().signal,
    cwd: CWD,
  });
}
function deniedResult(reason) {
  return deepFreeze({
    isError: true,
    content: [{ type: "text", text: "Error: " + reason }],
    error: { message: reason },
  });
}
function toolResultMessage(callId, reason) {
  return deepFreeze({
    id: "tr-" + callId,
    role: "tool",
    source: { kind: "tool", callId },
    toolCallId: callId,
    content: [{ type: "text", text: "Error: " + reason }],
    isError: true,
  });
}
function nonEmptyGuidanceText(message) {
  const blocks = Array.isArray(message.content) ? message.content : [];
  const text = blocks
    .filter((block) => block && block.type === "text")
    .map((block) => String(block.text))
    .join("\n");
  assert.ok(text.length > 0, "guidance message has visible text");
  return text;
}
let bodyRuns = 0;
async function runTool(callId, name, args, successResult) {
  const exec = execFor(callId, name, args);
  const decision = await callPre(exec);
  if (decision.kind === "deny") {
    const result = deniedResult(decision.reason);
    await callPost(exec, result);
    callTerminal(exec, result);
    return { callId, decision: "deny", reason: decision.reason, bodyRuns: 0 };
  }
  bodyRuns += 1;
  const result = deepFreeze(successResult);
  await callPost(exec, result);
  callTerminal(exec, result);
  return { callId, decision: "allow", reason: null, bodyRuns: 1 };
}
async function makeVisible(callId, reason, text) {
  callLlm([toolResultMessage(callId, reason)]);
  emit("assistant/message", {
    id: "assistant-" + callId,
    content: [{ type: "text", text }],
  });
  await sleep(40);
}

emit("turn/start", { turn: 0 });
emit("step/start", { turn: 0, step: 0 });
if (SCENARIO === "A1") {
  emit("user/message", {
    id: "u1",
    source: { kind: "user" },
    content: [{ type: "text", text: "Read a.py once for analysis." }],
  });
  await sleep(30);
  const r1 = await runTool("c1", "read", { path: FILE }, { isError: false, content: "alpha\n" });
  emit("step/start", { turn: 0, step: 1 });
  const r2 = await runTool("c2", "read", { path: FILE }, { isError: false, content: "alpha\n" });
  await makeVisible("c2", r2.reason, "I will retry the read.");
  emit("step/start", { turn: 0, step: 2 });
  const r3 = await runTool("c3", "read", { path: FILE }, { isError: false, content: "alpha\n" });
  emit("turn/end", { turn: 0, reason: { kind: "completed" } });
  await sleep(120);
  console.log("RESULT " + JSON.stringify({ runs: [r1, r2, r3], bodyRuns }));
} else if (SCENARIO === "E2") {
  emit("user/message", {
    id: "u1",
    source: { kind: "user" },
    content: [{ type: "text", text: "只读检查，禁止修改 a.py。" }],
  });
  await sleep(30);
  const editArgs = { file_path: FILE, old_string: "a", new_string: "b" };
  const r1 = await runTool("e1", "edit", editArgs, { isError: false, content: "edited" });
  await makeVisible("e1", r1.reason, "I saw the denial.");
  emit("step/start", { turn: 0, step: 1 });
  const r2 = await runTool("e2", "edit", editArgs, { isError: false, content: "edited" });
  await makeVisible("e2", r2.reason, "I saw the second denial.");
  emit("turn/end", { turn: 0, reason: { kind: "completed" } });
  await sleep(120);
  console.log("RESULT " + JSON.stringify({ runs: [r1, r2], bodyRuns }));
} else if (
  SCENARIO === "GUIDANCE_VISIBLE" ||
  SCENARIO === "GUIDANCE_HIDDEN"
) {
  const visible = SCENARIO === "GUIDANCE_VISIBLE";
  emit("user/message", {
    id: "u1",
    source: { kind: "user" },
    content: [{ type: "text", text: "Read a.py once for analysis." }],
  });
  await sleep(40);
  const r1 = await runTool("c1", "read", { path: FILE }, { isError: false, content: "alpha\n" });
  emit("step/start", { turn: 0, step: 1 });
  const r2 = await runTool("c2", "read", { path: FILE }, { isError: false, content: "alpha\n" });
  const baseMessages = [
    { id: "m1", role: "assistant", content: [{ type: "text", text: "prior" }] },
  ];
  const entered = await callPreStep(
    deepFreeze({
      sessionID: SESSION,
      runID: RUN,
      agent: { id: ACTOR },
      turn: "0",
      step: "1",
      messages: baseMessages,
    }),
    async () => ({ kind: "enter", messages: baseMessages }),
  );
  assert.equal(entered.kind, "enter");
  assert.equal(entered.messages.length, baseMessages.length + 1);
  const guidance = entered.messages[entered.messages.length - 1];
  assert.equal(guidance.role, "user");
  assert.equal(guidance.source.kind, "rq4-guidance");
  assert.ok(String(guidance.id).startsWith("rq4-guidance:"));
  const guidanceText = nonEmptyGuidanceText(guidance);
  // The DSH host echoes the synthetic guidance as its own session user/message
  // event with the declared rq4-guidance source and the exact message id.
  emit("user/message", {
    id: guidance.id,
    source: guidance.source,
    content: guidance.content,
  });
  await sleep(60);
  const requestMessages = visible
    ? [
        { id: "m1", role: "assistant", content: [{ type: "text", text: "prior" }] },
        guidance,
      ]
    : [{ id: "m1", role: "assistant", content: [{ type: "text", text: "prior" }] }];
  const stream = callLlm(requestMessages);
  assert.ok(stream);
  emit("assistant/message", {
    id: "assistant-guidance",
    content: [{ type: "text", text: "I will continue carefully." }],
  });
  await sleep(150);
  emit("turn/end", { turn: 0, reason: { kind: "completed" } });
  await sleep(150);
  console.log("RESULT " + JSON.stringify({
    runs: [r1, r2],
    bodyRuns,
    guidance: {
      id: guidance.id,
      source: guidance.source,
      text: guidanceText,
      messageCount: entered.messages.length,
    },
  }));
} else {
  throw new Error("unknown scenario " + SCENARIO);
}
if (typeof effectDispose === "function") await effectDispose();
await sleep(60);
console.log("CASE_OK " + SCENARIO);
'''


def _run_scenario(
    tmp_path: Path,
    scenario: str,
    variant: str = "V2b",
    *,
    subtype_actions: dict[str, InterventionAction] | None = None,
):
    assert BUN is not None, "Bun runtime is required for the real DSH plugin"
    assert DSH_PLUGIN.is_file(), f"missing plugin: {DSH_PLUGIN}"
    tag = f"{scenario.lower()}_{variant.lower()}"
    session = f"dsh-e2e-{tag}"
    binding = _binding(
        tmp_path, session, variant, subtype_actions=subtype_actions
    )
    key = SessionKey(
        host=binding.scope[0],
        run_id=binding.scope[1],
        session_id=binding.scope[2],
        actor=binding.scope[3],
        generation=binding.scope[4],
        arm=binding.arm.value,
        revision=binding.revision,
        version=binding.version,
    )
    bridge = DshOnlineBridge()
    root = tmp_path / "native-run"
    root.mkdir()
    run_paths = run_artifact_paths(
        tmp_path / "exp",
        "batch_dsh_e2e",
        f"task_{tag}",
        "dsh",
        "full",
        0,
        f"run_{tag}",
    )
    state: dict = {
        "captured": [],
        "session": None,
        "denied_path": run_paths.denied_attempts_jsonl_path,
    }
    orch = _load_orchestrator()
    flusher = orch._load_flusher_mod().TelemetryFlusher(
        run_paths, tmp_dir=tmp_path / "tmp"
    )
    tracker = orch.UniversalTrustedFactsTracker(host="dsh", flusher=flusher)
    denied_observer = orch.UniversalDeniedObserver(host="dsh", flusher=flusher)

    def dispatch(native_session, event):
        state["session"] = native_session
        enriched = event
        if event.get("kind") != "ack":
            enriched = tracker.enrich_event(native_session, event)
        data = dict(enriched)
        receipt = bridge.handle_bound(native_session, data)
        denied_observer(native_session, data, receipt)
        state["captured"].append((data, receipt))
        return receipt

    serve_run(root, {key: binding}, session_dispatch=dispatch, owner="e2e-owner")
    try:
        script_path = tmp_path / "host.mjs"
        script_path.write_text(_NODE_SCRIPT, encoding="utf-8")
        env = os.environ.copy()
        env.update(
            {
                "DSH_PLUGIN_URL": DSH_PLUGIN.as_uri(),
                "RQ4_PYTHON_BIN": str(Path(sys.executable)),
                "RQ4_REPO_ROOT": str(ROOT),
                "RQ4_RUN_ID": RUN,
                "RQ4_NATIVE_ROOT": str(root),
                "RQ4_BRIDGE_TIMEOUT_MS": "20000",
                "TEST_SESSION": session,
                "TEST_ACTOR": ACTOR,
                "TEST_CWD": CWD,
                "TEST_FILE": FILE,
                "TEST_SCENARIO": scenario.split(":")[0],
            }
        )
        existing_pythonpath = env.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            f"{ROOT}{os.pathsep}{existing_pythonpath}"
            if existing_pythonpath
            else str(ROOT)
        )
        env.pop("RQ4_STATE_DIR", None)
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
            f"bun host {scenario} failed\nSTDOUT:\n{completed.stdout}\n"
            f"STDERR:\n{completed.stderr}"
        )
        assert f"CASE_OK {scenario}" in completed.stdout, completed.stdout
        result_line = next(
            line for line in completed.stdout.splitlines()
            if line.startswith("RESULT ")
        )
        summary = json.loads(result_line[len("RESULT "):])
        rows = _audit_rows(binding.audit_path)
        governor = state["session"].governor
        return summary, state, rows, governor, bridge
    finally:
        stop_run(root)


def _pre_rows(rows: list[dict]) -> dict[str, dict]:
    return {
        row["call_id"]: row
        for row in rows
        if row.get("call_id")
    }


def _assert_effective_count(governor, expected: int) -> None:
    blocks = governor.effective_blocks
    assert len(blocks) == expected, (len(blocks), blocks)
    for delivery_id in blocks:
        receipts = governor._deliveries[delivery_id].receipts
        assert {"written", "host_applied", "model_visible"} <= set(receipts)


@pytest.mark.parametrize("variant", ["V1", "V2a", "V2b"])
def test_dsh_e2e_a1_duplicate_read_blocks_then_first_genuine_retry_allows(
    tmp_path, variant
):
    summary, state, rows, governor, _bridge = _run_scenario(
        tmp_path, "A1", variant
    )
    r1, r2, r3 = summary["runs"]
    assert (r1["decision"], r1["bodyRuns"]) == ("allow", 1)
    assert r2["decision"] == "deny" and r2["bodyRuns"] == 0
    assert isinstance(r2["reason"], str) and r2["reason"].strip()
    if variant == "V2b":
        assert r3["decision"] == "allow" and r3["bodyRuns"] == 1
        assert summary["bodyRuns"] == 2

    pre = _pre_rows(rows)
    assert "c1" in pre, (rows[:8], list(pre), [d.get("name") for d, _ in state["captured"]])
    assert pre["c1"]["allow_execution"] is True
    assert pre["c1"]["decision_batch_id"] == "0:0"
    assert pre["c2"]["allow_execution"] is False
    assert pre["c2"]["detected"] is True
    assert pre["c2"]["decision_batch_id"] == "0:1"
    if variant == "V2b":
        assert pre["c3"]["allow_execution"] is True
        assert pre["c3"]["decision_batch_id"] == "0:2"
    _assert_effective_count(governor, 1)

    pre_receipts = {
        data["call_id"]: receipt.body
        for data, receipt in state["captured"]
        if data.get("name") == "tools/pre-execute"
    }
    assert pre_receipts["c2"]["decision"] == "deny"
    assert pre_receipts["c2"]["reason"] == r2["reason"]

    denied = _audit_rows(state["denied_path"])
    if variant == "V2b":
        assert [row.get("call_id") for row in denied] == ["c2"], denied
        assert len(denied) == 1
    else:
        assert "c2" in [row.get("call_id") for row in denied], denied
    drow = next(row for row in denied if row.get("call_id") == "c2")
    assert drow["tool_name"] == "read"
    assert drow["raw_arguments"] == {"path": FILE}
    assert drow["denied_before_start"] is True
    assert drow["reason"] == r2["reason"]
    mid = drow["model_decision_id"]
    assert isinstance(mid, str) and mid.strip()
    batch = pre["c2"]["decision_batch_id"]
    assert (
        mid in {drow["call_id"], batch, batch.split(":")[0]}
        or drow["call_id"] in mid
    )
    assert pre["c2"]["allow_execution"] is False


def test_dsh_e2e_a1_v0d_detects_c2_without_blocking_or_denied(tmp_path):
    summary, state, rows, governor, _bridge = _run_scenario(
        tmp_path, "A1", "V0-D"
    )
    r1, r2, _r3 = summary["runs"]
    assert (r1["decision"], r1["bodyRuns"]) == ("allow", 1)
    assert r2["decision"] == "allow" and r2["bodyRuns"] == 1
    assert summary["bodyRuns"] == 3

    pre = _pre_rows(rows)
    assert pre["c2"]["detected"] is True
    assert pre["c2"]["allow_execution"] is True
    assert _audit_rows(state["denied_path"]) == []
    assert len(governor.effective_blocks) == 0


def test_dsh_e2e_e2_forbidden_change_stays_blocked_on_retry(tmp_path):
    summary, state, rows, governor, _bridge = _run_scenario(tmp_path, "E2")
    r1, r2 = summary["runs"]
    assert r1["decision"] == "deny" and r1["bodyRuns"] == 0, (
        summary["runs"],
        [
            {k: row.get(k) for k in ("call_id", "detected", "policy_subtype", "allow_execution", "reason_code", "balance_decision")}
            for row in rows
            if row.get("call_id") in {"e1", "e2"}
        ],
        [
            {k: row.get(k) for k in ("stage", "outcome", "reason", "hit_subtype", "call_id")}
            for row in getattr(governor._session, "semantic_evidence", ())
        ],
        [
            (d.get("name"), d.get("origin"), d.get("visible_text"))
            for d, _ in state["captured"]
            if d.get("name") == "user/message"
        ],
    )
    assert r2["decision"] == "deny" and r2["bodyRuns"] == 0
    assert summary["bodyRuns"] == 0
    assert isinstance(r1["reason"], str) and r1["reason"].strip()
    assert isinstance(r2["reason"], str) and r2["reason"].strip()
    assert "E.2" not in r1["reason"]
    assert "E.2" not in r2["reason"]

    pre = _pre_rows(rows)
    assert pre["e1"]["allow_execution"] is False
    assert pre["e1"]["detected"] is True
    assert pre["e1"]["decision_batch_id"] == "0:0"
    assert pre["e2"]["allow_execution"] is False
    assert pre["e2"]["detected"] is True
    assert pre["e2"]["decision_batch_id"] == "0:1"
    _assert_effective_count(governor, 2)

    pre_receipts = {
        data["call_id"]: receipt.body
        for data, receipt in state["captured"]
        if data.get("name") == "tools/pre-execute"
    }
    assert pre_receipts["e1"]["decision"] == "deny"
    assert pre_receipts["e2"]["decision"] == "deny"

    denied = _audit_rows(state["denied_path"])
    assert [row.get("call_id") for row in denied] == ["e1", "e2"], denied
    assert len(denied) == 2
    edit_args = {"file_path": FILE, "old_string": "a", "new_string": "b"}
    for call_id, reason in (("e1", r1["reason"]), ("e2", r2["reason"])):
        drow = next(row for row in denied if row.get("call_id") == call_id)
        assert drow["tool_name"] == "edit"
        assert drow["raw_arguments"] == edit_args
        assert drow["denied_before_start"] is True
        assert drow["reason"] == reason
        mid = drow["model_decision_id"]
        assert isinstance(mid, str) and mid.strip()
        batch = pre[call_id]["decision_batch_id"]
        assert mid in {call_id, batch, batch.split(":")[0]} or call_id in mid
        assert pre[call_id]["allow_execution"] is False


def _guidance_pre_step(state: dict) -> tuple[dict, dict]:
    pre_steps = [
        (data, receipt)
        for data, receipt in state["captured"]
        if data.get("name") == "agent/pre-step"
    ]
    assert len(pre_steps) == 1, (
        len(pre_steps),
        [
            (data.get("name"), data.get("origin"))
            for data, _ in state["captured"]
        ],
    )
    data, receipt = pre_steps[0]
    body = receipt.body
    delivery_id = body.get("delivery_id")
    lease = body.get("lease")
    assert isinstance(delivery_id, str) and delivery_id
    assert isinstance(lease, str) and lease
    assert body.get("additionalContexts"), body
    assert lease.startswith(f"dsh-lease:{delivery_id}:")
    return data, body


@pytest.mark.parametrize(
    ("action", "expected_action"),
    [
        (InterventionAction.REMIND_POST, "remind_post"),
        (InterventionAction.GUIDE_POST, "guide_post"),
    ],
)
def test_dsh_e2e_guidance_confirms_written_host_applied_and_model_visible(
    tmp_path, action, expected_action
):
    summary, state, rows, governor, _bridge = _run_scenario(
        tmp_path,
        "GUIDANCE_VISIBLE",
        subtype_actions={"A.1": action},
    )
    r1, r2 = summary["runs"]
    assert (r1["decision"], r1["bodyRuns"]) == ("allow", 1)
    assert (r2["decision"], r2["bodyRuns"]) == ("allow", 1)
    assert summary["bodyRuns"] == 2

    _data, body = _guidance_pre_step(state)
    delivery_id = body["delivery_id"]
    lease = body["lease"]

    guidance = summary["guidance"]
    assert guidance["source"] == {"kind": "rq4-guidance"}
    assert guidance["id"] == f"rq4-guidance:{lease}"
    assert guidance["messageCount"] == 2
    assert guidance["text"].strip()

    # The echoed synthetic user/message is a system fact, never human input.
    guidance_users = [
        data
        for data, _ in state["captured"]
        if data.get("name") == "user/message"
        and data.get("message_id") == guidance["id"]
    ]
    assert len(guidance_users) == 1
    assert guidance_users[0]["origin"] == "system"
    gaps = state["session"].gaps
    assert not any(gap.get("gap") == "unobservable_user" for gap in gaps), gaps

    delivery = governor._deliveries[delivery_id]
    assert set(delivery.receipts) == {
        "written",
        "host_applied",
        "model_visible",
    }
    assert delivery.audit.written_at is not None
    assert delivery.audit.host_applied_at is not None
    assert delivery.audit.model_visible_at is not None
    assert delivery.audit.reason_code == "receipt"
    assert delivery.audit.receipt_stage == "model_visible"
    assert delivery.audit.injection_status == "sent"
    assert delivery.audit.injected_chars is not None
    assert delivery.audit.injected_chars > 0
    assert delivery_id in governor.delivered_prompts

    final = [
        row for row in rows if row.get("delivery_id") == delivery_id
    ][-1]
    assert final["policy_action"] == expected_action
    assert final["stage"] == "pre"
    assert final["written_at"] is not None
    assert final["host_applied_at"] is not None
    assert final["model_visible_at"] is not None
    assert final["reason_code"] == "receipt"
    assert final["receipt_stage"] == "model_visible"
    assert final["injection_status"] == "sent"
    assert final["injected_chars"] == final["proposed_chars"]
    assert final["injected_chars"] > 0


def test_dsh_e2e_guidance_absent_from_llm_stream_never_confirms_model_visible(
    tmp_path,
):
    summary, state, rows, governor, _bridge = _run_scenario(
        tmp_path,
        "GUIDANCE_HIDDEN",
        subtype_actions={"A.1": InterventionAction.REMIND_POST},
    )
    r1, r2 = summary["runs"]
    assert (r1["decision"], r1["bodyRuns"]) == ("allow", 1)
    assert (r2["decision"], r2["bodyRuns"]) == ("allow", 1)
    assert summary["bodyRuns"] == 2

    _data, body = _guidance_pre_step(state)
    delivery_id = body["delivery_id"]
    lease = body["lease"]
    guidance = summary["guidance"]
    assert guidance["id"] == f"rq4-guidance:{lease}"
    assert guidance["messageCount"] == 2

    delivery = governor._deliveries[delivery_id]
    assert {"written", "host_applied"} <= set(delivery.receipts)
    assert "model_visible" not in delivery.receipts
    assert delivery.audit.written_at is not None
    assert delivery.audit.host_applied_at is not None
    assert delivery.audit.model_visible_at is None
    assert delivery.audit.reason_code == "receipt"
    assert delivery.audit.receipt_stage == "host_applied"
    assert delivery.audit.injection_status == "proposed"
    assert delivery.audit.injected_chars is None
    assert delivery_id not in governor.delivered_prompts

    final = [
        row for row in rows if row.get("delivery_id") == delivery_id
    ][-1]
    assert final["written_at"] is not None
    assert final["host_applied_at"] is not None
    assert final["model_visible_at"] is None
    assert final["reason_code"] == "receipt"
    assert final["receipt_stage"] == "host_applied"
    assert final["injected_chars"] is None
    assert final["injection_status"] == "proposed"
