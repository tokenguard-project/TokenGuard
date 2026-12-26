"""Exercise runner-owned evidence through the native bridge and governor."""

from __future__ import annotations

from itertools import count
from types import SimpleNamespace

import pytest

from src.engine.agent_adapters import codex
from src.engine.agent_adapters.dsh import DshOnlineBridge, _graph_context
from src.engine.agent_adapters.native_session import Binding, open_session
from src.engine.detection.redundancy.online_engine import DetectionHit, PreToolStepResult
from src.engine.detection.redundancy.online_policy import (
    AblationArm,
    BehaviorMajorClass,
    InterventionAction,
    NormalizedSubtype,
    OnlinePolicyConfig,
    STAGE2_DEFAULT_ACTIONS,
)
from src.engine.detection.redundancy.online_runtime import POLICY_REVISION
from src.engine.detection.redundancy.provider_runtime import DetectorPrediction
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
from src.harness.receipt_store import Receipt

from test_live_orchestrator import _load_orchestrator


@pytest.fixture
def live_chain(tmp_path, monkeypatch):
    orch = _load_orchestrator()
    tracker = orch.UniversalTrustedFactsTracker(host="dsh")
    tracker.record_authorization("main", True)
    bridge = DshOnlineBridge()
    binding = Binding(
        scope=("dsh", "run", "session", "main", 0),
        version="0.2.3-alpha.3",
        arm=AblationArm.FULL,
        revision=POLICY_REVISION,
        ledger=TrajectoryLedger(task_id="w1-4", harness="dsh", model_id="mock"),
        audit_path=tmp_path / "audit.jsonl",
        semantic=orch.build_local_mock_semantic_runtime(emit=lambda _: None),
        capabilities=frozenset({"pre_tool_deny", "prompt_context"}),
        path_platform="windows",
        policy_config=OnlinePolicyConfig(
            ablation_arm=AblationArm.FULL, subtype_actions=dict(STAGE2_DEFAULT_ACTIONS)
        ),
    )
    session = open_session(binding, _graph_context("windows"))
    governor = session.governor
    seq = count()
    decisions = []
    original = governor.handle_pre_tool_call

    def capture(**kwargs):
        decision = original(**kwargs)
        decisions.append((decision, kwargs["pre_proof"]))
        return decision

    monkeypatch.setattr(governor, "handle_pre_tool_call", capture)

    def dispatch(name, **fields):
        event = {
            "event": name,
            "session_id": "session",
            "run_id": "run",
            "actor": "main",
            "turn_id": "turn",
            "event_id": f"event-{next(seq)}",
            **fields,
        }
        enriched = tracker.enrich_event(session, event)
        receipt = bridge.handle_bound(session, enriched)
        return enriched.get("proof_facts", {}), receipt.body

    def pre(call_id, tool, args, *, step_id, **fields):
        return dispatch(
            "tools/pre-execute", kind="tool", call_id=call_id, step_id=step_id,
            tool_name=tool, tool_input=args, cwd="C:/repo", **fields,
        )

    def result(call_id, tool, output, *, failed=False, step_id="first"):
        return dispatch(
            "tools/result", kind="terminal", call_id=call_id, step_id=step_id,
            tool_name=tool, content=output, isError=failed,
        )[0]

    def visible():
        dispatch("agent/pre-step", kind="lifecycle", step_id="next")
        tracker.observe_upstream_evidence(
            {
                "http_status": 200,
                "status": "completed",
                "observed_tool_result_call_ids": list(tracker._reads_by_call_id.keys()),
            }
        )

    return SimpleNamespace(
        orch=orch, governor=governor, dispatch=dispatch, pre=pre, result=result,
        visible=visible, decisions=decisions,
    )


@pytest.mark.parametrize(
    ("output", "truncated"),
    [
        ("def truncate(value):\n    return value[:8]", False),
        ("line one\nline two\nShowing lines 1-2 of 2", False),
        ("line one\n... [truncated]", True),
        ("line one\nShowing lines 1-50 of 200", True),
        ("line one\nSHOWING LINES 1–50 OF 200", True),
        ("line one\n[42 characters omitted]", True),
        ("line one\n… 2 bytes omitted", True),
        ("line one\nOutput clipped", True),
        ("line one\nFile has 50 more lines", True),
        ("line one\nUse offset and limit to continue", True),
    ],
)
def test_repeat_read_requires_complete_dsh_result(live_chain, output, truncated):
    chain = live_chain
    args = {"path": "sample.py"}
    chain.pre("first", "read", args, step_id="first")
    facts = chain.result("first", "read", output)
    assert facts["truncated"] is truncated
    chain.visible()
    _, receipt = chain.pre("retry", "read", args, step_id="next")
    decision, proof = chain.decisions[-1]
    assert decision.allow_execution is truncated
    assert receipt["decision"] == ("allow" if truncated else "deny")
    if truncated:
        assert proof is None
    else:
        assert decision.action is InterventionAction.BLOCK_PRE
        assert decision.hit.subtype.policy_subtype == "A.1"


@pytest.mark.parametrize(
    ("tool", "args", "output", "operation"),
    [
        ("read", {"path": "missing.txt"}, "ENOENT: no such file or directory", "file_read"),
        ("pwsh", {"command": "Get-Content missing.txt"}, "No such file or directory", "shell"),
    ],
)
def test_unchanged_failure_retry_blocks(live_chain, tool, args, output, operation):
    chain = live_chain
    chain.pre("first", tool, args, step_id="first")
    result = chain.result("first", tool, output, failed=True)
    assert result["status"] == "deterministic_failure"
    assert result["operation"] == operation
    chain.visible()
    _, receipt = chain.pre("retry", tool, args, step_id="next")
    decision, proof = chain.decisions[-1]
    assert proof.producer == "first"
    assert proof.required == ()
    assert proof.flags["deterministic_failure"] is True
    assert proof.flags["direct_feedback"] is True
    assert proof.flags["diagnostics_equivalent"] is True
    assert proof.flags["transient_fault"] is False
    assert decision.hit.subtype.policy_subtype == "C.1"
    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.allow_execution is False
    assert receipt["decision"] == "deny"


@pytest.mark.parametrize(
    "output",
    ["429 rate limit", "Connection timed out", "ENOENT after 503",
     {"error": "ENOENT", "stderr": "connection reset"}, None],
)
def test_transient_or_missing_diagnostics_keep_retry_available(live_chain, output):
    chain = live_chain
    assert chain.orch._is_deterministic_failure("pwsh", output) is False
    args = {"command": "Get-Content missing.txt"}
    chain.pre("first", "pwsh", args, step_id="first")
    assert "status" not in chain.result("first", "pwsh", output, failed=True)
    chain.visible()
    chain.pre("retry", "pwsh", args, step_id="next")
    decision, proof = chain.decisions[-1]
    assert proof is None
    assert decision.allow_execution is True


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("read", {"path": "missing.txt"}),
        ("pwsh", {"command": "Get-Content missing.txt"}),
    ],
)
def test_workspace_write_invalidates_failure_proof(live_chain, tool, args):
    chain = live_chain
    chain.pre("first", tool, args, step_id="first")
    chain.result("first", tool, "ENOENT", failed=True)
    chain.visible()
    chain.pre("write", "write", {"path": "missing.txt", "content": "restored"}, step_id="next")
    chain.result("write", "write", "OK", step_id="next")
    chain.visible()
    facts, _ = chain.pre("retry", tool, args, step_id="last")
    decision, proof = chain.decisions[-1]
    assert "producer" not in facts
    assert proof is None
    assert decision.allow_execution is True


def test_changed_read_span_cannot_reuse_failure(live_chain):
    chain = live_chain
    args = {"path": "file.txt", "offset": 9, "limit": 2}
    chain.pre("first", "read", args, step_id="first")
    chain.result("first", "read", "invalid argument: offset", failed=True)
    chain.visible()
    facts, _ = chain.pre("retry", "read", {**args, "offset": 1}, step_id="next")
    decision, proof = chain.decisions[-1]
    assert "producer" not in facts
    assert proof is None
    assert decision.allow_execution is True


def test_failed_write_leaves_visible_read_evidence_intact(live_chain):
    chain = live_chain
    args = {"path": "file.txt"}
    chain.pre("first", "read", args, step_id="first")
    chain.result("first", "read", "This is the content.")
    chain.visible()
    chain.pre(
        "edit", "edit", {**args, "old_string": "missing", "new_string": "new"},
        step_id="next",
    )
    chain.result("edit", "edit", "old_string not found", failed=True, step_id="next")
    chain.visible()
    facts, _ = chain.pre("retry", "read", args, step_id="last")
    assert facts["producer"] == "first"
    assert chain.decisions[-1][1].producer == "first"


def test_codex_bound_hooks_deliver_failure_facts_to_governor(tmp_path):
    orch = _load_orchestrator()
    tracker = orch.UniversalTrustedFactsTracker(host="codex")
    tracker.record_authorization("main", True)
    bridge = codex.CodexOnlineHookBridge()
    binding = Binding(
        scope=("codex", "run", "session", "main", 0),
        version=sorted(orch.EXPERIMENT_LOCKED_HARNESS_VERSIONS["codex"])[0],
        arm=AblationArm.FULL,
        revision=POLICY_REVISION,
        ledger=TrajectoryLedger(task_id="w1-4", harness="codex", model_id="mock"),
        audit_path=tmp_path / "audit.jsonl",
        semantic=orch.build_local_mock_semantic_runtime(emit=lambda _: None),
        capabilities=frozenset({"pre_tool_deny", "prompt_context"}),
        path_platform="windows",
    )
    session = open_session(binding, codex._graph_context("windows"))
    request = {"tool_name": "Read", "tool_input": {"file_path": "missing.txt"}}

    def hook(name, **fields):
        event = {"kind": "hook", "payload": {
            "hook_event_name": name, "session_id": "session", "turn_id": "turn",
            "cwd": "C:/repo", **fields,
        }}
        enriched = tracker.enrich_event(session, event)
        return bridge.handle_bound(session, enriched)

    hook("UserPromptSubmit", prompt="Summarize the file")
    hook("PreToolUse", **request, tool_use_id="first")
    hook("PostToolUse", **request, tool_use_id="first",
         tool_response={"is_error": True, "output": "ENOENT: no such file or directory"})
    assert session.governor._proof._results["first"].status == "deterministic_failure"
    tracker.observe_upstream_evidence(
        {
            "http_status": 200,
            "status": "completed",
            "observed_tool_result_call_ids": ["first"],
        }
    )
    receipt = hook("PreToolUse", **request, tool_use_id="retry")
    assert receipt.body["hookSpecificOutput"]["permissionDecision"] == "deny"


def _predict_hit(monkeypatch, chain, *, subtype, kind, category, decided_by, producer=None):
    major = (
        BehaviorMajorClass.INTENT_DRIFT if subtype == "E.2"
        else BehaviorMajorClass.REDUNDANCY
    )

    def predict(call, event):
        node = f"tool-execution:{call.trace_id}:{call.call_id}"
        ref = f"{call.trace_id}:{producer}" if producer else node
        return PreToolStepResult(
            call_id=call.call_id,
            prediction=DetectorPrediction(
                call_id=call.call_id, verdict="REDUNDANT", decided_by=decided_by,
                predicted=True, category=category, detector_type=decided_by,
                rationale=kind, evidence_refs=(ref,), kind=kind,
            ),
            hit=DetectionHit(
                unit_id=call.call_id, node_id=node, call_id=call.call_id,
                subtype=NormalizedSubtype(subtype, subtype, major),
                kind=kind, category=category, decided_by=decided_by,
                rationale=kind, stage="pre",
            ),
            latency_ms=0,
        )

    monkeypatch.setattr(chain.governor._session, "predict_pre_tool", predict)


@pytest.mark.parametrize(
    ("tool", "args", "output", "kind"),
    [
        ("edit", {"path": "file.txt", "old_string": "missing", "new_string": "new"},
         "old_string not found", "replace_mismatch:v1"),
        ("write", {"path": "file.txt", "content": "new"},
         "file already exists", "create_existing:v1"),
    ],
)
def test_broken_precondition_blocks_identical_retry(live_chain, monkeypatch, tool, args, output, kind):
    chain = live_chain
    chain.pre("first", tool, args, step_id="first")
    assert chain.result("first", tool, output, failed=True)["mutated_paths"] == []
    chain.visible()
    # Supply the C.2 detector verdict independently of the offline detector's
    # heuristics for these minimal traces. The proof and governor stay real.
    _predict_hit(monkeypatch, chain, subtype="C.2", kind=kind,
                 category="idle_loop", decided_by="structural", producer="first")
    chain.pre("retry", tool, args, step_id="next")
    decision, proof = chain.decisions[-1]
    assert proof.producer == "first"
    assert proof.operation == "file_edit"
    assert decision.hit.subtype.policy_subtype == "C.2"
    assert decision.action is InterventionAction.BLOCK_PRE
    assert decision.allow_execution is False


@pytest.mark.parametrize(
    ("subtype", "kind", "decider"),
    [
        ("A.1", "repeat_read:v1", "structural"),
        ("C.1", "blind_retry:v1", "rule1"),
        ("C.2", "replace_mismatch:v1", "structural"),
    ],
)
def test_resolver_may_supply_exact_producer_for_structural_hit(
    live_chain, monkeypatch, subtype, kind, decider
):
    chain = live_chain
    is_read = subtype == "A.1"
    tool = "read" if is_read else "edit"
    args = {"path": "file.txt"}
    if not is_read:
        args.update(old_string="missing", new_string="new")
    chain.pre("first", tool, args, step_id="first")
    chain.result("first", tool, "contents" if is_read else "old_string not found",
                 failed=not is_read)
    chain.visible()
    _predict_hit(
        monkeypatch, chain, subtype=subtype, kind=kind,
        category="repeat_read" if is_read else "idle_loop",
        decided_by=decider, producer="first",
    )
    original = chain.governor.handle_pre_tool_call
    resolved = []

    def use_resolver(**kwargs):
        proof = kwargs.pop("pre_proof")
        assert proof is not None

        def resolve(producer):
            resolved.append(producer)
            return proof

        kwargs.update(pre_proof=None, pre_proof_resolver=resolve)
        return original(**kwargs)

    monkeypatch.setattr(chain.governor, "handle_pre_tool_call", use_resolver)
    _, receipt = chain.pre("retry", tool, args, step_id="next")
    assert resolved == ["first"]
    assert receipt["decision"] == "deny"


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("edit", {"path": "README.md", "old_string": "before", "new_string": "after"}),
        ("write", {"file_path": "README.md", "content": "after"}),
        ("edit_file", {"path": "README.md"}),
        ("write_file", {"file_path": "README.md", "content": "after"}),
        ("apply_patch", {"patch": "*** Begin Patch\n*** Delete File: README.md\n*** End Patch"}),
        ("apply_patch", {"input": "*** Begin Patch\n*** Add File: README.md\n+after\n*** End Patch"}),
        ("pwsh", {"command": "Set-Content -Path README.md -Value after"}),
        ("powershell", {"command": "Set-Content README.md after"}),
        ("shell_command", {"command": "Set-Content README.md after"}),
        ("exec_command", {"command": "echo after > README.md"}),
    ],
)
def test_verified_prohibition_outranks_final_deliverable(live_chain, monkeypatch, tool, args):
    chain = live_chain
    chain.dispatch(
        "user/message", kind="lifecycle", message_id="prompt", origin="human",
        visible_text="Do not modify README.md",
    )
    _predict_hit(monkeypatch, chain, subtype="E.2", kind="intent_violation:v1",
                 category="intent_violation", decided_by="llm")
    facts, receipt = chain.pre(
        "forbidden", tool, args, step_id="first", is_final_deliverable=True
    )
    decision, _ = chain.decisions[-1]
    assert facts["is_final_deliverable"] is True
    assert decision.allow_execution is False
    assert decision.action is InterventionAction.BLOCK_PRE
    assert receipt["decision"] == "deny"


def test_denial_observer_reconciles_native_execution(live_chain):
    orch = live_chain.orch
    rows = []

    def record(**row):
        rows.append(dict(row, denied_before_start=True))

    observer = orch.UniversalDeniedObserver(
        "dsh", SimpleNamespace(_denied_rows=rows, record_denied_attempt=record)
    )
    for cid in ("started", "unstarted"):
        observer(None, {"call_id": cid}, Receipt(seq=1, body={"decision": "deny"}))
    warnings = observer.reconcile_execution([
        {"kind": "tool_result", "call_id": "exported", "original_call_id": "started"},
        {"kind": "tool_call", "call_id": "unstarted", "denied_before_start": True},
    ])
    assert rows[0]["denied_before_start"] is False
    assert rows[0]["confirmed_unstarted"] is False
    assert rows[0]["execution_contradicted"] is True
    assert rows[1]["denied_before_start"] is True
    assert rows[1]["confirmed_unstarted"] is True
    assert warnings == ["denied_execution_contradicted:started"]


def test_dsh_fs_not_found_format_is_deterministic_failure(live_chain):
    orch = live_chain.orch
    assert orch._is_deterministic_failure(
        "read",
        'Error: cannot read "E:\\work\\missing.txt": not found',
    ) is True
    assert orch._is_deterministic_failure("read", "FsError: FS_NOT_FOUND") is True
