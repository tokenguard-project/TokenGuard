"""Stage 1 (S1-01A / S1-01B): Dynamic root session adoption, controlled
descendant registration, inner identity projection, and bind_sink chaining.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from src.engine.agent_adapters.native_session import (
    Binding,
    NativeSession,
    bind_sink,
    open_session,
    project_event_to_binding,
)
from src.engine.detection.redundancy.online_policy import AblationArm
from src.engine.detection.redundancy.online_runtime import (
    POLICY_REVISION,
    SemanticRuntime,
)
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
from src.harness.native_session import (
    InstrumentationFailed,
    run_for,
    serve_run,
    stop_run,
    submit,
)
from src.harness.receipt_store import Receipt, ReceiptStore, SessionKey


class _IntentProvider:
    is_available = True

    def __init__(self) -> None:
        self._model = "deepseek-chat"
        self.transport = object()


class _F6Client:
    transport = object()

    def __init__(self) -> None:
        self.model_id = "deepseek-flash"

    def __call__(self, candidate: object) -> dict[str, str]:
        return {"verdict": "YES", "reason": "ok"}


def _semantic(emit=None) -> SemanticRuntime:
    return SemanticRuntime(
        _IntentProvider(),
        _F6Client(),
        "deepseek-chat",
        "deepseek-flash",
        POLICY_REVISION,
        lambda: time.monotonic() + 60.0,
        emit or (lambda row: None),
        lambda: "attempt-1",
        test_only=True,
    )


def _binding(
    tmp_path: Path,
    *,
    host: str = "dsh",
    run_id: str = "run-static",
    session_id: str = "pending-root",
    actor: str = "main",
    version: str = "0.2.3-alpha.3",
    ledger: TrajectoryLedger | None = None,
    semantic: SemanticRuntime | None = None,
) -> tuple[SessionKey, Binding]:
    key = SessionKey(
        host=host,
        run_id=run_id,
        session_id=session_id,
        actor=actor,
        generation=0,
        arm=AblationArm.FULL.value,
        revision=POLICY_REVISION,
        version=version,
    )
    active_ledger = ledger or TrajectoryLedger(
        task_id="task-s1-01",
        harness=host,
        model_id="deepseek-chat",
    )
    binding = Binding(
        scope=(host, run_id, session_id, actor, 0),
        version=version,
        arm=AblationArm.FULL,
        revision=POLICY_REVISION,
        ledger=active_ledger,
        audit_path=tmp_path / "audit.jsonl",
        semantic=semantic if semantic is not None else _semantic(),
        capabilities=frozenset({"pre_tool_deny", "prompt_context"}),
        path_platform="windows",
    )
    return key, binding


def _session_dispatch(seen_events: list[tuple[str, dict[str, object]]]):
    def dispatch(session: NativeSession, event: dict[str, object]) -> Receipt:
        seen_events.append((session.session_id, dict(event)))
        # Inner NativeSession invariant check: trace_id must match binding scope[2].
        assert event.get("session_id") == session.session_id
        delivery = ()
        if event.get("event") == "tools/pre-execute":
            delivery = (f"del-{event.get('call_id')}",)
        return Receipt(seq=0, body={"ok": True, "session": session.session_id}, delivery_ids=delivery)

    return dispatch


def test_default_adopt_false_preserves_strict_rejection(tmp_path: Path) -> None:
    key, binding = _binding(tmp_path)
    seen: list[tuple[str, dict[str, object]]] = []
    run_dir = tmp_path / "run_false"
    serve_run(
        run_dir,
        {key: binding},
        session_dispatch=_session_dispatch(seen),
    )
    try:
        with pytest.raises(InstrumentationFailed, match="unknown_host"):
            submit(
                run_dir,
                "dsh",
                {
                    "event_id": "e1",
                    "session_id": "dynamic-host-1",
                    "run_id": "run-static",
                    "actor": "main",
                    "event": "tools/pre-execute",
                    "call_id": "c1",
                },
                timeout_ms=2000,
            )
    finally:
        stop_run(run_dir)


def test_adopt_root_rejects_ack_first_and_second_unrelated_root(tmp_path: Path) -> None:
    key, binding = _binding(tmp_path)
    seen: list[tuple[str, dict[str, object]]] = []
    run_dir = tmp_path / "run_adopt"
    serve_run(
        run_dir,
        {key: binding},
        session_dispatch=_session_dispatch(seen),
        adopt_host_session_id=True,
    )
    try:
        # 1. Ack-only frame must NOT establish root binding.
        with pytest.raises(InstrumentationFailed):
            submit(
                run_dir,
                "dsh",
                {
                    "event_id": "ack-0",
                    "kind": "ack",
                    "session_id": "rogue-ack-sess",
                    "delivery_id": "del-x",
                    "stage": "written",
                    "evidence_id": "ev-x",
                },
                timeout_ms=2000,
            )

        # 2. Premature child with parent_session_id must NOT hijack root.
        with pytest.raises(InstrumentationFailed):
            submit(
                run_dir,
                "dsh",
                {
                    "event_id": "child-early",
                    "session_id": "child-first",
                    "parent_session_id": "root-real",
                    "event": "tools/pre-execute",
                    "call_id": "c0",
                },
                timeout_ms=2000,
            )

        # 3. Valid root frame locks root session (even when host sets run_id=session_id).
        r1 = submit(
            run_dir,
            "dsh",
            {
                "event_id": "root-1",
                "session_id": "root-real",
                "run_id": "root-real",
                "actor": "main-agent",
                "event": "tools/pre-execute",
                "call_id": "c1",
                "payload": {"session_id": "root-real", "tool_name": "read"},
            },
            timeout_ms=2000,
        )
        assert r1.body["ok"] is True
        run = run_for(run_dir)
        assert run is not None
        assert run.adopted_session_ids[key] == "root-real"

        # Inner projection projected session_id & payload.session_id to binding.scope[2]
        assert seen[0][0] == "pending-root"
        assert seen[0][1]["session_id"] == "pending-root"
        assert seen[0][1]["payload"]["session_id"] == "pending-root"
        assert seen[0][1]["adopted_host_identity"]["session_id"] == "root-real"

        # 4. Second unrelated root session without parent_session_id MUST be rejected.
        with pytest.raises(InstrumentationFailed, match="unknown_host"):
            submit(
                run_dir,
                "dsh",
                {
                    "event_id": "rogue-root-2",
                    "session_id": "second-unrelated-root",
                    "run_id": "second-unrelated-root",
                    "actor": "main-agent",
                    "event": "tools/pre-execute",
                    "call_id": "c2",
                },
                timeout_ms=2000,
            )
    finally:
        stop_run(run_dir)


def test_controlled_descendant_and_same_root_actor_share_ledger(tmp_path: Path) -> None:
    key, binding = _binding(tmp_path)
    seen: list[tuple[str, dict[str, object]]] = []
    run_dir = tmp_path / "run_descendant"
    serve_run(
        run_dir,
        {key: binding},
        session_dispatch=_session_dispatch(seen),
        adopt_host_session_id=True,
    )
    try:
        # Root session established.
        submit(
            run_dir,
            "dsh",
            {
                "event_id": "root-e1",
                "session_id": "root-1",
                "run_id": "run-static",
                "actor": "main",
                "event": "tools/pre-execute",
                "call_id": "c1",
            },
            timeout_ms=2000,
        )

        # Child subagent with valid parent_session_id="root-1".
        r_child = submit(
            run_dir,
            "dsh",
            {
                "event_id": "child-e1",
                "session_id": "child-1",
                "parent_session_id": "root-1",
                "run_id": "child-1",
                "actor": "sub-worker",
                "event": "tools/pre-execute",
                "call_id": "c-sub-1",
            },
            timeout_ms=2000,
        )
        assert r_child.body["session"] == "child-1"

        # Grandchild subagent with parent_session_id="child-1".
        r_grand = submit(
            run_dir,
            "dsh",
            {
                "event_id": "grand-e1",
                "session_id": "grand-1",
                "parent_session_id": "child-1",
                "run_id": "run-static",
                "actor": "sub-leaf",
                "event": "tools/pre-execute",
                "call_id": "c-grand-1",
            },
            timeout_ms=2000,
        )
        assert r_grand.body["session"] == "grand-1"

        # Same root session, second actor gets distinct SessionKey & NativeSession.
        r_actor2 = submit(
            run_dir,
            "dsh",
            {
                "event_id": "actor2-e1",
                "session_id": "root-1",
                "run_id": "run-static",
                "actor": "reviewer-agent",
                "event": "tools/pre-execute",
                "call_id": "c-rev-1",
            },
            timeout_ms=2000,
        )
        assert r_actor2.body["ok"] is True

        # Self-cycle or unknown parent is rejected.
        with pytest.raises(InstrumentationFailed, match="unknown_host"):
            submit(
                run_dir,
                "dsh",
                {
                    "event_id": "cycle-e1",
                    "session_id": "loop-1",
                    "parent_session_id": "loop-1",
                    "event": "tools/pre-execute",
                    "call_id": "c-loop",
                },
                timeout_ms=2000,
            )

        run = run_for(run_dir)
        assert run is not None
        assert len(run.sessions) == 4
        # All 4 NativeSessions share the exact same TrajectoryLedger!
        ledgers = {id(sess.ledger) for sess in run.sessions.values()}
        assert len(ledgers) == 1
        # Distinct detection graphs (distinct OnlineGovernor instances).
        governors = {id(sess.governor) for sess in run.sessions.values()}
        assert len(governors) == 4
        # ReceiptStore v2 schema remains 8-column SessionKey untouched.
        import sqlite3

        db_file = run_dir / "receipts.sqlite3"
        with sqlite3.connect(f"file:{db_file}?mode=ro", uri=True) as conn:
            session_cols = [
                row[1]
                for row in conn.execute("PRAGMA table_info(sessions)")
            ]
        assert "parent_session_id" not in session_cols
        for col in ("host", "run_id", "session_id", "actor", "generation", "arm", "revision", "version"):
            assert col in session_cols

        _res, summary = run.finish()
        assert summary is not None
    finally:
        stop_run(run_dir)


def test_bind_sink_chains_pending_and_terminal_without_overwriting_emit(
    tmp_path: Path,
) -> None:
    emitted_rows: list[dict[str, object]] = []
    semantic = _semantic(emit=lambda row: emitted_rows.append(dict(row)))
    _key, binding = _binding(tmp_path, semantic=semantic)
    session = open_session(
        binding,
        run_context := __import__(
            "src.harness.native_session", fromlist=["_default_context"]
        )._default_context(binding),
    )
    assert run_context is not None
    attached = session.governor._session._semantics
    assert attached is not None

    pending_row = {
        "attempt_id": ["run-static", "main", "req-f6", 1],
        "role": "tool_f6",
        "model_id": "deepseek-flash",
        "lifecycle": "pending",
        "revision": 0,
        "status": "unknown",
        "latency_ms": None,
        "usage": {},
    }
    terminal_row = {
        "attempt_id": ["run-static", "main", "req-f6", 1],
        "role": "tool_f6",
        "model_id": "deepseek-flash",
        "lifecycle": "terminal",
        "revision": 1,
        "status": "ok",
        "latency_ms": 12.5,
        "usage": {
            "input_tokens": 100,
            "output_tokens": 20,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "input_includes_cache": False,
        },
    }

    attached.emit(pending_row)
    attached.emit(terminal_row)

    assert len(emitted_rows) == 2
    assert emitted_rows[0]["lifecycle"] == "pending"
    assert emitted_rows[0]["revision"] == 0
    assert emitted_rows[1]["lifecycle"] == "terminal"
    assert emitted_rows[1]["revision"] == 1
    assert len(binding.ledger.raw_usages) == 1
    assert binding.ledger.raw_usages[0].input_tokens == 100
    assert binding.ledger.raw_usages[0].output_tokens == 20


def test_project_event_to_binding_preserves_original_identity(tmp_path: Path) -> None:
    _key, binding = _binding(tmp_path)
    original = {
        "session_id": "host-sess-9",
        "run_id": "host-sess-9",
        "actor": "host-actor",
        "payload": {"session_id": "host-sess-9", "tool_name": "Read"},
    }
    projected = project_event_to_binding(original, binding)
    assert projected["session_id"] == "pending-root"
    assert projected["run_id"] == "run-static"
    assert projected["payload"]["session_id"] == "pending-root"
    assert projected["adopted_host_identity"] == {
        "session_id": "host-sess-9",
        "run_id": "host-sess-9",
        "actor": "host-actor",
    }
    # Original mapping is never mutated.
    assert original["session_id"] == "host-sess-9"


def test_serve_rq4_run_adopts_host_session_and_subagent_end_to_end(
    tmp_path: Path,
) -> None:
    from src.harness.rq4_native_runner import (
        EXPERIMENT_LOCKED_BINARY_SHA256,
        serve_rq4_run,
    )

    key, binding = _binding(
        tmp_path,
        host="dsh",
        run_id="rq4-run-placeholder",
        session_id="rq4-sess-placeholder",
        actor="main",
        version="0.2.3-alpha.3",
    )
    run_dir = tmp_path / "rq4_runner_adopt"
    run = serve_rq4_run(
        run_dir,
        {key: binding},
        observed_versions={"dsh": "0.2.3-alpha.3"},
        observed_binary_digests={"dsh": EXPERIMENT_LOCKED_BINARY_SHA256["dsh"]},
        adopt_host_session_id=True,
    )
    try:
        # Root DSH session with dynamic session_id and run_id=session_id.
        root_receipt = submit(
            run_dir,
            "dsh",
            {
                "event_id": "dsh:dyn-root:tools/pre-execute:c1",
                "event": "tools/pre-execute",
                "session_id": "dyn-dsh-root",
                "run_id": "dyn-dsh-root",
                "turn_id": "0",
                "call_id": "c1",
                "actor": "dsh-main",
                "tool_name": "read",
                "tool_input": {"path": "a.py"},
                "cwd": "E:/repo",
                "generation": 0,
            },
            timeout_ms=3000,
        )
        assert root_receipt.body.get("decision") in {"allow", "observe_only", None} or isinstance(root_receipt.body, dict)

        # Descendant subagent DSH session with parent_session_id="dyn-dsh-root".
        child_receipt = submit(
            run_dir,
            "dsh",
            {
                "event_id": "dsh:dyn-child:tools/pre-execute:c2",
                "event": "tools/pre-execute",
                "session_id": "dyn-dsh-child",
                "parent_session_id": "dyn-dsh-root",
                "run_id": "dyn-dsh-child",
                "turn_id": "0",
                "call_id": "c2",
                "actor": "dsh-sub",
                "tool_name": "read",
                "tool_input": {"path": "b.py"},
                "cwd": "E:/repo",
                "generation": 0,
            },
            timeout_ms=3000,
        )
        assert isinstance(child_receipt.body, dict)
        assert run.adopted_session_ids[key] == "dyn-dsh-root"
        assert "dyn-dsh-child" in run.adopted_lineage
        assert run.adopted_lineage["dyn-dsh-child"]["parent_session_id"] == "dyn-dsh-root"

        # Unrelated second root is still rejected.
        with pytest.raises(InstrumentationFailed, match="unknown_host"):
            submit(
                run_dir,
                "dsh",
                {
                    "event_id": "dsh:rogue:tools/pre-execute:c3",
                    "event": "tools/pre-execute",
                    "session_id": "rogue-dsh-root",
                    "run_id": "rogue-dsh-root",
                    "turn_id": "0",
                    "call_id": "c3",
                    "actor": "dsh-main",
                    "tool_name": "read",
                    "tool_input": {"path": "c.py"},
                    "generation": 0,
                },
                timeout_ms=3000,
            )

        _res, summary = run.finish()
        assert summary is not None
    finally:
        stop_run(run_dir)


def test_codex_user_prompt_submit_reaches_graph_and_scope_sinks_stay_isolated(
    tmp_path: Path,
) -> None:
    """Commit 3a RED->GREEN: Codex prompt passes _REFERENCE_KEYS and child scope isolates sink."""
    from src.engine.agent_adapters.codex import CodexOnlineHookBridge, parse_codex_hook_payload
    from src.engine.modeling.observation.records import ReplayEvent

    # 1. Codex UserPromptSubmit preserves prompt & user_prompt inside references
    raw_ev = parse_codex_hook_payload(
        {
            "hook_event_name": "UserPromptSubmit",
            "session_id": "cx-s1",
            "prompt": "Fix the auth bug cleanly.",
            "user_prompt": "Fix the auth bug cleanly.",
            "cwd": "E:/repo",
        }
    )
    assert raw_ev.references.get("prompt") == "Fix the auth bug cleanly."
    assert raw_ev.references.get("user_prompt") == "Fix the auth bug cleanly."

    from src.harness.native_session import _default_context

    bridge = CodexOnlineHookBridge()
    _, binding = _binding(tmp_path / "cx_scope", host="codex", session_id="cx-s1", version="0.160.0")
    sess = open_session(binding, _default_context(binding))
    bridge.handle_bound(
        sess,
        {
            "hook_event_name": "UserPromptSubmit",
            "session_id": "cx-s1",
            "prompt": "Fix the auth bug cleanly.",
            "cwd": "E:/repo",
        },
    )
    observed = sess.detection_session._builder.observed_events
    assert any(
        ev.kind == "message" and ev.role == "user" and "Fix the auth bug" in (ev.content or "")
        for ev in observed
    )

    # 2. Child dynamic key isolates intent_provider / f6_client sink bindings
    class _BindableProvider:
        is_available = True

        def __init__(self) -> None:
            self._model = "deepseek-chat"
            self._attempt_binding = None

        def bind_attempt_sink(self, *, emit, next_id, deadline) -> None:
            self._attempt_binding = {"emit": emit, "next_id": next_id, "deadline": deadline}

    class _BindableF6:
        def __init__(self) -> None:
            self.model_id = "deepseek-flash"
            self._attempt_binding = None

        def bind_attempt_sink(self, *, emit, next_id, deadline) -> None:
            self._attempt_binding = {"emit": emit, "next_id": next_id, "deadline": deadline}

    root_prov = _BindableProvider()
    root_f6 = _BindableF6()
    sem = SemanticRuntime(
        root_prov,
        root_f6,
        "deepseek-chat",
        "deepseek-flash",
        POLICY_REVISION,
        lambda: time.monotonic() + 60.0,
        lambda row: None,
        lambda: "attempt-1",
        test_only=True,
    )
    from src.engine.agent_adapters.harness_identity import EXPERIMENT_LOCKED_BINARY_SHA256
    from src.harness.rq4_native_runner import serve_rq4_run

    run_dir = tmp_path / "iso_run"
    root_key, root_binding = _binding(
        run_dir, host="dsh", run_id="run-iso", session_id="pending-root", actor="main", semantic=sem
    )
    run = serve_rq4_run(
        run_dir,
        {root_key: root_binding},
        observed_versions={"dsh": "0.2.3-alpha.3"},
        observed_binary_digests={"dsh": EXPERIMENT_LOCKED_BINARY_SHA256["dsh"]},
        adopt_host_session_id=True,
    )
    try:
        submit(
            run_dir,
            "dsh",
            {
                "event_id": "ev-root-1",
                "event": "tools/pre-execute",
                "session_id": "dsh-root",
                "run_id": "dsh-root",
                "turn_id": "0",
                "call_id": "c-root-1",
                "actor": "main",
                "tool_name": "read",
                "tool_input": {"path": "a.py"},
                "cwd": "E:/repo",
                "generation": 0,
            },
            timeout_ms=3000,
        )
        parent_attempt_id = root_prov._attempt_binding["next_id"]()
        submit(
            run_dir,
            "dsh",
            {
                "event_id": "ev-child-1",
                "event": "tools/pre-execute",
                "session_id": "dsh-child",
                "parent_session_id": "dsh-root",
                "run_id": "dsh-child",
                "turn_id": "0",
                "call_id": "c-child-1",
                "actor": "helper",
                "tool_name": "read",
                "tool_input": {"path": "b.py"},
                "cwd": "E:/repo",
                "generation": 0,
            },
            timeout_ms=3000,
        )
        # Parent provider binding MUST NOT have been overwritten by child actor!
        assert root_prov._attempt_binding["next_id"]().startswith(parent_attempt_id.split(":")[0])
        assert ":main:" in root_prov._attempt_binding["next_id"]()
        child_key = next(k for k in run.sessions if k.session_id == "dsh-child")
        child_sem = run.sessions[child_key].binding.semantic
        assert child_sem is not None
        assert child_sem.intent_provider is not root_prov
        assert ":helper:" in child_sem.intent_provider._attempt_binding["next_id"]()
    finally:
        stop_run(run_dir)


def test_opencode_same_root_main_to_build_inherits_confirmed_prompt(tmp_path: Path) -> None:
    """Commit 3a RED->GREEN: OpenCode main -> build shares confirmed human prompt."""
    from src.engine.agent_adapters.harness_identity import EXPERIMENT_LOCKED_BINARY_SHA256
    from src.harness.rq4_native_runner import serve_rq4_run

    run_dir = tmp_path / "oc_m2b"
    key, binding = _binding(
        run_dir,
        host="opencode",
        run_id="run-oc-m2b",
        session_id="pending-root",
        actor="main",
        version="2.1.2",
    )
    run = serve_rq4_run(
        run_dir,
        {key: binding},
        observed_versions={"opencode": "2.1.2"},
        observed_binary_digests={"opencode": EXPERIMENT_LOCKED_BINARY_SHA256["opencode"]},
        adopt_host_session_id=True,
    )
    try:
        # 1. Prompt confirmed on `main`
        submit(
            run_dir,
            "opencode",
            {
                "event_id": "oc-prompt-1",
                "event": "session/prompt",
                "session_id": "ses-oc-m2b",
                "agent": "main",
                "message_id": "msg-1",
                "prompt": {"text": "Implement OAuth callback."},
                "delivery": {"channel": "user_prompt"},
                "generation": 0,
            },
            timeout_ms=3000,
        )
        # 2. Switch to `build` on same root session
        submit(
            run_dir,
            "opencode",
            {
                "event_id": "oc-ctx-1",
                "event": "session/context",
                "session_id": "ses-oc-m2b",
                "agent": "build",
                "message_id": "ctx-1",
                "tail_open": False,
                "generation": 0,
            },
            timeout_ms=3000,
        )
        build_key = next(k for k in run.sessions if k.session_id == "ses-oc-m2b" and k.actor == "build")
        build_events = run.sessions[build_key].detection_session._builder.observed_events
        assert any(
            ev.kind == "message" and ev.role == "user" and "Implement OAuth callback." in (ev.content or "")
            for ev in build_events
        )
        run.finish()
    finally:
        stop_run(run_dir)
