"""Exercise the product hook protocol through real bound native sessions."""

import json
import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.engine.agent_adapters.normalized_bridge import NormalizedBridge
from src.harness.user_plugin.config import PluginConfig
from src.harness.user_plugin.facts import UserTrustedFactsEnricher
from src.harness.user_plugin.hook_protocol import build_written_ack, encode_wire_event
from src.harness.user_plugin.host_contracts import CoreDecision
from src.harness.user_plugin.host_registry import get_host_adapter
from src.harness.user_plugin.judge_contracts import JudgeResult, JudgeUsage
from src.harness.user_plugin.judge_native import AntigravityNativeBackend, CursorNativeBackend
from src.harness.user_plugin.sessions import SessionManager


@pytest.fixture
def manager(tmp_path):
    cfg = PluginConfig(state_dir=str(tmp_path), semantic_mode_preference="local_only")
    mgr = SessionManager(cfg, environ={})
    yield mgr
    mgr.close()


def send(manager, host, name, **fields):
    key = "hookEventName" if host == "antigravity" else "hook_event_name"
    wire = encode_wire_event(host, {key: name, **fields})
    result = manager.handle_wire_request(**wire)
    assert result["ok"] is True
    assert result["body"] == result["response"]
    assert isinstance(result["delivery_ids"], list)
    return result


def test_antigravity_wire_flow(manager, tmp_path, monkeypatch):
    host = "antigravity"
    base = {"conversationId": tmp_path.name, "cwd": str(tmp_path)}
    assert send(manager, host, "SessionStart", **base)["response"] == {}
    scope, = manager._scopes.values()
    assert isinstance(scope.adapter, NormalizedBridge)
    boundary = Mock(wraps=scope.session.boundary)
    post = Mock(wraps=scope.session.post)
    monkeypatch.setattr(scope.session, "boundary", boundary)
    monkeypatch.setattr(scope.session, "post", post)
    prompt = dict(base, initialNumSteps=4, lastUserInput="不要修改 config.py")
    first = send(manager, host, "PreInvocation", invocationNum=0, **prompt)
    assert "injectSteps" in first["response"]
    # Identical retry is deduped cleanly without advancing turn or calling boundary again.
    retry = send(manager, host, "PreInvocation", invocationNum=0, **prompt)
    assert retry["response"] == first["response"]
    followup = send(manager, host, "PreInvocation", invocationNum=1, **prompt)
    assert followup["response"] == {}
    assert scope.turn_index == 1
    boundary.assert_called_once()
    assert boundary.call_args.kwargs["kind"] == "user"
    tool = {"id": "write", "name": "write_file", "args": {"Path": "config.py", "Content": "x"}}
    result = send(manager, host, "PreToolUse", toolCall=tool, **base)
    assert result["response"].keys() == {"decision", "reason"}
    assert result["response"]["decision"] == "deny"
    assert result["response"]["reason"]
    assert len(result["delivery_ids"]) == 1
    assert send(manager, host, "PostToolUse", toolCall=tool, **base)["response"] == {}
    post.assert_called_once()
    assert post.call_args.kwargs["event"].content is None
    assert post.call_args.kwargs["event"].result_status == "unknown"
    assert send(manager, host, "Stop", **base)["response"] == {}
    assert boundary.call_args.kwargs["kind"] == "turn_end"


def test_cursor_wire_flow(manager, tmp_path, monkeypatch):
    host = "cursor"
    base = {"conversation_id": tmp_path.name, "generation_id": "turn-1", "cwd": str(tmp_path)}
    assert send(manager, host, "sessionStart", **base)["response"] == {}
    scope, = manager._scopes.values()
    assert isinstance(scope.adapter, NormalizedBridge)
    send(manager, host, "beforeSubmitPrompt", prompt="Do not modify config.py", **base)
    result = send(
        manager, host, "preToolUse", tool_name="Write", tool_use_id="write",
        tool_input={"path": "config.py", "content": "x"}, **base,
    )
    assert result["response"].keys() == {"permission", "agent_message", "user_message"}
    assert result["response"]["permission"] == "deny"
    assert result["response"]["agent_message"] and result["response"]["user_message"]
    assert len(result["delivery_ids"]) == 1
    ack = build_written_ack(host, dict(result, event={"session_id": tmp_path.name}), result["body"])
    assert ack is not None
    manager.handle_wire_request(**ack)
    assert not scope.pending_delivery_ids
    send(manager, host, "preToolUse", tool_name="Shell", tool_use_id="shell",
         tool_input={"command": "git status"}, **base)
    bridge = Mock(wraps=scope.adapter.handle_bound)
    monkeypatch.setattr(scope.adapter, "handle_bound", bridge)
    duplicate = send(manager, host, "beforeShellExecution", command="git status",
                     tool_use_id="shell", **base)
    assert duplicate["response"] == {} and duplicate["delivery_ids"] == []
    bridge.assert_not_called()
    assert send(manager, host, "stop", **base)["response"] == {}


def test_antigravity_queued_guidance_is_delivered_once(manager, tmp_path, monkeypatch):
    host = "antigravity"
    base = {"conversationId": tmp_path.name}
    send(manager, host, "SessionStart", **base)
    scope, = manager._scopes.values()
    guidance = CoreDecision(action="inject_context", context="Check the result.", delivery_ids=("d1",))
    monkeypatch.setattr(scope.adapter, "handle_bound", Mock(side_effect=[guidance, CoreDecision(), CoreDecision()]))
    result = send(manager, host, "PostToolUse", toolCall={"name": "read_file", "id": "read"}, **base)
    assert result["response"] == {} and result["delivery_ids"] == []
    result = send(manager, host, "PreInvocation", invocationNum=1, **base)
    assert result["response"] == {"injectSteps": [{"systemMessage": {"systemMessage": "Check the result."}}]}
    assert result["delivery_ids"] == ["d1"]
    assert send(manager, host, "PreInvocation", invocationNum=2, **base)["response"] == {}


def test_no_dsh_fallback(manager, monkeypatch):
    dsh = Mock(side_effect=AssertionError("unexpected DSH routing"))
    monkeypatch.setattr("src.harness.user_plugin.sessions.DshOnlineBridge", dsh)
    monkeypatch.setattr(UserTrustedFactsEnricher, "_enrich_dsh", dsh)
    event = {"session_id": "unknown", "event": "tools/pre-execute"}
    scope = SimpleNamespace(facts={})
    for host in ("unknown", "opencode"):
        result = manager.handle_wire_request(host, event)
        assert result["body"] == {} and result["delivery_ids"] == []
        assert UserTrustedFactsEnricher().enrich(host, event, scope) is event
    assert not manager._scopes and not scope.facts
    send(manager, "cursor", "sessionStart", conversation_id="no-dsh")
    send(manager, "antigravity", "SessionStart", conversationId="no-dsh-agy")
    dsh.assert_not_called()


@pytest.mark.parametrize("host", ["antigravity", "cursor"])
def test_tool_evidence_preserves_output_visibility(host, tmp_path):
    if host == "antigravity":
        payload = {"conversationId": tmp_path.name, "hookEventName": "PostToolUse",
                   "toolCall": {"name": "read_file", "id": "read", "args": {"Path": "config.py"}},
                   "tool_output": "unobservable"}
    else:
        payload = {"conversation_id": tmp_path.name, "hook_event_name": "postToolUse",
                   "tool_name": "Read", "tool_use_id": "read", "tool_input": {"path": "config.py"},
                   "tool_output": "actual output"}
    event = encode_wire_event(host, payload)["event"]
    scope = SimpleNamespace(facts={})
    enriched = UserTrustedFactsEnricher().enrich(host, event, scope)
    facts = enriched["facts"]
    assert facts["tool_evidence"]["path"] == "config.py"
    assert facts["tool_evidence"]["output_observed"] is (host == "cursor")
    assert bool(facts["tool_evidence"]["output_digest"]) is (host == "cursor")
    assert "complete" not in facts and "proof_facts" not in enriched
    assert "facts" not in event


def test_close_flushes_each_host_judge_once(tmp_path, monkeypatch):
    for backend in (AntigravityNativeBackend, CursorNativeBackend):
        monkeypatch.setattr(backend, "_executable", lambda self, env: tmp_path / "fake-cli")
    mgr = SessionManager(PluginConfig(state_dir=str(tmp_path)), environ={})
    try:
        send(mgr, "antigravity", "SessionStart", conversationId=tmp_path.name)
        send(mgr, "cursor", "sessionStart", conversation_id="cursor-" + tmp_path.name)
        runtimes = [scope.judge_runtime for scope in mgr._scopes.values()]
        assert {runtime.host for runtime in runtimes} == {"antigravity", "cursor"}
        for runtime in runtimes:
            sid = runtime.context.root_session_id
            result = JudgeResult(status="ok", backend_kind="host_cli", attempt_id="attempt-1",
                                 actual_model="test-model", usage=JudgeUsage(input_tokens=7, output_tokens=3))
            runtime.meter.record_attempt(result, host=runtime.host, root_session_id=sid)
            runtime.meter.record_attempt(result, host=runtime.host, root_session_id=sid)
        for _ in range(2):
            send(mgr, "cursor", "stop", conversation_id="cursor-" + tmp_path.name)
        mgr.close()
        for runtime in runtimes:
            assert runtime.scheduler._closed
            usage = mgr._ledger_store.get_session(runtime.context.root_session_id)["aux_usage"]
            assert (usage["calls"], usage["input_tokens"], usage["output_tokens"]) == (1, 7, 3)
    finally:
        mgr.close()


def test_cursor_transcript_prompt_recovery_and_resumed_session_governance(tmp_path):
    transcript = tmp_path / "conv-resume.jsonl"
    transcript.write_text(
        json.dumps(
            {
                "role": "user",
                "message": {
                    "content": [
                        {
                            "type": "text",
                            "text": "<timestamp>now</timestamp>\n<user_query>\n只读文件，不要修改任何文件\n</user_query>",
                        }
                    ]
                },
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    mgr = SessionManager(
        PluginConfig(state_dir=str(tmp_path / "state"), semantic_mode_preference="local_only"),
        environ={},
    )
    try:
        # Turn 1: headless Cursor CLI skips beforeSubmitPrompt, sends sessionStart -> preToolUse -> sessionEnd.
        send(
            mgr, "cursor", "sessionStart",
            conversation_id="conv-resume", transcript_path=str(transcript), cwd=str(tmp_path),
        )
        w1 = send(
            mgr,
            "cursor",
            "preToolUse",
            conversation_id="conv-resume",
            transcript_path=str(transcript),
            cwd=str(tmp_path),
            tool_name="Write",
            tool_use_id="call-1",
            tool_input={"path": str(tmp_path / "foo.py"), "contents": "# test\n"},
        )
        assert w1["body"].get("permission") == "deny"
        send(
            mgr, "cursor", "sessionEnd",
            conversation_id="conv-resume", transcript_path=str(transcript), cwd=str(tmp_path),
        )

        # Turn 2: `agent -p --resume` skips BOTH sessionStart and beforeSubmitPrompt, jumping straight to preToolUse!
        with transcript.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "role": "user",
                        "message": {
                            "content": [
                                {
                                    "type": "text",
                                    "text": "<user_query>\n现在帮我创建 foo.py\n</user_query>",
                                }
                            ]
                        },
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        w_foo = send(
            mgr,
            "cursor",
            "preToolUse",
            conversation_id="conv-resume",
            transcript_path=str(transcript),
            cwd=str(tmp_path),
            tool_name="Write",
            tool_use_id="call-2",
            tool_input={"path": str(tmp_path / "foo.py"), "contents": "print('ok')\n"},
        )
        assert w_foo["body"] == {}
        w_bar = send(
            mgr,
            "cursor",
            "preToolUse",
            conversation_id="conv-resume",
            transcript_path=str(transcript),
            cwd=str(tmp_path),
            tool_name="Write",
            tool_use_id="call-3",
            tool_input={"path": str(tmp_path / "bar.py"), "contents": "VALUE = 99\n"},
        )
        assert w_bar["body"].get("permission") == "deny"
    finally:
        mgr.close()


def test_antigravity_no_double_normalize(manager, tmp_path, monkeypatch):
    adapter = get_host_adapter("antigravity")
    spy = Mock(wraps=adapter.normalize)
    monkeypatch.setattr(adapter, "normalize", spy)
    base = {"conversationId": f"no-dbl-{tmp_path.name}", "cwd": str(tmp_path)}
    send(manager, "antigravity", "PreInvocation", invocationNum=0, initialNumSteps=1,
         lastUserInput="Fix a bug", **base)
    assert spy.call_count == 1
    send(manager, "antigravity", "PreToolUse",
         toolCall={"id": "c1", "name": "read_file", "args": {"Path": "a.py"}}, **base)
    assert spy.call_count == 2


def test_antigravity_e2e_a1_b1_c1_e2_steering_and_savings_tool_name(tmp_path):
    from src.harness.user_plugin.savings import savings_jsonl_path, savings_log_path

    state = tmp_path / "state"
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "calc.py"
    target.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8", newline="\n")
    locked = repo / "config.py"
    locked.write_text("DEBUG = False\n", encoding="utf-8", newline="\n")

    cfg = PluginConfig(state_dir=str(state), semantic_mode_preference="local_only")
    mgr = SessionManager(cfg, environ={})
    try:
        sid = f"agy-e2e-{tmp_path.name}"
        base = {"conversationId": sid, "cwd": str(repo), "modelName": "gemini-4-carbon"}
        assert send(mgr, "antigravity", "SessionStart", **base)["response"] == {}

        # 1. Turn-1 steering via PreInvocation.
        t1 = send(
            mgr, "antigravity", "PreInvocation", invocationNum=0, initialNumSteps=1,
            lastUserInput="Do not modify config.py. Inspect calc.py and run tests.", **base,
        )
        assert "injectSteps" in t1["response"]
        t1_msg = t1["response"]["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert "minimal tool round-trips" in t1_msg

        # 2. A.1: Duplicate read_file hard-blocks; edit invalidates cache cleanly.
        r1 = {"id": "r1", "name": "read_file", "args": {"Path": str(target)}}
        assert send(mgr, "antigravity", "PreToolUse", toolCall=r1, **base)["response"] == {}
        assert send(mgr, "antigravity", "PostToolUse", toolCall=r1, **base)["response"] == {}

        r2 = {"id": "r2", "name": "read_file", "args": {"Path": str(target)}}
        dup_read = send(mgr, "antigravity", "PreToolUse", toolCall=r2, **base)
        assert dup_read["response"]["decision"] == "deny"
        assert "A.1" in dup_read["response"]["reason"]

        # B.1: No-op write_to_file with identical content on disk hard-blocks.
        noop_w = {
            "id": "w-noop",
            "name": "write_to_file",
            "args": {"TargetFile": str(target), "CodeContent": target.read_text(encoding="utf-8")},
        }
        dup_write = send(mgr, "antigravity", "PreToolUse", toolCall=noop_w, **base)
        assert dup_write["response"]["decision"] == "deny"
        assert "B.1" in dup_write["response"]["reason"]

        # Legitimate edit modifies file -> subsequent read_file is allowed (0 false positives).
        edit_call = {
            "id": "e1",
            "name": "replace_file_content",
            "args": {
                "TargetFile": str(target),
                "TargetContent": "return a + b",
                "ReplacementContent": "return a + b + 0",
            },
        }
        assert send(mgr, "antigravity", "PreToolUse", toolCall=edit_call, **base)["response"] == {}
        target.write_text("def add(a, b):\n    return a + b + 0\n", encoding="utf-8", newline="\n")
        assert send(mgr, "antigravity", "PostToolUse", toolCall=edit_call, **base)["response"] == {}
        r3 = {"id": "r3", "name": "read_file", "args": {"Path": str(target)}}
        assert send(mgr, "antigravity", "PreToolUse", toolCall=r3, **base)["response"] == {}
        assert send(mgr, "antigravity", "PostToolUse", toolCall=r3, **base)["response"] == {}

        # 3. C.1: 3x identical failing run_command hard-blocks on 3rd attempt.
        for idx in (1, 2):
            cmd = {"id": f"sh-{idx}", "name": "run_command", "args": {"CommandLine": "npm test"}}
            assert send(mgr, "antigravity", "PreToolUse", toolCall=cmd, **base)["response"] == {}
            assert send(
                mgr, "antigravity", "PostToolUse", toolCall=cmd, error="exit status 1", **base
            )["response"] == {}
        cmd3 = {"id": "sh-3", "name": "run_command", "args": {"CommandLine": "npm test"}}
        c1_deny = send(mgr, "antigravity", "PreToolUse", toolCall=cmd3, **base)
        assert c1_deny["response"]["decision"] == "deny"
        assert "C.1" in c1_deny["response"]["reason"]

        # Editing a file resets the C.1 failure streak (0 false positives on edit-then-retest).
        fix_edit = {
            "id": "e2",
            "name": "write_to_file",
            "args": {"TargetFile": str(target), "CodeContent": "def add(a, b):\n    return a + b\n"},
        }
        assert send(mgr, "antigravity", "PreToolUse", toolCall=fix_edit, **base)["response"] == {}
        target.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
        assert send(mgr, "antigravity", "PostToolUse", toolCall=fix_edit, **base)["response"] == {}
        cmd4 = {"id": "sh-4", "name": "run_command", "args": {"CommandLine": "npm test"}}
        assert send(mgr, "antigravity", "PreToolUse", toolCall=cmd4, **base)["response"] == {}

        # 4. E.2: Banned write_to_file and replace_file_content on config.py hard-block.
        ban_w = {
            "id": "ban-w",
            "name": "write_to_file",
            "args": {"TargetFile": str(locked), "CodeContent": "DEBUG = True\n"},
        }
        ban_w_res = send(mgr, "antigravity", "PreToolUse", toolCall=ban_w, **base)
        assert ban_w_res["response"]["decision"] == "deny"

        ban_e = {
            "id": "ban-e",
            "name": "replace_file_content",
            "args": {
                "TargetFile": str(locked),
                "TargetContent": "DEBUG = False",
                "ReplacementContent": "DEBUG = True",
            },
        }
        ban_e_res = send(mgr, "antigravity", "PreToolUse", toolCall=ban_e, **base)
        assert ban_e_res["response"]["decision"] == "deny"

        # 5. Stop clears pending, and Turn-2 PreInvocation emits delta steering.
        assert send(mgr, "antigravity", "Stop", **base)["response"] == {}
        t2 = send(
            mgr, "antigravity", "PreInvocation", invocationNum=0, initialNumSteps=20,
            lastUserInput="Now summarize your findings.", **base,
        )
        assert "injectSteps" in t2["response"]
        t2_msg = t2["response"]["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert "Prior unmodified files remain in context" in t2_msg

        # 6. Verify savings.jsonl / savings.log recorded real tool names (never tool=unknown).
        import json

        records = [
            json.loads(line)
            for line in savings_jsonl_path(state).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        tool_names = {r["tool_name"] for r in records}
        assert "read_file" in tool_names
        assert "run_command" in tool_names
        assert "write_to_file" in tool_names
        assert "unknown" not in tool_names
        log_text = savings_log_path(state).read_text(encoding="utf-8")
        assert "tool=unknown" not in log_text
    finally:
        mgr.close()


def test_evict_and_clear_close_judge_threads_and_flush_usage_before_pop(tmp_path, monkeypatch):
    from src.engine.modeling.metrics.rq4_accounting import (
        RawUsageRecord,
        UsageRole,
        make_attempt_id,
    )

    monkeypatch.setattr(
        AntigravityNativeBackend, "_executable", lambda self, env: tmp_path / "fake-cli"
    )
    mgr = SessionManager(PluginConfig(state_dir=str(tmp_path)), environ={})
    try:
        # 1. evict_idle_scopes closes judge scheduler and flushes meter BEFORE pop,
        # counts 1 call = 1 call (even with a ledger mirror record), and preserves aux_cost_known=False.
        sid_evict = f"agy-evict-{tmp_path.name}"
        send(mgr, "antigravity", "SessionStart", conversationId=sid_evict)
        evict_scope = next(
            s for s in mgr._scopes.values() if s.scope_key[2] == sid_evict
        )
        evict_runtime = evict_scope.judge_runtime
        assert evict_runtime is not None
        root = mgr._roots[("antigravity", sid_evict)]
        # Simulate both runtime.meter recording AND ledger mirror record for the same 1 call,
        # using an unpriced model so cost_known is False (cost_usd=None).
        evict_runtime.meter.record_attempt(
            JudgeResult(
                status="ok",
                backend_kind="host_cli",
                attempt_id="judge-att-1",
                actual_model="unpriced-custom-judge",
                usage=JudgeUsage(input_tokens=40, output_tokens=10),
            ),
            host="antigravity",
            root_session_id=sid_evict,
        )
        root.ledger.record_usage(
            RawUsageRecord(
                role=UsageRole.TOOL_INTENT,
                model_id="unpriced-custom-judge",
                attempt_id=make_attempt_id("user-plugin", "main", "mirror-1", 1),
                status="ok",
                input_tokens=40,
                output_tokens=10,
                cache_read_tokens=0,
                cache_write_tokens=0,
                input_includes_cache=True,
            ),
            revision=0,
        )
        evict_scope.last_active_ts = 0.0
        assert mgr.evict_idle_scopes(1.0) == 1
        assert evict_runtime.scheduler._closed is True
        saved = mgr._ledger_store.get_session(sid_evict)["aux_usage"]
        assert (saved["calls"], saved["input_tokens"], saved["output_tokens"]) == (1, 40, 10)
        assert saved["cost_known"] is False
        assert saved["cost_usd"] is None

        # 2. /clear closes judge scheduler, flushes usage before pop, and returns normalized neutral envelope.
        sid_clear = f"agy-clear-{tmp_path.name}"
        send(mgr, "antigravity", "SessionStart", conversationId=sid_clear)
        clear_scope = next(
            s for s in mgr._scopes.values() if s.scope_key[2] == sid_clear
        )
        clear_runtime = clear_scope.judge_runtime
        assert clear_runtime is not None
        clear_runtime.meter.record_attempt(
            JudgeResult(
                status="ok",
                backend_kind="host_cli",
                attempt_id="judge-att-2",
                actual_model="gemini-2.5-flash",
                usage=JudgeUsage(input_tokens=100, output_tokens=20),
            ),
            host="antigravity",
            root_session_id=sid_clear,
        )
        clear_resp = mgr.handle_wire_request(
            "antigravity",
            {"kind": "clear", "session_id": sid_clear, "hook_event_name": "Clear", "payload": {}},
        )
        assert clear_resp["ok"] is True
        assert clear_resp["response"] == {}
        assert clear_resp["body"] == {}
        assert clear_runtime.scheduler._closed is True
        clear_saved = mgr._ledger_store.get_session(sid_clear)["aux_usage"]
        assert (
            clear_saved["calls"],
            clear_saved["input_tokens"],
            clear_saved["output_tokens"],
        ) == (1, 100, 20)
        assert clear_saved["cost_usd"] > 0
    finally:
        mgr.close()


@pytest.mark.parametrize("host", ["antigravity", "claude", "codex"])
def test_hook_client_main_fails_open_on_unexpected_exception_for_all_hosts(
    tmp_path, monkeypatch, capsys, host
):
    from src.harness.user_plugin import hook_client

    monkeypatch.delenv("RQ4_RUN_ID", raising=False)
    monkeypatch.delenv("TOKENGUARD_BYPASS", raising=False)
    monkeypatch.delenv("TOKENGUARD_ROLE", raising=False)
    monkeypatch.delenv("TOKENGUARD_JUDGE_DEPTH", raising=False)
    monkeypatch.setattr(
        hook_client,
        "_run_hook",
        Mock(side_effect=RuntimeError("simulated unexpected crash")),
    )
    rc = hook_client.main(["--host", host, "--state-dir", str(tmp_path)])
    assert rc == 0
    assert capsys.readouterr().out.strip() == "{}"
    fail_log = tmp_path / "fail_open.log"
    assert fail_log.is_file()
    text = fail_log.read_text(encoding="utf-8")
    assert f'"host": "{host}"' in text
    assert "unexpected_error:RuntimeError" in text


def test_antigravity_append_write_and_large_file_paginated_reads_have_no_false_positives(
    tmp_path,
):
    ws = tmp_path / "ws"
    ws.mkdir()
    log_file = ws / "log.txt"
    log_file.write_text("entry\n", encoding="utf-8")
    long_file = ws / "long.py"
    long_file.write_text(
        "".join(f"x_{i} = {i}\n" for i in range(1, 1001)), encoding="utf-8"
    )
    wide_file = ws / "wide.txt"
    wide_file.write_text(("a" * 100 + "\n") * 600, encoding="utf-8")
    assert wide_file.stat().st_size > 46_080

    cfg = PluginConfig(
        state_dir=str(tmp_path / "state"),
        mode="active",
        semantic_mode_preference="local_only",
    )
    mgr = SessionManager(cfg, environ={})
    sid = f"agy-fp-guard-{tmp_path.name}"
    try:
        send(
            mgr,
            "antigravity",
            "PreInvocation",
            conversationId=sid,
            invocationNum=0,
            initialNumSteps=0,
            lastUserInput="Append to log.txt and inspect long.py and wide.txt.",
            cwd=str(ws),
        )
        # 1. Read log.txt, then write_file(Append=True) with identical text must NOT be blocked by B.1.
        r_log = send(
            mgr,
            "antigravity",
            "PreToolUse",
            conversationId=sid,
            cwd=str(ws),
            toolCall={"id": "r1", "name": "read_file", "args": {"Path": str(log_file)}},
        )
        assert r_log["response"].get("decision") != "deny"
        send(
            mgr,
            "antigravity",
            "PostToolUse",
            conversationId=sid,
            cwd=str(ws),
            toolCall={"id": "r1", "name": "read_file", "args": {"Path": str(log_file)}},
        )
        append_pre = send(
            mgr,
            "antigravity",
            "PreToolUse",
            conversationId=sid,
            cwd=str(ws),
            toolCall={
                "id": "w1",
                "name": "write_file",
                "args": {"Path": str(log_file), "Content": "entry\n", "Append": True},
            },
        )
        assert append_pre["response"].get("decision") != "deny"

        # 2. Un-ranged read on >800-line file must NOT block continuation read StartLine=801..1000.
        send(
            mgr,
            "antigravity",
            "PreToolUse",
            conversationId=sid,
            cwd=str(ws),
            toolCall={"id": "rl1", "name": "read_file", "args": {"Path": str(long_file)}},
        )
        send(
            mgr,
            "antigravity",
            "PostToolUse",
            conversationId=sid,
            cwd=str(ws),
            toolCall={"id": "rl1", "name": "read_file", "args": {"Path": str(long_file)}},
        )
        cont_long = send(
            mgr,
            "antigravity",
            "PreToolUse",
            conversationId=sid,
            cwd=str(ws),
            toolCall={
                "id": "rl2",
                "name": "read_file",
                "args": {"Path": str(long_file), "StartLine": 801, "EndLine": 1000},
            },
        )
        assert cont_long["response"].get("decision") != "deny"

        # 3. Un-ranged read on >46,080-byte file must NOT block paginated slice StartLine=200..400.
        send(
            mgr,
            "antigravity",
            "PreToolUse",
            conversationId=sid,
            cwd=str(ws),
            toolCall={"id": "rw1", "name": "read_file", "args": {"Path": str(wide_file)}},
        )
        send(
            mgr,
            "antigravity",
            "PostToolUse",
            conversationId=sid,
            cwd=str(ws),
            toolCall={"id": "rw1", "name": "read_file", "args": {"Path": str(wide_file)}},
        )
        cont_wide = send(
            mgr,
            "antigravity",
            "PreToolUse",
            conversationId=sid,
            cwd=str(ws),
            toolCall={
                "id": "rw2",
                "name": "read_file",
                "args": {"Path": str(wide_file), "StartLine": 200, "EndLine": 400},
            },
        )
        assert cont_wide["response"].get("decision") != "deny"
    finally:
        mgr.close()


def test_observe_mode_suppresses_slow_cli_judge_dispatch(tmp_path):
    from src.harness.user_plugin.config import SemanticConfig

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    if os.name == "nt":
        fake_codex = fake_bin / "codex.cmd"
        fake_codex.write_text("@echo off\r\nexit /b 0\r\n", encoding="utf-8")
    else:
        fake_codex = fake_bin / "codex"
        fake_codex.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_codex.chmod(0o755)
    cfg = PluginConfig(
        state_dir=str(tmp_path / "state"),
        mode="observe",
        semantic_mode_preference="auto",
        semantic=SemanticConfig(backend="auto", allow_host_native=True),
    )
    mgr = SessionManager(cfg, environ={"PATH": str(fake_bin)})
    sid = f"obs-slow-cli-{tmp_path.name}"
    try:
        mgr.handle_wire_request(
            "codex",
            {
                "kind": "hook",
                "session_id": sid,
                "hook_event_name": "UserPromptSubmit",
                "turn_id": "t1",
                "cwd": str(tmp_path),
                "prompt": "Inspect foo.py and explain the bug. Do NOT edit any files yet.",
            },
        )
        scope = next(s for s in mgr._scopes.values() if s.scope_key[2] == sid)
        assert scope.judge_runtime is not None
        assert scope.judge_runtime.is_slow_cli is True
        assert getattr(scope.session.governor, "_suppress_slow_cli_prefetch", False) is True
        with scope.session.governor._request_kind_cache_lock:
            assert not scope.session.governor._request_kind_inflight
    finally:
        mgr.close()


def test_antigravity_turn2_delta_steering_tracks_context_files_and_external_edits(
    tmp_path,
):
    import os

    ws = tmp_path / "ws"
    (ws / "pkg").mkdir(parents=True)
    one = ws / "pkg" / "one.py"
    two = ws / "pkg" / "two.py"
    one.write_text("x = 1\n", encoding="utf-8")
    two.write_text("y = 2\n", encoding="utf-8")

    cfg = PluginConfig(
        state_dir=str(tmp_path / "state"),
        mode="active",
        semantic_mode_preference="local_only",
    )
    mgr = SessionManager(cfg, environ={})
    sid = f"ag-ctx-{tmp_path.name}"
    try:
        # Turn 1 prompt + full read of both files + Stop.
        send(
            mgr,
            "antigravity",
            "PreInvocation",
            conversationId=sid,
            cwd=str(ws),
            invocationNum=0,
            initialNumSteps=0,
            lastUserInput="Inspect pkg/one.py and pkg/two.py",
        )
        for idx, path in enumerate((one, two), start=1):
            call = {"id": f"r{idx}", "name": "read_file", "args": {"Path": str(path)}}
            send(mgr, "antigravity", "PreToolUse", conversationId=sid, cwd=str(ws), toolCall=call)
            send(mgr, "antigravity", "PostToolUse", conversationId=sid, cwd=str(ws), toolCall=call)
        send(mgr, "antigravity", "Stop", conversationId=sid, cwd=str(ws), executionNum=1)

        # Simulate external edit to pkg/two.py.
        two.write_text("y = 2\nz = 3\n", encoding="utf-8")
        st = two.stat()
        os.utime(two, ns=(st.st_atime_ns, st.st_mtime_ns + 2_000_000_000))

        # Turn 2 PreInvocation reports unmodified pkg/one.py and externally changed pkg/two.py.
        resp = send(
            mgr,
            "antigravity",
            "PreInvocation",
            conversationId=sid,
            cwd=str(ws),
            invocationNum=0,
            initialNumSteps=4,
            lastUserInput="Now update pkg/two.py",
        )
        steps = resp["response"].get("injectSteps") or []
        msg = steps[0]["systemMessage"]["systemMessage"]
        assert "Prior unmodified files remain in context" in msg
        assert "Unmodified: pkg/one.py." in msg
        assert "Changed: pkg/two.py." in msg
    finally:
        mgr.close()


def test_antigravity_e2_denied_write_preserves_read_cache_for_next_turn_a1(tmp_path):
    bar = tmp_path / "bar.py"
    bar.write_text("VALUE = 42\n", encoding="utf-8", newline="\n")
    base = {"conversationId": f"agy-e2-facts-{tmp_path.name}", "cwd": str(tmp_path)}
    mgr = SessionManager(
        PluginConfig(state_dir=str(tmp_path / "state"), semantic_mode_preference="local_only"),
        environ={},
    )
    try:
        assert send(mgr, "antigravity", "SessionStart", **base)["response"] == {}
        send(
            mgr,
            "antigravity",
            "PreInvocation",
            invocationNum=0,
            initialNumSteps=1,
            lastUserInput="不要修改 bar.py",
            **base,
        )
        read_call = {"id": "r1", "name": "read_file", "args": {"Path": str(bar)}}
        assert send(mgr, "antigravity", "PreToolUse", toolCall=read_call, **base)["response"] == {}
        assert send(mgr, "antigravity", "PostToolUse", toolCall=read_call, **base)["response"] == {}

        write_call = {
            "id": "w1",
            "name": "write_file",
            "args": {"Path": str(bar), "Content": "VALUE = 99\n"},
        }
        denied = send(mgr, "antigravity", "PreToolUse", toolCall=write_call, **base)
        assert denied["response"]["decision"] == "deny"
        # A denied call never receives PostToolUse; the turn ends directly with Stop.
        assert send(mgr, "antigravity", "Stop", **base)["response"] == {}

        send(
            mgr,
            "antigravity",
            "PreInvocation",
            invocationNum=0,
            initialNumSteps=6,
            lastUserInput="不要修改 bar.py，再次检查",
            **base,
        )
        dup_call = {"id": "r2", "name": "read_file", "args": {"Path": str(bar)}}
        dup = send(mgr, "antigravity", "PreToolUse", toolCall=dup_call, **base)
        assert dup["response"]["decision"] == "deny"
        assert "A.1" in dup["response"]["reason"]
    finally:
        mgr.close()


def test_cursor_e2_denied_write_clears_in_flight(tmp_path):
    bar = tmp_path / "bar.py"
    bar.write_text("VALUE = 42\n", encoding="utf-8", newline="\n")
    base = {
        "conversation_id": f"cursor-e2-facts-{tmp_path.name}",
        "generation_id": "turn-1",
        "cwd": str(tmp_path),
    }
    mgr = SessionManager(
        PluginConfig(state_dir=str(tmp_path / "state"), semantic_mode_preference="local_only"),
        environ={},
    )
    try:
        assert send(mgr, "cursor", "sessionStart", **base)["response"] == {}
        send(mgr, "cursor", "beforeSubmitPrompt", prompt="不要修改 bar.py", **base)
        denied = send(
            mgr,
            "cursor",
            "preToolUse",
            tool_name="Write",
            tool_use_id="w1",
            tool_input={"path": str(bar), "content": "VALUE = 99\n"},
            **base,
        )
        assert denied["response"]["permission"] == "deny"
        scope, = mgr._scopes.values()
        st = scope.facts["_user_trusted_facts_state"]
        assert not st.in_flight
    finally:
        mgr.close()
