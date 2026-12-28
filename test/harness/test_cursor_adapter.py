"""Cursor hook, transcript usage, and real V30 governance coverage."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from src.engine.agent_adapters.native_session import Binding, NativeSession, open_session
from src.engine.detection.redundancy.online_runtime import POLICY_REVISION
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
from src.harness.user_plugin.config import PluginConfig
from src.harness.user_plugin.host_contracts import (
    CoreDecision,
    HookResponse,
    HostAdapter,
    UsageReader,
)
from src.harness.user_plugin.host_metadata import HOST_METADATA_TABLE
from src.harness.user_plugin.hosts.cursor import CursorHostAdapter
from src.harness.user_plugin.policy import resolve_policy
from src.harness.user_plugin.usage_cursor import CursorUsageReader


def _hook(name: str, **fields: Any) -> dict[str, Any]:
    return {"hook_event_name": name, "conversation_id": "cursor-thread", "generation_id": "turn-1",
            "workspace_roots": [r"C:\project"], **fields}


@pytest.mark.parametrize(
    ("name", "kind"),
    [
        ("sessionStart", "session_start"), ("sessionEnd", "turn_end"),
        ("beforeSubmitPrompt", "user_prompt"), ("preToolUse", "tool_pre"),
        ("postToolUse", "tool_post"), ("postToolUseFailure", "tool_failure"),
        ("subagentStart", "subagent_start"), ("subagentStop", "subagent_stop"),
        ("preCompact", "context_reset"), ("stop", "turn_end"),
        ("beforeShellExecution", "tool_pre"), ("afterShellExecution", "tool_post"),
        ("beforeMCPExecution", "tool_pre"), ("afterMCPExecution", "tool_post"),
        ("beforeReadFile", "tool_pre"), ("afterFileEdit", "tool_post"),
    ],
)
def test_normalize_hook_events(name: str, kind: str) -> None:
    adapter = CursorHostAdapter()
    payload = _hook(name, prompt="Inspect the project.", model="cursor-model", transcript_path="log.jsonl")
    if name.startswith("subagent"):
        payload.update(subagent_id="child", parent_conversation_id="root", tool_call_id="task")
    event = adapter.normalize(payload)
    assert event is not None
    assert (event.host, event.surface, event.native_event_name, event.event_type) == ("cursor", "ide", name, kind)
    assert event.conversation_id == "cursor-thread" and event.turn_id == "turn-1"
    assert event.cwd == "C:/project" and event.workspace_roots == ("C:/project",)
    assert event.model_id == "cursor-model" and event.transcript_path == "log.jsonl"
    assert event.is_trusted_human_input is (kind == "user_prompt")
    assert event.user_prompt == ("Inspect the project." if kind == "user_prompt" else None)
    if name.startswith("subagent"):
        assert event.subagent_id == event.actor_id == "child"
        assert event.parent_conversation_id == event.root_session_id == "root"
        assert event.tool_call_id == "task"


def test_shared_contracts_and_invalid_events() -> None:
    adapter = CursorHostAdapter()
    assert isinstance(adapter, HostAdapter)
    assert adapter.metadata is HOST_METADATA_TABLE["cursor"]
    assert adapter.capabilities is adapter.metadata.capabilities
    assert isinstance(adapter.usage_reader(), UsageReader)
    assert adapter.graph_context(platform="linux").dialect.source_ref_type == "cursor_hook"
    assert adapter.normalize(_hook("unknown")) is None
    assert adapter.normalize(_hook("stop", conversation_id=None)) is None
    assert adapter.normalize({}) is None


@pytest.mark.parametrize(
    ("tool", "raw", "kind", "arguments"),
    [
        ("Shell", {"command": "git status", "cwd": r"C:\project"},
         "shell", {"command": "git status", "working_directory": "C:/project"}),
        ("Read", {"file_path": "calc.py", "offset": 12, "limit": 5},
         "file_read", {"path": "calc.py", "offset": 12, "limit": 5}),
        ("Write", {"path": "calc.py", "content": "pass"}, "file_write", {"path": "calc.py", "content": "pass"}),
        ("Edit", {"path": "calc.py", "edits": []}, "file_edit", {"path": "calc.py", "edits": []}),
        ("StrReplace", {"path": "calc.py", "old_string": "1", "new_string": "2"},
         "file_edit", {"path": "calc.py", "old_string": "1", "new_string": "2"}),
        ("Delete", {"path": "calc.py"}, "file_delete", {"path": "calc.py"}),
        ("Grep", {"pattern": "answer"}, "search", {"pattern": "answer"}),
        ("Glob", {"pattern": "*.py"}, "glob", {"pattern": "*.py"}),
        ("Task", {"prompt": "Inspect"}, "subagent_dispatch", {"prompt": "Inspect"}),
        ("MCP: docs:lookup", {"query": "usage"}, "mcp", {"query": "usage", "server": "docs", "tool": "lookup"}),
        ("Unrecognized", {"value": [1, 2]}, "other", {"value": [1, 2]}),
    ],
)
def test_canonical_tools(tool: str, raw: dict[str, Any], kind: str, arguments: dict[str, Any]) -> None:
    event = CursorHostAdapter().normalize(_hook("preToolUse", tool_name=tool, tool_input=raw))
    assert event is not None
    assert event.native_tool_name == tool and event.canonical_tool_name == kind
    assert event.arguments == arguments and event.raw_arguments == raw


def test_shell_uses_tool_working_directory_over_workspace_root() -> None:
    event = CursorHostAdapter().normalize(_hook("preToolUse", tool_name="Shell", tool_input={
        "command": "git status", "working_directory": r"C:\other",
    }))
    assert event is not None and event.cwd == "C:/other"


def test_deduplicate_same_tool_call_and_keep_distinct_ids() -> None:
    adapter = CursorHostAdapter()
    command = "git status"
    first = _hook("preToolUse", tool_name="Shell", tool_input={"command": command}, tool_use_id="a")
    legacy = _hook("beforeShellExecution", command=command, tool_use_id="a")
    event = adapter.normalize(first)
    assert event is not None
    assert adapter.normalize(legacy) is None
    replay = adapter.normalize(first)
    assert replay is not None and replay.event_id == event.event_id
    mutated = adapter.normalize({**first, "tool_input": {"command": "git diff"}})
    assert mutated is not None and mutated.event_id != event.event_id
    second = adapter.normalize({**first, "tool_use_id": "b"})
    assert second is not None and second.event_id != event.event_id
    assert adapter.normalize({**legacy, "tool_use_id": "b"}) is None
    assert adapter.normalize({**first, "generation_id": "turn-2"}) is not None
    assert adapter.normalize({**first, "conversation_id": "another-thread"}) is not None
    terminal = _hook("postToolUseFailure", tool_name="Shell", tool_use_id="a", error="failed")
    assert adapter.normalize(terminal) is not None
    assert adapter.normalize(_hook("afterShellExecution", tool_use_id="a", exit_code=1)) is None


@pytest.mark.parametrize("sequence", [None, 4])
def test_dedup_fallback_pairs_legacy_and_generic_without_tool_id(sequence: int | None) -> None:
    adapter = CursorHostAdapter()
    legacy = _hook("beforeReadFile", file_path=r"src\calc.py", sequence=sequence)
    generic = _hook("preToolUse", tool_name="Read", tool_input={"path": "src/calc.py"}, sequence=sequence)
    assert adapter.normalize(legacy) is not None
    assert adapter.normalize(generic) is None
    another_sequence = sequence + 1 if sequence is not None else None
    assert adapter.normalize({**generic, "sequence": another_sequence}) is not None
    assert adapter.normalize({**legacy, "sequence": another_sequence}) is None


def test_fallback_keeps_unpaired_repeats_and_marks_ambiguous_identity() -> None:
    adapter = CursorHostAdapter()
    generic = _hook("preToolUse", tool_name="Shell", tool_input={"command": "git status"})
    legacy = _hook("beforeShellExecution", command="git status")
    first = adapter.normalize(generic)
    second = adapter.normalize(generic)
    assert first is not None and second is not None and first.event_id != second.event_id
    evidence = adapter.extract_evidence(second)
    assert evidence is not None and evidence.confidence == "unverified"
    assert adapter.normalize(legacy) is None
    assert adapter.normalize(legacy) is None
    assert adapter.normalize(generic) is not None


def test_dedup_is_atomic_across_concurrent_hooks() -> None:
    adapter = CursorHostAdapter()
    generic = _hook("preToolUse", tool_name="Shell", tool_input={"command": "git status"}, tool_use_id="call")
    legacy = _hook("beforeShellExecution", command="git status", tool_use_id="call")
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(adapter.normalize, [generic, legacy] * 8))
    kept = [event for event in results if event is not None]
    assert kept
    # Every overlapping hook from the other family is dropped; same-family replays share one event_id.
    assert len({event.native_event_name for event in kept}) == 1
    assert len({event.event_id for event in kept}) == 1


def test_cursor_3211_camelcase_exit_code_and_extra_tools() -> None:
    adapter = CursorHostAdapter()
    shell_fail = adapter.normalize(_hook(
        "postToolUse", tool_name="Shell", tool_input={"command": "pytest"},
        tool_use_id="sh-1", tool_output=json.dumps({"output": "1 failed", "exitCode": 1}),
    ))
    assert shell_fail is not None and shell_fail.tool_succeeded is False
    ev = adapter.extract_evidence(shell_fail)
    assert ev is not None and ev.succeeded is False and ev.exit_code == 1

    ls_ev = adapter.normalize(_hook("preToolUse", tool_name="List", tool_input={"file_path": r"src\app"}, tool_use_id="ls-1"))
    assert ls_ev is not None and ls_ev.canonical_tool_name == "glob" and ls_ev.arguments["path"] == "src/app"
    fetch_ev = adapter.normalize(_hook("preToolUse", tool_name="Fetch", tool_input={"url": "https://example.com"}, tool_use_id="ft-1"))
    assert fetch_ev is not None and fetch_ev.canonical_tool_name == "web_search"
    write_ev = adapter.normalize(_hook(
        "preToolUse", tool_name="Write",
        tool_input={"path": r"src\foo.py", "contents": "print('ok')\n"}, tool_use_id="wr-1",
    ))
    assert write_ev is not None and write_ev.canonical_tool_name == "file_write"
    assert write_ev.arguments["path"] == "src/foo.py" and write_ev.arguments["content"] == "print('ok')\n"


def test_tool_output_json_and_evidence() -> None:
    adapter = CursorHostAdapter()
    result = {"exit_code": 1, "error": {"message": "failed"}, "stdout": "out", "stderr": "err", "truncated": True}
    event = adapter.normalize(_hook("postToolUse", tool_name="Shell", tool_input={"command": "example"},
                                    tool_use_id="shell", tool_output=json.dumps(result)))
    assert event is not None and event.tool_output == result and event.tool_error == "failed"
    evidence = adapter.extract_evidence(event)
    assert evidence is not None and evidence.succeeded is False
    assert evidence.command == "example" and evidence.exit_code == 1
    assert evidence.output_observed and evidence.output_truncated and evidence.output_digest
    assert evidence.confidence == "partial"
    assert evidence.details == {"exit_code": 1, "error": "failed", "stdout": "out", "stderr": "err"}


def test_redacted_mcp_output_has_partial_evidence() -> None:
    adapter = CursorHostAdapter()
    event = adapter.normalize(_hook("postToolUse", tool_name="MCP: docs:lookup", tool_output="redacted",
                                    output_redacted=True))
    assert event is not None and event.metadata["output_truncated"] is True
    evidence = adapter.extract_evidence(event)
    assert evidence is not None and evidence.confidence == "partial" and evidence.details["redacted"] is True


@pytest.mark.parametrize(("wire", "expected"), [
    ("plain output", "plain output"),
    (json.dumps('{"exit_code": 0}'), '{"exit_code": 0}'),
    ('{"stdout":"' + "x" * (256 * 1024) + '"}', None),
], ids=["plain-text", "nested-json-string", "oversize-json"])
def test_tool_output_is_parsed_once_and_bounded(wire: str, expected: str | None) -> None:
    event = CursorHostAdapter().normalize(_hook("postToolUse", tool_name="Shell", tool_output=wire))
    assert event is not None and event.tool_output == (wire if expected is None else expected)


@pytest.mark.parametrize("name", ["preToolUse", "beforeShellExecution", "beforeMCPExecution", "beforeReadFile"])
def test_render_pre_tool_deny(name: str) -> None:
    adapter = CursorHostAdapter()
    event = adapter.normalize(_hook(name))
    assert event is not None
    response = adapter.render(event, CoreDecision(action="deny_pre", delivery_ids=("deny",)))
    assert response == HookResponse(
        payload={"permission": "deny", "agent_message": "Blocked by TokenGuard.",
                 "user_message": "TokenGuard blocked a redundant or restricted action."},
        exit_code=0, delivery_surface="stdout_json", delivery_ids=("deny",), blocked=True, is_neutral=False,
    )
    assert adapter.receipt_surfaces(response) == ("stdout_json",)
    assert adapter.render(event, CoreDecision()) == HookResponse()


def test_render_rewrite_and_post_context() -> None:
    adapter = CursorHostAdapter()
    pre = adapter.normalize(_hook("preToolUse"))
    legacy = adapter.normalize(_hook("beforeShellExecution"))
    post = adapter.normalize(_hook("postToolUse"))
    assert pre is not None and post is not None and legacy is not None
    rewrite = CoreDecision(action="rewrite_input", updated_arguments={"path": "calc.py"})
    assert adapter.render(legacy, rewrite) == HookResponse()
    assert adapter.render(pre, rewrite) == HookResponse(
        payload={"permission": "allow", "updated_input": {"path": "calc.py"}},
        delivery_surface="stdout_json", is_neutral=False,
    )
    response = adapter.render(post, CoreDecision(action="inject_context", context="Prior result.", delivery_ids=("post",)))
    assert response == HookResponse(
        payload={"additional_context": "Prior result."}, exit_code=0, delivery_surface="post_tool_context",
        delivery_ids=("post",), injected=True, is_neutral=False,
    )
    assert adapter.receipt_surfaces(response) == ("post_tool_context",)
    assert adapter.render(post, CoreDecision(action="inject_context", context="")) == HookResponse()
    assert adapter.render(post, CoreDecision(action="deny_pre")) == HookResponse()


@pytest.mark.parametrize("name", [
    "beforeSubmitPrompt", "stop", "subagentStart", "subagentStop", "sessionStart", "sessionEnd",
    "postToolUseFailure", "preCompact", "afterShellExecution", "afterMCPExecution", "afterFileEdit",
])
def test_render_observation_only_hooks_are_neutral(name: str) -> None:
    adapter = CursorHostAdapter()
    event = adapter.normalize(_hook(name))
    assert event is not None
    for decision in (CoreDecision(action="deny_pre"), CoreDecision(action="inject_context", context="context"),
                     CoreDecision(action="rewrite_input", updated_arguments={})):
        response = adapter.render(event, decision)
        assert response == HookResponse() and response.exit_code == 0
        assert adapter.receipt_surfaces(response) == ()


def test_user_edit_ban_through_real_native_session(tmp_path: Path) -> None:
    adapter = CursorHostAdapter()
    policy = resolve_policy(PluginConfig(state_dir=str(tmp_path), semantic_mode_preference="local_only"), environ={})
    binding = Binding(
        scope=("cursor", "run", "cursor-thread", "main", 1), version="v04-test-1",
        arm=policy.arm, revision=POLICY_REVISION,
        ledger=TrajectoryLedger(task_id="task", harness="cursor", model_id="local-only"),
        audit_path=tmp_path / "audit.jsonl", semantic=policy.semantic_runtime,
        capabilities=frozenset(name for name, enabled in adapter.capabilities.to_native_binding_dict().items() if enabled),
        path_platform="windows", policy_config=policy.policy_config, user_plugin_mode=True,
    )
    session: NativeSession = open_session(binding, adapter.graph_context())
    bridge = adapter.create_bridge()
    prompt = adapter.normalize(_hook("beforeSubmitPrompt", prompt="Don't edit calc.py."))
    write = adapter.normalize(_hook("preToolUse", tool_name="Write", tool_use_id="write-1",
                                    tool_input={"file_path": "calc.py", "content": "answer = 2\n"}))
    assert prompt is not None and write is not None
    assert adapter.render(prompt, bridge.handle_bound(session, prompt)) == HookResponse()
    decision = bridge.handle_bound(session, write)
    assert decision.action == "deny_pre" and decision.subtype == "E.2"
    response = adapter.render(write, decision)
    assert response.payload["permission"] == "deny" and response.exit_code == 0 and response.blocked


def _write_rows(path: Path, *rows: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _message(role: str, text: str) -> dict[str, Any]:
    return {"role": role, "message": {"content": [{"type": "text", "text": text}]}}


def test_discover_logs_prefers_explicit_and_falls_back_to_project(tmp_path: Path) -> None:
    reader = CursorUsageReader()
    transcripts = tmp_path / ".cursor/projects/project/agent-transcripts"
    exact = transcripts / "cursor-thread/cursor-thread.jsonl"
    flat = transcripts / "cursor-thread.jsonl"
    explicit = tmp_path / "explicit.jsonl"
    for path in (exact, flat, explicit):
        _write_rows(path, {})
    assert reader.discover_logs(conversation_id="cursor-thread", transcript_path=str(explicit), home=tmp_path) == (explicit,)
    assert reader.discover_logs(conversation_id="cursor-thread", transcript_path=str(exact.parent), home=tmp_path) == (exact,)
    exact.unlink()
    assert reader.discover_logs(conversation_id="cursor-thread", home=tmp_path) == (flat,)
    flat.unlink()
    alternate = exact.with_name("alternate.jsonl")
    _write_rows(alternate, {})
    assert reader.discover_logs(conversation_id="cursor-thread", home=tmp_path) == (alternate,)
    assert reader.discover_logs(conversation_id="unrelated", home=tmp_path) == ()


def test_measured_usage_aggregates_native_values_by_model(tmp_path: Path) -> None:
    log = tmp_path / "measured.jsonl"
    _write_rows(log, {"model": "model-a", "usage": {"input_tokens": 25, "output_tokens": 10, "cache_read_tokens": 3}},
                {"message": {"model_id": "model-b", "usage": {"input_tokens": 12, "output_tokens": 7, "cache_write_tokens": 2}}})
    result = CursorUsageReader().extract_usage(conversation_id="cursor-thread", transcript_path=str(log))
    assert (result.measurement_kind, result.usage_coverage, result.pricing_confidence) == ("measured", "full", "exact")
    assert (result.input_tokens, result.output_tokens, result.cache_read_tokens, result.cache_write_tokens) == (37, 17, 3, 2)
    assert result.events_parsed == 2 and result.source_path == str(log)
    assert result.model_id is None and result.per_model_usage == {
        "model-a": {"input_tokens": 25, "output_tokens": 10, "cache_read_tokens": 3},
        "model-b": {"input_tokens": 12, "output_tokens": 7, "cache_write_tokens": 2},
    }


def test_estimated_usage_counts_visible_cjk_and_ignores_truncated_tail(tmp_path: Path) -> None:
    log = tmp_path / "text.jsonl"
    user = _message("user", "你好abcde")
    user["message"]["content"].append({"type": "tool_result", "text": "excluded"})
    _write_rows(log, user, _message("assistant", "漢字abcd"))
    with log.open("ab") as stream:
        stream.write(b'{"role":"user","message":')
    result = CursorUsageReader().extract_usage(conversation_id="cursor-thread", transcript_path=str(log))
    assert (result.measurement_kind, result.usage_coverage, result.pricing_confidence) == ("estimated", "partial", "estimated")
    assert (result.input_tokens, result.output_tokens, result.events_parsed) == (4, 3, 2)
    assert result.metadata["estimation_method"] == "transcript_text_conservative"


def test_usage_byte_baseline_skips_old_and_partial_records(tmp_path: Path) -> None:
    log = tmp_path / "incremental.jsonl"
    _write_rows(log, _message("user", "历史"), {"model_id": "model", "usage": {"input_tokens": 3, "output_tokens": 0}})
    second_line = log.read_bytes().index(b"\n") + 1
    reader = CursorUsageReader()
    for offset in (second_line, second_line - 4):
        result = reader.extract_usage(conversation_id="cursor-thread", transcript_path=str(log),
                                      baseline_offsets={str(log): offset})
        assert (result.input_tokens, result.output_tokens, result.events_parsed) == (3, 0, 1)
        assert (result.measurement_kind, result.model_id) == ("measured", "model")


def test_mixed_usage_keeps_measured_totals_and_partial_coverage(tmp_path: Path) -> None:
    log = tmp_path / "mixed.jsonl"
    _write_rows(log, _message("assistant", "Text with unknown usage"),
                {"usage": {"input_tokens": 6, "output_tokens": True, "cache_read_tokens": -1}})
    result = CursorUsageReader().extract_usage(conversation_id="cursor-thread", transcript_path=str(log))
    assert (result.measurement_kind, result.usage_coverage, result.pricing_confidence) == ("measured", "partial", "unknown")
    assert (result.input_tokens, result.output_tokens, result.cache_read_tokens) == (6, 0, 0)


def test_model_metadata_alone_and_model_with_text(tmp_path: Path) -> None:
    reader = CursorUsageReader()
    log = tmp_path / "model.jsonl"
    _write_rows(log, {"model_id": "model"})
    result = reader.extract_usage(conversation_id="cursor-thread", transcript_path=str(log))
    assert (result.measurement_kind, result.usage_coverage, result.model_id) == ("measured", "partial", "model")
    assert result.metadata["native_usage_records"] == 0
    _write_rows(log, {"model_id": "model"}, _message("user", "你好"))
    result = reader.extract_usage(conversation_id="cursor-thread", transcript_path=str(log))
    assert (result.measurement_kind, result.model_id, result.input_tokens) == ("estimated", "model", 2)


@pytest.mark.parametrize("malformed", [False, True])
def test_usage_unavailable_without_parseable_messages(tmp_path: Path, malformed: bool) -> None:
    log = tmp_path / "missing.jsonl"
    if malformed:
        log.write_bytes(b'{"message":\n[]\n{}\n')
    result = CursorUsageReader().extract_usage(conversation_id="cursor-thread", home=tmp_path, transcript_path=str(log))
    assert (result.measurement_kind, result.usage_coverage, result.pricing_confidence) == ("unavailable", "missing", "unknown")
    assert result.events_parsed == result.input_tokens == result.output_tokens == 0
