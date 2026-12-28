"""Antigravity hook wire format, measured usage and shared governance."""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from src.engine.agent_adapters.native_session import Binding, NativeSession, open_session
from src.engine.agent_adapters.normalized_bridge import NormalizedBridge
from src.engine.agent_adapters.normalized_event import NormalizedEvent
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
from src.harness.user_plugin.hosts.antigravity import (
    AntigravityHostAdapter,
    validate_antigravity_output,
)
from src.harness.user_plugin.policy import resolve_policy
from src.harness.user_plugin.usage_antigravity import (
    AntigravityUsageReader,
    detect_antigravity_surface,
)

_CONVERSATION = "conversation"
_SURFACES = [("antigravity-cli", "cli"), ("antigravity", "app"), ("antigravity-ide", "ide")]


def _payload(name: str, **changes: Any) -> dict[str, Any]:
    return {
        "hookEventName": name,
        "conversationId": _CONVERSATION,
        "cwd": r"C:\project",
        "workspacePaths": [r"C:\project", "D:/other"],
        "modelName": "gemini-flash",
        "transcriptPath": r"C:\home\.gemini\antigravity-cli\transcript.jsonl",
        "artifactDirectoryPath": r"C:\home\.gemini\antigravity-cli\artifacts",
        "lastUserInput": "Don't edit calc.py.",
        **changes,
    }


def _event(adapter: AntigravityHostAdapter, name: str, **changes: Any) -> NormalizedEvent:
    event = adapter.normalize(_payload(name, **changes))
    assert event is not None
    return event


@pytest.mark.parametrize(("directory", "surface"), _SURFACES)
@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("SessionStart", "session_start"),
        ("PreInvocation", "user_prompt"),
        ("PreToolUse", "tool_pre"),
        ("PostToolUse", "tool_post"),
        ("PostInvocation", "assistant_reply"),
        ("Stop", "turn_end"),
    ],
)
def test_normalizes_all_hook_events_and_surfaces(
    directory: str, surface: str, name: str, expected: str
) -> None:
    transcript = f"/home/user/.gemini/{directory}/transcript.jsonl"
    artifacts = f"/home/user/.gemini/{directory}/artifacts"
    event = _event(
        AntigravityHostAdapter(),
        name,
        transcriptPath=transcript,
        artifactDirectoryPath=artifacts,
        invocationNum=0,
        initialNumSteps=12,
        executionNum=2,
        stepIdx=19,
        terminationReason="NO_TOOL_CALL",
        continuationActive=True,
    )
    assert (event.host, event.native_event_name, event.surface, event.event_type) == (
        "antigravity",
        name,
        surface,
        expected,
    )
    assert event.conversation_id == event.root_session_id == _CONVERSATION
    assert event.cwd == "C:/project" and event.workspace_roots == ("C:/project", "D:/other")
    assert (event.transcript_path, event.artifact_directory, event.model_id) == (
        transcript,
        artifacts,
        "gemini-flash",
    )
    assert (event.invocation_num, event.initial_num_steps, event.step_index) == (0, 12, 19)
    assert event.is_trusted_human_input is (expected == "user_prompt")
    assert event.user_prompt == ("Don't edit calc.py." if expected == "user_prompt" else None)
    assert event.assistant_text is None
    if name == "Stop":
        assert event.metadata == {
            "execution_num": 2,
            "termination_reason": "NO_TOOL_CALL",
            "continuation_active": True,
        }


def test_surface_fallback_and_unknown_or_malformed_hooks() -> None:
    adapter = AntigravityHostAdapter()
    assert (
        _event(
            adapter,
            "SessionStart",
            transcriptPath="transcript.jsonl",
            artifactDirectoryPath=r"C:\.gemini\ANTIGRAVITY-IDE\artifacts",
        ).surface
        == "ide"
    )
    assert (
        detect_antigravity_surface(Path("/tmp/not-antigravity-cli/transcript.jsonl")) == "unknown"
    )
    assert detect_antigravity_surface(None) == "unknown"
    assert adapter.normalize(_payload("unknown")) is None
    assert adapter.normalize(_payload("SessionStart", conversationId=None)) is None
    assert (
        adapter.normalize({"hook_event_name": "SessionStart", "conversation_id": "legacy"}) is None
    )


def test_pre_invocation_debounces_followups_and_distinguishes_identical_turns() -> None:
    adapter = AntigravityHostAdapter()
    events = [
        _event(adapter, "PreInvocation", invocationNum=num, initialNumSteps=12 + num)
        for num in range(11)
    ]
    assert [event.event_type for event in events] == ["user_prompt"] + ["session_start"] * 10
    for num, event in enumerate(events[1:], 1):
        assert event.user_prompt is None and not event.is_trusted_human_input
        assert event.metadata == {"pre_invocation_followup": True, "invocation_num": num}
    retry = _event(adapter, "PreInvocation", invocationNum=0, initialNumSteps=12)
    assert retry.event_type == "session_start" and not retry.is_trusted_human_input
    distinct = _event(adapter, "PreInvocation", invocationNum=0, initialNumSteps=25)
    assert distinct.event_type == "user_prompt" and distinct.event_id != events[0].event_id
    assert distinct.user_prompt == events[0].user_prompt
    different_surface = _event(
        adapter,
        "PreInvocation",
        invocationNum=0,
        initialNumSteps=12,
        transcriptPath="/home/user/.gemini/antigravity/transcript.jsonl",
    )
    different_conversation = _event(
        adapter, "PreInvocation", invocationNum=0, initialNumSteps=12, conversationId="other"
    )
    assert (
        different_surface.is_trusted_human_input and different_conversation.is_trusted_human_input
    )


@pytest.mark.parametrize(
    ("invocation_num", "last_input"), [(None, "stale"), (False, "stale"), (0, "  ")]
)
def test_unattested_pre_invocations_remain_metadata(invocation_num: Any, last_input: str) -> None:
    event = _event(
        AntigravityHostAdapter(),
        "PreInvocation",
        invocationNum=invocation_num,
        initialNumSteps=5,
        lastUserInput=last_input,
    )
    assert event.event_type == "session_start" and event.user_prompt is None
    assert not event.is_trusted_human_input


def test_parallel_retries_create_one_trusted_turn() -> None:
    adapter = AntigravityHostAdapter()
    payload = _payload("PreInvocation", invocationNum=0, initialNumSteps=4)
    with ThreadPoolExecutor(max_workers=8) as threads:
        events = list(threads.map(adapter.normalize, [payload] * 32))
    assert sum(event is not None and event.is_trusted_human_input for event in events) == 1
    assert len({event.event_id for event in events if event is not None}) == 2


@pytest.mark.parametrize(
    ("native", "canonical", "raw", "arguments"),
    [
        (
            "run_command",
            "shell",
            {"CommandLine": "npm test", "WaitMsBeforeAsync": 20, "BypassSandbox": False},
            {"command": "npm test", "is_async_hint": 20, "bypass_sandbox": False},
        ),
        (
            "read_file",
            "file_read",
            {"Path": "calc.py", "ByteOffset": 400, "StartLine": 2, "EndLine": 6},
            {"path": "calc.py", "byte_offset": 400, "start_line": 2, "end_line": 6},
        ),
        (
            "view_file",
            "file_read",
            {"AbsolutePath": r"C:\project\calc.py", "ByteOffset": 0},
            {"path": "C:/project/calc.py", "byte_offset": 0},
        ),
        (
            "write_file",
            "file_write",
            {"Path": "calc.py", "Content": "", "Overwrite": False},
            {"path": "calc.py", "content": "", "overwrite": False},
        ),
        (
            "write_to_file",
            "file_write",
            {"AbsolutePath": "calc.py", "CodeContent": "new"},
            {"path": "calc.py", "content": "new"},
        ),
        (
            "edit_file",
            "file_edit",
            {"Path": "calc.py", "Target": "old", "Replacement": ""},
            {"path": "calc.py", "edits": [{"target": "old", "replacement": ""}]},
        ),
        (
            "replace_file_content",
            "file_edit",
            {"Path": "calc.py", "Edits": [{"target": "old"}]},
            {"path": "calc.py", "edits": [{"target": "old"}]},
        ),
        (
            "multi_replace_file_content",
            "file_edit",
            {"Path": "calc.py", "Edits": []},
            {"path": "calc.py", "edits": []},
        ),
        ("grep_search", "search", {"Query": "answer"}, {"pattern": "answer"}),
        ("find_by_name", "glob", {"Pattern": "*.py"}, {"pattern": "*.py"}),
        ("list_dir", "glob", {"AbsolutePath": "workspace"}, {"path": "workspace"}),
        ("search_web", "web_search", {"query": "python docs"}, {"query": "python docs"}),
        (
            "invoke_subagent",
            "subagent_dispatch",
            {"Role": "Review", "Prompt": "Read", "TypeName": "reviewer", "Workspace": "here"},
            {"role": "Review", "prompt": "Read", "type_name": "reviewer", "workspace": "here"},
        ),
        (
            "manage_subagents",
            "subagent_control",
            {"Action": "wait", "ConversationIds": ["child"]},
            {"action": "wait", "conversation_ids": ["child"]},
        ),
        (
            "manage_task",
            "task_control",
            {"Action": "update", "TaskId": "1"},
            {"action": "update", "task_id": "1"},
        ),
        ("write_mystery", "other", {"Path": "calc.py", "Content": "new"}, {}),
    ],
)
def test_canonical_tool_arguments(
    native: str, canonical: str, raw: dict[str, Any], arguments: dict[str, Any]
) -> None:
    event = _event(
        AntigravityHostAdapter(),
        "PreToolUse",
        stepIdx=5,
        toolCall={"name": native, "id": "call-1", "args": raw},
    )
    assert (event.native_tool_name, event.canonical_tool_name, event.tool_call_id) == (
        native,
        canonical,
        "call-1",
    )
    assert event.arguments == arguments and event.raw_arguments == raw


def test_evidence_distinguishes_lines_bytes_and_unobserved_results() -> None:
    adapter = AntigravityHostAdapter()
    read = _event(
        adapter,
        "PostToolUse",
        toolCall={
            "name": "read_file",
            "id": "read",
            "args": {"Path": "calc.py", "ByteOffset": 2048},
        },
        output="unsolicited field",
    )
    evidence = adapter.extract_evidence(read)
    assert evidence is not None and evidence.succeeded is True and not evidence.output_observed
    assert (
        evidence.path == "calc.py" and evidence.byte_offset == 2048 and evidence.start_line is None
    )
    assert (
        read.tool_output is None and evidence.exit_code is None and evidence.output_digest is None
    )
    assert adapter.extract_evidence(_event(adapter, "SessionStart")) is None


@pytest.mark.parametrize(
    ("arguments", "error", "pending"),
    [
        ({"WaitMsBeforeAsync": 1}, "", True),
        ({"WaitMsBeforeAsync": 5000}, "", False),
        ({"Background": True}, "", True),
        ({"WaitMsBeforeAsync": 1}, "shell failed", False),
    ],
)
def test_shell_evidence_tracks_async_hints_and_failures(
    arguments: dict[str, Any], error: str, pending: bool
) -> None:
    adapter = AntigravityHostAdapter()
    call = {"name": "run_command", "id": "shell", "args": {"CommandLine": "npm test", **arguments}}
    pre = _event(adapter, "PreToolUse", toolCall=call, stepIdx=2)
    post = _event(adapter, "PostToolUse", toolCall=call, stepIdx=2, error=error)
    assert pre.event_id != post.event_id
    assert pre.event_id == _event(adapter, "PreToolUse", toolCall=call, stepIdx=2).event_id
    assert post.event_type == ("tool_failure" if error else "tool_post")
    assert post.tool_succeeded is (not bool(error))
    evidence = adapter.extract_evidence(post)
    assert evidence is not None and evidence.succeeded is (not bool(error))
    assert evidence.is_async_pending is pending and evidence.command == "npm test"
    assert not evidence.output_observed


@pytest.mark.parametrize(
    ("name", "output"),
    [
        ("PreToolUse", {"decision": "deny", "additionalContext": "bad"}),
        ("PreToolUse", {"decision": "unknown"}),
        ("PreToolUse", {"decision": "allow", "overwrite": [{"CommandLine": "echo"}]}),
        ("PreToolUse", {"decision": "allow", "overwrite": {"nested": {1: "key"}}}),
        ("PreToolUse", {"permissionOverrides": [1]}),
        ("PreInvocation", {"additionalContext": "bad"}),
        ("PreInvocation", {"inject_steps": []}),
        ("PreInvocation", {"injectSteps": [{"systemMessage": "wrong"}]}),
        (
            "PreInvocation",
            {"injectSteps": [{"systemMessage": {"systemMessage": "msg", "extra": True}}]},
        ),
        ("PreInvocation", {"injectSteps": [{"systemMessage": {"systemMessage": 123}}]}),
        (
            "PreInvocation",
            {"injectSteps": [{"systemMessage": {"systemMessage": "msg"}, "userMessage": "extra"}]},
        ),
        ("PreInvocation", {"terminationBehavior": "force_continue"}),
        ("PostToolUse", {"overwriteResult": {"result": "wrong"}}),
        ("Stop", {"reason": "missing decision"}),
    ],
)
def test_protojson_validator_fails_open_for_invalid_output(
    name: str, output: dict[str, Any]
) -> None:
    assert validate_antigravity_output(name, output) == {}


def test_pre_tool_renders_denial_rewrite_and_neutral() -> None:
    adapter = AntigravityHostAdapter()
    event = _event(adapter, "PreToolUse")
    deny = adapter.render(
        event, CoreDecision(action="deny_pre", user_text="Blocked", delivery_ids=("deny",))
    )
    assert deny.payload == {"decision": "deny", "reason": "Blocked"}
    assert (
        deny.blocked
        and not deny.is_neutral
        and deny.exit_code == 0
        and deny.delivery_ids == ("deny",)
    )
    assert adapter.receipt_surfaces(deny) == ("stdout_json",)
    fallback = adapter.render(event, CoreDecision(action="deny_pre"))
    assert fallback.payload == {"decision": "deny", "reason": "TokenGuard blocked this action."}
    rewrite = adapter.render(
        event, CoreDecision(action="rewrite_input", updated_arguments={"CommandLine": "git status"})
    )
    assert rewrite.payload == {"decision": "allow", "overwrite": {"CommandLine": "git status"}}
    assert not rewrite.is_neutral and not rewrite.blocked
    invalid = CoreDecision(
        action="rewrite_input", updated_arguments={"nested": {1: "bad"}}, delivery_ids=("bad",)
    )
    assert adapter.render(event, invalid) == HookResponse()
    assert (
        adapter.render(event, CoreDecision(action="rewrite_input", updated_arguments={}))
        == HookResponse()
    )
    assert adapter.receipt_surfaces(adapter.render(event, CoreDecision())) == ()


def test_post_tool_guidance_delivers_only_at_next_pre_invocation() -> None:
    adapter = AntigravityHostAdapter()
    guidance = CoreDecision(
        action="inject_context", context="Check the test result.", delivery_ids=("post",)
    )
    post = _event(adapter, "PostToolUse", error="failed")
    assert adapter.render(post, guidance) == HookResponse()
    assert (
        adapter.render(post, guidance) == HookResponse()
    )  # Duplicate hook replay before delivery.
    assert (
        adapter.render(_event(adapter, "Stop", continuationActive=True), guidance) == HookResponse()
    )
    assert (
        adapter.render(
            _event(adapter, "PreInvocation", conversationId="other", invocationNum=1),
            CoreDecision(),
        )
        == HookResponse()
    )
    start = _event(adapter, "SessionStart")
    assert adapter.render(start, CoreDecision()) == HookResponse()
    startup = adapter.render(start, CoreDecision(action="inject_context", context="Welcome"))
    assert startup.payload == {"injectSteps": [{"systemMessage": {"systemMessage": "Welcome"}}]}
    followup = _event(adapter, "PreInvocation", invocationNum=2)
    assert followup.event_type == "session_start"
    extra = CoreDecision(
        action="inject_context", context="Use the updated plan.", delivery_ids=("next",)
    )
    response = adapter.render(followup, extra)
    assert response == HookResponse(
        payload={
            "injectSteps": [
                {
                    "systemMessage": {
                        "systemMessage": "Check the test result.\n\nUse the updated plan."
                    }
                }
            ]
        },
        delivery_surface="pre_invocation_inject",
        delivery_ids=("post", "next"),
        injected=True,
        is_neutral=False,
    )
    assert adapter.receipt_surfaces(response) == ("pre_invocation_inject",)
    assert adapter.render(followup, CoreDecision()) == HookResponse()
    assert adapter.pop_pending_injection(_CONVERSATION) is None


def test_frozen_adapter_contract_and_lazy_installer(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = AntigravityHostAdapter()
    assert isinstance(adapter, HostAdapter)
    assert adapter.metadata is HOST_METADATA_TABLE["antigravity"]
    assert adapter.capabilities is adapter.metadata.capabilities
    reader = adapter.usage_reader()
    assert isinstance(reader, UsageReader) and isinstance(reader, AntigravityUsageReader)
    assert isinstance(adapter.create_bridge(), NormalizedBridge)
    context = adapter.graph_context(platform="linux")
    assert context.dialect.source_ref_type == "antigravity_hook"

    module = ModuleType("src.harness.user_plugin.installer_antigravity")
    installer = object()
    module.AntigravityInstallation = lambda: installer
    monkeypatch.setitem(sys.modules, module.__name__, module)
    assert adapter.installation() is installer


def test_real_native_session_denies_explicitly_banned_write_after_followup(tmp_path: Path) -> None:
    adapter = AntigravityHostAdapter()
    bridge = adapter.create_bridge()
    cfg = PluginConfig(state_dir=str(tmp_path), semantic_mode_preference="local_only")
    policy = resolve_policy(cfg, environ={})
    capabilities = adapter.capabilities.to_native_binding_dict()
    binding = Binding(
        scope=(adapter.host_id, "run", _CONVERSATION, "main", 1),
        version="v04-test-1",
        arm=policy.arm,
        revision=POLICY_REVISION,
        semantic=policy.semantic_runtime,
        ledger=TrajectoryLedger(task_id="task", harness=adapter.host_id, model_id="gemini-flash"),
        audit_path=tmp_path / "audit.jsonl",
        path_platform="windows",
        user_plugin_mode=True,
        capabilities=frozenset(name for name, enabled in capabilities.items() if enabled),
        policy_config=policy.policy_config,
    )
    session = open_session(binding, adapter.graph_context())
    assert isinstance(session, NativeSession)
    for num in (0, 0, 1, 2):
        prompt = _event(adapter, "PreInvocation", invocationNum=num, initialNumSteps=10)
        assert adapter.render(prompt, bridge.handle_bound(session, prompt)) == HookResponse()

    for name in ("write_mystery", "write_file"):
        event = _event(
            adapter,
            "PreToolUse",
            stepIdx=21,
            toolCall={"id": name, "name": name, "args": {"Path": "calc.py", "Content": "new"}},
        )
        decision = bridge.handle_bound(session, event)
        response = adapter.render(event, decision)
        if name == "write_file":
            assert decision.subtype == "E.2" and response.blocked
            assert response.payload == {"decision": "deny", "reason": decision.agent_text}
            assert response.payload["reason"] and response.delivery_ids == decision.delivery_ids
        else:
            assert response == HookResponse()


def _transcript(home: Path, directory: str) -> Path:
    path = (
        home
        / ".gemini"
        / directory
        / "brain"
        / _CONVERSATION
        / ".system_generated"
        / "logs"
        / "transcript.jsonl"
    )
    path.parent.mkdir(parents=True)
    return path


def _planner(step: int, **changes: Any) -> bytes:
    record = {
        "type": "PLANNER_RESPONSE",
        "source": "MODEL",
        "status": "DONE",
        "step_index": step,
        "model": "gemini-flash",
        "input_tokens": 10,
        "cache_read_tokens": 2,
        "output_tokens": 3,
        **changes,
    }
    return (json.dumps(record) + "\n").encode()


@pytest.mark.parametrize(("directory", "surface"), _SURFACES)
def test_usage_discovers_all_surfaces_and_validates_explicit_precedence(
    tmp_path: Path, directory: str, surface: str
) -> None:
    reader = AntigravityUsageReader()
    path = _transcript(tmp_path, directory)
    path.write_bytes(_planner(1))
    assert reader.discover_logs(
        conversation_id=_CONVERSATION, home=tmp_path, transcript_path=path.parent
    ) == (path,)
    assert reader.discover_logs(
        conversation_id=_CONVERSATION, home=tmp_path, transcript_path=path.parent / "absent"
    ) == (path,)
    assert reader.discover_logs(home=tmp_path) == (path,)
    snapshot = reader.extract_usage(conversation_id=_CONVERSATION, home=tmp_path)
    assert snapshot.surface == surface and snapshot.source_path == str(path)
    assert snapshot.usage_coverage == "full" and snapshot.measurement_kind == "measured"
    alternate = tmp_path / "explicit.jsonl"
    alternate.write_bytes(_planner(1, input_tokens=30))
    snapshot = reader.extract_usage(
        conversation_id=_CONVERSATION, transcript_path=alternate, home=tmp_path
    )
    assert snapshot.input_tokens == 30 and snapshot.source_path == str(alternate)


def test_usage_revisions_replace_prior_model_and_counts_across_incremental_reads(
    tmp_path: Path,
) -> None:
    path = _transcript(tmp_path, "antigravity-cli")
    path.write_bytes(_planner(1) + _planner(2, input_tokens=15, thinking="text" * 1000))
    reader = AntigravityUsageReader()

    def extract():
        return reader.extract_usage(conversation_id=_CONVERSATION, transcript_path=path)

    original = extract()
    assert (
        original.input_tokens == 25
        and original.events_parsed == 2
        and original.reasoning_tokens == 0
    )
    revision = _planner(
        1,
        model="gemini-pro",
        input_tokens=20,
        cache_read_tokens=7,
        output_tokens=8,
        cache_write_tokens=9,
        reasoning_tokens=4,
    )
    with path.open("ab") as stream:
        stream.write(revision[:-12])
    assert extract() == original
    with path.open("ab") as stream:
        stream.write(revision[-12:])
        stream.write(b'{"type":"USER_INPUT","input_tokens":999}\n')
        stream.write(b'{"truncated":\n')
    revised = extract()
    assert (revised.input_tokens, revised.cache_read_tokens, revised.output_tokens) == (35, 9, 11)
    assert (revised.cache_write_tokens, revised.reasoning_tokens, revised.events_parsed) == (
        9,
        4,
        2,
    )
    assert revised.model_id is None and revised.pricing_confidence == "exact"
    assert revised.per_model_usage["gemini-flash"] == {
        "input_tokens": 15,
        "cache_read_tokens": 2,
        "output_tokens": 3,
        "cache_write_tokens": 0,
        "reasoning_tokens": 0,
    }
    assert revised.per_model_usage["gemini-pro"]["input_tokens"] == 20
    assert extract() == revised


@pytest.mark.parametrize("invalid_token", [None, True, "10", -1, 1.5, float("nan"), float("inf")])
def test_invalid_required_tokens_and_auto_do_not_form_priceable_buckets(
    tmp_path: Path, invalid_token: Any
) -> None:
    path = _transcript(tmp_path, "antigravity")
    path.write_bytes(
        _planner(1)
        + _planner(1, input_tokens=invalid_token)
        + _planner(2, model="auto")
        + _planner(3, model="gemini-pro", input_tokens=12.0, reasoning_tokens=None)
    )
    snapshot = AntigravityUsageReader().extract_usage(
        conversation_id=_CONVERSATION, transcript_path=path
    )
    assert snapshot.usage_coverage == "partial" and snapshot.measurement_kind == "measured"
    assert snapshot.pricing_confidence == "unknown" and snapshot.model_id is None
    assert (
        snapshot.input_tokens == 22
        and snapshot.events_parsed == 2
        and snapshot.reasoning_tokens == 0
    )
    assert list(snapshot.per_model_usage) == ["gemini-pro"]
    assert snapshot.per_model_usage["gemini-pro"]["input_tokens"] == 12


def test_optional_model_and_index_and_missing_usage(tmp_path: Path) -> None:
    path = _transcript(tmp_path, "antigravity-ide")
    reader = AntigravityUsageReader()
    missing = reader.extract_usage(conversation_id=_CONVERSATION, home=tmp_path)
    assert missing.usage_coverage == "missing" and missing.measurement_kind == "unavailable"
    path.write_bytes(_planner(1, step_index=None) + _planner(2, output_tokens=None))
    partial = reader.extract_usage(conversation_id=_CONVERSATION, home=tmp_path)
    assert partial.usage_coverage == "partial" and partial.measurement_kind == "unavailable"
    with path.open("ab") as stream:
        stream.write(_planner(3, model=None))
    unpriced = reader.extract_usage(conversation_id=_CONVERSATION, home=tmp_path)
    assert unpriced.usage_coverage == "partial" and unpriced.measurement_kind == "measured"
    assert (
        unpriced.events_parsed == 1
        and unpriced.model_id is None
        and unpriced.pricing_confidence == "unknown"
    )


def test_baseline_offsets_and_log_shrink_rotation_and_regrowth(tmp_path: Path) -> None:
    path = _transcript(tmp_path, "antigravity-cli")
    first = _planner(1, thinking="baseline" * 100)
    path.write_bytes(first + _planner(2, input_tokens=15))
    reader = AntigravityUsageReader()

    def extract(offset: int):
        return reader.extract_usage(
            conversation_id=_CONVERSATION,
            transcript_path=path,
            baseline_offsets={str(path): offset},
        )

    assert extract(len(first)).input_tokens == 15
    assert extract(len(first) - 3).input_tokens == 15
    path.write_bytes(_planner(3, input_tokens=32))
    assert extract(len(first) - 3).input_tokens == 32
    replacement = path.with_suffix(".rotated")
    replacement.write_bytes(_planner(4, input_tokens=45, thinking="replacement" * 100))
    replacement.replace(path)
    assert extract(len(first) - 3).input_tokens == 45
    path.write_bytes(_planner(5, input_tokens=56, thinking="in-place rewrite" * 200))
    regrown = extract(len(first) - 3)
    assert regrown.input_tokens == 56 and regrown.events_parsed == 1


def test_complete_unterminated_record_remains_replaceable_until_newline(tmp_path: Path) -> None:
    path = _transcript(tmp_path, "antigravity-cli")
    reader = AntigravityUsageReader()
    path.write_bytes(_planner(1) + _planner(1, input_tokens=40).rstrip(b"\n"))

    def extract():
        return reader.extract_usage(conversation_id=_CONVERSATION, transcript_path=path)

    assert extract().input_tokens == 40
    with path.open("ab") as stream:
        stream.write(b" broken\n")
    assert extract().input_tokens == 10
    with path.open("ab") as stream:
        stream.write(_planner(1, input_tokens=55))
    assert extract().input_tokens == 55


def test_mirrored_logs_deduplicate_steps_with_cli_precedence(tmp_path: Path) -> None:
    cli = _transcript(tmp_path, "antigravity-cli")
    app = _transcript(tmp_path, "antigravity")
    cli.write_bytes(_planner(1, input_tokens=14))
    app.write_bytes(_planner(1, input_tokens=16) + _planner(2, input_tokens=20))
    snapshot = AntigravityUsageReader().extract_usage(conversation_id=_CONVERSATION, home=tmp_path)
    assert snapshot.input_tokens == 34 and snapshot.events_parsed == 2 and snapshot.surface == "cli"


@pytest.mark.parametrize(
    ("native", "canonical", "raw", "expected"),
    [
        (
            "write_to_file",
            "file_write",
            {"TargetFile": "src/app.py", "CodeContent": "print(1)\n"},
            {"path": "src/app.py", "content": "print(1)\n"},
        ),
        (
            "replace_file_content",
            "file_edit",
            {
                "TargetFile": "src/app.py",
                "TargetContent": "old()",
                "ReplacementContent": "new()",
            },
            {"path": "src/app.py", "edits": [{"target": "old()", "replacement": "new()"}]},
        ),
        (
            "grep_search",
            "search",
            {"SearchPath": "src", "Query": "def main"},
            {"path": "src", "pattern": "def main"},
        ),
        (
            "find_by_name",
            "glob",
            {"SearchDirectory": "src/pkg", "Pattern": "*.py"},
            {"path": "src/pkg", "pattern": "*.py"},
        ),
        (
            "list_dir",
            "glob",
            {"DirectoryPath": "src/pkg"},
            {"path": "src/pkg"},
        ),
        (
            "run_command",
            "shell",
            {"CommandLine": "pytest -q", "Cwd": "/repo/sub"},
            {"command": "pytest -q", "cwd": "/repo/sub"},
        ),
    ],
)
def test_ide_tool_argument_names_extracted_cleanly(
    native: str, canonical: str, raw: dict[str, Any], expected: dict[str, Any]
) -> None:
    event = _event(
        AntigravityHostAdapter(),
        "PreToolUse",
        toolCall={"name": native, "id": "ide-call-1", "args": raw},
    )
    assert event.canonical_tool_name == canonical
    assert event.arguments == expected


def test_seen_turns_is_bounded_and_observe_does_not_queue() -> None:
    from src.harness.user_plugin.hosts import antigravity as agy_mod

    adapter = AntigravityHostAdapter()
    for step in range(agy_mod._MAX_SEEN_TURNS + 25):
        _event(
            adapter,
            "PreInvocation",
            invocationNum=0,
            initialNumSteps=step,
            lastUserInput=f"prompt-{step}",
        )
    assert len(adapter._seen_turns) == agy_mod._MAX_SEEN_TURNS

    post = _event(adapter, "PostToolUse", toolCall={"name": "read_file", "id": "r1"})
    decision = CoreDecision(action="inject_context", context="Observe note", delivery_ids=("d1",))
    # allow_queue=False (observe mode) must not enqueue into _pending.
    assert adapter.render(post, decision, allow_queue=False) == HookResponse()
    assert adapter.pop_pending_injection(_CONVERSATION) is None

    # Active queue can be cleared via clear_pending.
    adapter.render(post, decision, allow_queue=True)
    adapter.clear_pending(_CONVERSATION)
    assert adapter.pop_pending_injection(_CONVERSATION) is None


def test_normalized_bridge_preserves_non_string_tool_output_dicts(tmp_path: Path) -> None:
    cfg = PluginConfig(state_dir=str(tmp_path), semantic_mode_preference="local_only")
    policy = resolve_policy(cfg, environ={})
    bridge = NormalizedBridge(host="cursor")
    ledger = TrajectoryLedger(task_id="cursor-dict", harness="cursor", model_id="local-only")
    binding = Binding(
        scope=("cursor", "r", "cursor-dict", "main", 1),
        version="user-plugin",
        arm=policy.arm,
        revision=POLICY_REVISION,
        semantic=policy.semantic_runtime,
        ledger=ledger,
        audit_path=tmp_path / "audit.jsonl",
        path_platform="posix",
        user_plugin_mode=True,
        capabilities=frozenset(),
        policy_config=policy.policy_config,
    )
    session = open_session(binding, AntigravityHostAdapter().graph_context("posix"))
    captured: list[Any] = []
    orig_post = session.post

    def spy_post(*args: Any, **kwargs: Any) -> Any:
        captured.append(kwargs["event"])
        return orig_post(*args, **kwargs)

    session.post = spy_post  # type: ignore[method-assign]
    pre_event = NormalizedEvent(
        host="cursor",
        surface="ide",
        event_type="tool_pre",
        event_id="ev-pre",
        conversation_id="cursor-dict",
        root_session_id="cursor-dict",
        tool_call_id="c1",
        native_tool_name="Read",
        canonical_tool_name="file_read",
        arguments={"path": "a.py"},
        raw_arguments={"path": "a.py"},
        native_event_name="preToolUse",
    )
    post_event = NormalizedEvent(
        host="cursor",
        surface="ide",
        event_type="tool_post",
        event_id="ev-post",
        conversation_id="cursor-dict",
        root_session_id="cursor-dict",
        tool_call_id="c1",
        native_tool_name="Read",
        canonical_tool_name="file_read",
        arguments={"path": "a.py"},
        raw_arguments={"path": "a.py"},
        tool_output={"lines": ["x = 1", "y = 2"], "ok": True},
        tool_succeeded=True,
        native_event_name="postToolUse",
    )
    bridge.handle_bound(session, pre_event, facts={"cwd": str(tmp_path)})
    bridge.handle_bound(session, post_event, facts={"cwd": str(tmp_path)})
    from src.engine.modeling.graph.events import get_field_status

    assert len(captured) == 1
    assert captured[0].content == '{"lines": ["x = 1", "y = 2"], "ok": true}'
    assert captured[0].result_status == "complete"
    assert get_field_status(captured[0], "content") != "missing"
    session.finish(summarize_usage=False)


def test_write_file_append_and_run_command_is_daemon_normalization() -> None:
    adapter = AntigravityHostAdapter()
    write_ev = _event(
        adapter,
        "PreToolUse",
        toolCall={
            "id": "w-append",
            "name": "write_file",
            "args": {"Path": "/repo/log.txt", "Content": "line\n", "Append": True},
        },
    )
    assert write_ev.arguments["path"] == "/repo/log.txt"
    assert write_ev.arguments["content"] == "line\n"
    assert write_ev.arguments["append"] is True

    daemon_ev = _event(
        adapter,
        "PostToolUse",
        toolCall={
            "id": "cmd-daemon",
            "name": "run_command",
            "args": {"CommandLine": "npm run dev", "WaitMsBeforeAsync": 5000, "IsDaemon": True},
        },
    )
    assert daemon_ev.arguments["background"] is True
    evidence = adapter.extract_evidence(daemon_ev)
    assert evidence is not None
    assert evidence.is_async_pending is True
