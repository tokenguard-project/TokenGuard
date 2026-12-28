"""Product host contracts and normalized dispatch through the V30 engine."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args
from unittest.mock import Mock

import pytest

from src.engine.agent_adapters.harness_identity import (
    EXPERIMENT_LOCKED_HARNESS_VERSIONS,
    USER_PLUGIN_SUPPORTED_HOSTS,
    canonical_user_plugin_host,
    supports_experiment_harness_version,
    supports_user_plugin_version,
)
from src.engine.agent_adapters.native_session import Binding, NativeSession, open_session
from src.engine.agent_adapters.normalized_bridge import NormalizedBridge, normalized_graph_context
from src.engine.agent_adapters.normalized_event import NormalizedEvent, NormalizedEventType
from src.engine.detection.redundancy.online_governor import GovernanceAuditRecord, GovernanceDecision
from src.engine.detection.redundancy.online_policy import (
    BehaviorMajorClass,
    InterventionAction,
    OnlineDeliveryPayload,
)
from src.engine.detection.redundancy.online_runtime import POLICY_REVISION
from src.engine.modeling.graph.events import get_field_status
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
from src.harness.user_plugin.config import PluginConfig
from src.harness.user_plugin.host_contracts import (
    CoreDecision,
    DecisionAction,
    DeliverySurface,
    HookResponse,
    HostAdapter,
    HostInstallation,
    HostInstallStatus,
    HostUsageSnapshot,
    MeasurementKind,
    UsageCoverage,
    UsageReader,
    neutral_hook_response,
)
from src.harness.user_plugin.host_metadata import get_host_metadata
from src.harness.user_plugin.policy import LOCAL_ONLY_V30_PRESET, resolve_policy


def test_host_contract_defaults_and_literal_values() -> None:
    decision = CoreDecision()
    assert decision.action == "neutral"
    assert decision.agent_text is decision.user_text is decision.context is None
    assert decision.subtype is decision.reason_code is decision.updated_arguments is None
    assert decision.delivery_ids == ()
    assert decision.metadata == {}
    assert decision.metadata is not CoreDecision().metadata

    response = neutral_hook_response()
    assert response == HookResponse()
    assert response.payload == {}
    assert response.payload is not neutral_hook_response().payload
    assert response.exit_code == 0 and response.delivery_surface == "none"
    assert response.is_neutral and not response.blocked and not response.injected
    assert response.delivery_ids == ()

    usage = HostUsageSnapshot("cursor", "conversation")
    assert usage.surface == "cli" and usage.model_id is None
    assert usage.usage_coverage == "missing" and usage.measurement_kind == "unavailable"
    assert usage.pricing_confidence == "unknown" and usage.source_path is None
    assert usage.per_model_usage == usage.metadata == {}
    assert usage.per_model_usage is not HostUsageSnapshot("cursor", "another").per_model_usage
    assert (
        usage.input_tokens, usage.output_tokens, usage.cache_read_tokens,
        usage.cache_write_tokens, usage.reasoning_tokens, usage.events_parsed,
    ) == (0, 0, 0, 0, 0, 0)

    install = HostInstallStatus("antigravity", detected=True, installed=False)
    assert install.detected and not install.installed and not install.healthy
    assert install.config_path is None and install.registration_kind == ""
    assert install.details == {} and install.errors == ()

    assert get_args(DecisionAction) == ("neutral", "deny_pre", "inject_context", "rewrite_input")
    assert get_args(DeliverySurface) == (
        "none", "stdout_json", "pre_invocation_inject", "post_tool_context", "bridge_guidance"
    )
    assert get_args(UsageCoverage) == ("full", "partial", "missing")
    assert get_args(MeasurementKind) == ("measured", "estimated", "unavailable")


@pytest.mark.parametrize(
    ("record", "name", "value"),
    [
        (CoreDecision(), "action", "deny_pre"),
        (HookResponse(), "exit_code", 2),
        (HostUsageSnapshot("cursor", "conversation"), "input_tokens", 42),
        (HostInstallStatus("cursor", False, False), "healthy", True),
    ],
)
def test_host_records_are_frozen(record: object, name: str, value: object) -> None:
    with pytest.raises(FrozenInstanceError):
        setattr(record, name, value)


def test_host_protocols_check_structural_members_at_runtime() -> None:
    reader = SimpleNamespace(
        host_id="cursor",
        discover_logs=lambda **_: (),
        extract_usage=lambda *, conversation_id: HostUsageSnapshot("cursor", conversation_id),
    )
    installer = SimpleNamespace(
        host_id="cursor",
        default_config_path=lambda home=None: (home or Path.home()) / ".cursor/hooks.json",
        detect=lambda home=None: True,
        install=lambda **_: {},
        uninstall=lambda **_: {},
        verify=lambda **_: HostInstallStatus("cursor", True, False),
    )
    metadata = get_host_metadata("cursor")
    adapter = SimpleNamespace(
        host_id="cursor",
        metadata=metadata,
        capabilities=metadata.capabilities,
        normalize=lambda _: None,
        graph_context=lambda platform="win32": normalized_graph_context("cursor", platform),
        create_bridge=lambda: NormalizedBridge(host="cursor"),
        extract_evidence=lambda _: None,
        render=lambda _event, _decision: neutral_hook_response(),
        receipt_surfaces=lambda _: (),
        usage_reader=lambda: reader,
        installation=lambda: installer,
    )
    assert isinstance(reader, UsageReader)
    assert isinstance(installer, HostInstallation)
    assert isinstance(adapter, HostAdapter)
    del reader.discover_logs
    del installer.verify
    del adapter.receipt_surfaces
    assert not isinstance(reader, UsageReader)
    assert not isinstance(installer, HostInstallation)
    assert not isinstance(adapter, HostAdapter)


def _local_binding(host: str, tmp_path: Path, *, version: str = "v04-test-1") -> Binding:
    cfg = PluginConfig(state_dir=str(tmp_path), semantic_mode_preference="local_only")
    policy = resolve_policy(cfg, environ={})
    assert policy.semantic_mode == "local_only"
    assert policy.policy_config.stage25_variant == LOCAL_ONLY_V30_PRESET
    capabilities = get_host_metadata(host).capabilities.to_native_binding_dict()
    return Binding(
        scope=(host, "run", "conversation", "main", 1),
        version=version,
        arm=policy.arm,
        revision=POLICY_REVISION,
        ledger=TrajectoryLedger(task_id="task", harness=host, model_id="local-only"),
        audit_path=tmp_path / "audit.jsonl",
        semantic=policy.semantic_runtime,
        capabilities=frozenset(name for name, enabled in capabilities.items() if enabled),
        path_platform="windows",
        policy_config=policy.policy_config,
        user_plugin_mode=True,
    )


def _event(
    host: str, event_type: NormalizedEventType, event_id: str, **changes: Any
) -> NormalizedEvent:
    return replace(
        NormalizedEvent(host, event_type, event_id, "conversation", "conversation"),
        cwd="C:/project",
        **changes,
    )


@pytest.mark.parametrize(
    ("host", "read_tool", "write_tool", "output"),
    [("antigravity", "read_file", "write_file", None), ("cursor", "Read", "Write", "answer = 1\n")],
)
def test_normalized_bridge_runs_real_local_v30_session(
    host: str, read_tool: str, write_tool: str, output: str | None,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = open_session(_local_binding(host, tmp_path), normalized_graph_context(host))
    bridge = NormalizedBridge(host=host, tool_name_map={read_tool: "file_read"})
    boundary = Mock(wraps=session.boundary)
    post = Mock(wraps=session.post)
    monkeypatch.setattr(session, "boundary", boundary)
    monkeypatch.setattr(session, "post", post)

    prompt = _event(host, "user_prompt", "prompt-1", is_trusted_human_input=True,
                    user_prompt="Inspect calc.py and report what it does.")
    assert bridge.handle_bound(session, prompt) == CoreDecision()
    assert boundary.call_args.kwargs["kind"] == "user"
    read = _event(
        host, "tool_pre", "pre-1", tool_call_id="call-1", native_tool_name=read_tool,
        arguments={"path": "calc.py"}, raw_arguments={"native-path-key": "calc.py"},
    )
    assert bridge.handle_bound(session, read) == CoreDecision()
    result = replace(read, event_type="tool_post", event_id="post-1",
                     tool_succeeded=True, tool_output=output)
    assert bridge.handle_bound(session, result) == CoreDecision()
    replay = post.call_args.kwargs["event"]
    assert replay.trace_id == session.session_id and replay.tool_name_raw == "Read"
    assert replay.status == "success" and replay.content == output
    assert replay.result_status == ("unknown" if output is None else "complete")
    assert post.call_args.kwargs["turn"] == "prompt-1"
    assert post.call_args.kwargs["facts"] == {"call_succeeded": True}
    assert bridge.handle_bound(session, _event(host, "turn_end", "end-1")) == CoreDecision()

    ban = _event(host, "user_prompt", "prompt-2", is_trusted_human_input=True,
                 user_prompt="Don't edit calc.py.")
    assert bridge.handle_bound(session, ban) == CoreDecision()
    assert bridge.handle_bound(session, prompt) == CoreDecision()  # Retry of an older event.
    write = _event(
        host, "tool_pre", "pre-2", tool_call_id="call-1", native_tool_name=write_tool,
        canonical_tool_name="file_write", arguments={"path": "calc.py", "content": "answer = 2\n"},
    )
    unknown = replace(write, event_id="unclassified", tool_call_id="unclassified",
                      canonical_tool_name="other")
    assert bridge.handle_bound(session, unknown) == CoreDecision()
    denial = bridge.handle_bound(session, write)
    assert denial.action == "deny_pre" and denial.subtype == "E.2"
    assert denial.agent_text and denial.user_text and denial.reason_code
    assert len(denial.delivery_ids) == 1 and denial.updated_arguments is None
    assert bridge.handle_bound(session, write) == denial
    assert bridge.handle_bound(session, _event(host, "turn_end", "end-2")) == CoreDecision()
    assert boundary.call_args.kwargs == {"turn": "prompt-2", "kind": "turn_end"}


@pytest.mark.parametrize(("alias", "host"), [("agy", "antigravity"), ("cursor", "cursor")])
def test_product_identity_opens_native_session_without_extending_experiment_locks(
    alias: str, host: str, tmp_path: Path
) -> None:
    assert canonical_user_plugin_host(alias) == canonical_user_plugin_host(host) == host
    binding = _local_binding(host, tmp_path)
    assert supports_user_plugin_version(alias, binding.version)
    assert not supports_user_plugin_version(alias, " ")
    assert not supports_experiment_harness_version(host, binding.version)
    assert host not in EXPERIMENT_LOCKED_HARNESS_VERSIONS
    context = normalized_graph_context(alias)
    session = open_session(binding, context)
    assert session.scope == binding.scope and session.version == binding.version
    with pytest.raises(ValueError, match="unknown_host_version"):
        open_session(replace(binding, user_plugin_mode=False), context)
    assert dict(EXPERIMENT_LOCKED_HARNESS_VERSIONS) == {
        "claude": frozenset({"2.1.335.0"}),
        "codex": frozenset({"0.160.0"}),
        "opencode": frozenset({"2.1.2"}),
        "dsh": frozenset({"0.2.3-alpha.3"}),
    }


@pytest.mark.parametrize("host", sorted(USER_PLUGIN_SUPPORTED_HOSTS))
@pytest.mark.parametrize(("platform", "path_platform"), [("win32", "windows"), ("linux", "posix")])
def test_normalized_graph_context_adapts_canonical_arguments(
    host: str, platform: str, path_platform: str
) -> None:
    context = normalized_graph_context(host, platform)
    assert context.dialect.source_ref_type == f"{host}_hook"
    assert context.scoped_action_key("conversation", "run", "main", "call") == "conversation:call"
    assert context.adapt_call is not None
    adapted = context.adapt_call(
        {"tool_name_raw": "delete_file", "arguments": {"path": "calc.py"}}, None
    )
    assert adapted.operation == "file_delete" and adapted.write_targets == ("calc.py",)
    assert adapted.path_platform == path_platform


@pytest.fixture
def cursor_session(tmp_path: Path) -> NativeSession:
    return open_session(_local_binding("cursor", tmp_path), normalized_graph_context("cursor"))


def test_bridge_lifecycle_scope_and_untrusted_prompt(
    cursor_session: NativeSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    bridge = NormalizedBridge(host="cursor")
    boundary = Mock(wraps=cursor_session.boundary)
    monkeypatch.setattr(cursor_session, "boundary", boundary)
    prompt = _event("cursor", "user_prompt", "prompt", user_prompt="Don't edit calc.py.")
    for event in (
        prompt,
        replace(prompt, is_trusted_human_input=True, user_prompt="   "),
        replace(prompt, event_type="session_start"),
        replace(prompt, event_type="subagent_start"),
        replace(prompt, event_type="subagent_stop"),
    ):
        assert bridge.handle_bound(cursor_session, event) == CoreDecision()
    boundary.assert_not_called()
    trusted = replace(prompt, is_trusted_human_input=True)
    for foreign in (
        replace(trusted, host="antigravity"), replace(trusted, conversation_id="foreign"),
        replace(trusted, actor_id="child"), replace(trusted, generation=2),
    ):
        with pytest.raises(ValueError, match="foreign_normalized_event"):
            bridge.handle_bound(cursor_session, foreign)
    boundary.assert_not_called()

    reply = _event("cursor", "assistant_reply", "reply", assistant_text="Don't edit calc.py.")
    assert bridge.handle_bound(cursor_session, reply) == CoreDecision()
    replay = boundary.call_args.kwargs["event"]
    assert boundary.call_args.kwargs["kind"] == "reply"
    assert replay.role == "assistant" and replay.visible_text == reply.assistant_text
    write = _event("cursor", "tool_pre", "write", canonical_tool_name="file_write",
                   arguments={"path": "calc.py", "content": "answer = 2\n"})
    assert bridge.handle_bound(cursor_session, write) == CoreDecision()
    assert bridge.handle_bound(cursor_session, _event("cursor", "context_reset", "reset")) == CoreDecision()
    assert boundary.call_args.kwargs["kind"] == "reset"
    assert boundary.call_args.kwargs["event"].kind == "context_reset"


def _native_decision(action: InterventionAction, message: str, delivery: str) -> GovernanceDecision:
    return GovernanceDecision(
        allow_execution=action is not InterventionAction.BLOCK_PRE,
        action=action,
        hit=None,
        balance=None,
        payload=OnlineDeliveryPayload(
            delivery, "conversation", None, "E.2", "E.2", BehaviorMajorClass.INTENT_DRIFT,
            action, message, POLICY_REVISION, "post",
        ),
        audit=GovernanceAuditRecord(
            delivery_id=delivery, session_id="conversation", turn_id="turn", call_id=None,
            stage="post", detected=True, policy_subtype="E.2", raw_subtype="E.2",
            policy_action=action.value, balance_decision=None,
            allow_execution=action is not InterventionAction.BLOCK_PRE, decided_at=0,
            reason_code="test_reason",
        ),
    )


def test_failure_projects_evidence_and_only_deliverable_post_guidance(
    cursor_session: NativeSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    guide = _native_decision(InterventionAction.GUIDE_POST, "First guidance.", "guide")
    post = Mock(return_value=[
        _native_decision(InterventionAction.OBSERVE_ONLY, "Ignore.", "observe"),
        _native_decision(InterventionAction.BLOCK_PRE, "Ignore.", "block"),
        guide, guide,
        _native_decision(InterventionAction.REMIND_POST, "Second guidance.", "reminder"),
    ])
    monkeypatch.setattr(cursor_session, "post", post)
    event = _event("cursor", "tool_failure", "failure", turn_id="turn",
                   tool_succeeded=True, tool_error="read failed", metadata={"output_truncated": True})
    decision = NormalizedBridge(host="cursor").handle_bound(cursor_session, event)
    assert decision == CoreDecision(
        action="inject_context", subtype="E.2", reason_code="test_reason",
        context="First guidance.\n\nSecond guidance.", delivery_ids=("guide", "reminder"),
    )
    replay = post.call_args.kwargs["event"]
    assert replay.kind == "tool_result" and replay.call_id is None
    assert replay.status == replay.result_status == "error" and replay.content == "read failed"
    assert replay.source_ref["partial"] is True
    assert get_field_status(replay, "content") is None
    assert post.call_args.kwargs["facts"] == {"call_succeeded": False}


@pytest.mark.parametrize(
    ("succeeded", "truncated", "status", "result_status"),
    [(None, False, "unknown", "unknown"), (True, True, "success", "partial")],
)
def test_post_preserves_unknown_outcomes_and_partial_output(
    cursor_session: NativeSession, monkeypatch: pytest.MonkeyPatch,
    succeeded: bool | None, truncated: bool, status: str, result_status: str,
) -> None:
    post = Mock(wraps=cursor_session.post)
    monkeypatch.setattr(cursor_session, "post", post)
    event = _event("cursor", "tool_post", "result", tool_output="visible output",
                   tool_succeeded=succeeded, metadata={"output_truncated": truncated})
    assert NormalizedBridge(host="cursor").handle_bound(cursor_session, event) == CoreDecision()
    replay = post.call_args.kwargs["event"]
    assert (replay.status, replay.result_status) == (status, result_status)
    assert post.call_args.kwargs["facts"] == {"call_succeeded": succeeded}


def test_tool_pre_forwards_native_context_guidance(
    cursor_session: NativeSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    pre = Mock(return_value=_native_decision(InterventionAction.GUIDE_POST, "Guidance.", "guide"))
    monkeypatch.setattr(cursor_session, "pre", pre)
    event = _event(
        "cursor", "tool_pre", "pre", turn_id="explicit-turn", native_tool_name="Shell",
        tool_call_id="shell-1", canonical_tool_name="shell", arguments={"command": "git status"},
    )
    assert NormalizedBridge(host="cursor").handle_bound(cursor_session, event) == CoreDecision(
        action="inject_context", subtype="E.2", reason_code="test_reason",
        context="Guidance.", delivery_ids=("guide",),
    )
    pre_args = pre.call_args.kwargs
    assert pre_args["turn"] == "explicit-turn" and pre_args["attempt"] == "pre"
    assert pre_args["call"].arguments == pre_args["event"].arguments == {"command": "git status"}
