"""Tests for the TokenGuard user-plugin dual-mode policy and observe wrapper."""

from __future__ import annotations

import json
import socket
import time
import urllib.request
from pathlib import Path
from typing import Any

import pytest

import src.harness.user_plugin.policy as user_plugin_policy
from src.engine.agent_adapters.claude_online import ClaudeOnlineHookBridge
from src.engine.agent_adapters.codex import CodexOnlineHookBridge
from src.engine.agent_adapters.dsh import DshOnlineBridge
from src.engine.detection.redundancy.online_policy import (
    AblationArm,
    InterventionAction,
)
from src.engine.detection.redundancy.online_runtime import (
    F6_MODEL_ID,
    INTENT_MODEL_ID,
    POLICY_REVISION,
    SemanticRuntime,
)
from src.harness.user_plugin.config import PluginConfig
from src.harness.user_plugin.observation import (
    ObserveModeAdapter,
    enforce_condition_boundary,
    neutral_wire_body,
    neutral_wire_envelope,
    sanitize_active_response,
)
from src.harness.user_plugin.policy import (
    FULL_PRESET,
    LOCAL_ONLY_PRESET,
    LOCAL_ONLY_V29_PRESET,
    LOCAL_ONLY_V30_PRESET,
    V29_PRESET,
    V30_PRESET,
    build_user_plugin_binding,
    build_user_plugin_session,
    host_capabilities_for,
    resolve_policy,
)


def _cfg(tmp_path: Path, **overrides: Any) -> PluginConfig:
    base: dict[str, Any] = {
        "state_dir": str(tmp_path / "state"),
        "api_key": None,
        "api_key_env": "TOKENGUARD_TEST_MISSING_KEY",
    }
    base.update(overrides)
    return PluginConfig(**base)


# ---------------------------------------------------------------------------
# 1. Keyless local_only resolution
# ---------------------------------------------------------------------------


def test_local_only_resolution_is_keyless_and_needs_no_semantic_tier(
    tmp_path: Path,
) -> None:
    cfg = _cfg(tmp_path)
    resolution = resolve_policy(cfg, environ={})

    assert resolution.semantic_mode == "local_only"
    assert resolution.effective_preset == LOCAL_ONLY_PRESET
    assert resolution.effective_preset == LOCAL_ONLY_V30_PRESET
    assert resolution.effective_preset == "RQ5-V30-LOCAL"
    assert resolution.requested_preset == FULL_PRESET == V30_PRESET
    assert resolution.resolved_base_preset == V30_PRESET
    assert resolution.arm == AblationArm.NO_INTENT
    policy = resolution.policy_config
    assert policy.ablation_arm == AblationArm.NO_INTENT
    assert policy.staged_enable_semantic is False
    assert policy.enable_f6_online is False
    assert policy.enable_f6_online_llm is False
    assert policy.enable_exploration_drift_semantic is False
    assert policy.max_intent_llm_calls_per_run == 0
    assert policy.verified_feedback is True
    assert policy.focused_feedback is True
    assert policy.balance_quality_gate is True
    assert policy.checklist_guided is True
    assert resolution.key_configured is False
    assert bool(resolution.policy_digest)
    assert resolution.semantic_runtime.intent_provider is None
    assert resolution.semantic_runtime.f6_client is None
    assert resolution.semantic_runtime.revision == POLICY_REVISION


def test_explicit_local_only_presets_keep_their_version_labels(tmp_path: Path) -> None:
    for requested, base, label in (
        (V29_PRESET, V29_PRESET, LOCAL_ONLY_V29_PRESET),
        ("w1_mature_v29", V29_PRESET, LOCAL_ONLY_V29_PRESET),
        (V30_PRESET, V30_PRESET, LOCAL_ONLY_PRESET),
    ):
        cfg = _cfg(tmp_path, preset=requested, semantic_mode_preference="local_only")
        resolution = resolve_policy(cfg, environ={})

        assert resolution.requested_preset == requested
        assert resolution.resolved_base_preset == base
        assert (
            resolution.effective_preset
            == resolution.policy_config.stage25_variant
            == label
        )


def test_default_preset_does_not_swallow_internal_v30_key_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    build_policy = user_plugin_policy.build_stage25_policy
    error = KeyError("internal_v30_policy_key")

    def build_with_v30_error(preset: str) -> Any:
        if preset == V30_PRESET:
            raise error
        return build_policy(preset)

    monkeypatch.setattr(
        user_plugin_policy, "build_stage25_policy", build_with_v30_error
    )

    with pytest.raises(KeyError) as caught:
        resolve_policy(_cfg(tmp_path, preset=FULL_PRESET), environ={})

    assert caught.value is error


# ---------------------------------------------------------------------------
# 2. Real sessions across all three hosts with no key and no network
# ---------------------------------------------------------------------------


def _forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("network call forbidden")

    monkeypatch.setattr(urllib.request, "urlopen", _fail)
    monkeypatch.setattr(socket, "create_connection", _fail)


def _claude_payload(
    name: str, session_id: str, cwd: str, file_path: str, call_id: str, *, output: bool
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "hook_event_name": name,
        "session_id": session_id,
        "turn_id": "turn-1",
        "cwd": cwd,
        "tool_name": "Read",
        "tool_input": {"file_path": file_path},
        "tool_use_id": call_id,
    }
    if output:
        payload["tool_response"] = {"content": "a\n"}
    return payload


def _codex_payload(
    name: str, session_id: str, cwd: str, file_path: str, call_id: str, *, output: bool
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "hook_event_name": name,
        "session_id": session_id,
        "turn_id": "turn-1",
        "cwd": cwd,
        "tool_name": "read_file",
        "tool_input": {"path": file_path},
        "tool_use_id": call_id,
    }
    if output:
        payload["tool_response"] = {"stdout": "line\n" * 10}
    return payload


def _dsh_payload(
    name: str,
    session_id: str,
    run_id: str,
    actor_id: str,
    cwd: str,
    file_path: str,
    call_id: str,
    *,
    output: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "event": name,
        "session_id": session_id,
        "run_id": run_id,
        "turn_id": "turn-1",
        "cwd": cwd,
        "call_id": call_id,
        "attempt_id": call_id,
        "agent_id": actor_id,
        "generation": 0,
        "tool_name": "read",
        "tool_input": {"path": file_path},
        "is_final_deliverable": False,
    }
    if output:
        payload["is_error"] = False
        payload["tool_output"] = {"content": "line\n" * 10}
    return payload


def test_real_sessions_all_hosts_keyless_no_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _forbid_network(monkeypatch)
    assert host_capabilities_for("dsh") == DshOnlineBridge().runtime_capabilities
    assert "in_flight_cancel" not in host_capabilities_for("dsh")

    target = tmp_path / "a.py"
    target.write_text("a\n", encoding="utf-8")
    cwd = str(tmp_path)
    hosts = (
        ("claude", "2.1.335.0", "claude-actor"),
        ("codex", "0.160.0", "codex-actor"),
        ("dsh", "0.2.3-alpha.3", "dsh-agent"),
    )
    for host, version, actor_id in hosts:
        cfg = _cfg(
            tmp_path / host,
            rq5={"task_id": f"user-plugin-{host}"},
        )
        run_id = f"{host}-run"
        session_id = f"{host}-session"
        session, resolution = build_user_plugin_session(
            cfg,
            host=host,
            run_id=run_id,
            session_id=session_id,
            actor_id=actor_id,
            generation=0,
            harness_version=version,
            audit_path=None,
            environ={},
        )
        assert session.binding.user_plugin_mode is True
        assert resolution.semantic_mode == "local_only"

        if host == "claude":
            bridge = ClaudeOnlineHookBridge()
            pre = {
                "kind": "hook",
                "payload": _claude_payload(
                    "PreToolUse", session_id, cwd, str(target), "call-1", output=False
                ),
                "session_id": session_id,
            }
            post = {
                "kind": "hook",
                "payload": _claude_payload(
                    "PostToolUse", session_id, cwd, str(target), "call-1", output=True
                ),
                "session_id": session_id,
            }
            bridge.handle_bound(session, pre)
            bridge.handle_bound(session, post)
        elif host == "codex":
            bridge = CodexOnlineHookBridge()
            pre = {
                "payload": _codex_payload(
                    "PreToolUse", session_id, cwd, str(target), "call-1", output=False
                )
            }
            post = {
                "payload": _codex_payload(
                    "PostToolUse", session_id, cwd, str(target), "call-1", output=True
                )
            }
            bridge.handle_bound(session, pre)
            bridge.handle_bound(session, post)
        else:
            bridge = DshOnlineBridge()
            pre = _dsh_payload(
                "tools/pre-execute",
                session_id,
                run_id,
                actor_id,
                cwd,
                str(target),
                "call-1",
                output=False,
            )
            post = _dsh_payload(
                "tools/result",
                session_id,
                run_id,
                actor_id,
                cwd,
                str(target),
                "call-1",
                output=True,
            )
            bridge.handle_bound(session, pre)
            bridge.handle_bound(session, post)

        session.finish()
        assert bool(resolution.policy_digest)


# ---------------------------------------------------------------------------
# 3. Future / unseen host versions preserve the real version
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("host", "version"),
    [
        ("claude", "9.9.9"),
        ("codex", "0.160.0"),
        ("dsh", "0.2.3-alpha.3"),
        ("codex", "9.1.0"),
        ("dsh", "9.0.0-beta.1"),
    ],
)
def test_future_versions_succeed_and_preserve_version(
    tmp_path: Path, host: str, version: str
) -> None:
    cfg = _cfg(tmp_path / f"{host}-{version}")
    session, _resolution = build_user_plugin_session(
        cfg,
        host=host,
        run_id="run-1",
        session_id="session-1",
        actor_id="actor-1",
        generation=0,
        harness_version=version,
        audit_path=None,
        environ={},
    )
    assert session.version == version
    assert session.binding.user_plugin_mode is True


# ---------------------------------------------------------------------------
# 4. Keyed full mode + bounded-timeout fail-open wrappers
# ---------------------------------------------------------------------------


class _SlowF6Client:
    def __init__(self) -> None:
        self.transport = object()

    def verify_json(
        self, prompt: str, parse: Any = None, *, reasoning: bool = True, **kwargs: Any
    ) -> Any:
        time.sleep(2.0)
        return {"verdict": "NO"}


class _FailingIntentProvider:
    is_available = True

    def __init__(self) -> None:
        self.transport = object()

    def derive_intent_checklists(self, records: Any) -> Any:
        raise RuntimeError("boom")


def _full_runtime_factory() -> Any:
    def _factory(
        cfg: PluginConfig, api_key: str, timeout_s: float
    ) -> SemanticRuntime:
        assert api_key == "sk-test-fake"
        return SemanticRuntime(
            intent_provider=_FailingIntentProvider(),
            f6_client=_SlowF6Client(),
            intent_model=INTENT_MODEL_ID,
            f6_model=F6_MODEL_ID,
            revision=POLICY_REVISION,
            deadline=lambda: time.monotonic() + 3600.0,
            emit=lambda _row: None,
            next_id=lambda: "up_test",
            test_only=False,
        )

    return _factory


def test_full_mode_bounded_timeout_fail_open(tmp_path: Path) -> None:
    environ = {"TOKENGUARD_TEST_KEY": "sk-test-fake"}
    cfg = PluginConfig(
        state_dir=str(tmp_path / "state"),
        api_key_env="TOKENGUARD_TEST_KEY",
        semantic_timeout_ms=100,
    )
    resolution = resolve_policy(
        cfg, environ=environ, semantic_factory=_full_runtime_factory()
    )

    assert resolution.semantic_mode == "full"
    assert resolution.effective_preset == V30_PRESET
    assert resolution.requested_preset == FULL_PRESET
    assert resolution.resolved_base_preset == V30_PRESET
    assert resolution.arm == AblationArm.FULL
    assert resolution.key_configured is True
    assert bool(resolution.policy_digest)

    f6_client = resolution.semantic_runtime.f6_client
    started = time.monotonic()
    result = f6_client.verify_json("-secret-prompt-", reasoning=False)
    elapsed = time.monotonic() - started
    assert result is None
    assert elapsed < 1.0
    assert f6_client.errors, "timeout must be recorded"
    timeout_entry = f6_client.errors[-1]
    assert timeout_entry["kind"] == "timeout"
    assert timeout_entry["method"] == "verify_json"
    assert timeout_entry["timeout_s"] == pytest.approx(0.1)
    assert "-secret-prompt-" not in json.dumps(f6_client.errors)

    intent_provider = resolution.semantic_runtime.intent_provider
    response = intent_provider.derive_intent_checklists([])
    assert response.error_kind == "error"
    assert response.content is None
    assert intent_provider.errors, "error must be recorded"
    error_entry = intent_provider.errors[-1]
    assert error_entry["kind"] == "error"
    assert error_entry["method"] == "derive_intent_checklists"
    assert error_entry["exc_type"] == "RuntimeError"

    # The mocked semantic factory also builds a real session cleanly.
    session, session_resolution = build_user_plugin_session(
        cfg,
        host="claude",
        run_id="run-full",
        session_id="session-full",
        actor_id="actor-full",
        generation=0,
        harness_version="9.9.9",
        audit_path=None,
        environ=environ,
        semantic_factory=_full_runtime_factory(),
    )
    assert session.binding.user_plugin_mode is True
    assert session_resolution.semantic_mode == "full"
    assert session_resolution.effective_preset == V30_PRESET
    assert session_resolution.requested_preset == FULL_PRESET
    assert session_resolution.resolved_base_preset == V30_PRESET
    assert bool(session_resolution.policy_digest)


def test_v30_local_only_and_normalized_preset_keep_a1_observe_only(
    tmp_path: Path,
) -> None:
    # Default config resolves directly to V30 and keeps A.1 = OBSERVE_ONLY in local_only.
    local_cfg = _cfg(tmp_path / "local", mode="active")
    local_res = resolve_policy(local_cfg, environ={})
    assert local_res.semantic_mode == "local_only"
    assert local_res.effective_preset == LOCAL_ONLY_PRESET == LOCAL_ONLY_V30_PRESET
    assert local_res.requested_preset == FULL_PRESET == V30_PRESET
    assert local_res.resolved_base_preset == V30_PRESET
    assert (
        local_res.policy_config.subtype_actions["A.1"]
        == InterventionAction.OBSERVE_ONLY
    )

    # Normalized underscore/lowercase V30 preset keeps A.1 = OBSERVE_ONLY in local_only.
    norm_local_cfg = _cfg(
        tmp_path / "norm-local",
        preset="w1_mature_v30",
        mode="active",
    )
    norm_local_res = resolve_policy(norm_local_cfg, environ={})
    assert norm_local_res.semantic_mode == "local_only"
    assert norm_local_res.effective_preset == LOCAL_ONLY_V30_PRESET
    assert norm_local_res.requested_preset == "w1_mature_v30"
    assert norm_local_res.resolved_base_preset == V30_PRESET
    assert (
        norm_local_res.policy_config.subtype_actions["A.1"]
        == InterventionAction.OBSERVE_ONLY
    )

    # Normalized underscore/lowercase V30 preset keeps A.1 = OBSERVE_ONLY in full mode.
    environ = {"TOKENGUARD_TEST_KEY": "sk-test-fake"}
    norm_full_cfg = PluginConfig(
        state_dir=str(tmp_path / "norm-full"),
        preset="w1_mature_v30",
        mode="active",
        api_key_env="TOKENGUARD_TEST_KEY",
        semantic_timeout_ms=100,
    )
    norm_full_res = resolve_policy(
        norm_full_cfg,
        environ=environ,
        semantic_factory=_full_runtime_factory(),
    )
    assert norm_full_res.semantic_mode == "full"
    assert norm_full_res.effective_preset == V30_PRESET
    assert norm_full_res.requested_preset == "w1_mature_v30"
    assert norm_full_res.resolved_base_preset == V30_PRESET
    assert (
        norm_full_res.policy_config.subtype_actions["A.1"]
        == InterventionAction.OBSERVE_ONLY
    )

    # Explicit canonical W1-MATURE-V29 resolves cleanly to V29 in both modes
    # with zero regression (A.1 = BLOCK_PRE in active mode).
    v29_local_cfg = _cfg(tmp_path / "v29-local", preset=V29_PRESET, mode="active")
    v29_local_res = resolve_policy(v29_local_cfg, environ={})
    assert v29_local_res.semantic_mode == "local_only"
    assert v29_local_res.effective_preset == LOCAL_ONLY_V29_PRESET
    assert v29_local_res.requested_preset == V29_PRESET
    assert v29_local_res.resolved_base_preset == V29_PRESET
    assert (
        v29_local_res.policy_config.subtype_actions["A.1"]
        == InterventionAction.BLOCK_PRE
    )

    v29_full_cfg = PluginConfig(
        state_dir=str(tmp_path / "v29-full"),
        preset=V29_PRESET,
        mode="active",
        api_key_env="TOKENGUARD_TEST_KEY",
        semantic_timeout_ms=100,
    )
    v29_full_res = resolve_policy(
        v29_full_cfg,
        environ=environ,
        semantic_factory=_full_runtime_factory(),
    )
    assert v29_full_res.semantic_mode == "full"
    assert v29_full_res.effective_preset == V29_PRESET
    assert v29_full_res.requested_preset == V29_PRESET
    assert v29_full_res.resolved_base_preset == V29_PRESET
    assert (
        v29_full_res.policy_config.subtype_actions["A.1"]
        == InterventionAction.BLOCK_PRE
    )

    # Non-V30 explicit preset reports consistent requested/resolved metadata and keeps
    # active A.1 = BLOCK_PRE.
    v28_cfg = _cfg(tmp_path / "v28", preset="W1-MATURE-V28", mode="active")
    v28_res = resolve_policy(v28_cfg, environ={})
    assert v28_res.requested_preset == "W1-MATURE-V28"
    assert v28_res.resolved_base_preset == "W1-MATURE-V28"
    assert v28_res.effective_preset == LOCAL_ONLY_V29_PRESET
    assert (
        v28_res.policy_config.subtype_actions["A.1"]
        == InterventionAction.BLOCK_PRE
    )


# ---------------------------------------------------------------------------
# 5. Observe mode neutral envelopes + zero deliveries / blocks / ACKs
# ---------------------------------------------------------------------------


def test_neutral_wire_envelopes() -> None:
    assert neutral_wire_body("claude") == {"output": {}}
    assert neutral_wire_body("codex") == {}
    assert neutral_wire_body("dsh", {"hook_event_name": "tools/pre-execute"}) == {
        "decision": "allow"
    }
    assert neutral_wire_body("dsh", {"event": "tools/pre-execute"}) == {
        "decision": "allow"
    }
    assert neutral_wire_body("dsh", {"hook_event_name": "tools/result"}) == {}
    assert neutral_wire_body("dsh", {"kind": "pre_tool"}) == {"decision": "allow"}

    assert neutral_wire_envelope("claude", seq=2) == {
        "seq": 2,
        "body": {"output": {}},
        "delivery_ids": [],
    }
    assert neutral_wire_envelope("codex", seq=3) == {
        "seq": 3,
        "body": {},
        "delivery_ids": [],
    }
    assert neutral_wire_envelope(
        "dsh", {"hook_event_name": "tools/pre-execute"}, seq=4
    ) == {"seq": 4, "body": {"decision": "allow"}, "delivery_ids": []}


def test_observe_mode_strips_deliveries_blocks_and_acks() -> None:
    adapter = ObserveModeAdapter(condition="observe")
    event = {"hook_event_name": "PreToolUse"}

    def _invoke() -> dict[str, Any]:
        return {
            "seq": 5,
            "body": {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "additionalContext": "keep going",
                }
            },
            "delivery_ids": ["d-1", "d-2"],
            "written_delivery_ids": ["d-1"],
            "delivery_texts": {"d-1": "secret reminder"},
        }

    envelope, record = adapter.process("claude", event, _invoke, seq=5)
    assert envelope == {"seq": 5, "body": {"output": {}}, "delivery_ids": []}
    assert "written_delivery_ids" not in envelope
    assert "delivery_texts" not in envelope
    assert record.proposed_delivery_ids == ("d-1", "d-2")
    assert record.proposed_count == 2
    assert record.suppressed_intervention is True
    assert record.condition == "observe"
    assert "secret reminder" not in json.dumps(record.to_dict())
    assert adapter.records == [record]

    def _must_not_invoke() -> Any:
        raise AssertionError("invoke must not be called")

    ack = {
        "kind": "ack",
        "delivery_id": "d-1",
        "stage": "written",
        "evidence_id": "e-1",
    }
    ack_envelope, ack_record = adapter.process(
        "claude", ack, _must_not_invoke, seq=6
    )
    assert adapter.ack_attempts_suppressed == 1
    assert ack_envelope == {
        "seq": 6,
        "body": {"output": {}},
        "delivery_ids": [],
    }
    assert ack_record.decision == "ack_suppressed"
    assert ack_record.suppressed_intervention is True
    assert ack_record.condition == "observe"


def test_off_mode_never_invokes_and_returns_neutral_envelope() -> None:
    adapter = ObserveModeAdapter(condition="off")

    def _must_not_invoke() -> Any:
        raise AssertionError("invoke must not be called")

    envelope, record = adapter.process(
        "codex", {"hook_event_name": "PreToolUse"}, _must_not_invoke, seq=7
    )
    assert envelope == {"seq": 7, "body": {}, "delivery_ids": []}
    assert record.decision == "off"
    assert record.condition == "off"
    assert record.proposed_delivery_ids == ()
    assert record.proposed_count == 0
    assert record.suppressed_intervention is False
    assert adapter.records == [record]


# ---------------------------------------------------------------------------
# 6. sanitize_active_response Stop-interruption guard
# ---------------------------------------------------------------------------


def test_claude_stop_is_always_observe_only() -> None:
    response = {
        "seq": 3,
        "body": {
            "output": {
                "hookSpecificOutput": {
                    "hookEventName": "Stop",
                    "additionalContext": "keep going",
                }
            },
            "event": "Stop",
            "gaps": [],
            "turn_end": True,
        },
        "delivery_ids": ["d-1"],
    }
    event = {"hook_event_name": "Stop"}
    sanitized, meta = sanitize_active_response("claude", event, response)

    assert sanitized["body"]["output"] == {}
    assert sanitized["body"]["turn_end"] is True
    assert sanitized["body"]["event"] == "Stop"
    assert sanitized["body"]["gaps"] == []
    assert sanitized["delivery_ids"] == []
    assert meta["suppressed_stop_block"] is True
    assert meta["event_name"] == "Stop"
    assert meta["host"] == "claude"
    # The caller's response is never mutated.
    assert response["body"]["output"] != {}
    assert response["delivery_ids"] == ["d-1"]


def test_codex_stop_block_is_neutralized() -> None:
    response = {
        "seq": 4,
        "body": {"decision": "block", "reason": "stop blocked"},
        "delivery_ids": ["d-2"],
    }
    event = {"hook_event_name": "Stop"}
    sanitized, meta = sanitize_active_response("codex", event, response)

    assert sanitized["body"] == {}
    assert sanitized["delivery_ids"] == []
    assert meta["suppressed_stop_block"] is True
    assert response["body"]["decision"] == "block"


def test_codex_pre_and_post_tool_reminders_remain_intact() -> None:
    event = {"hook_event_name": "PreToolUse"}
    response = {
        "seq": 5,
        "body": {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "additionalContext": "note",
            }
        },
    }
    sanitized, meta = sanitize_active_response("codex", event, response)
    assert sanitized == response
    assert meta["suppressed_stop_block"] is False

    event = {"hook_event_name": "PostToolUse"}
    response = {
        "seq": 6,
        "body": {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": "note",
            }
        },
    }
    sanitized, meta = sanitize_active_response("codex", event, response)
    assert sanitized == response
    assert meta["suppressed_stop_block"] is False


def test_active_boundary_wraps_bare_body_into_envelope() -> None:
    envelope, record = enforce_condition_boundary(
        "active",
        "codex",
        {"hook_event_name": "PreToolUse"},
        {"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": "note"}},
        seq=9,
    )
    assert envelope["seq"] == 9
    assert envelope["delivery_ids"] == []
    assert envelope["body"]["hookSpecificOutput"]["additionalContext"] == "note"
    assert record.decision == "remind"
    assert record.condition == "active"
    assert record.suppressed_stop_block is False


def test_binding_rejects_unknown_host_and_invalid_audit_path(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    with pytest.raises(ValueError):
        build_user_plugin_binding(
            cfg,
            host="opencode",
            run_id="r",
            session_id="s",
            actor_id="a",
            generation=0,
            harness_version="2.1.2",
            audit_path=None,
            environ={},
        )
    with pytest.raises(ValueError):
        build_user_plugin_binding(
            cfg,
            host="claude",
            run_id="r",
            session_id="s",
            actor_id="a",
            generation=0,
            harness_version="2.1.335.0",
            audit_path="",
            environ={},
        )
