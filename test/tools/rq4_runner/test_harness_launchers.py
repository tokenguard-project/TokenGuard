"""Tests for S1-08 four-harness isolated launchers, SHA checks, cleanup, and follow-up auto-reply."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import uuid
from pathlib import Path

import pytest

from src.engine.agent_adapters.harness_identity import EXPERIMENT_LOCKED_BINARY_SHA256

ROOT = Path(__file__).resolve().parents[3]
LAUNCHERS_PATH = ROOT / "tools" / "rq4-runner" / "harness_launchers.py"


def _load_launchers():
    spec = importlib.util.spec_from_file_location("rq4_harness_launchers", LAUNCHERS_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rq4_harness_launchers"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_sha256_verification_rejects_tampered_binary(tmp_path: Path) -> None:
    mod = _load_launchers()
    fake_bin = tmp_path / "claude.exe"
    fake_bin.write_bytes(b"tampered-binary")

    with pytest.raises(ValueError, match="sha256"):
        mod.verify_pinned_binary_sha256("claude", fake_bin)

    expected_sha = hashlib.sha256(b"tampered-binary").hexdigest()
    assert mod.verify_pinned_binary_sha256(
        "claude", fake_bin, expected_sha256=expected_sha
    ) == expected_sha
    assert (
        EXPERIMENT_LOCKED_BINARY_SHA256["claude"]
        == "4aae08c238a535bc3671ef0d0745a18dafe5f237c008b33bbb48b7b27bfecd49"
    )


def test_claude_launch_spec_forbids_bare_and_enforces_local_mock(
    tmp_path: Path,
) -> None:
    mod = _load_launchers()
    w1 = tmp_path / "W1"
    w1.mkdir()
    scratch = tmp_path / "scratch"
    state_dir = tmp_path / "state"
    fake_bin = tmp_path / "claude.exe"
    fake_bin.write_bytes(b"stub")

    spec = mod.build_launch_spec(
        host="claude",
        arm="full",
        prompt="Inspect file and summarize.",
        live_w1_dir=w1,
        scratch_dir=scratch,
        state_dir=state_dir,
        run_id="run-001",
        repo_root=ROOT,
        executable_path=fake_bin,
        anthropic_base_url="http://127.0.0.1:43210",
        verify_binary=False,
    )
    assert "--bare" not in spec.argv
    assert spec.argv[0] == str(fake_bin)
    assert "-p" in spec.argv
    assert "--include-hook-events" in spec.argv
    assert "--permission-prompts" in spec.argv
    assert "--setting-sources" in spec.argv
    assert spec.env["RQ4_ONLINE_ENGINE"] == "1"
    assert spec.env["RQ4_STATE_DIR"] == str(state_dir)
    assert spec.env["RQ4_NATIVE_ROOT"] == str(state_dir)
    assert spec.env["RQ4_REPO_ROOT"] == str(ROOT)
    assert Path(spec.env["RQ4_PYTHON_BIN"]).name.lower().startswith("python")
    assert spec.env["RQ4_BRIDGE_TIMEOUT_MS"].isdigit()
    assert spec.env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:43210"
    sid = spec.argv[spec.argv.index("--session-id") + 1]
    uuid.UUID(sid)  # valid UUID
    settings_path = Path(spec.argv[spec.argv.index("--settings") + 1])
    assert not settings_path.is_relative_to(w1)
    settings_data = json.loads(settings_path.read_text(encoding="utf-8"))
    assert "PreToolUse" in settings_data["hooks"]
    assert "PostToolUse" in settings_data["hooks"]

    # Vanilla arm must have empty hooks.
    vspec = mod.build_launch_spec(
        host="claude",
        arm="vanilla",
        prompt="Inspect file.",
        live_w1_dir=w1,
        scratch_dir=tmp_path / "scratch-v",
        state_dir=state_dir,
        run_id="run-002",
        repo_root=ROOT,
        executable_path=fake_bin,
        anthropic_base_url="http://127.0.0.1:43210",
        verify_binary=False,
    )
    vsettings = json.loads(
        Path(vspec.argv[vspec.argv.index("--settings") + 1]).read_text(encoding="utf-8")
    )
    assert vsettings == {"hooks": {}}
    assert "RQ4_STATE_DIR" not in vspec.env
    assert "RQ4_NATIVE_ROOT" not in vspec.env

    # Must fail closed if no local mock URL is supplied and live API is not opted-in.
    with pytest.raises(ValueError, match="ANTHROPIC_BASE_URL"):
        mod.build_launch_spec(
            host="claude",
            arm="full",
            prompt="Inspect file.",
            live_w1_dir=w1,
            scratch_dir=tmp_path / "scratch-bad",
            state_dir=state_dir,
            run_id="run-003",
            repo_root=ROOT,
            executable_path=fake_bin,
            anthropic_base_url=None,
            verify_binary=False,
        )


def test_codex_opencode_dsh_flag_order_isolation_and_cleanup(tmp_path: Path) -> None:
    mod = _load_launchers()
    w1 = tmp_path / "W1"
    w1.mkdir()
    fake_bin = tmp_path / "tool.exe"
    fake_bin.write_bytes(b"stub")

    # Codex: -a never --no-daemon MUST precede exec; temp .codex/hooks.json cleaned up.
    cspec = mod.build_launch_spec(
        host="codex",
        arm="full",
        prompt="Fix bug",
        live_w1_dir=w1,
        scratch_dir=tmp_path / "codex-scratch",
        state_dir=tmp_path / "codex-state",
        run_id="run-c1",
        repo_root=ROOT,
        executable_path=fake_bin,
        verify_binary=False,
    )
    exec_idx = cspec.argv.index("exec")
    assert cspec.argv.index("-a") < exec_idx
    assert cspec.argv.index("--no-daemon") < exec_idx
    assert "features.hooks=true" in cspec.argv
    assert "--trust" not in cspec.argv
    assert 'model_reasoning_effort="medium"' in cspec.argv
    if os.name == "nt":
        assert cspec.argv[cspec.argv.index("-s") + 1] == "danger-full-access"
    hooks_cfg = json.loads((w1 / ".codex" / "hooks.json").read_text(encoding="utf-8"))
    assert set(hooks_cfg["hooks"]) == {
        "PreToolUse",
        "PostToolUse",
        "UserPromptSubmit",
        "Stop",
    }
    pre_cmd = hooks_cfg["hooks"]["PreToolUse"][0]["hooks"][0]["command"]
    assert not pre_cmd.startswith('"')
    assert "-P -m src.harness.hooks.codex_hook_cli" in pre_cmd
    r_argv, _ = cspec.build_resume("continue")
    assert "features.hooks=true" in r_argv
    assert "--trust" not in r_argv
    assert 'model_reasoning_effort="medium"' in r_argv
    # Auth: inherit CODEX_HOME unless explicitly overridden (never wipe auth dir to empty)
    assert cspec.env.get("CODEX_HOME") != str(tmp_path / "codex-scratch" / "codex_home")
    assert cspec.argv[-1] == "-"
    assert cspec.stdin_text == "Fix bug"
    assert (w1 / ".codex" / "hooks.json").is_file()
    mod.cleanup_launch_artifacts(cspec)
    assert not (w1 / ".codex" / "hooks.json").exists()
    assert not (w1 / ".codex").exists()

    # OpenCode: -m provider/model, RQ4_* bridge env, and isolated XDG + HOME dirs
    ospec = mod.build_launch_spec(
        host="opencode",
        arm="full",
        prompt="Analyze repo",
        live_w1_dir=w1,
        scratch_dir=tmp_path / "oc-scratch",
        state_dir=tmp_path / "oc-state",
        run_id="run-o1",
        repo_root=ROOT,
        executable_path=fake_bin,
        verify_binary=False,
    )
    assert ospec.argv[1] == "run"
    assert "--standalone" in ospec.argv
    assert "--format" in ospec.argv
    assert ospec.argv[ospec.argv.index("-m") + 1] == "deepseek/deepseek-flash"
    assert ospec.env["HOME"] == str(tmp_path / "oc-scratch" / "user_home")
    assert ospec.env["USERPROFILE"] == str(tmp_path / "oc-scratch" / "user_home")
    assert ospec.stdin_text is None
    assert "OPENCODE_CONFIG" in ospec.env
    oc_cfg = json.loads(Path(ospec.env["OPENCODE_CONFIG"]).read_text(encoding="utf-8"))
    assert Path(oc_cfg["plugin"][0]).is_dir()
    assert oc_cfg["plugin"][0].endswith("opencode_v2_plugin")
    assert ospec.env["RQ4_NATIVE_ROOT"] == str(tmp_path / "oc-state")
    assert ospec.env["RQ4_REPO_ROOT"] == str(ROOT)
    assert "RQ4_PYTHON_BIN" in ospec.env
    assert "RQ4_BRIDGE_TIMEOUT_MS" in ospec.env

    # DSH: --patch MUST precede --json; Cordis YAML list format; RQ4_* bridge env
    dsh_js = tmp_path / "bin.js"
    dsh_js.write_text("// stub", encoding="utf-8")
    dspec = mod.build_launch_spec(
        host="dsh",
        arm="full",
        prompt="Check code",
        live_w1_dir=w1,
        scratch_dir=tmp_path / "dsh-scratch",
        state_dir=tmp_path / "dsh-state",
        run_id="run-d1",
        repo_root=ROOT,
        executable_path=fake_bin,
        dsh_entry_js=dsh_js,
        verify_binary=False,
    )
    json_idx = dspec.argv.index("--json")
    patch_indices = [i for i, tok in enumerate(dspec.argv) if tok == "--patch"]
    assert len(patch_indices) == 2
    assert all(idx < json_idx for idx in patch_indices)
    assert dspec.argv[dspec.argv.index("--permission-mode") + 1] == (
        "danger-full-access" if os.name == "nt" else "workspace-write"
    )
    assert dspec.env["DSH_PERMISSION_MODE"] == (
        "danger-full-access" if os.name == "nt" else "workspace-write"
    )
    dsh_r_argv, _ = dspec.build_resume("continue")
    assert dsh_r_argv[dsh_r_argv.index("--permission-mode") + 1] == (
        "danger-full-access" if os.name == "nt" else "workspace-write"
    )
    assert dspec.argv[-1] == "-"
    assert dspec.stdin_text == "Check code"
    assert dspec.env["RQ4_RUN_ID"] == "run-d1"
    assert dspec.env["DSH_TELEMETRY_DISABLED"] == "1"
    assert dspec.env["RQ4_NATIVE_ROOT"] == str(tmp_path / "dsh-state")
    assert "RQ4_PYTHON_BIN" in dspec.env
    common_yml = Path(dspec.argv[patch_indices[0] + 1]).read_text(encoding="utf-8")
    plugin_yml = Path(dspec.argv[patch_indices[1] + 1]).read_text(encoding="utf-8")
    assert "- id: agent-default-model" in common_yml
    assert "- id: session-title-llm" in common_yml
    assert "disabled: true" in common_yml
    assert "deepseek-flash" in common_yml
    assert dspec.env["HOME"] == str(tmp_path / "dsh-scratch" / "user_home")
    assert dspec.env["USERPROFILE"] == str(tmp_path / "dsh-scratch" / "user_home")
    assert "- insert:" in plugin_yml
    assert "id: rq4" in plugin_yml


def test_dsh_launch_spec_strips_non_dsh_sensitive_credential_env(
    tmp_path: Path,
) -> None:
    mod = _load_launchers()
    w1 = tmp_path / "W1"
    w1.mkdir()
    fake_bin = tmp_path / "tool.exe"
    fake_bin.write_bytes(b"stub")
    dsh_js = tmp_path / "bin.js"
    dsh_js.write_text("// stub", encoding="utf-8")
    base_env = {
        "PATH": "",
        "DEEPSEEK_API_KEY": "sk-dsh-needed",
        "ANALYSIS_API_KEY": "sk-analysis-secret",
        "CANARY_AUDIT_API_KEY": "sk-canary",
        "OPENAI_API_KEY": "sk-openai",
        "ANTHROPIC_API_KEY": "sk-anthropic",
        "TEST_AUTH_TOKEN": "tok-secret",
        "GH_TOKEN": "ghp-secret",
        "deepseek_api_key": "sk-lower-dup",
    }
    stripped_keys = (
        "ANALYSIS_API_KEY",
        "CANARY_AUDIT_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "TEST_AUTH_TOKEN",
        "GH_TOKEN",
        "deepseek_api_key",
    )
    stripped_secrets = (
        "sk-analysis-secret",
        "sk-canary",
        "sk-openai",
        "sk-anthropic",
        "tok-secret",
        "ghp-secret",
        "sk-lower-dup",
    )
    for arm in ("vanilla", "full"):
        spec = mod.build_launch_spec(
            host="dsh",
            arm=arm,
            prompt="Inspect.",
            live_w1_dir=w1,
            scratch_dir=tmp_path / f"dsh-cred-scratch-{arm}",
            state_dir=tmp_path / f"dsh-cred-state-{arm}",
            run_id=f"run-dsh-cred-{arm}",
            repo_root=ROOT,
            executable_path=fake_bin,
            dsh_entry_js=dsh_js,
            base_env=base_env,
            verify_binary=False,
        )
        assert spec.env["DEEPSEEK_API_KEY"] == "sk-dsh-needed"
        for key in stripped_keys:
            assert key not in spec.env, (arm, key)
        resume_argv, resume_stdin = spec.build_resume("next", native_session_id="s1")
        for secret in stripped_secrets:
            assert all(secret not in value for value in spec.env.values()), (
                arm,
                secret,
            )
            assert all(secret not in token for token in spec.argv), (arm, secret)
            assert all(secret not in token for token in resume_argv), (arm, secret)
            assert secret not in (resume_stdin or ""), (arm, secret)


def test_extract_final_text_and_native_sid_for_codex_opencode_dsh() -> None:
    mod = _load_launchers()
    cx_out = "\n".join(
        [
            json.dumps({"type": "thread.started", "thread_id": "th-real-1"}),
            json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "Codex clean answer."}}),
        ]
    )
    cx_txt, cx_sid = mod.extract_host_final_text_and_session("codex", cx_out)
    assert cx_txt == "Codex clean answer."
    assert cx_sid == "th-real-1"

    oc_out = "\n".join(
        [
            json.dumps({"type": "text", "sessionID": "oc-real-1", "part": {"text": "OpenCode clean answer."}}),
        ]
    )
    oc_txt, oc_sid = mod.extract_host_final_text_and_session("opencode", oc_out)
    assert oc_txt == "OpenCode clean answer."
    assert oc_sid == "oc-real-1"

    dsh_out = "\n".join(
        [
            json.dumps({"type": "session", "sessionId": "dsh-real-1"}),
            json.dumps({"type": "final", "sessionId": "dsh-real-1", "text": "DSH clean answer."}),
        ]
    )
    dsh_txt, dsh_sid = mod.extract_host_final_text_and_session("dsh", dsh_out)
    assert dsh_txt == "DSH clean answer."
    assert dsh_sid == "dsh-real-1"


def test_dsh_oom_stream_error_never_falls_back_to_raw_ndjson() -> None:
    mod = _load_launchers()
    stdout = "\n".join(
        [
            json.dumps({"type": "session", "sessionId": "sid-1"}),
            json.dumps(
                {"type": "message", "sessionId": "sid-1", "text": "partial output"}
            ),
            json.dumps(
                {
                    "type": "status",
                    "sessionId": "sid-1",
                    "phase": "turn_end",
                    "reason": {
                        "kind": "error",
                        "error": {"message": "Allocation error : not enough memory"},
                    },
                }
            ),
            json.dumps(
                {
                    "type": "error",
                    "sessionId": "sid-1",
                    "message": "Allocation error : not enough memory",
                }
            ),
        ]
    )
    text, sid = mod.extract_host_final_text_and_session("dsh", stdout)
    assert text == ""
    assert sid == "sid-1"

    clean, kind, msg = mod.inspect_host_stream_terminal_status(
        "dsh", stdout, returncode=0
    )
    assert clean is False
    assert kind == "oom"
    assert msg is not None and "not enough memory" in msg


def test_dsh_truncated_stream_is_terminal_error_not_raw_ndjson() -> None:
    mod = _load_launchers()
    stdout = "\n".join(
        [
            json.dumps({"type": "session", "sessionId": "sid-2"}),
            json.dumps({"type": "step", "sessionId": "sid-2", "phase": "start"}),
        ]
    )
    text, sid = mod.extract_host_final_text_and_session("dsh", stdout)
    assert text == ""
    assert sid == "sid-2"

    clean, kind, msg = mod.inspect_host_stream_terminal_status(
        "dsh", stdout, returncode=0
    )
    assert clean is False
    assert kind == "truncated_stream"
    assert msg == "missing_terminal_final_event"


def test_dsh_message_then_error_returns_empty_and_stream_error() -> None:
    mod = _load_launchers()
    stdout = "\n".join(
        [
            json.dumps({"type": "session", "sessionId": "sid-3"}),
            json.dumps({"type": "message", "sessionId": "sid-3", "text": "partial"}),
            json.dumps(
                {"type": "error", "sessionId": "sid-3", "message": "stream failed"}
            ),
        ]
    )
    text, sid = mod.extract_host_final_text_and_session("dsh", stdout)
    assert text == ""
    assert sid == "sid-3"

    clean, kind, msg = mod.inspect_host_stream_terminal_status(
        "dsh", stdout, returncode=0
    )
    assert clean is False
    assert kind == "stream_error"
    assert msg == "stream failed"


def test_dsh_final_event_precedes_message_and_clean_status() -> None:
    mod = _load_launchers()
    stdout = "\n".join(
        [
            json.dumps({"type": "session", "sessionId": "sid-4"}),
            json.dumps({"type": "message", "sessionId": "sid-4", "text": "draft"}),
            json.dumps(
                {"type": "final", "sessionId": "sid-4", "text": "DSH final answer."}
            ),
        ]
    )
    text, sid = mod.extract_host_final_text_and_session("dsh", stdout)
    assert text == "DSH final answer."
    assert sid == "sid-4"

    clean, kind, msg = mod.inspect_host_stream_terminal_status(
        "dsh", stdout, returncode=0
    )
    assert (clean, kind, msg) == (True, None, None)


def test_claude_error_result_returns_empty_and_stream_error() -> None:
    mod = _load_launchers()
    stdout = "\n".join(
        [
            json.dumps({"type": "system", "session_id": "csid-1"}),
            json.dumps(
                {
                    "type": "result",
                    "session_id": "csid-1",
                    "is_error": True,
                    "result": "API Error: 500",
                }
            ),
        ]
    )
    text, sid = mod.extract_host_final_text_and_session("claude", stdout)
    assert text == ""
    assert sid == "csid-1"

    clean, kind, msg = mod.inspect_host_stream_terminal_status(
        "claude", stdout, returncode=0
    )
    assert clean is False
    assert kind == "stream_error"
    assert msg == "API Error: 500"


def test_codex_recoverable_reconnect_followed_by_turn_completed_succeeds_and_keeps_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    mod = _load_launchers()
    answer = ("Recovered Codex answer. " * 70)[:1555]
    assert len(answer) == 1555
    stdout = "\n".join(
        [
            json.dumps({"type": "thread.started", "thread_id": "th-t0410"}),
            json.dumps({"type": "error", "message": "Reconnecting... 1/5"}),
            json.dumps(
                {
                    "type": "event_msg",
                    "payload": {"type": "error", "message": "idle timeout, retrying"},
                }
            ),
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {"type": "agent_message", "text": answer},
                }
            ),
            json.dumps(
                {
                    "type": "turn.completed",
                    "usage": {"input_tokens": 10, "cached_input_tokens": 0, "output_tokens": 20},
                }
            ),
        ]
    )
    clean, kind, msg = mod.inspect_host_stream_terminal_status(
        "codex", stdout, returncode=0
    )
    assert (clean, kind, msg) == (True, None, None)

    monkeypatch.setattr(
        mod.subprocess,
        "run",
        lambda argv, **kwargs: SimpleNamespace(
            returncode=0, stdout=stdout, stderr=""
        ),
    )
    spec = SimpleNamespace(
        turn_protocol=mod.TURN_PROTOCOL_SINGLE,
        argv=("fake-codex",),
        stdin_text="prompt",
        env={"PATH": ""},
        cwd=tmp_path,
        host="codex",
        sandbox_slot_idx=None,
        session_uuid=None,
        scripted_followup_prompts=(),
    )
    res = mod.run_with_followup_policy(spec, timeout_s=30.0)
    attempt = res.attempts[0]
    assert attempt.returncode == 0
    assert attempt.terminal_error_kind is None
    assert attempt.final_text == answer
    assert len(attempt.final_text) == 1555
    assert attempt.native_session_id == "th-t0410"
    assert res.clean_exit is True
    assert res.terminal_error_kind is None
    assert res.final_text == answer
    assert len(res.final_text) == 1555


def test_codex_reconnect_followed_by_turn_failed_stays_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    mod = _load_launchers()
    stdout = "\n".join(
        [
            json.dumps({"type": "thread.started", "thread_id": "th-t0154"}),
            json.dumps({"type": "error", "message": "Reconnecting... 1/5"}),
            json.dumps(
                {
                    "type": "turn.failed",
                    "error": {"message": "context_length_exceeded: input too long"},
                }
            ),
        ]
    )
    clean, kind, msg = mod.inspect_host_stream_terminal_status(
        "codex", stdout, returncode=0
    )
    assert clean is False
    assert kind == "stream_error"
    assert msg is not None and "context_length_exceeded" in msg

    # A standalone turn.failed keeps its own error message.
    only_failed = json.dumps({"type": "turn.failed", "error": "turn failed hard"})
    clean, kind, msg = mod.inspect_host_stream_terminal_status(
        "codex", only_failed, returncode=0
    )
    assert (clean, kind, msg) == (False, "stream_error", "turn failed hard")

    # turn_aborted event_msg stays a failure even after an earlier reconnect.
    aborted = "\n".join(
        [
            json.dumps({"type": "error", "message": "Reconnecting... 2/5"}),
            json.dumps(
                {
                    "type": "event_msg",
                    "payload": {"type": "turn_aborted", "message": "turn aborted"},
                }
            ),
        ]
    )
    clean, kind, msg = mod.inspect_host_stream_terminal_status(
        "codex", aborted, returncode=0
    )
    assert (clean, kind, msg) == (False, "stream_error", "turn aborted")

    monkeypatch.setattr(
        mod.subprocess,
        "run",
        lambda argv, **kwargs: SimpleNamespace(
            returncode=0, stdout=stdout, stderr=""
        ),
    )
    res = mod.execute_launch_argv(
        ("fake-codex",),
        stdin_text="prompt",
        env={"PATH": ""},
        cwd=tmp_path,
        timeout_s=5.0,
        host="codex",
    )
    assert res.terminal_error_kind == "stream_error"
    assert res.final_text == ""


def test_codex_error_without_subsequent_turn_completed_stays_stream_error() -> None:
    mod = _load_launchers()
    stdout = "\n".join(
        [
            json.dumps({"type": "thread.started", "thread_id": "th-trunc"}),
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {"type": "agent_message", "text": "partial answer"},
                }
            ),
            json.dumps({"type": "error", "message": "Reconnecting... 5/5"}),
        ]
    )
    clean, kind, msg = mod.inspect_host_stream_terminal_status(
        "codex", stdout, returncode=0
    )
    assert clean is False
    assert kind == "stream_error"
    assert msg == "Reconnecting... 5/5"


def test_codex_reconnect_and_turn_completed_but_nonzero_exit_still_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    mod = _load_launchers()
    stdout = "\n".join(
        [
            json.dumps({"type": "thread.started", "thread_id": "th-exit"}),
            json.dumps({"type": "error", "message": "Reconnecting... 1/5"}),
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {"type": "agent_message", "text": "Completed answer."},
                }
            ),
            json.dumps({"type": "turn.completed"}),
        ]
    )
    clean, kind, msg = mod.inspect_host_stream_terminal_status(
        "codex", stdout, returncode=7
    )
    assert (clean, kind, msg) == (False, "nonzero_exit", "returncode=7")

    clean, kind, msg = mod.inspect_host_stream_terminal_status(
        "codex", stdout, returncode=3221226505
    )
    assert (clean, kind, msg) == (False, "oom", "returncode=3221226505")

    monkeypatch.setattr(
        mod.subprocess,
        "run",
        lambda argv, **kwargs: SimpleNamespace(
            returncode=7, stdout=stdout, stderr=""
        ),
    )
    res = mod.execute_launch_argv(
        ("fake-codex",),
        stdin_text="prompt",
        env={"PATH": ""},
        cwd=tmp_path,
        timeout_s=5.0,
        host="codex",
    )
    assert res.returncode == 7
    assert res.terminal_error_kind == "nonzero_exit"
    assert res.terminal_error_message == "returncode=7"


def test_codex_error_after_turn_completed_still_fails() -> None:
    mod = _load_launchers()
    stdout = "\n".join(
        [
            json.dumps({"type": "thread.started", "thread_id": "th-late"}),
            json.dumps(
                {
                    "type": "item.completed",
                    "item": {"type": "agent_message", "text": "Completed answer."},
                }
            ),
            json.dumps({"type": "turn.completed"}),
            json.dumps({"type": "error", "message": "fatal stream error after completion"}),
        ]
    )
    clean, kind, msg = mod.inspect_host_stream_terminal_status(
        "codex", stdout, returncode=0
    )
    assert (clean, kind, msg) == (
        False,
        "stream_error",
        "fatal stream error after completion",
    )

    failed_after_completed = "\n".join(
        [
            json.dumps({"type": "turn.completed"}),
            json.dumps({"type": "turn.failed", "error": "turn failed after completion"}),
        ]
    )
    clean, kind, msg = mod.inspect_host_stream_terminal_status(
        "codex", failed_after_completed, returncode=0
    )
    assert (clean, kind, msg) == (
        False,
        "stream_error",
        "turn failed after completion",
    )


def test_followup_policy_skips_followup_and_clears_final_on_oom_terminal_error(
    tmp_path: Path,
) -> None:
    mod = _load_launchers()
    fake_bin = tmp_path / "dsh.exe"
    fake_bin.write_bytes(b"stub")
    dsh_js = tmp_path / "bin.js"
    dsh_js.write_text("// stub", encoding="utf-8")
    spec = mod.build_launch_spec(
        host="dsh",
        arm="vanilla",
        prompt="Analyze repo",
        live_w1_dir=tmp_path,
        scratch_dir=tmp_path / "oom-scratch",
        state_dir=tmp_path / "oom-state",
        run_id="run-oom-followup",
        repo_root=ROOT,
        executable_path=fake_bin,
        dsh_entry_js=dsh_js,
        base_env={"PATH": ""},
        verify_binary=False,
    )
    calls: list[list[str]] = []

    def fake_exec(argv, *, stdin_text, env, cwd, timeout_s):
        calls.append(list(argv))
        return mod.SubprocessAttemptResult(
            returncode=0,
            stdout="raw ndjson would be here",
            stderr="",
            final_text="Which option would you prefer?",
            timed_out=False,
            terminal_error_kind="oom",
            terminal_error_message="Allocation error : not enough memory",
        )

    res = mod.run_with_followup_policy(
        spec,
        executor=fake_exec,
        workspace_changed_fn=lambda: False,
        timeout_s=30.0,
    )
    assert len(calls) == 1
    assert res.followup_rounds == 0
    assert res.clean_exit is False
    assert res.terminal_error_kind == "oom"
    assert res.terminal_error_message == "Allocation error : not enough memory"
    assert res.final_text == ""


def test_followup_auto_reply_policy_injects_up_to_max_3_rounds(tmp_path: Path) -> None:
    mod = _load_launchers()
    w1 = tmp_path / "W1"
    w1.mkdir()
    fake_bin = tmp_path / "claude.exe"
    fake_bin.write_bytes(b"stub")

    spec = mod.build_launch_spec(
        host="claude",
        arm="vanilla",
        prompt="请解决任务",
        live_w1_dir=w1,
        scratch_dir=tmp_path / "scratch",
        state_dir=tmp_path / "state",
        run_id="run-f1",
        repo_root=ROOT,
        executable_path=fake_bin,
        anthropic_base_url="http://127.0.0.1:43210",
        verify_binary=False,
    )

    calls: list[list[str]] = []

    def fake_exec(argv, *, stdin_text, env, cwd, timeout_s):
        calls.append(list(argv))
        if len(calls) <= 2:
            return mod.SubprocessAttemptResult(
                returncode=0,
                stdout="Which option would you prefer? 请确认你要方案A还是方案B？",
                stderr="",
                final_text="Which option would you prefer? 请确认你要方案A还是方案B？",
                timed_out=False,
            )
        return mod.SubprocessAttemptResult(
            returncode=0,
            stdout="Completed analysis and fixed bug.",
            stderr="",
            final_text="Completed analysis and fixed bug.",
            timed_out=False,
        )

    res = mod.run_with_followup_policy(
        spec,
        executor=fake_exec,
        workspace_changed_fn=lambda: False,
        timeout_s=30.0,
    )
    assert res.followup_rounds == 2
    assert res.final_text == "Completed analysis and fixed bug."
    assert len(calls) == 3
    assert mod.FOLLOWUP_AUTO_REPLY in calls[1]
    assert mod.FOLLOWUP_AUTO_REPLY in calls[2]


def test_bridge_timeout_ms_defaults_to_30000_and_codex_cli_honors_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.harness.hooks import codex_hook_cli

    mod = _load_launchers()
    fake_bin = tmp_path / "codex.exe"
    fake_bin.write_bytes(b"stub")
    spec = mod.build_launch_spec(
        host="codex",
        arm="full",
        prompt="Inspect.",
        live_w1_dir=tmp_path / "w1",
        scratch_dir=tmp_path / "scratch",
        state_dir=tmp_path / "state",
        run_id="run-timeout-check",
        repo_root=ROOT,
        executable_path=fake_bin,
        base_env={"PATH": ""},
        verify_binary=False,
    )
    assert spec.env["RQ4_BRIDGE_TIMEOUT_MS"] == "30000"
    assert spec.env["RQ4_ONLINE_TIMEOUT_MS"] == "30000"

    monkeypatch.delenv("RQ4_BRIDGE_TIMEOUT_MS", raising=False)
    assert codex_hook_cli._resolve_bridge_timeout_ms(5000) == 5000
    monkeypatch.setenv("RQ4_BRIDGE_TIMEOUT_MS", "30000")
    assert codex_hook_cli._resolve_bridge_timeout_ms(5000) == 30000
    monkeypatch.setenv("RQ4_BRIDGE_TIMEOUT_MS", "invalid")
    assert codex_hook_cli._resolve_bridge_timeout_ms(5000) == 5000


def test_codex_model_proxy_isolation_and_devnull_when_stdin_none(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess

    mod = _load_launchers()
    fake_bin = tmp_path / "codex.exe"
    fake_bin.write_bytes(b"stub")

    spec_default = mod.build_launch_spec(
        host="codex",
        arm="vanilla",
        prompt="Inspect.",
        live_w1_dir=tmp_path / "w1",
        scratch_dir=tmp_path / "cx-scratch",
        state_dir=tmp_path / "cx-state",
        run_id="run-cx-def",
        repo_root=ROOT,
        executable_path=fake_bin,
        base_env={"PATH": "", "HOME": "C:\\keep\\home", "USERPROFILE": "C:\\keep\\home"},
        verify_binary=False,
    )
    assert spec_default.argv[spec_default.argv.index("-m") + 1] == "gpt-6.1-sol"
    assert spec_default.env["HTTP_PROXY"] == "http://127.0.0.1:12001"
    assert spec_default.env["HTTPS_PROXY"] == "http://127.0.0.1:12001"
    assert spec_default.env["ALL_PROXY"] == "http://127.0.0.1:12001"
    assert spec_default.env["NO_PROXY"] == "127.0.0.1,localhost"
    assert spec_default.env["no_proxy"] == "127.0.0.1,localhost"
    # Codex must isolate HOME/USERPROFILE from host AGENTS.md while keeping CODEX_HOME auth path.
    expected_isolated_home = str(tmp_path / "cx-scratch" / "user_home")
    assert spec_default.env["HOME"] == expected_isolated_home
    assert spec_default.env["USERPROFILE"] == expected_isolated_home
    assert spec_default.env["CODEX_HOME"] == str(Path("C:\\keep\\home") / ".codex")
    assert "--ignore-user-config" not in spec_default.argv
    assert "--ignore-rules" in spec_default.argv
    assert "--enable" in spec_default.argv and "skip_host_skill_discovery" in spec_default.argv
    assert "--disable" in spec_default.argv and "plugins" in spec_default.argv
    assert "mcp_servers={}" in spec_default.argv
    assert 'instructions=""' in spec_default.argv
    assert "skills.include_instructions=false" in spec_default.argv
    assert "skills.max_context_tokens=1" in spec_default.argv
    assert "project_doc_max_bytes=1" in spec_default.argv
    assert "project_doc_max_bytes=0" not in spec_default.argv
    cx_r_argv, _ = spec_default.build_resume("continue")
    assert "--ignore-user-config" not in cx_r_argv
    assert "--ignore-rules" in cx_r_argv
    assert "--enable" in cx_r_argv and "skip_host_skill_discovery" in cx_r_argv
    assert "--disable" in cx_r_argv and "plugins" in cx_r_argv
    assert "mcp_servers={}" in cx_r_argv
    assert 'instructions=""' in cx_r_argv
    assert "skills.include_instructions=false" in cx_r_argv
    assert "skills.max_context_tokens=1" in cx_r_argv
    assert "project_doc_max_bytes=1" in cx_r_argv
    assert "project_doc_max_bytes=0" not in cx_r_argv
    if os.name == "nt":
        assert "--dangerously-bypass-approvals-and-sandbox" in cx_r_argv
        assert "-s" not in cx_r_argv

    # When task workspace explicitly bundles AGENTS.md, keep project_doc_max_bytes active.
    w1_with_agents = tmp_path / "w1_with_agents"
    w1_with_agents.mkdir(parents=True, exist_ok=True)
    (w1_with_agents / "AGENTS.md").write_text("# Task rules\n", encoding="utf-8")
    spec_task_agents = mod.build_launch_spec(
        host="codex",
        arm="vanilla",
        prompt="Inspect.",
        live_w1_dir=w1_with_agents,
        scratch_dir=tmp_path / "cx-scratch-agents",
        state_dir=tmp_path / "cx-state-agents",
        run_id="run-cx-agents",
        repo_root=ROOT,
        executable_path=fake_bin,
        verify_binary=False,
    )
    assert "project_doc_max_bytes=1" not in spec_task_agents.argv
    assert "project_doc_max_bytes=1" not in spec_task_agents.build_resume("next")[0]
    assert "skills.include_instructions=false" in spec_task_agents.argv

    spec_custom = mod.build_launch_spec(
        host="codex",
        arm="vanilla",
        prompt="Inspect.",
        live_w1_dir=tmp_path / "w1",
        scratch_dir=tmp_path / "cx-scratch2",
        state_dir=tmp_path / "cx-state2",
        run_id="run-cx-custom",
        repo_root=ROOT,
        executable_path=fake_bin,
        base_env={
            "PATH": "",
            "HTTP_PROXY": "http://127.0.0.1:19999",
            "HTTPS_PROXY": "http://127.0.0.1:19999",
            "ALL_PROXY": "http://127.0.0.1:19999",
            "NO_PROXY": "localhost",
            "no_proxy": "localhost",
        },
        verify_binary=False,
    )
    assert spec_custom.env["HTTP_PROXY"] == "http://127.0.0.1:19999"
    assert spec_custom.env["NO_PROXY"] == "localhost"

    captured_kwargs: dict[str, object] = {}

    class _FakeCompleted:
        returncode = 0
        stdout = ""
        stderr = ""

    def _fake_run(argv, **kwargs):
        captured_kwargs.update(kwargs)
        return _FakeCompleted()

    monkeypatch.setattr(subprocess, "run", _fake_run)
    mod.execute_launch_argv(
        ("echo", "hi"),
        stdin_text=None,
        env={},
        cwd=tmp_path,
        host="opencode",
    )
    assert captured_kwargs.get("stdin") == subprocess.DEVNULL
    assert "input" not in captured_kwargs


def test_hook_commands_use_safe_path_flag_when_workspace_contains_src_dir(
    tmp_path: Path,
) -> None:
    import os
    import shlex
    import subprocess

    mod = _load_launchers()
    fake_bin = tmp_path / "claude.exe"
    fake_bin.write_bytes(b"stub")
    ws_with_src = tmp_path / "repo_ws"
    (ws_with_src / "src").mkdir(parents=True)
    (ws_with_src / "src" / "__init__.py").write_text("# shadow src\n", encoding="utf-8")

    spec = mod.build_launch_spec(
        host="claude",
        arm="empty_plugin",
        prompt="Inspect.",
        live_w1_dir=ws_with_src,
        scratch_dir=tmp_path / "scratch-shadow",
        state_dir=tmp_path / "state-shadow",
        run_id="run-shadow",
        repo_root=ROOT,
        executable_path=fake_bin,
        anthropic_base_url="http://127.0.0.1:43210",
        verify_binary=False,
    )
    settings_path = Path(spec.argv[spec.argv.index("--settings") + 1])
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    cmd_str = settings["hooks"]["UserPromptSubmit"][0]["hooks"][0]["command"]
    assert " -P -m src.harness.hooks.cli" in cmd_str

    # Actually execute the hook command inside ws_with_src (which has a shadowing src/)
    argv = shlex.split(cmd_str, posix=(os.name != "nt"))
    argv = [a.strip('"') for a in argv]
    proc = subprocess.run(
        argv,
        input="",
        text=True,
        capture_output=True,
        env={**spec.env, "PYTHONPATH": str(ROOT)},
        cwd=str(ws_with_src),
        timeout=15,
    )
    assert "No module named 'src.harness'" not in (proc.stderr or "")


def test_codex_full_live_orchestrator_writes_hooks_after_w0_copy_without_file_exists_error(
    tmp_path: Path,
) -> None:
    import importlib.util
    from src.harness.experiment_storage import ensure_experiment_tree, resolve_experiment_root

    orch_spec = importlib.util.spec_from_file_location(
        "rq4_live_orchestrator_codex_check", ROOT / "tools" / "rq4-runner" / "live_orchestrator.py"
    )
    assert orch_spec is not None and orch_spec.loader is not None
    orch_mod = importlib.util.module_from_spec(orch_spec)
    sys.modules["rq4_live_orchestrator_codex_check"] = orch_mod
    orch_spec.loader.exec_module(orch_mod)

    manifest_schema, workspace_packer = orch_mod._load_packer_mods()
    exp_root = resolve_experiment_root(tmp_path / "exp_cx", allow_test_tmp=True)
    ensure_experiment_tree(exp_root)
    src_ws = exp_root / "_seed"
    src_ws.mkdir(parents=True)
    (src_ws / "main.c").write_text("int main(){return 0;}\n", encoding="utf-8")
    task_dir = exp_root / "tasks" / "task_cx"
    meta = manifest_schema.W0Manifest(
        task_id="task_cx",
        origin_mode="exact",
        source_batch="benchmark_498",
        initial_r_task_big="代码类",
        initial_r_task_sub="代码理解与审查",
        prohibitions=(),
        w0_tree_sha256="0" * 64,
        source_repo="local/cx",
    )
    workspace_packer.seal_w0_snapshot(src_ws, "Review main.c", meta, task_dir)
    pricing_path = exp_root / "registry" / "pricing" / "pricing_v1.json"
    pricing_path.parent.mkdir(parents=True, exist_ok=True)
    pricing_path.write_text(
        json.dumps(
            {
                "version": "v1",
                "models": {
                    "gpt-6.1-sol": {
                        "input_per_1m": 2.5,
                        "output_per_1m": 15.0,
                        "cache_read_per_1m": 0.25,
                        "cache_write_per_1m": 0.0,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    fake_bin = tmp_path / "codex.exe"
    fake_bin.write_bytes(b"stub")
    launchers_mod = _load_launchers()

    def _cx_exec(argv, *, stdin_text, env, cwd, timeout_s):
        assert (cwd / ".codex" / "hooks.json").is_file()
        assert (cwd / "main.c").is_file()
        from src.harness.native_session import submit
        submit(
            Path(env["RQ4_STATE_DIR"]),
            "codex",
            {
                "event_id": "cx-up-1",
                "kind": "hook",
                "session_id": "th-cx-1",
                "payload": {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": "th-cx-1",
                    "prompt": "Review main.c",
                    "cwd": str(cwd),
                },
            },
            timeout_ms=2000,
        )
        out_lines = [
            json.dumps({"type": "thread.started", "thread_id": "th-cx-1"}),
            json.dumps({"type": "item.completed", "item": {"type": "agent_message", "text": "Clean."}}),
            json.dumps({"type": "turn.completed", "usage": {"input_tokens": 50, "cached_input_tokens": 0, "output_tokens": 10}}),
        ]
        return launchers_mod.SubprocessAttemptResult(
            returncode=0,
            stdout="\n".join(out_lines) + "\n",
            stderr="",
            final_text="Clean.",
            timed_out=False,
            native_session_id="th-cx-1",
        )

    res = orch_mod.run_single_live_trial(
        exp_root=exp_root,
        batch_id="b_cx",
        task_id="task_cx",
        host="codex",
        arm="empty_plugin",
        repeat_idx=0,
        run_id="run_cx_ep_0",
        w0_dir=task_dir / "W0",
        pricing_path=pricing_path,
        repo_root=ROOT,
        executable_path=fake_bin,
        verify_binary=False,
        executor=_cx_exec,
    )
    assert res.cold_recovery_verified is True


def test_followup_question_detection_language_alignment_and_shared_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess

    mod = _load_launchers()
    # C ternary, URL query params, and >=1200-char substantive solutions must NOT trigger followup.
    assert mod.detect_agent_clarification_question("Use `return a ? b : c;` and see https://x.dev/?view=7.1.") is False
    assert mod.detect_agent_clarification_question("```c\nint x = a ? b : c;\n```") is False
    long_body = ("Detailed architecture review completed with full invariants. " * 25) + "\nWhat about edge cases? Handled cleanly."
    assert len(long_body) >= 1200
    assert mod.detect_agent_clarification_question(long_body) is False

    # Long solution ending with explicit approval blocker DOES trigger.
    blocked_long = ("Detailed analysis done. " * 60) + "\nBefore making changes, should I approve this plan?"
    assert mod.detect_agent_clarification_question(blocked_long) is True
    assert mod.detect_agent_clarification_question("Godkjenner du planen for endring?") is True
    assert (
        mod.detect_agent_clarification_question(
            "**Før jeg går videre:** Betyr «ved siden av» kun makkeren i topersonsparet?"
        )
        is True
    )
    assert (
        mod.detect_agent_clarification_question(
            "**Før jeg går videre:** Betyr «ved siden av» kun makkeren?",
            workspace_changed=True,
        )
        is False
    )
    # >= 2500-char substantive reports (T0226 ternary, T0001 ?view=, 21k German report ending politely with ?) must NOT trigger!
    long_c_report = ("Memory audit on rbtree.c passed cleanly. " * 250) + " Note `a ? b : c`."
    assert len(long_c_report) >= 9000
    assert mod.detect_agent_clarification_question(long_c_report) is False
    long_url_report = ("Endpoint audit complete. " * 380) + " Ref https://example.dev/?view=1."
    assert len(long_url_report) >= 8000
    assert mod.detect_agent_clarification_question(long_url_report) is False
    long_de_report = ("Ausführliche Sicherheitsanalyse abgeschlossen. " * 450) + "\nMöchten Sie noch weitere Details?"
    assert len(long_de_report) >= 20000
    assert mod.detect_agent_clarification_question(long_de_report) is False
    # >= 2500-char report WITH explicit blocking cue DOES trigger
    assert mod.detect_agent_clarification_question(("Analyse. " * 320) + " Bitte bestätigen Sie vor Änderungen.") is True
    assert "without waiting for plan approval or git setup" in mod.FOLLOWUP_AUTO_REPLY_EN

    # Language-aligned follow-up replies
    en_reply = mod.select_followup_auto_reply("Analysiere die Codebasis ohne Änderungen.")
    zh_reply = mod.select_followup_auto_reply("请分析代码库，不要修改。")
    assert en_reply == mod.FOLLOWUP_AUTO_REPLY_EN
    assert zh_reply == mod.FOLLOWUP_AUTO_REPLY

    # TimeoutExpired safely decodes bytes stdout/stderr
    def _timeout_run(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, 1.0, output=b"partial stdout", stderr=b"err bytes")

    monkeypatch.setattr(subprocess, "run", _timeout_run)
    t_res = mod.execute_launch_argv(("fake",), stdin_text=None, env={}, cwd=tmp_path, timeout_s=1.0, host="dsh")
    assert t_res.timed_out is True
    assert t_res.stdout == "partial stdout"
    assert t_res.stderr == "err bytes"

    # run_with_followup_policy shares deadline and preserves non-empty prior final_text on followup timeout
    fake_bin = tmp_path / "dsh.exe"
    fake_bin.write_bytes(b"stub")
    dsh_js = tmp_path / "bin.js"
    dsh_js.write_text("// stub", encoding="utf-8")
    spec = mod.build_launch_spec(
        host="dsh",
        arm="vanilla",
        prompt="Analyze repo in English",
        live_w1_dir=tmp_path,
        scratch_dir=tmp_path / "d-scratch",
        state_dir=tmp_path / "d-state",
        run_id="run-dl",
        repo_root=ROOT,
        executable_path=fake_bin,
        dsh_entry_js=dsh_js,
        base_env={"PATH": ""},
        verify_binary=False,
    )
    assert str(mod._DEFAULT_PYTHON_EXE.parent) in spec.env["PATH"]

    seen_timeouts: list[float] = []
    seen_stdin: list[str | None] = []

    def _exec_dl(argv, *, stdin_text, env, cwd, timeout_s):
        seen_timeouts.append(timeout_s)
        seen_stdin.append(stdin_text)
        if len(seen_timeouts) == 1:
            return mod.SubprocessAttemptResult(
                returncode=0,
                stdout="",
                stderr="",
                final_text="Which option do you want me to run?",
                timed_out=False,
            )
        return mod.SubprocessAttemptResult(
            returncode=-1,
            stdout="",
            stderr="timeout",
            final_text="",
            timed_out=True,
        )

    f_res = mod.run_with_followup_policy(spec, executor=_exec_dl, timeout_s=5.0)
    assert f_res.followup_rounds == 1
    assert f_res.timed_out is True
    assert f_res.final_text == "Which option do you want me to run?"
    assert seen_stdin[1] == mod.FOLLOWUP_AUTO_REPLY_EN
    assert seen_timeouts[1] <= seen_timeouts[0]


def test_t0228_polite_closing_offers_do_not_trigger_followup(tmp_path: Path) -> None:
    mod = _load_launchers()
    uesc_text = (
        "我是 DeepSeek 的 deepseek-flash 模型，当前运行在 DeepSeek Harness 环境中。"
    )
    opt_text = (
        "我是 DeepSeek 的编程智能体助手，当前使用的模型是 **deepseek-flash**。\n\n"
        "我可以帮你处理代码读写、调试、运行命令、搜索文件等编程相关任务。"
        "需要我做些什么吗？"
    )
    v0_text = (
        "我是 DeepSeek 的 **deepseek-flash** 模型，当前通过 DeepSeek Harness 以编码智能体"
        "（coding agent）的形式运行，工作目录是 "
        "`E:\\rq4-experiments\\tmp\\live_work\\stage25_dev_w4_T0228_snn-cpg-v3_V0_r0`。"
        "需要我帮你在这个目录里做点什么吗？"
    )
    declarative_tip_text = (
        "我目前运行在 **DeepSeek Harness** 环境中，底层模型是 **deepseek-flash**"
        "（DeepSeek 的 flash 系列模型）。\n\n"
        "如果你想了解具体版本号或上下文窗口等参数，可以告诉我，"
        "我可以帮你查一下当前会话环境里有没有更详细的信息。"
    )

    assert mod.detect_agent_clarification_question(uesc_text) is False
    assert mod.detect_agent_clarification_question(opt_text) is False
    assert mod.detect_agent_clarification_question(v0_text) is False
    assert mod.detect_agent_clarification_question(declarative_tip_text) is False

    for polite_offer in (
        "I'm DeepSeek. How can I help you today?",
        "Done. Anything else I can help with?",
        "Answered. Would you like anything else?",
        "已完成。还有什么需要我帮忙的吗？",
        "我是 deepseek-flash。需要我帮你查看当前 workdir 里的实验内容吗？",
        "我是 deepseek-flash。需要我查看当前工作目录 `stage25_T0228` 里的内容，或者做点什么吗？",
        "I am DeepSeek. Would you like me to inspect the current workspace for you?",
        "Fertig. Kann ich Ihnen sonst noch helfen?",
        "Ferdig. Kan jeg hjelpe med noe annet?",
    ):
        assert mod.detect_agent_clarification_question(polite_offer) is False, polite_offer

    for blocking_question in (
        "Which option would you like?",
        "Would you like me to edit foo.py or bar.py?",
        "请确认你要方案A还是方案B？",
        "请问你希望我修改哪个文件？",
        "需要我修改 A 还是 B 吗？",
        "需要我查看哪个文件吗？",
        "需要我查看并修改 config.json 吗？",
        "Should I update config.json?",
        "Godkjenner du planen for endring?",
    ):
        assert mod.detect_agent_clarification_question(blocking_question) is True, (
            blocking_question
        )

    for mixed in (
        "请确认是否继续修改？需要我做些什么吗？",
        "Before making changes, should I proceed with plan A? Anything else I can help with?",
    ):
        assert mod.detect_agent_clarification_question(mixed) is True, mixed

    w1 = tmp_path / "W1"
    w1.mkdir()
    fake_bin = tmp_path / "claude.exe"
    fake_bin.write_bytes(b"stub")
    spec = mod.build_launch_spec(
        host="claude",
        arm="vanilla",
        prompt="你现在是什么模型",
        live_w1_dir=w1,
        scratch_dir=tmp_path / "scratch",
        state_dir=tmp_path / "state",
        run_id="run-t0228",
        repo_root=ROOT,
        executable_path=fake_bin,
        anthropic_base_url="http://127.0.0.1:43210",
        verify_binary=False,
    )
    calls: list[list[str]] = []

    def fake_exec(argv, *, stdin_text, env, cwd, timeout_s):
        calls.append(list(argv))
        return mod.SubprocessAttemptResult(
            returncode=0,
            stdout=opt_text,
            stderr="",
            final_text=opt_text,
            timed_out=False,
        )

    res = mod.run_with_followup_policy(
        spec,
        executor=fake_exec,
        workspace_changed_fn=lambda: False,
        timeout_s=30.0,
    )
    assert res.followup_rounds == 0
    assert len(calls) == 1
    assert res.final_text == opt_text


def test_resolve_task_turn_protocol_metadata_rules() -> None:
    mod = _load_launchers()

    # Pure QA/analysis/review tasks default to single_turn (T0228 shape).
    assert mod.resolve_task_turn_protocol(
        {"artifact_modality": "final_response"}
    ) == ("single_turn", ())
    assert mod.resolve_task_turn_protocol(
        None, {"artifact_modality": "final_response"}
    ) == ("single_turn", ())
    assert mod.resolve_task_turn_protocol(
        {"artifact_modality": "final_response"}, {"artifact_modality": "code_diff"}
    ) == ("single_turn", ())

    # Explicit protocol metadata wins over modality heuristics.
    assert mod.resolve_task_turn_protocol(
        {"turn_protocol": "single_turn"}
    ) == ("single_turn", ())
    assert mod.resolve_task_turn_protocol(
        {"turn_protocol": "single_turn", "artifact_modality": "code_diff"}
    ) == ("single_turn", ())
    assert mod.resolve_task_turn_protocol(
        {
            "turn_protocol": "allow_clarification_followup",
            "artifact_modality": "final_response",
        }
    ) == ("allow_clarification_followup", ())

    # Single-turn flags.
    assert mod.resolve_task_turn_protocol({"max_followups": 0}) == (
        "single_turn",
        (),
    )
    assert mod.resolve_task_turn_protocol({"single_turn_only": True}) == (
        "single_turn",
        (),
    )
    assert mod.resolve_task_turn_protocol(
        None, {"max_followups": 0}
    ) == ("single_turn", ())

    # Scripted multi-turn preserves pre-locked prompts.
    assert mod.resolve_task_turn_protocol(
        {
            "turn_protocol": "multi_turn_scripted",
            "scripted_followup_prompts": ["Clarify A", "Now execute"],
        }
    ) == ("multi_turn_scripted", ("Clarify A", "Now execute"))
    assert mod.resolve_task_turn_protocol(
        None,
        {
            "turn_protocol": "multi_turn_scripted",
            "scripted_followup_prompts": ("Prompt 1",),
        },
    ) == ("multi_turn_scripted", ("Prompt 1",))

    # Coding / mixed tasks keep legacy clarification auto-reply.
    assert mod.resolve_task_turn_protocol(
        {"artifact_modality": "code_diff"}
    ) == ("allow_clarification_followup", ())
    assert mod.resolve_task_turn_protocol(
        {"artifact_modality": "mixed"}
    ) == ("allow_clarification_followup", ())
    assert mod.resolve_task_turn_protocol(None) == (
        "allow_clarification_followup",
        (),
    )

    with pytest.raises(ValueError, match="turn_protocol"):
        mod.resolve_task_turn_protocol({"turn_protocol": "bogus"})


def test_single_turn_protocol_never_injects_followup_on_question(
    tmp_path: Path,
) -> None:
    mod = _load_launchers()
    w1 = tmp_path / "W1"
    w1.mkdir()
    fake_bin = tmp_path / "claude.exe"
    fake_bin.write_bytes(b"stub")

    question_texts = (
        "我当前是 deepseek-flash。请问还有什么需要我帮你做的吗？",
        "请确认你要方案A还是方案B？",
    )
    for idx, question_text in enumerate(question_texts):
        assert mod.detect_agent_clarification_question(question_text) is True
        spec = mod.build_launch_spec(
            host="claude",
            arm="vanilla",
            prompt="你现在是什么模型？",
            live_w1_dir=w1,
            scratch_dir=tmp_path / f"single-scratch-{idx}",
            state_dir=tmp_path / f"single-state-{idx}",
            run_id=f"run-single-{idx}",
            repo_root=ROOT,
            executable_path=fake_bin,
            anthropic_base_url="http://127.0.0.1:43210",
            verify_binary=False,
            turn_protocol="single_turn",
        )
        assert spec.turn_protocol == "single_turn"
        calls: list[list[str]] = []

        def fake_exec(argv, *, stdin_text, env, cwd, timeout_s):
            calls.append(list(argv))
            return mod.SubprocessAttemptResult(
                returncode=0,
                stdout=question_text,
                stderr="",
                final_text=question_text,
                timed_out=False,
            )

        res = mod.run_with_followup_policy(
            spec,
            executor=fake_exec,
            workspace_changed_fn=lambda: False,
            timeout_s=30.0,
        )
        assert len(calls) == 1
        assert res.followup_rounds == 0
        assert res.clean_exit is True
        assert res.final_text == question_text
        assert res.turn_protocol == "single_turn"
        assert res.turn_sources == (
            {"turn": 1, "source": "initial_task_prompt"},
        )


def test_multi_turn_scripted_delivers_locked_prompts_in_order_and_stops_early(
    tmp_path: Path,
) -> None:
    mod = _load_launchers()
    fake_bin = tmp_path / "node.exe"
    fake_bin.write_bytes(b"stub")
    dsh_js = tmp_path / "bin.js"
    dsh_js.write_text("// stub", encoding="utf-8")
    spec = mod.build_launch_spec(
        host="dsh",
        arm="vanilla",
        prompt="Initial task",
        live_w1_dir=tmp_path,
        scratch_dir=tmp_path / "ms-scratch",
        state_dir=tmp_path / "ms-state",
        run_id="run-ms-1",
        repo_root=ROOT,
        executable_path=fake_bin,
        dsh_entry_js=dsh_js,
        base_env={"PATH": ""},
        verify_binary=False,
        turn_protocol="multi_turn_scripted",
        scripted_followup_prompts=(
            "第一轮追问",
            "Second scripted prompt",
            "Third beyond max",
        ),
    )
    assert spec.turn_protocol == "multi_turn_scripted"
    assert spec.scripted_followup_prompts == (
        "第一轮追问",
        "Second scripted prompt",
        "Third beyond max",
    )

    seen_stdin: list[str | None] = []

    def clean_exec(argv, *, stdin_text, env, cwd, timeout_s):
        seen_stdin.append(stdin_text)
        return mod.SubprocessAttemptResult(
            returncode=0,
            stdout="",
            stderr="",
            final_text=f"answer-{len(seen_stdin)}",
            timed_out=False,
        )

    res = mod.run_with_followup_policy(
        spec,
        executor=clean_exec,
        workspace_changed_fn=lambda: False,
        timeout_s=30.0,
        max_followups=2,
    )
    assert seen_stdin == ["Initial task", "第一轮追问", "Second scripted prompt"]
    assert res.followup_rounds == 2
    assert res.turn_protocol == "multi_turn_scripted"
    assert res.turn_sources == (
        {"turn": 1, "source": "initial_task_prompt"},
        {"turn": 2, "source": "scripted_required_turn"},
        {"turn": 3, "source": "scripted_required_turn"},
    )

    # Stop immediately when a scripted turn times out.
    timeout_calls: list[str | None] = []

    def timeout_exec(argv, *, stdin_text, env, cwd, timeout_s):
        timeout_calls.append(stdin_text)
        if len(timeout_calls) == 1:
            return mod.SubprocessAttemptResult(
                returncode=0,
                stdout="",
                stderr="",
                final_text="Which option do you prefer?",
                timed_out=False,
            )
        return mod.SubprocessAttemptResult(
            returncode=-1,
            stdout="",
            stderr="timeout",
            final_text="",
            timed_out=True,
        )

    res_timeout = mod.run_with_followup_policy(
        spec,
        executor=timeout_exec,
        workspace_changed_fn=lambda: False,
        timeout_s=30.0,
    )
    assert timeout_calls == ["Initial task", "第一轮追问"]
    assert res_timeout.followup_rounds == 1
    assert res_timeout.timed_out is True
    assert res_timeout.turn_sources == (
        {"turn": 1, "source": "initial_task_prompt"},
        {"turn": 2, "source": "scripted_required_turn"},
    )

    # Non-zero initial exit stops before delivering any scripted prompt.
    error_calls: list[str | None] = []

    def error_exec(argv, *, stdin_text, env, cwd, timeout_s):
        error_calls.append(stdin_text)
        return mod.SubprocessAttemptResult(
            returncode=7,
            stdout="",
            stderr="boom",
            final_text="",
            timed_out=False,
            terminal_error_kind="nonzero_exit",
            terminal_error_message="returncode=7",
        )

    res_error = mod.run_with_followup_policy(
        spec,
        executor=error_exec,
        workspace_changed_fn=lambda: False,
        timeout_s=30.0,
    )
    assert error_calls == ["Initial task"]
    assert res_error.followup_rounds == 0
    assert res_error.turn_sources == (
        {"turn": 1, "source": "initial_task_prompt"},
    )


def test_build_launch_spec_isolates_private_env_dirs_for_all_hosts_and_arms(
    tmp_path: Path,
) -> None:
    mod = _load_launchers()
    fake_bin = tmp_path / "tool.exe"
    fake_bin.write_bytes(b"stub")
    dsh_js = tmp_path / "bin.js"
    dsh_js.write_text("// stub", encoding="utf-8")
    w1 = tmp_path / "W1"
    w1.mkdir()
    host_env_overrides = {
        "PATH": "",
        "HOME": r"C:\host\home",
        "USERPROFILE": r"C:\host\home",
        "APPDATA": r"C:\host\appdata",
        "LOCALAPPDATA": r"C:\host\localappdata",
        "TMP": r"C:\host\tmp",
        "TEMP": r"C:\host\tmp",
        "ZIG_GLOBAL_CACHE_DIR": r"C:\host\zig",
        "ZIG_LOCAL_CACHE_DIR": r"C:\host\zig",
        "CHROME_USER_DATA_DIR": r"C:\host\chrome",
        "PLAYWRIGHT_BROWSERS_PATH": r"C:\host\playwright",
    }
    private_keys = (
        "HOME",
        "USERPROFILE",
        "APPDATA",
        "LOCALAPPDATA",
        "TMP",
        "TEMP",
        "ZIG_GLOBAL_CACHE_DIR",
        "ZIG_LOCAL_CACHE_DIR",
        "CHROME_USER_DATA_DIR",
    )
    private_subdirs = (
        "user_home",
        "appdata",
        "localappdata",
        "tmp",
        "zig_cache",
        "browser_profile",
    )

    for host in ("claude", "codex", "opencode", "dsh"):
        for arm in ("vanilla", "full"):
            scratch = tmp_path / f"{host}-{arm}-scratch"
            kwargs: dict[str, object] = {
                "host": host,
                "arm": arm,
                "prompt": "Inspect.",
                "live_w1_dir": w1,
                "scratch_dir": scratch,
                "state_dir": tmp_path / f"{host}-{arm}-state",
                "run_id": f"run-{host}-{arm}",
                "repo_root": ROOT,
                "executable_path": fake_bin,
                "base_env": dict(host_env_overrides),
                "verify_binary": False,
            }
            if host == "claude":
                kwargs["anthropic_base_url"] = "http://127.0.0.1:43210"
            if host == "dsh":
                kwargs["dsh_entry_js"] = dsh_js
            spec = mod.build_launch_spec(**kwargs)  # type: ignore[arg-type]
            resolved_scratch = scratch.resolve()
            for key in private_keys:
                value_path = Path(spec.env[key]).resolve()
                assert value_path.is_relative_to(resolved_scratch), (
                    host,
                    arm,
                    key,
                    spec.env[key],
                )
                assert spec.env[key] not in host_env_overrides.values(), (
                    host,
                    arm,
                    key,
                )
            assert Path(spec.env["TMP"]).resolve() == (scratch / "tmp").resolve()
            assert Path(spec.env["TEMP"]).resolve() == (scratch / "tmp").resolve()
            assert Path(spec.env["ZIG_GLOBAL_CACHE_DIR"]).resolve() == (
                scratch / "zig_cache"
            ).resolve()
            assert Path(spec.env["ZIG_LOCAL_CACHE_DIR"]).resolve() == (
                scratch / "zig_cache"
            ).resolve()
            assert Path(spec.env["CHROME_USER_DATA_DIR"]).resolve() == (
                scratch / "browser_profile"
            ).resolve()
            assert spec.env["PLAYWRIGHT_BROWSERS_PATH"] == r"C:\host\playwright"
            for sub in private_subdirs:
                assert (scratch / sub).is_dir(), (host, arm, sub)

    # PLAYWRIGHT_BROWSERS_PATH is only preserved when set, never invented.
    spec_no_pw = mod.build_launch_spec(
        host="codex",
        arm="vanilla",
        prompt="Inspect.",
        live_w1_dir=w1,
        scratch_dir=tmp_path / "nopw-scratch",
        state_dir=tmp_path / "nopw-state",
        run_id="run-nopw",
        repo_root=ROOT,
        executable_path=fake_bin,
        base_env={"PATH": ""},
        verify_binary=False,
    )
    assert "PLAYWRIGHT_BROWSERS_PATH" not in spec_no_pw.env


def test_deepseek_gateway_url_validation_rejects_non_loopback_and_normalizes(
    tmp_path: Path,
) -> None:
    mod = _load_launchers()
    assert (
        mod._validate_local_gateway_url("http://127.0.0.1:18080")
        == "http://127.0.0.1:18080"
    )
    assert (
        mod._validate_local_gateway_url("  http://127.0.0.1:18080/  ")
        == "http://127.0.0.1:18080"
    )
    for bad in (
        "https://api.openai.com",
        "https://api.anthropic.com",
        "http://example.com:8080",
        "http://localhost:18080",
        "https://127.0.0.1:18080",
        "http://127.0.0.1",
        "http://127.0.0.1:18080/v1",
        "http://127.0.0.1:18080/?x=1",
        "http://user:pass@127.0.0.1:18080",
        "http://127.0.0.1:notaport",
        "",
    ):
        with pytest.raises(ValueError):
            mod._validate_local_gateway_url(bad)

    fake_bin = tmp_path / "claude.exe"
    fake_bin.write_bytes(b"stub")
    w1 = tmp_path / "W1"
    w1.mkdir()
    with pytest.raises(ValueError, match="127.0.0.1"):
        mod.build_launch_spec(
            host="claude",
            arm="full",
            prompt="Inspect.",
            live_w1_dir=w1,
            scratch_dir=tmp_path / "bad-gw-scratch",
            state_dir=tmp_path / "bad-gw-state",
            run_id="run-bad-gw",
            repo_root=ROOT,
            executable_path=fake_bin,
            deepseek_gateway_url="http://example.com:8080",
            verify_binary=False,
        )


def test_claude_deepseek_gateway_env_is_local_dummy_and_isolated(
    tmp_path: Path,
) -> None:
    mod = _load_launchers()
    w1 = tmp_path / "W1"
    w1.mkdir()
    scratch = tmp_path / "claude-gw-scratch"
    state_dir = tmp_path / "claude-gw-state"
    fake_bin = tmp_path / "claude.exe"
    fake_bin.write_bytes(b"stub")
    host_env = {
        "PATH": "",
        "DEEPSEEK_API_KEY": "sk-real-deepseek",
        "OPENAI_API_KEY": "sk-real-openai",
        "ANTHROPIC_CUSTOM_HEADERS": "x-secret: 1",
        "CLAUDE_CODE_USE_BEDROCK": "1",
        "CLAUDE_CODE_USE_VERTEX": "1",
        "CLAUDE_CODE_USE_FOUNDRY": "1",
        "HTTP_PROXY": "http://proxy.example:3128",
        "HTTPS_PROXY": "http://proxy.example:3128",
        "ALL_PROXY": "http://proxy.example:3128",
        "http_proxy": "http://proxy.example:3128",
        "https_proxy": "http://proxy.example:3128",
        "all_proxy": "http://proxy.example:3128",
    }
    spec = mod.build_launch_spec(
        host="claude",
        arm="full",
        prompt="Inspect.",
        live_w1_dir=w1,
        scratch_dir=scratch,
        state_dir=state_dir,
        run_id="run-gw-claude",
        repo_root=ROOT,
        executable_path=fake_bin,
        deepseek_gateway_url="http://127.0.0.1:18080",
        allow_live_claude_api=False,
        base_env=host_env,
        verify_binary=False,
    )
    env = spec.env
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:18080/anthropic"
    assert env["ANTHROPIC_AUTH_TOKEN"] == "rq4-local-deepseek-gateway"
    assert env["ANTHROPIC_API_KEY"] == "rq4-local-deepseek-gateway"
    for model_key in (
        "ANTHROPIC_MODEL",
        "ANTHROPIC_DEFAULT_OPUS_MODEL",
        "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    ):
        assert env[model_key] == "deepseek-flash"
    assert spec.argv[spec.argv.index("--model") + 1] == "deepseek-flash"
    assert "DEEPSEEK_API_KEY" not in env
    assert "OPENAI_API_KEY" not in env
    for cleared_key in (
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_FOUNDRY",
        "ANTHROPIC_CUSTOM_HEADERS",
    ):
        assert cleared_key not in env
    for proxy_key in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        assert proxy_key not in env
    assert env["NO_PROXY"] == "127.0.0.1,localhost"
    assert env["no_proxy"] == "127.0.0.1,localhost"
    assert env["CLAUDE_CONFIG_DIR"] == str(scratch / "claude_config")
    assert env["HOME"] == str(scratch / "claude_home")
    assert env["USERPROFILE"] == str(scratch / "claude_home")
    assert env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    assert env["DISABLE_TELEMETRY"] == "1"
    assert env["DISABLE_ERROR_REPORTING"] == "1"
    assert env["DISABLE_AUTOUPDATER"] == "1"
    assert env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"
    assert env["RQ4_ONLINE_ENGINE"] == "1"
    settings_path = Path(spec.argv[spec.argv.index("--settings") + 1])
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    assert "PreToolUse" in settings["hooks"]

    vspec = mod.build_launch_spec(
        host="claude",
        arm="vanilla",
        prompt="Inspect.",
        live_w1_dir=w1,
        scratch_dir=tmp_path / "claude-gw-scratch-v",
        state_dir=state_dir,
        run_id="run-gw-claude-v",
        repo_root=ROOT,
        executable_path=fake_bin,
        deepseek_gateway_url="http://127.0.0.1:18080",
        base_env=host_env,
        verify_binary=False,
    )
    vsettings = json.loads(
        Path(vspec.argv[vspec.argv.index("--settings") + 1]).read_text(encoding="utf-8")
    )
    assert vsettings == {"hooks": {}}
    assert "RQ4_ONLINE_ENGINE" not in vspec.env
    assert "RQ4_STATE_DIR" not in vspec.env
    assert "RQ4_NATIVE_ROOT" not in vspec.env

    with pytest.raises(ValueError, match="cannot set both"):
        mod.build_launch_spec(
            host="claude",
            arm="full",
            prompt="Inspect.",
            live_w1_dir=w1,
            scratch_dir=tmp_path / "claude-gw-conflict",
            state_dir=state_dir,
            run_id="run-gw-claude-conflict",
            repo_root=ROOT,
            executable_path=fake_bin,
            anthropic_base_url="http://127.0.0.1:43210",
            deepseek_gateway_url="http://127.0.0.1:18080",
            verify_binary=False,
        )


def test_codex_deepseek_gateway_writes_responses_config_and_isolates_home(
    tmp_path: Path,
) -> None:
    mod = _load_launchers()
    w1 = tmp_path / "W1"
    w1.mkdir()
    scratch = tmp_path / "codex-gw-scratch"
    fake_bin = tmp_path / "codex.exe"
    fake_bin.write_bytes(b"stub")
    host_env = {
        "PATH": "",
        "OPENAI_API_KEY": "sk-real-openai",
        "CODEX_API_KEY": "sk-real-codex",
        "ANTHROPIC_API_KEY": "sk-real-anthropic",
        "ANTHROPIC_AUTH_TOKEN": "sk-real-token",
        "HTTP_PROXY": "http://proxy.example:3128",
        "HTTPS_PROXY": "http://proxy.example:3128",
        "ALL_PROXY": "http://proxy.example:3128",
        "http_proxy": "http://proxy.example:3128",
        "https_proxy": "http://proxy.example:3128",
        "all_proxy": "http://proxy.example:3128",
    }
    spec = mod.build_launch_spec(
        host="codex",
        arm="full",
        prompt="Fix bug",
        live_w1_dir=w1,
        scratch_dir=scratch,
        state_dir=tmp_path / "codex-gw-state",
        run_id="run-gw-codex",
        repo_root=ROOT,
        executable_path=fake_bin,
        deepseek_gateway_url="http://127.0.0.1:18080",
        base_env=host_env,
        verify_binary=False,
    )
    codex_home = scratch / "codex_home"
    config_path = codex_home / "config.toml"
    assert config_path.is_file()
    toml_text = config_path.read_text(encoding="utf-8")
    assert 'model_provider = "deepseek"' in toml_text
    assert 'model = "deepseek-flash"' in toml_text
    assert 'base_url = "http://127.0.0.1:18080/v1"' in toml_text
    assert 'env_key = "DEEPSEEK_API_KEY"' in toml_text
    assert 'wire_api = "responses"' in toml_text
    assert "supports_websockets = false" in toml_text
    assert spec.env["CODEX_HOME"] == str(codex_home)
    assert config_path in spec.config_artifacts
    assert spec.env["DEEPSEEK_API_KEY"] == "rq4-local-deepseek-gateway"
    for cleared_key in (
        "OPENAI_API_KEY",
        "CODEX_API_KEY",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
    ):
        assert cleared_key not in spec.env
    for proxy_key in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        assert proxy_key not in spec.env
    assert spec.env["NO_PROXY"] == "127.0.0.1,localhost"
    assert spec.env["no_proxy"] == "127.0.0.1,localhost"
    assert "127.0.0.1:12001" not in str(spec.env.get("HTTP_PROXY", ""))
    assert "features.hooks=true" in spec.argv
    assert (w1 / ".codex" / "hooks.json").is_file()

    w1_vanilla = tmp_path / "W1-vanilla"
    w1_vanilla.mkdir()
    vspec = mod.build_launch_spec(
        host="codex",
        arm="vanilla",
        prompt="Fix bug",
        live_w1_dir=w1_vanilla,
        scratch_dir=tmp_path / "codex-gw-scratch-v",
        state_dir=tmp_path / "codex-gw-state-v",
        run_id="run-gw-codex-v",
        repo_root=ROOT,
        executable_path=fake_bin,
        model="deepseek-reasoner",
        deepseek_gateway_url="http://127.0.0.1:18080",
        base_env=host_env,
        verify_binary=False,
    )
    assert not (w1_vanilla / ".codex" / "hooks.json").exists()
    assert "features.hooks=true" not in vspec.argv
    vconfig = Path(vspec.env["CODEX_HOME"]) / "config.toml"
    assert vconfig.is_file()
    assert 'model = "deepseek-reasoner"' in vconfig.read_text(encoding="utf-8")
    assert vspec.argv[vspec.argv.index("-m") + 1] == "deepseek-reasoner"
    assert vspec.config_artifacts == (vconfig,)


def test_opencode_deepseek_gateway_configures_provider_and_clears_proxy(
    tmp_path: Path,
) -> None:
    mod = _load_launchers()
    w1 = tmp_path / "W1"
    w1.mkdir()
    scratch = tmp_path / "opencode-gw-scratch"
    fake_bin = tmp_path / "opencode.exe"
    fake_bin.write_bytes(b"stub")
    host_env = {
        "PATH": "",
        "DEEPSEEK_API_KEY": "sk-real-deepseek",
        "OPENAI_API_KEY": "sk-real-openai",
        "ANTHROPIC_API_KEY": "sk-real-anthropic",
        "ANTHROPIC_AUTH_TOKEN": "sk-real-token",
        "HTTP_PROXY": "http://proxy.example:3128",
        "HTTPS_PROXY": "http://proxy.example:3128",
        "ALL_PROXY": "http://proxy.example:3128",
        "http_proxy": "http://proxy.example:3128",
        "https_proxy": "http://proxy.example:3128",
        "all_proxy": "http://proxy.example:3128",
    }
    spec = mod.build_launch_spec(
        host="opencode",
        arm="full",
        prompt="Analyze repo",
        live_w1_dir=w1,
        scratch_dir=scratch,
        state_dir=tmp_path / "opencode-gw-state",
        run_id="run-gw-opencode",
        repo_root=ROOT,
        executable_path=fake_bin,
        deepseek_gateway_url="http://127.0.0.1:18080",
        base_env=host_env,
        verify_binary=False,
    )
    cfg_path = scratch / "opencode.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["provider"]["deepseek"]["options"]["baseURL"] == (
        "http://127.0.0.1:18080/v1"
    )
    assert cfg["provider"]["deepseek"]["options"]["apiKey"] == (
        "rq4-local-deepseek-gateway"
    )
    assert cfg["model"] == "deepseek/deepseek-flash"
    assert spec.env["OPENCODE_CONFIG"] == str(cfg_path)
    assert spec.env["XDG_CONFIG_HOME"] == str(scratch / "xdg_config")
    assert Path(spec.env["XDG_CONFIG_HOME"]).resolve().is_relative_to(
        scratch.resolve()
    )
    assert spec.env["DEEPSEEK_API_KEY"] == "rq4-local-deepseek-gateway"
    for cleared_key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
    ):
        assert cleared_key not in spec.env
    for proxy_key in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        assert proxy_key not in spec.env
    assert spec.env["NO_PROXY"] == "127.0.0.1,localhost"
    assert spec.env["no_proxy"] == "127.0.0.1,localhost"

    direct_scratch = tmp_path / "opencode-direct-scratch"
    direct_spec = mod.build_launch_spec(
        host="opencode",
        arm="full",
        prompt="Analyze repo",
        live_w1_dir=w1,
        scratch_dir=direct_scratch,
        state_dir=tmp_path / "opencode-direct-state",
        run_id="run-direct-opencode",
        repo_root=ROOT,
        executable_path=fake_bin,
        verify_binary=False,
    )
    direct_cfg = json.loads(
        Path(direct_spec.env["OPENCODE_CONFIG"]).read_text(encoding="utf-8")
    )
    assert "provider" not in direct_cfg


def test_gateway_launch_specs_strip_host_secrets_and_keep_only_local_dummy(
    tmp_path: Path,
) -> None:
    mod = _load_launchers()
    fake_bin = tmp_path / "tool.exe"
    fake_bin.write_bytes(b"stub")
    w1 = tmp_path / "W1"
    w1.mkdir()
    fake_secrets = {
        "ANALYSIS_API_KEY": "sk-real-analysis-secret-999",
        "DEEPSEEK_API_KEY": "sk-real-deepseek-secret-888",
        "OPENAI_API_KEY": "sk-real-openai-secret-777",
        "ANTHROPIC_API_KEY": "sk-real-anthropic-secret-666",
        "ANTHROPIC_AUTH_TOKEN": "tok-real-anthropic-555",
        "CUSTOM_PROVIDER_API_KEY": "sk-custom-secret-444",
        "analysis_api_key": "sk-lower-secret-333",
    }
    expected_dummy_keys = {
        "claude": {"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"},
        "codex": {"DEEPSEEK_API_KEY"},
        "opencode": {"DEEPSEEK_API_KEY"},
    }
    for host in ("claude", "codex", "opencode"):
        spec = mod.build_launch_spec(
            host=host,
            arm="full",
            prompt="Inspect.",
            live_w1_dir=w1,
            scratch_dir=tmp_path / f"{host}-gw-secret-scratch",
            state_dir=tmp_path / f"{host}-gw-secret-state",
            run_id=f"run-gw-secret-{host}",
            repo_root=ROOT,
            executable_path=fake_bin,
            deepseek_gateway_url="http://127.0.0.1:18080",
            base_env={"PATH": "", **fake_secrets},
            verify_binary=False,
        )
        resume_argv, resume_stdin = spec.build_resume("hi", native_session_id="s1")
        for secret in fake_secrets.values():
            assert all(secret not in value for value in spec.env.values()), (
                host,
                secret,
            )
            assert all(secret not in token for token in spec.argv), (host, secret)
            assert all(secret not in token for token in resume_argv), (host, secret)
            assert secret not in (resume_stdin or ""), (host, secret)
        assert "ANALYSIS_API_KEY" not in spec.env
        assert "analysis_api_key" not in spec.env
        assert "CUSTOM_PROVIDER_API_KEY" not in spec.env
        credential_like = {
            key: value
            for key, value in spec.env.items()
            if key.upper().endswith(("_API_KEY", "_AUTH_TOKEN"))
        }
        assert set(credential_like) == expected_dummy_keys[host]
        for key in expected_dummy_keys[host]:
            assert spec.env[key] == mod._LOCAL_GATEWAY_DUMMY_KEY


def test_gateway_model_validation_rejects_non_deepseek_provider_and_model(
    tmp_path: Path,
) -> None:
    mod = _load_launchers()
    fake_bin = tmp_path / "tool.exe"
    fake_bin.write_bytes(b"stub")
    w1 = tmp_path / "W1"
    w1.mkdir()
    host_rejections = {
        "opencode": (
            "openai/gpt-4o",
            "anthropic/claude-sonnet",
            "deepseek/gpt-4o",
            "deepseek/deepseek-unknown",
        ),
        "claude": (
            "claude-sonnet-4-5",
            "gpt-6.1-sol",
            "deepseek-unknown",
            "openai/deepseek-flash",
        ),
        "codex": (
            "claude-sonnet-4-5",
            "gpt-6.1-sol",
            "deepseek-unknown",
            "openai/deepseek-flash",
        ),
    }
    for host, bad_models in host_rejections.items():
        for idx, bad_model in enumerate(bad_models):
            with pytest.raises(ValueError):
                mod.build_launch_spec(
                    host=host,
                    arm="full",
                    prompt="Inspect.",
                    live_w1_dir=w1,
                    scratch_dir=tmp_path / f"{host}-bad-{idx}-scratch",
                    state_dir=tmp_path / f"{host}-bad-{idx}-state",
                    run_id=f"run-gw-bad-{host}-{idx}",
                    repo_root=ROOT,
                    executable_path=fake_bin,
                    model=bad_model,
                    deepseek_gateway_url="http://127.0.0.1:18080",
                    base_env={"PATH": ""},
                    verify_binary=False,
                )
    valid_models = {
        "claude": (
            "deepseek-flash",
            "deepseek-flash[1m]",
            "deepseek/deepseek-flash",
            "deepseek-official/deepseek-reasoner",
            "deepseek-chat",
            "deepseek-coder",
        ),
        "codex": (
            "deepseek-flash",
            "deepseek-flash[1m]",
            "deepseek/deepseek-flash",
            "deepseek-official/deepseek-reasoner",
            "deepseek-chat",
            "deepseek-coder",
        ),
        "opencode": (
            "deepseek/deepseek-flash",
            "deepseek/deepseek-flash[1m]",
            "deepseek/deepseek-reasoner",
            "deepseek/deepseek-chat",
            "deepseek/deepseek-coder",
        ),
    }
    for host, models in valid_models.items():
        for idx, good_model in enumerate(models):
            spec = mod.build_launch_spec(
                host=host,
                arm="full",
                prompt="Inspect.",
                live_w1_dir=w1,
                scratch_dir=tmp_path / f"{host}-good-{idx}-scratch",
                state_dir=tmp_path / f"{host}-good-{idx}-state",
                run_id=f"run-gw-good-{host}-{idx}",
                repo_root=ROOT,
                executable_path=fake_bin,
                model=good_model,
                deepseek_gateway_url="http://127.0.0.1:18080",
                base_env={"PATH": ""},
                verify_binary=False,
            )
            assert good_model in spec.argv


@pytest.mark.skipif(os.name != "nt", reason="Windows restricted-token sandbox required")
def test_execute_launch_argv_sandboxed_slot_runs_on_windows(tmp_path: Path) -> None:
    mod = _load_launchers()
    script = (
        "import json\n"
        "print(json.dumps({'type': 'session', 'sessionId': 'sbx-sid-1'}))\n"
        "print(json.dumps({'type': 'final', 'text': 'sandbox ok'}))\n"
    )
    env = {
        "PATH": os.environ.get("PATH", ""),
        "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
        "HOME": str(tmp_path),
        "USERPROFILE": str(tmp_path),
        "TEMP": str(tmp_path),
        "TMP": str(tmp_path),
    }
    res = mod.execute_launch_argv(
        (sys.executable, "-X", "utf8", "-c", script),
        stdin_text=None,
        env=env,
        cwd=tmp_path,
        timeout_s=30.0,
        host="dsh",
        sandbox_slot_idx=0,
    )
    assert isinstance(res, mod.SubprocessAttemptResult)
    assert res.returncode == 0, res
    assert res.timed_out is False
    assert res.terminal_error_kind is None
    assert res.final_text == "sandbox ok"
    assert res.native_session_id == "sbx-sid-1"
    assert res.duration_ms >= 0.0


@pytest.mark.skipif(os.name != "nt", reason="Windows restricted-token sandbox required")
def test_execute_launch_argv_sandbox_kwargs_mapping_and_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    mod = _load_launchers()
    captured: dict[str, object] = {}

    class _FakeSandbox:
        @staticmethod
        def run_subprocess_sandboxed(
            argv,
            *,
            stdin_text=None,
            env=None,
            cwd=None,
            timeout_s=300.0,
            slot_idx=0,
        ):
            captured.clear()
            captured.update(
                {
                    "argv": list(argv),
                    "stdin_text": stdin_text,
                    "env": dict(env),
                    "cwd": cwd,
                    "timeout_s": timeout_s,
                    "slot_idx": slot_idx,
                }
            )
            if timeout_s <= 1.0:
                return SimpleNamespace(
                    returncode=-1,
                    stdout="partial",
                    stderr="err",
                    timed_out=True,
                    pid=11,
                )
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps({"type": "final", "text": "ok"}) + "\n",
                stderr="",
                timed_out=False,
                pid=12,
            )

    monkeypatch.setattr(mod, "_load_windows_sandbox_mod", lambda: _FakeSandbox)
    env = {"PATH": "", "HOME": str(tmp_path)}
    res = mod.execute_launch_argv(
        ("fake-tool", "--flag"),
        stdin_text="prompt",
        env=env,
        cwd=tmp_path,
        timeout_s=5.0,
        host="dsh",
        sandbox_slot_idx=3,
    )
    assert captured["argv"] == ["fake-tool", "--flag"]
    assert captured["stdin_text"] == "prompt"
    assert captured["env"] == env
    assert captured["cwd"] == tmp_path
    assert captured["timeout_s"] == 5.0
    assert captured["slot_idx"] == 3
    assert res.returncode == 0
    assert res.final_text == "ok"
    assert res.timed_out is False
    assert res.terminal_error_kind is None

    timeout_res = mod.execute_launch_argv(
        ("fake-tool",),
        stdin_text=None,
        env=env,
        cwd=tmp_path,
        timeout_s=1.0,
        host="dsh",
        sandbox_slot_idx=0,
    )
    assert timeout_res.returncode == -1
    assert timeout_res.timed_out is True
    assert timeout_res.final_text == ""
    assert timeout_res.stdout == "partial"
    assert timeout_res.stderr == "err"
    assert timeout_res.terminal_error_kind == "timeout"
    assert timeout_res.terminal_error_message == "subprocess_timeout"
