"""Cross-platform IPC, subagent routing, hook CLI & storage portability tests."""

from __future__ import annotations

import concurrent.futures
import io
import json
import os
import time
import typing
from pathlib import Path
from typing import Any, Mapping

import pytest

from src.engine.agent_adapters.claude_online import CLAUDE_NATIVE_CAPABILITIES
from src.engine.agent_adapters.codex import CODEX_NATIVE_CAPABILITIES
from src.engine.agent_adapters.native_session import Binding
from src.engine.detection.redundancy.online_policy import AblationArm
from src.engine.detection.redundancy.online_runtime import POLICY_REVISION
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
from src.harness import experiment_storage
from src.harness import native_log_converter_oss as oss_conv
from src.harness import native_session
from src.harness.hooks import cli, codex_hook_cli
from src.harness.native_session import (
    NativeRun,
    address_for,
    serve_run,
    stop_run,
    submit,
)
from src.harness.receipt_store import Receipt, SessionKey
from src.harness.rq4_native_runner import serve_rq4_run


def _make_binding(
    tmp_path: Path,
    *,
    host: str,
    version: str,
    session_id: str = "sess-1",
    actor: str = "main",
    capabilities: frozenset[str] = frozenset({"pre_tool_deny", "prompt_context"}),
) -> tuple[SessionKey, Binding]:
    key = SessionKey(
        host=host,
        run_id="run-xplat",
        session_id=session_id,
        actor=actor,
        generation=0,
        arm=AblationArm.VANILLA.value,
        revision=POLICY_REVISION,
        version=version,
    )
    binding = Binding(
        scope=(host, "run-xplat", session_id, actor, 0),
        version=version,
        arm=AblationArm.VANILLA,
        revision=POLICY_REVISION,
        ledger=TrajectoryLedger(task_id="task-xplat", harness=host, model_id="m"),
        audit_path=tmp_path / f"audit-{host}-{actor}.jsonl",
        semantic=None,
        capabilities=capabilities,
        path_platform="windows" if os.name == "nt" else "posix",
    )
    return key, binding


# -- 1. Cross-platform AF_UNIX path-length & cleanup -----------------------


@pytest.mark.skipif(os.name == "nt", reason="POSIX AF_UNIX socket address test")
def test_posix_address_for_matches_across_all_three_helpers_and_avoids_af_unix_limit(
    tmp_path: Path,
) -> None:
    deep_root = tmp_path / ("very_long_segment_" * 7) / "run_state"
    assert len(str(deep_root / "native_session.sock").encode("utf-8")) > 104

    addr_ns = address_for(deep_root)
    addr_cli = cli._wire_address_for(deep_root)
    addr_codex = codex_hook_cli._wire_address_for(deep_root)

    assert addr_ns == addr_cli == addr_codex
    assert addr_ns.startswith("/tmp/rq4-")
    assert addr_ns.endswith(".sock")
    assert len(addr_ns.encode("utf-8")) <= 96

    # Short path keeps <resolved>/native_session.sock identically across all three.
    short_root = Path("/tmp") / f"rq4s_{os.getpid()}"
    try:
        s_ns = address_for(short_root)
        s_cli = cli._wire_address_for(short_root)
        s_codex = codex_hook_cli._wire_address_for(short_root)
        assert s_ns == s_cli == s_codex
        assert s_ns == str(short_root.resolve() / "native_session.sock")
    finally:
        if short_root.exists():
            short_root.rmdir()


@pytest.mark.skipif(os.name == "nt", reason="POSIX AF_UNIX live transport test")
def test_serve_run_and_stop_run_work_on_deep_path_and_cleanup_socket(
    tmp_path: Path,
) -> None:
    deep_root = tmp_path / ("nested_deep_dir_" * 7) / "state"
    key, binding = _make_binding(
        tmp_path,
        host="claude_code",
        version="2.1.335.0",
        capabilities=CLAUDE_NATIVE_CAPABILITIES,
    )
    addr = address_for(deep_root)
    assert addr.startswith("/tmp/rq4-")

    serve_run(
        deep_root,
        {key: binding},
        lambda _b, ev: Receipt(seq=1, body={"ok": True, "id": ev["event_id"]}),
    )
    try:
        assert Path(addr).exists()
        receipt = submit(
            deep_root,
            "claude_code",
            {"event_id": "deep-1", "session_id": "sess-1"},
            timeout_ms=2000,
        )
        assert receipt.body == {"ok": True, "id": "deep-1"}
    finally:
        stop_run(deep_root)

    assert not Path(addr).exists()


def test_windows_named_pipe_address_unchanged_across_all_three_helpers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    resolved_tmp = tmp_path.resolve()
    with monkeypatch.context() as mp:
        mp.setattr(os, "name", "nt")
        a1 = address_for(resolved_tmp)
        a2 = cli._wire_address_for(resolved_tmp)
        a3 = codex_hook_cli._wire_address_for(resolved_tmp)
    assert a1 == a2 == a3
    assert a1.startswith(r"\\.\pipe\rq4-native-")


# -- 2. Listener backlog & Any annotation ----------------------------------


def test_listener_backlog_raised_and_handles_parallel_clients(
    tmp_path: Path,
) -> None:
    assert native_session._LISTENER_BACKLOG >= 32
    hints = typing.get_type_hints(native_session._isolate_semantic_runtime)
    assert hints["semantic"] is Any
    assert hints["return"] is Any

    root = tmp_path / "burst"
    key, binding = _make_binding(
        tmp_path,
        host="claude_code",
        version="2.1.335.0",
        capabilities=CLAUDE_NATIVE_CAPABILITIES,
    )

    def slow_dispatch(_b: Binding, ev: Mapping[str, object]) -> Receipt:
        time.sleep(0.015)
        return Receipt(seq=0, body={"echo": ev["event_id"]})

    run = NativeRun(root, {key: binding}, slow_dispatch)
    run.start()
    try:
        def _send_one(idx: int) -> dict[str, object]:
            rec = submit(
                root,
                "claude_code",
                {"event_id": f"burst-{idx}", "session_id": "sess-1"},
                timeout_ms=5000,
            )
            return rec.body

        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            results = list(pool.map(_send_one, range(12)))
        assert [r["echo"] for r in results] == [f"burst-{i}" for i in range(12)]
    finally:
        run.stop()


# -- 3. Claude subagent routing & receipt ACK gating -----------------------


def test_claude_subagent_hook_routes_without_aborting_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / "claude_subagent_run"
    key, binding = _make_binding(
        tmp_path,
        host="claude_code",
        version="2.1.335.0",
        session_id="placeholder-sid",
        actor="main",
        capabilities=CLAUDE_NATIVE_CAPABILITIES,
    )
    run = serve_rq4_run(
        root,
        {key: binding},
        observed_versions={"claude_code": "2.1.335.0"},
        allow_compat_versions=True,
        adopt_host_session_id=True,
    )
    try:
        monkeypatch.setenv("RQ4_ONLINE_ENGINE", "1")
        monkeypatch.setenv("RQ4_STATE_DIR", str(root))
        monkeypatch.setenv("RQ4_HOST", "claude_code")
        audit = tmp_path / "claude-loss.jsonl"

        def _invoke(payload: dict[str, object]) -> dict[str, object]:
            out = io.StringIO()
            rc = cli.main(
                io.StringIO(json.dumps(payload)),
                out,
                audit_log=str(audit),
            )
            assert rc == 0
            return json.loads(out.getvalue())

        main_pre = {
            "hook_event_name": "PreToolUse",
            "session_id": "live-claude-sid",
            "cwd": "/repo",
            "tool_name": "Read",
            "tool_input": {"file_path": "/repo/a.py"},
            "tool_use_id": "call-main-1",
        }
        subagent_pre = {
            "hook_event_name": "PreToolUse",
            "session_id": "live-claude-sid",
            "agent_id": "subagent-42",
            "agent_type": "Explore",
            "cwd": "/repo",
            "tool_name": "Read",
            "tool_input": {"file_path": "/repo/b.py"},
            "tool_use_id": "call-sub-1",
        }
        main_followup = {
            "hook_event_name": "PreToolUse",
            "session_id": "live-claude-sid",
            "cwd": "/repo",
            "tool_name": "Read",
            "tool_input": {"file_path": "/repo/c.py"},
            "tool_use_id": "call-main-2",
        }

        assert _invoke(main_pre) == {}
        assert _invoke(subagent_pre) == {}
        assert _invoke(main_followup) == {}

        assert run.aborted is False
        assert not audit.exists() or "trajectory_aborted" not in audit.read_text()
        assert any(k.actor == "subagent-42" for k in run.sessions)
        _res, _summary = run.finish()
    finally:
        stop_run(root)


def test_claude_cli_forwards_actor_and_skips_written_ack_for_non_actionable_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sent: list[dict[str, object]] = []

    def _run_with_receipt(
        payload: dict[str, object], receipt: cli._WireReceipt
    ) -> tuple[int, dict[str, object], list[dict[str, object]]]:
        sent.clear()

        def fake_submit(_root, _host, event, *, timeout_ms):
            sent.append(dict(event))
            if event.get("kind") == "ack":
                return cli._WireReceipt(seq=2, body={"acked": True})
            return receipt

        monkeypatch.setenv("RQ4_ONLINE_ENGINE", "1")
        monkeypatch.setenv("RQ4_STATE_DIR", str(tmp_path))
        monkeypatch.setenv("RQ4_HOST", "claude_code")
        monkeypatch.setattr(cli, "_wire_submit", fake_submit)
        out = io.StringIO()
        rc = cli.main(io.StringIO(json.dumps(payload)), out)
        return rc, json.loads(out.getvalue()), list(sent)

    # Actionable deny from subagent: actor forwarded on both hook and ack.
    deny_output = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": "Do not repeat read.",
        }
    }
    rc, out_doc, frames = _run_with_receipt(
        {
            "hook_event_name": "PreToolUse",
            "session_id": "s1",
            "agent_id": "sub-9",
            "tool_name": "Read",
            "tool_use_id": "c1",
        },
        cli._WireReceipt(
            seq=1, body={"output": deny_output}, delivery_ids=("deliv-1",)
        ),
    )
    assert rc == 0
    assert out_doc == deny_output
    assert len(frames) == 2
    assert frames[0]["kind"] == "hook"
    assert frames[0]["actor"] == "sub-9"
    assert frames[1]["kind"] == "ack"
    assert frames[1]["actor"] == "sub-9"
    assert frames[1]["stage"] == "written"

    # Dropped/neutral output `{}` with non-empty delivery_ids must NOT ACK written.
    rc, out_doc, frames = _run_with_receipt(
        {
            "hook_event_name": "Stop",
            "session_id": "s1",
            "last_assistant_message": "done",
        },
        cli._WireReceipt(
            seq=1, body={"output": {}}, delivery_ids=("deliv-dropped",)
        ),
    )
    assert rc == 0
    assert out_doc == {}
    assert len(frames) == 1
    assert frames[0]["kind"] == "hook"
    assert "actor" not in frames[0]

    # Explicit empty written_delivery_ids also suppresses ACK.
    rc, out_doc, frames = _run_with_receipt(
        {
            "hook_event_name": "PreToolUse",
            "session_id": "s1",
            "tool_name": "Read",
            "tool_use_id": "c2",
        },
        cli._WireReceipt(
            seq=1,
            body={"output": deny_output},
            delivery_ids=("deliv-2",),
            written_delivery_ids=(),
        ),
    )
    assert rc == 0
    assert out_doc == deny_output
    assert len(frames) == 1


# -- 4. Codex multi-Stop / multi-UserPromptSubmit event_id -----------------


def test_codex_multi_stop_and_multi_prompt_avoid_event_id_conflict(
    tmp_path: Path,
) -> None:
    stop1 = {
        "hook_event_name": "Stop",
        "session_id": "cs1",
        "turn_id": "t1",
        "cwd": "/repo",
        "last_assistant_message": "First attempt before finishing tests.",
    }
    stop2 = {
        "hook_event_name": "Stop",
        "session_id": "cs1",
        "turn_id": "t1",
        "cwd": "/repo",
        "last_assistant_message": "Second attempt after running pytest.",
    }
    ev_stop1 = codex_hook_cli._runner_event(stop1)
    ev_stop1_replay = codex_hook_cli._runner_event(dict(stop1))
    ev_stop2 = codex_hook_cli._runner_event(stop2)
    assert ev_stop1["event_id"] == ev_stop1_replay["event_id"]
    assert ev_stop1["event_id"] != ev_stop2["event_id"]

    prompt1 = {
        "hook_event_name": "UserPromptSubmit",
        "session_id": "cs1",
        "cwd": "/repo",
        "prompt": "Fix the bug.",
    }
    prompt2 = {
        "hook_event_name": "UserPromptSubmit",
        "session_id": "cs1",
        "cwd": "/repo",
        "prompt": "Now add unit tests.",
    }
    ev_p1 = codex_hook_cli._runner_event(prompt1)
    ev_p2 = codex_hook_cli._runner_event(prompt2)
    assert ev_p1["event_id"] != ev_p2["event_id"]

    # Tool-call events with tool_use_id preserve exact tool_use_id keying.
    tool_ev = codex_hook_cli._runner_event(
        {
            "hook_event_name": "PreToolUse",
            "session_id": "cs1",
            "turn_id": "t1",
            "tool_use_id": "call-99",
            "tool_name": "exec_command",
            "tool_input": {"cmd": "ls"},
        }
    )
    assert tool_ev["event_id"] == "codex:cs1:PreToolUse:call-99"

    # End-to-end live serve_rq4_run verification: 2 prompts + 2 Stops on same turn_id.
    root = tmp_path / "codex_multi_stop"
    key, binding = _make_binding(
        tmp_path,
        host="codex",
        version="0.160.0",
        session_id="cs1",
        actor="main",
        capabilities=CODEX_NATIVE_CAPABILITIES,
    )
    run = serve_rq4_run(
        root,
        {key: binding},
        observed_versions={"codex": "0.160.0"},
        allow_compat_versions=True,
    )
    try:
        for payload in (prompt1, stop1, stop2, dict(stop2), prompt2):
            out = io.StringIO()
            rc = codex_hook_cli.run_codex_hook(
                io.StringIO(json.dumps(payload)),
                out,
                state_dir=root,
            )
            assert rc == 0
            assert json.loads(out.getvalue()) == {}

        # 4 distinct committed events (exact replay of stop2 deduplicated).
        assert run.store.session(key)["last_seq"] == 4
        assert run.aborted is False
    finally:
        stop_run(root)


# -- 5. Cross-platform experiment_storage root validation ------------------


@pytest.mark.skipif(os.name == "nt", reason="POSIX storage portability test")
def test_experiment_storage_allows_posix_roots_and_macos_tmp_symlink(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    exp_dir = tmp_path / "posix_exp_root"
    resolved = experiment_storage.resolve_experiment_root(
        exp_dir, allow_test_tmp=False
    )
    assert resolved == exp_dir.resolve(strict=False)

    monkeypatch.setenv("RQ4_EXPERIMENT_ROOT", str(exp_dir))
    assert (
        experiment_storage.resolve_experiment_root(allow_test_tmp=False)
        == exp_dir.resolve(strict=False)
    )

    # /tmp -> /private/tmp on macOS resolves cleanly without forbidden_reparse_point.
    tmp_sub = Path("/tmp") / f"rq4_storage_xplat_{os.getpid()}"
    resolved_tmp = experiment_storage.resolve_experiment_root(
        tmp_sub, allow_test_tmp=False
    )
    assert resolved_tmp == tmp_sub.resolve(strict=False)

    # User symlinks are STILL rejected with forbidden_reparse_point.
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    link_dir = tmp_path / "user_symlink"
    link_dir.symlink_to(real_dir)
    with pytest.raises(
        experiment_storage.StoragePolicyError, match="forbidden_reparse_point"
    ):
        experiment_storage.resolve_experiment_root(
            link_dir / "child", allow_test_tmp=False
        )

    # Windows drive paths on POSIX still fail closed with forbidden_drive.
    for win_path in (r"C:\rq4-experiments", r"D:\wrong", r"E:\rq4-experiments"):
        with pytest.raises(
            experiment_storage.StoragePolicyError, match="forbidden_drive"
        ):
            experiment_storage.resolve_experiment_root(
                win_path, allow_test_tmp=False
            )


# -- 6. Dynamic Node.js resolution in native_log_converter_oss -------------


def test_resolve_node_exe_prefers_env_then_path_without_hardcoding_d_drive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_node = tmp_path / "custom-node"
    fake_node.write_text("#!/bin/sh\n", encoding="utf-8")

    monkeypatch.setenv("NODE_EXE", str(fake_node))
    assert oss_conv._resolve_node_exe() == str(fake_node)

    monkeypatch.delenv("NODE_EXE", raising=False)
    monkeypatch.setattr(oss_conv.shutil, "which", lambda name: "/usr/local/bin/node" if name == "node" else None)
    assert oss_conv._resolve_node_exe() == "/usr/local/bin/node"

    monkeypatch.setattr(oss_conv.shutil, "which", lambda _name: None)
    if os.name != "nt":
        assert oss_conv._resolve_node_exe() == ""
