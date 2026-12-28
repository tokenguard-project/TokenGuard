"""Tests for the TokenGuard user-plugin hook client and receipt helpers."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Client, Listener
from pathlib import Path
from typing import Any, Callable, Iterator
from unittest.mock import Mock

import pytest

from src.engine.detection.redundancy.online_policy import InterventionAction
from src.harness.user_plugin.config import (
    CONFIG_FILENAME,
    PluginConfig,
    compute_pipe_address,
    save_config,
)
from src.harness.user_plugin.daemon import UserPluginDaemon
from src.harness.user_plugin.receipts import (
    FAIL_OPEN_LOG_FILENAME,
    WireReceipt,
    extract_host_output,
    parse_wire_receipt,
    read_fail_open_events,
    record_fail_open,
    resolve_ack_delivery_ids,
    summarize_fail_open,
)
from src.harness.user_plugin.sessions import DEFAULT_RUN_ID

HOOK_CLIENT_PATH = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "harness"
    / "user_plugin"
    / "hook_client.py"
)

_RESPONDER = Callable[[dict[str, Any], threading.Event], dict[str, Any] | None]


def _pipe_address(state_dir: Path) -> str:
    return compute_pipe_address(state_dir)


def _write_config(state_dir: Path, **overrides: Any) -> Path:
    state_dir.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {
        "schema_version": 1,
        "state_dir": str(state_dir.resolve()),
        "mode": "active",
        "hosts_enabled": ["claude", "codex"],
        "hook_timeout_ms": 1500,
    }
    cfg.update(overrides)
    path = state_dir / CONFIG_FILENAME
    path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    return path


def _run_hook(
    args: list[str],
    stdin_bytes: bytes,
    *,
    env_extra: dict[str, str] | None = None,
    timeout: float = 20.0,
) -> subprocess.CompletedProcess[bytes]:
    env = dict(os.environ)
    env.pop("RQ4_RUN_ID", None)
    env.pop("PYTHONIOENCODING", None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [
            sys.executable,
            "-S",
            "-I",
            "-X",
            "utf8",
            str(HOOK_CLIENT_PATH),
            *args,
        ],
        input=stdin_bytes,
        capture_output=True,
        env=env,
        timeout=timeout,
    )


def _stdout_json(proc: subprocess.CompletedProcess[bytes]) -> Any:
    return json.loads(proc.stdout.decode("utf-8"))


class _MockPipeServer:
    """Threaded ``Listener`` that records every request frame."""

    def __init__(self, address: str, responder: _RESPONDER) -> None:
        self.address = address
        self.family = "AF_PIPE" if os.name == "nt" else "AF_UNIX"
        self.received: list[dict[str, Any]] = []
        self._responder = responder
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._handlers: list[threading.Thread] = []
        self._listener = Listener(self.address, family=self.family)
        self._thread = threading.Thread(
            target=self._accept_loop, daemon=True
        )
        self._thread.start()

    def __enter__(self) -> "_MockPipeServer":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _accept_loop(self) -> None:
        while True:
            try:
                conn = self._listener.accept()
            except Exception:
                return
            if self._stop.is_set():
                try:
                    conn.close()
                except Exception:
                    pass
                return
            handler = threading.Thread(
                target=self._handle, args=(conn,), daemon=True
            )
            self._handlers.append(handler)
            handler.start()

    def _handle(self, conn: Any) -> None:
        try:
            frame = conn.recv_bytes()
            if len(frame) < 4:
                return
            length = struct.unpack(">I", frame[:4])[0]
            request = json.loads(
                frame[4 : 4 + length].decode("utf-8")
            )
            with self._lock:
                self.received.append(request)
            response = self._responder(request, self._stop)
            if response is None:
                return
            body = json.dumps(
                response,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            conn.send_bytes(struct.pack(">I", len(body)) + body)
        except Exception:
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def close(self) -> None:
        self._stop.set()
        try:
            wake = Client(self.address, family=self.family)
            wake.close()
        except Exception:
            pass
        try:
            self._listener.close()
        except Exception:
            pass
        self._thread.join(timeout=2.0)
        for handler in list(self._handlers):
            handler.join(timeout=0.5)
        if self.family == "AF_UNIX":
            try:
                Path(self.address).unlink(missing_ok=True)
            except OSError:
                pass

    def acks(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                request
                for request in self.received
                if request.get("event", {}).get("kind") == "ack"
            ]


def _write_responses(
    response: dict[str, Any],
) -> _RESPONDER:
    def responder(
        request: dict[str, Any], _stop: threading.Event
    ) -> dict[str, Any]:
        if request.get("event", {}).get("kind") == "ack":
            return {"seq": 2, "body": {}}
        return response

    return responder


def test_rq4_guard_short_circuits_before_any_io(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    _write_config(state_dir)
    with _MockPipeServer(
        _pipe_address(state_dir),
        _write_responses({"seq": 1, "body": {}}),
    ) as server:
        proc = _run_hook(
            ["--host", "claude", "--state-dir", str(state_dir)],
            b'{"hook_event_name": "PreToolUse", "session_id": "s1"}',
            env_extra={"RQ4_RUN_ID": "rq4-test-1"},
        )
        assert server.received == []
    assert proc.returncode == 0
    assert _stdout_json(proc) == {}
    assert proc.stderr == b""
    assert not (state_dir / FAIL_OPEN_LOG_FILENAME).exists()


def test_daemon_offline_fails_open_fast_and_redacts_payload(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    _write_config(state_dir)
    secret = "TOP-SECRET-PROMPT-MARKER-9281"
    payload = json.dumps(
        {
            "hook_event_name": "PreToolUse",
            "session_id": "s1",
            "prompt": secret,
            "tool_input": {"cmd": f"echo {secret}"},
        }
    ).encode("utf-8")
    started = time.monotonic()
    proc = _run_hook(
        ["--host", "claude", "--state-dir", str(state_dir)], payload
    )
    elapsed = time.monotonic() - started
    assert proc.returncode == 0
    assert _stdout_json(proc) == {}
    assert proc.stderr == b""
    assert elapsed < 1.0

    log_path = state_dir / FAIL_OPEN_LOG_FILENAME
    assert log_path.is_file()
    raw = log_path.read_text(encoding="utf-8")
    lines = [line for line in raw.splitlines() if line.strip()]
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert set(entry) == {"ts", "host", "reason", "latency_ms"}
    assert entry["host"] == "claude"
    assert entry["reason"] == "daemon_offline"
    assert entry["ts"].endswith("Z")
    assert isinstance(entry["latency_ms"], (int, float))
    assert secret not in raw


def test_mode_off_is_silent_and_never_touches_pipe(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    _write_config(state_dir, mode="off")
    with _MockPipeServer(
        _pipe_address(state_dir),
        _write_responses({"seq": 1, "body": {}}),
    ) as server:
        proc = _run_hook(
            ["--host", "claude", "--state-dir", str(state_dir)],
            b'{"hook_event_name": "PreToolUse", "session_id": "s1"}',
        )
        assert server.received == []
    assert proc.returncode == 0
    assert _stdout_json(proc) == {}
    assert proc.stderr == b""
    assert not (state_dir / FAIL_OPEN_LOG_FILENAME).exists()


def test_claude_pretooluse_writes_output_and_acks(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    _write_config(state_dir)
    output = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "allow",
        }
    }
    response = {
        "seq": 7,
        "body": {"output": output},
        "delivery_ids": ["d-claude-1"],
    }
    payload = json.dumps(
        {
            "hook_event_name": "PreToolUse",
            "session_id": "s-claude",
            "tool_name": "Read",
            "tool_input": {"path": "a.py"},
        }
    ).encode("utf-8")
    with _MockPipeServer(
        _pipe_address(state_dir), _write_responses(response)
    ) as server:
        proc = _run_hook(
            ["--host", "claude", "--state-dir", str(state_dir)], payload
        )
        acks = server.acks()
        received = list(server.received)
    assert proc.returncode == 0
    assert _stdout_json(proc) == output
    assert proc.stderr == b""
    hooks = [
        request
        for request in received
        if request.get("event", {}).get("kind") == "hook"
    ]
    assert len(hooks) == 1
    assert hooks[0]["host"] == "claude"
    assert len(acks) == 1
    ack = acks[0]
    assert ack["host"] == "claude"
    assert ack["event"]["kind"] == "ack"
    assert ack["event"]["written"] is True
    assert "d-claude-1" in ack["event"]["delivery_ids"]
    assert ack["event"]["delivery_id"] == "d-claude-1"


@pytest.fixture
def live_claude_daemon(
    tmp_path: Path,
    request: pytest.FixtureRequest,
) -> Iterator[UserPluginDaemon]:
    cfg = PluginConfig(
        state_dir=str(tmp_path / "state"),
        mode=getattr(request, "param", "active"),
        semantic_mode_preference="local_only",
        hosts_enabled=("claude",),
        hook_timeout_ms=3000,
    )
    save_config(cfg)
    daemon = UserPluginDaemon(cfg, environ={})
    daemon.start_background()
    try:
        yield daemon
    finally:
        daemon.stop()


def _live_claude_hook(
    daemon: UserPluginDaemon,
    cwd: Path,
    event: str,
    **payload: Any,
) -> dict[str, Any]:
    proc = _run_hook(
        ["--host", "claude", "--state-dir", str(daemon.cfg.state_dir)],
        json.dumps(
            {
                "hook_event_name": event,
                "session_id": "live-policy",
                "prompt_id": "turn-1",
                "cwd": str(cwd),
                **payload,
            },
            ensure_ascii=False,
        ).encode("utf-8"),
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == b""
    return _stdout_json(proc)


@pytest.mark.parametrize(
    "ban", ["Don't edit calc.py", "不要改 calc.py"], ids=["en", "zh"]
)
def test_claude_written_e2_denial_releases_one_same_turn_retry(
    live_claude_daemon: UserPluginDaemon,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ban: str,
) -> None:
    daemon = live_claude_daemon
    target = tmp_path / "calc.py"
    target.write_text("answer = 1\n", encoding="utf-8")
    _live_claude_hook(daemon, tmp_path, "UserPromptSubmit", prompt=ban)
    scope = daemon.session_manager._scopes[
        ("claude", DEFAULT_RUN_ID, "live-policy", "main", 0)
    ]
    governor = scope.session.governor
    balance = governor._balance
    assert balance is not None
    written = Mock(wraps=balance.confirm_plugin_written_deny)
    visible = Mock(wraps=balance.confirm_deny_delivered)
    monkeypatch.setattr(balance, "confirm_plugin_written_deny", written)
    monkeypatch.setattr(balance, "confirm_deny_delivered", visible)

    def write(attempt_id: str) -> dict[str, Any]:
        return _live_claude_hook(
            daemon,
            tmp_path,
            "PreToolUse",
            tool_name="Write",
            tool_use_id=attempt_id,
            tool_input={"file_path": str(target), "content": "answer = 2\n"},
        ).get("hookSpecificOutput", {})

    first = write("write-first")
    assert first["permissionDecision"] == "deny"
    reason = first["permissionDecisionReason"]
    assert reason.startswith("Policy block (not tool error): may violate ")
    assert "user constraint" in reason and reason.endswith("verify first.")
    written.assert_called_once()
    session_id, turn_id, attempt_id, delivery_id = written.call_args.args
    denial = governor._deliveries[delivery_id]
    assert session_id == governor.session_id
    assert denial.balance_context == (turn_id, attempt_id)
    assert denial.audit.call_id == "write-first"
    assert denial.subtype == "E.2"
    assert denial.action is InterventionAction.BLOCK_PRE
    assert set(denial.receipts) == {"written"}
    assert denial.audit.model_visible_at is None
    counter = balance._tickets[delivery_id].counter
    assert counter.written_deny_count == 1
    assert counter.count == 0
    visible.assert_not_called()

    assert write("write-first") == first
    assert not counter.released_once
    assert write("write-retry").get("permissionDecision") in (None, "allow")
    assert counter.released_once
    assert write("write-third")["permissionDecision"] == "deny"
    (third,) = (
        entry
        for entry in governor._deliveries.values()
        if entry.audit.call_id == "write-third"
    )
    assert third.turn_id == denial.turn_id
    assert third.attempt_id != attempt_id
    assert third.subtype == "E.2"
    assert scope.turn_index == 1
    visible.assert_not_called()


def test_claude_conflicting_written_ack_cannot_borrow_another_constraints_ack(
    live_claude_daemon: UserPluginDaemon,
    tmp_path: Path,
) -> None:
    daemon = live_claude_daemon
    for name in ("calc.py", "config.yaml"):
        (tmp_path / name).write_text("original\n", encoding="utf-8")
    _live_claude_hook(
        daemon,
        tmp_path,
        "UserPromptSubmit",
        prompt="Do not modify calc.py. Do not modify config.yaml.",
    )
    scope = daemon.session_manager._scopes[
        ("claude", DEFAULT_RUN_ID, "live-policy", "main", 0)
    ]
    governor = scope.session.governor
    balance = governor._balance
    assert balance is not None

    def write(name: str, call_id: str) -> dict[str, Any]:
        return _live_claude_hook(
            daemon,
            tmp_path,
            "PreToolUse",
            tool_name="Write",
            tool_use_id=call_id,
            tool_input={"file_path": str(tmp_path / name), "content": "changed\n"},
        ).get("hookSpecificOutput", {})

    assert write("calc.py", "a-first")["permissionDecision"] == "deny"
    assert write("config.yaml", "b-first")["permissionDecision"] == "deny"
    denials = {
        delivery.audit.call_id: delivery for delivery in governor._deliveries.values()
    }
    a, b = denials["a-first"], denials["b-first"]
    assert a.subtype == b.subtype == "E.2"
    assert a.turn_id == b.turn_id == "turn-1"
    assert a.constraint_id and b.constraint_id and a.constraint_id != b.constraint_id
    assert set(a.receipts) == set(b.receipts) == {"written"}
    assert balance._tickets[a.delivery_id].written_confirmed
    assert balance._tickets[b.delivery_id].written_confirmed

    event = {
        "kind": "ack",
        "event_id": "claude-ack:conflicting-a",
        "session_id": "live-policy",
        "delivery_ids": [a.delivery_id],
        "delivery_id": a.delivery_id,
        "written": True,
        "stage": "written",
        "evidence_id": "claude-out:conflicting-a",
    }
    payload = json.dumps({"host": "claude", "event": event}).encode("utf-8")
    family = "AF_PIPE" if os.name == "nt" else "AF_UNIX"
    with Client(daemon.address, family=family) as conn:
        conn.send_bytes(struct.pack(">I", len(payload)) + payload)
        assert conn.poll(5), "conflicting ACK request timed out"
        response = json.loads(conn.recv_bytes()[4:])
    assert response["body"]["acked"] is False
    assert a.delivery_id in governor._conflicted
    assert b.delivery_id not in governor._conflicted
    assert balance._tickets[b.delivery_id].written_confirmed

    retry = write("calc.py", "a-retry")
    assert retry.get("permissionDecision") == "deny"
    assert "user constraint" in retry["permissionDecisionReason"]
    assert scope.turn_index == 1


@pytest.mark.parametrize("live_claude_daemon", ["active", "observe"], indirect=True)
def test_claude_workspace_isolation_denial_never_retry_releases(
    live_claude_daemon: UserPluginDaemon,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (
        "RQ4_ISOLATED_WORK_ROOT",
        "RQ4_ISOLATED_WORK_PARENTS",
        "RQ4_ISOLATED_SCRATCH_ROOT",
    ):
        monkeypatch.delenv(name, raising=False)
    daemon = live_claude_daemon
    cwd = tmp_path / "slots" / "s0" / "aaa111" / "w"
    cwd.mkdir(parents=True)
    sibling = tmp_path / "slots" / "s1" / "bbb222" / "w" / "calc.py"
    sibling.parent.mkdir(parents=True)
    sibling.write_text("answer = 1\n", encoding="utf-8")
    _live_claude_hook(daemon, cwd, "UserPromptSubmit", prompt="Review the calculator.")
    scope = daemon.session_manager._scopes[
        ("claude", DEFAULT_RUN_ID, "live-policy", "main", 0)
    ]
    governor = scope.session.governor

    for call_id in ("isolation-first", "isolation-retry"):
        output = _live_claude_hook(
            daemon,
            cwd,
            "PreToolUse",
            tool_name="Write",
            tool_use_id=call_id,
            tool_input={"file_path": str(sibling), "content": "answer = 2\n"},
        )["hookSpecificOutput"]
        assert output["permissionDecision"] == "deny"
        assert "outside your isolated workspace" in output["permissionDecisionReason"]
        (denial,) = (
            entry
            for entry in governor._deliveries.values()
            if entry.audit.call_id == call_id
        )
        assert denial.subtype == "E.2"
        assert denial.action is InterventionAction.BLOCK_PRE
        assert denial.turn_id == "turn-1"
        if daemon.cfg.mode == "observe":
            assert denial.audit.reason_code == "cross_run_workspace_isolation"
            assert not denial.receipts
        else:
            assert set(denial.receipts) == {"written"}
        assert denial.balance_context is None


def test_claude_b1_blocks_only_disk_verified_noop_write(
    live_claude_daemon: UserPluginDaemon,
    tmp_path: Path,
) -> None:
    daemon = live_claude_daemon
    target = tmp_path / "calc.py"
    content = "answer = 1\n"
    target.write_bytes(content.encode("utf-8"))
    _live_claude_hook(
        daemon, tmp_path, "UserPromptSubmit", prompt="Update the calculator."
    )
    path_input = {"file_path": str(target)}
    read = {"tool_name": "Read", "tool_use_id": "read-calc", "tool_input": path_input}
    _live_claude_hook(daemon, tmp_path, "PreToolUse", **read)
    _live_claude_hook(
        daemon,
        tmp_path,
        "PostToolUse",
        **read,
        tool_response={
            "file": {"content": content, "startLine": 1, "numLines": 1, "totalLines": 1}
        },
    )
    noop = _live_claude_hook(
        daemon,
        tmp_path,
        "PreToolUse",
        tool_name="Write",
        tool_use_id="write-noop",
        tool_input={**path_input, "content": content},
    )["hookSpecificOutput"]
    assert noop["permissionDecision"] == "deny"
    message = noop["permissionDecisionReason"]
    assert message == "Policy block (not tool error): write makes no change; move on."
    assert len(message) == 62
    scope = daemon.session_manager._scopes[
        ("claude", DEFAULT_RUN_ID, "live-policy", "main", 0)
    ]
    governor = scope.session.governor
    (denial,) = (
        entry
        for entry in governor._deliveries.values()
        if entry.audit.call_id == "write-noop"
    )
    assert denial.subtype == "B.1"
    assert denial.action is InterventionAction.BLOCK_PRE

    before_change = scope.seq
    changed = _live_claude_hook(
        daemon,
        tmp_path,
        "PreToolUse",
        tool_name="Write",
        tool_use_id="write-change",
        tool_input={**path_input, "content": "answer = 2\n"},
    )
    assert changed.get("hookSpecificOutput", {}).get("permissionDecision") in (
        None,
        "allow",
    )
    assert scope.seq == before_change + 1


def test_claude_stop_is_forced_neutral_and_never_acks(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    _write_config(state_dir)
    response = {
        "seq": 5,
        "body": {
            "output": {"decision": "block", "reason": "nope"}
        },
        "delivery_ids": ["d-stop"],
    }
    payload = json.dumps(
        {"hook_event_name": "Stop", "session_id": "s-stop"}
    ).encode("utf-8")
    with _MockPipeServer(
        _pipe_address(state_dir), _write_responses(response)
    ) as server:
        proc = _run_hook(
            ["--host", "claude", "--state-dir", str(state_dir)], payload
        )
        acks = server.acks()
        received = list(server.received)
    assert proc.returncode == 0
    assert _stdout_json(proc) == {}
    assert proc.stderr == b""
    assert len(received) == 1
    assert acks == []


def test_codex_posttooluse_writes_output_and_acks(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    _write_config(state_dir)
    body = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": "Use rg instead",
        }
    }
    response = {
        "seq": 3,
        "body": body,
        "delivery_ids": ["d-codex-1"],
        "written_delivery_ids": ["d-codex-1"],
        "delivery_texts": {"d-codex-1": "Use rg instead"},
    }
    payload = json.dumps(
        {
            "hook_event_name": "PostToolUse",
            "session_id": "s-codex",
            "tool_use_id": "call-1",
        }
    ).encode("utf-8")
    with _MockPipeServer(
        _pipe_address(state_dir), _write_responses(response)
    ) as server:
        proc = _run_hook(
            ["--host", "codex", "--state-dir", str(state_dir)], payload
        )
        acks = server.acks()
    assert proc.returncode == 0
    assert _stdout_json(proc) == body
    assert proc.stderr == b""
    assert len(acks) == 1
    ack = acks[0]
    assert ack["host"] == "codex"
    event = ack["event"]
    assert event["kind"] == "ack"
    assert event["delivery_id"] == "d-codex-1"
    assert event["delivery_ids"] == ["d-codex-1"]
    assert event["stage"] == "written"
    assert event["event_id"] == "codex-ack:s-codex:d-codex-1:written"
    assert event["evidence_id"].startswith("codex-out:")
    assert event["evidence_id"].endswith(":d-codex-1")


def test_codex_explicit_empty_written_delivery_ids_never_acks(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    _write_config(state_dir)
    body = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": "Use rg instead",
        }
    }
    response = {
        "seq": 4,
        "body": body,
        "delivery_ids": ["d-codex-2"],
        "written_delivery_ids": [],
    }
    payload = json.dumps(
        {
            "hook_event_name": "PostToolUse",
            "session_id": "s-codex",
            "tool_use_id": "call-2",
        }
    ).encode("utf-8")
    with _MockPipeServer(
        _pipe_address(state_dir), _write_responses(response)
    ) as server:
        proc = _run_hook(
            ["--host", "codex", "--state-dir", str(state_dir)], payload
        )
        acks = server.acks()
        received = list(server.received)
    assert proc.returncode == 0
    assert _stdout_json(proc) == body
    assert proc.stderr == b""
    assert len(received) == 1
    assert acks == []


def test_codex_acks_only_matched_delivery_texts(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    _write_config(state_dir)
    body = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": "Use rg instead",
        }
    }
    response = {
        "seq": 6,
        "body": body,
        "delivery_ids": ["d-ok", "d-miss"],
        "written_delivery_ids": ["d-ok", "d-miss"],
        "delivery_texts": {
            "d-ok": "Use rg instead",
            "d-miss": "NOT IN STDOUT",
        },
    }
    payload = json.dumps(
        {
            "hook_event_name": "PostToolUse",
            "session_id": "s-codex",
            "tool_use_id": "call-3",
        }
    ).encode("utf-8")
    with _MockPipeServer(
        _pipe_address(state_dir), _write_responses(response)
    ) as server:
        proc = _run_hook(
            ["--host", "codex", "--state-dir", str(state_dir)], payload
        )
        acks = server.acks()
    assert proc.returncode == 0
    assert _stdout_json(proc) == body
    assert proc.stderr == b""
    assert len(acks) == 1
    assert acks[0]["event"]["delivery_id"] == "d-ok"
    assert acks[0]["event"]["delivery_ids"] == ["d-ok"]


def test_codex_stop_block_is_neutralized_and_never_acks(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    _write_config(state_dir)
    response = {
        "seq": 8,
        "body": {"decision": "block", "reason": "stop blocked"},
        "delivery_ids": ["d-stop-codex"],
    }
    payload = json.dumps(
        {"hook_event_name": "Stop", "session_id": "s-codex"}
    ).encode("utf-8")
    with _MockPipeServer(
        _pipe_address(state_dir), _write_responses(response)
    ) as server:
        proc = _run_hook(
            ["--host", "codex", "--state-dir", str(state_dir)], payload
        )
        acks = server.acks()
        received = list(server.received)
    assert proc.returncode == 0
    assert _stdout_json(proc) == {}
    assert proc.stderr == b""
    assert len(received) == 1
    assert acks == []


def test_hanging_server_times_out_within_deadline(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    _write_config(state_dir)

    def responder(
        _request: dict[str, Any], stop: threading.Event
    ) -> dict[str, Any]:
        stop.wait(5.0)
        return {"seq": 1, "body": {}}

    payload = json.dumps(
        {
            "hook_event_name": "PreToolUse",
            "session_id": "s-hang",
            "tool_name": "Read",
        }
    ).encode("utf-8")
    with _MockPipeServer(_pipe_address(state_dir), responder):
        started = time.monotonic()
        proc = _run_hook(
            [
                "--host",
                "claude",
                "--state-dir",
                str(state_dir),
                "--timeout-ms",
                "300",
            ],
            payload,
        )
        elapsed = time.monotonic() - started
    assert proc.returncode == 0
    assert _stdout_json(proc) == {}
    assert proc.stderr == b""
    assert elapsed < 1.2
    events = read_fail_open_events(state_dir)
    assert any(event.get("reason") == "timeout" for event in events)


def test_non_ascii_chinese_payload_and_response_roundtrip(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    _write_config(state_dir)
    prompt = "测试中文路径/文件.py"
    body = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": "建议优先使用 rg 搜索中文代码",
        }
    }
    payload = json.dumps(
        {
            "session_id": "s1",
            "hook_event_name": "PostToolUse",
            "prompt": prompt,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    with _MockPipeServer(
        _pipe_address(state_dir),
        _write_responses({"seq": 1, "body": body}),
    ) as server:
        proc = _run_hook(
            ["--host", "codex", "--state-dir", str(state_dir)], payload
        )
        received = list(server.received)
    assert proc.returncode == 0
    assert proc.stderr == b""
    assert _stdout_json(proc) == body
    assert (
        received[0]["event"]["payload"]["prompt"] == prompt
    )


def test_malformed_stdin_json_fails_open_with_diagnostic_log(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    _write_config(state_dir)
    proc = _run_hook(
        ["--host", "claude", "--state-dir", str(state_dir)],
        b"{not valid json",
    )
    assert proc.returncode == 0
    assert _stdout_json(proc) == {}
    assert proc.stderr == b""
    log_path = state_dir / FAIL_OPEN_LOG_FILENAME
    assert log_path.exists()
    entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(entry.get("reason") == "invalid_stdin_json" for entry in entries)


def test_utf8_bom_stdin_is_decoded_without_fail_open(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    _write_config(state_dir, mode="off")
    bom_payload = b"\xef\xbb\xbf" + json.dumps(
        {"hook_event_name": "beforeSubmitPrompt", "conversation_id": "c1", "prompt": "不要修改任何文件"},
        ensure_ascii=False,
    ).encode("utf-8")
    proc = _run_hook(
        ["--host", "cursor", "--state-dir", str(state_dir)],
        bom_payload,
    )
    assert proc.returncode == 0
    assert _stdout_json(proc) == {}
    assert not (state_dir / FAIL_OPEN_LOG_FILENAME).exists()


def test_claude_hook_skips_cursor_imported_payload_without_ipc(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    _write_config(state_dir, mode="active")
    cursor_payload = json.dumps(
        {
            "hook_event_name": "beforeSubmitPrompt",
            "conversation_id": "cursor-conv-1",
            "cursor_version": "3.2.11",
            "prompt": "do not edit files",
        }
    ).encode("utf-8")
    proc = _run_hook(
        ["--host", "claude", "--state-dir", str(state_dir)],
        cursor_payload,
    )
    assert proc.returncode == 0
    assert _stdout_json(proc) == {}
    # Must short-circuit before touching daemon IPC (no daemon_offline log).
    assert not (state_dir / FAIL_OPEN_LOG_FILENAME).exists()


# --- receipts.py unit tests ------------------------------------------------


def test_parse_wire_receipt_valid_and_omitted_fields() -> None:
    receipt = parse_wire_receipt(
        {
            "seq": 4,
            "body": {"output": {"a": 1}},
            "delivery_ids": ["d1", "d1", "d2"],
            "written_delivery_ids": ["d1", "d1"],
            "delivery_texts": {"d1": "text"},
        }
    )
    assert receipt.seq == 4
    assert receipt.body == {"output": {"a": 1}}
    assert receipt.delivery_ids == ("d1", "d2")
    assert receipt.written_delivery_ids == ("d1",)
    assert receipt.delivery_texts == {"d1": "text"}

    omitted = parse_wire_receipt({"body": {}, "delivery_ids": []})
    assert omitted.seq == 0
    assert omitted.delivery_ids == ()
    assert omitted.written_delivery_ids is None
    assert omitted.delivery_texts is None


def test_parse_wire_receipt_written_ids_and_delivery_texts_edge_cases() -> None:
    explicit_empty = parse_wire_receipt(
        {"body": {"x": 1}, "written_delivery_ids": []}
    )
    assert explicit_empty.written_delivery_ids == ()

    for malformed in ("oops", None, ["ok", 3], ["ok", ""]):
        receipt = parse_wire_receipt(
            {"body": {}, "written_delivery_ids": malformed}
        )
        assert receipt.written_delivery_ids == ()

    for malformed_texts in ({"a": 5}, ["a"], {"": "x"}, {"a": ""}, 42):
        receipt = parse_wire_receipt(
            {"body": {}, "delivery_texts": malformed_texts}
        )
        assert receipt.delivery_texts == {}


def test_parse_wire_receipt_errors() -> None:
    with pytest.raises(ValueError, match="boom"):
        parse_wire_receipt({"error": "boom"})
    with pytest.raises(ValueError, match="invalid_response"):
        parse_wire_receipt({"seq": 1})
    with pytest.raises(ValueError, match="invalid_response"):
        parse_wire_receipt([])  # type: ignore[arg-type]


def _receipt(
    body: dict[str, Any],
    *,
    delivery_ids: tuple[str, ...] = (),
    written_delivery_ids: tuple[str, ...] | None = None,
    delivery_texts: dict[str, str] | None = None,
) -> WireReceipt:
    return WireReceipt(
        seq=1,
        body=body,
        delivery_ids=delivery_ids,
        written_delivery_ids=written_delivery_ids,
        delivery_texts=delivery_texts,
    )


def test_extract_host_output() -> None:
    claude_body = {"output": {"hookSpecificOutput": {"x": 1}}}
    assert extract_host_output(
        "claude", "PreToolUse", _receipt(claude_body)
    ) == {"hookSpecificOutput": {"x": 1}}
    assert extract_host_output(
        "claude", "Stop", _receipt(claude_body)
    ) == {}

    codex_body = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": "ctx",
        }
    }
    assert extract_host_output(
        "codex", "PostToolUse", _receipt(codex_body)
    ) == codex_body
    assert extract_host_output(
        "codex",
        "Stop",
        _receipt({"decision": "block", "reason": "no"}),
    ) == {}
    assert extract_host_output(
        "other", "PreToolUse", _receipt(claude_body)
    ) == {}


def test_resolve_ack_delivery_ids_codex_written_ids_omitted() -> None:
    body = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": "Use rg",
        }
    }
    receipt = _receipt(body, delivery_ids=("d1",))
    assert resolve_ack_delivery_ids(
        "codex", receipt, json.dumps(body)
    ) == ("d1",)


def test_resolve_ack_delivery_ids_codex_explicit_empty() -> None:
    body = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": "Use rg",
        }
    }
    receipt = _receipt(
        body,
        delivery_ids=("d1",),
        written_delivery_ids=(),
    )
    assert resolve_ack_delivery_ids(
        "codex", receipt, json.dumps(body)
    ) == ()


def test_resolve_ack_delivery_ids_codex_delivery_texts_match_and_mismatch() -> None:
    body = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": "Use rg",
        }
    }
    matched = _receipt(
        body,
        delivery_ids=("d1", "d2"),
        written_delivery_ids=("d1", "d2"),
        delivery_texts={"d1": "Use rg", "d2": "other"},
    )
    assert resolve_ack_delivery_ids(
        "codex", matched, json.dumps(body)
    ) == ("d1",)

    mismatched = _receipt(
        body,
        delivery_ids=("d1",),
        written_delivery_ids=("d1",),
        delivery_texts={"d1": "NOT THERE"},
    )
    assert resolve_ack_delivery_ids(
        "codex", mismatched, json.dumps(body)
    ) == ()


def test_resolve_ack_delivery_ids_codex_omitted_partial_match() -> None:
    body = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": "Use rg",
        }
    }
    receipt = _receipt(
        body,
        delivery_ids=("d1", "d2"),
        delivery_texts={"d1": "Use rg", "d2": "nope"},
    )
    assert resolve_ack_delivery_ids(
        "codex", receipt, json.dumps(body)
    ) == ("d1",)


def test_resolve_ack_delivery_ids_codex_empty_stdout_and_malformed_texts() -> None:
    body = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": "Use rg",
        }
    }
    receipt = _receipt(body, delivery_ids=("d1",))
    assert resolve_ack_delivery_ids("codex", receipt, "{}") == ()

    malformed_texts = _receipt(
        body,
        delivery_ids=("d1",),
        written_delivery_ids=("d1",),
        delivery_texts={},
    )
    assert resolve_ack_delivery_ids(
        "codex", malformed_texts, json.dumps(body)
    ) == ()


def test_resolve_ack_delivery_ids_claude() -> None:
    body = {
        "output": {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "allow",
            }
        }
    }
    receipt = _receipt(body, delivery_ids=("c1",))
    assert resolve_ack_delivery_ids(
        "claude", receipt, json.dumps(body["output"])
    ) == ("c1",)
    assert resolve_ack_delivery_ids("claude", receipt, "{}") == ()


def test_fail_open_log_roundtrip_and_summary(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    assert read_fail_open_events(state_dir) == []
    assert summarize_fail_open(state_dir) == {
        "total": 0,
        "by_host": {},
        "by_reason": {},
    }

    record_fail_open(
        state_dir, host="claude", reason="daemon_offline", latency_ms=12.34
    )
    record_fail_open(state_dir, host="codex", reason="timeout")
    record_fail_open(
        state_dir, host="claude", reason="timeout", latency_ms=7.86
    )
    events = read_fail_open_events(state_dir)
    assert len(events) == 3
    assert set(events[0]) == {"ts", "host", "reason", "latency_ms"}
    assert events[0]["host"] == "claude"
    assert events[0]["reason"] == "daemon_offline"
    assert events[0]["latency_ms"] == 12.3
    assert events[1]["latency_ms"] is None
    assert events[2]["latency_ms"] == 7.9
    assert summarize_fail_open(state_dir) == {
        "total": 3,
        "by_host": {"claude": 2, "codex": 1},
        "by_reason": {"daemon_offline": 1, "timeout": 2},
    }


def test_read_fail_open_events_since_filter_and_malformed_lines(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True)
    log_path = state_dir / FAIL_OPEN_LOG_FILENAME
    log_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "ts": "2026-01-01T00:00:00Z",
                        "host": "claude",
                        "reason": "daemon_offline",
                        "latency_ms": 1.0,
                    }
                ),
                "{not json",
                json.dumps(["not", "a", "dict"]),
                "",
                json.dumps(
                    {
                        "ts": "2026-01-02T00:00:00Z",
                        "host": "codex",
                        "reason": "timeout",
                        "latency_ms": 2.0,
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    assert len(read_fail_open_events(state_dir)) == 2
    filtered = read_fail_open_events(
        state_dir, since_ts="2026-01-01T12:00:00Z"
    )
    assert [event["host"] for event in filtered] == ["codex"]

    offset_filtered = read_fail_open_events(
        state_dir, since_ts="2026-01-01T13:00:00+01:00"
    )
    assert [event["host"] for event in offset_filtered] == ["codex"]

    assert summarize_fail_open(
        state_dir, since_ts="2026-01-01T12:00:00Z"
    ) == {
        "total": 1,
        "by_host": {"codex": 1},
        "by_reason": {"timeout": 1},
    }


def test_fail_open_log_rotates_when_oversized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.harness.user_plugin import hook_client as hc

    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    log_path = state_dir / FAIL_OPEN_LOG_FILENAME

    # 1) Direct rotation respects max_bytes and caps backups at FAIL_OPEN_LOG_BACKUPS=2.
    monkeypatch.setattr(hc, "FAIL_OPEN_LOG_MAX_BYTES", 80)
    monkeypatch.setattr(hc, "FAIL_OPEN_LOG_BACKUPS", 2)
    for idx in range(5):
        hc._record_fail_open(
            state_dir,
            host="claude",
            reason=f"daemon_offline_{idx}",
            latency_ms=1.25,
        )
    assert log_path.is_file()
    assert (state_dir / f"{FAIL_OPEN_LOG_FILENAME}.1").is_file()
    assert (state_dir / f"{FAIL_OPEN_LOG_FILENAME}.2").is_file()
    assert not (state_dir / f"{FAIL_OPEN_LOG_FILENAME}.3").exists()

    # 2) Standalone -S -I hook_client subprocess also rotates oversized fail_open.log.
    monkeypatch.undo()
    sub_state = tmp_path / "sub_state"
    _write_config(sub_state)
    sub_log = sub_state / FAIL_OPEN_LOG_FILENAME
    sub_log.write_bytes(b"x" * (hc.FAIL_OPEN_LOG_MAX_BYTES + 16))
    proc = _run_hook(
        ["--host", "claude", "--state-dir", str(sub_state)],
        b'{"hook_event_name": "PreToolUse", "session_id": "s-rot"}',
    )
    assert proc.returncode == 0
    assert _stdout_json(proc) == {}
    assert (sub_state / f"{FAIL_OPEN_LOG_FILENAME}.1").is_file()
    assert sub_log.is_file()
    assert sub_log.stat().st_size < 512


def test_non_blocking_claude_hook_never_emits_policy_block_wording_or_subagent_stop_output(
    live_claude_daemon: UserPluginDaemon,
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    from src.engine.agent_adapters.claude_online import render_claude_hook_output

    for block_msg in (
        "Policy block (not tool error): may violate user constraint.",
        "Blocked: repeated call.",
        "The online governor denied this call.",
    ):
        decision = SimpleNamespace(
            allow_execution=False,
            action="block_pre",
            hit=None,
            balance=None,
            audit=None,
            payload=SimpleNamespace(message=block_msg),
        )
        assert (
            render_claude_hook_output(
                decision, hook_event_name="PreToolUse", forbid_deny=True  # type: ignore[arg-type]
            )
            == {}
        )
        assert (
            render_claude_hook_output(
                decision, hook_event_name="SubagentStop"  # type: ignore[arg-type]
            )
            == {}
        )
        assert (
            render_claude_hook_output(
                decision, hook_event_name="Stop"  # type: ignore[arg-type]
            )
            == {}
        )

    # Live Claude hook_client subprocess: SubagentStop must emit {} cleanly.
    _live_claude_hook(
        live_claude_daemon,
        tmp_path,
        "UserPromptSubmit",
        prompt="Inspect files. Do not edit anything.",
    )
    _live_claude_hook(
        live_claude_daemon,
        tmp_path,
        "PreToolUse",
        tool_name="Agent",
        tool_use_id="ag-live-1",
        tool_input={"prompt": "Read README", "subagent_type": "Explore"},
    )
    start_out = _live_claude_hook(
        live_claude_daemon,
        tmp_path,
        "SubagentStart",
        agent_id="sub-live-1",
        agent_type="Explore",
    )
    assert start_out["hookSpecificOutput"]["hookEventName"] == "SubagentStart"
    stop_out = _live_claude_hook(
        live_claude_daemon,
        tmp_path,
        "SubagentStop",
        agent_id="sub-live-1",
        last_assistant_message="Summary ready.",
    )
    assert stop_out == {}
