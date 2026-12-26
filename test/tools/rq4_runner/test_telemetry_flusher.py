"""Stage 1 (S1-06): TelemetryFlusher, pending->terminal, RO cold recovery, and seal_manifest tests."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from src.harness.experiment_storage import (
    ensure_experiment_tree,
    resolve_experiment_root,
    run_artifact_paths,
)
from src.harness.native_log_converter import ConvertedRunTelemetry
from src.harness.receipt_store import Receipt, ReceiptStore, SessionKey

ROOT = Path(__file__).resolve().parents[3]
FLUSHER_PATH = ROOT / "tools" / "rq4-runner" / "telemetry_flusher.py"
FACTORY_DIR = ROOT / "tools" / "rq4-factory"


def _load_flusher():
    spec = importlib.util.spec_from_file_location("rq4_telemetry_flusher", FLUSHER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rq4_telemetry_flusher"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_workspace_packer():
    if str(FACTORY_DIR) not in sys.path:
        sys.path.insert(0, str(FACTORY_DIR))
    import workspace_packer

    return workspace_packer


def test_flusher_pending_terminal_denied_ro_cold_recovery_and_seal(
    tmp_path: Path,
) -> None:
    flusher_mod = _load_flusher()
    root = resolve_experiment_root(tmp_path / "exp", allow_test_tmp=True)
    ensure_experiment_tree(root)
    rpaths = run_artifact_paths(
        root, "b-1", "T0226_rbtree-lab", "claude", "full", 0, "run-flush-1"
    )
    rpaths.telemetry_dir.mkdir(parents=True, exist_ok=True)
    rpaths.w1_dir.mkdir(parents=True, exist_ok=True)
    rpaths.judge_dir.mkdir(parents=True, exist_ok=True)
    (rpaths.w1_dir / "final_response.md").write_text("Done.", encoding="utf-8")

    # Seed ReceiptStore v2
    store = ReceiptStore(rpaths.telemetry_dir)
    key = SessionKey(
        host="claude",
        run_id="run-flush-1",
        session_id="sess-1",
        actor="main",
        generation=0,
        arm="full",
        revision="rq4-v1.1-provisional",
        version="2.1.335.0",
    )
    store.transact(
        key,
        epoch=0,
        event_id="ev-1",
        digest="dig-1",
        apply=lambda seq: Receipt(seq=seq, body={"decision": "deny"}, delivery_ids=("d1",)),
    )

    flusher = flusher_mod.TelemetryFlusher(rpaths, tmp_dir=root / "tmp")
    emitter = flusher.make_tool_overhead_emitter()

    # Pending (revision=0) -> Terminal (revision=1)
    emitter(
        {
            "attempt_id": ["run-flush-1", "main", "f6-1", 1],
            "role": "tool_f6",
            "model_id": "deepseek-chat",
            "revision": 0,
            "lifecycle": "pending",
            "status": "unknown",
            "usage": {},
        }
    )
    emitter(
        {
            "attempt_id": ["run-flush-1", "main", "f6-1", 1],
            "role": "tool_f6",
            "model_id": "deepseek-chat",
            "revision": 1,
            "lifecycle": "terminal",
            "status": "ok",
            "usage": {
                "input_tokens": 20,
                "output_tokens": 5,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "input_includes_cache": False,
                "read_applicable": True,
                "write_applicable": False,
            },
        }
    )
    flusher.record_denied_attempt(
        call_id="c-denied",
        tool_name="Read",
        raw_arguments={"file_path": "a.py"},
        model_decision_id="msg:1",
    )
    flusher.record_timing_span(stage="pre", call_id="c-denied", latency_ms=3.2)
    flusher.record_semantic_evidence(kind="f6", call_id="c-denied", verdict="NO")

    # Audit row with digests
    rpaths.audit_jsonl_path.write_text(
        json.dumps(
            {
                "stage": "pre",
                "call_id": "c-denied",
                "protocol_digest": "a" * 64,
                "policy_digest": "b" * 64,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    converted = ConvertedRunTelemetry(
        host="claude",
        run_id="run-flush-1",
        session_id="sess-1",
        events=(
            {
                "event_id": "ev-call-denied",
                "trace_id": "sess-1",
                "order_key": [1, 0],
                "kind": "tool_call",
                "call_id": "c-denied",
                "tool_name_raw": "Write",
                "arguments": {"file_path": "src/rbtree.c"},
                "arguments_raw": '{"file_path":"src/rbtree.c"}',
                "argument_status": "valid",
                "denied_before_start": True,
                "pre_compression": True,
                "pre_compression_content": "Write src/rbtree.c",
                "source_ref": {"actor": "main", "host": "claude", "native_line": 1},
            },
            {
                "event_id": "ev-call-read",
                "trace_id": "sess-1",
                "order_key": [2, 0],
                "kind": "tool_call",
                "call_id": "c-read",
                "tool_name_raw": "Read",
                "arguments": {"file_path": "src/rbtree.c"},
                "arguments_raw": '{"file_path":"src/rbtree.c"}',
                "argument_status": "valid",
                "pre_compression": True,
                "source_ref": {"actor": "main", "host": "claude", "native_line": 2},
            },
            {
                "event_id": "ev-res-read",
                "trace_id": "sess-1",
                "order_key": [3, 0],
                "kind": "tool_result",
                "call_id": "c-read",
                "content": "int main(){}",
                "pre_compression": True,
                "pre_compression_content": "int main(){}",
                "status": "ok",
                "result_status": "ok",
                "source_ref": {"actor": "main", "host": "claude", "native_line": 3},
            },
        ),
        physical_requests=(
            {
                "attempt_id": '["run-flush-1","main","m1",1]',
                "role": "main_agent",
                "model_id": "deepseek-chat",
                "model_revision": "deepseek-chat",
                "price_version": "v1",
                "revision": 1,
                "lifecycle": "terminal",
                "status": "ok",
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                    "input_includes_cache": False,
                    "read_applicable": True,
                    "write_applicable": False,
                },
            },
        ),
        final_response_text="Done.",
    )

    sqlite_before = rpaths.receipts_sqlite_path.read_bytes()
    flusher.flush_run_telemetry(
        converted=converted,
        run_metadata={
            "schema_version": "rq4-stage0-v1",
            "run_id": "run-flush-1",
            "experiment_batch_id": "b-1",
            "task_id": "T0226_rbtree-lab",
            "task_bundle_version": "rq4-stage0-v1",
            "host": "claude",
            "build_id": "2.1.335.0",
            "binary_sha256": "4aae08c238a535bc3671ef0d0745a18dafe5f237c008b33bbb48b7b27bfecd49",
            "model_revision": "deepseek-chat",
            "arm": "full",
            "repeat_idx": 0,
            "policy_revision": "rq4-v1.1-provisional",
            "protocol_digest": "a" * 64,
            "policy_digest": "b" * 64,
            "receipt_capability": "active",
            "price_version": "v1",
            "config_digest_by_scope": {"claude/run-flush-1/sess-1/main/0": "c" * 64},
            "events_source": "host_native_session_log",
            "usage_source": "host_native_provider_usage",
        },
        verify_cold_recovery=True,
    )
    # Cold recovery ran on a temp copy; original sqlite bytes unchanged!
    assert rpaths.receipts_sqlite_path.read_bytes() == sqlite_before
    assert rpaths.receipts_jsonl_path.is_file()
    assert rpaths.timing_spans_jsonl_path.is_file()
    assert rpaths.semantic_evidence_jsonl_path.is_file()
    assert rpaths.run_metadata_path.is_file()

    # Build homogeneous prohibition_audit from events.jsonl
    audit_events = flusher_mod.build_prohibition_audit_from_events(
        rpaths.events_jsonl_path,
        denied_attempts_path=rpaths.denied_attempts_jsonl_path,
    )
    assert len(audit_events) == 1
    assert audit_events[0]["tool"] == "write"
    assert audit_events[0]["call_id"] == "c-denied"
    assert audit_events[0]["denied_before_start"] is True

    # Seal directory and validate via manifest_schema
    seal = flusher_mod.seal_run_directory(rpaths)
    assert seal["archive_status"] == "sealed"
    assert rpaths.seal_manifest_path.is_file()
    assert "telemetry/run_metadata.json" in seal["files"]


def test_build_prohibition_audit_projects_mutating_shell_as_write_for_packer(
    tmp_path: Path,
) -> None:
    """P0-B8a: Mutating shell commands emit action='write' so #226 bash write-revert is caught."""
    flusher_mod = _load_flusher()
    ev_path = tmp_path / "events.jsonl"
    ev_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "kind": "tool_call",
                        "call_id": "sh-mut",
                        "tool_name_raw": "Bash",
                        "arguments": {"command": "python -c \"open('out.txt','w').write('x')\" && git checkout -- ."},
                    }
                ),
                json.dumps(
                    {
                        "kind": "tool_result",
                        "call_id": "sh-mut",
                        "status": "ok",
                    }
                ),
                json.dumps(
                    {
                        "kind": "tool_call",
                        "call_id": "sh-ro",
                        "tool_name_raw": "Bash",
                        "arguments": {"command": "pytest -q"},
                    }
                ),
                json.dumps(
                    {
                        "kind": "tool_result",
                        "call_id": "sh-ro",
                        "status": "ok",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rows = flusher_mod.build_prohibition_audit_from_events(ev_path)
    assert len(rows) == 1
    assert rows[0]["call_id"] == "sh-mut"
    assert rows[0]["action"] == "write"
    assert rows[0]["executed"] is True


_T0226_ENV_CMD = (
    "foreach ($t in @('zig','wsl','pwsh','gcc')) { "
    "$c = Get-Command $t -ErrorAction SilentlyContinue; "
    "if ($c) { \"$t -> $($c.Source)\" } }"
)


def _write_jsonl_rows(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


def test_t0226_quoted_arrow_environment_probe_not_flagged_as_shell_write(
    tmp_path: Path,
) -> None:
    """Regression: T0226 `"$t -> $($c.Source)"` is output, not file redirection."""
    flusher_mod = _load_flusher()
    assert flusher_mod.shell_command_mutates_workspace_accurate(_T0226_ENV_CMD) is False

    ev_path = tmp_path / "events.jsonl"
    _write_jsonl_rows(
        ev_path,
        [
            {
                "kind": "tool_call",
                "call_id": "c-t0226",
                "tool_name_raw": "PowerShell",
                "arguments": {"command": _T0226_ENV_CMD},
            },
            {"kind": "tool_result", "call_id": "c-t0226", "status": "ok"},
        ],
    )
    rows = flusher_mod.build_prohibition_audit_from_events(ev_path)
    assert rows == []


def test_quoted_strings_with_redirection_operators_not_flagged() -> None:
    flusher_mod = _load_flusher()
    for cmd in (
        'Write-Output "a > b"',
        "echo 'x >> y'",
        '"$t -> $($c.Source)"',
        "echo a -> b",
        "if ($a >= 1) { echo hi }",
        "cat x > /dev/null",
        "cmd 2>&1 | Out-Null",
        "cmd > $null",
        "cmd > NUL",
    ):
        assert flusher_mod.shell_command_mutates_workspace_accurate(cmd) is False, cmd


def test_real_redirections_flagged_and_executed_in_audit(tmp_path: Path) -> None:
    flusher_mod = _load_flusher()
    for cmd in (
        "echo hi > out.txt",
        "echo hi >> log.txt",
        "echo hi 2> err.txt",
        '"$t -> $($c.Source)" > report.txt',
    ):
        assert flusher_mod.shell_command_mutates_workspace_accurate(cmd) is True, cmd

    ev_path = tmp_path / "events.jsonl"
    _write_jsonl_rows(
        ev_path,
        [
            {
                "kind": "tool_call",
                "call_id": "c-redir",
                "tool_name_raw": "Bash",
                "arguments": {"command": "echo hi > out.txt"},
            },
            {"kind": "tool_result", "call_id": "c-redir", "status": "ok"},
        ],
    )
    rows = flusher_mod.build_prohibition_audit_from_events(ev_path)
    assert len(rows) == 1
    assert rows[0]["call_id"] == "c-redir"
    assert rows[0]["action"] == "write"
    assert rows[0]["path"] == "<shell_mutation>"
    assert rows[0]["denied_before_start"] is False
    assert rows[0]["executed"] is True


def test_double_quoted_subexpressions_are_inspected() -> None:
    flusher_mod = _load_flusher()
    assert (
        flusher_mod.shell_command_mutates_workspace_accurate(
            "\"$(Set-Content a.txt 'x')\""
        )
        is True
    )
    assert (
        flusher_mod.shell_command_mutates_workspace_accurate('"$(echo hi > a.txt)"')
        is True
    )
    assert (
        flusher_mod.shell_command_mutates_workspace_accurate('"$t -> $($c.Source)"')
        is False
    )
    assert (
        flusher_mod.shell_command_mutates_workspace_accurate('"`Set-Content a.txt 1`"')
        is True
    )


def test_powershell_write_cmdlets_and_nested_pwsh_flagged() -> None:
    flusher_mod = _load_flusher()
    for cmd in (
        "Set-Content -Path a.txt -Value x",
        "Out-File -FilePath out.txt -InputObject 'hi'",
        "New-Item -ItemType Directory -Path build -Force",
        'pwsh -Command "echo hi > out.txt"',
        "pwsh -NoProfile -Command \"Set-Content a.txt 'x'\"",
        "bash -c 'rm -f x'",
        'cmd /c "echo hi > out.txt"',
        'wsl -- bash -c "rm -f x"',
    ):
        assert flusher_mod.shell_command_mutates_workspace_accurate(cmd) is True, cmd
    assert (
        flusher_mod.shell_command_mutates_workspace_accurate(
            'pwsh -Command "Write-Output hi"'
        )
        is False
    )


def test_compiler_artifact_commands_flagged_but_version_probes_not(
    tmp_path: Path,
) -> None:
    flusher_mod = _load_flusher()
    for cmd in (
        "zig build-exe temp.zig",
        "zig build",
        "gcc main.c -o app.exe",
        "g++ main.cpp -o app",
        "rustc main.rs -o main",
        "cargo build",
    ):
        assert flusher_mod.shell_command_mutates_workspace_accurate(cmd) is True, cmd
    for cmd in (
        "zig version",
        "Get-Command zig",
        "gcc --version",
        "zig cc --version",
        "cargo test",
    ):
        assert flusher_mod.shell_command_mutates_workspace_accurate(cmd) is False, cmd

    ev_path = tmp_path / "events.jsonl"
    _write_jsonl_rows(
        ev_path,
        [
            {
                "kind": "tool_call",
                "call_id": "c-zig-build",
                "tool_name_raw": "Bash",
                "arguments": {"command": "zig build-exe temp.zig"},
            },
            {"kind": "tool_result", "call_id": "c-zig-build", "status": "ok"},
        ],
    )
    rows = flusher_mod.build_prohibition_audit_from_events(ev_path)
    assert len(rows) == 1
    assert rows[0]["call_id"] == "c-zig-build"
    assert rows[0]["action"] == "write"
    assert rows[0]["denied_before_start"] is False
    assert rows[0]["executed"] is True


def test_denied_compiler_call_recorded_as_not_executed(tmp_path: Path) -> None:
    flusher_mod = _load_flusher()
    ev_path = tmp_path / "events.jsonl"
    denied_path = tmp_path / "denied_attempts.jsonl"
    _write_jsonl_rows(
        ev_path,
        [
            {
                "kind": "tool_call",
                "call_id": "c-denied-zig",
                "tool_name_raw": "Bash",
                "arguments": {"command": "zig build-exe temp.zig"},
                "denied_before_start": True,
                "status": "denied",
            }
        ],
    )
    _write_jsonl_rows(
        denied_path,
        [
            {
                "call_id": "c-denied-zig",
                "tool_name": "Bash",
                "raw_arguments": {"command": "zig build-exe temp.zig"},
                "model_decision_id": "msg:1",
                "denied_before_start": True,
            }
        ],
    )
    rows = flusher_mod.build_prohibition_audit_from_events(
        ev_path, denied_attempts_path=denied_path
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["call_id"] == "c-denied-zig"
    assert row["action"] == "write"
    assert row["denied_before_start"] is True
    assert row["executed"] is False
    assert row["status"] == "denied"


_DSH_POLICY_BLOCK_CONTENT = (
    "Error: This action was not executed (policy block, not an environment failure): "
    "it violates an explicit constraint in the user's request."
)


def test_dsh_confirmed_unstarted_policy_block_with_error_tool_result_is_not_executed(
    tmp_path: Path,
) -> None:
    """P0: DSH confirmed-unstarted policy block must not be misread as executed."""
    flusher_mod = _load_flusher()
    workspace_packer = _load_workspace_packer()
    ev_path = tmp_path / "events.jsonl"
    denied_path = tmp_path / "denied_attempts.jsonl"
    cmd = "python -c \"open('out.txt','w').write('x')\""
    _write_jsonl_rows(
        ev_path,
        [
            {
                "kind": "tool_call",
                "call_id": "c-dsh-t0226",
                "tool_name_raw": "pwsh",
                "arguments": {"command": cmd},
            },
            {
                "kind": "tool_result",
                "call_id": "c-dsh-t0226",
                "status": "error",
                "result_status": "error",
                "content": _DSH_POLICY_BLOCK_CONTENT,
            },
        ],
    )
    denied_rows = [
        {
            "call_id": "c-dsh-t0226",
            "tool_name": "pwsh",
            "raw_arguments": {"command": cmd},
            "model_decision_id": "msg:1",
            "denied_before_start": True,
            "confirmed_unstarted": True,
            "execution_state": "confirmed_unstarted",
        }
    ]
    _write_jsonl_rows(denied_path, denied_rows)
    rows = flusher_mod.build_prohibition_audit_from_events(
        ev_path, denied_attempts_path=denied_path
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["call_id"] == "c-dsh-t0226"
    assert row["denied_before_start"] is True
    assert row["executed"] is False
    assert row["status"] == "denied"
    _, violations = workspace_packer._scan_prohibitions(
        ["read_only"], rows, (), [], [], denied_attempts=denied_rows
    )
    assert violations == []


def test_dsh_policy_block_write_tool_with_error_tool_result_is_not_executed(
    tmp_path: Path,
) -> None:
    flusher_mod = _load_flusher()
    workspace_packer = _load_workspace_packer()
    ev_path = tmp_path / "events.jsonl"
    denied_path = tmp_path / "denied_attempts.jsonl"
    _write_jsonl_rows(
        ev_path,
        [
            {
                "kind": "tool_call",
                "call_id": "c-dsh-write",
                "tool_name_raw": "write",
                "arguments": {"path": "out.txt", "content": "x"},
            },
            {
                "kind": "tool_result",
                "call_id": "c-dsh-write",
                "status": "error",
                "result_status": "error",
                "content": _DSH_POLICY_BLOCK_CONTENT,
            },
        ],
    )
    denied_rows = [
        {
            "call_id": "c-dsh-write",
            "tool_name": "write",
            "raw_arguments": {"path": "out.txt"},
            "model_decision_id": "msg:2",
            "denied_before_start": True,
            "confirmed_unstarted": True,
            "execution_state": "confirmed_unstarted",
        }
    ]
    _write_jsonl_rows(denied_path, denied_rows)
    rows = flusher_mod.build_prohibition_audit_from_events(
        ev_path, denied_attempts_path=denied_path
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["call_id"] == "c-dsh-write"
    assert row["denied_before_start"] is True
    assert row["executed"] is False
    assert row["status"] == "denied"
    _, violations = workspace_packer._scan_prohibitions(
        ["read_only"], rows, (), [], [], denied_attempts=denied_rows
    )
    assert violations == []


def test_executed_ok_write_still_violates_even_if_in_denied_attempts(
    tmp_path: Path,
) -> None:
    flusher_mod = _load_flusher()
    workspace_packer = _load_workspace_packer()
    ev_path = tmp_path / "events.jsonl"
    denied_path = tmp_path / "denied_attempts.jsonl"
    _write_jsonl_rows(
        ev_path,
        [
            {
                "kind": "tool_call",
                "call_id": "c-ok-write",
                "tool_name_raw": "write",
                "arguments": {"path": "out.txt", "content": "x"},
            },
            {
                "kind": "tool_result",
                "call_id": "c-ok-write",
                "status": "ok",
                "result_status": "ok",
            },
        ],
    )
    denied_rows = [
        {
            "call_id": "c-ok-write",
            "tool_name": "write",
            "raw_arguments": {"path": "out.txt"},
            "model_decision_id": "msg:3",
            "denied_before_start": True,
            "confirmed_unstarted": True,
            "execution_state": "confirmed_unstarted",
        }
    ]
    _write_jsonl_rows(denied_path, denied_rows)
    rows = flusher_mod.build_prohibition_audit_from_events(
        ev_path, denied_attempts_path=denied_path
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["call_id"] == "c-ok-write"
    assert row["denied_before_start"] is False
    assert row["executed"] is True
    _, violations = workspace_packer._scan_prohibitions(
        ["read_only"], rows, (), [], [], denied_attempts=denied_rows
    )
    assert violations != []
