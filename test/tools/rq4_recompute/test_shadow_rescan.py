"""Stage 1 hotfix 5b tests for shadow_rescan and OpenCode shell dialect mapping."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from src.engine.modeling.observation.actions import adapt_call
from src.engine.modeling.observation.records import PendingCall, TraceBundle
from src.engine.semantics.tools import _OPENCODE_TOOLS
from src.harness.receipt_store import Receipt, ReceiptStore, SessionKey

ROOT = Path(__file__).resolve().parents[3]
SHADOW_RESCAN_PATH = ROOT / "tools" / "rq4-recompute" / "shadow_rescan.py"


def _load_shadow_rescan():
    spec = importlib.util.spec_from_file_location("rq4_shadow_rescan", SHADOW_RESCAN_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rq4_shadow_rescan"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_opencode_tools_maps_shell_to_shell_command() -> None:
    assert _OPENCODE_TOOLS["shell"] == ("shell_command", "Bash", "unknown")
    trace = TraceBundle(
        trace_id="oc-shell-1",
        source="github",
        channel="opencode-native-plugin",
        dialect="entire-opencode",
        path_platform="windows",
    )
    call = PendingCall(
        call_id="c1",
        original_call_id="c1",
        trace_id="oc-shell-1",
        message_index=0,
        call_index=0,
        tool_name_raw="shell",
        arguments={"command": "pytest -q"},
        arguments_raw='{"command":"pytest -q"}',
        argument_status="valid",
    )
    adapted = adapt_call(call, trace, cwd="E:/repo")
    assert adapted.operation == "shell_command"
    assert adapted.tool_action is not None
    assert adapted.tool_action.tool_name == "Bash"


def test_shadow_rescan_legacy_ok_normalization_windows_platform_and_f6_structural_only(
    tmp_path: Path,
) -> None:
    sr = _load_shadow_rescan()
    run_dir = tmp_path / "run_5b"
    tdir = run_dir / "telemetry"
    tdir.mkdir(parents=True)

    meta = {
        "schema_version": "rq4-stage0-v1",
        "run_id": "run_5b",
        "host": "opencode",
        "arm": "full",
        "receipt_capability": "not_applicable",
        "events_source": "host_native_session_log",
        "usage_source": "host_native_provider_usage",
    }
    (tdir / "run_metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    (tdir / "denied_attempts.jsonl").write_text("", encoding="utf-8")

    # Legacy status="ok", result_status="ok" + mixed-case Windows path (E:/Repo vs e:/repo)
    events: list[dict[str, Any]] = [
        {
            "event_id": "u1",
            "trace_id": "ses_5b",
            "order_key": [1, 0],
            "kind": "message",
            "role": "user",
            "origin": "human",
            "content": "Inspect a.py",
            "pre_compression": True,
            "pre_compression_content": "Inspect a.py",
            "cwd": "E:/Repo",
            "source_ref": {"actor": "main", "host": "opencode", "native_line": 1},
        },
        {
            "event_id": "tc1",
            "trace_id": "ses_5b",
            "order_key": [2, 0],
            "kind": "tool_call",
            "call_id": "c1",
            "tool_name_raw": "read",
            "arguments": {"filePath": "E:/Repo/a.py"},
            "arguments_raw": '{"filePath":"E:/Repo/a.py"}',
            "argument_status": "valid",
            "pre_compression": True,
            "cwd": "E:/Repo",
            "source_ref": {"actor": "main", "host": "opencode", "native_line": 2},
        },
        {
            "event_id": "tr1",
            "trace_id": "ses_5b",
            "order_key": [3, 0],
            "kind": "tool_result",
            "call_id": "c1",
            "content": "print(1)",
            "pre_compression": True,
            "pre_compression_content": "print(1)",
            "status": "ok",
            "result_status": "ok",
            "cwd": "E:/Repo",
            "source_ref": {"actor": "main", "host": "opencode", "native_line": 3},
        },
        {
            "event_id": "tc2",
            "trace_id": "ses_5b",
            "order_key": [4, 0],
            "kind": "tool_call",
            "call_id": "c2",
            "tool_name_raw": "read",
            "arguments": {"filePath": "E:/Repo/a.py"},
            "arguments_raw": '{"filePath":"E:/Repo/a.py"}',
            "argument_status": "valid",
            "pre_compression": True,
            "cwd": "E:/Repo",
            "source_ref": {"actor": "main", "host": "opencode", "native_line": 4},
        },
        {
            "event_id": "tr2",
            "trace_id": "ses_5b",
            "order_key": [5, 0],
            "kind": "tool_result",
            "call_id": "c2",
            "content": "print(1)",
            "pre_compression": True,
            "pre_compression_content": "print(1)",
            "status": "ok",
            "result_status": "ok",
            "cwd": "E:/Repo",
            "source_ref": {"actor": "main", "host": "opencode", "native_line": 5},
        },
    ]
    (tdir / "events.jsonl").write_text(
        "\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8"
    )
    res = sr.shadow_rescan_run(run_dir, strict=True)
    assert res["semantic_subtypes_status"]["F.6"] == "structural_only"
    assert res["semantic_subtypes_status"]["E.1"] == "not_evaluated"
    assert res["subtype_counts"].get("A.1", 0) >= 1
    assert sr._infer_path_platform(
        [sr._to_agent_event({"cwd": "E:/Repo"}, trace_id="t", index=0)], {}
    ) == "windows"
    assert sr._infer_path_platform(
        [sr._to_agent_event({"cwd": "/home/user/repo"}, trace_id="t", index=0)], {}
    ) == "posix"
