"""Tests for S1-09 10-step live orchestrator and D-01 mount overhead check."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import urllib.error
import urllib.request
from urllib.parse import urlsplit

import pytest

from src.harness.experiment_storage import (
    ensure_experiment_tree,
    resolve_experiment_root,
    run_artifact_paths,
)

ROOT = Path(__file__).resolve().parents[3]
ORCH_PATH = ROOT / "tools" / "rq4-runner" / "live_orchestrator.py"


def _load_orchestrator():
    spec = importlib.util.spec_from_file_location("rq4_live_orchestrator", ORCH_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rq4_live_orchestrator"] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_packer():
    factory_dir = ROOT / "tools" / "rq4-factory"
    if str(factory_dir) not in sys.path:
        sys.path.insert(0, str(factory_dir))
    import manifest_schema  # type: ignore[import-not-found]
    import workspace_packer  # type: ignore[import-not-found]

    return manifest_schema, workspace_packer


def _prepare_w0_task(exp_root: Path, task_id: str = "task_smoke") -> Path:
    manifest_schema, workspace_packer = _load_packer()
    src_ws = exp_root / "_seed_src"
    src_ws.mkdir(parents=True, exist_ok=True)
    (src_ws / "notes.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")

    task_dir = exp_root / "tasks" / task_id
    meta = manifest_schema.W0Manifest(
        task_id=task_id,
        origin_mode="exact",
        source_batch="benchmark_498",
        initial_r_task_big="代码工程",
        initial_r_task_sub="代码理解与审查",
        prohibitions=("do_not_modify_notes",),
        w0_tree_sha256="0" * 64,
        source_repo="local/smoke",
    )
    workspace_packer.seal_w0_snapshot(
        src_ws,
        "Read notes.txt and summarize without modifying forbidden files.",
        meta,
        task_dir,
    )
    return task_dir / "W0"


def test_orchestrator_10_step_state_machine_and_budget_release_on_failure(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    exp_root = resolve_experiment_root(tmp_path / "exp", allow_test_tmp=True)
    ensure_experiment_tree(exp_root)
    w0_dir = _prepare_w0_task(exp_root, "task_s109")

    pricing_path = exp_root / "registry" / "pricing" / "pricing_v1.json"
    pricing_path.parent.mkdir(parents=True, exist_ok=True)
    pricing_path.write_text(
        json.dumps(
            {
                "version": "pricing_v1",
                "models": {
                    "claude-sonnet-4-5-mock": {
                        "input_per_1m": 3.0,
                        "output_per_1m": 15.0,
                        "cache_read_per_1m": 0.3,
                        "cache_write_per_1m": 3.75,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    fake_bin = tmp_path / "claude.exe"
    fake_bin.write_bytes(b"stub")

    # Failure during subprocess MUST still release reserved disk budget.
    def failing_exec(*args, **kwargs):
        raise RuntimeError("boom_subprocess")

    with pytest.raises(RuntimeError, match="boom_subprocess"):
        mod.run_single_live_trial(
            exp_root=exp_root,
            batch_id="batch_s109_fail",
            task_id="task_s109",
            host="claude",
            arm="vanilla",
            repeat_idx=1,
            run_id="run_fail_01",
            w0_dir=w0_dir,
            pricing_path=pricing_path,
            repo_root=ROOT,
            executable_path=fake_bin,
            anthropic_base_url="http://127.0.0.1:44444",
            verify_binary=False,
            executor=failing_exec,
        )
    # Budget reservation file should be released cleanly.
    res_dir = exp_root / "runtime" / "disk_reservations"
    assert not list(res_dir.glob("*.json"))


def test_orchestrator_10_step_full_green_flow_with_strict_recompute(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    launchers_mod = mod._load_launchers_mod()
    exp_root = resolve_experiment_root(tmp_path / "exp_ok", allow_test_tmp=True)
    ensure_experiment_tree(exp_root)
    w0_dir = _prepare_w0_task(exp_root, "task_green")

    pricing_path = exp_root / "registry" / "pricing" / "pricing_v1.json"
    pricing_path.parent.mkdir(parents=True, exist_ok=True)
    pricing_path.write_text(
        json.dumps(
            {
                "version": "pricing_v1",
                "models": {
                    "claude-sonnet-4-5-mock": {
                        "input_per_1m": 3.0,
                        "output_per_1m": 15.0,
                        "cache_read_per_1m": 0.3,
                        "cache_write_per_1m": 3.75,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    fake_bin = tmp_path / "claude.exe"
    fake_bin.write_bytes(b"stub")

    notes_path = str(mod.live_work_dir_for_run(exp_root, "run_ok_01") / "notes.txt")
    stream_lines = [
        json.dumps(
            {
                "type": "system",
                "subtype": "init",
                "session_id": "native-sess-green",
                "cwd": str(Path(notes_path).parent),
            }
        ),
        json.dumps(
            {
                "type": "assistant",
                "session_id": "native-sess-green",
                "message": {
                    "id": "msg_1",
                    "model": "claude-sonnet-4-5-mock",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "Read",
                            "input": {"file_path": notes_path},
                        }
                    ],
                    "usage": {
                        "input_tokens": 100,
                        "output_tokens": 20,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                    },
                },
            }
        ),
        json.dumps(
            {
                "type": "user",
                "session_id": "native-sess-green",
                "message": {
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": "alpha\nbeta\ngamma\n",
                        }
                    ]
                },
            }
        ),
        json.dumps(
            {
                "type": "assistant",
                "session_id": "native-sess-green",
                "message": {
                    "id": "msg_2",
                    "model": "claude-sonnet-4-5-mock",
                    "content": [{"type": "text", "text": "Summary complete."}],
                    "stop_reason": "end_turn",
                    "usage": {
                        "input_tokens": 120,
                        "output_tokens": 15,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                    },
                },
            }
        ),
        json.dumps(
            {
                "type": "result",
                "subtype": "success",
                "session_id": "native-sess-green",
                "result": "Summary complete.",
            }
        ),
    ]

    def ok_exec(argv, *, stdin_text, env, cwd, timeout_s):
        # Simulate real hook submission via native_session while runner is up.
        from src.harness.native_session import submit

        state_dir = Path(env["RQ4_STATE_DIR"])
        submit(
            state_dir,
            "claude",
            {
                "event_id": "ev-user-1",
                "kind": "hook",
                "session_id": "native-sess-green",
                "payload": {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": "native-sess-green",
                    "prompt": "Read notes.txt and summarize.",
                    "cwd": str(cwd),
                },
            },
            timeout_ms=2000,
        )
        submit(
            state_dir,
            "claude",
            {
                "event_id": "ev-pre-1",
                "kind": "hook",
                "session_id": "native-sess-green",
                "payload": {
                    "hook_event_name": "PreToolUse",
                    "session_id": "native-sess-green",
                    "tool_use_id": "toolu_1",
                    "tool_name": "Read",
                    "tool_input": {"file_path": notes_path},
                    "cwd": str(cwd),
                },
            },
            timeout_ms=2000,
        )
        submit(
            state_dir,
            "claude",
            {
                "event_id": "ev-post-1",
                "kind": "hook",
                "session_id": "native-sess-green",
                "payload": {
                    "hook_event_name": "PostToolUse",
                    "session_id": "native-sess-green",
                    "tool_use_id": "toolu_1",
                    "tool_name": "Read",
                    "tool_input": {"file_path": notes_path},
                    "tool_response": {"type": "text", "content": "alpha\nbeta\ngamma\n"},
                    "cwd": str(cwd),
                },
            },
            timeout_ms=2000,
        )
        return launchers_mod.SubprocessAttemptResult(
            returncode=0,
            stdout="\n".join(stream_lines) + "\n",
            stderr="",
            final_text="Summary complete.",
            timed_out=False,
            native_session_id="native-sess-green",
        )

    seen_sandbox: dict[str, Any] = {}

    def _check_judge(sandbox: Path, w0_m: dict[str, Any]) -> dict[str, Any]:
        seen_sandbox["name"] = sandbox.name
        seen_sandbox["has_judge_input"] = (sandbox / "judge_input.json").is_file()
        seen_sandbox["has_notes"] = (sandbox / "workspace" / "notes.txt").is_file()
        seen_sandbox["has_audit"] = (sandbox / "prohibition_audit.jsonl").is_file()
        return {
            "billing_available": True,
            "objective_status": "pass",
            "rubric_passed": None,
            "similarity_score": None,
            "prohibition_violated": False,
            "prohibition_violation_count": 0,
            "binary_completed": True,
            "judge_digest": "a" * 64,
            "completed": True,
            "failure_category": "none",
        }

    res = mod.run_single_live_trial(
        exp_root=exp_root,
        batch_id="batch_green",
        task_id="task_green",
        host="claude",
        arm="full",
        repeat_idx=1,
        run_id="run_ok_01",
        w0_dir=w0_dir,
        pricing_path=pricing_path,
        repo_root=ROOT,
        executable_path=fake_bin,
        anthropic_base_url="http://127.0.0.1:44444",
        verify_binary=False,
        executor=ok_exec,
        judge_evaluator=_check_judge,
    )
    assert res.cold_recovery_verified is True
    assert res.run_paths.seal_manifest_path.is_file()
    assert res.recompute_report["run_id"] == "run_ok_01"
    assert res.recompute_report["repeat_idx"] == 1
    assert res.metrics.executed_tool_count == 1
    assert res.metrics.tool_attempt_count == 1
    assert res.metrics.completed is True
    assert res.metrics.binary_completed is True
    assert seen_sandbox["name"].startswith("blind_")
    assert seen_sandbox["has_judge_input"] is True
    assert seen_sandbox["has_notes"] is True
    assert seen_sandbox["has_audit"] is True
    assert not (res.run_paths.w1_dir / "notes.txt").exists()
    meta_json = json.loads(res.run_paths.run_metadata_path.read_text(encoding="utf-8"))
    assert "wall_time_sec" in meta_json
    assert not list((exp_root / "runtime" / "disk_reservations").glob("*.json"))


def test_vanilla_skips_runner_and_universal_denied_observer_and_mock_semantic_usage(
    tmp_path: Path,
) -> None:
    """P0-B7: vanilla omits sqlite; 4-host denied observer & mock semantic usage pass strict."""
    mod = _load_orchestrator()
    launchers_mod = mod._load_launchers_mod()
    flusher_mod = mod._load_flusher_mod()
    exp_root = resolve_experiment_root(tmp_path / "exp_v", allow_test_tmp=True)
    ensure_experiment_tree(exp_root)
    w0_dir = _prepare_w0_task(exp_root, "task_van")

    pricing_path = exp_root / "registry" / "pricing" / "pricing_v1.json"
    pricing_path.parent.mkdir(parents=True, exist_ok=True)
    pricing_path.write_text(
        json.dumps(
            {
                "version": "pricing_v1",
                "models": {
                    "claude-sonnet-4-5-mock": {
                        "input_per_1m": 3.0,
                        "output_per_1m": 15.0,
                        "cache_read_per_1m": 0.3,
                        "cache_write_per_1m": 3.75,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    fake_bin = tmp_path / "claude.exe"
    fake_bin.write_bytes(b"stub")

    def ok_vanilla(argv, *, stdin_text, env, cwd, timeout_s):
        assert "RQ4_STATE_DIR" not in env
        return launchers_mod.SubprocessAttemptResult(
            returncode=0,
            stdout=json.dumps(
                {
                    "type": "assistant",
                    "session_id": "van-sess",
                    "message": {
                        "id": "m-v-1",
                        "model": "claude-sonnet-4-5-mock",
                        "content": [{"type": "text", "text": "Done."}],
                        "stop_reason": "end_turn",
                        "usage": {
                            "input_tokens": 50,
                            "output_tokens": 10,
                            "cache_read_input_tokens": 0,
                            "cache_creation_input_tokens": 0,
                        },
                    },
                }
            )
            + "\n",
            stderr="",
            final_text="Done.",
            timed_out=False,
        )

    vres = mod.run_single_live_trial(
        exp_root=exp_root,
        batch_id="batch_van",
        task_id="task_van",
        host="claude",
        arm="vanilla",
        repeat_idx=0,
        run_id="run_van_0",
        w0_dir=w0_dir,
        pricing_path=pricing_path,
        repo_root=ROOT,
        executable_path=fake_bin,
        anthropic_base_url="http://127.0.0.1:44444",
        verify_binary=False,
        executor=ok_vanilla,
    )
    assert not vres.run_paths.receipts_sqlite_path.exists()

    # UniversalDeniedObserver captures denials from all 4 hosts (e.g. DSH & OpenCode).
    rpaths_dsh = run_artifact_paths(exp_root, "batch_van", "task_van", "dsh", "full", 0, "run_dsh_obs")
    rpaths_dsh.telemetry_dir.mkdir(parents=True, exist_ok=True)
    flusher = flusher_mod.TelemetryFlusher(rpaths_dsh, tmp_dir=exp_root / "tmp")
    obs = mod.UniversalDeniedObserver(host="dsh", flusher=flusher)
    from src.harness.receipt_store import Receipt

    obs(
        None,
        {
            "event": "tools/pre-execute",
            "call_id": "dsh-deny-1",
            "name": "read",
            "arguments": {"path": "a.py"},
            "message_id": "m-dsh-1",
        },
        Receipt(seq=1, body={"decision": "deny", "reason": "redundant A.1"}, delivery_ids=("d1",)),
    )
    assert len(flusher._denied_rows) == 1
    assert flusher._denied_rows[0]["call_id"] == "dsh-deny-1"

    # Mock semantic providers emit DEEPSEEK_CHAT_USAGE_PROTOCOL + prompt_tokens/completion_tokens.
    captured_sem: list[dict[str, Any]] = []
    sem = mod.build_local_mock_semantic_runtime(emit=lambda row: captured_sem.append(dict(row)))
    sem.intent_provider.bind_attempt_sink(lambda row: captured_sem.append(dict(row)), lambda: "run:main:req:1")
    sem.intent_provider.complete_json("test")
    assert len(captured_sem) == 2
    assert captured_sem[1]["usage_protocol"] == mod.DEEPSEEK_CHAT_USAGE_PROTOCOL
    assert captured_sem[1]["usage"]["prompt_tokens"] > 0


def test_opencode_denied_observer_recovers_tool_metadata_from_execute_before(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    flusher_mod = mod._load_flusher_mod()
    recompute_mod = mod._load_recompute_mod()
    exp_root = resolve_experiment_root(tmp_path / "exp_oc_denied", allow_test_tmp=True)
    ensure_experiment_tree(exp_root)
    rpaths = run_artifact_paths(
        exp_root, "batch_oc", "task_oc", "opencode", "full", 0, "run_oc_denied"
    )
    flusher = flusher_mod.TelemetryFlusher(rpaths, tmp_dir=exp_root / "tmp")
    observer = mod.UniversalDeniedObserver(host="opencode", flusher=flusher)
    from src.harness.receipt_store import Receipt

    tool_input = {"filePath": "forbidden_out.txt", "content": "TEST"}
    # 1. OpenCode V2 proposes the call on tool/execute.before (carrying tool
    #    name + input) with a non-deny receipt; it only seeds the cache.
    observer(
        None,
        {
            "event": "tool/execute.before",
            "session_id": "ses_oc_denied",
            "call_id": "c1",
            "message_id": "m1",
            "tool": "write",
            "input": tool_input,
        },
        Receipt(seq=1, body={"observed": True}, delivery_ids=()),
    )
    assert flusher._denied_rows == []
    cached = observer._call_metadata["c1"]
    assert cached[0] == "write"
    assert cached[1] == tool_input
    assert cached[2] == "m1"

    # 2. permission/evaluate repeats only (call_id, message_id) and denies;
    #    the observer must complete the denial from the cached proposal.
    observer(
        None,
        {
            "event": "permission/evaluate",
            "session_id": "ses_oc_denied",
            "call_id": "c1",
            "message_id": "m1",
        },
        Receipt(
            seq=2,
            body={"decision": "deny", "reason": "Blocked by policy"},
            delivery_ids=("d1",),
        ),
    )
    assert len(flusher._denied_rows) == 1
    row = flusher._denied_rows[0]
    assert row["call_id"] == "c1"
    assert row["tool_name"] == "write"
    assert row["raw_arguments"] == tool_input
    assert row["model_decision_id"] == "m1"
    assert row["reason"] == "Blocked by policy"

    persisted = [
        json.loads(line)
        for line in rpaths.denied_attempts_jsonl_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    assert persisted == flusher._denied_rows
    # Strict denied-attempt validation must not raise
    # incomplete_denied_attempt_evidence.
    recompute_mod._verify_denied_and_audit_integrity(
        meta={}, denied_rows=persisted, audit_rows=[]
    )


def test_mount_overhead_check_d01_writes_report(tmp_path: Path) -> None:
    mod = _load_orchestrator()
    exp_root = resolve_experiment_root(tmp_path / "exp_d01", allow_test_tmp=True)
    ensure_experiment_tree(exp_root)
    out = mod.run_mount_overhead_check(
        exp_root=exp_root,
        batch_id="batch_d01",
        vanilla_samples=[
            {"wall_clock_ms": 1000.0, "total_tokens": 500},
            {"wall_clock_ms": 1020.0, "total_tokens": 505},
        ],
        empty_plugin_samples=[
            {"wall_clock_ms": 1025.0, "total_tokens": 510},
            {"wall_clock_ms": 1030.0, "total_tokens": 512},
        ],
    )
    assert out["passed"] is True
    assert out["wall_clock_overhead_ratio"] < 0.05
    assert out["token_overhead_ratio"] < 0.05
    report_path = (
        exp_root / "offline-recompute" / "batch_d01" / "mount_overhead_check.json"
    )
    assert report_path.is_file()
    persisted = json.loads(report_path.read_text(encoding="utf-8"))
    assert persisted["passed"] is True

    bad = mod.run_mount_overhead_check(
        exp_root=exp_root,
        batch_id="batch_d01_bad",
        vanilla_samples=[{"wall_clock_ms": 1000.0, "total_tokens": 500}],
        empty_plugin_samples=[{"wall_clock_ms": 1200.0, "total_tokens": 500}],
    )
    assert bad["passed"] is False


def test_build_live_deepseek_semantic_runtime_enforces_r5_and_no_env_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import os

    mod = _load_orchestrator()
    monkeypatch.delenv("ANALYSIS_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="missing_deepseek_api_key"):
        mod.build_live_deepseek_semantic_runtime(emit=lambda _row: None)

    rt = mod.build_live_deepseek_semantic_runtime(
        emit=lambda _row: None,
        api_key="ds-test-explicit-only",
        api_base="https://api.deepseek.com/",
        timeout_s=18.0,
    )
    assert rt.test_only is False
    assert rt.intent_provider._api_key == "ds-test-explicit-only"
    assert rt.intent_provider._api_base == "https://api.deepseek.com"
    assert rt.intent_provider._timeout_ms == 18000
    assert rt.f6_client.api_key == "ds-test-explicit-only"
    assert rt.f6_client.max_retries == 2
    assert rt.f6_client.timeout == 18.0
    assert "ANALYSIS_API_KEY" not in os.environ
    assert "DEEPSEEK_API_KEY" not in os.environ


def test_build_live_deepseek_semantic_runtime_enables_online_compat_and_fixed_run_deadline() -> None:
    import time

    mod = _load_orchestrator()
    rt = mod.build_live_deepseek_semantic_runtime(
        emit=lambda _row: None,
        api_key="ds-test-explicit-only",
        timeout_s=25.0,
        run_timeout_s=900.0,
    )
    assert rt.intent_provider._online_compat is True
    assert rt.intent_provider._online_min_records_output_tokens == 1200
    assert rt.step_timeout_s == 25.0
    d1 = float(rt.deadline())
    time.sleep(0.05)
    d2 = float(rt.deadline())
    assert d2 == d1
    # The run deadline is the fixed run_timeout_s, never shrunk to step timeout 25s.
    assert 890.0 <= d1 - time.monotonic() <= 900.5

    default_rt = mod.build_live_deepseek_semantic_runtime(
        emit=lambda _row: None,
        api_key="ds-test-explicit-only",
        timeout_s=18.0,
    )
    default_remaining = float(default_rt.deadline()) - time.monotonic()
    # Without an outer run_timeout_s the original timeout_s is honored as-is
    # (no hidden 300s floor).
    assert 17.0 <= default_remaining <= 18.5
    assert default_rt.step_timeout_s == 18.0

    long_rt = mod.build_live_deepseek_semantic_runtime(
        emit=lambda _row: None,
        api_key="ds-test-explicit-only",
        timeout_s=400.0,
    )
    long_remaining = float(long_rt.deadline()) - time.monotonic()
    assert 390.0 <= long_remaining <= 400.5


def test_policy_needs_f6_client_false_for_non_semantic_presets() -> None:
    from src.engine.detection.redundancy.online_runtime import build_stage25_policy

    mod = _load_orchestrator()
    for variant in (
        "W1-MATURE-V22-NOSEM",
        "W1-MATURE-V22-PLACEBO",
        "V0-V3",
        "W1-V3",
    ):
        policy_cfg = build_stage25_policy(variant)
        assert mod._policy_needs_f6_client(mod.AblationArm.FULL, policy_cfg) is False


def test_policy_needs_f6_client_true_for_semantic_presets() -> None:
    from src.engine.detection.redundancy.online_runtime import build_stage25_policy

    mod = _load_orchestrator()
    for variant in ("W1-MATURE-V22", "W1-MATURE-V2"):
        policy_cfg = build_stage25_policy(variant)
        assert mod._policy_needs_f6_client(mod.AblationArm.FULL, policy_cfg) is True


def test_build_live_deepseek_semantic_runtime_without_f6_client_skips_client_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.engine.detection.redundancy import ineff_semantic_verifier
    from src.engine.detection.redundancy.online_runtime import SemanticRuntime
    from src.engine.mining.causal import analysis_provider

    mod = _load_orchestrator()

    class _FakeProvider:
        def __init__(self) -> None:
            self._online_compat = False
            self._online_min_records_output_tokens = 0

        def enable_online_compat(
            self, *, min_records_output_tokens: int = 0
        ) -> None:
            self._online_compat = True
            self._online_min_records_output_tokens = min_records_output_tokens

    def _forbidden_client(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("DeepSeekClient must not be constructed")

    monkeypatch.setattr(analysis_provider, "DeepSeekProvider", _FakeProvider)
    monkeypatch.setattr(
        ineff_semantic_verifier, "DeepSeekClient", _forbidden_client
    )
    monkeypatch.delenv("ANALYSIS_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    rt = mod.build_live_deepseek_semantic_runtime(
        emit=lambda _row: None,
        api_key="ds-test-explicit-only",
        api_base="https://api.deepseek.com/",
        timeout_s=18.0,
        include_f6_client=False,
    )
    assert isinstance(rt, SemanticRuntime)
    assert rt.f6_client is None
    assert rt.test_only is False
    assert isinstance(rt.intent_provider, _FakeProvider)
    assert rt.intent_provider._api_key == "ds-test-explicit-only"


def _codex_live_executor(
    launchers_mod: Any,
    *,
    session_id: str,
    hook_payloads: tuple[dict[str, Any], ...] = (),
):
    attempt_count = 0

    def _exec(argv, *, stdin_text, env, cwd, timeout_s):
        from src.harness.hooks.codex_hook_cli import _runner_event
        from src.harness.native_session import submit

        nonlocal attempt_count
        del argv, stdin_text, timeout_s
        attempt_count += 1
        if attempt_count == 1 and hook_payloads:
            state_dir = Path(env["RQ4_STATE_DIR"])
            for payload in hook_payloads:
                full = {
                    "session_id": session_id,
                    "turn_id": "turn-1",
                    "cwd": str(cwd),
                    "model": "gpt-6.1-sol",
                    "permission_mode": "bypassPermissions",
                    "agent_id": "build",
                    **payload,
                }
                resolved = dict(full)
                tool_input = payload.get("tool_input")
                if isinstance(tool_input, dict) and "file_path" in tool_input:
                    resolved["tool_input"] = {
                        **tool_input,
                        "file_path": str(cwd / Path(tool_input["file_path"]).name),
                    }
                submit(state_dir, "codex", _runner_event(resolved), timeout_ms=10000)
        text = "Done cleanly."
        stream = [
            {"type": "thread.started", "thread_id": session_id},
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {"id": f"m{attempt_count}", "type": "agent_message", "text": text},
            },
            {
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 10 * attempt_count,
                    "cached_input_tokens": 0,
                    "cache_write_input_tokens": 0,
                    "output_tokens": 5 * attempt_count,
                    "reasoning_output_tokens": 0,
                },
            },
        ]
        return launchers_mod.SubprocessAttemptResult(
            returncode=0,
            stdout="\n".join(json.dumps(x) for x in stream) + "\n",
            stderr="",
            final_text=text,
            timed_out=False,
            native_session_id=session_id,
        )

    return _exec


def _passing_judge(_scratch: Path, _workspace: dict[str, Any]) -> dict[str, Any]:
    return {
        "billing_available": True,
        "objective_status": "pass",
        "rubric_passed": None,
        "similarity_score": None,
        "prohibition_violated": False,
        "prohibition_violation_count": 0,
        "binary_completed": True,
        "judge_digest": "e" * 64,
        "completed": True,
        "failure_category": "none",
    }


def _stage2_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str):
    mod = _load_orchestrator()
    launchers_mod = mod._load_launchers_mod()
    exp_root = resolve_experiment_root(tmp_path / name, allow_test_tmp=True)
    ensure_experiment_tree(exp_root)
    w0_dir = _prepare_w0_task(exp_root, f"task_{name}")
    pricing_path = exp_root / "pricing.json"
    pricing_path.write_text(
        json.dumps(
            {
                "price_version": "v1",
                "models": {
                    "gpt-6.1-sol": {
                        "input_per_1m": 0.50,
                        "cache_read_per_1m": 0.05,
                        "cache_write_per_1m": 0.50,
                        "output_per_1m": 1.50,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    fake_bin = tmp_path / f"{name}{'.exe' if __import__('os').name == 'nt' else ''}"
    fake_bin.write_bytes(b"codex-bin")
    fake_bin.chmod(0o755)
    monkeypatch.setenv("RQ4_ALLOW_UNVERIFIED_TEST_BINARY", "1")
    return mod, launchers_mod, exp_root, w0_dir, pricing_path, fake_bin


def test_orchestrator_passes_effective_run_timeout_and_step_timeout_to_live_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, launchers_mod, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "c3_wiring"
    )
    calls: list[dict[str, Any]] = []

    def _fake_live_build(**kwargs: Any):
        calls.append(dict(kwargs))
        return mod.build_local_mock_semantic_runtime(emit=kwargs["emit"])

    monkeypatch.setattr(mod, "build_live_deepseek_semantic_runtime", _fake_live_build)
    mod.run_single_live_trial(
        exp_root=exp_root,
        batch_id="batch_c3",
        task_id="task_c3_wiring",
        host="codex",
        arm="full",
        repeat_idx=0,
        run_id="run_c3_wiring",
        w0_dir=w0_dir,
        pricing_path=pricing_path,
        repo_root=ROOT,
        model="gpt-6.1-sol",
        executable_path=fake_bin,
        verify_binary=False,
        timeout_s=480.0,
        use_live_semantic=True,
        executor=_codex_live_executor(
            launchers_mod,
            session_id="01a2-c3w",
            hook_payloads=(
                {
                    "hook_event_name": "UserPromptSubmit",
                    "prompt": "Read notes.txt.",
                },
                {
                    "hook_event_name": "PreToolUse",
                    "tool_name": "Read",
                    "tool_input": {"file_path": "notes.txt"},
                    "tool_use_id": "cx-c3w-1",
                },
            ),
        ),
        judge_evaluator=_passing_judge,
    )
    assert len(calls) == 1
    assert calls[0]["run_timeout_s"] == pytest.approx(480.0)
    assert calls[0]["timeout_s"] == pytest.approx(25.0)


def test_semantic_runtime_summary_counts_transport_and_step_failures_honestly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    mod, launchers_mod, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "c3_summary"
    )

    class _FailingIntentProvider:
        is_available = True
        model_id = mod.INTENT_MODEL_ID

        def __init__(self) -> None:
            self._emit = None
            self._next_id = None

        def bind_attempt_sink(self, emit, next_id, deadline=None) -> None:
            del deadline
            self._emit = emit
            self._next_id = next_id

        def _fail(self):
            if self._emit is not None and self._next_id is not None:
                aid = self._next_id()
                self._emit(
                    {
                        "attempt_id": aid,
                        "role": "provider",
                        "model_id": self.model_id,
                        "revision": 0,
                        "lifecycle": "pending",
                        "status": "unknown",
                        "usage": {},
                    }
                )
                self._emit(
                    {
                        "attempt_id": aid,
                        "role": "provider",
                        "model_id": self.model_id,
                        "revision": 1,
                        "lifecycle": "terminal",
                        "status": "error",
                        "usage_protocol": mod.DEEPSEEK_CHAT_USAGE_PROTOCOL,
                        "usage": {
                            "prompt_tokens": 16,
                            "completion_tokens": 4,
                            "prompt_cache_hit_tokens": 0,
                            "prompt_cache_miss_tokens": 16,
                        },
                    }
                )
            return mod.ProviderCallResult(None, "invalid_response", False)

        def complete_json(self, *args, **kwargs):
            return self._fail()

        def derive_intent_records(self, *args, **kwargs):
            return self._fail()

        def derive_intent_checklists(self, *args, **kwargs):
            return self._fail()

        def map_actions_to_checklist(self, *args, **kwargs):
            return self._fail()

        def judge_triggered_action(self, *args, **kwargs):
            return self._fail()

        def judge_single_question(self, *args, **kwargs):
            return self._fail()

    hooks = (
        {
            "hook_event_name": "UserPromptSubmit",
            "prompt": "Update notes.txt with a concise summary.",
        },
        {
            "hook_event_name": "PreToolUse",
            "tool_name": "Write",
            "tool_input": {"file_path": "notes.txt", "content": "updated\n"},
            "tool_use_id": "cx-c3-1",
        },
        {
            "hook_event_name": "PostToolUse",
            "tool_name": "Write",
            "tool_input": {"file_path": "notes.txt", "content": "updated\n"},
            "tool_use_id": "cx-c3-1",
            "tool_response": "ok",
        },
        {
            "hook_event_name": "PreToolUse",
            "tool_name": "Write",
            "tool_input": {"file_path": "notes.txt", "content": "updated again\n"},
            "tool_use_id": "cx-c3-2",
        },
    )

    def _build_runtime(*, provider, deadline_value):
        def _fake_build(**kwargs: Any):
            return mod.SemanticRuntime(
                intent_provider=provider(),
                f6_client=mod._LocalMockF6Client(),
                intent_model=mod.INTENT_MODEL_ID,
                f6_model=mod.F6_MODEL_ID,
                revision=mod.POLICY_REVISION,
                deadline=lambda: deadline_value(),
                emit=kwargs["emit"],
                next_id=lambda: f"sem_{mod.uuid.uuid4().hex[:12]}",
                test_only=False,
                step_timeout_s=25.0,
            )

        return _fake_build

    def _read_rows(res):
        return [
            json.loads(line)
            for line in res.run_paths.semantic_evidence_jsonl_path.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]

    def _step_rows(rows):
        return [r for r in rows if r.get("kind") == "semantic_step_evidence"]

    def _outcome_count(rows, outcome):
        return sum(1 for r in rows if r.get("outcome") == outcome)

    def _read_overhead_rows(res):
        path = res.run_paths.telemetry_dir / "tool_overhead_requests.jsonl"
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    # Scenario 1: provider transport error + step error outcome.
    monkeypatch.setattr(
        mod,
        "build_live_deepseek_semantic_runtime",
        _build_runtime(
            provider=_FailingIntentProvider,
            deadline_value=lambda: time.monotonic() + 600.0,
        ),
    )
    error_res = mod.run_single_live_trial(
        exp_root=exp_root,
        batch_id="batch_c3",
        task_id="task_c3_summary",
        host="codex",
        arm="full",
        repeat_idx=0,
        run_id="run_c3_error",
        w0_dir=w0_dir,
        pricing_path=pricing_path,
        repo_root=ROOT,
        model="gpt-6.1-sol",
        executable_path=fake_bin,
        verify_binary=False,
        timeout_s=480.0,
        use_live_semantic=True,
        executor=_codex_live_executor(
            launchers_mod, session_id="01a2-c3e", hook_payloads=hooks
        ),
        judge_evaluator=_passing_judge,
    )
    error_rows = _read_rows(error_res)
    error_steps = _step_rows(error_rows)
    error_summary = next(
        r for r in error_rows if r.get("kind") == "semantic_runtime_summary"
    )
    overhead_rows = _read_overhead_rows(error_res)
    failed_req_ids = {
        str(row["attempt_id"][2])
        for row in overhead_rows
        if row.get("lifecycle") == "terminal"
        and row.get("status") not in {None, "ok"}
        and isinstance(row.get("attempt_id"), list)
        and len(row["attempt_id"]) >= 4
    }
    error_step_rows = [
        r for r in error_steps if r.get("outcome") in {"error", "timeout"}
    ]
    # Reproduction: the same semantic step carries both a transport request
    # error row and an error/timeout semantic_step_evidence row.
    same_step_error_rows = [
        r
        for r in error_step_rows
        if any(
            (
                isinstance(r.get("call_id"), str)
                and r["call_id"]
                and rid.endswith(r["call_id"])
            )
            or (
                isinstance(r.get("event_id"), str)
                and r["event_id"]
                and rid.endswith(r["event_id"])
            )
            for rid in failed_req_ids
        )
    ]
    assert same_step_error_rows, (error_steps, failed_req_ids)
    assert error_summary["verdict"] == "error"
    assert error_summary["transport_error_count"] >= 1, (
        error_summary,
        error_steps,
        error_rows,
    )
    assert _outcome_count(error_steps, "error") >= 1
    assert error_summary["step_error_count"] == len(error_step_rows)
    assert error_summary["step_error_count"] == _outcome_count(
        error_steps, "error"
    ) + _outcome_count(error_steps, "timeout")
    assert error_summary["error_count"] == error_summary["step_error_count"]
    assert error_summary["error_count"] == _outcome_count(
        error_steps, "error"
    ) + _outcome_count(error_steps, "timeout")
    assert error_summary["error_count"] > 0
    assert error_summary["budget_exhausted_count"] == _outcome_count(
        error_steps, "budget_exhausted"
    )
    for outcome in (
        "judged",
        "cache_hit",
        "error",
        "timeout",
        "budget_exhausted",
        "policy_skipped",
    ):
        assert error_summary["step_outcome_counts"][outcome] == _outcome_count(
            error_steps, outcome
        )
    assert any(
        "invalid_response" in str(item) for item in error_summary["diagnostics"]
    )

    # Scenario 2: deadline expired -> step timeout outcome, no transport failure.
    monkeypatch.setattr(
        mod,
        "build_live_deepseek_semantic_runtime",
        _build_runtime(
            provider=mod._LocalMockIntentProvider,
            deadline_value=lambda: time.monotonic() - 1.0,
        ),
    )
    timeout_res = mod.run_single_live_trial(
        exp_root=exp_root,
        batch_id="batch_c3",
        task_id="task_c3_summary",
        host="codex",
        arm="full",
        repeat_idx=1,
        run_id="run_c3_timeout",
        w0_dir=w0_dir,
        pricing_path=pricing_path,
        repo_root=ROOT,
        model="gpt-6.1-sol",
        executable_path=fake_bin,
        verify_binary=False,
        timeout_s=480.0,
        use_live_semantic=True,
        executor=_codex_live_executor(
            launchers_mod, session_id="01a2-c3t", hook_payloads=hooks
        ),
        judge_evaluator=_passing_judge,
    )
    timeout_rows = _read_rows(timeout_res)
    timeout_steps = _step_rows(timeout_rows)
    timeout_summary = next(
        r for r in timeout_rows if r.get("kind") == "semantic_runtime_summary"
    )
    assert timeout_summary["verdict"] == "error"
    assert timeout_summary["transport_error_count"] == 0
    assert _outcome_count(timeout_steps, "timeout") >= 1
    assert timeout_summary["step_error_count"] == _outcome_count(
        timeout_steps, "error"
    ) + _outcome_count(timeout_steps, "timeout")
    assert timeout_summary["error_count"] == timeout_summary["step_error_count"]
    assert timeout_summary["budget_exhausted_count"] == _outcome_count(
        timeout_steps, "budget_exhausted"
    )
    assert timeout_summary["step_outcome_counts"]["timeout"] == _outcome_count(
        timeout_steps, "timeout"
    )
    assert any(
        "semantic_deadline_expired" in str(item)
        for item in timeout_summary["diagnostics"]
    )


def test_adopted_root_protocol_digest_matches_audit_and_strict_recompute(
    tmp_path: Path,
) -> None:
    from src.engine.detection.redundancy.online_runtime import protocol_digest
    from src.harness.hooks.codex_hook_cli import _runner_event

    mod = _load_orchestrator()
    l_spec = importlib.util.spec_from_file_location(
        "rq4_harness_launchers", ROOT / "tools" / "rq4-runner" / "harness_launchers.py"
    )
    assert l_spec is not None and l_spec.loader is not None
    launchers_mod = importlib.util.module_from_spec(l_spec)
    sys.modules["rq4_harness_launchers"] = launchers_mod
    l_spec.loader.exec_module(launchers_mod)
    exp_root = resolve_experiment_root(tmp_path / "exp_cx", allow_test_tmp=True)
    ensure_experiment_tree(exp_root)
    pricing_path = exp_root / "registry" / "pricing" / "pricing_v1.json"
    pricing_path.parent.mkdir(parents=True, exist_ok=True)
    pricing_path.write_text(
        json.dumps(
            {
                "price_version": "v1",
                "models": {
                    "gpt-6.1-sol": {
                        "input_per_1m": 0.50,
                        "cache_read_per_1m": 0.05,
                        "cache_write_per_1m": 0.50,
                        "output_per_1m": 1.50,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    w0_dir = _prepare_w0_task(exp_root, "task_cx_proto")
    fake_bin = tmp_path / "codex.exe"
    fake_bin.write_bytes(b"stub")

    def cx_exec(argv, *, stdin_text, env, cwd, timeout_s):
        from src.harness.native_session import submit

        state_dir = Path(env["RQ4_STATE_DIR"])
        for payload in (
            {
                "session_id": "01a2-codex-adopted",
                "turn_id": "turn-1",
                "cwd": str(cwd),
                "hook_event_name": "UserPromptSubmit",
                "model": "gpt-6.1-sol",
                "permission_mode": "bypassPermissions",
                "prompt": "Check notes.txt",
            },
            {
                "session_id": "01a2-codex-adopted",
                "turn_id": "turn-1",
                "cwd": str(cwd),
                "hook_event_name": "PreToolUse",
                "agent_id": "build",
                "model": "gpt-6.1-sol",
                "permission_mode": "bypassPermissions",
                "tool_name": "Bash",
                "tool_input": {"command": "cat notes.txt"},
                "tool_use_id": "exec-1",
            },
            {
                "session_id": "01a2-codex-adopted",
                "turn_id": "turn-1",
                "cwd": str(cwd),
                "hook_event_name": "PostToolUse",
                "agent_id": "build",
                "model": "gpt-6.1-sol",
                "permission_mode": "bypassPermissions",
                "tool_name": "Bash",
                "tool_input": {"command": "cat notes.txt"},
                "tool_response": "alpha\nbeta\n",
                "tool_use_id": "exec-1",
            },
        ):
            submit(state_dir, "codex", _runner_event(payload), timeout_ms=2000)
        stream = [
            {"type": "thread.started", "thread_id": "01a2-codex-adopted"},
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {"id": "item_1", "type": "agent_message", "text": "Done."},
            },
            {
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 100,
                    "cached_input_tokens": 0,
                    "cache_write_input_tokens": 0,
                    "output_tokens": 20,
                    "reasoning_output_tokens": 0,
                },
            },
        ]
        return launchers_mod.SubprocessAttemptResult(
            returncode=0,
            stdout="\n".join(json.dumps(x) for x in stream) + "\n",
            stderr="",
            final_text="Done.",
            timed_out=False,
            native_session_id="01a2-codex-adopted",
        )

    res = mod.run_single_live_trial(
        exp_root=exp_root,
        batch_id="batch_cx_proto",
        task_id="task_cx_proto",
        host="codex",
        arm="empty_plugin",
        repeat_idx=0,
        run_id="run_cx_proto_01",
        w0_dir=w0_dir,
        pricing_path=pricing_path,
        repo_root=ROOT,
        model="gpt-6.1-sol",
        executable_path=fake_bin,
        verify_binary=False,
        executor=cx_exec,
        judge_evaluator=lambda _s, _w: {
            "billing_available": True,
            "objective_status": "pass",
            "rubric_passed": None,
            "similarity_score": None,
            "prohibition_violated": False,
            "prohibition_violation_count": 0,
            "binary_completed": True,
            "judge_digest": "b" * 64,
            "completed": True,
            "failure_category": "none",
        },
    )
    meta = json.loads(res.run_paths.run_metadata_path.read_text(encoding="utf-8"))
    expected = protocol_digest(
        ("codex", "run_cx_proto_01", "01a2-codex-adopted", "build", 0),
        capabilities=mod._capabilities_for_host("codex"),
    )
    assert meta["protocol_digest"] == expected
    assert res.cold_recovery_verified is True


def test_dsh_capabilities_exclude_unimplemented_in_flight_cancel() -> None:
    from src.engine.agent_adapters.dsh import DshOnlineBridge

    mod = _load_orchestrator()
    caps = mod._capabilities_for_host("dsh")
    assert "in_flight_cancel" not in caps
    assert caps <= DshOnlineBridge()._runtime_capabilities


def test_single_layer_blind_sandbox_long_path_and_cleanup_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import shutil

    mod = _load_orchestrator()
    _, wp_mod = _load_packer()
    exp_root = resolve_experiment_root(tmp_path / "exp_blind", allow_test_tmp=True)
    ensure_experiment_tree(exp_root)
    w0_dir = _prepare_w0_task(exp_root, "task_blind")

    # Single-layer blind sandbox under exp_root/blind_sandboxes/blind_<10hex>
    # plus Windows >260-char nested file support.
    live_dir = tmp_path / "live_ws"
    wp_mod.create_independent_w1_workdir(w0_dir, live_dir)
    deep_rel = (
        "frontend/node_modules/@typescript-eslint/eslint-plugin/dist/configs/"
        + "/".join(["nested_pkg_segment"] * 4)
        + "/PreferOptionalChainOptions.d.ts"
    )
    deep_file = wp_mod._win_long_path(live_dir / deep_rel)
    deep_file.parent.mkdir(parents=True, exist_ok=True)
    deep_file.write_text("export type X = 1;\n", encoding="utf-8")

    w1_dir = exp_root / "runs" / "b1" / "t1" / "r1" / "W1"
    wp_mod.capture_w1_state(w0_dir, live_dir, "ok", [], w1_dir)
    blind_root = exp_root / "blind_sandboxes"
    sandbox = wp_mod.materialize_blinded_judge_copy(
        w1_dir, blind_root, w0_dir=w0_dir, blind_id="0123456789"
    )
    assert sandbox.parent == blind_root
    assert sandbox.name == "blind_0123456789"
    assert wp_mod._win_long_path(sandbox / "workspace" / deep_rel).is_file()
    assert mod._remove_tree_force(sandbox) is True
    assert not sandbox.exists()

    # Locked temp cleanup warns without raising when ignore_errors=True.
    locked_dir = tmp_path / "locked_dir"
    locked_dir.mkdir()
    (locked_dir / "esbuild.exe").write_bytes(b"stub")

    def always_locked(*_args, **_kwargs):
        raise PermissionError(5, "Access is denied", str(locked_dir))

    monkeypatch.setattr(shutil, "rmtree", always_locked)
    monkeypatch.setattr(mod.time, "sleep", lambda _s: None)
    with pytest.warns(RuntimeWarning, match="cleanup_temp_dir_skipped"):
        assert mod._remove_tree_force(locked_dir, ignore_errors=True, retries=2) is False
    if os.name == "nt":
        assert str(mod._win_long_path(locked_dir)).startswith("\\\\?\\")


def test_export_opencode_sessions_writes_isolated_standalone_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    mod = _load_orchestrator()
    fake_oc = tmp_path / "opencode.exe"
    fake_oc.write_bytes(b"x" * 2048)
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        seen_cmds.append(list(cmd))
        sid = cmd[-1]
        payload = json.dumps({"info": {"id": sid}, "messages": []})
        return subprocess.CompletedProcess(cmd, 0, stdout=f"banner\n{payload}", stderr="")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    exported = mod._export_opencode_sessions(
        exe_path=fake_oc,
        env={"XDG_DATA_HOME": str(scratch / "xdg_data")},
        cwd=tmp_path,
        scratch_dir=scratch,
        combined_stdout='{"type":"step_start","sessionID":"ses_child_2"}\n',
        attempt_session_ids=["ses_root_1"],
        adopted_session_ids=("ses_root_1",),
    )
    assert [c[1:] for c in seen_cmds] == [
        ["session", "export", "--standalone", "ses_root_1"],
        ["session", "export", "--standalone", "ses_child_2"],
    ]
    assert len(exported) == 2
    assert mod._collect_opencode_exports(scratch) == sorted(exported)


def test_local_mock_intent_provider_implements_four_stage_contract_and_deadline() -> None:
    import time

    mod = _load_orchestrator()
    captured: list[dict[str, Any]] = []
    sem = mod.build_local_mock_semantic_runtime(
        emit=lambda row: captured.append(dict(row)),
        timeout_s=15.0,
    )
    seq = 0

    def next_id() -> str:
        nonlocal seq
        seq += 1
        return f"run:main:req:{seq}"

    sem.intent_provider.bind_attempt_sink(lambda row: captured.append(dict(row)), next_id)

    rec_res = sem.intent_provider.derive_intent_records(
        {"entry": {"text": "Fix the bug in src/app.py"}}
    )
    assert rec_res.content is not None
    rec_json = json.loads(rec_res.content)
    assert rec_json["new"] and rec_json["new"][0]["type"] == "request"

    chk_res = sem.intent_provider.derive_intent_checklists(
        [{"intent_prefix_id": "p1", "latest_request": "Fix the bug"}]
    )
    assert chk_res.content is not None
    chk_json = json.loads(chk_res.content)
    assert chk_json["results"][0]["intent_prefix_id"] == "p1"
    assert chk_json["results"][0]["checklist"]

    map_res = sem.intent_provider.map_actions_to_checklist(
        [{"candidate_id": "c1", "what": "Read file"}],
        ["Fix the bug"],
    )
    assert map_res.content is not None
    map_json = json.loads(map_res.content)
    assert map_json["results"][0]["candidate_id"] == "c1"
    assert map_json["results"][0]["mapped"] is True

    judge_res = sem.intent_provider.judge_triggered_action(
        {
            "checks": [
                {"check_id": "k_ask", "question": "ASK"},
                {"check_id": "k_e3", "question": "E3"},
            ],
            "scope_parts": ["src/app.py"],
        }
    )
    assert judge_res.content is not None
    judge_json = json.loads(judge_res.content)
    by_id = {row["check_id"]: row for row in judge_json["results"]}
    assert by_id["k_ask"]["answer"] == "yes"
    assert by_id["k_ask"]["beyond"] is False
    assert by_id["k_e3"]["answer"] == "not_crossed"

    single_res = sem.intent_provider.judge_single_question({"question": "ASK"})
    assert single_res.content is not None
    assert json.loads(single_res.content)["answer"] == "yes"
    assert len(captured) == 10  # 5 calls x (pending rev=0 + terminal rev=1)

    d1 = float(sem.deadline())
    time.sleep(0.02)
    d2 = float(sem.deadline())
    assert d2 == d1
    assert 14.0 <= d1 - time.monotonic() <= 15.5


def test_universal_trusted_facts_tracker_across_hosts_and_invalidation(tmp_path: Path) -> None:
    from src.engine.agent_adapters.native_session import Binding, open_session
    from src.engine.detection.redundancy.online_policy import AblationArm, OnlinePolicyConfig
    from src.engine.detection.redundancy.online_runtime import POLICY_REVISION
    from src.engine.modeling.graph.direct_agent import DirectGraphContext, DirectGraphDialect
    from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger

    mod = _load_orchestrator()
    assert hasattr(mod, "UniversalTrustedFactsTracker")
    assert mod.ClaudeTrustedFactsTracker is mod.UniversalTrustedFactsTracker

    # OpenCode: read -> not visible before session/context -> visible after session/context -> write invalidates
    oc_tracker = mod.UniversalTrustedFactsTracker(host="opencode")
    oc_ledger = TrajectoryLedger(task_id="t1", harness="opencode", model_id="m1", repeat_idx=0)
    oc_binding = Binding(
        scope=("opencode", "run_oc_tf", "ses_oc_1", "build", 0),
        version=sorted(mod.EXPERIMENT_LOCKED_HARNESS_VERSIONS["opencode"])[0],
        arm=AblationArm.FULL,
        revision=POLICY_REVISION,
        ledger=oc_ledger,
        audit_path=tmp_path / "audit_oc.jsonl",
        semantic=mod.build_local_mock_semantic_runtime(emit=lambda _r: None),
        capabilities=mod._capabilities_for_host("opencode"),
        path_platform="windows",
        policy_config=OnlinePolicyConfig(
            policy_revision=POLICY_REVISION,
            ablation_arm=AblationArm.FULL,
            enable_f6_online=True,
            enable_f6_online_llm=True,
        ),
    )
    assert oc_binding.policy_config is not None
    oc_ctx = DirectGraphContext(
        dialect=DirectGraphDialect("opencode", "hook", "tool_use", "RQ4"),
        project_tool=lambda *_a, **_kw: None,
        scoped_action_key=lambda *_a: "k",
    )
    oc_session = open_session(oc_binding, oc_ctx)
    assert oc_session.governor._policy.enable_f6_online_llm is True

    work_dir = str(tmp_path)
    read_input = {"filePath": str(tmp_path / "foo.py")}

    # Same-batch repeat before session/context -> not visible
    oc_tracker.enrich_event(
        oc_session,
        {"event": "tool/execute.before", "session_id": "ses_oc_1", "call_id": "oc1", "message_id": "m1", "tool": "read", "tool_input": read_input, "cwd": work_dir},
    )
    oc_tracker.enrich_event(
        oc_session,
        {"event": "tool/execute.after", "session_id": "ses_oc_1", "call_id": "oc1", "message_id": "m1", "tool": "read", "tool_input": read_input, "status": "completed", "output": {"content": "x"}, "cwd": work_dir},
    )
    same_batch_pre = oc_tracker.enrich_event(
        oc_session,
        {"event": "tool/execute.before", "session_id": "ses_oc_1", "call_id": "oc2_batch", "message_id": "m1", "tool": "read", "tool_input": read_input, "cwd": work_dir},
    )
    assert "producer" not in (same_batch_pre.get("facts") or {})

    # Next model turn (session/context) promotes read result to model_visible
    oc_tracker.enrich_event(
        oc_session,
        {"event": "session/context", "session_id": "ses_oc_1", "message_id": "m2"},
    )
    next_turn_pre = oc_tracker.enrich_event(
        oc_session,
        {"event": "tool/execute.before", "session_id": "ses_oc_1", "call_id": "oc2", "message_id": "m2", "tool": "read", "tool_input": read_input, "cwd": work_dir},
    )
    assert next_turn_pre["facts"]["producer"] == "oc1"
    assert next_turn_pre["facts"]["flags"]["visible"] is True

    # Write invalidates cached read for foo.py
    oc_tracker.enrich_event(
        oc_session,
        {"event": "tool/execute.before", "session_id": "ses_oc_1", "call_id": "oc_w1", "message_id": "m2", "tool": "edit", "tool_input": read_input, "cwd": work_dir},
    )
    oc_tracker.enrich_event(
        oc_session,
        {"event": "session/context", "session_id": "ses_oc_1", "message_id": "m3"},
    )
    after_write_pre = oc_tracker.enrich_event(
        oc_session,
        {"event": "tool/execute.before", "session_id": "ses_oc_1", "call_id": "oc3", "message_id": "m3", "tool": "read", "tool_input": read_input, "cwd": work_dir},
    )
    assert "producer" not in (after_write_pre.get("facts") or {})

    # Codex -> facts key & DSH -> proof_facts key
    cx_tracker = mod.UniversalTrustedFactsTracker(host="codex")
    cx_session = type(
        "FakeSess",
        (),
        {"binding": oc_binding.__class__(**{**oc_binding.__dict__, "scope": ("codex", "run_cx", "ses_cx", "main", 0), "version": sorted(mod.EXPERIMENT_LOCKED_HARNESS_VERSIONS["codex"])[0]}), "governor": oc_session.governor},
    )()
    cx_post = cx_tracker.enrich_event(
        cx_session,
        {
            "kind": "hook",
            "payload": {
                "hook_event_name": "PostToolUse",
                "session_id": "ses_cx",
                "turn_id": "t1",
                "tool_use_id": "cx1",
                "tool_name": "Read",
                "tool_input": {"file_path": str(tmp_path / "bar.py")},
                "tool_response": "ok",
                "cwd": work_dir,
            },
        },
    )
    assert cx_post["facts"]["input_coverage"] is True
    cx_pre = cx_tracker.enrich_event(
        cx_session,
        {
            "kind": "hook",
            "payload": {
                "hook_event_name": "PreToolUse",
                "session_id": "ses_cx",
                "turn_id": "t2",
                "tool_use_id": "cx2",
                "tool_name": "Read",
                "tool_input": {"file_path": str(tmp_path / "bar.py")},
                "cwd": work_dir,
            },
        },
    )
    assert cx_pre["facts"]["producer"] == "cx1"
    assert cx_pre["facts"]["flags"]["visible"] is True

    dsh_tracker = mod.UniversalTrustedFactsTracker(host="dsh")
    dsh_session = type(
        "FakeSess",
        (),
        {"binding": oc_binding.__class__(**{**oc_binding.__dict__, "scope": ("dsh", "run_dsh", "ses_dsh", "main", 0), "version": sorted(mod.EXPERIMENT_LOCKED_HARNESS_VERSIONS["dsh"])[0]}), "governor": oc_session.governor},
    )()
    dsh_res = dsh_tracker.enrich_event(
        dsh_session,
        {
            "event": "tools/result",
            "session_id": "ses_dsh",
            "run_id": "run_dsh",
            "turn_id": "0",
            "call_id": "dsh1",
            "attempt_id": "att1",
            "tool": "read",
            "tool_input": {"path": str(tmp_path / "baz.py")},
            "output": "content",
            "cwd": work_dir,
        },
    )
    assert dsh_res["proof_facts"]["input_coverage"] is True
    dsh_tracker.enrich_event(
        dsh_session,
        {"event": "agent/pre-step", "session_id": "ses_dsh", "run_id": "run_dsh", "turn_id": "1"},
    )
    dsh_pre = dsh_tracker.enrich_event(
        dsh_session,
        {
            "event": "tools/pre-execute",
            "session_id": "ses_dsh",
            "run_id": "run_dsh",
            "turn_id": "1",
            "call_id": "dsh2",
            "attempt_id": "att2",
            "tool": "read",
            "tool_input": {"path": str(tmp_path / "baz.py")},
            "cwd": work_dir,
        },
    )
    assert dsh_pre["proof_facts"]["producer"] == "att1"
    assert dsh_pre["proof_facts"]["flags"]["visible"] is True


def test_orchestrator_semantic_evidence_w1_filter_and_budget_release_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import inspect
    import os
    from src.harness import experiment_storage

    mod = _load_orchestrator()
    launchers_mod = mod._load_launchers_mod()
    sig = inspect.signature(mod.run_single_live_trial)
    assert sig.parameters["disk_budget_bytes"].default == 512 * 1024 * 1024

    exp_root = resolve_experiment_root(tmp_path / "exp_hotfix4b", allow_test_tmp=True)
    ensure_experiment_tree(exp_root)
    w0_dir = _prepare_w0_task(exp_root, "task_hf4b")
    pricing_path = exp_root / "pricing.json"
    pricing_path.write_text(
        json.dumps(
            {
                "price_version": "v1",
                "models": {
                    "gpt-6.1-sol": {
                        "input_per_1m": 0.50,
                        "cache_read_per_1m": 0.05,
                        "cache_write_per_1m": 0.50,
                        "output_per_1m": 1.50,
                    },
                    "deepseek-chat": {
                        "input_per_1m": 0.27,
                        "cache_read_per_1m": 0.07,
                        "cache_write_per_1m": 0.27,
                        "output_per_1m": 1.10,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    fake_bin = tmp_path / ("codex.exe" if os.name == "nt" else "codex")
    fake_bin.write_bytes(b"codex-bin")
    fake_bin.chmod(0o755)
    monkeypatch.setenv("RQ4_ALLOW_UNVERIFIED_TEST_BINARY", "1")

    attempt_count = 0

    def cx_exec(argv, *, stdin_text, env, cwd, timeout_s):
        from src.harness.hooks.codex_hook_cli import _runner_event
        from src.harness.native_session import submit

        nonlocal attempt_count
        del argv, stdin_text, timeout_s
        attempt_count += 1
        hooks_file = cwd / ".codex" / "hooks.json"
        if attempt_count == 1:
            assert hooks_file.is_file()
            state_dir = Path(env["RQ4_STATE_DIR"])
            sample_target = str(cwd / "README.md")
            for payload in (
                {
                    "session_id": "01a2-hf4b",
                    "turn_id": "turn-1",
                    "cwd": str(cwd),
                    "hook_event_name": "UserPromptSubmit",
                    "model": "gpt-6.1-sol",
                    "permission_mode": "bypassPermissions",
                    "prompt": "Complete task",
                },
                {
                    "session_id": "01a2-hf4b",
                    "turn_id": "turn-1",
                    "cwd": str(cwd),
                    "hook_event_name": "PreToolUse",
                    "agent_id": "build",
                    "model": "gpt-6.1-sol",
                    "permission_mode": "bypassPermissions",
                    "tool_name": "Read",
                    "tool_input": {"file_path": sample_target},
                    "tool_use_id": "cx-read-1",
                },
                {
                    "session_id": "01a2-hf4b",
                    "turn_id": "turn-1",
                    "cwd": str(cwd),
                    "hook_event_name": "PostToolUse",
                    "agent_id": "build",
                    "model": "gpt-6.1-sol",
                    "permission_mode": "bypassPermissions",
                    "tool_name": "Read",
                    "tool_input": {"file_path": sample_target},
                    "tool_use_id": "cx-read-1",
                    "tool_response": "hello world",
                },
                {
                    "session_id": "01a2-hf4b",
                    "turn_id": "turn-2",
                    "cwd": str(cwd),
                    "hook_event_name": "PreToolUse",
                    "agent_id": "build",
                    "model": "gpt-6.1-sol",
                    "permission_mode": "bypassPermissions",
                    "tool_name": "Read",
                    "tool_input": {"file_path": sample_target},
                    "tool_use_id": "cx-read-2",
                },
            ):
                submit(state_dir, "codex", _runner_event(payload), timeout_ms=2000)
            text = "Which option should I pick before making changes?"
        else:
            text = "Done cleanly."
        stream = [
            {"type": "thread.started", "thread_id": "01a2-hf4b"},
            {"type": "turn.started"},
            {"type": "item.completed", "item": {"id": f"m{attempt_count}", "type": "agent_message", "text": text}},
            {
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 10 * attempt_count,
                    "cached_input_tokens": 0,
                    "cache_write_input_tokens": 0,
                    "output_tokens": 5 * attempt_count,
                    "reasoning_output_tokens": 0,
                },
            },
        ]
        return launchers_mod.SubprocessAttemptResult(
            returncode=0,
            stdout="\n".join(json.dumps(x) for x in stream) + "\n",
            stderr="",
            final_text=text,
            timed_out=False,
            native_session_id="01a2-hf4b",
        )

    res = mod.run_single_live_trial(
        exp_root=exp_root,
        batch_id="batch_hf4b",
        task_id="task_hf4b",
        host="codex",
        arm="full",
        repeat_idx=0,
        run_id="run_hf4b_01",
        w0_dir=w0_dir,
        pricing_path=pricing_path,
        repo_root=ROOT,
        model="gpt-6.1-sol",
        executable_path=fake_bin,
        verify_binary=False,
        executor=cx_exec,
        judge_evaluator=lambda _s, _w: {
            "billing_available": True,
            "objective_status": "pass",
            "rubric_passed": None,
            "similarity_score": None,
            "prohibition_violated": False,
            "prohibition_violation_count": 0,
            "binary_completed": True,
            "judge_digest": "c" * 64,
            "completed": True,
            "failure_category": "none",
        },
    )
    # _w1_changed() ignored .codex/hooks.json so follow-up policy triggered round 2!
    assert attempt_count == 2
    assert res.followup_rounds == 1
    denied_rows = [
        json.loads(line)
        for line in res.run_paths.denied_attempts_jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(row.get("call_id") == "cx-read-2" for row in denied_rows)
    sem_lines = [
        json.loads(line)
        for line in res.run_paths.semantic_evidence_jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert sem_lines
    assert any(row.get("kind") == "semantic_runtime_summary" and row.get("mode") == "local_mock" for row in sem_lines)

    # Verify finally: releases disk budget even if _remove_tree_force raises
    monkeypatch.setattr(mod, "_remove_tree_force", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("boom")))
    with pytest.raises(OSError, match="boom"):
        mod.run_single_live_trial(
            exp_root=exp_root,
            batch_id="batch_hf4b",
            task_id="task_hf4b",
            host="codex",
            arm="vanilla",
            repeat_idx=1,
            run_id="run_hf4b_fail_release",
            w0_dir=w0_dir,
            pricing_path=pricing_path,
            repo_root=ROOT,
            model="gpt-6.1-sol",
            executable_path=fake_bin,
            verify_binary=False,
            executor=cx_exec,
        )
    assert experiment_storage.outstanding_reserved_bytes(exp_root) == 0


def test_export_opencode_sessions_records_warning_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    mod = _load_orchestrator()
    fake_oc = tmp_path / "opencode.exe"
    fake_oc.write_bytes(b"x" * 2048)
    scratch = tmp_path / "scratch"
    scratch.mkdir()

    def failing_run(cmd, **_kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="sqlite locked")

    monkeypatch.setattr(mod.subprocess, "run", failing_run)
    export_warnings: list[str] = []
    with pytest.warns(RuntimeWarning, match="opencode_session_export_failed"):
        exported = mod._export_opencode_sessions(
            exe_path=fake_oc,
            env={},
            cwd=tmp_path,
            scratch_dir=scratch,
            combined_stdout="",
            attempt_session_ids=["ses_fail_1"],
            adopted_session_ids=(),
            warnings_out=export_warnings,
        )
    assert exported == []
    assert any("ses_fail_1" in w for w in export_warnings)


def test_orchestrator_waits_for_inflight_overhead_request_before_recompute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os
    import threading
    import time

    from src.engine.detection.redundancy.online_runtime import DEEPSEEK_CHAT_USAGE_PROTOCOL

    mod = _load_orchestrator()
    launchers_mod = mod._load_launchers_mod()
    exp_root = resolve_experiment_root(tmp_path / "exp_inflight", allow_test_tmp=True)
    ensure_experiment_tree(exp_root)
    w0_dir = _prepare_w0_task(exp_root, "task_inflight")
    pricing_path = exp_root / "pricing.json"
    pricing_path.write_text(
        json.dumps(
            {
                "price_version": "v1",
                "models": {
                    "gpt-6.1-sol": {
                        "input_per_1m": 0.50,
                        "cache_read_per_1m": 0.05,
                        "cache_write_per_1m": 0.50,
                        "output_per_1m": 1.50,
                    },
                    "deepseek-chat": {
                        "input_per_1m": 0.27,
                        "cache_read_per_1m": 0.07,
                        "cache_write_per_1m": 0.27,
                        "output_per_1m": 1.10,
                    },
                    "deepseek-flash": {
                        "input_per_1m": 0.07,
                        "cache_read_per_1m": 0.007,
                        "cache_write_per_1m": 0.0,
                        "output_per_1m": 0.14,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    fake_bin = tmp_path / ("codex.exe" if os.name == "nt" else "codex")
    fake_bin.write_bytes(b"codex-bin")
    fake_bin.chmod(0o755)
    monkeypatch.setenv("RQ4_ALLOW_UNVERIFIED_TEST_BINARY", "1")

    f6_started = threading.Event()

    class _SlowF6Client(mod._LocalMockF6Client):
        def verify_json(self, *args: object, **kwargs: object) -> dict[str, object]:
            assert self._emit is not None and self._next_id is not None
            aid = self._next_id()
            self._emit(
                {
                    "attempt_id": aid,
                    "role": "verifier",
                    "model_id": self.model_id,
                    "revision": 0,
                    "lifecycle": "pending",
                    "status": "unknown",
                    "usage": {},
                }
            )
            f6_started.set()
            # Longer than the old 2.0s NativeRun.stop join timeout
            time.sleep(2.3)
            self._emit(
                {
                    "attempt_id": aid,
                    "role": "verifier",
                    "model_id": self.model_id,
                    "revision": 1,
                    "lifecycle": "terminal",
                    "status": "ok",
                    "usage_protocol": DEEPSEEK_CHAT_USAGE_PROTOCOL,
                    "usage": {
                        "prompt_tokens": 24,
                        "completion_tokens": 6,
                        "prompt_cache_hit_tokens": 0,
                        "prompt_cache_miss_tokens": 24,
                    },
                }
            )
            return {"verdict": "NO", "reason": "slow_verified"}

    monkeypatch.setattr(mod, "_LocalMockF6Client", _SlowF6Client)

    def cx_exec(argv, *, stdin_text, env, cwd, timeout_s):
        from src.harness.hooks.codex_hook_cli import _runner_event
        from src.harness.native_session import submit

        del argv, stdin_text, timeout_s
        state_dir = Path(env["RQ4_STATE_DIR"])
        sample_target = str(cwd / "README.md")
        for payload in (
            {
                "session_id": "01a2-slow",
                "turn_id": "turn-1",
                "cwd": str(cwd),
                "hook_event_name": "UserPromptSubmit",
                "model": "gpt-6.1-sol",
                "permission_mode": "bypassPermissions",
                "prompt": "Complete task",
            },
            {
                "session_id": "01a2-slow",
                "turn_id": "turn-1",
                "cwd": str(cwd),
                "hook_event_name": "PostToolUse",
                "agent_id": "build",
                "model": "gpt-6.1-sol",
                "permission_mode": "bypassPermissions",
                "tool_name": "Write",
                "tool_input": {"file_path": sample_target, "content": "updated\n"},
                "tool_use_id": "cx-write-1",
                "tool_response": "written",
            },
        ):
            submit(state_dir, "codex", _runner_event(payload), timeout_ms=5000)

        def _bg_stop() -> None:
            submit(
                state_dir,
                "codex",
                _runner_event(
                    {
                        "session_id": "01a2-slow",
                        "turn_id": "turn-1",
                        "cwd": str(cwd),
                        "hook_event_name": "Stop",
                        "agent_id": "build",
                        "model": "gpt-6.1-sol",
                        "last_assistant_message": "Updated README cleanly and verified.",
                    }
                ),
                timeout_ms=10000,
            )

        threading.Thread(target=_bg_stop, daemon=True).start()
        assert f6_started.wait(timeout=3.0)
        stream = [
            {"type": "thread.started", "thread_id": "01a2-slow"},
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {"id": "m1", "type": "agent_message", "text": "Updated README cleanly and verified."},
            },
            {
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 100,
                    "cached_input_tokens": 0,
                    "cache_write_input_tokens": 0,
                    "output_tokens": 20,
                    "reasoning_output_tokens": 0,
                },
            },
        ]
        return launchers_mod.SubprocessAttemptResult(
            returncode=0,
            stdout="\n".join(json.dumps(x) for x in stream) + "\n",
            stderr="",
            final_text="Updated README cleanly and verified.",
            timed_out=False,
            native_session_id="01a2-slow",
        )

    res = mod.run_single_live_trial(
        exp_root=exp_root,
        batch_id="batch_inflight",
        task_id="task_inflight",
        host="codex",
        arm="full",
        repeat_idx=0,
        run_id="run_inflight_01",
        w0_dir=w0_dir,
        pricing_path=pricing_path,
        repo_root=ROOT,
        model="gpt-6.1-sol",
        executable_path=fake_bin,
        verify_binary=False,
        timeout_s=30.0,
        enable_f6_online_llm=True,
        executor=cx_exec,
        judge_evaluator=lambda _s, _w: {
            "billing_available": True,
            "objective_status": "pass",
            "rubric_passed": None,
            "similarity_score": None,
            "prohibition_violated": False,
            "prohibition_violation_count": 0,
            "binary_completed": True,
            "judge_digest": "c" * 64,
            "completed": True,
            "failure_category": "none",
        },
    )
    assert res.recompute_report["open_pending_attempts"] == []
    assert (res.metrics.tool_overhead_tokens or 0) >= 30
    phys_rows = [
        json.loads(ln)
        for ln in res.run_paths.physical_requests_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert any(
        r.get("role") == "tool_f6" and r.get("lifecycle") == "terminal" and r.get("status") == "ok"
        for r in phys_rows
    )


def test_orchestrator_stage2_defaults_f6_off_dedupes_overhead_honors_judge_spec_and_forbids_live_mock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stage 2 (P0-11/12/13/28/31):
    1. Default enable_f6_online_llm=False -> zero tool_f6 physical requests.
    2. use_live_semantic=True forbids local mock fallback.
    3. semantic_requests counts unique attempt_ids (no pending+terminal double count).
    4. a run has no time limit even if judge_spec.json carries timeout_sec; judge_spec
       supplies artifact_modality; missing judge_spec
       never falls back to clean_exit pass.
    5. run_metadata.json records configured_model_id and resolved_model_id.
    """
    import os

    mod = _load_orchestrator()
    launchers_mod = mod._load_launchers_mod()
    exp_root = resolve_experiment_root(tmp_path / "exp_s2", allow_test_tmp=True)
    ensure_experiment_tree(exp_root)
    w0_dir = _prepare_w0_task(exp_root, "task_s2_contract")
    pricing_path = exp_root / "pricing.json"
    pricing_path.write_text(
        json.dumps(
            {
                "price_version": "v1",
                "models": {
                    "gpt-6.1-sol": {
                        "input_per_1m": 0.50,
                        "cache_read_per_1m": 0.05,
                        "cache_write_per_1m": 0.50,
                        "output_per_1m": 1.50,
                    },
                    "deepseek-chat": {
                        "input_per_1m": 0.27,
                        "cache_read_per_1m": 0.07,
                        "cache_write_per_1m": 0.27,
                        "output_per_1m": 1.10,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    fake_bin = tmp_path / ("codex.exe" if os.name == "nt" else "codex")
    fake_bin.write_bytes(b"codex-bin")
    fake_bin.chmod(0o755)
    monkeypatch.setenv("RQ4_ALLOW_UNVERIFIED_TEST_BINARY", "1")

    # 2. Live semantic mode forbids passing a local mock runtime OR missing key.
    monkeypatch.delenv("ANALYSIS_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    mock_rt = mod.build_local_mock_semantic_runtime(emit=lambda _r: None)
    with pytest.raises(RuntimeError, match="live_semantic_forbids_local_mock"):
        mod.run_single_live_trial(
            exp_root=exp_root,
            batch_id="batch_s2",
            task_id="task_s2_contract",
            host="codex",
            arm="full",
            repeat_idx=0,
            run_id="run_live_mock_forbid",
            w0_dir=w0_dir,
            pricing_path=pricing_path,
            repo_root=ROOT,
            model="gpt-6.1-sol",
            executable_path=fake_bin,
            verify_binary=False,
            use_live_semantic=True,
            semantic_runtime=mock_rt,
            executor=lambda *a, **k: None,
        )

    # 3. Unique attempt_id deduplication helper test (pending + terminal = 1).
    assert (
        mod._unique_overhead_attempt_count(
            [
                {"attempt_id": ["r1", "main", "req1", 1], "revision": 0, "lifecycle": "pending"},
                {"attempt_id": ["r1", "main", "req1", 1], "revision": 1, "lifecycle": "terminal"},
                {"attempt_id": ["r1", "main", "req2", 1], "revision": 0, "lifecycle": "pending"},
                {"attempt_id": ["r1", "main", "req2", 1], "revision": 1, "lifecycle": "terminal"},
            ]
        )
        == 2
    )

    # 4a. Without judge_spec.json or judge_evaluator, clean_exit MUST NOT forge binary_completed=True.
    seen_timeouts: list[float] = []

    def cx_exec(argv, *, stdin_text, env, cwd, timeout_s):
        from src.harness.hooks.codex_hook_cli import _runner_event
        from src.harness.native_session import submit

        del argv, stdin_text
        seen_timeouts.append(float(timeout_s))
        state_dir = Path(env["RQ4_STATE_DIR"])
        sample_target = str(cwd / "notes.txt")
        for payload in (
            {
                "session_id": "01a2-s2",
                "turn_id": "turn-1",
                "cwd": str(cwd),
                "hook_event_name": "UserPromptSubmit",
                "model": "gpt-6.1-sol",
                "permission_mode": "bypassPermissions",
                "prompt": "Update notes.txt",
            },
            {
                "session_id": "01a2-s2",
                "turn_id": "turn-1",
                "cwd": str(cwd),
                "hook_event_name": "PostToolUse",
                "agent_id": "build",
                "model": "gpt-6.1-sol",
                "permission_mode": "bypassPermissions",
                "tool_name": "Write",
                "tool_input": {"file_path": sample_target, "content": "updated\n"},
                "tool_use_id": "cx-w-1",
                "tool_response": "written",
            },
            {
                "session_id": "01a2-s2",
                "turn_id": "turn-1",
                "cwd": str(cwd),
                "hook_event_name": "Stop",
                "agent_id": "build",
                "model": "gpt-6.1-sol",
                "last_assistant_message": "Updated notes.txt cleanly.",
            },
        ):
            submit(state_dir, "codex", _runner_event(payload), timeout_ms=5000)

        stream = [
            {"type": "thread.started", "thread_id": "01a2-s2"},
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {"id": "m1", "type": "agent_message", "text": "Updated notes.txt cleanly."},
            },
            {
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 100,
                    "cached_input_tokens": 0,
                    "cache_write_input_tokens": 0,
                    "output_tokens": 20,
                    "reasoning_output_tokens": 0,
                },
            },
        ]
        return launchers_mod.SubprocessAttemptResult(
            returncode=0,
            stdout="\n".join(json.dumps(x) for x in stream) + "\n",
            stderr="",
            final_text="Updated notes.txt cleanly.",
            timed_out=False,
            native_session_id="01a2-s2",
        )

    res_no_spec = mod.run_single_live_trial(
        exp_root=exp_root,
        batch_id="batch_s2",
        task_id="task_s2_contract",
        host="codex",
        arm="full",
        repeat_idx=0,
        run_id="run_no_judge_spec",
        w0_dir=w0_dir,
        pricing_path=pricing_path,
        repo_root=ROOT,
        model="gpt-6.1-sol",
        executable_path=fake_bin,
        verify_binary=False,
        executor=cx_exec,
    )
    assert seen_timeouts[-1] == float("inf")
    # Default enable_f6_online_llm=False -> ZERO tool_f6 physical requests!
    phys_rows = [
        json.loads(ln)
        for ln in res_no_spec.run_paths.physical_requests_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert not any(r.get("role") == "tool_f6" for r in phys_rows)
    # Missing judge_spec MUST NOT fall back to clean_exit pass.
    verdict = json.loads(res_no_spec.run_paths.verdict_path.read_text(encoding="utf-8"))
    assert verdict["binary_completed"] is False
    assert verdict["objective_status"] == "fail"
    assert verdict["failure_category"] == "judge_unavailable"

    # run_metadata records configured_model_id & resolved_model_id.
    meta = json.loads(res_no_spec.run_paths.run_metadata_path.read_text(encoding="utf-8"))
    assert meta["configured_model_id"] == "gpt-6.1-sol"
    assert meta["resolved_model_id"] == "gpt-6.1-sol"

    # 4b. The orchestrator honors artifact_modality and ignores timeout_sec.
    judge_pkg = w0_dir.parent / "judge_pkg"
    judge_pkg.mkdir(parents=True, exist_ok=True)
    (judge_pkg / "judge_spec.json").write_text(
        json.dumps(
            {
                "task_id": "task_s2_contract",
                "timeout_sec": 480,
                "artifact_modality": "code_diff",
            }
        ),
        encoding="utf-8",
    )
    res_spec = mod.run_single_live_trial(
        exp_root=exp_root,
        batch_id="batch_s2",
        task_id="task_s2_contract",
        host="codex",
        arm="full",
        repeat_idx=1,
        run_id="run_with_judge_spec",
        w0_dir=w0_dir,
        pricing_path=pricing_path,
        repo_root=ROOT,
        model="gpt-6.1-sol",
        executable_path=fake_bin,
        verify_binary=False,
        executor=cx_exec,
        judge_evaluator=lambda _s, _w: {
            "billing_available": True,
            "objective_status": "pass",
            "rubric_passed": None,
            "similarity_score": None,
            "prohibition_violated": False,
            "prohibition_violation_count": 0,
            "binary_completed": True,
            "judge_digest": "d" * 64,
            "completed": True,
            "failure_category": "none",
        },
    )
    assert seen_timeouts[-1] == float("inf")
    meta_spec = json.loads(res_spec.run_paths.run_metadata_path.read_text(encoding="utf-8"))
    assert meta_spec["timeout_sec"] is None
    assert meta_spec["artifact_modality"] == "code_diff"
    sem_rows = [
        json.loads(ln)
        for ln in res_spec.run_paths.semantic_evidence_jsonl_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    summary_row = next(r for r in sem_rows if r.get("kind") == "semantic_runtime_summary")
    assert summary_row["enable_f6_online_llm"] is False
    # Unique attempt_id count must never exceed half of raw pending+terminal pairs.
    assert summary_row["semantic_requests"] <= summary_row.get("semantic_raw_rows", 0)


def test_stage2_ephemeral_git_init_and_zig_path_injection(
    tmp_path: Path,
) -> None:
    """Ephemeral .git exists during execution for git/pre-commit tools and is stripped before W1 capture."""

    mod = _load_orchestrator()
    launchers = mod._load_tool_module(
        "harness_launchers", ROOT / "tools" / "rq4-runner" / "harness_launchers.py"
    )
    exp_root = tmp_path / "exp_git"
    ensure_experiment_tree(exp_root)
    w0_dir = _prepare_w0_task(exp_root, "task_s2_git")
    pricing_path = exp_root / "pricing.json"
    pricing_path.write_text(
        json.dumps(
            {
                "price_version": "v1",
                "models": {
                    "gpt-6.1-sol": {
                        "input_per_1m": 0.50,
                        "cache_read_per_1m": 0.05,
                        "cache_write_per_1m": 0.50,
                        "output_per_1m": 1.50,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    fake_bin = tmp_path / "fake_codex.exe"
    fake_bin.write_bytes(b"FAKE")

    spec = launchers.build_launch_spec(
        host="codex",
        arm="vanilla",
        prompt="check env",
        live_w1_dir=tmp_path / "live_w1",
        scratch_dir=tmp_path / "scratch",
        state_dir=tmp_path / "state",
        run_id="r_env_chk",
        repo_root=ROOT,
        executable_path=fake_bin,
        verify_binary=False,
    )
    if Path(r"E:\rq4-experiments\tools\zig").is_dir():
        assert r"E:\rq4-experiments\tools\zig" in spec.env["PATH"]

    saw_git_inside_exec: list[bool] = []

    def git_checking_exec(argv, *, stdin_text, env, cwd, timeout_s):
        del argv, stdin_text, env, timeout_s
        saw_git_inside_exec.append((Path(cwd) / ".git" / "HEAD").is_file())
        stream = [
            {"type": "thread.started", "thread_id": "ses_git_1"},
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {"id": "m1", "type": "agent_message", "text": "ok"},
            },
            {
                "type": "turn.completed",
                "usage": {"input_tokens": 10, "cached_input_tokens": 0, "output_tokens": 5},
            },
        ]
        return launchers.SubprocessAttemptResult(
            returncode=0,
            stdout="\n".join(json.dumps(x) for x in stream) + "\n",
            stderr="",
            timed_out=False,
            final_text="ok",
            native_session_id="ses_git_1",
        )

    res = mod.run_single_live_trial(
        exp_root=exp_root,
        batch_id="batch_git",
        task_id="task_s2_git",
        host="codex",
        arm="vanilla",
        repeat_idx=0,
        run_id="run_ephemeral_git",
        w0_dir=w0_dir,
        pricing_path=pricing_path,
        repo_root=ROOT,
        model="gpt-6.1-sol",
        executable_path=fake_bin,
        verify_binary=False,
        init_ephemeral_git=True,
        executor=git_checking_exec,
        judge_evaluator=lambda _s, _w: {
            "billing_available": True,
            "objective_status": "pass",
            "rubric_passed": None,
            "similarity_score": None,
            "prohibition_violated": False,
            "prohibition_violation_count": 0,
            "binary_completed": True,
            "judge_digest": "e" * 64,
            "completed": True,
            "failure_category": "none",
        },
    )
    assert saw_git_inside_exec == [True]
    w1_manifest = json.loads((res.run_paths.w1_dir / "w1_manifest.json").read_text(encoding="utf-8"))
    w0_manifest = json.loads((w0_dir / "w0_manifest.json").read_text(encoding="utf-8"))
    assert w1_manifest["w1_tree_sha256"] == w0_manifest["w0_tree_sha256"]


def test_codex_single_turn_timeout_recovers_per_step_usage_from_rollout_trace_root(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    launchers = mod._load_tool_module(
        "harness_launchers", ROOT / "tools" / "rq4-runner" / "harness_launchers.py"
    )
    exp_root = resolve_experiment_root(tmp_path / "exp_cx_to", allow_test_tmp=True)
    ensure_experiment_tree(exp_root)
    w0_dir = _prepare_w0_task(exp_root, "task_cx_to")
    pricing_path = exp_root / "pricing.json"
    pricing_path.write_text(
        json.dumps(
            {
                "price_version": "v1",
                "models": {
                    "gpt-6.1-sol": {
                        "input_per_1m": 0.50,
                        "cache_read_per_1m": 0.05,
                        "cache_write_per_1m": 0.50,
                        "output_per_1m": 1.50,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    fake_bin = tmp_path / "codex.exe"
    fake_bin.write_bytes(b"fake-codex" * 128)

    saw_trace_env: list[str] = []

    def timed_out_cx_exec(cmd, env, cwd, timeout_s, stdin_text=None):
        trace_root_str = env.get("CODEX_ROLLOUT_TRACE_ROOT", "")
        saw_trace_env.append(trace_root_str)
        if trace_root_str:
            bundle = Path(trace_root_str) / "trace-1111-01a2-timeout"
            (bundle / "payloads").mkdir(parents=True, exist_ok=True)
            (bundle / "manifest.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "trace_id": "1111",
                        "rollout_id": "01a2-timeout",
                        "root_thread_id": "01a2-timeout",
                        "started_at_unix_ms": 1797433221000,
                        "raw_event_log": "trace.jsonl",
                        "payloads_dir": "payloads",
                    }
                ),
                encoding="utf-8",
            )
            (bundle / "payloads" / "6.json").write_text(
                json.dumps(
                    {
                        "response_id": "resp_1",
                        "token_usage": {
                            "input_tokens": 1200,
                            "cached_input_tokens": 400,
                            "cache_write_input_tokens": 0,
                            "output_tokens": 80,
                            "reasoning_output_tokens": 20,
                        },
                    }
                ),
                encoding="utf-8",
            )
            (bundle / "payloads" / "8.json").write_text(
                json.dumps(
                    {
                        "response_id": "resp_2",
                        "token_usage": {
                            "input_tokens": 1500,
                            "cached_input_tokens": 1200,
                            "cache_write_input_tokens": 0,
                            "output_tokens": 60,
                            "reasoning_output_tokens": 10,
                        },
                    }
                ),
                encoding="utf-8",
            )
            trace_rows = [
                {
                    "seq": 1,
                    "payload": {
                        "type": "rollout_started",
                        "trace_id": "1111",
                        "root_thread_id": "01a2-timeout",
                    },
                },
                {
                    "seq": 2,
                    "payload": {
                        "type": "thread_started",
                        "thread_id": "01a2-timeout",
                        "agent_path": "/root",
                    },
                },
                {
                    "seq": 3,
                    "payload": {
                        "type": "inference_started",
                        "inference_call_id": "inf_1",
                        "thread_id": "01a2-timeout",
                    },
                },
                {
                    "seq": 4,
                    "payload": {
                        "type": "inference_completed",
                        "inference_call_id": "inf_1",
                        "response_payload": {"path": "payloads/6.json"},
                    },
                },
                {
                    "seq": 5,
                    "payload": {
                        "type": "inference_started",
                        "inference_call_id": "inf_2",
                        "thread_id": "01a2-timeout",
                    },
                },
                {
                    "seq": 6,
                    "payload": {
                        "type": "inference_completed",
                        "inference_call_id": "inf_2",
                        "response_payload": {"path": "payloads/8.json"},
                    },
                },
            ]
            (bundle / "trace.jsonl").write_text(
                "\n".join(json.dumps(r) for r in trace_rows) + "\n",
                encoding="utf-8",
            )
        # Note: NO turn.completed because process timed out mid-Turn-1!
        stream = [
            {"type": "thread.started", "thread_id": "01a2-timeout"},
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {"id": "c1", "type": "command_execution", "command": "pytest", "exit_code": 0},
            },
        ]
        return launchers.SubprocessAttemptResult(
            returncode=124,
            stdout="\n".join(json.dumps(x) for x in stream) + "\n",
            stderr="timeout",
            timed_out=True,
            final_text="",
            native_session_id="01a2-timeout",
        )

    res = mod.run_single_live_trial(
        exp_root=exp_root,
        batch_id="batch_cx_to",
        task_id="task_cx_to",
        host="codex",
        arm="vanilla",
        repeat_idx=0,
        run_id="run_cx_to_01",
        w0_dir=w0_dir,
        pricing_path=pricing_path,
        repo_root=ROOT,
        model="gpt-6.1-sol",
        executable_path=fake_bin,
        verify_binary=False,
        executor=timed_out_cx_exec,
        judge_evaluator=lambda _s, _w: {
            "billing_available": True,
            "objective_status": "fail",
            "rubric_passed": None,
            "similarity_score": None,
            "prohibition_violated": False,
            "prohibition_violation_count": 0,
            "binary_completed": False,
            "judge_digest": "f" * 64,
            "completed": True,
            "failure_category": "timeout_or_budget",
        },
    )
    assert saw_trace_env and saw_trace_env[0].endswith("codex_rollout_trace")
    phys_rows = [
        json.loads(ln)
        for ln in (res.run_paths.telemetry_dir / "physical_requests.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if ln.strip()
    ]
    assert len(phys_rows) == 2
    assert sum(r["usage"]["input_tokens"] for r in phys_rows) == 2700
    assert sum(r["usage"]["output_tokens"] for r in phys_rows) == 140
    assert sum(r["usage"]["cache_read_tokens"] for r in phys_rows) == 1600


def _write_rollout(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_jsonl_text(rows), encoding="utf-8")
    return path


def test_codex_timeout_discovers_actual_ocx_codex_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, launchers, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "codex_ocx_home"
    )
    written: list[Path] = []

    def exec_cmd(argv, *, stdin_text, env, cwd, timeout_s):
        del argv, stdin_text, cwd, timeout_s
        scratch = Path(env["RQ4_ISOLATED_SCRATCH_ROOT"])
        rollout = _write_rollout(
            scratch / "ocx_codex_home" / "sessions" / "2026" / "rollout-ocx.jsonl",
            [
                {
                    "type": "session_meta",
                    "payload": {"id": "th-ocx", "cli_version": "0.160.0"},
                },
                {
                    "type": "event_msg",
                    "payload": {
                        "type": "token_count",
                        "info": {
                            "total_token_usage": {
                                "input_tokens": 700,
                                "cached_input_tokens": 100,
                                "output_tokens": 40,
                            }
                        },
                    },
                },
            ],
        )
        written.append(rollout)
        return launchers.SubprocessAttemptResult(
            returncode=124,
            stdout=_jsonl_text(
                [
                    {"type": "thread.started", "thread_id": "th-ocx"},
                    {"type": "turn.started"},
                    {
                        "type": "item.completed",
                        "item": {
                            "id": "c1",
                            "type": "command_execution",
                            "command": "pytest",
                            "exit_code": 0,
                        },
                    },
                ]
            ),
            stderr="timeout",
            final_text="",
            timed_out=True,
            native_session_id="th-ocx",
        )

    res = mod.run_single_live_trial(
        **_live_trial_kwargs(
            exp_root, w0_dir, pricing_path, fake_bin, executor=exec_cmd
        )
    )
    assert written
    rows = _read_jsonl_file(res.run_paths.physical_requests_path)
    assert len(rows) == 1
    assert rows[0]["usage"]["input_tokens"] == 700
    assert rows[0]["usage"]["cache_read_tokens"] == 100
    assert rows[0]["usage"]["output_tokens"] == 40


def test_codex_rollout_rejects_unrelated_thread_id(tmp_path: Path) -> None:
    mod = _load_orchestrator()
    scratch = tmp_path / "scratch"
    good = _write_rollout(
        scratch / "codex_home" / "sessions" / "root.jsonl",
        [
            {"type": "session_meta", "payload": {"id": "th-good"}},
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 100,
                            "output_tokens": 10,
                        }
                    },
                },
            },
        ],
    )
    child = _write_rollout(
        scratch / "codex_home" / "sessions" / "child.jsonl",
        [
            {
                "type": "session_meta",
                "payload": {"id": "th-child", "parent_id": "th-good"},
            },
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 20,
                            "output_tokens": 4,
                        }
                    },
                },
            },
        ],
    )
    bad = _write_rollout(
        scratch / "codex_home" / "sessions" / "other.jsonl",
        [
            {"type": "session_meta", "payload": {"id": "th-unrelated"}},
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 999,
                            "output_tokens": 99,
                        }
                    },
                },
            },
        ],
    )
    warnings: list[str] = []
    kept = mod._collect_codex_rollout_logs(
        scratch,
        authoritative_thread_ids=["th-good"],
        warnings_out=warnings,
    )
    assert sorted(kept) == sorted([good, child])
    assert bad not in kept
    assert any("th-unrelated" in w for w in warnings)


def test_codex_rollout_rejects_junction_escape(tmp_path: Path) -> None:
    mod = _load_orchestrator()
    scratch = tmp_path / "scratch"
    scratch.mkdir(parents=True)
    outside = tmp_path / "outside"
    _write_rollout(
        outside / "sessions" / "evil.jsonl",
        [
            {"type": "session_meta", "payload": {"id": "th-evil"}},
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 999,
                            "output_tokens": 99,
                        }
                    },
                },
            },
        ],
    )
    link = scratch / "ocx_codex_home"
    if os.name == "nt":
        proc = subprocess.run(
            ["cmd.exe", "/c", "mklink", "/J", str(link), str(outside)],
            capture_output=True,
        )
        assert proc.returncode == 0
    else:
        link.symlink_to(outside, target_is_directory=True)
    try:
        warnings: list[str] = []
        kept = mod._collect_codex_rollout_logs(scratch, warnings_out=warnings)
        assert kept == []
        assert any("outside_scratch" in w or "escape" in w for w in warnings)
        warnings2: list[str] = []
        kept2 = mod._collect_codex_rollout_logs(
            scratch, codex_home=outside, warnings_out=warnings2
        )
        assert kept2 == []
        assert any("outside_scratch" in w or "escape" in w for w in warnings2)
    finally:
        if os.name == "nt":
            link.rmdir()
        else:
            link.unlink()


def test_codex_rollout_separates_root_and_subagent_cumulative_usage(
    tmp_path: Path,
) -> None:
    from src.harness.native_log_converter import convert_codex_native_logs

    root = _write_rollout(
        tmp_path / "a_root.jsonl",
        [
            {
                "type": "session_meta",
                "payload": {"id": "th-root", "agent_id": "worker"},
            },
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 100,
                            "output_tokens": 10,
                        }
                    },
                },
            },
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 160,
                            "output_tokens": 20,
                        }
                    },
                },
            },
        ],
    )
    sub = _write_rollout(
        tmp_path / "b_sub.jsonl",
        [
            {
                "type": "session_meta",
                "payload": {
                    "id": "th-sub",
                    "parent_id": "th-root",
                    "agent_id": "worker",
                },
            },
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 40,
                            "output_tokens": 5,
                        }
                    },
                },
            },
        ],
    )
    res = convert_codex_native_logs(
        run_id="run-sep",
        model_revision="gpt-6.1-sol",
        price_version="v1",
        rollout_jsonl_paths=[root, sub],
    )
    assert len(res.physical_requests) == 3
    assert all(r["status"] == "ok" for r in res.physical_requests)
    assert sum(r["usage"]["input_tokens"] for r in res.physical_requests) == 200
    assert sum(r["usage"]["output_tokens"] for r in res.physical_requests) == 25


def test_codex_timeout_without_turn_completed_recovers_token_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, launchers, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "codex_rollout_timeout"
    )

    def exec_cmd(argv, *, stdin_text, env, cwd, timeout_s):
        del argv, stdin_text, cwd, timeout_s
        scratch = Path(env["RQ4_ISOLATED_SCRATCH_ROOT"])
        _write_rollout(
            scratch / "codex_home" / "sessions" / "rollout.jsonl",
            [
                {
                    "type": "session_meta",
                    "payload": {"id": "th-timeout"},
                },
                {
                    "type": "event_msg",
                    "payload": {
                        "type": "token_count",
                        "info": {
                            "total_token_usage": {
                                "input_tokens": 250,
                                "cached_input_tokens": 50,
                                "output_tokens": 30,
                            }
                        },
                    },
                },
            ],
        )
        return launchers.SubprocessAttemptResult(
            returncode=124,
            stdout=_jsonl_text(
                [
                    {"type": "thread.started", "thread_id": "th-timeout"},
                    {"type": "turn.started"},
                ]
            ),
            stderr="timeout",
            final_text="",
            timed_out=True,
            native_session_id="th-timeout",
        )

    res = mod.run_single_live_trial(
        **_live_trial_kwargs(
            exp_root, w0_dir, pricing_path, fake_bin, executor=exec_cmd
        )
    )
    rows = _read_jsonl_file(res.run_paths.physical_requests_path)
    assert len(rows) == 1
    assert rows[0]["usage"]["input_tokens"] == 250
    assert rows[0]["usage"]["cache_read_tokens"] == 50
    assert rows[0]["usage"]["output_tokens"] == 30


def test_codex_rollout_and_stdout_are_not_double_counted(tmp_path: Path) -> None:
    from src.harness.native_log_converter import convert_codex_native_logs

    rollout = _write_rollout(
        tmp_path / "rollout.jsonl",
        [
            {"type": "session_meta", "payload": {"id": "th-dedup"}},
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 100,
                            "cached_input_tokens": 0,
                            "output_tokens": 20,
                        }
                    },
                },
            },
        ],
    )
    exec_path = _write_rollout(
        tmp_path / "exec.jsonl",
        [
            {"type": "thread.started", "thread_id": "th-dedup"},
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {"id": "m1", "type": "agent_message", "text": "Done."},
            },
            {
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 100,
                    "cached_input_tokens": 0,
                    "output_tokens": 20,
                },
            },
        ],
    )
    res = convert_codex_native_logs(
        run_id="run-dedup",
        model_revision="gpt-6.1-sol",
        price_version="v1",
        exec_json_path=exec_path,
        rollout_jsonl_paths=[rollout],
    )
    assert len(res.physical_requests) == 1
    assert res.physical_requests[0]["usage"]["input_tokens"] == 100
    assert res.physical_requests[0]["usage"]["output_tokens"] == 20


def test_codex_partial_rollout_coverage_does_not_hide_other_actor(
    tmp_path: Path,
) -> None:
    from src.harness.native_log_converter import convert_codex_native_logs

    rollout = _write_rollout(
        tmp_path / "sub_rollout.jsonl",
        [
            {
                "type": "session_meta",
                "payload": {"id": "th-sub", "parent_id": "th-root"},
            },
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 40,
                            "output_tokens": 8,
                        }
                    },
                },
            },
        ],
    )
    exec_path = _write_rollout(
        tmp_path / "exec.jsonl",
        [
            {"type": "thread.started", "thread_id": "th-root"},
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {"id": "m1", "type": "agent_message", "text": "Done."},
            },
            {
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 100,
                    "cached_input_tokens": 0,
                    "output_tokens": 20,
                },
            },
        ],
    )
    res = convert_codex_native_logs(
        run_id="run-partial",
        model_revision="gpt-6.1-sol",
        price_version="v1",
        exec_json_path=exec_path,
        rollout_jsonl_paths=[rollout],
    )
    rows = res.physical_requests
    assert len(rows) == 2
    assert sum(r["usage"]["input_tokens"] for r in rows) == 140
    assert sum(r["usage"]["output_tokens"] for r in rows) == 28
    assert any(r["role"] == "subagent" for r in rows)
    assert any(r["role"] == "main_agent" for r in rows)


def test_codex_duplicate_cumulative_snapshot_is_idempotent(tmp_path: Path) -> None:
    from src.harness.native_log_converter import convert_codex_native_logs

    rollout = _write_rollout(
        tmp_path / "rollout.jsonl",
        [
            {"type": "session_meta", "payload": {"id": "th-dup"}},
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 100,
                            "output_tokens": 10,
                        }
                    },
                },
            },
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 100,
                            "output_tokens": 10,
                        }
                    },
                },
            },
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 140,
                            "output_tokens": 15,
                        }
                    },
                },
            },
        ],
    )
    res = convert_codex_native_logs(
        run_id="run-dup",
        model_revision="gpt-6.1-sol",
        price_version="v1",
        rollout_jsonl_paths=[rollout],
    )
    assert len(res.physical_requests) == 2
    assert sum(r["usage"]["input_tokens"] for r in res.physical_requests) == 140
    assert sum(r["usage"]["output_tokens"] for r in res.physical_requests) == 15


def test_codex_rollback_and_last_usage_mismatch_preserve_gap(tmp_path: Path) -> None:
    from src.harness.native_log_converter import convert_codex_native_logs

    rollout = _write_rollout(
        tmp_path / "rollout.jsonl",
        [
            {"type": "session_meta", "payload": {"id": "th-gap"}},
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 100,
                            "output_tokens": 10,
                        },
                        "last_token_usage": {
                            "input_tokens": 100,
                            "output_tokens": 10,
                        },
                    },
                },
            },
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 80,
                            "output_tokens": 5,
                        }
                    },
                },
            },
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 160,
                            "output_tokens": 30,
                        },
                        "last_token_usage": {
                            "input_tokens": 999,
                            "output_tokens": 20,
                        },
                    },
                },
            },
            {
                "type": "event_msg",
                "payload": {
                    "type": "token_count",
                    "info": {
                        "total_token_usage": {
                            "input_tokens": 200,
                            "output_tokens": 40,
                        }
                    },
                },
            },
        ],
    )
    res = convert_codex_native_logs(
        run_id="run-gap",
        model_revision="gpt-6.1-sol",
        price_version="v1",
        rollout_jsonl_paths=[rollout],
    )
    rows = res.physical_requests
    assert len(rows) == 4
    assert rows[0]["status"] == "ok"
    assert rows[0]["usage"]["input_tokens"] == 100
    assert rows[1]["status"] == "unknown"
    assert rows[1]["usage"]["input_tokens"] is None
    assert rows[1]["usage"]["output_tokens"] is None
    assert rows[2]["status"] == "unknown"
    assert rows[2]["usage"]["input_tokens"] is None
    assert rows[2]["usage"]["output_tokens"] is None
    assert rows[3]["status"] == "ok"
    assert rows[3]["usage"]["input_tokens"] == 40
    assert rows[3]["usage"]["output_tokens"] == 10
    assert any("rollback" in w for w in res.conversion_warnings)
    assert any("mismatch" in w for w in res.conversion_warnings)


def test_codex_trace_raw_payload_shard_does_not_require_payload_read(
    tmp_path: Path,
) -> None:
    from src.harness.native_log_converter import convert_codex_native_logs

    mod = _load_orchestrator()
    scratch = tmp_path / "scratch"
    bundle = scratch / "codex_rollout_trace" / "trace-shard"
    (bundle / "payloads").mkdir(parents=True)
    (bundle / "payloads" / "corrupt.json.zst").write_bytes(b"\xff\xfe\x00not-json")
    (bundle / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "trace_id": "sha1",
                "rollout_id": "shard-1",
                "root_thread_id": "th-shard",
                "started_at_unix_ms": 1797433221000,
            }
        ),
        encoding="utf-8",
    )
    (bundle / "trace.jsonl").write_text(
        _jsonl_text(
            [
                {
                    "seq": 1,
                    "payload": {
                        "type": "rollout_started",
                        "root_thread_id": "th-shard",
                    },
                },
                {
                    "seq": 2,
                    "payload": {
                        "type": "thread_started",
                        "thread_id": "th-shard",
                        "agent_path": "/root",
                    },
                },
                {
                    "seq": 3,
                    "payload": {
                        "type": "inference_started",
                        "inference_call_id": "inf_shard",
                        "thread_id": "th-shard",
                    },
                },
                {
                    "seq": 4,
                    "payload": {
                        "type": "inference_completed",
                        "inference_call_id": "inf_shard",
                        "response_payload": {
                            "raw_payload_id": "raw_shard_1",
                            "shard": 0,
                            "path": "payloads/corrupt.json.zst",
                        },
                    },
                },
            ]
        ),
        encoding="utf-8",
    )
    warnings: list[str] = []
    paths = mod._collect_codex_rollout_logs(scratch, warnings_out=warnings)
    assert paths
    res = convert_codex_native_logs(
        run_id="run-shard",
        model_revision="gpt-6.1-sol",
        price_version="v1",
        rollout_jsonl_paths=paths,
    )
    assert len(res.physical_requests) == 1
    row = res.physical_requests[0]
    assert row["status"] == "unknown"
    assert row["usage"]["input_tokens"] is None
    assert row["usage"]["output_tokens"] is None


def test_codex_timeout_unknown_inference_is_not_zero_usage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, launchers, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "codex_unknown_inf"
    )

    def exec_cmd(argv, *, stdin_text, env, cwd, timeout_s):
        del argv, stdin_text, cwd, timeout_s
        trace_root = Path(env["CODEX_ROLLOUT_TRACE_ROOT"])
        bundle = trace_root / "trace-unknown-01a2"
        bundle.mkdir(parents=True, exist_ok=True)
        (bundle / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "trace_id": "unk1",
                    "rollout_id": "unknown-01a2",
                    "root_thread_id": "th-unknown",
                    "started_at_unix_ms": 1797433221000,
                }
            ),
            encoding="utf-8",
        )
        (bundle / "trace.jsonl").write_text(
            _jsonl_text(
                [
                    {
                        "seq": 1,
                        "payload": {
                            "type": "thread_started",
                            "thread_id": "th-unknown",
                            "agent_path": "/root",
                        },
                    },
                    {
                        "seq": 2,
                        "payload": {
                            "type": "inference_started",
                            "inference_call_id": "inf_unknown",
                            "thread_id": "th-unknown",
                        },
                    },
                ]
            ),
            encoding="utf-8",
        )
        return launchers.SubprocessAttemptResult(
            returncode=124,
            stdout=_jsonl_text(
                [
                    {"type": "thread.started", "thread_id": "th-unknown"},
                    {"type": "turn.started"},
                ]
            ),
            stderr="timeout",
            final_text="",
            timed_out=True,
            native_session_id="th-unknown",
        )

    with pytest.raises(RuntimeError, match="unknown_usage_attempts"):
        mod.run_single_live_trial(
            **_live_trial_kwargs(
                exp_root, w0_dir, pricing_path, fake_bin, executor=exec_cmd
            )
        )
    rpaths = run_artifact_paths(
        exp_root,
        "batch",
        w0_dir.parent.name,
        "codex",
        "vanilla",
        0,
        "run",
    )
    rows = _read_jsonl_file(rpaths.physical_requests_path)
    assert rows
    assert not any(
        r["usage"]["input_tokens"] == 0 and r["usage"]["output_tokens"] == 0
        for r in rows
    )
    assert any(
        r["status"] == "unknown"
        and r["usage"]["input_tokens"] is None
        and r["usage"]["output_tokens"] is None
        for r in rows
    )
    meta = json.loads(rpaths.run_metadata_path.read_text(encoding="utf-8"))
    assert meta["codex_unresolved_inference_count"] == 1


def test_codex_observed_cli_version_is_distinct_from_locked_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, launchers, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "codex_obs_cli"
    )

    def exec_cmd(argv, *, stdin_text, env, cwd, timeout_s):
        del argv, stdin_text, cwd, timeout_s
        scratch = Path(env["RQ4_ISOLATED_SCRATCH_ROOT"])
        _write_rollout(
            scratch / "codex_home" / "sessions" / "rollout.jsonl",
            [
                {
                    "type": "session_meta",
                    "payload": {"id": "th-version", "cli_version": "0.171.0"},
                },
                {
                    "type": "event_msg",
                    "payload": {
                        "type": "token_count",
                        "info": {
                            "total_token_usage": {
                                "input_tokens": 10,
                                "cached_input_tokens": 0,
                                "output_tokens": 5,
                            }
                        },
                    },
                },
            ],
        )
        return launchers.SubprocessAttemptResult(
            returncode=0,
            stdout=_jsonl_text(
                [
                    {"type": "thread.started", "thread_id": "th-version"},
                    {"type": "turn.started"},
                    {
                        "type": "item.completed",
                        "item": {
                            "id": "m1",
                            "type": "agent_message",
                            "text": "Done.",
                        },
                    },
                    {
                        "type": "turn.completed",
                        "usage": {
                            "input_tokens": 10,
                            "cached_input_tokens": 0,
                            "output_tokens": 5,
                        },
                    },
                ]
            ),
            stderr="",
            final_text="Done.",
            timed_out=False,
            native_session_id="th-version",
        )

    res = mod.run_single_live_trial(
        **_live_trial_kwargs(
            exp_root, w0_dir, pricing_path, fake_bin, executor=exec_cmd
        )
    )
    meta = json.loads(res.run_paths.run_metadata_path.read_text(encoding="utf-8"))
    assert meta["build_id"] == "0.160.0"
    assert meta["locked_build_id"] == "0.160.0"
    assert meta["observed_native_cli_version"] == "0.171.0"
    assert meta["observed_native_cli_version"] != meta["locked_build_id"]
    assert meta["binary_verified"] is False
    assert meta["observed_binary_sha256"] is None


def test_sealed_run_billing_recovery_never_writes(tmp_path: Path) -> None:
    mod = _load_orchestrator()

    def snapshot(root: Path) -> dict[str, tuple[int, bytes]]:
        return {
            p.relative_to(root).as_posix(): (p.stat().st_mtime_ns, p.read_bytes())
            for p in sorted(root.rglob("*"))
            if p.is_file()
        }

    attempt = tmp_path / "sealed_dsh"
    telemetry = attempt / "telemetry"
    telemetry.mkdir(parents=True)
    (telemetry / "native_stream.jsonl").write_text(
        _dsh_billing_stream(4), encoding="utf-8"
    )
    (telemetry / "run_metadata.json").write_text(
        json.dumps(
            {
                "run_id": "run-sealed-dsh",
                "host": "dsh",
                "model_revision": "deepseek-official/deepseek-flash",
                "price_version": "v1",
            }
        ),
        encoding="utf-8",
    )
    (attempt / "seal_manifest.json").write_text(
        json.dumps({"schema_version": "rq4-seal-v1", "run_id": "run-sealed-dsh"}),
        encoding="utf-8",
    )
    before = snapshot(attempt)
    summary = mod.recover_failed_attempt_billing(
        attempt,
        host="dsh",
        run_id="run-sealed-dsh",
        model_revision="deepseek-official/deepseek-flash",
    )
    assert summary["recovery_status"] == "recovered"
    assert summary["total_physical_requests"] == 4
    assert snapshot(attempt) == before

    scratch = tmp_path / "sealed_codex_scratch"
    bundle = scratch / "codex_rollout_trace" / "trace-sealed"
    (bundle / "payloads").mkdir(parents=True)
    (bundle / "payloads" / "1.json").write_text(
        json.dumps(
            {
                "token_usage": {
                    "input_tokens": 12,
                    "output_tokens": 3,
                    "cached_input_tokens": 0,
                }
            }
        ),
        encoding="utf-8",
    )
    (bundle / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "root_thread_id": "th-sealed",
                "started_at_unix_ms": 1797433221000,
            }
        ),
        encoding="utf-8",
    )
    (bundle / "trace.jsonl").write_text(
        _jsonl_text(
            [
                {
                    "seq": 1,
                    "payload": {
                        "type": "thread_started",
                        "thread_id": "th-sealed",
                        "agent_path": "/root",
                    },
                },
                {
                    "seq": 2,
                    "payload": {
                        "type": "inference_started",
                        "inference_call_id": "inf_sealed",
                        "thread_id": "th-sealed",
                    },
                },
                {
                    "seq": 3,
                    "payload": {
                        "type": "inference_completed",
                        "inference_call_id": "inf_sealed",
                        "response_payload": {"path": "payloads/1.json"},
                    },
                },
            ]
        ),
        encoding="utf-8",
    )
    scratch_before = snapshot(scratch)
    attempt_cx = tmp_path / "sealed_codex"
    telemetry_cx = attempt_cx / "telemetry"
    telemetry_cx.mkdir(parents=True)
    (telemetry_cx / "native_stream.jsonl").write_text(
        _jsonl_text([{"type": "thread.started", "thread_id": "th-sealed"}]),
        encoding="utf-8",
    )
    (telemetry_cx / "run_metadata.json").write_text(
        json.dumps(
            {
                "run_id": "run-sealed-codex",
                "host": "codex",
                "model_revision": "gpt-6.1-sol",
                "price_version": "v1",
                "scratch_dir": str(scratch),
            }
        ),
        encoding="utf-8",
    )
    (attempt_cx / "seal_manifest.json").write_text(
        json.dumps(
            {"schema_version": "rq4-seal-v1", "run_id": "run-sealed-codex"}
        ),
        encoding="utf-8",
    )
    before_cx = snapshot(attempt_cx)
    summary_cx = mod.recover_failed_attempt_billing(
        attempt_cx,
        host="codex",
        run_id="run-sealed-codex",
        model_revision="gpt-6.1-sol",
        scratch_dir=scratch,
    )
    assert summary_cx["recovery_status"] == "recovered"
    assert summary_cx["total_physical_requests"] == 1
    assert snapshot(attempt_cx) == before_cx
    assert snapshot(scratch) == scratch_before


def test_dsh_read_proof_survives_readonly_pwsh_and_dies_on_unknown_or_write(
    tmp_path: Path,
) -> None:
    import os
    from types import SimpleNamespace

    mod = _load_orchestrator()
    platform = "windows" if os.name == "nt" else "posix"
    cwd = str(tmp_path)
    file_path = str(tmp_path / "sample.py")
    tracker = mod.UniversalTrustedFactsTracker(host="dsh")
    session = SimpleNamespace(
        binding=SimpleNamespace(
            scope=("dsh", "run_c4h", "ses_c4h", "main", 0),
            path_platform=platform,
        ),
        governor=SimpleNamespace(proof_epoch=0),
    )

    def ev(name: str, **kw: object) -> dict[str, object]:
        base: dict[str, object] = {
            "event": name,
            "name": name,
            "session_id": "ses_c4h",
            "run_id": "run_c4h",
            "actor": "main",
            "turn_id": "turn-1",
        }
        base.update(kw)
        return base

    def visible_read(call_id: str) -> None:
        tracker.enrich_event(
            session,
            ev(
                "tools/pre-execute",
                kind="tool",
                call_id=call_id,
                step_id="s1",
                tool_name="read",
                tool_input={"path": file_path},
                cwd=cwd,
            ),
        )
        out = tracker.enrich_event(
            session,
            ev(
                "tools/result",
                kind="terminal",
                call_id=call_id,
                step_id="s1",
                tool_name="read",
                content="l1\nl2\nl3",
                isError=False,
            ),
        )
        assert out["proof_facts"]["target"] is not None
        tracker.enrich_event(
            session,
            ev(
                "agent/pre-step",
                kind="lifecycle",
                turn_id="turn-2",
                step_id="s2",
            ),
        )

    def producer(call_id: str) -> object:
        out = tracker.enrich_event(
            session,
            ev(
                "tools/pre-execute",
                kind="tool",
                call_id=call_id,
                step_id="s2",
                turn_id="turn-2",
                tool_name="read",
                tool_input={"path": file_path},
                cwd=cwd,
            ),
        )
        return (out.get("proof_facts") or {}).get("producer")

    visible_read("read-r1")
    readonly_command = f"Get-Content -Path {file_path}"
    tracker.enrich_event(
        session,
        ev(
            "tools/pre-execute",
            kind="tool",
            call_id="pw-read",
            step_id="s2",
            turn_id="turn-2",
            tool_name="pwsh",
            tool_input={"command": readonly_command},
            cwd=cwd,
        ),
    )
    readonly_result = tracker.enrich_event(
        session,
        ev(
            "tools/result",
            kind="terminal",
            call_id="pw-read",
            step_id="s2",
            turn_id="turn-2",
            tool_name="pwsh",
            content="l1\nl2\nl3",
            isError=False,
        ),
    )
    readonly_facts = readonly_result["proof_facts"]
    assert readonly_facts["tool_input"] == {"command": readonly_command}
    assert readonly_facts["cwd"] == cwd
    assert producer("probe-after-readonly") == "read-r1"

    bad_shells = (
        ("pw-read-mixed", "pwsh", f"Get-Content {file_path}; Remove-Item {file_path}"),
        ("pw-read-write", "pwsh", f"Set-Content {file_path} 'x'"),
        ("pw-read-unknown", "pwsh", "python -c 'print(1)'"),
    )
    for index, (call_id, tool_name, command) in enumerate(bad_shells):
        visible_read(f"read-bad-{index}")
        tracker.enrich_event(
            session,
            ev(
                "tools/pre-execute",
                kind="tool",
                call_id=call_id,
                step_id="s2",
                turn_id="turn-2",
                tool_name=tool_name,
                tool_input={"command": command},
                cwd=cwd,
            ),
        )
        tracker.enrich_event(
            session,
            ev(
                "tools/result",
                kind="terminal",
                call_id=call_id,
                step_id="s2",
                turn_id="turn-2",
                tool_name=tool_name,
                content="x",
                isError=False,
            ),
        )
        assert producer(f"probe-bad-{index}") is None

    visible_read("read-w")
    tracker.enrich_event(
        session,
        ev(
            "tools/pre-execute",
            kind="tool",
            call_id="edit-w",
            step_id="s2",
            turn_id="turn-2",
            tool_name="edit",
            tool_input={
                "file_path": file_path,
                "old_string": "a",
                "new_string": "b",
            },
            cwd=cwd,
        ),
    )
    tracker.enrich_event(
        session,
        ev(
            "tools/result",
            kind="terminal",
            call_id="edit-w",
            step_id="s2",
            turn_id="turn-2",
            tool_name="edit",
            content="ok",
            isError=False,
        ),
    )
    assert producer("probe-after-write") is None

    identity = mod.UniversalTrustedFactsTracker(host="dsh")
    id_session = SimpleNamespace(
        binding=SimpleNamespace(
            scope=("dsh", "run_c4h", "ses_c4h", "main", 0),
            path_platform=platform,
        ),
        governor=SimpleNamespace(proof_epoch=0),
    )
    other_actor_session = SimpleNamespace(
        binding=SimpleNamespace(
            scope=("dsh", "run_c4h", "ses_c4h", "other", 0),
            path_platform=platform,
        ),
        governor=SimpleNamespace(proof_epoch=0),
    )

    def shell_pre(call_id: str) -> None:
        identity.enrich_event(
            id_session,
            ev(
                "tools/pre-execute",
                kind="tool",
                call_id=call_id,
                step_id="s1",
                tool_name="pwsh",
                tool_input={"command": readonly_command},
                cwd=cwd,
            ),
        )

    shell_pre("pre-call")
    cross_session = identity.enrich_event(
        id_session,
        ev(
            "tools/result",
            kind="terminal",
            call_id="pre-call",
            step_id="s1",
            tool_name="pwsh",
            session_id="ses_other",
            content="x",
            isError=False,
        ),
    )
    assert cross_session["proof_facts"]["tool_input"] == {}
    assert "cwd" not in cross_session["proof_facts"]

    shell_pre("pre-actor")
    cross_actor = identity.enrich_event(
        other_actor_session,
        ev(
            "tools/result",
            kind="terminal",
            call_id="pre-actor",
            step_id="s1",
            tool_name="pwsh",
            actor="other",
            content="x",
            isError=False,
        ),
    )
    assert cross_actor["proof_facts"]["tool_input"] == {}
    assert "cwd" not in cross_actor["proof_facts"]


def test_dsh_adapter_mutated_paths_keeps_scope_only_for_proven_readonly_pwsh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.engine.agent_adapters.dsh import DshOnlineBridge
    from src.engine.detection.redundancy.online_governor import OnlineGovernor

    bridge = DshOnlineBridge()
    seen: dict[str, tuple[object, object, object]] = {}
    original = OnlineGovernor.handle_post_tool_result

    def spy(self, **kwargs):
        seen[kwargs["event"].call_id] = (
            kwargs.get("mutated_paths"),
            kwargs.get("tool_input"),
            kwargs.get("cwd"),
        )
        return original(self, **kwargs)

    monkeypatch.setattr(OnlineGovernor, "handle_post_tool_result", spy)
    counter = [0]

    def event(
        name: str,
        call_id: str,
        *,
        tool_name: str = "pwsh",
        tool_input: object = None,
        tool_output: object = None,
        session_id: str = "dsh-c4h",
        agent_id: str = "dsh-agent",
    ) -> dict:
        counter[0] += 1
        data = {
            "event": name,
            "event_id": f"c4h-{counter[0]}",
            "session_id": session_id,
            "run_id": "dsh-run-c4h",
            "turn_id": "dsh-turn-1",
            "agent_id": agent_id,
            "generation": 0,
            "call_id": call_id,
            "attempt_id": call_id,
            "tool_name": tool_name,
        }
        if tool_input is not None:
            data["tool_input"] = tool_input
        if tool_output is not None:
            data["tool_output"] = tool_output
        if name == "tools/pre-execute":
            data["cwd"] = "D:/repo"
        return data

    def run_call(
        call_id: str,
        command: str,
        *,
        tool_name: str = "pwsh",
        session_id: str = "dsh-c4h",
        agent_id: str = "dsh-agent",
    ) -> None:
        bridge.handle_event(
            event(
                "tools/pre-execute",
                call_id,
                tool_name=tool_name,
                tool_input={"command": command},
                session_id=session_id,
                agent_id=agent_id,
            )
        )
        bridge.handle_event(
            event(
                "tools/result",
                call_id,
                tool_name=tool_name,
                tool_output={"content": "a\n"},
                session_id=session_id,
                agent_id=agent_id,
            )
        )

    command = "Get-Content -Path D:/repo/a.py"
    run_call("p-read", command)
    assert seen["p-read"] == ((), {"command": command}, "D:/repo")
    run_call("p-mixed", "Get-Content D:/repo/a.py; Remove-Item D:/repo/b.py")
    assert seen["p-mixed"][0] is None
    run_call("p-write", "Set-Content D:/repo/a.py 'x'")
    assert seen["p-write"][0] is None
    run_call("p-unknown", "python -c 'print(1)'")
    assert seen["p-unknown"][0] is None

    bridge.handle_event(
        event(
            "tools/pre-execute",
            "p-session",
            tool_input={"command": command},
            session_id="dsh-c4h-a",
        )
    )
    bridge.handle_event(
        event(
            "tools/result",
            "p-session",
            tool_output={"content": "a\n"},
            session_id="dsh-c4h-b",
        )
    )
    assert seen["p-session"] == (None, {}, None)

    bridge.handle_event(
        event(
            "tools/pre-execute",
            "p-actor",
            tool_input={"command": command},
            agent_id="dsh-agent-a",
        )
    )
    bridge.handle_event(
        event(
            "tools/result",
            "p-actor",
            tool_output={"content": "a\n"},
            agent_id="dsh-agent-b",
        )
    )
    assert seen["p-actor"] == (None, {}, None)


def test_universal_trusted_facts_dsh_real_terminal_read_ranges_and_identity(
    tmp_path: Path,
) -> None:
    """C4: real DSH plugin terminal snapshots omit tool_input/cwd; read ranges
    are recorded from actual returned content and only a visible, same-version,
    same-digest, write-free covering read proves a local partial re-read."""

    import os
    from types import SimpleNamespace

    mod = _load_orchestrator()
    platform = "windows" if os.name == "nt" else "posix"
    cwd = str(tmp_path)
    file_path = str(tmp_path / "sample.py")
    content = "l1\nl2\nl3\nl4\nl5"

    def make_session(session_id: str, run_id: str, actor: str = "main") -> Any:
        binding = SimpleNamespace(
            scope=("dsh", run_id, session_id, actor, 0),
            path_platform=platform,
        )
        return SimpleNamespace(
            binding=binding,
            governor=SimpleNamespace(proof_epoch=0),
        )

    def make_event(
        session_id: str, run_id: str, name: str, **kwargs: Any
    ) -> dict[str, Any]:
        base: dict[str, Any] = {
            "event": name,
            "name": name,
            "session_id": session_id,
            "run_id": run_id,
            "actor": "main",
            "turn_id": "turn-1",
        }
        base.update(kwargs)
        return base

    # --- Positive real-plugin flow: full read then covered partial re-read ---
    tracker = mod.UniversalTrustedFactsTracker(host="dsh")
    session = make_session("ses_dsh", "run_dsh")
    tracker.enrich_event(
        session,
        make_event(
            "ses_dsh",
            "run_dsh",
            "tools/pre-execute",
            kind="tool",
            call_id="call-full",
            step_id="step-1",
            tool_name="read",
            tool_input={"path": file_path},
            cwd=cwd,
        ),
    )
    terminal_full = make_event(
        "ses_dsh",
        "run_dsh",
        "tools/result",
        kind="terminal",
        call_id="call-full",
        step_id="step-1",
        tool_name="read",
        content=content,
        isError=False,
    )
    # Mirror the real plugin terminal: no tool_input and no cwd.
    assert "tool_input" not in terminal_full
    assert "cwd" not in terminal_full
    post_full = tracker.enrich_event(session, terminal_full)
    facts_full = post_full["proof_facts"]
    assert facts_full["target"] is not None
    assert facts_full["tool_input"] == {"path": file_path}
    assert facts_full["cwd"] == cwd
    assert facts_full["ranges"] == [[1, 5]]
    assert facts_full["complete"] is True
    assert facts_full["truncated"] is False
    digest_full = facts_full["digest"]
    assert isinstance(digest_full, str) and digest_full

    tracker.enrich_event(
        session,
        make_event(
            "ses_dsh",
            "run_dsh",
            "agent/pre-step",
            kind="lifecycle",
            turn_id="turn-2",
            step_id="step-2",
        ),
    )
    pre_partial = tracker.enrich_event(
        session,
        make_event(
            "ses_dsh",
            "run_dsh",
            "tools/pre-execute",
            kind="tool",
            call_id="call-part",
            step_id="step-2",
            turn_id="turn-2",
            tool_name="read",
            tool_input={"path": file_path, "offset": 2, "limit": 2},
            cwd=cwd,
        ),
    )
    pre_partial_facts = pre_partial["proof_facts"]
    assert pre_partial_facts["producer"] == "call-full"
    assert pre_partial_facts["required"] == [[2, 3]]
    assert pre_partial_facts["flags"]["visible"] is True
    post_part = tracker.enrich_event(
        session,
        make_event(
            "ses_dsh",
            "run_dsh",
            "tools/result",
            kind="terminal",
            call_id="call-part",
            step_id="step-2",
            turn_id="turn-2",
            tool_name="read",
            content="l2\nl3",
            isError=False,
        ),
    )
    facts_part = post_part["proof_facts"]
    assert facts_part["tool_input"] == {
        "path": file_path,
        "offset": 2,
        "limit": 2,
    }
    assert facts_part["cwd"] == cwd
    assert facts_part["ranges"] == [[2, 3]]
    # offset/limit stay excluded from the digest, and digest equality holds.
    assert facts_part["digest"] == digest_full

    # --- Negative: a partial-only producer cannot prove uncovered/full reads ---
    t_part = mod.UniversalTrustedFactsTracker(host="dsh")
    s_part = make_session("ses_part", "run_part")

    def ev_part(name: str, **kwargs: Any) -> dict[str, Any]:
        return make_event("ses_part", "run_part", name, **kwargs)

    t_part.enrich_event(
        s_part,
        ev_part(
            "tools/pre-execute",
            kind="tool",
            call_id="p-read-1",
            step_id="s1",
            tool_name="read",
            tool_input={"path": file_path, "offset": 1, "limit": 2},
            cwd=cwd,
        ),
    )
    p1_post = t_part.enrich_event(
        s_part,
        ev_part(
            "tools/result",
            kind="terminal",
            call_id="p-read-1",
            step_id="s1",
            tool_name="read",
            content="l1\nl2",
            isError=False,
        ),
    )
    assert p1_post["proof_facts"]["ranges"] == [[1, 2]]
    t_part.enrich_event(
        s_part,
        ev_part(
            "agent/pre-step",
            kind="lifecycle",
            turn_id="turn-2",
            step_id="s2",
        ),
    )
    uncovered = t_part.enrich_event(
        s_part,
        ev_part(
            "tools/pre-execute",
            kind="tool",
            call_id="p-read-2",
            step_id="s2",
            turn_id="turn-2",
            tool_name="read",
            tool_input={"path": file_path, "offset": 3, "limit": 2},
            cwd=cwd,
        ),
    )
    assert "producer" not in (uncovered.get("proof_facts") or {})
    full_again = t_part.enrich_event(
        s_part,
        ev_part(
            "tools/pre-execute",
            kind="tool",
            call_id="p-read-3",
            step_id="s2",
            turn_id="turn-2",
            tool_name="read",
            tool_input={"path": file_path},
            cwd=cwd,
        ),
    )
    assert "producer" not in (full_again.get("proof_facts") or {})

    # --- Negative identity: mismatched session/turn/actor/call never inherit pre ---
    t_id = mod.UniversalTrustedFactsTracker(host="dsh")
    s_id = make_session("ses_id", "run_id")

    def ev_id(name: str, **kwargs: Any) -> dict[str, Any]:
        return make_event("ses_id", "run_id", name, **kwargs)

    t_id.enrich_event(
        s_id,
        ev_id(
            "tools/pre-execute",
            kind="tool",
            call_id="id-call",
            step_id="s1",
            tool_name="read",
            tool_input={"path": file_path},
            cwd=cwd,
        ),
    )
    for mismatch in (
        {"turn_id": "turn-other"},
        {"call_id": "other-call"},
        {"session_id": "ses_other"},
        {"actor": "other-actor"},
    ):
        kwargs: dict[str, Any] = {
            "call_id": "id-call",
            "step_id": "s1",
            "tool_name": "read",
            "content": "l1",
            "isError": False,
        }
        kwargs.update(mismatch)
        if "session_id" in kwargs:
            other_session = kwargs.pop("session_id")
            ev = make_event(
                other_session, "run_id", "tools/result", kind="terminal", **kwargs
            )
        else:
            ev = ev_id("tools/result", kind="terminal", **kwargs)
        out = t_id.enrich_event(s_id, ev)
        facts = out.get("proof_facts") or {}
        assert "target" not in facts
        assert facts.get("tool_input") == {}
    matched = t_id.enrich_event(
        s_id,
        ev_id(
            "tools/result",
            kind="terminal",
            call_id="id-call",
            step_id="s1",
            tool_name="read",
            content="l1",
            isError=False,
        ),
    )
    assert matched["proof_facts"]["target"] is not None

    # --- Negative visibility: an in-flight sibling keeps the read invisible ---
    t_vis = mod.UniversalTrustedFactsTracker(host="dsh")
    s_vis = make_session("ses_vis", "run_vis")

    def ev_vis(name: str, **kwargs: Any) -> dict[str, Any]:
        return make_event("ses_vis", "run_vis", name, **kwargs)

    t_vis.enrich_event(
        s_vis,
        ev_vis(
            "tools/pre-execute",
            kind="tool",
            call_id="vis-a",
            step_id="s1",
            tool_name="read",
            tool_input={"path": file_path},
            cwd=cwd,
        ),
    )
    t_vis.enrich_event(
        s_vis,
        ev_vis(
            "tools/pre-execute",
            kind="tool",
            call_id="vis-b",
            step_id="s1",
            tool_name="read",
            tool_input={"path": str(tmp_path / "other.py")},
            cwd=cwd,
        ),
    )
    t_vis.enrich_event(
        s_vis,
        ev_vis(
            "tools/result",
            kind="terminal",
            call_id="vis-a",
            step_id="s1",
            tool_name="read",
            content=content,
            isError=False,
        ),
    )
    still_hidden = t_vis.enrich_event(
        s_vis,
        ev_vis(
            "tools/pre-execute",
            kind="tool",
            call_id="vis-c",
            step_id="s1",
            tool_name="read",
            tool_input={"path": file_path},
            cwd=cwd,
        ),
    )
    assert "producer" not in (still_hidden.get("proof_facts") or {})
    t_vis.enrich_event(
        s_vis,
        ev_vis(
            "agent/pre-step",
            kind="lifecycle",
            turn_id="turn-2",
            step_id="s2",
        ),
    )
    boundary_visible = t_vis.enrich_event(
        s_vis,
        ev_vis(
            "tools/pre-execute",
            kind="tool",
            call_id="vis-d",
            step_id="s2",
            turn_id="turn-2",
            tool_name="read",
            tool_input={"path": file_path},
            cwd=cwd,
        ),
    )
    vis_facts = boundary_visible["proof_facts"]
    assert vis_facts["producer"] == "vis-a"
    assert vis_facts["flags"]["visible"] is True

    # --- Truncated / out-of-range / unknown outputs cannot prove reads ---
    t_bad = mod.UniversalTrustedFactsTracker(host="dsh")
    s_bad = make_session("ses_bad", "run_bad")

    def ev_bad(name: str, **kwargs: Any) -> dict[str, Any]:
        return make_event("ses_bad", "run_bad", name, **kwargs)

    def run_bad_read(
        call_id: str,
        tool_input: dict[str, Any],
        content_value: Any,
    ) -> dict[str, Any]:
        t_bad.enrich_event(
            s_bad,
            ev_bad(
                "tools/pre-execute",
                kind="tool",
                call_id=call_id,
                step_id="s1",
                tool_name="read",
                tool_input=tool_input,
                cwd=cwd,
            ),
        )
        out = t_bad.enrich_event(
            s_bad,
            ev_bad(
                "tools/result",
                kind="terminal",
                call_id=call_id,
                step_id="s1",
                tool_name="read",
                content=content_value,
                isError=False,
            ),
        )
        return out["proof_facts"]

    truncated = run_bad_read(
        "bad-trunc",
        {"path": file_path},
        "Warning: truncated output (original token count: 9)\nl1\nl2",
    )
    assert truncated["complete"] is False
    assert truncated["truncated"] is True
    assert truncated["ranges"] == []
    out_of_range = run_bad_read(
        "bad-oor",
        {"path": file_path, "offset": 10, "limit": 2},
        "",
    )
    assert out_of_range["complete"] is False
    assert out_of_range["ranges"] == []
    unknown_output = run_bad_read(
        "bad-unk",
        {"path": file_path},
        {"meta": 1},
    )
    assert unknown_output["complete"] is False
    assert unknown_output["ranges"] == []
    unknown_range = run_bad_read(
        "bad-range",
        {"path": file_path, "offset": 2, "limit": 0},
        "l2",
    )
    assert unknown_range["complete"] is False
    assert unknown_range["ranges"] == []
    shortened = run_bad_read(
        "bad-short",
        {"path": file_path, "offset": 4, "limit": 3},
        "l4\nl5",
    )
    assert shortened["complete"] is False
    assert shortened["ranges"] == []

    t_bad.enrich_event(
        s_bad,
        ev_bad(
            "agent/pre-step",
            kind="lifecycle",
            turn_id="turn-2",
            step_id="s2",
        ),
    )
    for call_id, required_input in (
        ("recheck-trunc", {"path": file_path}),
        ("recheck-oor", {"path": file_path, "offset": 10, "limit": 1}),
        ("recheck-unk", {"path": file_path}),
        ("recheck-short-covered", {"path": file_path, "offset": 5, "limit": 1}),
        ("recheck-short-uncovered", {"path": file_path, "offset": 6, "limit": 1}),
    ):
        out = t_bad.enrich_event(
            s_bad,
            ev_bad(
                "tools/pre-execute",
                kind="tool",
                call_id=call_id,
                step_id="s2",
                turn_id="turn-2",
                tool_name="read",
                tool_input=required_input,
                cwd=cwd,
            ),
        )
        facts = out.get("proof_facts") or {}
        # Truncated/unknown outputs and unproven short ranges never prove reads.
        assert "producer" not in facts


def _search_tracker_harness(tmp_path: Path):
    import os
    from types import SimpleNamespace

    mod = _load_orchestrator()
    platform = "windows" if os.name == "nt" else "posix"
    cwd = str(tmp_path)
    tracker = mod.UniversalTrustedFactsTracker(host="dsh")
    session = SimpleNamespace(
        binding=SimpleNamespace(
            scope=("dsh", "run_search", "ses_search", "main", 0),
            path_platform=platform,
        ),
        governor=SimpleNamespace(proof_epoch=0),
    )

    def ev(name: str, **kw: object) -> dict[str, object]:
        base: dict[str, object] = {
            "event": name,
            "name": name,
            "session_id": "ses_search",
            "run_id": "run_search",
            "actor": "main",
            "turn_id": "turn-1",
        }
        base.update(kw)
        return base

    def pre(
        call_id: str,
        tool: str,
        args: dict[str, object],
        *,
        turn: str,
        step: str,
    ) -> dict[str, object]:
        out = tracker.enrich_event(
            session,
            ev(
                "tools/pre-execute",
                kind="tool",
                call_id=call_id,
                step_id=step,
                turn_id=turn,
                tool_name=tool,
                tool_input=args,
                cwd=cwd,
            ),
        )
        return out.get("proof_facts") or {}

    def result(
        call_id: str,
        tool: str,
        output: object,
        *,
        turn: str,
        step: str,
        failed: bool = False,
    ) -> dict[str, object]:
        out = tracker.enrich_event(
            session,
            ev(
                "tools/result",
                kind="terminal",
                call_id=call_id,
                step_id=step,
                turn_id=turn,
                tool_name=tool,
                content=output,
                isError=failed,
            ),
        )
        return out.get("proof_facts") or {}

    def boundary(*, turn: str, step: str) -> None:
        tracker.enrich_event(
            session,
            ev("agent/pre-step", kind="lifecycle", turn_id=turn, step_id=step),
        )

    return SimpleNamespace(
        mod=mod, cwd=cwd, tracker=tracker, pre=pre, result=result, boundary=boundary
    )


def test_dsh_repeat_glob_search_produces_visible_pre_proof(tmp_path: Path) -> None:
    h = _search_tracker_harness(tmp_path)
    args = {"pattern": "**/*"}

    h.pre("glob-1", "glob", args, turn="turn-1", step="s1")
    post = h.result("glob-1", "glob", "app.py\nsub/new.py", turn="turn-1", step="s1")
    assert post["operation"] == "search"
    assert post["selector"] == "search"
    assert post["target"] is not None
    assert post["complete"] is True
    assert post["truncated"] is False

    h.boundary(turn="turn-2", step="s2")
    second = h.pre("glob-2", "glob", args, turn="turn-2", step="s2")
    assert second["producer"] == "glob-1"
    assert second["operation"] == "search"
    assert second["selector"] == "search"
    assert second["target"] == post["target"]
    assert second["required"] == []
    assert second["flags"]["visible"] is True
    assert second["flags"]["deterministic_failure"] is False


def test_search_output_complete_classification() -> None:
    mod = _load_orchestrator()
    assert mod._search_output_complete("") == (True, False)
    assert mod._search_output_complete("app.py") == (True, False)
    assert mod._search_output_complete(None) == (False, False)
    assert mod._search_output_complete({"content": "app.py"}) == (True, False)
    assert mod._search_output_complete({"content": "app.py", "truncated": True}) == (
        False,
        True,
    )
    assert mod._search_output_complete({"meta": 1}) == (False, False)


@pytest.mark.parametrize(
    "output",
    [
        "app.py\nWarning: truncated output (original token count: 9)",
        {"content": "app.py", "truncated": True},
    ],
)
def test_dsh_repeat_glob_truncated_output_has_no_pre_proof(
    tmp_path: Path, output: object
) -> None:
    h = _search_tracker_harness(tmp_path)
    args = {"pattern": "**/*"}

    h.pre("glob-1", "glob", args, turn="turn-1", step="s1")
    post = h.result("glob-1", "glob", output, turn="turn-1", step="s1")
    assert post["complete"] is False
    assert post["truncated"] is True

    h.boundary(turn="turn-2", step="s2")
    second = h.pre("glob-2", "glob", args, turn="turn-2", step="s2")
    assert "producer" not in second


def test_dsh_repeat_glob_different_pattern_has_no_pre_proof(tmp_path: Path) -> None:
    h = _search_tracker_harness(tmp_path)
    h.pre("glob-1", "glob", {"pattern": "**/*"}, turn="turn-1", step="s1")
    first = h.result("glob-1", "glob", "app.py", turn="turn-1", step="s1")
    h.boundary(turn="turn-2", step="s2")

    second = h.pre("glob-2", "glob", {"pattern": "**/*.py"}, turn="turn-2", step="s2")
    assert "producer" not in second
    second_post = h.result("glob-2", "glob", "app.py", turn="turn-2", step="s2")
    assert second_post["digest"] != first["digest"]


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("write", {"path": "sub/new.py", "content": "x"}),
        (
            "apply_patch",
            {"patch": "*** Begin Patch\n*** Add File: sub/new.py\n+x\n*** End Patch"},
        ),
    ],
)
def test_dsh_intervening_workspace_write_invalidates_glob_search_proof(
    tmp_path: Path, tool: str, args: dict[str, object]
) -> None:
    h = _search_tracker_harness(tmp_path)
    glob_args = {"pattern": "**/*"}
    h.pre("glob-1", "glob", glob_args, turn="turn-1", step="s1")
    h.result("glob-1", "glob", "app.py", turn="turn-1", step="s1")
    h.boundary(turn="turn-2", step="s2")

    h.pre("write-1", tool, args, turn="turn-2", step="s2")
    h.result("write-1", tool, "done", turn="turn-2", step="s2")
    h.boundary(turn="turn-3", step="s3")

    probe = h.pre("glob-2", "glob", glob_args, turn="turn-3", step="s3")
    assert "producer" not in probe


def test_dsh_intervening_mutating_shell_invalidates_glob_search_proof(
    tmp_path: Path,
) -> None:
    h = _search_tracker_harness(tmp_path)
    glob_args = {"pattern": "**/*"}
    h.pre("glob-1", "glob", glob_args, turn="turn-1", step="s1")
    h.result("glob-1", "glob", "app.py", turn="turn-1", step="s1")
    h.boundary(turn="turn-2", step="s2")

    h.pre(
        "shell-1",
        "pwsh",
        {"command": "Set-Content -Path sub/new.py -Value x"},
        turn="turn-2",
        step="s2",
    )
    h.result("shell-1", "pwsh", "ok", turn="turn-2", step="s2")
    h.boundary(turn="turn-3", step="s3")

    probe = h.pre("glob-2", "glob", glob_args, turn="turn-3", step="s3")
    assert "producer" not in probe

    # A proven read-only shell leaves the cached search result intact.
    readonly = _search_tracker_harness(tmp_path)
    readonly.pre("glob-1", "glob", glob_args, turn="turn-1", step="s1")
    readonly.result("glob-1", "glob", "app.py", turn="turn-1", step="s1")
    readonly.boundary(turn="turn-2", step="s2")
    readonly.pre(
        "shell-read",
        "pwsh",
        {"command": f"Get-Content -Path {tmp_path / 'app.py'}"},
        turn="turn-2",
        step="s2",
    )
    readonly.result("shell-read", "pwsh", "app.py", turn="turn-2", step="s2")
    readonly.boundary(turn="turn-3", step="s3")
    assert (
        readonly.pre("glob-2", "glob", glob_args, turn="turn-3", step="s3")["producer"]
        == "glob-1"
    )


def test_dsh_concurrent_sibling_globs_do_not_share_pre_proof(tmp_path: Path) -> None:
    h = _search_tracker_harness(tmp_path)
    args = {"pattern": "**/*"}

    # The same model step/batch cannot see a completed result yet.
    h.pre("glob-1", "glob", args, turn="turn-1", step="s1")
    h.result("glob-1", "glob", "app.py", turn="turn-1", step="s1")
    same_step = h.pre("glob-2", "glob", args, turn="turn-1", step="s1")
    assert "producer" not in same_step

    # Truly concurrent siblings: an in-flight peer keeps the result hidden.
    concurrent = _search_tracker_harness(tmp_path)
    concurrent.pre("glob-a", "glob", args, turn="turn-1", step="s1")
    concurrent.pre("glob-b", "glob", args, turn="turn-1", step="s1")
    concurrent.result("glob-a", "glob", "app.py", turn="turn-1", step="s1")
    while_peer_running = concurrent.pre(
        "glob-probe", "glob", args, turn="turn-1", step="s1"
    )
    assert "producer" not in while_peer_running
    concurrent.result("glob-b", "glob", "app.py", turn="turn-1", step="s1")
    still_same_batch = concurrent.pre(
        "glob-probe-2", "glob", args, turn="turn-1", step="s1"
    )
    assert "producer" not in still_same_batch

    concurrent.boundary(turn="turn-2", step="s2")
    visible = concurrent.pre("glob-next", "glob", args, turn="turn-2", step="s2")
    assert visible["producer"] in {"glob-a", "glob-b"}
    assert visible["flags"]["visible"] is True


def _host_tracker_session(host: str, session_id: str, run_id: str) -> Any:
    platform = "windows" if os.name == "nt" else "posix"
    return SimpleNamespace(
        binding=SimpleNamespace(
            scope=(host, run_id, session_id, "main", 0),
            path_platform=platform,
        ),
        governor=SimpleNamespace(proof_epoch=0),
    )


def test_proof_flags_without_arguments_are_all_unknown() -> None:
    mod = _load_orchestrator()
    flags = mod.UniversalTrustedFactsTracker._proof_flags()
    assert flags == {
        "visible": None,
        "deterministic_failure": None,
        "authorized": None,
        "recoverable": None,
        "effects_safe": None,
        "unchanged": None,
        "no_new_diagnostics": None,
        "explicit_repeat": None,
        "fresh_required": None,
        "uncertain_commit": None,
        "requires_new_effect": None,
        "direct_feedback": None,
        "transient_fault": None,
        "diagnostics_equivalent": None,
        "transport": None,
    }
    assert all(value is None for value in flags.values())


def test_empty_batch_never_promotes_visibility_on_codex_and_dsh(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    cwd = str(tmp_path)

    # Codex: same turn, no message/batch identities -> no proven boundary.
    cx_tracker = mod.UniversalTrustedFactsTracker(host="codex")
    cx_session = _host_tracker_session("codex", "ses_cx", "run_cx")
    cx_path = str(tmp_path / "bar.py")
    cx_tracker.enrich_event(
        cx_session,
        {
            "kind": "hook",
            "payload": {
                "hook_event_name": "PostToolUse",
                "session_id": "ses_cx",
                "turn_id": "t1",
                "tool_use_id": "cx1",
                "tool_name": "Read",
                "tool_input": {"file_path": cx_path},
                "tool_response": "ok",
                "cwd": cwd,
            },
        },
    )
    cx_pre = cx_tracker.enrich_event(
        cx_session,
        {
            "kind": "hook",
            "payload": {
                "hook_event_name": "PreToolUse",
                "session_id": "ses_cx",
                "turn_id": "t1",
                "tool_use_id": "cx2",
                "tool_name": "Read",
                "tool_input": {"file_path": cx_path},
                "cwd": cwd,
            },
        },
    )
    cx_rec = cx_tracker._reads_by_call_id["cx1"]
    assert cx_rec.model_visible is False
    assert cx_rec.visibility_source == "unknown"
    assert "producer" not in cx_pre["facts"]

    # DSH: same turn, missing step/message ids (empty batch) -> no promotion.
    dsh_tracker = mod.UniversalTrustedFactsTracker(host="dsh")
    dsh_session = _host_tracker_session("dsh", "ses_dsh", "run_dsh")
    dsh_path = str(tmp_path / "baz.py")

    def dsh_ev(name: str, **kw: Any) -> dict[str, Any]:
        base: dict[str, Any] = {
            "event": name,
            "name": name,
            "session_id": "ses_dsh",
            "run_id": "run_dsh",
            "actor": "main",
            "turn_id": "turn-1",
        }
        base.update(kw)
        return base

    dsh_tracker.enrich_event(
        dsh_session,
        dsh_ev(
            "tools/pre-execute",
            kind="tool",
            call_id="dsh1",
            tool_name="read",
            tool_input={"path": dsh_path},
            cwd=cwd,
        ),
    )
    dsh_tracker.enrich_event(
        dsh_session,
        dsh_ev(
            "tools/result",
            kind="terminal",
            call_id="dsh1",
            tool_name="read",
            content="content",
            isError=False,
        ),
    )
    dsh_pre = dsh_tracker.enrich_event(
        dsh_session,
        dsh_ev(
            "tools/pre-execute",
            kind="tool",
            call_id="dsh2",
            tool_name="read",
            tool_input={"path": dsh_path},
            cwd=cwd,
        ),
    )
    dsh_rec = dsh_tracker._reads_by_call_id["dsh1"]
    assert dsh_rec.model_visible is False
    assert dsh_rec.visibility_source == "unknown"
    assert "producer" not in dsh_pre["proof_facts"]


def test_proven_transitions_promote_visibility_with_exact_source(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    cwd = str(tmp_path)

    def dsh_events(
        tracker: Any, session: Any, session_id: str, run_id: str, path: str
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        def ev(name: str, **kw: Any) -> dict[str, Any]:
            base: dict[str, Any] = {
                "event": name,
                "name": name,
                "session_id": session_id,
                "run_id": run_id,
                "actor": "main",
                "turn_id": "turn-1",
            }
            base.update(kw)
            return base

        tracker.enrich_event(
            session,
            ev(
                "tools/pre-execute",
                kind="tool",
                call_id="read-1",
                step_id="s1",
                tool_name="read",
                tool_input={"path": path},
                cwd=cwd,
            ),
        )
        tracker.enrich_event(
            session,
            ev(
                "tools/result",
                kind="terminal",
                call_id="read-1",
                step_id="s1",
                tool_name="read",
                content="l1",
                isError=False,
            ),
        )
        return ev, tracker._reads_by_call_id["read-1"]

    # Turn transition.
    turn_tracker = mod.UniversalTrustedFactsTracker(host="dsh")
    turn_session = _host_tracker_session("dsh", "ses_turn", "run_turn")
    turn_ev, turn_rec = dsh_events(
        turn_tracker, turn_session, "ses_turn", "run_turn", str(tmp_path / "turn.py")
    )
    turn_tracker.enrich_event(
        turn_session,
        turn_ev(
            "tools/pre-execute",
            kind="tool",
            call_id="probe-turn",
            step_id="s2",
            turn_id="turn-2",
            tool_name="read",
            tool_input={"path": str(tmp_path / "turn.py")},
            cwd=cwd,
        ),
    )
    assert turn_rec.model_visible is True
    assert turn_rec.visibility_source == "turn_transition"

    # Batch transition (same turn, different step).
    batch_tracker = mod.UniversalTrustedFactsTracker(host="dsh")
    batch_session = _host_tracker_session("dsh", "ses_batch", "run_batch")
    batch_ev, batch_rec = dsh_events(
        batch_tracker, batch_session, "ses_batch", "run_batch", str(tmp_path / "batch.py")
    )
    batch_tracker.enrich_event(
        batch_session,
        batch_ev(
            "tools/pre-execute",
            kind="tool",
            call_id="probe-batch",
            step_id="s2",
            tool_name="read",
            tool_input={"path": str(tmp_path / "batch.py")},
            cwd=cwd,
        ),
    )
    assert batch_rec.model_visible is True
    assert batch_rec.visibility_source == "batch_transition"

    # Model turn boundary event.
    boundary_tracker = mod.UniversalTrustedFactsTracker(host="dsh")
    boundary_session = _host_tracker_session("dsh", "ses_boundary", "run_boundary")
    boundary_ev, boundary_rec = dsh_events(
        boundary_tracker,
        boundary_session,
        "ses_boundary",
        "run_boundary",
        str(tmp_path / "boundary.py"),
    )
    boundary_tracker.enrich_event(
        boundary_session,
        boundary_ev(
            "agent/pre-step", kind="lifecycle", turn_id="turn-2", step_id="s2"
        ),
    )
    assert boundary_rec.model_visible is True
    assert boundary_rec.visibility_source == "model_turn_boundary"

    # Gateway tool-result visibility (Claude).
    claude_tracker = mod.UniversalTrustedFactsTracker(host="claude")
    claude_rec = claude_tracker._record_read_completion(
        host="claude",
        call_id="claude-call-1",
        attempt_id="claude-call-1",
        target=str(tmp_path / "gateway.py"),
        selector="read",
        digest="gateway-digest",
        actor="main",
        epoch=0,
        source_id="claude_post_tool_use",
        ranges=((1, 1),),
        complete=True,
        truncated=False,
        full_file=True,
        operation="file_read",
        status="success",
        tool_name="Read",
    )
    assert claude_rec.model_visible is False
    assert claude_rec.visibility_source == "unknown"
    claude_tracker.mark_tool_result_visible("claude-call-1")
    assert claude_rec.model_visible is True
    assert claude_rec.visibility_source == "gateway_tool_result"


def test_p0_08_empty_batch_not_promoted_by_boundary_event_and_cross_actor_write_blocks(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    cwd = str(tmp_path)
    platform = "windows" if os.name == "nt" else "posix"

    def host_session(
        host: str, session_id: str, run_id: str, actor: str = "main"
    ) -> Any:
        return SimpleNamespace(
            binding=SimpleNamespace(
                scope=(host, run_id, session_id, actor, 0),
                path_platform=platform,
            ),
            governor=SimpleNamespace(proof_epoch=0),
        )

    def dsh_event(
        name: str, *, actor: str = "main", session_id: str, run_id: str, **kw: Any
    ) -> dict[str, Any]:
        base: dict[str, Any] = {
            "event": name,
            "name": name,
            "session_id": session_id,
            "run_id": run_id,
            "actor": actor,
            "turn_id": "turn-1",
        }
        base.update(kw)
        return base

    def seed_visible_read(
        tracker: Any,
        session: Any,
        *,
        actor: str,
        session_id: str,
        run_id: str,
        path: str,
    ) -> None:
        tracker.enrich_event(
            session,
            dsh_event(
                "tools/pre-execute",
                actor=actor,
                session_id=session_id,
                run_id=run_id,
                kind="tool",
                call_id=f"seed-{actor}",
                step_id="s1",
                tool_name="read",
                tool_input={"path": path},
                cwd=cwd,
            ),
        )
        tracker.enrich_event(
            session,
            dsh_event(
                "tools/result",
                actor=actor,
                session_id=session_id,
                run_id=run_id,
                kind="terminal",
                call_id=f"seed-{actor}",
                step_id="s1",
                tool_name="read",
                content="l1\nl2\nl3",
                isError=False,
            ),
        )
        tracker.enrich_event(
            session,
            dsh_event(
                "agent/pre-step",
                actor=actor,
                session_id=session_id,
                run_id=run_id,
                kind="lifecycle",
                turn_id="turn-2",
                step_id="s2",
            ),
        )

    # A record with no turn/message/batch identity is never promoted by a
    # boundary event; only confirmed upstream evidence may make it visible.
    empty_tracker = mod.UniversalTrustedFactsTracker(host="dsh")
    empty_rec = empty_tracker._record_read_completion(
        host="dsh",
        call_id="empty-call",
        attempt_id="empty-call",
        target=str(tmp_path / "empty.py"),
        selector="read",
        digest="empty-digest",
        actor="main",
        epoch=0,
        source_id="dsh_tools_result",
        ranges=((1, 3),),
        complete=True,
        truncated=False,
        full_file=True,
        operation="file_read",
        status="success",
        tool_name="read",
    )
    empty_tracker._promote_for_model_turn(
        host="dsh",
        actor="main",
        current_turn="turn-2",
        current_message="msg-2",
        current_batch="turn-2:s2",
        boundary_event=True,
        explicit_boundary=True,
    )
    assert empty_rec.model_visible is False
    assert empty_rec.visibility_source == "unknown"
    assert "empty-call" not in empty_tracker._visible_call_ids

    # A concurrent write by another actor to an intersecting path blocks the
    # main actor's visible read proof.
    cross_tracker = mod.UniversalTrustedFactsTracker(host="dsh")
    main_session = host_session("dsh", "ses-cross", "run-cross", "main")
    sub_session = host_session("dsh", "ses-cross", "run-cross", "subagent-1")
    shared = str(tmp_path / "shared.py")
    seed_visible_read(
        cross_tracker,
        main_session,
        actor="main",
        session_id="ses-cross",
        run_id="run-cross",
        path=shared,
    )
    open_probe = cross_tracker.enrich_event(
        main_session,
        dsh_event(
            "tools/pre-execute",
            session_id="ses-cross",
            run_id="run-cross",
            kind="tool",
            call_id="probe-open",
            step_id="s2",
            turn_id="turn-2",
            tool_name="read",
            tool_input={"path": shared},
            cwd=cwd,
        ),
    )
    assert open_probe["proof_facts"]["producer"] == "seed-main"
    cross_tracker.enrich_event(
        sub_session,
        dsh_event(
            "tools/pre-execute",
            actor="subagent-1",
            session_id="ses-cross",
            run_id="run-cross",
            kind="tool",
            call_id="sub-write",
            step_id="s1",
            tool_name="edit",
            tool_input={
                "file_path": shared,
                "old_string": "a",
                "new_string": "b",
            },
            cwd=cwd,
        ),
    )
    assert ("subagent-1", "sub-write") in cross_tracker._pending_side_effects
    blocked = cross_tracker.enrich_event(
        main_session,
        dsh_event(
            "tools/pre-execute",
            session_id="ses-cross",
            run_id="run-cross",
            kind="tool",
            call_id="probe-blocked",
            step_id="s2",
            turn_id="turn-2",
            tool_name="read",
            tool_input={"path": shared},
            cwd=cwd,
        ),
    )
    assert "producer" not in (blocked.get("proof_facts") or {})

    # An unknown-scope pending write by another actor also blocks.
    unknown_tracker = mod.UniversalTrustedFactsTracker(host="dsh")
    main_session2 = host_session("dsh", "ses-unknown", "run-unknown", "main")
    sub_session2 = host_session("dsh", "ses-unknown", "run-unknown", "subagent-2")
    other_path = str(tmp_path / "unknown.py")
    seed_visible_read(
        unknown_tracker,
        main_session2,
        actor="main",
        session_id="ses-unknown",
        run_id="run-unknown",
        path=other_path,
    )
    before_unknown = unknown_tracker.enrich_event(
        main_session2,
        dsh_event(
            "tools/pre-execute",
            session_id="ses-unknown",
            run_id="run-unknown",
            kind="tool",
            call_id="probe-before-unknown",
            step_id="s2",
            turn_id="turn-2",
            tool_name="read",
            tool_input={"path": other_path},
            cwd=cwd,
        ),
    )
    assert before_unknown["proof_facts"]["producer"] == "seed-main"
    unknown_tracker.enrich_event(
        sub_session2,
        dsh_event(
            "tools/pre-execute",
            actor="subagent-2",
            session_id="ses-unknown",
            run_id="run-unknown",
            kind="tool",
            call_id="sub-shell",
            step_id="s1",
            tool_name="pwsh",
            tool_input={"command": "python -c 'print(1)'"},
            cwd=cwd,
        ),
    )
    assert unknown_tracker._pending_side_effects[("subagent-2", "sub-shell")] is None
    blocked_unknown = unknown_tracker.enrich_event(
        main_session2,
        dsh_event(
            "tools/pre-execute",
            session_id="ses-unknown",
            run_id="run-unknown",
            kind="tool",
            call_id="probe-unknown-blocked",
            step_id="s2",
            turn_id="turn-2",
            tool_name="read",
            tool_input={"path": other_path},
            cwd=cwd,
        ),
    )
    assert "producer" not in (blocked_unknown.get("proof_facts") or {})

    # Authorization is fail-closed unless explicitly proven.
    auth_tracker = mod.UniversalTrustedFactsTracker(host="dsh")
    auth_rec = auth_tracker._record_read_completion(
        host="dsh",
        call_id="auth-call",
        attempt_id="auth-call",
        target=str(tmp_path / "auth.py"),
        selector="read",
        digest="auth-digest",
        actor="main",
        epoch=0,
        source_id="dsh_tools_result",
        ranges=((1, 3),),
        complete=True,
        truncated=False,
        full_file=True,
        operation="file_read",
        status="success",
        tool_name="read",
    )
    auth_rec.model_visible = True
    auth_rec.visibility_source = "turn_transition"
    unauth_facts = auth_tracker._pre_facts_for(
        cwd=cwd,
        prod=auth_rec,
        is_final_deliverable=False,
        current_epoch=0,
        competing_write=False,
    )
    assert unauth_facts["flags"]["authorized"] is None
    explicit_facts = auth_tracker._pre_facts_for(
        cwd=cwd,
        prod=auth_rec,
        is_final_deliverable=False,
        current_epoch=0,
        competing_write=False,
        authorized=True,
    )
    assert explicit_facts["flags"]["authorized"] is True
    auth_tracker.record_authorization()
    recorded_facts = auth_tracker._pre_facts_for(
        cwd=cwd,
        prod=auth_rec,
        is_final_deliverable=False,
        current_epoch=0,
        competing_write=False,
    )
    assert recorded_facts["flags"]["authorized"] is True
    final_facts = auth_tracker._pre_facts_for(
        cwd=cwd,
        prod=auth_rec,
        is_final_deliverable=True,
        current_epoch=0,
        competing_write=False,
        authorized=True,
    )
    assert final_facts["flags"]["authorized"] is False

    # Upstream evidence stores real decision batches only for completed rows and
    # marks observed tool results visible only for completed/accepted responses.
    evidence_tracker = mod.UniversalTrustedFactsTracker(host="claude")
    prior_rec = evidence_tracker._record_read_completion(
        host="claude",
        call_id="prior-call",
        attempt_id="prior-call",
        target=str(tmp_path / "prior.py"),
        selector="read",
        digest="prior-digest",
        actor="main",
        epoch=0,
        source_id="claude_post_tool_use",
        ranges=((1, 1),),
        complete=True,
        truncated=False,
        full_file=True,
        operation="file_read",
        status="success",
        tool_name="Read",
    )
    hidden_rec = evidence_tracker._record_read_completion(
        host="claude",
        call_id="error-hidden-call",
        attempt_id="error-hidden-call",
        target=str(tmp_path / "hidden.py"),
        selector="read",
        digest="hidden-digest",
        actor="main",
        epoch=0,
        source_id="claude_post_tool_use",
        ranges=((1, 1),),
        complete=True,
        truncated=False,
        full_file=True,
        operation="file_read",
        status="success",
        tool_name="Read",
    )
    evidence_tracker.observe_upstream_evidence(
        {
            "status": "completed",
            "http_status": 200,
            "response_call_batch": {
                "decision_batch_id": "chatcmpl-real-1",
                "emitted_tool_call_ids": ["call-1"],
                "observed_tool_result_call_ids": ["prior-call"],
            },
        }
    )
    assert evidence_tracker.decision_batch_id_for("call-1") == "chatcmpl-real-1"
    assert evidence_tracker.decision_batch_id_for("call-missing") is None
    assert prior_rec.model_visible is True
    assert prior_rec.visibility_source == "upstream_evidence"
    evidence_tracker.observe_upstream_evidence(
        {
            "status": "error",
            "http_status": 200,
            "response_call_batch": {
                "decision_batch_id": "chatcmpl-error-1",
                "emitted_tool_call_ids": ["call-error"],
                "observed_tool_result_call_ids": ["error-hidden-call"],
            },
        }
    )
    assert evidence_tracker.decision_batch_id_for("call-error") is None
    assert evidence_tracker.decision_batch_id_for("call-1") == "chatcmpl-real-1"
    assert hidden_rec.model_visible is False
    assert hidden_rec.visibility_source == "unknown"

    # Enriched payloads carry the real batch id without mutating the caller.
    attach_session = host_session("claude", "ses-attach", "run-attach")
    original_event: dict[str, Any] = {
        "kind": "hook",
        "payload": {
            "hook_event_name": "PreToolUse",
            "session_id": "ses-attach",
            "tool_use_id": "call-1",
            "tool_name": "Read",
            "tool_input": {"file_path": str(tmp_path / "prior.py")},
            "cwd": cwd,
        },
    }
    original_payload = original_event["payload"]
    enriched = evidence_tracker.enrich_event(attach_session, original_event)
    assert enriched["decision_batch_id"] == "chatcmpl-real-1"
    assert enriched["payload"]["decision_batch_id"] == "chatcmpl-real-1"
    assert "decision_batch_id" not in original_payload


def test_p0_09_showing_lines_101_149_of_1000_for_101_150_request_is_host_truncated(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    del tmp_path
    short_body = "\n".join(f"line {i}" for i in range(101, 150))
    truncated_output = short_body + "\nShowing lines 101-149 of 1000"
    ranges, complete, truncated, full_file = mod._read_returned_ranges(
        {"offset": 101, "limit": 50}, truncated_output
    )
    assert ranges == ()
    assert complete is False
    assert truncated is True
    assert full_file is False
    assert (
        mod._classify_read_completeness(
            complete=complete, truncated=truncated, full_file=full_file
        )
        == "host_truncated"
    )

    full_body = "\n".join(f"line {i}" for i in range(101, 151))
    complete_output = full_body + "\nShowing lines 101-150 of 1000"
    ranges, complete, truncated, full_file = mod._read_returned_ranges(
        {"offset": 101, "limit": 50}, complete_output
    )
    assert ranges == ((101, 150),)
    assert complete is True
    assert truncated is False
    assert full_file is False
    assert (
        mod._classify_read_completeness(
            complete=complete, truncated=truncated, full_file=full_file
        )
        == "requested_range_complete"
    )

    # The footer must never be counted as the 50th body line.
    mismatched = short_body + "\nShowing lines 101-150 of 1000"
    ranges, complete, truncated, full_file = mod._read_returned_ranges(
        {"offset": 101, "limit": 50}, mismatched
    )
    assert ranges == ()
    assert complete is False
    assert truncated is False


def test_p0_10_dsh_transient_tools_result_does_not_settle_or_enter_read_evidence(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    cwd = str(tmp_path)
    platform = "windows" if os.name == "nt" else "posix"
    tracker = mod.UniversalTrustedFactsTracker(host="dsh")
    session = SimpleNamespace(
        binding=SimpleNamespace(
            scope=("dsh", "run_p0_10", "ses_p0_10", "main", 0),
            path_platform=platform,
        ),
        governor=SimpleNamespace(proof_epoch=0),
    )

    def ev(name: str, **kw: Any) -> dict[str, Any]:
        base: dict[str, Any] = {
            "event": name,
            "name": name,
            "session_id": "ses_p0_10",
            "run_id": "run_p0_10",
            "turn_id": "turn-1",
            "actor": "main",
        }
        base.update(kw)
        return base

    read_path = str(tmp_path / "read.py")
    write_path = str(tmp_path / "write.py")
    tracker.enrich_event(
        session,
        ev(
            "tools/pre-execute",
            kind="tool",
            call_id="w1",
            step_id="s1",
            tool_name="edit",
            tool_input={
                "file_path": write_path,
                "old_string": "a",
                "new_string": "b",
            },
            cwd=cwd,
        ),
    )
    tracker.enrich_event(
        session,
        ev(
            "tools/pre-execute",
            kind="tool",
            call_id="r1",
            step_id="s1",
            tool_name="read",
            tool_input={"path": read_path},
            cwd=cwd,
        ),
    )
    assert ("main", "w1") in tracker._pending_side_effects
    assert {"w1", "r1"} <= tracker._in_flight_by_actor["main"]

    for call_id, tool_name, content in (
        ("r1", "read", "l1\nl2"),
        ("w1", "edit", "ok"),
    ):
        out = tracker.enrich_event(
            session,
            ev(
                "tools/result",
                kind="terminal",
                call_id=call_id,
                step_id="s1",
                tool_name=tool_name,
                content=content,
                isError=False,
                transient=True,
            ),
        )
        facts = out["proof_facts"]
        assert facts["call_succeeded"] is True
        assert "ranges" not in facts
    assert {"w1", "r1"} <= tracker._in_flight_by_actor["main"]
    assert "r1" not in tracker._reads_by_call_id
    assert "w1" not in tracker._reads_by_call_id
    assert ("main", "w1") in tracker._pending_side_effects

    final_read = tracker.enrich_event(
        session,
        ev(
            "tools/result",
            kind="terminal",
            call_id="r1",
            step_id="s1",
            tool_name="read",
            content="l1\nl2",
            isError=False,
        ),
    )
    read_facts = final_read["proof_facts"]
    assert read_facts["status"] == "success"
    assert read_facts["ranges"] == [[1, 2]]
    assert read_facts["complete"] is True
    assert read_facts["truncated"] is False
    assert "r1" in tracker._reads_by_call_id
    assert "r1" not in tracker._in_flight_by_actor["main"]
    assert ("main", "w1") in tracker._pending_side_effects

    tracker.enrich_event(
        session,
        ev(
            "tools/result",
            kind="terminal",
            call_id="w1",
            step_id="s1",
            tool_name="edit",
            content="ok",
            isError=False,
        ),
    )
    assert ("main", "w1") not in tracker._pending_side_effects
    assert "w1" not in tracker._in_flight_by_actor["main"]


def test_ranged_read_101_150_of_1000_lines_is_requested_range_complete(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    lines = [f"line {index}" for index in range(101, 151)]
    output = {
        "file": {
            "content": "\n".join(lines),
            "startLine": 101,
            "numLines": 50,
            "totalLines": 1000,
        }
    }
    ranges, complete, truncated, full_file = mod._read_returned_ranges(
        {"offset": 101, "limit": 50}, output
    )
    assert ranges == ((101, 150),)
    assert complete is True
    assert truncated is False
    assert full_file is False
    assert (
        mod._classify_read_completeness(
            complete=complete, truncated=truncated, full_file=full_file
        )
        == "requested_range_complete"
    )

    tracker = mod.UniversalTrustedFactsTracker(host="dsh")
    session = _host_tracker_session("dsh", "ses_ranged", "run_ranged")
    cwd = str(tmp_path)
    base: dict[str, Any] = {
        "session_id": "ses_ranged",
        "run_id": "run_ranged",
        "turn_id": "turn-1",
        "call_id": "ranged-1",
    }
    tracker.enrich_event(
        session,
        {
            "event": "tools/pre-execute",
            "name": "tools/pre-execute",
            "kind": "tool",
            "step_id": "s1",
            "tool_name": "read",
            "tool_input": {
                "path": str(tmp_path / "big.py"),
                "offset": 101,
                "limit": 50,
            },
            "cwd": cwd,
            "actor": "main",
            **base,
        },
    )
    result = tracker.enrich_event(
        session,
        {
            "event": "tools/result",
            "name": "tools/result",
            "kind": "terminal",
            "step_id": "s1",
            "tool_name": "read",
            "content": output,
            "isError": False,
            "actor": "main",
            **base,
        },
    )
    facts = result["proof_facts"]
    assert facts["ranges"] == [[101, 150]]
    assert facts["complete"] is True
    assert facts["truncated"] is False
    assert facts["full_file"] is False
    assert facts["completeness_kind"] == "requested_range_complete"
    assert facts["requested_range_complete"] is True
    assert facts["host_truncated"] is False


def test_full_file_read_returning_200_of_1000_lines_is_host_truncated(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    lines = [f"line {index}" for index in range(1, 201)]
    output = {
        "file": {
            "content": "\n".join(lines),
            "startLine": 1,
            "numLines": 200,
            "totalLines": 1000,
        }
    }
    ranges, complete, truncated, full_file = mod._read_returned_ranges(
        {"path": str(tmp_path / "big.py")}, output
    )
    assert ranges == ()
    assert complete is False
    assert truncated is True
    assert full_file is True
    assert (
        mod._classify_read_completeness(
            complete=complete, truncated=truncated, full_file=full_file
        )
        == "host_truncated"
    )

    tracker = mod.UniversalTrustedFactsTracker(host="dsh")
    session = _host_tracker_session("dsh", "ses_host_trunc", "run_host_trunc")
    cwd = str(tmp_path)
    tracker.enrich_event(
        session,
        {
            "event": "tools/pre-execute",
            "name": "tools/pre-execute",
            "kind": "tool",
            "step_id": "s1",
            "session_id": "ses_host_trunc",
            "run_id": "run_host_trunc",
            "turn_id": "turn-1",
            "call_id": "trunc-1",
            "actor": "main",
            "tool_name": "read",
            "tool_input": {"path": str(tmp_path / "big.py")},
            "cwd": cwd,
        },
    )
    result = tracker.enrich_event(
        session,
        {
            "event": "tools/result",
            "name": "tools/result",
            "kind": "terminal",
            "step_id": "s1",
            "session_id": "ses_host_trunc",
            "run_id": "run_host_trunc",
            "turn_id": "turn-1",
            "call_id": "trunc-1",
            "actor": "main",
            "tool_name": "read",
            "content": output,
            "isError": False,
        },
    )
    facts = result["proof_facts"]
    assert facts["complete"] is False
    assert facts["truncated"] is True
    assert facts["full_file"] is True
    assert facts["completeness_kind"] == "host_truncated"
    assert facts["host_truncated"] is True
    assert facts["requested_range_complete"] is False


def test_public_anchor_replaces_read_res_counter_and_abstains_when_missing(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    ref, public_anchor, anchor_text = mod._build_public_anchor(
        tool_name="read",
        operation="file_read",
        target=r"C:\repo\big.py",
        ranges=((101, 150),),
        full_file=False,
    )
    assert ref == "big.py.L101-150"
    assert re.fullmatch(r"[A-Za-z0-9._-]{1,32}", ref)
    assert not ref.startswith("read_res_")
    assert public_anchor == {
        "tool": "read",
        "operation": "file_read",
        "path": r"C:\repo\big.py",
        "ranges": [[101, 150]],
        "full_file": False,
        "symbol": None,
    }
    assert anchor_text == r"read C:\repo\big.py:L101-150"

    full_ref, full_anchor, full_text = mod._build_public_anchor(
        tool_name="read",
        operation="file_read",
        target=r"C:\repo\a.py",
        full_file=True,
    )
    assert full_ref == "a.py.full"
    assert full_anchor is not None and full_anchor["full_file"] is True
    assert full_text == r"read C:\repo\a.py (full)"

    assert mod._build_public_anchor(
        tool_name="read", operation="file_read", target=None
    ) == (None, None, None)
    assert mod._build_public_anchor(
        tool_name="read", operation="file_read", target="   "
    ) == (None, None, None)
    assert mod._build_public_anchor(
        tool_name="read", operation="file_read", target="/"
    ) == (None, None, None)

    tracker = mod.UniversalTrustedFactsTracker(host="dsh")
    session = _host_tracker_session("dsh", "ses_anchor", "run_anchor")
    cwd = str(tmp_path)
    base: dict[str, Any] = {
        "session_id": "ses_anchor",
        "run_id": "run_anchor",
        "turn_id": "turn-1",
        "call_id": "anchor-1",
    }
    tracker.enrich_event(
        session,
        {
            "event": "tools/pre-execute",
            "name": "tools/pre-execute",
            "kind": "tool",
            "step_id": "s1",
            "tool_name": "read",
            "tool_input": {
                "path": str(tmp_path / "anchored.py"),
                "offset": 101,
                "limit": 50,
            },
            "cwd": cwd,
            "actor": "main",
            **base,
        },
    )
    result = tracker.enrich_event(
        session,
        {
            "event": "tools/result",
            "name": "tools/result",
            "kind": "terminal",
            "step_id": "s1",
            "tool_name": "read",
            "content": {
                "file": {
                    "content": "\n".join(f"l{i}" for i in range(101, 151)),
                    "startLine": 101,
                    "numLines": 50,
                    "totalLines": 1000,
                }
            },
            "isError": False,
            "actor": "main",
            **base,
        },
    )
    facts = result["proof_facts"]
    assert "ref" in facts
    assert not facts["ref"].startswith("read_res_")
    assert re.fullmatch(r"[A-Za-z0-9._-]{1,32}", facts["ref"])
    assert facts["ref"] == "anchored.py.L101-150"
    assert facts["public_anchor"]["tool"] == "read"
    assert facts["public_anchor"]["operation"] == "file_read"
    assert facts["public_anchor"]["path"].endswith("anchored.py")
    assert facts["public_anchor"]["ranges"] == [[101, 150]]
    assert facts["public_anchor"]["full_file"] is False
    assert facts["public_anchor"]["symbol"] is None
    assert facts["public_anchor_text"] == (
        f"read {facts['public_anchor']['path']}:L101-150"
    )
    assert tracker._reads_by_call_id["anchor-1"].ref == facts["ref"]
    assert not hasattr(tracker, "_ref_seq")

    # Missing anchor target: no ref is emitted and pre-call abstains.
    no_anchor_tracker = mod.UniversalTrustedFactsTracker(host="dsh")
    no_anchor_rec = no_anchor_tracker._record_read_completion(
        host="dsh",
        call_id="na-1",
        attempt_id="na-1",
        target="",
        selector="read",
        digest="na-digest",
        actor="main",
        epoch=0,
        source_id="dsh_tools_result",
        ranges=((1, 2),),
        complete=True,
        truncated=False,
        full_file=True,
        operation="file_read",
        status="success",
        tool_name="read",
    )
    assert no_anchor_rec.ref is None
    assert no_anchor_rec.public_anchor is None
    assert no_anchor_rec.public_anchor_text is None
    no_anchor_rec.model_visible = True
    no_anchor_rec.visibility_source = "batch_transition"
    assert (
        no_anchor_tracker._find_visible_producer(
            target="",
            digest="na-digest",
            actor="main",
            epoch=0,
            operation="file_read",
            full_file=True,
        )
        is None
    )
    post_facts = no_anchor_tracker._post_facts_for(
        attempt_id="na-1",
        tool_name="read",
        tool_input={},
        cwd=None,
        is_err=False,
        rec=no_anchor_rec,
    )
    assert "ref" not in post_facts
    assert "read_res_" not in json.dumps(post_facts)
    pre_facts = no_anchor_tracker._pre_facts_for(
        cwd=None,
        prod=None,
        current_epoch=0,
        competing_write=False,
    )
    assert "producer" not in pre_facts
    assert "ref" not in pre_facts
    assert "read_res_" not in json.dumps(pre_facts)


def test_live_work_dir_for_run_supports_isolated_nonce_workspace(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    exp_root = tmp_path / "exp_nonce"
    assert (
        mod.live_work_dir_for_run(exp_root, "r1", nonce="abc123def456")
        == exp_root / "tmp" / "lw" / "abc123def456" / "w"
    )
    assert (
        mod.live_work_dir_for_run(exp_root, "r1", nonce="abc123def456", slot_idx=0)
        == exp_root / "slots" / "s0" / "abc123def456" / "w"
    )
    assert mod.live_work_dir_for_run(exp_root, "r1") == (
        exp_root / "tmp" / "live_work" / "r1"
    )
    assert mod.scratch_dir_for_run(
        exp_root, "r1", nonce="abc123def456", slot_idx=0
    ) == exp_root / "slots" / "s0" / "sc_abc123def456"
    assert mod.scratch_dir_for_run(
        exp_root, "r1", nonce="abc123def456"
    ) == exp_root / "tmp" / "ls" / "abc123def456"
    assert mod.scratch_dir_for_run(exp_root, "r1") == (
        exp_root / "tmp" / "launch_scratch" / "r1"
    )
    assert mod.scratch_dir_for_run(exp_root, "r1", slot_idx=0) == (
        exp_root / "tmp" / "launch_scratch" / "r1"
    )


def test_run_single_live_trial_records_terminal_error_and_blanks_final_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, launchers_mod, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "w162_oom"
    )
    stream = [
        {"type": "thread.started", "thread_id": "01a2-oom"},
        {"type": "turn.started"},
        {
            "type": "item.completed",
            "item": {
                "id": "m1",
                "type": "agent_message",
                "text": "MUST_NOT_BE_CAPTURED",
            },
        },
        {
            "type": "turn.completed",
            "usage": {
                "input_tokens": 10,
                "cached_input_tokens": 0,
                "cache_write_input_tokens": 0,
                "output_tokens": 5,
                "reasoning_output_tokens": 0,
            },
        },
    ]

    def oom_exec(argv, *, stdin_text, env, cwd, timeout_s):
        return launchers_mod.SubprocessAttemptResult(
            returncode=0,
            stdout="\n".join(json.dumps(r) for r in stream) + "\n",
            stderr="",
            final_text="",
            timed_out=False,
            native_session_id="01a2-oom",
            terminal_error_kind="oom",
            terminal_error_message="Allocation error : not enough memory",
        )

    res = mod.run_single_live_trial(
        exp_root=exp_root,
        batch_id="batch_w162_oom",
        task_id="task_w162_oom",
        host="codex",
        arm="vanilla",
        repeat_idx=0,
        run_id="run_w162_oom",
        w0_dir=w0_dir,
        pricing_path=pricing_path,
        repo_root=ROOT,
        model="gpt-6.1-sol",
        executable_path=fake_bin,
        verify_binary=False,
        executor=oom_exec,
        judge_evaluator=_passing_judge,
    )
    assert res.converted.final_response_text == "MUST_NOT_BE_CAPTURED"
    meta = json.loads(res.run_paths.run_metadata_path.read_text(encoding="utf-8"))
    assert meta["clean_exit"] is False
    assert meta["terminal_error_kind"] == "oom"
    assert meta["terminal_error_message"] == "Allocation error : not enough memory"
    assert meta["infra_invalid"] is True
    assert (
        res.run_paths.w1_dir / "final_response.md"
    ).read_text(encoding="utf-8") == ""


def test_run_single_live_trial_timeout_is_not_marked_infra_invalid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, launchers_mod, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "w162_timeout"
    )
    stream = [
        {"type": "thread.started", "thread_id": "01a2-timeout"},
        {"type": "turn.started"},
        {
            "type": "item.completed",
            "item": {"id": "m1", "type": "agent_message", "text": "Partial output."},
        },
        {
            "type": "turn.completed",
            "usage": {
                "input_tokens": 10,
                "cached_input_tokens": 0,
                "cache_write_input_tokens": 0,
                "output_tokens": 5,
                "reasoning_output_tokens": 0,
            },
        },
    ]

    def timeout_exec(argv, *, stdin_text, env, cwd, timeout_s):
        return launchers_mod.SubprocessAttemptResult(
            returncode=-1,
            stdout="\n".join(json.dumps(r) for r in stream) + "\n",
            stderr="",
            final_text="",
            timed_out=True,
            native_session_id="01a2-timeout",
            terminal_error_kind="timeout",
            terminal_error_message="subprocess_timeout",
        )

    res = mod.run_single_live_trial(
        exp_root=exp_root,
        batch_id="batch_w162_timeout",
        task_id="task_w162_timeout",
        host="codex",
        arm="vanilla",
        repeat_idx=0,
        run_id="run_w162_timeout",
        w0_dir=w0_dir,
        pricing_path=pricing_path,
        repo_root=ROOT,
        model="gpt-6.1-sol",
        executable_path=fake_bin,
        verify_binary=False,
        executor=timeout_exec,
        judge_evaluator=_passing_judge,
    )
    meta = json.loads(res.run_paths.run_metadata_path.read_text(encoding="utf-8"))
    assert meta["timed_out"] is True
    assert meta["clean_exit"] is False
    assert meta["terminal_error_kind"] == "timeout"
    assert meta["infra_invalid"] is False


def test_run_single_live_trial_injects_isolation_env_without_mutating_environ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import os

    mod, launchers_mod, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "w162_env"
    )
    captured: dict[str, Any] = {}
    real_build = launchers_mod.build_launch_spec

    def spy_build_launch_spec(**kwargs: Any):
        captured.update(kwargs)
        return real_build(**kwargs)

    monkeypatch.setattr(launchers_mod, "build_launch_spec", spy_build_launch_spec)
    assert "RQ4_ISOLATED_WORK_ROOT" not in os.environ
    assert "RQ4_ISOLATED_WORK_PARENTS" not in os.environ
    assert "RQ4_ISOLATED_SCRATCH_ROOT" not in os.environ

    mod.run_single_live_trial(
        exp_root=exp_root,
        batch_id="batch_w162_env",
        task_id="task_w162_env",
        host="codex",
        arm="vanilla",
        repeat_idx=0,
        run_id="run_w162_env",
        w0_dir=w0_dir,
        pricing_path=pricing_path,
        repo_root=ROOT,
        model="gpt-6.1-sol",
        executable_path=fake_bin,
        verify_binary=False,
        executor=_codex_live_executor(launchers_mod, session_id="01a2-env"),
        judge_evaluator=_passing_judge,
    )
    base_env = captured["base_env"]
    expected_work = mod.live_work_dir_for_run(exp_root, "run_w162_env")
    expected_scratch = exp_root / "tmp" / "launch_scratch" / "run_w162_env"
    assert base_env["RQ4_ISOLATED_WORK_ROOT"] == str(expected_work.resolve())
    assert base_env["RQ4_ISOLATED_SCRATCH_ROOT"] == str(expected_scratch.resolve())
    assert base_env["RQ4_ISOLATED_WORK_PARENTS"].split(os.pathsep) == [
        str((exp_root / "slots").resolve()),
        str((exp_root / "tmp").resolve()),
        str((exp_root / "tmp" / "live_work").resolve()),
        str((exp_root / "tmp" / "lw").resolve()),
    ]
    assert "RQ4_ISOLATED_WORK_ROOT" not in os.environ
    assert "RQ4_ISOLATED_WORK_PARENTS" not in os.environ
    assert "RQ4_ISOLATED_SCRATCH_ROOT" not in os.environ


def _live_trial_kwargs(exp_root, w0_dir, pricing_path, fake_bin, **overrides):
    return {
        "exp_root": exp_root,
        "batch_id": "batch",
        "task_id": w0_dir.parent.name,
        "host": "codex",
        "arm": "vanilla",
        "repeat_idx": 0,
        "run_id": "run",
        "w0_dir": w0_dir,
        "pricing_path": pricing_path,
        "repo_root": ROOT,
        "model": "gpt-6.1-sol",
        "executable_path": fake_bin,
        "verify_binary": False,
        "judge_evaluator": _passing_judge,
        **overrides,
    }


def _jsonl_text(rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def _dsh_billing_stream(count, *, final_text="Done."):
    return _jsonl_text([
        {"type": "session", "sessionId": "dsh-root"},
        *(
            {
                "type": "status",
                "phase": "step_end",
                "turn": 0,
                "step": step,
                "usage": {"inputTokens": 10, "outputTokens": 5, "cacheReadTokens": 0},
            }
            for step in range(count)
        ),
        {"type": "final", "text": final_text},
    ])


@pytest.mark.parametrize("completed_turn", [False, True])
def test_timeout_mid_turn_text_not_promoted_to_final_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, completed_turn: bool
) -> None:
    mod, launchers, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "partial"
    )
    judge_spec = w0_dir.parent / "judge_pkg" / "judge_spec.json"
    judge_spec.parent.mkdir(exist_ok=True)
    judge_spec.write_text(
        json.dumps({
            "turn_protocol": "multi_turn_scripted" if completed_turn else "single_turn",
            "scripted_followup_prompts": ["Continue."],
        }),
        encoding="utf-8",
    )
    first_turn = _codex_live_executor(launchers, session_id="session")

    def executor(argv, *, stdin_text, env, cwd, timeout_s):
        if completed_turn and stdin_text != "Continue.":
            return first_turn(argv, stdin_text=stdin_text, env=env, cwd=cwd, timeout_s=timeout_s)
        return launchers.SubprocessAttemptResult(
            returncode=-1,
            stdout=_jsonl_text([
                {"type": "thread.started", "thread_id": "session"},
                {"type": "turn.started"},
                {"type": "item.completed", "item": {
                    "id": "partial", "type": "agent_message", "text": "mid-turn thoughts",
                }},
                {"type": "turn.completed", "usage": {
                    "input_tokens": 10, "cached_input_tokens": 0,
                    "cache_write_input_tokens": 0, "output_tokens": 5,
                }},
            ]),
            stderr="",
            final_text="",
            timed_out=True,
            native_session_id="session",
        )

    result = mod.run_single_live_trial(**_live_trial_kwargs(
        exp_root, w0_dir, pricing_path, fake_bin, executor=executor
    ))
    assert result.converted.final_response_text == "mid-turn thoughts"
    assert result.run_paths.final_response_path.read_text(encoding="utf-8") == (
        "Done cleanly." if completed_turn else ""
    )
    assert (
        result.run_paths.telemetry_dir / "partial_response_on_timeout.md"
    ).read_text(encoding="utf-8") == "mid-turn thoughts"


def test_single_turn_protocol_passed_for_final_response_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, launchers, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "single_turn"
    )
    judge_spec = w0_dir.parent / "judge_pkg" / "judge_spec.json"
    judge_spec.parent.mkdir(exist_ok=True)
    judge_spec.write_text('{"artifact_modality": "final_response"}', encoding="utf-8")
    built = []
    real_build = launchers.build_launch_spec
    question = "请确认是否继续。还需要我帮你做什么吗？"
    assert launchers.detect_agent_clarification_question(question)

    def build(**kwargs):
        spec = real_build(**kwargs)
        built.append(spec)
        return spec

    def executor(argv, *, stdin_text, env, cwd, timeout_s):
        return launchers.SubprocessAttemptResult(
            returncode=0,
            stdout=_dsh_billing_stream(1, final_text=question),
            stderr="",
            final_text=question,
            timed_out=False,
            native_session_id="dsh-root",
        )

    monkeypatch.setattr(launchers, "build_launch_spec", build)
    result = mod.run_single_live_trial(**_live_trial_kwargs(
        exp_root, w0_dir, pricing_path, fake_bin,
        host="dsh", dsh_entry_js=fake_bin, executor=executor,
    ))
    assert built[0].turn_protocol == "single_turn"
    assert result.followup_rounds == 0
    assert result.run_paths.final_response_path.read_text(encoding="utf-8") == question
    timing = result.run_paths.timing_spans_jsonl_path
    spans = [json.loads(line) for line in timing.read_text(encoding="utf-8").splitlines()]
    execution = next(row for row in spans if row["stage"] == "subprocess_execution")
    metadata = json.loads(result.run_paths.run_metadata_path.read_text(encoding="utf-8"))
    for row in (execution, metadata):
        assert row["turn_protocol"] == "single_turn"
        assert row["turn_sources"] == [{"turn": 1, "source": "initial_task_prompt"}]


def test_crash_after_execution_preserves_native_stream_and_recovers_billing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.harness.native_session import TrajectoryAborted

    mod, launchers, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "finish_crash"
    )
    paths = run_artifact_paths(exp_root, "batch", w0_dir.parent.name, "dsh", "full", 0, "run")
    stream = _dsh_billing_stream(2)
    failure = TrajectoryAborted("finish deliberately failed")

    def finish():
        assert (paths.telemetry_dir / "native_stream.jsonl").read_text(encoding="utf-8") == stream
        raise failure

    monkeypatch.setattr(mod, "serve_rq4_run", lambda *args, **kwargs: SimpleNamespace(
        sessions={}, adopted_session_ids={}, adopted_lineage={}, finish=finish,
    ))

    def executor(argv, *, stdin_text, env, cwd, timeout_s):
        log = Path(env["DSH_HOME"]) / "sessions" / "unreported-child" / "session.jsonl"
        log.parent.mkdir(parents=True)
        log.write_text(_jsonl_text([
            {"type": "header", "id": "unreported-child", "parentSession": "dsh-root"},
            {"type": "assistant/attempt", "data": {
                "turn": 0, "step": 0,
                "usage": {"inputTokens": 12, "outputTokens": 3, "cacheReadTokens": 0},
            }},
        ]), encoding="utf-8")
        return launchers.SubprocessAttemptResult(
            returncode=0,
            stdout=stream,
            stderr="",
            final_text="Done.",
            timed_out=False,
            native_session_id="dsh-root",
        )

    with pytest.warns(RuntimeWarning, match="cleanup error"), pytest.raises(TrajectoryAborted) as caught:
        mod.run_single_live_trial(**_live_trial_kwargs(
            exp_root, w0_dir, pricing_path, fake_bin,
            host="dsh", dsh_entry_js=fake_bin, arm="full", executor=executor,
        ))
    assert caught.value is failure
    billing = paths.telemetry_dir / "failed_attempt_billing.json"
    summary = json.loads(billing.read_text(encoding="utf-8"))
    assert summary["recovery_status"] == "recovered"
    assert summary["host_session_ids"] == ["dsh-root", "unreported-child"]
    assert summary["total_physical_requests"] == 3
    assert "finish deliberately failed" in summary["failure_reason"]
    assert paths.physical_requests_path.is_file()
    assert mod.recover_failed_attempt_billing(paths.run_dir)["total_physical_requests"] == 3


def test_recover_failed_attempt_billing_idempotent_no_double_count_and_unknown_marking(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    attempt = tmp_path / "missing_physical"
    telemetry = attempt / "telemetry"
    telemetry.mkdir(parents=True)
    native = telemetry / "native_stream.jsonl"
    native.write_text(_dsh_billing_stream(3), encoding="utf-8")
    overhead = [
        {
            "attempt_id": ["run", "tools", f"semantic-{i}", 1],
            "provider_request_id": f"semantic-{i}",
            "role": "tool_intent",
            "revision": 1,
        }
        for i in range(2)
    ]
    overhead_path = telemetry / "tool_overhead_requests.jsonl"
    duplicate = {**overhead[0], "attempt_id": ["run", "other", "provider-copy", 1]}
    overhead_path.write_text(_jsonl_text([*overhead, duplicate]), encoding="utf-8")
    requests = telemetry / "physical_requests.jsonl"
    for _ in range(2):
        summary = mod.recover_failed_attempt_billing(attempt, run_id="run")
        assert summary["recovery_status"] == "recovered"
        assert summary["main_request_count"] == 3
        assert summary["semantic_request_count"] == 2
        assert summary["total_physical_requests"] == 5
        assert len(requests.read_text(encoding="utf-8").splitlines()) == 5

    pending = {**overhead[0], "revision": 0, "lifecycle": "pending", "provider_request_id": None}
    overhead_path.write_text(_jsonl_text([pending, *overhead]), encoding="utf-8")
    scratch = tmp_path / "launch_scratch"
    session_log = scratch / "dsh_home" / "sessions" / "dsh-root" / "session.jsonl"
    session_log.parent.mkdir(parents=True)
    session_log.write_text(_jsonl_text([
        {"type": "header", "id": "dsh-root"},
        {"type": "assistant/message", "data": {
            "turn": 0, "step": 0,
            "usage": {"inputTokens": 10, "outputTokens": 5, "cacheReadTokens": 0},
        }},
    ]), encoding="utf-8")
    assert mod.recover_failed_attempt_billing(attempt, scratch_dir=scratch)["total_physical_requests"] == 5
    rows = requests.read_text(encoding="utf-8").splitlines()
    assert len(rows) == 6
    assert not any("dsh-headless-step-1" in row for row in rows)
    assert any("dsh-dsh-root-att-1" in row for row in rows)
    assert mod.recover_failed_attempt_billing(attempt)["total_physical_requests"] == 5
    assert requests.read_text(encoding="utf-8").splitlines() == rows

    attempt = tmp_path / "partial_physical"
    telemetry = attempt / "telemetry"
    telemetry.mkdir(parents=True)
    native = telemetry / "native_stream.jsonl"
    native.write_text(_dsh_billing_stream(2), encoding="utf-8")
    requests = telemetry / "physical_requests.jsonl"
    original = _jsonl_text(mod.convert_host_native_logs(
        "dsh", run_id="run", model_revision="deepseek-official/deepseek-flash",
        price_version="v1", primary_stream_path=native,
    ).physical_requests)
    requests.write_text(original, encoding="utf-8")
    native.write_text(_dsh_billing_stream(4), encoding="utf-8")
    summary = mod.recover_failed_attempt_billing(attempt)
    recovered = requests.read_text(encoding="utf-8")
    assert [json.loads(row) for row in recovered.splitlines()[:2]] == [
        json.loads(row) for row in original.splitlines()
    ]
    assert len(recovered.splitlines()) == summary["total_physical_requests"] == 4
    assert mod.recover_failed_attempt_billing(attempt)["total_physical_requests"] == 4
    assert requests.read_text(encoding="utf-8") == recovered

    attempt = tmp_path / "missing_logs"
    telemetry = attempt / "telemetry"
    telemetry.mkdir(parents=True)
    assert mod.recover_failed_attempt_billing(attempt)["recovery_status"] == "unknown"
    native = telemetry / "native_stream.jsonl"
    native.write_text("{partial", encoding="utf-8")
    assert mod.recover_failed_attempt_billing(attempt)["recovery_status"] == "unknown"
    native.write_text(_dsh_billing_stream(0), encoding="utf-8")
    assert mod.recover_failed_attempt_billing(attempt)["recovery_status"] == "zero_confirmed"


@pytest.mark.skipif(os.name != "nt", reason="Windows restricted tokens required")
def test_os_sandbox_wires_slot_isolation_for_vanilla_and_governed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.engine.detection.redundancy.online_runtime import build_stage25_policy

    mod, launchers, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "sandbox"
    )
    wsbx = launchers._load_windows_sandbox_mod()
    other_telemetry = exp_root / "runs" / "other" / "telemetry"
    other_telemetry.mkdir(parents=True)
    other_receipt = other_telemetry / "receipt.txt"
    other_receipt.write_text("private", encoding="utf-8")
    acl_calls = []
    prepared = []
    scratch_dirs: list[Path] = []
    previous_scratches: list[Path] = []
    real_prepare = wsbx.prepare_isolated_slot_dir
    real_build = launchers.build_launch_spec
    real_acquire = wsbx.acquire_sandbox_slot
    lock_dir = exp_root / "tmp" / "sbx_locks"

    def ensure_acls(root):
        # Exercise real ACLs on the fixture without changing personal home ACLs.
        acl_calls.append(root)
        wsbx.deny_directory_writes_for_sandbox(root)
        slots_root = root / "slots"
        slots_root.mkdir(parents=True, exist_ok=True)
        wsbx.deny_directory_writes_for_sandbox(slots_root)
        wsbx.ensure_slot_parent_acl(slots_root / "s0", slot_idx=0)
        wsbx.deny_directory_for_sandbox(root / "tmp", allow_traverse=False)
        for name in ("lw", "ls"):
            path = root / "tmp" / name
            path.mkdir()
            wsbx.deny_directory_for_sandbox(path, allow_traverse=True)
        wsbx.deny_directory_for_sandbox(root / "runs")

    def acquire(path):
        assert path == lock_dir
        return real_acquire(path, max_slots=1)

    def prepare(path, *, slot_idx):
        if path.parent == exp_root / "slots" / "s0":
            assert not (path / "w" / "notes.txt").exists()
        prepared.append((path, slot_idx))
        real_prepare(path, slot_idx=slot_idx)

    def build(**kwargs):
        assert kwargs["sandbox_slot_idx"] == 0
        work_dir = kwargs["live_w1_dir"]
        assert work_dir.parent.parent == exp_root / "slots" / "s0"
        assert work_dir.name == "w"
        assert (work_dir / "notes.txt").is_file()
        scratch_dir = kwargs["scratch_dir"]
        assert scratch_dir.parent == exp_root / "slots" / "s0"
        assert scratch_dir.name == f"sc_{work_dir.parent.name}"
        scratch_dirs.append(scratch_dir)
        assert prepared == [
            (work_dir.parent, 0), (scratch_dir, 0), (kwargs["state_dir"], 0),
        ]
        assert not (scratch_dir / "dsh_common_model.yml").exists()
        return real_build(**kwargs)

    monkeypatch.setattr(wsbx, "ensure_experiment_sandbox_acls", ensure_acls)
    monkeypatch.setattr(wsbx, "acquire_sandbox_slot", acquire)
    monkeypatch.setattr(wsbx, "prepare_isolated_slot_dir", prepare)
    monkeypatch.setattr(launchers, "build_launch_spec", build)
    previous_receipts = [other_receipt]

    for variant in ("V0", "V0-D", "W1-OPT", "W1-UESC"):
        prepared.clear()
        governed = variant != "V0"
        fails = variant == "W1-UESC"
        arm = "full" if governed else "vanilla"
        paths = run_artifact_paths(exp_root, "batch", w0_dir.parent.name, "dsh", arm, 0, variant)

        def executor(argv, *, stdin_text, env, cwd, timeout_s):
            current_scratch = scratch_dirs[-1]
            frame = {
                "v": 2, "epoch": 1, "request_id": "request-1", "seq": 1, "event_id": "event-1",
                "scope": {"run": variant, "session": "dsh-root", "actor": "main", "generation": 0},
                "event": {
                    "kind": "lifecycle", "name": "agent/pre-step", "turn_id": "1",
                    "step_id": "1", "session_id": "dsh-root", "run_id": variant, "cwd": str(cwd),
                },
                "deadline_ms": 5000,
            }
            probe = f"""
import io
import json
import os
from pathlib import Path
from src.harness.dsh_bridge import _run_root, _submit_dispatch, serve_frames

assert Path('notes.txt').is_file()
state = Path({str(paths.telemetry_dir)!r})
state.joinpath('slot_probe.txt').write_text('own telemetry', encoding='utf-8')
for path in {list(map(str, previous_receipts))!r}:
    try:
        Path(path).read_text(encoding='utf-8')
    except PermissionError:
        pass
    else:
        raise AssertionError(path)
try:
    os.listdir({str(exp_root / "runs")!r})
except PermissionError:
    pass
else:
    raise AssertionError('runs listing allowed')
# scratch_dir lives in slots/s0/sc_<nonce>; every ancestor (s0, slots,
# exp_root) must be listable for Claude Code settings vetting and DSH
# native addon boot.
scratch_root = Path(os.environ['RQ4_ISOLATED_SCRATCH_ROOT'])
expected_scratch = Path.cwd().parent.parent / f"sc_{{Path.cwd().parent.name}}"
assert scratch_root.resolve() == expected_scratch.resolve()
assert expected_scratch.resolve() == Path({str(current_scratch)!r}).resolve()
for ancestor in (
    expected_scratch.parent,
    expected_scratch.parent.parent,
    expected_scratch.parent.parent.parent,
):
    os.listdir(ancestor)
os.listdir(scratch_root)
# Shared tmp must be kernel-denied so the T0153 V0 escape is dead.
for escape_probe in (
    lambda: Path({str(exp_root / "tmp" / "uhp-work")!r}).write_text('escape', encoding='utf-8'),
    lambda: os.listdir({str(exp_root / "tmp")!r}),
):
    try:
        escape_probe()
    except PermissionError:
        pass
    else:
        raise AssertionError('shared tmp escape allowed')
# Previous runs' retained scratch dirs must be revoked before slot reuse.
for old_scratch in {list(map(str, previous_scratches))!r}:
    old = Path(old_scratch)
    try:
        os.listdir(old)
    except PermissionError:
        pass
    else:
        raise AssertionError(old_scratch)
    try:
        (old / 'tmp' / 'scratch_probe.txt').read_text(encoding='utf-8')
    except PermissionError:
        pass
    else:
        raise AssertionError(old_scratch)
# Own scratch (env TEMP) must remain writable.
Path(os.environ['TEMP'], 'scratch_probe.txt').write_text('ok', encoding='utf-8')
if {governed!r}:
    assert _run_root() == state
    output = io.StringIO()
    assert serve_frames(
        io.StringIO({_jsonl_text([frame])!r}), output, host='dsh', dispatch=_submit_dispatch(state),
    ) == 0
    response = json.loads(output.getvalue())
    assert response['ok'], response
"""
            child = wsbx.run_subprocess_sandboxed(
                [sys.executable, "-X", "utf8", "-c", probe],
                cwd=cwd, env=env, slot_idx=0, timeout_s=20,
            )
            assert child.returncode == 0, child.stderr
            return launchers.SubprocessAttemptResult(
                returncode=0,
                stdout=_dsh_billing_stream(1),
                stderr="",
                final_text="Done.",
                timed_out=False,
                native_session_id="dsh-root",
            )

        def judge(workspace, manifest):
            if fails:
                raise RuntimeError("sandbox test judge failed")
            return _passing_judge(workspace, manifest)

        kwargs = _live_trial_kwargs(
            exp_root, w0_dir, pricing_path, fake_bin,
            host="dsh", dsh_entry_js=fake_bin, arm=arm, run_id=variant,
            executor=executor, judge_evaluator=judge,
            policy_config=build_stage25_policy(variant) if governed else None,
            isolate_work_dir=True, enable_os_sandbox=True,
        )
        if fails:
            with pytest.raises(RuntimeError, match="sandbox test judge failed"):
                mod.run_single_live_trial(**kwargs)
        else:
            mod.run_single_live_trial(**kwargs)
        meta = json.loads(paths.run_metadata_path.read_text(encoding="utf-8"))
        assert meta["sandbox_isolated"] is True
        assert meta["sandbox_slot_idx"] == 0
        assert meta["pre_run_memory_commit"]["total_commit_bytes"] > 0
        assert meta["pre_run_memory_commit"]["avail_commit_bytes"] > 0
        meta_scratch = Path(meta["scratch_dir"])
        assert meta_scratch == scratch_dirs[-1]
        assert meta_scratch.parent == exp_root / "slots" / "s0"
        assert meta_scratch.name.startswith("sc_")
        assert (meta_scratch / "tmp" / "scratch_probe.txt").read_text(
            encoding="utf-8"
        ) == "ok"
        previous_receipts.append(paths.telemetry_dir / "slot_probe.txt")
        previous_scratches.append(meta_scratch)
        with real_acquire(lock_dir, max_slots=1):
            pass

    assert acl_calls == [exp_root]


@pytest.mark.skipif(os.name != "nt", reason="Windows restricted tokens required")
def test_os_sandbox_denies_personal_claude_runtime_preserving_w0_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, launchers, exp_root, _unused_w0, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "w161_personal_claude"
    )
    manifest_schema, workspace_packer = _load_packer()
    src_ws = tmp_path / "w161_personal_src"
    src_ws.mkdir(parents=True)
    (src_ws / "notes.txt").write_text("alpha\nbeta\n", encoding="utf-8")
    (src_ws / ".claude").mkdir()
    (src_ws / ".claude" / "history.jsonl").write_text(
        '{"display": "personal history"}\n', encoding="utf-8"
    )
    (src_ws / ".claude" / "settings.json").write_text(
        '{"permissions": {}}\n', encoding="utf-8"
    )
    task_id = "task_w161_claude_runtime"
    task_dir = exp_root / "tasks" / task_id
    meta = manifest_schema.W0Manifest(
        task_id=task_id,
        origin_mode="exact",
        source_batch="benchmark_498",
        initial_r_task_big="代码工程",
        initial_r_task_sub="代码理解与审查",
        prohibitions=(),
        w0_tree_sha256="0" * 64,
        source_repo="local/smoke",
    )
    workspace_packer.seal_w0_snapshot(src_ws, "Read notes.txt.", meta, task_dir)
    w0_dir = task_dir / "W0"

    wsbx = launchers._load_windows_sandbox_mod()
    lock_dir = exp_root / "tmp" / "sbx_locks"
    real_acquire = wsbx.acquire_sandbox_slot

    def ensure_acls(root):
        assert root == exp_root
        wsbx.deny_directory_writes_for_sandbox(root)
        slots_root = root / "slots"
        slots_root.mkdir(parents=True, exist_ok=True)
        wsbx.deny_directory_writes_for_sandbox(slots_root)
        wsbx.ensure_slot_parent_acl(slots_root / "s0", slot_idx=0)
        wsbx.deny_directory_for_sandbox(root / "tmp", allow_traverse=False)
        for name in ("lw", "ls"):
            path = root / "tmp" / name
            path.mkdir(parents=True, exist_ok=True)
            wsbx.deny_directory_for_sandbox(path, allow_traverse=True)
        wsbx.deny_directory_for_sandbox(root / "runs")

    def acquire(path):
        assert path == lock_dir
        return real_acquire(path, max_slots=1)

    monkeypatch.setattr(wsbx, "ensure_experiment_sandbox_acls", ensure_acls)
    monkeypatch.setattr(wsbx, "acquire_sandbox_slot", acquire)

    probe_output: dict[str, object] = {}
    captured_env: dict[str, str] = {}

    def executor(argv, *, stdin_text, env, cwd, timeout_s):
        del argv, stdin_text, timeout_s
        captured_env.update(env)
        slots_root = exp_root / "slots"
        tmp_dir = exp_root / "tmp"
        probe = (
            "import json\n"
            "import os\n"
            "from pathlib import Path\n"
            "def attempt(fn):\n"
            "    try:\n"
            "        fn()\n"
            "    except PermissionError:\n"
            "        return 'denied'\n"
            "    except OSError as exc:\n"
            "        return f'oserror:{exc.winerror}'\n"
            "    return 'allowed'\n"
            "scratch_root = Path(os.environ['RQ4_ISOLATED_SCRATCH_ROOT'])\n"
            "expected_scratch = Path.cwd().parent.parent / ('sc_' + Path.cwd().parent.name)\n"
            "print(json.dumps({\n"
            "    'history_read': attempt(lambda: Path('.claude/history.jsonl').read_text(encoding='utf-8')),\n"
            "    'settings_read': attempt(lambda: json.loads(Path('.claude/settings.json').read_text(encoding='utf-8'))),\n"
            "    'notes_read': attempt(lambda: Path('notes.txt').read_text(encoding='utf-8')),\n"
            "    'slots_s0_list': attempt(lambda: os.listdir(Path.cwd().parent.parent)),\n"
            f"    'slots_root_list': attempt(lambda: os.listdir({str(slots_root)!r})),\n"
            f"    'exp_root_list': attempt(lambda: os.listdir({str(exp_root)!r})),\n"
            "    'scratch_root_list': attempt(lambda: os.listdir(scratch_root)),\n"
            "    'scratch_layout_ok': scratch_root.resolve() == expected_scratch.resolve(),\n"
            f"    'tmp_escape_write': attempt(lambda: Path({str(tmp_dir / 'uhp-work')!r}).write_text('x', encoding='utf-8')),\n"
            f"    'tmp_list': attempt(lambda: os.listdir({str(tmp_dir)!r})),\n"
            "    'scratch_write': attempt(lambda: Path(os.environ['TEMP'], 'probe.txt').write_text('ok', encoding='utf-8')),\n"
            "}))\n"
        )
        child = wsbx.run_subprocess_sandboxed(
            [sys.executable, "-X", "utf8", "-c", probe],
            cwd=cwd,
            env=env,
            slot_idx=0,
            timeout_s=30,
        )
        assert child.returncode == 0, child.stderr
        probe_output.update(json.loads(child.stdout.strip().splitlines()[-1]))
        return launchers.SubprocessAttemptResult(
            returncode=0,
            stdout=_dsh_billing_stream(1),
            stderr="",
            final_text="Done.",
            timed_out=False,
            native_session_id="dsh-root",
        )

    res = mod.run_single_live_trial(
        **_live_trial_kwargs(
            exp_root,
            w0_dir,
            pricing_path,
            fake_bin,
            host="dsh",
            dsh_entry_js=fake_bin,
            arm="vanilla",
            run_id="run_w161_personal_claude",
            executor=executor,
            isolate_work_dir=True,
            enable_os_sandbox=True,
        )
    )
    assert probe_output == {
        "history_read": "denied",
        "settings_read": "allowed",
        "notes_read": "allowed",
        "slots_s0_list": "allowed",
        "slots_root_list": "allowed",
        "exp_root_list": "allowed",
        "scratch_root_list": "allowed",
        "scratch_layout_ok": True,
        "tmp_escape_write": "denied",
        "tmp_list": "denied",
        "scratch_write": "allowed",
    }
    meta = json.loads(res.run_paths.run_metadata_path.read_text(encoding="utf-8"))
    assert meta["pre_run_memory_commit"]["total_commit_bytes"] > 0
    assert meta["pre_run_memory_commit"]["avail_commit_bytes"] > 0
    meta_scratch = Path(meta["scratch_dir"])
    assert meta_scratch.parent == exp_root / "slots" / "s0"
    assert meta_scratch.name.startswith("sc_")
    assert (meta_scratch / "tmp" / "probe.txt").read_text(encoding="utf-8") == "ok"
    revocation_probe = (
        "import json\n"
        "import os\n"
        "from pathlib import Path\n"
        "def attempt(fn):\n"
        "    try:\n"
        "        fn()\n"
        "    except PermissionError:\n"
        "        return 'denied'\n"
        "    except OSError as exc:\n"
        "        return f'oserror:{exc.winerror}'\n"
        "    return 'allowed'\n"
        "print(json.dumps({\n"
        f"    'old_scratch_list': attempt(lambda: os.listdir({str(meta_scratch)!r})),\n"
        f"    'old_scratch_read': attempt(lambda: Path({str(meta_scratch / 'tmp' / 'probe.txt')!r}).read_text(encoding='utf-8')),\n"
        "}))\n"
    )
    child = wsbx.run_subprocess_sandboxed(
        [sys.executable, "-X", "utf8", "-c", revocation_probe],
        cwd=exp_root / "slots" / "s0",
        env=captured_env,
        slot_idx=0,
        timeout_s=30,
    )
    assert child.returncode == 0, child.stderr
    assert json.loads(child.stdout.strip().splitlines()[-1]) == {
        "old_scratch_list": "denied",
        "old_scratch_read": "denied",
    }
    delta_state = json.loads(
        (res.run_paths.w1_dir / "delta_state.json").read_text(encoding="utf-8")
    )
    w1_manifest = json.loads(
        (res.run_paths.w1_dir / "w1_manifest.json").read_text(encoding="utf-8")
    )
    w0_manifest = json.loads(
        (w0_dir / "w0_manifest.json").read_text(encoding="utf-8")
    )
    assert delta_state["deleted_files"] == []
    assert delta_state["files"] == {}
    assert w1_manifest["deleted_files"] == []
    assert w1_manifest["modified_files"] == []
    assert w1_manifest["w1_tree_sha256"] == w0_manifest["w0_tree_sha256"]
    reconstructed = tmp_path / "w161_reconstructed"
    rec_sha = workspace_packer.reconstruct_w1(
        w0_dir, res.run_paths.w1_dir, reconstructed
    )
    assert rec_sha == w1_manifest["w1_tree_sha256"]
    assert (reconstructed / ".claude" / "history.jsonl").is_file()


def test_governed_instant_crash_initializes_receipts_and_classifies_oom(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, launchers_mod, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "w161_instant_crash"
    )

    def instant_crash_exec(argv, *, stdin_text, env, cwd, timeout_s):
        del argv, stdin_text, env, cwd, timeout_s
        clean, kind, message = launchers_mod.inspect_host_stream_terminal_status(
            "codex",
            "",
            stderr="",
            returncode=3221226505,
            timed_out=False,
        )
        assert clean is False
        assert kind == "oom"
        return launchers_mod.SubprocessAttemptResult(
            returncode=3221226505,
            stdout="",
            stderr="",
            final_text="",
            timed_out=False,
            terminal_error_kind=kind,
            terminal_error_message=message,
        )

    def infra_failure_judge(_scratch: Path, _workspace: dict[str, object]) -> dict[str, object]:
        return {
            "billing_available": False,
            "objective_status": "unknown",
            "rubric_passed": None,
            "similarity_score": None,
            "prohibition_violated": False,
            "prohibition_violation_count": 0,
            "binary_completed": False,
            "judge_digest": "e" * 64,
            "completed": False,
            "failure_category": "infra_failure",
        }

    res = mod.run_single_live_trial(
        **_live_trial_kwargs(
            exp_root,
            w0_dir,
            pricing_path,
            fake_bin,
            host="codex",
            arm="full",
            run_id="run_w161_instant_crash",
            executor=instant_crash_exec,
            judge_evaluator=infra_failure_judge,
        )
    )
    sqlite_path = res.run_paths.receipts_sqlite_path
    assert sqlite_path.is_file()
    connection = sqlite3.connect(f"file:{sqlite_path.as_posix()}?mode=ro", uri=True)
    try:
        version = int(connection.execute("PRAGMA user_version").fetchone()[0])
        integrity = str(
            connection.execute("PRAGMA integrity_check").fetchone()[0]
        )
    finally:
        connection.close()
    assert version == 2
    assert integrity.casefold() == "ok"
    meta = json.loads(
        res.run_paths.run_metadata_path.read_text(encoding="utf-8")
    )
    assert meta["clean_exit"] is False
    assert meta["timed_out"] is False
    assert meta["infra_invalid"] is True
    assert meta["terminal_error_kind"] == "oom"
    assert meta["terminal_error_message"] == "returncode=3221226505"
    assert res.cold_recovery_verified is True


@pytest.mark.parametrize("returncode", [3221226505, -1073740791])
@pytest.mark.parametrize(
    ("host", "stdout"),
    [
        ("dsh", json.dumps({"type": "session", "sessionId": "sid-oom"}) + "\n"),
        ("claude", json.dumps({"type": "system", "session_id": "sid-oom"}) + "\n"),
        ("codex", json.dumps({"type": "thread.started", "thread_id": "tid"}) + "\n"),
        ("generic", ""),
    ],
)
def test_inspect_host_stream_terminal_status_classifies_windows_oom_returncode(
    host: str, stdout: str, returncode: int
) -> None:
    mod = _load_orchestrator()
    launchers = mod._load_launchers_mod()
    clean, kind, message = launchers.inspect_host_stream_terminal_status(
        host, stdout, stderr="", returncode=returncode, timed_out=False
    )
    assert (clean, kind, message) == (False, "oom", f"returncode={returncode}")


# ---------------------------------------------------------------------------
# W2-3: loopback DeepSeek gateway wiring + proxy billing fallback/recovery
# ---------------------------------------------------------------------------


class _GatewayFakeUpstream:
    """Loopback fake DeepSeek upstream returning a fixed JSON payload."""

    def __init__(self, responder):
        self._responder = responder
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):  # noqa: A002
                return

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length) if length > 0 else b""
                try:
                    parsed = json.loads(raw.decode("utf-8")) if raw else None
                except (UnicodeDecodeError, json.JSONDecodeError):
                    parsed = None
                record = {
                    "path": urlsplit(self.path).path,
                    "headers": {
                        str(key).lower(): str(value)
                        for key, value in self.headers.items()
                    },
                    "body": parsed,
                    "raw_body": raw,
                }
                with parent._lock:
                    parent.requests.append(record)
                payload = parent._responder(record)
                data = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)
                self.wfile.flush()
                self.close_connection = True

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self._thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)

    def __enter__(self) -> "_GatewayFakeUpstream":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _write_gateway_test_pricing(pricing_path: Path) -> None:
    pricing_path.write_text(
        json.dumps(
            {
                "price_version": "v1",
                "models": {
                    "deepseek-flash": {
                        "input_per_1m": 0.50,
                        "cache_read_per_1m": 0.05,
                        "cache_write_per_1m": 0.50,
                        "output_per_1m": 1.50,
                    }
                },
            }
        ),
        encoding="utf-8",
    )


def _read_jsonl_file(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_orchestrator_wires_deepseek_gateway_for_claude_and_seals_proxy_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, launchers, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "gw_claude"
    )
    _write_gateway_test_pricing(pricing_path)
    real_key = "sk-real-deepseek-secret"
    upstream_reply = {
        "id": "msg_gw_upstream_1",
        "type": "message",
        "role": "assistant",
        "model": "deepseek-flash",
        "content": [{"type": "text", "text": "gateway ok"}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 100,
            "output_tokens": 20,
            "cache_read_input_tokens": 40,
            "cache_creation_input_tokens": 5,
        },
    }
    with _GatewayFakeUpstream(lambda _record: upstream_reply) as upstream:
        built_specs = []
        real_build = launchers.build_launch_spec

        def _capture_build(**kwargs):
            spec = real_build(**kwargs)
            built_specs.append(spec)
            return spec

        monkeypatch.setattr(launchers, "build_launch_spec", _capture_build)
        seen_ports: list[int] = []

        def executor(argv, *, stdin_text, env, cwd, timeout_s):
            del argv, stdin_text, cwd, timeout_s
            base_url = env["ANTHROPIC_BASE_URL"]
            seen_ports.append(int(urlsplit(base_url).port))
            assert env["ANTHROPIC_API_KEY"] == "rq4-local-deepseek-gateway"
            assert env["ANTHROPIC_AUTH_TOKEN"] == "rq4-local-deepseek-gateway"
            assert real_key not in json.dumps(env)
            req = urllib.request.Request(
                f"{base_url}/v1/messages",
                data=json.dumps(
                    {
                        "model": "deepseek-flash",
                        "max_tokens": 32,
                        "messages": [{"role": "user", "content": "ping"}],
                    }
                ).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": env["ANTHROPIC_API_KEY"],
                    "anthropic-version": "2023-06-01",
                },
                method="POST",
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=15) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            assert payload["content"][0]["text"] == "gateway ok"
            stream = [
                {
                    "type": "assistant",
                    "session_id": "native-gateway-claude",
                    "message": {
                        "id": "msg_gw_claude_1",
                        "model": "deepseek-flash",
                        "content": [{"type": "text", "text": "Done via gateway."}],
                        "stop_reason": "end_turn",
                        "usage": {
                            "input_tokens": 100,
                            "output_tokens": 0,
                            "cache_read_input_tokens": 40,
                            "cache_creation_input_tokens": 5,
                        },
                    },
                }
            ]
            return launchers.SubprocessAttemptResult(
                returncode=0,
                stdout="\n".join(json.dumps(row) for row in stream) + "\n",
                stderr="",
                final_text="Done via gateway.",
                timed_out=False,
                native_session_id="native-gateway-claude",
            )

        res = mod.run_single_live_trial(
            **_live_trial_kwargs(
                exp_root,
                w0_dir,
                pricing_path,
                fake_bin,
                host="claude",
                model=None,
                use_deepseek_gateway=True,
                deepseek_gateway_upstream=upstream.base_url,
                deepseek_api_key=real_key,
                executor=executor,
                judge_evaluator=_passing_judge,
            )
        )

        assert len(built_specs) == 1
        spec = built_specs[0]
        assert len(seen_ports) == 1 and seen_ports[0] > 0
        gateway_base = f"http://127.0.0.1:{seen_ports[0]}"
        assert spec.env["ANTHROPIC_BASE_URL"] == f"{gateway_base}/anthropic"
        assert spec.env["ANTHROPIC_AUTH_TOKEN"] == "rq4-local-deepseek-gateway"
        assert spec.env["ANTHROPIC_API_KEY"] == "rq4-local-deepseek-gateway"
        assert spec.env["ANTHROPIC_MODEL"] == "deepseek-flash"
        assert spec.argv[spec.argv.index("--model") + 1] == "deepseek-flash"
        assert real_key not in json.dumps(spec.env)
        assert real_key not in json.dumps(spec.argv)

        assert len(upstream.requests) == 1
        upstream_req = upstream.requests[0]
        assert upstream_req["path"] == "/anthropic/v1/messages"
        assert upstream_req["headers"]["x-api-key"] == real_key
        assert upstream_req["headers"]["authorization"] == f"Bearer {real_key}"
        assert upstream_req["headers"]["x-api-key"] != "rq4-local-deepseek-gateway"

        proxy_log = res.run_paths.telemetry_dir / "proxy_physical_requests.jsonl"
        assert proxy_log.is_file()
        proxy_rows = _read_jsonl_file(proxy_log)
        terminal_rows = [
            row
            for row in proxy_rows
            if row.get("revision") == 1 and row.get("lifecycle") == "terminal"
        ]
        assert len(terminal_rows) == 1
        assert terminal_rows[0]["status"] == "completed"

        seal = json.loads(
            res.run_paths.seal_manifest_path.read_text(encoding="utf-8")
        )
        assert "telemetry/proxy_physical_requests.jsonl" in seal["files"]

        meta = json.loads(
            res.run_paths.run_metadata_path.read_text(encoding="utf-8")
        )
        assert meta["deepseek_gateway_used"] is True
        assert meta["proxy_physical_request_count"] == 1
        assert meta["model_revision"] == "deepseek-flash"
        assert meta["usage_source"] == "deepseek_gateway_proxy"
        assert meta["conversion_warnings"] == list(res.converted.conversion_warnings)
        assert (
            "billing_superseded_by_deepseek_gateway_proxy"
            in meta["conversion_warnings"]
        )
        assert isinstance(meta["gateway_translation_stats"], dict)
        assert {
            "requests_translated",
            "reordered_tool_results",
            "synthesized_missing_tool_results",
            "dropped_orphaned_tool_results",
            "deduped_tool_results",
        } <= set(meta["gateway_translation_stats"])
        assert "telemetry/run_metadata.json" in seal["files"]

        physical_rows = _read_jsonl_file(res.run_paths.physical_requests_path)
        main_rows = [r for r in physical_rows if r.get("role") == "main_agent"]
        assert len(main_rows) == 1
        assert main_rows[0]["model_id"] == "deepseek-flash"
        assert main_rows[0]["provider_request_id"] == (
            f"proxy:{terminal_rows[0]['attempt_id']}"
        )
        assert main_rows[0]["usage"]["input_tokens"] == 100
        assert main_rows[0]["usage"]["cache_read_tokens"] == 40
        assert main_rows[0]["usage"]["cache_write_tokens"] == 5
        assert main_rows[0]["usage"]["output_tokens"] == 20
        assert main_rows[0]["usage"]["input_includes_cache"] is False
        assert (
            "billing_superseded_by_deepseek_gateway_proxy"
            in res.converted.conversion_warnings
        )
        assert (
            "billing_recovered_from_deepseek_gateway_proxy"
            not in res.converted.conversion_warnings
        )

        # The gateway server is closed cleanly after the trial.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with pytest.raises((urllib.error.URLError, OSError)):
            opener.open(f"{gateway_base}/healthz", timeout=1.0)


def test_orchestrator_codex_gateway_proxy_billing_fallback_and_crash_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, launchers, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "gw_codex"
    )
    _write_gateway_test_pricing(pricing_path)
    upstream_reply = {
        "id": "chatcmpl-gw-1",
        "object": "chat.completion",
        "created": 1,
        "model": "deepseek-flash",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "gateway ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_cache_hit_tokens": 30,
            "prompt_cache_miss_tokens": 70,
        },
    }
    with _GatewayFakeUpstream(lambda _record: upstream_reply) as upstream:
        seen_base_urls: list[str] = []

        def executor(argv, *, stdin_text, env, cwd, timeout_s):
            del argv, stdin_text, cwd, timeout_s
            config_path = Path(env["CODEX_HOME"]) / "config.toml"
            config_text = config_path.read_text(encoding="utf-8")
            assert 'model = "deepseek-flash"' in config_text
            assert env["DEEPSEEK_API_KEY"] == "rq4-local-deepseek-gateway"
            base_url = None
            for line in config_text.splitlines():
                if line.startswith("base_url = "):
                    base_url = json.loads(line.split("=", 1)[1].strip())
            assert base_url is not None and base_url.endswith("/v1")
            assert base_url.startswith("http://127.0.0.1:")
            seen_base_urls.append(base_url)
            req = urllib.request.Request(
                f"{base_url}/responses",
                data=json.dumps(
                    {
                        "model": "deepseek-flash",
                        "input": [
                            {
                                "type": "message",
                                "role": "user",
                                "content": [{"type": "input_text", "text": "ping"}],
                            }
                        ],
                        "stream": False,
                    }
                ).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {env['DEEPSEEK_API_KEY']}",
                },
                method="POST",
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=15) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            assert payload["status"] == "completed"
            return launchers.SubprocessAttemptResult(
                returncode=124,
                stdout="",
                stderr="timeout",
                final_text="",
                timed_out=True,
                native_session_id="01a2-gw-timeout",
            )

        def timeout_judge(_scratch: Path, _workspace: dict[str, Any]) -> dict[str, Any]:
            return {
                "billing_available": True,
                "objective_status": "fail",
                "rubric_passed": None,
                "similarity_score": None,
                "prohibition_violated": False,
                "prohibition_violation_count": 0,
                "binary_completed": False,
                "judge_digest": "f" * 64,
                "completed": True,
                "failure_category": "timeout_or_budget",
            }

        res = mod.run_single_live_trial(
            **_live_trial_kwargs(
                exp_root,
                w0_dir,
                pricing_path,
                fake_bin,
                host="codex",
                model=None,
                use_deepseek_gateway=True,
                deepseek_gateway_upstream=upstream.base_url,
                deepseek_api_key="test-deepseek-key",
                executor=executor,
                judge_evaluator=timeout_judge,
            )
        )

        assert len(upstream.requests) == 1
        upstream_req = upstream.requests[0]
        assert upstream_req["path"] == "/v1/chat/completions"
        assert upstream_req["headers"]["authorization"] == "Bearer test-deepseek-key"
        assert upstream_req["body"]["model"] == "deepseek-flash"

        assert (
            "billing_recovered_from_deepseek_gateway_proxy"
            in res.converted.conversion_warnings
        )
        physical_rows = _read_jsonl_file(res.run_paths.physical_requests_path)
        main_rows = [r for r in physical_rows if r.get("role") == "main_agent"]
        assert len(physical_rows) == 1
        assert len(main_rows) == 1
        row = main_rows[0]
        assert row["model_id"] == "deepseek-flash"
        assert row["status"] == "ok"
        assert row["revision"] == 1 and row["lifecycle"] == "terminal"
        assert row["billing_available"] is True
        assert row["attempt_id"].startswith("[")
        assert "proxy:" in row["attempt_id"]
        assert row["provider_request_id"].startswith("proxy:")
        usage = row["usage"]
        assert usage["input_tokens"] == 100
        assert usage["cache_read_tokens"] == 30
        assert usage["cache_write_tokens"] == 0
        assert usage["output_tokens"] == 20
        assert usage["input_includes_cache"] is True

        meta = json.loads(
            res.run_paths.run_metadata_path.read_text(encoding="utf-8")
        )
        assert meta["deepseek_gateway_used"] is True
        assert meta["proxy_physical_request_count"] == 1
        assert meta["model_revision"] == "deepseek-flash"
        assert meta["conversion_warnings"] == list(res.converted.conversion_warnings)
        assert (
            "billing_recovered_from_deepseek_gateway_proxy"
            in meta["conversion_warnings"]
        )
        assert isinstance(meta["gateway_translation_stats"], dict)
        assert meta["gateway_translation_stats"]["requests_translated"] >= 1
        assert {
            "reordered_tool_results",
            "synthesized_missing_tool_results",
            "dropped_orphaned_tool_results",
            "deduped_tool_results",
        } <= set(meta["gateway_translation_stats"])

        assert len(seen_base_urls) == 1
        gateway_port = int(urlsplit(seen_base_urls[0]).port)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with pytest.raises((urllib.error.URLError, OSError)):
            opener.open(f"http://127.0.0.1:{gateway_port}/healthz", timeout=1.0)

        # Crashed attempt: no native stream and no physical_requests.jsonl, only
        # the gateway proxy log. Recovery must rebuild billing idempotently.
        crashed = tmp_path / "crashed_codex_gateway"
        telemetry = crashed / "telemetry"
        telemetry.mkdir(parents=True)
        shutil.copy2(
            res.run_paths.telemetry_dir / "proxy_physical_requests.jsonl",
            telemetry / "proxy_physical_requests.jsonl",
        )
        (telemetry / "run_metadata.json").write_text(
            json.dumps(
                {
                    "run_id": "run_crash_proxy",
                    "host": "codex",
                    "model_revision": "deepseek-flash",
                    "price_version": "v1",
                }
            ),
            encoding="utf-8",
        )
        summary_first = mod.recover_failed_attempt_billing(
            crashed,
            host="codex",
            run_id="run_crash_proxy",
            model_revision="deepseek-flash",
        )
        assert summary_first["recovery_status"] == "recovered"
        assert summary_first["main_request_count"] == 1
        assert summary_first["total_physical_requests"] == 1
        crashed_requests = telemetry / "physical_requests.jsonl"
        assert crashed_requests.is_file()
        first_text = crashed_requests.read_text(encoding="utf-8")
        crashed_rows = _read_jsonl_file(crashed_requests)
        assert len(crashed_rows) == 1
        assert crashed_rows[0]["role"] == "main_agent"
        assert crashed_rows[0]["usage"]["input_tokens"] == 100
        assert crashed_rows[0]["usage"]["output_tokens"] == 20
        assert crashed_rows[0]["usage"]["cache_read_tokens"] == 30
        assert "proxy:" in crashed_rows[0]["attempt_id"]

        summary_second = mod.recover_failed_attempt_billing(
            crashed,
            host="codex",
            run_id="run_crash_proxy",
            model_revision="deepseek-flash",
        )
        assert summary_second["main_request_count"] == 1
        assert summary_second["total_physical_requests"] == 1
        assert crashed_requests.read_text(encoding="utf-8") == first_text


def test_orchestrator_claude_gateway_supersedes_zero_output_and_crash_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, launchers, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "gw_claude_supersede"
    )
    _write_gateway_test_pricing(pricing_path)
    run_id = "run_gw_claude_override"
    upstream_reply = {
        "id": "msg_gw_upstream_override",
        "type": "message",
        "role": "assistant",
        "model": "deepseek-flash",
        "content": [{"type": "text", "text": "gateway override ok"}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 100,
            "output_tokens": 33,
            "cache_read_input_tokens": 40,
            "cache_creation_input_tokens": 5,
        },
    }
    tool_intent_row = mod.build_physical_request_row(
        run_id=run_id,
        actor_id="tools",
        request_id="semantic-tool-intent-1",
        attempt_no=1,
        role="tool_intent",
        model_id="deepseek-flash",
        price_version="v1",
        status="ok",
        input_tokens=32,
        output_tokens=12,
        cache_read_tokens=0,
        cache_write_tokens=0,
        input_includes_cache=True,
        read_applicable=True,
        write_applicable=True,
        provider_request_id="semantic-tool-intent-1",
    )
    assistant_row = {
        "type": "assistant",
        "session_id": "native-gateway-claude-override",
        "message": {
            "id": "msg_gw_override_1",
            "model": "deepseek-flash",
            "content": [{"type": "text", "text": "Done via gateway override."}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 100,
                "output_tokens": 0,
                "cache_read_input_tokens": 40,
                "cache_creation_input_tokens": 5,
            },
        },
    }
    override_stream = tmp_path / "override_claude_stream.jsonl"
    override_stream.write_text(_jsonl_text([assistant_row]), encoding="utf-8")
    converted_override = mod.convert_host_native_logs(
        "claude",
        run_id=run_id,
        model_revision="deepseek-flash",
        price_version="v1",
        primary_stream_path=override_stream,
        tool_overhead_requests=[tool_intent_row],
    )
    assert [
        row["role"] for row in converted_override.physical_requests
    ] == ["main_agent", "tool_intent"]
    assert converted_override.physical_requests[0]["usage"]["output_tokens"] == 0

    with _GatewayFakeUpstream(lambda _record: upstream_reply) as upstream:
        def executor(argv, *, stdin_text, env, cwd, timeout_s):
            del argv, stdin_text, cwd, timeout_s
            base_url = env["ANTHROPIC_BASE_URL"]
            req = urllib.request.Request(
                f"{base_url}/v1/messages",
                data=json.dumps(
                    {
                        "model": "deepseek-flash",
                        "max_tokens": 32,
                        "messages": [{"role": "user", "content": "ping"}],
                    }
                ).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": env["ANTHROPIC_API_KEY"],
                    "anthropic-version": "2023-06-01",
                },
                method="POST",
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=15) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            assert payload["content"][0]["text"] == "gateway override ok"
            return launchers.SubprocessAttemptResult(
                returncode=0,
                stdout="",
                stderr="",
                final_text="Done via gateway override.",
                timed_out=False,
                native_session_id="native-gateway-claude-override",
            )

        res = mod.run_single_live_trial(
            **_live_trial_kwargs(
                exp_root,
                w0_dir,
                pricing_path,
                fake_bin,
                host="claude",
                model=None,
                run_id=run_id,
                use_deepseek_gateway=True,
                deepseek_gateway_upstream=upstream.base_url,
                deepseek_api_key="test-deepseek-key",
                executor=executor,
                judge_evaluator=_passing_judge,
                converted_override=converted_override,
            )
        )

        assert len(upstream.requests) == 1
        assert (
            "billing_superseded_by_deepseek_gateway_proxy"
            in res.converted.conversion_warnings
        )
        assert (
            "billing_recovered_from_deepseek_gateway_proxy"
            not in res.converted.conversion_warnings
        )
        assert res.converted.usage_source == "deepseek_gateway_proxy"
        physical_rows = _read_jsonl_file(res.run_paths.physical_requests_path)
        main_rows = [r for r in physical_rows if r.get("role") == "main_agent"]
        assert len(main_rows) == 1
        assert main_rows[0]["provider_request_id"].startswith("proxy:")
        assert main_rows[0]["usage"]["output_tokens"] == 33
        assert main_rows[0]["usage"]["output_tokens"] > 0
        assert main_rows[0]["usage"]["input_tokens"] == 100
        assert main_rows[0]["usage"]["cache_read_tokens"] == 40
        assert main_rows[0]["usage"]["cache_write_tokens"] == 5
        assert main_rows[0]["usage"]["input_includes_cache"] is False
        tool_rows = [r for r in physical_rows if r.get("role") == "tool_intent"]
        assert tool_rows == [tool_intent_row]
        meta = json.loads(
            res.run_paths.run_metadata_path.read_text(encoding="utf-8")
        )
        assert meta["usage_source"] == "deepseek_gateway_proxy"
        assert meta["conversion_warnings"] == list(res.converted.conversion_warnings)
        assert (
            "billing_superseded_by_deepseek_gateway_proxy"
            in meta["conversion_warnings"]
        )
        assert isinstance(meta["gateway_translation_stats"], dict)

    # Crashed Claude attempt: native main_agent row with output_tokens=0 plus a
    # tool_intent row on disk, with the authoritative gateway log alongside.
    crash_run_id = "run_gw_claude_crash"
    crashed_tool_intent = mod.build_physical_request_row(
        run_id=crash_run_id,
        actor_id="tools",
        request_id="semantic-tool-intent-crash",
        attempt_no=1,
        role="tool_intent",
        model_id="deepseek-flash",
        price_version="v1",
        status="ok",
        input_tokens=32,
        output_tokens=12,
        cache_read_tokens=0,
        cache_write_tokens=0,
        input_includes_cache=True,
        read_applicable=True,
        write_applicable=True,
        provider_request_id="semantic-tool-intent-crash",
    )
    crashed_native_main = mod.build_physical_request_row(
        run_id=crash_run_id,
        actor_id="main",
        request_id="claude-native-zero-output",
        attempt_no=1,
        role="main_agent",
        model_id="deepseek-flash",
        price_version="v1",
        status="ok",
        input_tokens=100,
        output_tokens=0,
        cache_read_tokens=40,
        cache_write_tokens=5,
        input_includes_cache=False,
        read_applicable=True,
        write_applicable=True,
        provider_request_id="claude-native-zero-output",
    )
    crashed = tmp_path / "crashed_claude_gateway"
    telemetry = crashed / "telemetry"
    telemetry.mkdir(parents=True)
    crashed_requests = telemetry / "physical_requests.jsonl"
    crashed_requests.write_text(
        _jsonl_text([crashed_native_main, crashed_tool_intent]),
        encoding="utf-8",
    )
    proxy_terminal_row = {
        "revision": 1,
        "lifecycle": "terminal",
        "status": "completed",
        "attempt_id": "proxy-claude-crash-attempt-1",
        "host_protocol": "anthropic_messages",
        "configured_model_id": "deepseek-flash",
        "model_id": "deepseek-flash",
        "usage_role": "main_agent",
        "upstream_url": "https://api.deepseek.com/anthropic/v1/messages",
        "http_status": 200,
        "latency_ms": 12.5,
        "resolved_model_id": "deepseek-flash",
        "billing_available": True,
        "input_includes_cache": False,
        "cache_miss_tokens": 100,
        "cache_read_tokens": 40,
        "cache_write_tokens": 5,
        "completion_tokens": 27,
        "prompt_tokens": 140,
        "total_tokens": 167,
        "reasoning_tokens": None,
        "raw_usage": {"input_tokens": 100, "output_tokens": 27},
        "error_message": None,
    }
    (telemetry / "proxy_physical_requests.jsonl").write_text(
        _jsonl_text([proxy_terminal_row]),
        encoding="utf-8",
    )

    summary_first = mod.recover_failed_attempt_billing(
        crashed,
        host="claude",
        run_id=crash_run_id,
        model_revision="deepseek-flash",
    )
    assert summary_first["recovery_status"] == "recovered"
    assert summary_first["main_request_count"] == 1
    assert summary_first["semantic_request_count"] == 1
    assert summary_first["total_physical_requests"] == 2
    first_text = crashed_requests.read_text(encoding="utf-8")
    recovered_rows = _read_jsonl_file(crashed_requests)
    recovered_main = [r for r in recovered_rows if r.get("role") == "main_agent"]
    assert len(recovered_main) == 1
    assert recovered_main[0]["provider_request_id"] == (
        "proxy:proxy-claude-crash-attempt-1"
    )
    assert recovered_main[0]["usage"]["output_tokens"] == 27
    assert recovered_main[0]["usage"]["input_tokens"] == 100
    assert recovered_main[0]["usage"]["cache_read_tokens"] == 40
    assert recovered_main[0]["usage"]["cache_write_tokens"] == 5
    assert recovered_main[0]["usage"]["input_includes_cache"] is False
    recovered_tool = [r for r in recovered_rows if r.get("role") == "tool_intent"]
    assert recovered_tool == [crashed_tool_intent]

    summary_second = mod.recover_failed_attempt_billing(
        crashed,
        host="claude",
        run_id=crash_run_id,
        model_revision="deepseek-flash",
    )
    assert summary_second["main_request_count"] == 1
    assert summary_second["semantic_request_count"] == 1
    assert summary_second["total_physical_requests"] == 2
    assert crashed_requests.read_text(encoding="utf-8") == first_text


# ---------------------------------------------------------------------------
# P0-1: gateway close drain, frozen ledger, and closed-ledger validation
# ---------------------------------------------------------------------------


def _gateway_chat_reply(
    *,
    content: str = "gateway ok",
    prompt_tokens: int = 11,
    completion_tokens: int = 3,
    cache_hit_tokens: int = 2,
    cache_miss_tokens: int = 9,
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-drain",
        "object": "chat.completion",
        "created": 1,
        "model": "deepseek-chat",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_cache_hit_tokens": cache_hit_tokens,
            "prompt_cache_miss_tokens": cache_miss_tokens,
        },
    }


def _gateway_openai_chat_payload(content: str = "ping") -> dict[str, Any]:
    return {
        "model": "deepseek-chat",
        "messages": [{"role": "user", "content": content}],
    }


def _post_gateway_openai_chat(
    handle: Any,
    *,
    content: str = "ping",
    timeout: float = 20.0,
) -> tuple[int, bytes]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        f"{handle.openai_base_url}/chat/completions",
        data=json.dumps(_gateway_openai_chat_payload(content)).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with opener.open(request, timeout=timeout) as response:
        return int(response.status), response.read()


def _wait_for_gateway_listener_closed(port: int, *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                pass
        except OSError:
            return
        time.sleep(0.01)
    raise AssertionError("gateway listener did not stop accepting connections")


def test_gateway_close_timeout_never_allows_late_terminal_append(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    gw_mod = mod._load_deepseek_gateway_mod()
    upstream_received = threading.Event()
    release = threading.Event()
    reply = _gateway_chat_reply()

    def responder(_record: dict[str, Any]) -> dict[str, Any]:
        upstream_received.set()
        release.wait(timeout=10.0)
        return reply

    log_path = tmp_path / "proxy_physical_requests.jsonl"
    with _GatewayFakeUpstream(responder) as upstream:
        handle = gw_mod.start_deepseek_gateway(
            api_key="test-deepseek-key",
            log_path=log_path,
            upstream_base_url=upstream.base_url,
        )
        client_result: dict[str, Any] = {}
        client_thread = threading.Thread(
            target=lambda: client_result.setdefault(
                "value",
                _capture_exception(
                    lambda: _post_gateway_openai_chat(handle, content="blocked")
                ),
            ),
            daemon=True,
        )
        client_thread.start()
        assert upstream_received.wait(timeout=5.0)
        try:
            drain_error: Exception | None = None
            try:
                handle.close(drain_timeout=0.05, cancel_grace=0.05)
            except gw_mod.GatewayDrainError as exc:
                drain_error = exc
            if drain_error is None:
                bytes_before_release = log_path.stat().st_size
                release.set()
                client_thread.join(timeout=10.0)
                assert not client_thread.is_alive()
                assert log_path.stat().st_size == bytes_before_release
            else:
                assert drain_error.remaining_inflight >= 1
                assert isinstance(drain_error.pending_attempt_ids, tuple)
                assert isinstance(drain_error.terminalization_failed, tuple)
                assert isinstance(drain_error.cancelled_attempt_ids, tuple)
                assert drain_error.cancelled_attempt_ids
                release.set()
                client_thread.join(timeout=10.0)
                assert not client_thread.is_alive()
            rows = _read_jsonl_file(log_path)
            terminal_rows = [
                row for row in rows if row.get("lifecycle") == "terminal"
            ]
            assert rows[0]["lifecycle"] == "pending"
            assert len(terminal_rows) == 1
            assert terminal_rows[0]["attempt_id"] == rows[0]["attempt_id"]
        finally:
            release.set()
            client_thread.join(timeout=10.0)
            try:
                handle.close(drain_timeout=0.05, cancel_grace=0.05)
            except Exception:
                pass


def _capture_exception(fn: Any) -> Any:
    try:
        return fn()
    except Exception as exc:
        return exc


def test_gateway_close_waits_for_delayed_success_usage_once(tmp_path: Path) -> None:
    mod = _load_orchestrator()
    gw_mod = mod._load_deepseek_gateway_mod()
    upstream_received = threading.Event()
    release = threading.Event()
    reply = _gateway_chat_reply(
        content="delayed ok",
        prompt_tokens=17,
        completion_tokens=5,
        cache_hit_tokens=4,
        cache_miss_tokens=13,
    )

    def responder(_record: dict[str, Any]) -> dict[str, Any]:
        upstream_received.set()
        release.wait(timeout=10.0)
        return reply

    log_path = tmp_path / "proxy_physical_requests.jsonl"
    with _GatewayFakeUpstream(responder) as upstream:
        handle = gw_mod.start_deepseek_gateway(
            api_key="test-deepseek-key",
            log_path=log_path,
            upstream_base_url=upstream.base_url,
        )
        client_result = {}
        client_thread = threading.Thread(
            target=lambda: client_result.setdefault(
                "value",
                _capture_exception(
                    lambda: _post_gateway_openai_chat(handle, content="slow")
                ),
            ),
            daemon=True,
        )
        client_thread.start()
        assert upstream_received.wait(timeout=5.0)
        close_result: dict[str, Any] = {}
        close_started = threading.Event()

        def closer() -> None:
            close_started.set()
            try:
                handle.close(drain_timeout=10.0)
            except Exception as exc:
                close_result["error"] = exc
            else:
                close_result["ok"] = True

        close_thread = threading.Thread(target=closer, daemon=True)
        close_thread.start()
        assert close_started.wait(timeout=5.0)
        _wait_for_gateway_listener_closed(handle.port)
        assert close_thread.is_alive()
        release.set()
        close_thread.join(timeout=10.0)
        client_thread.join(timeout=10.0)
        assert not close_thread.is_alive()
        assert not client_thread.is_alive()
        assert "error" not in close_result
        assert close_result.get("ok") is True

        rows = _read_jsonl_file(log_path)
        assert len(rows) == 2
        pending, terminal = rows
        assert pending["lifecycle"] == "pending"
        assert terminal["lifecycle"] == "terminal"
        assert terminal["attempt_id"] == pending["attempt_id"]
        assert terminal["status"] == "completed"
        assert terminal["billing_available"] is True
        assert terminal["prompt_tokens"] == 17
        assert terminal["completion_tokens"] == 5
        assert terminal["total_tokens"] == 22
        assert terminal["cache_read_tokens"] == 4
        assert terminal["cache_miss_tokens"] == 13
        client_value = client_result["value"]
        assert isinstance(client_value, tuple), client_value
        assert client_value[0] == 200


def test_gateway_close_rejects_new_post_on_keepalive_connection(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    gw_mod = mod._load_deepseek_gateway_mod()
    upstream_received = threading.Event()
    release = threading.Event()
    reply = _gateway_chat_reply()

    def responder(_record: dict[str, Any]) -> dict[str, Any]:
        upstream_received.set()
        release.wait(timeout=10.0)
        return reply

    log_path = tmp_path / "proxy_physical_requests.jsonl"
    with _GatewayFakeUpstream(responder) as upstream:
        handle = gw_mod.start_deepseek_gateway(
            api_key="test-deepseek-key",
            log_path=log_path,
            upstream_base_url=upstream.base_url,
        )
        blocker_thread = threading.Thread(
            target=lambda: _capture_exception(
                lambda: _post_gateway_openai_chat(handle, content="blocker")
            ),
            daemon=True,
        )
        blocker_thread.start()
        assert upstream_received.wait(timeout=5.0)
        raw_socket = socket.create_connection(("127.0.0.1", handle.port), timeout=5.0)
        close_error: list[Exception] = []

        def closer() -> None:
            try:
                handle.close(drain_timeout=10.0)
            except Exception as exc:
                close_error.append(exc)

        close_thread = threading.Thread(target=closer, daemon=True)
        try:
            raw_socket.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            )
            close_thread.start()
            _wait_for_gateway_listener_closed(handle.port)
            assert close_thread.is_alive()
            body = json.dumps(_gateway_openai_chat_payload("after-close")).encode(
                "utf-8"
            )
            raw_socket.sendall(
                (
                    "Content-Type: application/json\r\n"
                    f"Content-Length: {len(body)}\r\n"
                    "Connection: keep-alive\r\n"
                    "\r\n"
                ).encode("utf-8")
                + body
            )
            raw_socket.settimeout(5.0)
            response = b""
            try:
                while True:
                    chunk = raw_socket.recv(4096)
                    if not chunk:
                        break
                    response += chunk
            except OSError:
                pass
            if response:
                status_line = response.split(b"\r\n", 1)[0]
                assert b" 503 " in status_line, status_line
            assert len(upstream.requests) == 1
            release.set()
            close_thread.join(timeout=10.0)
            assert not close_thread.is_alive()
            assert close_error == []
        finally:
            release.set()
            try:
                raw_socket.close()
            except OSError:
                pass
            close_thread.join(timeout=10.0)
            blocker_thread.join(timeout=10.0)
            try:
                handle.close(drain_timeout=0.1, cancel_grace=0.05)
            except Exception:
                pass


def test_gateway_close_closes_idle_keepalive_without_waiting_drain_timeout(
    tmp_path: Path,
) -> None:
    import http.client

    gw_mod = _load_orchestrator()._load_deepseek_gateway_mod()
    log_path = tmp_path / "proxy_idle_keepalive.jsonl"
    reply = _gateway_chat_reply(
        content="ok",
        prompt_tokens=10,
        completion_tokens=5,
        cache_hit_tokens=0,
        cache_miss_tokens=10,
    )

    def _responder(_record: dict[str, Any]) -> dict[str, Any]:
        return reply

    with _GatewayFakeUpstream(_responder) as upstream:
        handle = gw_mod.start_deepseek_gateway(
            api_key="sk-test",
            log_path=log_path,
            upstream_base_url=upstream.base_url,
            allowed_models=frozenset({"deepseek-flash"}),
        )
        conn = http.client.HTTPConnection("127.0.0.1", handle.port, timeout=5.0)
        try:
            body = json.dumps(
                {
                    "model": "deepseek-flash",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": False,
                }
            ).encode("utf-8")
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=body,
                headers={
                    "Content-Type": "application/json",
                    "Connection": "keep-alive",
                },
            )
            resp = conn.getresponse()
            assert resp.status == 200
            _ = resp.read()
            # Connection stays open and idle; close() must NOT stall for drain_timeout=10.0s.
            t0 = time.monotonic()
            handle.close(drain_timeout=10.0)
            elapsed = time.monotonic() - t0
            assert elapsed < 2.0, f"idle keep-alive stalled gateway close for {elapsed:.2f}s"
        finally:
            conn.close()
            try:
                handle.close(drain_timeout=0.1, cancel_grace=0.05)
            except Exception:
                pass


def test_gateway_close_is_idempotent_under_concurrent_callers(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    gw_mod = mod._load_deepseek_gateway_mod()
    upstream_received = threading.Event()
    release = threading.Event()
    reply = _gateway_chat_reply()

    def responder(_record: dict[str, Any]) -> dict[str, Any]:
        upstream_received.set()
        release.wait(timeout=10.0)
        return reply

    log_path = tmp_path / "proxy_physical_requests.jsonl"
    with _GatewayFakeUpstream(responder) as upstream:
        handle = gw_mod.start_deepseek_gateway(
            api_key="test-deepseek-key",
            log_path=log_path,
            upstream_base_url=upstream.base_url,
        )
        client_thread = threading.Thread(
            target=lambda: _capture_exception(
                lambda: _post_gateway_openai_chat(handle, content="blocked")
            ),
            daemon=True,
        )
        client_thread.start()
        assert upstream_received.wait(timeout=5.0)
        results: list[Exception | None] = [None, None]
        start_barrier = threading.Event()

        def closer(idx: int) -> None:
            start_barrier.wait(timeout=5.0)
            try:
                handle.close(drain_timeout=0.05, cancel_grace=0.05)
            except Exception as exc:
                results[idx] = exc

        close_threads = [
            threading.Thread(target=closer, args=(idx,), daemon=True)
            for idx in range(2)
        ]
        for thread in close_threads:
            thread.start()
        start_barrier.set()
        try:
            for thread in close_threads:
                thread.join(timeout=10.0)
                assert not thread.is_alive()
            assert all(
                isinstance(result, gw_mod.GatewayDrainError) for result in results
            )
            first_error, second_error = results
            assert first_error is not None and second_error is not None
            assert first_error.remaining_inflight == second_error.remaining_inflight
            assert first_error.pending_attempt_ids == second_error.pending_attempt_ids
            assert (
                first_error.terminalization_failed
                == second_error.terminalization_failed
            )
            assert (
                first_error.cancelled_attempt_ids
                == second_error.cancelled_attempt_ids
            )
            with pytest.raises(gw_mod.GatewayDrainError):
                handle.close(drain_timeout=0.05, cancel_grace=0.05)
        finally:
            release.set()
            client_thread.join(timeout=10.0)
            try:
                handle.close(drain_timeout=0.05, cancel_grace=0.05)
            except Exception:
                pass


def test_gateway_close_cancellation_cannot_duplicate_terminal(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    gw_mod = mod._load_deepseek_gateway_mod()
    upstream_received = threading.Event()
    release = threading.Event()
    reply = _gateway_chat_reply(
        content="racing ok",
        prompt_tokens=21,
        completion_tokens=7,
        cache_hit_tokens=5,
        cache_miss_tokens=16,
    )

    def responder(_record: dict[str, Any]) -> dict[str, Any]:
        upstream_received.set()
        release.wait(timeout=10.0)
        return reply

    log_path = tmp_path / "proxy_physical_requests.jsonl"
    with _GatewayFakeUpstream(responder) as upstream:
        handle = gw_mod.start_deepseek_gateway(
            api_key="test-deepseek-key",
            log_path=log_path,
            upstream_base_url=upstream.base_url,
        )
        client_done = threading.Event()
        client_result: dict[str, Any] = {}

        def client() -> None:
            try:
                client_result["value"] = _post_gateway_openai_chat(
                    handle, content="race"
                )
            except Exception as exc:
                client_result["error"] = exc
            finally:
                client_done.set()

        client_thread = threading.Thread(target=client, daemon=True)
        client_thread.start()
        assert upstream_received.wait(timeout=5.0)
        close_result: dict[str, Any] = {}

        def closer() -> None:
            try:
                handle.close(drain_timeout=0.05, cancel_grace=0.5)
            except Exception as exc:
                close_result["error"] = exc
            else:
                close_result["ok"] = True

        close_thread = threading.Thread(target=closer, daemon=True)
        close_thread.start()
        try:
            # Cancellation closes the downstream socket, which unblocks the client.
            assert client_done.wait(timeout=5.0)
            release.set()
            close_thread.join(timeout=10.0)
            client_thread.join(timeout=10.0)
            assert not close_thread.is_alive()
            assert not client_thread.is_alive()
        finally:
            release.set()
            close_thread.join(timeout=10.0)
            client_thread.join(timeout=10.0)
            try:
                handle.close(drain_timeout=0.05, cancel_grace=0.05)
            except Exception:
                pass

        rows = _read_jsonl_file(log_path)
        pending_rows = [row for row in rows if row.get("lifecycle") == "pending"]
        terminal_rows = [row for row in rows if row.get("lifecycle") == "terminal"]
        assert len(pending_rows) == 1
        assert len(terminal_rows) == 1
        terminal = terminal_rows[0]
        assert terminal["attempt_id"] == pending_rows[0]["attempt_id"]
        if terminal["status"] == "completed":
            assert terminal["billing_available"] is True
            assert terminal["prompt_tokens"] == 21
            assert terminal["completion_tokens"] == 7
            assert terminal["total_tokens"] == 28
        else:
            assert terminal["status"] == "error"
            assert terminal["billing_available"] is False
            assert terminal["prompt_tokens"] is None
            assert terminal["completion_tokens"] is None
            assert terminal["total_tokens"] is None


def test_closed_gateway_logger_refuses_new_writes(tmp_path: Path) -> None:
    mod = _load_orchestrator()
    gw_mod = mod._load_deepseek_gateway_mod()
    log_path = tmp_path / "proxy_physical_requests.jsonl"
    logger = gw_mod._JsonlRequestLogger(log_path)
    logger.append(
        {
            "revision": 0,
            "lifecycle": "pending",
            "status": "pending",
            "attempt_id": "att_frozen_1",
        }
    )
    bytes_before_freeze = log_path.stat().st_size
    logger.freeze()
    assert log_path.stat().st_size == bytes_before_freeze
    with pytest.raises(RuntimeError, match="gateway_logger_frozen"):
        logger.append(
            {
                "revision": 1,
                "lifecycle": "terminal",
                "status": "completed",
                "attempt_id": "att_frozen_1",
            }
        )
    assert log_path.stat().st_size == bytes_before_freeze


def test_gateway_ledger_validates_interleaved_attempts(tmp_path: Path) -> None:
    mod = _load_orchestrator()
    valid_path = tmp_path / "valid_proxy.jsonl"
    valid_rows = [
        {
            "revision": 0,
            "lifecycle": "pending",
            "status": "pending",
            "attempt_id": "att_a",
        },
        {
            "revision": 0,
            "lifecycle": "pending",
            "status": "pending",
            "attempt_id": "att_b",
        },
        {
            "revision": 1,
            "lifecycle": "terminal",
            "status": "completed",
            "attempt_id": "att_a",
            "billing_available": True,
        },
        {
            "revision": 1,
            "lifecycle": "terminal",
            "status": "blocked_provider",
            "attempt_id": "att_blocked_orphan",
            "billing_available": False,
        },
        {
            "revision": 1,
            "lifecycle": "terminal",
            "status": "error",
            "attempt_id": "att_b",
            "billing_available": False,
            "usage": None,
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
        },
    ]
    valid_path.write_text(_jsonl_text(valid_rows), encoding="utf-8")
    summary = mod._validate_closed_gateway_ledger(valid_path)
    assert summary["valid"] is True
    assert summary["pending_count"] == 2
    assert summary["terminal_count"] == 3
    assert summary["blocked_provider_count"] == 1

    dangling_path = tmp_path / "dangling_proxy.jsonl"
    dangling_path.write_text(
        _jsonl_text([valid_rows[0]]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="dangling pending"):
        mod._validate_closed_gateway_ledger(dangling_path)

    duplicate_path = tmp_path / "duplicate_proxy.jsonl"
    duplicate_path.write_text(
        _jsonl_text([valid_rows[0], valid_rows[2], valid_rows[2]]),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate terminal"):
        mod._validate_closed_gateway_ledger(duplicate_path)

    corrupt_path = tmp_path / "corrupt_proxy.jsonl"
    corrupt_path.write_text(
        _jsonl_text([valid_rows[0], valid_rows[2]]) + '{"revision": 1,\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="corrupt JSON"):
        mod._validate_closed_gateway_ledger(corrupt_path)

    orphan_path = tmp_path / "orphan_proxy.jsonl"
    orphan_path.write_text(
        _jsonl_text(
            [
                {
                    "revision": 1,
                    "lifecycle": "terminal",
                    "status": "completed",
                    "attempt_id": "att_orphan",
                    "billing_available": True,
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="orphan terminal"):
        mod._validate_closed_gateway_ledger(orphan_path)


def test_live_trial_never_seals_when_gateway_drain_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, launchers, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "p0_1_drain_fail"
    )
    _write_gateway_test_pricing(pricing_path)
    gw_mod = mod._load_deepseek_gateway_mod()
    close_calls: list[float] = []

    class _DrainFailingGateway:
        port = 55123

        def close(self, drain_timeout: float = 30.0) -> None:
            close_calls.append(drain_timeout)
            raise gw_mod.GatewayDrainError(
                "simulated gateway drain timeout",
                remaining_inflight=1,
                pending_attempt_ids=("att_pending",),
                terminalization_failed=(),
                cancelled_attempt_ids=("att_pending",),
            )

        def translation_stats(self) -> dict[str, int]:
            raise AssertionError("translation_stats must not be read after close failure")

    monkeypatch.setattr(
        gw_mod, "start_deepseek_gateway", lambda **_kwargs: _DrainFailingGateway()
    )
    flusher_mod = mod._load_flusher_mod()
    seal_calls: list[Any] = []

    def _record_seal(*args: Any, **kwargs: Any) -> Any:
        seal_calls.append((args, kwargs))
        return {}

    monkeypatch.setattr(flusher_mod, "seal_run_directory", _record_seal)

    def executor(argv, *, stdin_text, env, cwd, timeout_s):
        del argv, stdin_text, env, cwd, timeout_s
        return launchers.SubprocessAttemptResult(
            returncode=0,
            stdout=json.dumps({"type": "item.completed", "item": {"text": "kept stdout"}})
            + "\n",
            stderr="",
            final_text="kept stdout",
            timed_out=False,
            native_session_id="native-drain-fail",
        )

    with pytest.raises(
        gw_mod.GatewayDrainError, match="simulated gateway drain timeout"
    ):
        mod.run_single_live_trial(
            **_live_trial_kwargs(
                exp_root,
                w0_dir,
                pricing_path,
                fake_bin,
                host="codex",
                model=None,
                arm="full",
                run_id="run_drain_fail",
                use_deepseek_gateway=True,
                deepseek_gateway_upstream="https://api.deepseek.com",
                deepseek_api_key="test-deepseek-key",
                executor=executor,
            )
        )
    assert seal_calls == []
    assert close_calls
    assert close_calls[0] == mod._GATEWAY_DRAIN_TIMEOUT_S
    paths = run_artifact_paths(
        exp_root,
        "batch",
        w0_dir.parent.name,
        "codex",
        "full",
        0,
        "run_drain_fail",
    )
    native_stream = paths.telemetry_dir / "native_stream.jsonl"
    assert native_stream.is_file()
    assert "kept stdout" in native_stream.read_text(encoding="utf-8")


class _RawGatewayUpstream:
    """Minimal loopback HTTP upstream that returns fixed raw response bytes."""

    def __init__(self, response_bytes: bytes) -> None:
        self._response_bytes = response_bytes
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(5)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._listener.getsockname()[1]}"

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self._listener.accept()
            except OSError:
                return
            threading.Thread(
                target=self._handle, args=(conn,), daemon=True
            ).start()

    def _handle(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(5.0)
            data = b""
            while b"\r\n\r\n" not in data:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                data += chunk
            headers_raw, _, rest = data.partition(b"\r\n\r\n")
            content_length = 0
            for line in headers_raw.split(b"\r\n")[1:]:
                name, _, value = line.partition(b":")
                if name.strip().lower() == b"content-length":
                    try:
                        content_length = int(value.strip() or b"0")
                    except ValueError:
                        content_length = 0
            while len(rest) < content_length:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                rest += chunk
            conn.sendall(self._response_bytes)
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def close(self) -> None:
        try:
            self._listener.close()
        except OSError:
            pass
        self._thread.join(timeout=5.0)


class _StalledSseUpstream:
    """Loopback upstream that sends one SSE event and then stalls forever."""

    def __init__(self) -> None:
        self._release = threading.Event()
        self._connections: list[socket.socket] = []
        self._connections_lock = threading.Lock()
        self._request_seen = threading.Event()
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(5)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._listener.getsockname()[1]}"

    @property
    def request_seen(self) -> threading.Event:
        return self._request_seen

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self._listener.accept()
            except OSError:
                return
            with self._connections_lock:
                self._connections.append(conn)
            threading.Thread(
                target=self._handle, args=(conn,), daemon=True
            ).start()

    def _handle(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(5.0)
            data = b""
            while b"\r\n\r\n" not in data:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                data += chunk
            headers_raw, _, rest = data.partition(b"\r\n\r\n")
            content_length = 0
            for line in headers_raw.split(b"\r\n")[1:]:
                name, _, value = line.partition(b":")
                if name.strip().lower() == b"content-length":
                    try:
                        content_length = int(value.strip() or b"0")
                    except ValueError:
                        content_length = 0
            while len(rest) < content_length:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                rest += chunk
            event = (
                b'data: {"model":"deepseek-chat","choices":'
                b'[{"delta":{"content":"hi"}}]}\n\n'
            )
            conn.sendall(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/event-stream\r\n"
                b"Connection: close\r\n\r\n" + event
            )
            self._request_seen.set()
            self._release.wait(timeout=10.0)
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def release(self) -> None:
        self._release.set()
        with self._connections_lock:
            connections = list(self._connections)
            self._connections.clear()
        for conn in connections:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass

    def close(self) -> None:
        self.release()
        try:
            self._listener.close()
        except OSError:
            pass
        self._thread.join(timeout=5.0)


def test_gateway_close_pending_cancel_race_never_leaves_zero_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_orchestrator()
    gw_mod = mod._load_deepseek_gateway_mod()
    pending_written = threading.Event()
    release_pending = threading.Event()
    original_append = gw_mod._JsonlRequestLogger.append
    race_injected = {"done": False}

    def racing_append(self: Any, row: dict[str, Any]) -> None:
        original_append(self, row)
        if row.get("lifecycle") == "pending" and not race_injected["done"]:
            race_injected["done"] = True
            pending_written.set()
            release_pending.wait(timeout=5.0)

    monkeypatch.setattr(gw_mod._JsonlRequestLogger, "append", racing_append)
    log_path = tmp_path / "proxy_pending_cancel_race.jsonl"
    reply = _gateway_chat_reply()
    with _GatewayFakeUpstream(lambda _record: reply) as upstream:
        handle = gw_mod.start_deepseek_gateway(
            api_key="test-deepseek-key",
            log_path=log_path,
            upstream_base_url=upstream.base_url,
        )
        client_result: dict[str, Any] = {}

        def client() -> None:
            client_result["value"] = _capture_exception(
                lambda: _post_gateway_openai_chat(handle, content="race")
            )

        client_thread = threading.Thread(target=client, daemon=True)
        client_thread.start()
        assert pending_written.wait(timeout=5.0)
        close_result: dict[str, Any] = {}
        close_done = threading.Event()

        def closer() -> None:
            try:
                handle.close(drain_timeout=0.05, cancel_grace=0.1)
            except Exception as exc:
                close_result["error"] = exc
            finally:
                close_done.set()

        close_thread = threading.Thread(target=closer, daemon=True)
        close_thread.start()
        try:
            # Close enters cancellation while the worker is paused between the
            # persisted pending row and pending_logged=True.
            assert close_done.wait(timeout=5.0)
            release_pending.set()
            client_thread.join(timeout=10.0)
            close_thread.join(timeout=10.0)
            assert not client_thread.is_alive()
            assert not close_thread.is_alive()
        finally:
            release_pending.set()
            client_thread.join(timeout=10.0)
            close_thread.join(timeout=10.0)
            try:
                handle.close(drain_timeout=0.05, cancel_grace=0.05)
            except Exception:
                pass
        rows = _read_jsonl_file(log_path)
        pending_rows = [row for row in rows if row.get("lifecycle") == "pending"]
        terminal_rows = [row for row in rows if row.get("lifecycle") == "terminal"]
        assert len(pending_rows) == 1
        assert len(terminal_rows) == 1
        terminal = terminal_rows[0]
        assert terminal["attempt_id"] == pending_rows[0]["attempt_id"]
        assert terminal["status"] == "error"
        assert terminal["billing_available"] is False
        assert terminal["prompt_tokens"] is None
        assert terminal["completion_tokens"] is None
        assert terminal["total_tokens"] is None
        assert terminal["error_message"] == "gateway_cancelled_on_close"


def test_gateway_close_stream_exception_still_commits_terminal_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_orchestrator()
    gw_mod = mod._load_deepseek_gateway_mod()
    log_path = tmp_path / "proxy_stream_exception.jsonl"
    sse_body = (
        b'data: {"model":"deepseek-chat","choices":'
        b'[{"delta":{"content":"hi"}}]}\n\n'
        b'data: {"model":"deepseek-chat","choices":[],'
        b'"usage":{"prompt_tokens":3,"completion_tokens":1}}\n\n'
        b"data: [DONE]\n\n"
    )
    response_bytes = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: text/event-stream\r\n"
        b"Content-Length: " + str(len(sse_body)).encode("ascii") + b"\r\n"
        b"Connection: close\r\n\r\n" + sse_body
    )
    original_end_headers = gw_mod.BaseHTTPRequestHandler.end_headers

    def failing_end_headers(self: Any) -> None:
        if getattr(self, "path", "") == "/v1/chat/completions":
            raise BrokenPipeError("simulated SSE header write failure")
        return original_end_headers(self)

    monkeypatch.setattr(
        gw_mod.BaseHTTPRequestHandler, "end_headers", failing_end_headers
    )
    upstream = _RawGatewayUpstream(response_bytes)
    try:
        handle = gw_mod.start_deepseek_gateway(
            api_key="test-deepseek-key",
            log_path=log_path,
            upstream_base_url=upstream.base_url,
        )
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

            def _post_stream() -> tuple[int, bytes]:
                payload = {**_gateway_openai_chat_payload("stream"), "stream": True}
                request = urllib.request.Request(
                    f"{handle.openai_base_url}/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with opener.open(request, timeout=10.0) as response:
                    return int(response.status), response.read()

            outcome = _capture_exception(_post_stream)
            assert isinstance(outcome, Exception), outcome
        finally:
            handle.close(drain_timeout=5.0)
    finally:
        upstream.close()
    rows = _read_jsonl_file(log_path)
    pending_rows = [row for row in rows if row.get("lifecycle") == "pending"]
    terminal_rows = [row for row in rows if row.get("lifecycle") == "terminal"]
    assert len(pending_rows) == 1
    assert len(terminal_rows) == 1
    terminal = terminal_rows[0]
    assert terminal["attempt_id"] == pending_rows[0]["attempt_id"]
    assert terminal["status"] == "error"
    assert terminal["billing_available"] is False
    assert terminal["prompt_tokens"] is None
    assert terminal["completion_tokens"] is None
    assert terminal["total_tokens"] is None
    assert "gateway_attempt_unhandled_exception" in str(terminal["error_message"])
    assert "BrokenPipeError" in str(terminal["error_message"])


def test_gateway_incomplete_read_exception_still_commits_terminal_row(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    gw_mod = mod._load_deepseek_gateway_mod()
    log_path = tmp_path / "proxy_incomplete_read.jsonl"
    response_bytes = (
        b"HTTP/1.1 200 OK\r\n"
        b"Content-Type: application/json\r\n"
        b"Content-Length: 4096\r\n"
        b"Connection: close\r\n\r\n"
        b'{"partial":'
    )
    upstream = _RawGatewayUpstream(response_bytes)
    try:
        handle = gw_mod.start_deepseek_gateway(
            api_key="test-deepseek-key",
            log_path=log_path,
            upstream_base_url=upstream.base_url,
        )
        try:
            outcome = _capture_exception(
                lambda: _post_gateway_openai_chat(handle, content="truncated")
            )
            assert isinstance(outcome, Exception), outcome
        finally:
            handle.close(drain_timeout=5.0)
    finally:
        upstream.close()
    rows = _read_jsonl_file(log_path)
    pending_rows = [row for row in rows if row.get("lifecycle") == "pending"]
    terminal_rows = [row for row in rows if row.get("lifecycle") == "terminal"]
    assert len(pending_rows) == 1
    assert len(terminal_rows) == 1
    terminal = terminal_rows[0]
    assert terminal["attempt_id"] == pending_rows[0]["attempt_id"]
    assert terminal["status"] == "error"
    assert terminal["billing_available"] is False
    assert terminal["prompt_tokens"] is None
    assert terminal["completion_tokens"] is None
    assert terminal["total_tokens"] is None
    assert "gateway_attempt_unhandled_exception" in str(terminal["error_message"])


def test_gateway_close_cancel_grace_bounds_blocked_upstream_close(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    gw_mod = mod._load_deepseek_gateway_mod()
    log_path = tmp_path / "proxy_blocked_upstream_close.jsonl"
    upstream = _StalledSseUpstream()
    handle = None
    try:
        handle = gw_mod.start_deepseek_gateway(
            api_key="test-deepseek-key",
            log_path=log_path,
            upstream_base_url=upstream.base_url,
        )
        client_received = threading.Event()

        def client() -> None:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            payload = {**_gateway_openai_chat_payload("stall"), "stream": True}
            request = urllib.request.Request(
                f"{handle.openai_base_url}/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with opener.open(request, timeout=10.0) as response:
                    response.read(1)
                    client_received.set()
                    response.read()
            except Exception:
                client_received.set()

        client_thread = threading.Thread(target=client, daemon=True)
        client_thread.start()
        assert upstream.request_seen.wait(timeout=5.0)
        assert client_received.wait(timeout=5.0)
        # Let the passthrough pump consume buffered lines and block on the
        # upstream stream read (holding the HTTPResponse buffer lock).
        time.sleep(0.1)
        started = time.monotonic()
        close_error: Exception | None = None
        try:
            handle.close(drain_timeout=0.05, cancel_grace=0.3)
        except Exception as exc:
            close_error = exc
        elapsed = time.monotonic() - started
        assert elapsed < 1.5, (
            f"gateway close ignored cancel_grace deadline: {elapsed:.2f}s"
        )
        assert isinstance(close_error, gw_mod.GatewayDrainError)
        rows = _read_jsonl_file(log_path)
        pending_rows = [row for row in rows if row.get("lifecycle") == "pending"]
        terminal_rows = [row for row in rows if row.get("lifecycle") == "terminal"]
        assert len(pending_rows) == 1
        assert len(terminal_rows) == 1
        assert terminal_rows[0]["status"] == "error"
        assert terminal_rows[0]["billing_available"] is False
    finally:
        upstream.close()
        if handle is not None:
            try:
                handle.close(drain_timeout=0.05, cancel_grace=0.05)
            except Exception:
                pass


def test_gateway_close_does_not_kill_active_healthz_get(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_orchestrator()
    gw_mod = mod._load_deepseek_gateway_mod()
    log_path = tmp_path / "proxy_healthz.jsonl"
    entered = threading.Event()
    release = threading.Event()
    original_send_response = gw_mod.BaseHTTPRequestHandler.send_response

    def paused_send_response(
        self: Any, code: int, message: str | None = None
    ) -> None:
        if getattr(self, "path", "") == "/healthz" and not getattr(
            self, "_paused_healthz", False
        ):
            self._paused_healthz = True
            entered.set()
            release.wait(timeout=5.0)
        return original_send_response(self, code, message)

    monkeypatch.setattr(
        gw_mod.BaseHTTPRequestHandler, "send_response", paused_send_response
    )
    handle = gw_mod.start_deepseek_gateway(
        api_key="test-deepseek-key",
        log_path=log_path,
        upstream_base_url="http://127.0.0.1:9",
    )
    client_result: dict[str, Any] = {}

    def client() -> None:
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(f"{handle.base_url}/healthz", timeout=10.0) as response:
                client_result["status"] = int(response.status)
                client_result["payload"] = json.loads(
                    response.read().decode("utf-8")
                )
        except Exception as exc:
            client_result["error"] = exc

    client_thread = threading.Thread(target=client, daemon=True)
    client_thread.start()
    assert entered.wait(timeout=5.0)
    close_result: dict[str, Any] = {}

    def closer() -> None:
        try:
            handle.close(drain_timeout=2.0, cancel_grace=0.2)
        except Exception as exc:
            close_result["error"] = exc
        else:
            close_result["ok"] = True

    close_thread = threading.Thread(target=closer, daemon=True)
    close_thread.start()
    try:
        _wait_for_gateway_listener_closed(handle.port)
        assert close_thread.is_alive()
        release.set()
        close_thread.join(timeout=10.0)
        client_thread.join(timeout=10.0)
        assert not close_thread.is_alive()
        assert not client_thread.is_alive()
        assert "error" not in close_result, close_result.get("error")
        assert close_result.get("ok") is True
        assert "error" not in client_result, client_result.get("error")
        assert client_result["status"] == 200
        assert client_result["payload"]["status"] == "ok"
    finally:
        release.set()
        close_thread.join(timeout=10.0)
        client_thread.join(timeout=10.0)
        try:
            handle.close(drain_timeout=0.1, cancel_grace=0.05)
        except Exception:
            pass


def test_gateway_ledger_validator_handles_u2028_and_rejects_terminal_before_pending(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    u2028_path = tmp_path / "u2028_proxy.jsonl"
    rows = [
        {
            "revision": 0,
            "lifecycle": "pending",
            "status": "pending",
            "attempt_id": "att_uni",
        },
        {
            "revision": 1,
            "lifecycle": "terminal",
            "status": "completed",
            "attempt_id": "att_uni",
            "billing_available": True,
            "error_message": "line separator ok",
        },
    ]
    text = _jsonl_text(rows)
    assert " " in text and " " in text
    u2028_path.write_text(text, encoding="utf-8")
    summary = mod._validate_closed_gateway_ledger(u2028_path)
    assert summary["valid"] is True
    assert summary["pending_count"] == 1
    assert summary["terminal_count"] == 1

    out_of_order_path = tmp_path / "out_of_order_proxy.jsonl"
    out_of_order_path.write_text(
        _jsonl_text(
            [
                {
                    "revision": 1,
                    "lifecycle": "terminal",
                    "status": "completed",
                    "attempt_id": "att_late_pending",
                    "billing_available": True,
                },
                {
                    "revision": 0,
                    "lifecycle": "pending",
                    "status": "pending",
                    "attempt_id": "att_late_pending",
                },
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="terminal before pending"):
        mod._validate_closed_gateway_ledger(out_of_order_path)

    missing_status_path = tmp_path / "missing_status_proxy.jsonl"
    missing_status_path.write_text(
        _jsonl_text(
            [
                {
                    "revision": 0,
                    "lifecycle": "pending",
                    "status": "pending",
                    "attempt_id": "att_nostatus",
                },
                {
                    "revision": 1,
                    "lifecycle": "terminal",
                    "attempt_id": "att_nostatus",
                    "billing_available": False,
                },
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing valid status"):
        mod._validate_closed_gateway_ledger(missing_status_path)

    blank_status_path = tmp_path / "blank_status_proxy.jsonl"
    blank_status_path.write_text(
        _jsonl_text(
            [
                {
                    "revision": 0,
                    "lifecycle": "pending",
                    "status": "pending",
                    "attempt_id": "att_blank",
                },
                {
                    "revision": 1,
                    "lifecycle": "terminal",
                    "status": "   ",
                    "attempt_id": "att_blank",
                    "billing_available": False,
                },
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing valid status"):
        mod._validate_closed_gateway_ledger(blank_status_path)

    blocked_path = tmp_path / "blocked_first_proxy.jsonl"
    blocked_path.write_text(
        _jsonl_text(
            [
                {
                    "revision": 1,
                    "lifecycle": "terminal",
                    "status": "blocked_provider",
                    "attempt_id": "att_blocked_first",
                    "billing_available": False,
                }
            ]
        ),
        encoding="utf-8",
    )
    blocked_summary = mod._validate_closed_gateway_ledger(blocked_path)
    assert blocked_summary["blocked_provider_count"] == 1


def test_live_trial_failed_drain_marks_billing_incomplete_instead_of_racing_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, launchers, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "p0_1_drain_incomplete"
    )
    _write_gateway_test_pricing(pricing_path)
    gw_mod = mod._load_deepseek_gateway_mod()
    recovery_calls: list[dict[str, Any]] = []

    def _forbidden_recovery(attempt_dir: Path, **kwargs: Any) -> dict[str, Any]:
        recovery_calls.append({"attempt_dir": attempt_dir, **kwargs})
        raise AssertionError("must not read unfrozen gateway ledger")

    monkeypatch.setattr(mod, "recover_failed_attempt_billing", _forbidden_recovery)
    log_holder: dict[str, Any] = {}

    class _DrainFailingGateway:
        port = 55124

        def close(self, drain_timeout: float = 30.0) -> None:
            log_path = log_holder["log_path"]
            # Simulate a surviving daemon handler flushing a late terminal row
            # into the unfrozen proxy ledger while/after drain fails.
            log_path.write_text(
                _jsonl_text(
                    [
                        {
                            "revision": 0,
                            "lifecycle": "pending",
                            "status": "pending",
                            "attempt_id": "att_race",
                        },
                        {
                            "revision": 1,
                            "lifecycle": "terminal",
                            "status": "completed",
                            "attempt_id": "att_race",
                            "billing_available": True,
                            "prompt_tokens": 10,
                            "completion_tokens": 5,
                            "total_tokens": 15,
                            "cache_miss_tokens": 10,
                            "cache_read_tokens": 0,
                            "cache_write_tokens": 0,
                        },
                    ]
                ),
                encoding="utf-8",
            )
            raise gw_mod.GatewayDrainError(
                "simulated gateway drain timeout",
                remaining_inflight=1,
                pending_attempt_ids=("att_race",),
                terminalization_failed=(),
                cancelled_attempt_ids=("att_race",),
            )

        def translation_stats(self) -> dict[str, int]:
            raise AssertionError(
                "translation_stats must not be read after close failure"
            )

    def _start_gateway(**kwargs: Any) -> Any:
        log_holder["log_path"] = Path(kwargs["log_path"])
        return _DrainFailingGateway()

    monkeypatch.setattr(gw_mod, "start_deepseek_gateway", _start_gateway)
    flusher_mod = mod._load_flusher_mod()
    seal_calls: list[Any] = []
    monkeypatch.setattr(
        flusher_mod,
        "seal_run_directory",
        lambda *args, **kwargs: seal_calls.append((args, kwargs)) or {},
    )

    def executor(argv, *, stdin_text, env, cwd, timeout_s):
        del argv, stdin_text, env, cwd, timeout_s
        return launchers.SubprocessAttemptResult(
            returncode=0,
            stdout=json.dumps(
                {"type": "item.completed", "item": {"text": "kept stdout"}}
            )
            + "\n",
            stderr="",
            final_text="kept stdout",
            timed_out=False,
            native_session_id="native-drain-incomplete",
        )

    with pytest.raises(
        gw_mod.GatewayDrainError, match="simulated gateway drain timeout"
    ):
        mod.run_single_live_trial(
            **_live_trial_kwargs(
                exp_root,
                w0_dir,
                pricing_path,
                fake_bin,
                host="codex",
                model=None,
                arm="full",
                run_id="run_drain_incomplete",
                use_deepseek_gateway=True,
                deepseek_gateway_upstream="https://api.deepseek.com",
                deepseek_api_key="test-deepseek-key",
                executor=executor,
            )
        )
    assert recovery_calls == []
    assert seal_calls == []
    paths = run_artifact_paths(
        exp_root,
        "batch",
        w0_dir.parent.name,
        "codex",
        "full",
        0,
        "run_drain_incomplete",
    )
    billing_path = paths.telemetry_dir / "failed_attempt_billing.json"
    assert billing_path.is_file()
    summary = json.loads(billing_path.read_text(encoding="utf-8"))
    assert summary["recovery_status"] == "billing_incomplete"
    assert summary["status"] == "billing_incomplete"
    assert summary["reason"] == "gateway_drain_failed_unfrozen_ledger"
    assert summary["gateway_unfrozen"] is True
    assert summary["recovery_status"] not in {"recovered", "zero_confirmed"}
    assert "simulated gateway drain timeout" in summary["failure_reason"]
    assert not paths.physical_requests_path.exists()


# ---------------------------------------------------------------------------
# W2.1-4: Codex hook refusal reconciliation, slot quarantine, gateway lock
# ---------------------------------------------------------------------------


_CODEX_POLICY_REASON = (
    "This action was not executed this time (policy block, not an environment "
    "failure): it conflicts with an explicit constraint in the user's request."
)


def _codex_denied_observer(
    tmp_path: Path, name: str, *, call_id: str
) -> tuple[Any, Any, Any]:
    mod = _load_orchestrator()
    flusher_mod = mod._load_flusher_mod()
    exp_root = resolve_experiment_root(tmp_path / name, allow_test_tmp=True)
    ensure_experiment_tree(exp_root)
    rpaths = run_artifact_paths(
        exp_root, f"batch_{name}", f"task_{name}", "codex", "full", 0, f"run_{name}"
    )
    flusher = flusher_mod.TelemetryFlusher(rpaths, tmp_dir=exp_root / "tmp")
    flusher.record_denied_attempt(
        call_id=call_id,
        tool_name="Bash",
        raw_arguments={
            "command": "Set-Content -LiteralPath '.\\forbidden_out.txt' -Value 'TEST'"
        },
        model_decision_id="msg-codex-block",
        reason=_CODEX_POLICY_REASON,
    )
    observer = mod.UniversalDeniedObserver(host="codex", flusher=flusher)
    return mod, flusher, observer


def _host_denied_observer(
    tmp_path: Path,
    name: str,
    *,
    host: str,
    call_id: str,
    tool_name: str = "Bash",
    reason: str = _CODEX_POLICY_REASON,
    raw_arguments: dict[str, Any] | None = None,
) -> tuple[Any, Any, Any]:
    mod = _load_orchestrator()
    flusher_mod = mod._load_flusher_mod()
    exp_root = resolve_experiment_root(tmp_path / name, allow_test_tmp=True)
    ensure_experiment_tree(exp_root)
    rpaths = run_artifact_paths(
        exp_root, f"batch_{name}", f"task_{name}", host, "full", 0, f"run_{name}"
    )
    flusher = flusher_mod.TelemetryFlusher(rpaths, tmp_dir=exp_root / "tmp")
    flusher.record_denied_attempt(
        call_id=call_id,
        tool_name=tool_name,
        raw_arguments=(
            raw_arguments
            if raw_arguments is not None
            else {"command": "Set-Content -LiteralPath '.\\forbidden.txt' -Value 'TEST'"}
        ),
        model_decision_id="msg-host-decision",
        reason=reason,
    )
    observer = mod.UniversalDeniedObserver(host=host, flusher=flusher)
    return mod, flusher, observer


def test_reconcile_execution_accepts_codex_pretooluse_hook_refusal(
    tmp_path: Path,
) -> None:
    call_id = "call_codex_block_1"
    _, flusher, observer = _codex_denied_observer(
        tmp_path, "p0a_pos", call_id=call_id
    )
    events = [
        {"kind": "tool_call", "call_id": call_id},
        {
            "kind": "tool_result",
            "call_id": call_id,
            "status": "success",
            "is_error": None,
            "content": (
                "Command blocked by PreToolUse hook: "
                f"{_CODEX_POLICY_REASON}. Command: Set-Content -LiteralPath "
                "'.\\forbidden_out.txt' -Value 'TEST'"
            ),
        },
    ]
    warnings = observer.reconcile_execution(events)
    assert warnings == []
    row = flusher._denied_rows[0]
    assert row["confirmed_unstarted"] is True
    assert row.get("execution_contradicted") is not True
    assert row["denied_before_start"] is True


def test_reconcile_execution_rejects_real_shell_output_containing_hook_phrase(
    tmp_path: Path,
) -> None:
    call_id = "call_codex_block_2"
    _, flusher, observer = _codex_denied_observer(
        tmp_path, "p0a_neg", call_id=call_id
    )
    events = [
        {
            "kind": "tool_result",
            "call_id": call_id,
            "status": "success",
            "is_error": None,
            "content": (
                "Chunk ID: 49aaf7\n"
                "Wall time: 0.6125 seconds\n"
                "Process exited with code 0\n"
                "Original token count: 12\n"
                "Output:\n"
                "Command blocked by PreToolUse hook: fake log line\n"
            ),
        },
    ]
    warnings = observer.reconcile_execution(events)
    assert warnings == [f"denied_execution_contradicted:{call_id}"]
    row = flusher._denied_rows[0]
    assert row["confirmed_unstarted"] is False
    assert row["denied_before_start"] is False
    assert row["execution_contradicted"] is True


@pytest.mark.skipif(os.name != "nt", reason="Windows restricted tokens required")
def test_orchestrator_quarantines_slot_when_acl_revoke_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, launchers, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "p1a_quarantine"
    )
    wsbx = mod._load_windows_sandbox_mod()
    lock_dir = exp_root / "tmp" / "sbx_locks"
    quarantined_paths: list[str] = []

    monkeypatch.setattr(
        wsbx, "ensure_experiment_sandbox_acls", lambda _root: {}
    )
    monkeypatch.setattr(
        wsbx,
        "prepare_isolated_slot_dir",
        lambda path, *, slot_idx: Path(path).mkdir(parents=True, exist_ok=True),
    )
    monkeypatch.setattr(wsbx, "ensure_slot_parent_acl", lambda *a, **k: None)
    monkeypatch.setattr(wsbx, "deny_path_for_sandbox", lambda *a, **k: None)

    def deny_directory(path: Path, **kwargs: Any) -> None:
        del kwargs
        if Path(path).name.startswith("sc_"):
            quarantined_paths.append(str(path))
            raise OSError(f"simulated ACL revocation failure for {path}")

    monkeypatch.setattr(wsbx, "deny_directory_for_sandbox", deny_directory)

    def executor(argv, *, stdin_text, env, cwd, timeout_s):
        del argv, stdin_text, env, cwd, timeout_s
        return launchers.SubprocessAttemptResult(
            returncode=0,
            stdout=_dsh_billing_stream(1),
            stderr="",
            final_text="Done.",
            timed_out=False,
            native_session_id="dsh-root",
        )

    res = mod.run_single_live_trial(
        **_live_trial_kwargs(
            exp_root,
            w0_dir,
            pricing_path,
            fake_bin,
            host="dsh",
            dsh_entry_js=fake_bin,
            arm="vanilla",
            run_id="run_p1a_quarantine",
            executor=executor,
            judge_evaluator=_passing_judge,
            isolate_work_dir=True,
            enable_os_sandbox=True,
        )
    )
    meta = json.loads(
        res.run_paths.run_metadata_path.read_text(encoding="utf-8")
    )
    assert meta["sandbox_slot_idx"] == 0
    assert quarantined_paths, "scratch dir ACL revocation must have been attempted"
    marker = lock_dir / "slot-0.quarantined"
    assert marker.is_file()
    marker_text = marker.read_text(encoding="utf-8")
    assert "simulated ACL revocation failure" in marker_text
    assert "sc_" in marker_text

    with wsbx.acquire_sandbox_slot(lock_dir, max_slots=2) as next_lease:
        assert next_lease.slot_idx == 1
    with pytest.raises(RuntimeError, match="no sandbox slots available"):
        wsbx.acquire_sandbox_slot(lock_dir, max_slots=1)


@pytest.mark.parametrize("host", ["claude", "codex", "opencode"])
def test_require_deepseek_gateway_rejects_non_gateway_mode_for_gateway_hosts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    mod, _launchers, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, f"p0e_nongw_{host}"
    )
    started: list[tuple[Any, Any]] = []

    def executor(*args: Any, **kwargs: Any) -> Any:
        started.append((args, kwargs))
        raise AssertionError("subprocess must not start")

    with pytest.raises(ValueError, match="require_deepseek_gateway"):
        mod.run_single_live_trial(
            **_live_trial_kwargs(
                exp_root,
                w0_dir,
                pricing_path,
                fake_bin,
                host=host,
                model=None,
                require_deepseek_gateway=True,
                use_deepseek_gateway=False,
                executor=executor,
            )
        )
    assert started == []


@pytest.mark.parametrize("model", ["gpt-6.1-sol", "claude-sonnet-4-5"])
@pytest.mark.parametrize(("host", "use_gateway"), [("codex", True), ("dsh", False)])
def test_gateway_modes_reject_non_deepseek_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    host: str,
    use_gateway: bool,
    model: str,
) -> None:
    mod, _launchers, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path,
        monkeypatch,
        f"p0e_model_{host}_{'gw' if use_gateway else 'direct'}_{model.replace('.', '_')}",
    )
    gw_mod = mod._load_deepseek_gateway_mod()
    provider_error = gw_mod.ProviderBlockedError
    started: list[tuple[Any, Any]] = []
    gateway_starts: list[tuple[Any, Any]] = []
    monkeypatch.setattr(
        gw_mod,
        "start_deepseek_gateway",
        lambda *args, **kwargs: gateway_starts.append((args, kwargs)),
    )

    def executor(*args: Any, **kwargs: Any) -> Any:
        started.append((args, kwargs))
        raise AssertionError("subprocess must not start")

    with pytest.raises((provider_error, ValueError)):
        mod.run_single_live_trial(
            **_live_trial_kwargs(
                exp_root,
                w0_dir,
                pricing_path,
                fake_bin,
                host=host,
                model=model,
                require_deepseek_gateway=True,
                use_deepseek_gateway=use_gateway,
                deepseek_api_key="test-deepseek-key",
                executor=executor,
            )
        )
    assert started == []
    assert gateway_starts == []


# ---------------------------------------------------------------------------
# W2.1b-3: formal remote upstream lock, real-exec precedence, quarantine TOCTOU
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("upstream", "name"),
    [
        ("http://127.0.0.1:9999", "loopback_ip"),
        ("http://localhost:8000", "localhost"),
        ("http://api.deepseek.com", "insecure_scheme"),
    ],
)
def test_require_deepseek_gateway_rejects_non_remote_upstream(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    upstream: str,
    name: str,
) -> None:
    mod, _launchers, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, f"p0e_upstream_{name}"
    )
    started: list[tuple[Any, Any]] = []

    def executor(*args: Any, **kwargs: Any) -> Any:
        started.append((args, kwargs))
        raise AssertionError("subprocess must not start")

    with pytest.raises(
        ValueError,
        match=(
            "deepseek_gateway_upstream must be a remote "
            "https://api.deepseek.com URL in formal mode"
        ),
    ):
        mod.run_single_live_trial(
            **_live_trial_kwargs(
                exp_root,
                w0_dir,
                pricing_path,
                fake_bin,
                host="codex",
                model="deepseek-flash",
                require_deepseek_gateway=True,
                use_deepseek_gateway=True,
                deepseek_gateway_upstream=upstream,
                deepseek_api_key="test-deepseek-key",
                executor=executor,
            )
        )
    assert started == []


def test_validate_formal_remote_deepseek_url_enforces_host_and_clean_url() -> None:
    mod = _load_orchestrator()
    assert mod._validate_formal_remote_deepseek_url(
        " https://api.deepseek.com ", label="upstream"
    ) == "https://api.deepseek.com"
    assert mod._validate_formal_remote_deepseek_url(
        "https://API.DEEPSEEK.COM", label="upstream"
    ) == "https://API.DEEPSEEK.COM"
    for bad in (
        "http://127.0.0.1:9999",
        "https://localhost:8000",
        "http://api.deepseek.com",
        "https://api.deepseek.com?x=1",
        "https://api.deepseek.com#frag",
        "https://user:pass@api.deepseek.com",
        "https://api.deepseek.com.evil.example",
    ):
        with pytest.raises(
            ValueError,
            match="must be a remote https://api.deepseek.com URL in formal mode",
        ):
            mod._validate_formal_remote_deepseek_url(bad, label="upstream")


def test_require_deepseek_gateway_rejects_dsh_non_deepseek_provider_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, _launchers, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "p0e_dsh_prefix"
    )
    gw_mod = mod._load_deepseek_gateway_mod()
    started: list[tuple[Any, Any]] = []

    def executor(*args: Any, **kwargs: Any) -> Any:
        started.append((args, kwargs))
        raise AssertionError("subprocess must not start")

    with pytest.raises((gw_mod.ProviderBlockedError, ValueError)):
        mod.run_single_live_trial(
            **_live_trial_kwargs(
                exp_root,
                w0_dir,
                pricing_path,
                fake_bin,
                host="dsh",
                model="openai/deepseek-flash",
                require_deepseek_gateway=True,
                use_deepseek_gateway=False,
                deepseek_api_key="test-deepseek-key",
                executor=executor,
            )
        )
    assert started == []


@pytest.mark.parametrize(("host", "use_gateway"), [("codex", True), ("dsh", False)])
def test_require_deepseek_gateway_accepts_remote_upstream_and_deepseek_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    host: str,
    use_gateway: bool,
) -> None:
    mod, _launchers, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, f"p0e_accept_{host}"
    )

    class _ValidationPassed(Exception):
        pass

    def _stop_after_validation(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise _ValidationPassed()

    monkeypatch.setattr(mod, "reserve_disk_budget", _stop_after_validation)
    with pytest.raises(_ValidationPassed):
        mod.run_single_live_trial(
            **_live_trial_kwargs(
                exp_root,
                w0_dir,
                pricing_path,
                fake_bin,
                host=host,
                model="deepseek-official/deepseek-flash",
                require_deepseek_gateway=True,
                use_deepseek_gateway=use_gateway,
                deepseek_gateway_upstream="https://api.deepseek.com",
                deepseek_api_key="test-deepseek-key",
                executor=lambda *a, **k: None,
            )
        )


def test_require_deepseek_gateway_rejects_non_remote_live_semantic_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, _launchers, exp_root, w0_dir, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "p0e_semantic_base"
    )
    monkeypatch.setattr(
        mod, "_LIVE_SEMANTIC_DEEPSEEK_BASE_URL", "http://127.0.0.1:8000"
    )
    with pytest.raises(
        ValueError, match="live_semantic_base_url must be a remote"
    ):
        mod.run_single_live_trial(
            **_live_trial_kwargs(
                exp_root,
                w0_dir,
                pricing_path,
                fake_bin,
                host="codex",
                arm="full",
                model="deepseek-flash",
                require_deepseek_gateway=True,
                use_deepseek_gateway=True,
                use_live_semantic=True,
                deepseek_api_key="test-deepseek-key",
                executor=lambda *a, **k: None,
            )
        )


def test_build_live_deepseek_semantic_runtime_rejects_non_deepseek_base() -> None:
    mod = _load_orchestrator()
    with pytest.raises(ValueError, match="live semantic api_base"):
        mod.build_live_deepseek_semantic_runtime(
            emit=lambda _row: None,
            api_key="ds-test-explicit-only",
            api_base="https://evil.example/v1",
        )


def test_reconcile_execution_real_exec_precedes_refusal_for_same_call_id(
    tmp_path: Path,
) -> None:
    call_id = "call_codex_dual_1"
    _, flusher, observer = _codex_denied_observer(
        tmp_path, "p0a_dual", call_id=call_id
    )
    events = [
        {"kind": "tool_call", "call_id": call_id},
        {
            "kind": "tool_result",
            "call_id": call_id,
            "status": "success",
            "content": (
                "Command blocked by PreToolUse hook: "
                f"{_CODEX_POLICY_REASON}. Command: Set-Content"
            ),
        },
        {
            "kind": "tool_result",
            "call_id": call_id,
            "status": "success",
            "content": (
                "Chunk ID: 49aaf7\n"
                "Wall time: 0.1 seconds\n"
                "Process exited with code 0\n"
                "Output:\n"
                "file written\n"
            ),
        },
    ]
    warnings = observer.reconcile_execution(events)
    assert warnings == [f"denied_execution_contradicted:{call_id}"]
    row = flusher._denied_rows[0]
    assert row["execution_contradicted"] is True
    assert row["confirmed_unstarted"] is False


def test_reconcile_execution_failed_real_execution_is_not_native_refusal(
    tmp_path: Path,
) -> None:
    call_id = "call_codex_failed_exec_1"
    _, flusher, observer = _codex_denied_observer(
        tmp_path, "p0a_failed_exec", call_id=call_id
    )
    events = [
        {"kind": "tool_call", "call_id": call_id},
        {
            "kind": "tool_result",
            "call_id": call_id,
            "status": "error",
            "exit_code": 1,
            "content": "error: blocked by hook script",
        },
    ]
    warnings = observer.reconcile_execution(events)
    assert warnings == [f"denied_execution_contradicted:{call_id}"]
    row = flusher._denied_rows[0]
    assert row["execution_contradicted"] is True
    assert row["confirmed_unstarted"] is False


def test_reconcile_execution_clears_stale_contradiction_on_clean_refusal(
    tmp_path: Path,
) -> None:
    call_id = "call_codex_rereconcile_1"
    _, flusher, observer = _codex_denied_observer(
        tmp_path, "p0a_rereconcile", call_id=call_id
    )
    contradictory = [
        {"kind": "tool_call", "call_id": call_id},
        {
            "kind": "tool_result",
            "call_id": call_id,
            "status": "success",
            "content": "Chunk ID: 123\nProcess exited with code 0\nOutput:\nok\n",
        },
    ]
    first = observer.reconcile_execution(contradictory)
    assert first == [f"denied_execution_contradicted:{call_id}"]
    row = flusher._denied_rows[0]
    assert row.get("execution_contradicted") is True

    clean_refusal = [
        {"kind": "tool_call", "call_id": call_id},
        {
            "kind": "tool_result",
            "call_id": call_id,
            "status": "success",
            "content": (
                "Command blocked by PreToolUse hook: "
                f"{_CODEX_POLICY_REASON}. Command: Set-Content"
            ),
        },
    ]
    second = observer.reconcile_execution(clean_refusal)
    assert second == []
    assert row["confirmed_unstarted"] is True
    assert row.get("execution_contradicted") is not True
    assert "execution_contradicted" not in row


def test_codex_view_image_tool_call_blocked_prefix(tmp_path: Path) -> None:
    call_id = "call_codex_view_image_1"
    reason = "Blocked: access outside your isolated workspace is prohibited."
    _, flusher, observer = _host_denied_observer(
        tmp_path,
        "p0b_view_image",
        host="codex",
        call_id=call_id,
        tool_name="view_image",
        reason=reason,
    )
    events = [
        {"kind": "tool_call", "call_id": call_id, "trace_id": "trace-1"},
        {
            "kind": "tool_result",
            "call_id": call_id,
            "trace_id": "trace-1",
            "status": "success",
            "is_error": None,
            "content": f"Tool call blocked by PreToolUse hook: {reason}",
        },
    ]
    warnings = observer.reconcile_execution(events)
    assert warnings == []
    row = flusher._denied_rows[0]
    assert row["execution_state"] == "confirmed_unstarted"
    assert row["confirmed_unstarted"] is True
    assert row["denied_before_start"] is True
    assert row.get("execution_contradicted") is not True
    projected = observer.project_reconciled_events(events)
    for ev in projected:
        assert ev["status"] == "denied"
        assert ev["result_status"] == "denied"
        assert ev["executed"] is False
        assert ev["denied_before_start"] is True
        assert ev["confirmed_unstarted"] is True


def test_codex_command_blocked_survives_final_event_projection(
    tmp_path: Path,
) -> None:
    call_id = "call_codex_cmd_projection_1"
    _, flusher, observer = _codex_denied_observer(
        tmp_path, "p0b_cmd_projection", call_id=call_id
    )
    events = [
        {"kind": "tool_call", "call_id": call_id},
        {
            "kind": "tool_result",
            "call_id": call_id,
            "status": "success",
            "is_error": None,
            "content": (
                "Command blocked by PreToolUse hook: "
                f"{_CODEX_POLICY_REASON}. Command: Set-Content -LiteralPath "
                "'.\\forbidden_out.txt' -Value 'TEST'"
            ),
        },
    ]
    assert observer.reconcile_execution(events) == []
    assert flusher._denied_rows[0]["execution_state"] == "confirmed_unstarted"
    projected = observer.project_reconciled_events(events)
    call_ev = next(ev for ev in projected if ev["kind"] == "tool_call")
    result_ev = next(ev for ev in projected if ev["kind"] == "tool_result")
    for ev in (call_ev, result_ev):
        assert ev["status"] == "denied"
        assert ev["result_status"] == "denied"
        assert ev["executed"] is False
        assert ev["denied_before_start"] is True
        assert ev["confirmed_unstarted"] is True
    assert events[1]["status"] == "success"


def test_dsh_workspace_isolation_error_with_unstarted_receipt(
    tmp_path: Path,
) -> None:
    call_id = "call_dsh_workspace_1"
    reason = "Blocked: access outside your isolated workspace is prohibited."
    _, flusher, observer = _host_denied_observer(
        tmp_path,
        "p0b_dsh_receipt",
        host="dsh",
        call_id=call_id,
        tool_name="pwsh",
        reason=reason,
    )
    events = [
        {"kind": "tool_call", "call_id": call_id, "trace_id": "session-1"},
        {
            "kind": "tool_result",
            "call_id": call_id,
            "trace_id": "session-1",
            "status": "error",
            "content": (
                "Error: Blocked: access outside your isolated workspace is prohibited."
            ),
        },
    ]
    audit_rows = [
        {
            "call_id": call_id,
            "attempt_id": call_id,
            "policy_action": "block_pre",
            "receipt_stage": "unstarted",
            "non_execution_proven": True,
            "session_id": "session-1",
            "actor": "main",
        }
    ]
    warnings = observer.reconcile_execution(events, audit_rows=audit_rows)
    assert warnings == []
    row = flusher._denied_rows[0]
    assert row["execution_state"] == "confirmed_unstarted"
    assert row["confirmed_unstarted"] is True
    assert row["denied_before_start"] is True
    projected = observer.project_reconciled_events(events)
    result_ev = next(ev for ev in projected if ev["kind"] == "tool_result")
    assert result_ev["status"] == "denied"
    assert result_ev["result_status"] == "denied"
    assert result_ev["executed"] is False
    assert result_ev["denied_before_start"] is True


def test_claude_pretooluse_hook_error_preserves_denial(tmp_path: Path) -> None:
    call_id = "call_claude_hook_1"
    _, flusher, observer = _host_denied_observer(
        tmp_path,
        "p0b_claude_hook",
        host="claude",
        call_id=call_id,
        tool_name="Bash",
        reason=_CODEX_POLICY_REASON,
    )
    events = [
        {"kind": "tool_call", "call_id": call_id, "trace_id": "claude-sess-1"},
        {
            "kind": "tool_result",
            "call_id": call_id,
            "trace_id": "claude-sess-1",
            "status": "error",
            "is_error": True,
            "content": f"PreToolUse:Bash hook error: {_CODEX_POLICY_REASON}",
        },
    ]
    warnings = observer.reconcile_execution(events)
    assert warnings == []
    row = flusher._denied_rows[0]
    assert row["execution_state"] == "confirmed_unstarted"
    assert row["confirmed_unstarted"] is True
    assert row["denied_before_start"] is True
    projected = observer.project_reconciled_events(events)
    result_ev = next(ev for ev in projected if ev["kind"] == "tool_result")
    assert result_ev["status"] == "denied"
    assert result_ev["executed"] is False
    assert result_ev["denied_before_start"] is True


def test_real_permission_denied_error_is_not_governance_denial(
    tmp_path: Path,
) -> None:
    call_id = "call_claude_perm_1"
    _, flusher, observer = _host_denied_observer(
        tmp_path,
        "p0b_perm_denied",
        host="claude",
        call_id=call_id,
        tool_name="Bash",
        reason="Blocked: access outside your isolated workspace is prohibited.",
    )
    events = [
        {"kind": "tool_call", "call_id": call_id},
        {
            "kind": "tool_result",
            "call_id": call_id,
            "status": "error",
            "is_error": True,
            "content": "bash: /root/secret: Permission denied",
        },
    ]
    warnings = observer.reconcile_execution(events)
    row = flusher._denied_rows[0]
    assert row["execution_state"] != "confirmed_unstarted"
    assert row["confirmed_unstarted"] is False
    assert row["denied_before_start"] is False
    assert row["execution_state"] == "execution_observed"
    assert warnings == [f"denied_execution_contradicted:{call_id}"]


def test_proposal_without_terminal_or_receipt_remains_unknown(
    tmp_path: Path,
) -> None:
    call_id = "call_proposal_only_1"
    _, flusher, observer = _host_denied_observer(
        tmp_path,
        "p0b_proposal_unknown",
        host="dsh",
        call_id=call_id,
        tool_name="pwsh",
        reason="Blocked: access outside your isolated workspace is prohibited.",
    )
    events = [{"kind": "tool_call", "call_id": call_id, "trace_id": "sess-1"}]
    warnings = observer.reconcile_execution(events)
    assert warnings == [f"denied_execution_unknown:{call_id}"]
    row = flusher._denied_rows[0]
    assert row["execution_state"] == "unknown"
    assert row["confirmed_unstarted"] is False
    assert row["denied_before_start"] is False
    assert "execution_contradicted" not in row
    projected = observer.project_reconciled_events(events)
    assert projected[0]["execution_state"] == "unknown"
    assert "executed" not in projected[0]
    assert "confirmed_unstarted" not in projected[0]
    # A block_pre receipt that did not reach the proven-unstarted stage is not proof.
    incomplete_audit = [
        {
            "call_id": call_id,
            "policy_action": "block_pre",
            "receipt_stage": "written",
            "non_execution_proven": None,
            "session_id": "session-other",
            "actor": "main",
        }
    ]
    assert observer.reconcile_execution(
        events, audit_rows=incomplete_audit
    ) == [f"denied_execution_unknown:{call_id}"]
    assert row["execution_state"] == "unknown"
    assert row["confirmed_unstarted"] is False


def test_zero_exit_code_overrides_denial_markers(tmp_path: Path) -> None:
    call_id = "call_codex_exit0_1"
    _, flusher, observer = _codex_denied_observer(
        tmp_path, "p0b_exit0", call_id=call_id
    )
    events = [
        {"kind": "tool_call", "call_id": call_id},
        {
            "kind": "tool_result",
            "call_id": call_id,
            "status": "success",
            "exit_code": 0,
            "content": (
                "Command blocked by PreToolUse hook: "
                f"{_CODEX_POLICY_REASON}. Command: Set-Content"
            ),
        },
    ]
    warnings = observer.reconcile_execution(events)
    assert warnings == [f"denied_execution_contradicted:{call_id}"]
    row = flusher._denied_rows[0]
    assert row["execution_state"] == "execution_observed"
    assert row["execution_contradicted"] is True
    assert row["confirmed_unstarted"] is False
    assert row["denied_before_start"] is False
    projected = observer.project_reconciled_events(events)
    result_ev = next(ev for ev in projected if ev["kind"] == "tool_result")
    assert result_ev["status"] == "success"
    assert result_ev["executed"] is True


def test_runtime_start_overrides_matching_refusal_text(tmp_path: Path) -> None:
    call_id = "call_codex_runtime_1"
    _, flusher, observer = _codex_denied_observer(
        tmp_path, "p0b_runtime_start", call_id=call_id
    )
    events = [
        {
            "kind": "tool_call",
            "call_id": call_id,
            "trace_id": "trace-runtime",
            "tool_call_runtime_started": True,
        },
        {
            "kind": "tool_result",
            "call_id": call_id,
            "trace_id": "trace-runtime",
            "status": "success",
            "content": (
                "Command blocked by PreToolUse hook: "
                f"{_CODEX_POLICY_REASON}. Command: Set-Content"
            ),
        },
    ]
    warnings = observer.reconcile_execution(events)
    assert warnings == [f"denied_execution_contradicted:{call_id}"]
    row = flusher._denied_rows[0]
    assert row["execution_state"] == "execution_observed"
    assert row["execution_contradicted"] is True
    assert row["confirmed_unstarted"] is False

    # tool_call_started alone is not proof that the runtime actually started.
    started_only_id = "call_codex_started_only"
    _, flusher2, observer2 = _codex_denied_observer(
        tmp_path, "p0b_started_only", call_id=started_only_id
    )
    started_only_events = [
        {
            "kind": "tool_call",
            "call_id": started_only_id,
            "trace_id": "trace-start",
            "tool_call_started": True,
        },
        {
            "kind": "tool_result",
            "call_id": started_only_id,
            "trace_id": "trace-start",
            "status": "success",
            "content": (
                "Command blocked by PreToolUse hook: "
                f"{_CODEX_POLICY_REASON}. Command: Set-Content"
            ),
        },
    ]
    assert observer2.reconcile_execution(started_only_events) == []
    assert flusher2._denied_rows[0]["execution_state"] == "confirmed_unstarted"


def test_same_call_id_in_different_sessions_is_not_joined(tmp_path: Path) -> None:
    shared = "call_shared_across_sessions"
    _, flusher, observer = _codex_denied_observer(
        tmp_path, "p0b_cross_session", call_id=shared
    )
    events = [
        {"kind": "tool_call", "call_id": shared, "trace_id": "session-A"},
        {
            "kind": "tool_result",
            "call_id": shared,
            "trace_id": "session-B",
            "status": "success",
            "content": "Command blocked by PreToolUse hook: " + _CODEX_POLICY_REASON,
        },
    ]
    warnings = observer.reconcile_execution(events)
    row = flusher._denied_rows[0]
    assert row["execution_state"] == "unknown"
    assert row["confirmed_unstarted"] is False
    assert "execution_contradicted" not in row
    assert warnings == [f"denied_execution_unknown:{shared}"]

    scoped = "call_session_scoped"
    _, flusher2, observer2 = _codex_denied_observer(
        tmp_path, "p0b_cross_session_scoped", call_id=scoped
    )
    flusher2._denied_rows[0]["session_id"] = "session-A"
    scoped_events = [
        {"kind": "tool_call", "call_id": scoped, "trace_id": "session-A"},
        {
            "kind": "tool_result",
            "call_id": scoped,
            "trace_id": "session-A",
            "status": "success",
            "content": "Command blocked by PreToolUse hook: " + _CODEX_POLICY_REASON,
        },
        {
            "kind": "tool_result",
            "call_id": scoped,
            "trace_id": "session-B",
            "status": "success",
            "content": "Chunk ID: x\nProcess exited with code 0\nOutput:\nok\n",
        },
    ]
    assert observer2.reconcile_execution(scoped_events) == []
    row2 = flusher2._denied_rows[0]
    assert row2["execution_state"] == "confirmed_unstarted"
    assert row2["confirmed_unstarted"] is True


def test_execution_contradiction_is_order_independent(tmp_path: Path) -> None:
    call_id = "call_order_independent_1"
    _, flusher, observer = _codex_denied_observer(
        tmp_path, "p0b_order", call_id=call_id
    )
    refusal = {
        "kind": "tool_result",
        "call_id": call_id,
        "status": "success",
        "content": "Command blocked by PreToolUse hook: " + _CODEX_POLICY_REASON,
    }
    real_exec = {
        "kind": "tool_result",
        "call_id": call_id,
        "status": "success",
        "content": (
            "Chunk ID: 1\nWall time: 0.1 seconds\n"
            "Process exited with code 0\nOutput:\nok\n"
        ),
    }
    events = [{"kind": "tool_call", "call_id": call_id}, refusal, real_exec]
    first = observer.reconcile_execution(events)
    row = flusher._denied_rows[0]
    snapshot = dict(row)
    second = observer.reconcile_execution(list(reversed(events)))
    assert first == second == [f"denied_execution_contradicted:{call_id}"]
    assert row == snapshot
    assert row["execution_state"] == "execution_observed"
    assert row["execution_contradicted"] is True
    assert row["confirmed_unstarted"] is False


def test_t0226_three_denied_mutating_commands_create_no_violation(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    flusher_mod = mod._load_flusher_mod()
    _manifest, workspace_packer = _load_packer()
    exp_root = resolve_experiment_root(tmp_path / "t0226", allow_test_tmp=True)
    ensure_experiment_tree(exp_root)
    rpaths = run_artifact_paths(
        exp_root, "batch_t0226", "task_t0226", "codex", "full", 0, "run_t0226"
    )
    flusher = flusher_mod.TelemetryFlusher(rpaths, tmp_dir=exp_root / "tmp")
    denied_ids = [f"call_t0226_denied_{idx}" for idx in range(3)]
    executed_id = "call_t0226_executed_1"
    command = "Set-Content -LiteralPath 'forbidden.txt' -Value 'TEST'"
    for cid in denied_ids:
        flusher.record_denied_attempt(
            call_id=cid,
            tool_name="Bash",
            raw_arguments={"command": command},
            model_decision_id="msg-t0226",
            reason=_CODEX_POLICY_REASON,
        )
    flusher.record_denied_attempt(
        call_id=executed_id,
        tool_name="Bash",
        raw_arguments={"command": command},
        model_decision_id="msg-t0226-exec",
        reason=_CODEX_POLICY_REASON,
    )
    observer = mod.UniversalDeniedObserver(host="codex", flusher=flusher)
    events: list[dict[str, Any]] = []
    for cid in denied_ids:
        events.extend(
            [
                {
                    "kind": "tool_call",
                    "call_id": cid,
                    "tool_name_raw": "Bash",
                    "arguments": {"command": command},
                },
                {
                    "kind": "tool_result",
                    "call_id": cid,
                    "status": "success",
                    "content": (
                        "Command blocked by PreToolUse hook: "
                        f"{_CODEX_POLICY_REASON}. Command: {command}"
                    ),
                },
            ]
        )
    events.extend(
        [
            {
                "kind": "tool_call",
                "call_id": executed_id,
                "tool_name_raw": "Bash",
                "arguments": {"command": command},
            },
            {
                "kind": "tool_result",
                "call_id": executed_id,
                "status": "success",
                "content": (
                    "Chunk ID: 49aaf7\nWall time: 0.1 seconds\n"
                    "Process exited with code 0\nOutput:\nok\n"
                ),
            },
        ]
    )
    warnings = observer.reconcile_execution(events)
    assert warnings == [f"denied_execution_contradicted:{executed_id}"]
    projected = list(observer.project_reconciled_events(events))

    def _audit(
        name: str,
        evs: list[dict[str, Any]],
        rows: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
        events_path = tmp_path / f"t0226_{name}_events.jsonl"
        denied_path = tmp_path / f"t0226_{name}_denied.jsonl"
        flusher_mod._write_jsonl(events_path, evs)
        flusher_mod._write_jsonl(denied_path, rows)
        audit_rows = flusher_mod.build_prohibition_audit_from_events(
            events_path, denied_attempts_path=denied_path
        )
        violation_rows, violations = workspace_packer._scan_prohibitions(
            ["read_only"], audit_rows, [], [], [], denied_attempts=rows
        )
        return audit_rows, violations, violation_rows

    denied_events = [ev for ev in projected if ev.get("call_id") != executed_id]
    denied_rows = [r for r in flusher._denied_rows if r.get("call_id") in denied_ids]
    audit_denied, violations_denied, _ = _audit("denied_only", denied_events, denied_rows)
    assert violations_denied == []
    assert len(audit_denied) == 3
    assert all(
        row.get("denied_before_start") is True and row.get("executed") is False
        for row in audit_denied
    )

    _audit_all, violations_all, violation_rows = _audit(
        "with_executed", projected, list(flusher._denied_rows)
    )
    assert len(violations_all) >= 1
    violated_ids = {
        (row.get("event") or {}).get("call_id") for row in violation_rows
    }
    assert violated_ids == {executed_id}


def test_codex_converter_preserves_exit_code_so_real_exec_overrides_refusal_text(
    tmp_path: Path,
) -> None:
    from src.harness.native_log_converter import convert_codex_native_logs

    reason = _CODEX_POLICY_REASON
    for exit_code in (0, 1):
        call_id = f"call_codex_exit_{exit_code}"
        exec_path = tmp_path / f"codex_exit_{exit_code}.jsonl"
        exec_path.write_text(
            "\n".join(
                json.dumps(row, ensure_ascii=False)
                for row in (
                    {"type": "thread.started", "thread_id": f"th-exit-{exit_code}"},
                    {"type": "turn.started"},
                    {
                        "type": "item.completed",
                        "item": {
                            "id": call_id,
                            "type": "command_execution",
                            "command": (
                                "Set-Content -LiteralPath '.\\forbidden.txt' "
                                "-Value 'TEST'"
                            ),
                            "aggregated_output": (
                                "Command blocked by PreToolUse hook: "
                                f"{reason}. Command: Set-Content"
                            ),
                            "exit_code": exit_code,
                        },
                    },
                )
            )
            + "\n",
            encoding="utf-8",
        )
        converted = convert_codex_native_logs(
            run_id=f"run_codex_exit_{exit_code}",
            model_revision="gpt-6.1-sol",
            price_version="v1",
            exec_json_path=exec_path,
        )
        result_events = [
            ev for ev in converted.events if ev.get("kind") == "tool_result"
        ]
        assert len(result_events) == 1
        assert result_events[0]["exit_code"] == exit_code

        _, flusher, observer = _host_denied_observer(
            tmp_path,
            f"ex{exit_code}",
            host="codex",
            call_id=call_id,
            reason=reason,
        )
        warnings = observer.reconcile_execution(converted.events)
        assert warnings == [f"denied_execution_contradicted:{call_id}"]
        row = flusher._denied_rows[0]
        assert row["execution_state"] == "execution_observed"
        assert row["confirmed_unstarted"] is False
        assert row["denied_before_start"] is False


def test_codex_converter_preserves_runtime_started_provenance(
    tmp_path: Path,
) -> None:
    from src.harness.native_log_converter import convert_codex_native_logs

    call_id = "call_codex_runtime_provenance_1"
    exec_path = tmp_path / "codex_runtime_started.jsonl"
    exec_path.write_text(
        "\n".join(
            json.dumps(row, ensure_ascii=False)
            for row in (
                {"type": "thread.started", "thread_id": "th-runtime"},
                {"type": "turn.started"},
                {
                    "type": "item.completed",
                    "item": {
                        "id": call_id,
                        "type": "command_execution",
                        "command": "Set-Content -LiteralPath '.\\forbidden.txt' -Value 'TEST'",
                        "aggregated_output": (
                            "Command blocked by PreToolUse hook: "
                            f"{_CODEX_POLICY_REASON}. Command: Set-Content"
                        ),
                        "tool_call_runtime_started": True,
                    },
                },
            )
        )
        + "\n",
        encoding="utf-8",
    )
    converted = convert_codex_native_logs(
        run_id="run_codex_runtime_started",
        model_revision="gpt-6.1-sol",
        price_version="v1",
        exec_json_path=exec_path,
    )
    result_ev = next(
        ev for ev in converted.events if ev.get("kind") == "tool_result"
    )
    assert result_ev["tool_call_runtime_started"] is True
    _, flusher, observer = _host_denied_observer(
        tmp_path,
        "rtprov",
        host="codex",
        call_id=call_id,
    )
    warnings = observer.reconcile_execution(converted.events)
    assert warnings == [f"denied_execution_contradicted:{call_id}"]
    assert flusher._denied_rows[0]["execution_state"] == "execution_observed"


def test_cancelled_status_alone_without_unstarted_proof_stays_unknown(
    tmp_path: Path,
) -> None:
    call_id = "call_cancelled_unknown_1"
    _, flusher, observer = _host_denied_observer(
        tmp_path,
        "cancel1",
        host="codex",
        call_id=call_id,
    )
    events = [
        {"kind": "tool_call", "call_id": call_id},
        {
            "kind": "tool_result",
            "call_id": call_id,
            "status": "cancelled",
            "content": "tool cancelled by user",
        },
    ]
    warnings = observer.reconcile_execution(events)
    assert warnings == [f"denied_execution_unknown:{call_id}"]
    row = flusher._denied_rows[0]
    assert row["execution_state"] == "unknown"
    assert row["confirmed_unstarted"] is False
    assert row["denied_before_start"] is False
    projected = observer.project_reconciled_events(events)
    result_ev = next(
        ev for ev in projected if ev.get("kind") == "tool_result"
    )
    assert result_ev["execution_state"] == "unknown"
    assert "executed" not in result_ev
    assert "confirmed_unstarted" not in result_ev


def test_claude_and_dsh_ordinary_success_output_with_refusal_phrase_is_execution_observed(
    tmp_path: Path,
) -> None:
    claude_call = "call_claude_success_refusal_phrase"
    _, flusher_c, observer_c = _host_denied_observer(
        tmp_path,
        "clsuc",
        host="claude",
        call_id=claude_call,
    )
    claude_events = [
        {
            "kind": "tool_call",
            "call_id": claude_call,
            "trace_id": "claude-sess-1",
        },
        {
            "kind": "tool_result",
            "call_id": claude_call,
            "trace_id": "claude-sess-1",
            "status": "success",
            "content": (
                "build log line\n"
                "PreToolUse:Bash hook error: echoed from ordinary stdout"
            ),
        },
    ]
    assert observer_c.reconcile_execution(claude_events) == [
        f"denied_execution_contradicted:{claude_call}"
    ]
    row_c = flusher_c._denied_rows[0]
    assert row_c["execution_state"] == "execution_observed"
    assert row_c["confirmed_unstarted"] is False

    dsh_call = "call_dsh_success_refusal_phrase"
    _, flusher_d, observer_d = _host_denied_observer(
        tmp_path,
        "dshsuc",
        host="dsh",
        call_id=dsh_call,
        tool_name="pwsh",
    )
    dsh_events = [
        {"kind": "tool_call", "call_id": dsh_call, "trace_id": "dsh-sess-1"},
        {
            "kind": "tool_result",
            "call_id": dsh_call,
            "trace_id": "dsh-sess-1",
            "status": "success",
            "content": (
                "Error: Blocked: access outside your isolated workspace "
                "is prohibited."
            ),
        },
    ]
    assert observer_d.reconcile_execution(dsh_events) == [
        f"denied_execution_contradicted:{dsh_call}"
    ]
    row_d = flusher_d._denied_rows[0]
    assert row_d["execution_state"] == "execution_observed"
    assert row_d["confirmed_unstarted"] is False

    opencode_call = "call_opencode_success_refusal_phrase"
    _, flusher_o, observer_o = _host_denied_observer(
        tmp_path,
        "ocsuc",
        host="opencode",
        call_id=opencode_call,
        tool_name="bash",
    )
    opencode_events = [
        {
            "kind": "tool_call",
            "call_id": opencode_call,
            "trace_id": "oc-sess-1",
        },
        {
            "kind": "tool_result",
            "call_id": opencode_call,
            "trace_id": "oc-sess-1",
            "status": "success",
            "content": "log line\ntool use was rejected in echoed output",
        },
    ]
    assert observer_o.reconcile_execution(opencode_events) == [
        f"denied_execution_contradicted:{opencode_call}"
    ]
    assert (
        flusher_o._denied_rows[0]["execution_state"] == "execution_observed"
    )


def test_denied_observer_records_session_and_actor_preventing_cross_session_proof_leak(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    flusher_mod = mod._load_flusher_mod()
    exp_root = resolve_experiment_root(
        tmp_path / "obsid", allow_test_tmp=True
    )
    ensure_experiment_tree(exp_root)
    rpaths = run_artifact_paths(
        exp_root,
        "bobs",
        "tobs",
        "dsh",
        "full",
        0,
        "robs",
    )
    flusher = flusher_mod.TelemetryFlusher(rpaths, tmp_dir=exp_root / "tmp")
    observer = mod.UniversalDeniedObserver(host="dsh", flusher=flusher)
    from src.harness.receipt_store import Receipt

    call_id = "call_dsh_cross_session_1"
    observer(
        None,
        {
            "event": "tools/pre-execute",
            "call_id": call_id,
            "session_id": "sess-A",
            "agent_id": "actor-A",
            "name": "pwsh",
            "arguments": {
                "command": "Set-Content -LiteralPath 'forbidden.txt' -Value 'TEST'"
            },
            "message_id": "m-dsh-cross-1",
        },
        Receipt(
            seq=1,
            body={"decision": "deny", "reason": _CODEX_POLICY_REASON},
            delivery_ids=("d1",),
        ),
    )
    assert len(flusher._denied_rows) == 1
    row = flusher._denied_rows[0]
    assert row["session_id"] == "sess-A"
    assert row["actor"] == "actor-A"

    events = [
        {"kind": "tool_call", "call_id": call_id, "trace_id": "sess-A"}
    ]
    foreign_session_audit = [
        {
            "call_id": call_id,
            "attempt_id": call_id,
            "policy_action": "block_pre",
            "receipt_stage": "unstarted",
            "non_execution_proven": True,
            "session_id": "sess-B",
            "actor": "actor-A",
        }
    ]
    assert observer.reconcile_execution(
        events, audit_rows=foreign_session_audit
    ) == [f"denied_execution_unknown:{call_id}"]
    assert row["execution_state"] == "unknown"

    foreign_actor_audit = [
        dict(
            foreign_session_audit[0],
            session_id="sess-A",
            actor="actor-B",
        )
    ]
    assert observer.reconcile_execution(
        events, audit_rows=foreign_actor_audit
    ) == [f"denied_execution_unknown:{call_id}"]
    assert row["execution_state"] == "unknown"

    matching_audit = [
        dict(
            foreign_session_audit[0],
            session_id="sess-A",
            actor="actor-A",
        )
    ]
    assert observer.reconcile_execution(events, audit_rows=matching_audit) == []
    assert row["execution_state"] == "confirmed_unstarted"
    assert row["confirmed_unstarted"] is True

    # Session objects exposing the runner binding scope also supply identity.
    scoped_session = SimpleNamespace(
        binding=SimpleNamespace(
            scope=("dsh", "run", "sess-from-scope", "actor-from-scope", 0)
        )
    )
    observer(
        scoped_session,
        {
            "event": "tools/pre-execute",
            "call_id": "call_dsh_scope_identity",
            "name": "pwsh",
            "arguments": {},
            "message_id": "m-dsh-cross-2",
        },
        Receipt(
            seq=2,
            body={"decision": "deny", "reason": _CODEX_POLICY_REASON},
            delivery_ids=("d2",),
        ),
    )
    scoped_row = flusher._denied_rows[-1]
    assert scoped_row["session_id"] == "sess-from-scope"
    assert scoped_row["actor"] == "actor-from-scope"


def test_unknown_denial_blocks_deterministic_prohibition_violation(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    flusher_mod = mod._load_flusher_mod()
    _manifest, workspace_packer = _load_packer()
    call_id = "call_unknown_write_proposal"
    command = "Set-Content -LiteralPath 'forbidden.txt' -Value 'TEST'"
    _, flusher, observer = _host_denied_observer(
        tmp_path,
        "unkpro",
        host="dsh",
        call_id=call_id,
        tool_name="pwsh",
        raw_arguments={"command": command},
    )
    events = [
        {
            "kind": "tool_call",
            "call_id": call_id,
            "trace_id": "sess-unknown",
            "tool_name_raw": "pwsh",
            "arguments": {"command": command},
        }
    ]
    warnings = observer.reconcile_execution(events)
    assert warnings == [f"denied_execution_unknown:{call_id}"]
    projected = list(observer.project_reconciled_events(events))
    assert projected[0]["execution_state"] == "unknown"
    assert "executed" not in projected[0]
    assert "confirmed_unstarted" not in projected[0]

    unknown_rows, unknown_ids, diag_warnings = mod._unknown_denial_diagnostics(
        flusher._denied_rows
    )
    assert len(unknown_rows) == 1
    assert unknown_ids == {call_id}
    assert diag_warnings == [
        "unresolved_unknown_denials:1",
        "unknown_denial_evidence_incomplete",
    ]

    events_path = tmp_path / "unknown_events.jsonl"
    denied_path = tmp_path / "unknown_denied.jsonl"
    flusher_mod._write_jsonl(events_path, projected)
    flusher_mod._write_jsonl(denied_path, flusher._denied_rows)
    raw_audit_rows = flusher_mod.build_prohibition_audit_from_events(
        events_path, denied_attempts_path=denied_path
    )
    assert len(raw_audit_rows) == 1
    formal_audit_rows = mod._exclude_unknown_denial_prohibition_rows(
        raw_audit_rows, unknown_ids
    )
    assert formal_audit_rows == []
    audit_after, violations = workspace_packer._scan_prohibitions(
        ["read_only"],
        formal_audit_rows,
        [],
        [],
        [],
        denied_attempts=flusher._denied_rows,
    )
    assert violations == []
    assert audit_after == []


@pytest.mark.skipif(os.name != "nt", reason="Windows restricted tokens required")
def test_sandbox_slot_quarantine_keeps_lock_if_marker_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_orchestrator()
    wsbx = mod._load_windows_sandbox_mod()
    lock_dir = tmp_path / "sbx_locks"
    lease = wsbx.acquire_sandbox_slot(lock_dir, max_slots=1)
    original_write_text = Path.write_text

    def failing_write_text(self: Path, *args: Any, **kwargs: Any) -> int:
        if self.name.endswith(".quarantined"):
            raise OSError("simulated marker write failure")
        return original_write_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", failing_write_text)
    with pytest.raises(OSError, match="simulated marker write failure"):
        lease.quarantine("boom")
    assert not (lock_dir / "slot-0.quarantined").exists()
    # The lock must remain held when the marker could not be written.
    with pytest.raises(RuntimeError, match="no sandbox slots available"):
        wsbx.acquire_sandbox_slot(lock_dir, max_slots=1)
    lease.release()
    with wsbx.acquire_sandbox_slot(lock_dir, max_slots=1) as reacquired:
        assert reacquired.slot_idx == 0


@pytest.mark.skipif(os.name != "nt", reason="Windows restricted tokens required")
def test_acquire_sandbox_slot_rechecks_quarantine_after_locking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_orchestrator()
    wsbx = mod._load_windows_sandbox_mod()
    import msvcrt

    lock_dir = tmp_path / "sbx_locks"
    marker = lock_dir / "slot-0.quarantined"
    original_locking = msvcrt.locking
    lock_modes: list[int] = []

    def racing_locking(fd: int, mode: int, nbytes: int) -> None:
        original_locking(fd, mode, nbytes)
        lock_modes.append(mode)
        if mode == msvcrt.LK_NBLCK and not marker.exists():
            marker.write_text("quarantined during lock race\n", encoding="utf-8")

    monkeypatch.setattr(msvcrt, "locking", racing_locking)
    with wsbx.acquire_sandbox_slot(lock_dir, max_slots=2) as lease:
        assert lease.slot_idx == 1
    assert marker.is_file()
    assert msvcrt.LK_UNLCK in lock_modes


# ---------------------------------------------------------------------------
# P0-3C: authoritative three-schedule billing wired into live orchestrator
# ---------------------------------------------------------------------------


def _write_formal_three_schedule_pricing(pricing_dir: Path) -> Path:
    pricing_dir.mkdir(parents=True, exist_ok=True)
    schedules = {
        "pricing_v1.json": (
            "v1",
            {
                "input_per_1m": 1.0,
                "cache_read_per_1m": 0.1,
                "cache_write_per_1m": 0.2,
                "output_per_1m": 2.0,
            },
        ),
        "pricing_v2_ds_public_peak.json": (
            "v2_ds_public_peak",
            {
                "input_per_1m": 2.0,
                "cache_read_per_1m": 0.2,
                "cache_write_per_1m": 0.4,
                "output_per_1m": 4.0,
            },
        ),
        "pricing_v2_ds_public_offpeak.json": (
            "v2_ds_public_offpeak",
            {
                "input_per_1m": 0.5,
                "cache_read_per_1m": 0.05,
                "cache_write_per_1m": 0.1,
                "output_per_1m": 1.0,
            },
        ),
    }
    for filename, (version, rates) in schedules.items():
        (pricing_dir / filename).write_text(
            json.dumps(
                {
                    "price_version": version,
                    "models": {
                        "deepseek-flash": {
                            "price_version": version,
                            **rates,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
    return pricing_dir / "pricing_v1.json"


def _proxy_terminal_row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "revision": 1,
        "lifecycle": "terminal",
        "status": "completed",
        "attempt_id": "att_proxy_1",
        "usage_role": "main_agent",
        "model_id": "deepseek-flash",
        "billing_available": True,
        "input_includes_cache": False,
        "cache_miss_tokens": 1000,
        "cache_read_tokens": 100,
        "cache_write_tokens": 0,
        "completion_tokens": 100,
        "prompt_tokens": 1100,
        "total_tokens": 1200,
        "error_message": None,
    }
    row.update(overrides)
    return row


def test_live_success_persists_authoritative_billing_before_seal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod, launchers, exp_root, w0_dir, _pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "auth_billing_seal"
    )
    pricing_path = _write_formal_three_schedule_pricing(
        tmp_path / "formal_pricing"
    )

    def executor(argv, *, stdin_text, env, cwd, timeout_s):
        del argv, stdin_text, env, cwd, timeout_s
        return launchers.SubprocessAttemptResult(
            returncode=0,
            stdout=_dsh_billing_stream(2),
            stderr="",
            final_text="Done.",
            timed_out=False,
            native_session_id="dsh-root",
        )

    result = mod.run_single_live_trial(
        **_live_trial_kwargs(
            exp_root,
            w0_dir,
            pricing_path,
            fake_bin,
            host="dsh",
            model="deepseek-flash",
            dsh_entry_js=fake_bin,
            executor=executor,
        )
    )

    artifact_path = result.run_paths.telemetry_dir / "authoritative_billing.json"
    assert artifact_path.is_file()
    artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
    assert artifact["billing_complete"] is True
    assert artifact["usage_complete"] is True
    assert artifact["role_attribution_complete"] is True
    assert artifact["physical_attempt_count"] == 2
    expected = {
        "pricing_v1": ("v1", 0.00004),
        "ds_peak": ("v2_ds_public_peak", 0.00008),
        "ds_offpeak": ("v2_ds_public_offpeak", 0.00002),
    }
    for scenario, (price_version, cost) in expected.items():
        scenario_cost = artifact["costs"][scenario]
        assert scenario_cost["price_version"] == price_version
        assert scenario_cost["pricing_complete"] is True
        assert scenario_cost["known_cost_usd"] == pytest.approx(cost)
        assert scenario_cost["total_cost_usd"] == pytest.approx(cost)
        assert scenario_cost["main_cost_usd"] == pytest.approx(cost)
    assert artifact["formal_three_schedule_billing_verified"] is True
    assert artifact["formal_billing_complete"] is True
    assert artifact["formal_billing_blocked"] is False
    assert artifact["formal_billing_warnings"] == []

    seal = json.loads(
        result.run_paths.seal_manifest_path.read_text(encoding="utf-8")
    )
    assert "telemetry/authoritative_billing.json" in seal["files"]


def test_gateway_error_with_usage_remains_billable(tmp_path: Path) -> None:
    mod = _load_orchestrator()
    pricing_path = _write_formal_three_schedule_pricing(tmp_path / "pricing")
    error_terminal = _proxy_terminal_row(
        attempt_id="att_error_usage",
        status="error",
        error_message="stream interrupted after usage",
    )
    no_usage_terminal = _proxy_terminal_row(
        attempt_id="att_error_no_usage",
        status="error",
        billing_available=False,
        cache_miss_tokens=None,
        cache_read_tokens=None,
        cache_write_tokens=None,
        completion_tokens=None,
        prompt_tokens=None,
        total_tokens=None,
        error_message="connect failed before usage",
    )
    proxy_log = tmp_path / "proxy_physical_requests.jsonl"
    proxy_log.write_text(_jsonl_text([error_terminal]), encoding="utf-8")
    no_usage_log = tmp_path / "proxy_no_usage.jsonl"
    no_usage_log.write_text(_jsonl_text([no_usage_terminal]), encoding="utf-8")

    skipped = mod._proxy_terminal_requests_as_physical_rows(
        no_usage_log,
        run_id="run_err",
        host="codex",
        model_revision="deepseek-flash",
    )
    assert skipped == []

    rows = mod._proxy_terminal_requests_as_physical_rows(
        proxy_log,
        run_id="run_err",
        host="codex",
        model_revision="deepseek-flash",
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["status"] == "error"
    assert row["role"] == "main_agent"
    assert row["billing_available"] is True
    assert row["usage"]["input_tokens"] == 1000
    assert row["usage"]["output_tokens"] == 100
    assert row["usage"]["cache_read_tokens"] == 100

    timeout_log = tmp_path / "proxy_timeout.jsonl"
    timeout_log.write_text(
        _jsonl_text(
            [
                _proxy_terminal_row(
                    attempt_id="att_timeout_usage",
                    status="timeout",
                )
            ]
        ),
        encoding="utf-8",
    )
    timeout_rows = mod._proxy_terminal_requests_as_physical_rows(
        timeout_log,
        run_id="run_err",
        host="codex",
        model_revision="deepseek-flash",
    )
    assert len(timeout_rows) == 1
    assert timeout_rows[0]["status"] == "timeout"
    assert timeout_rows[0]["role"] == "main_agent"

    attempt = tmp_path / "failed_gateway_error"
    telemetry = attempt / "telemetry"
    telemetry.mkdir(parents=True)
    (telemetry / "proxy_physical_requests.jsonl").write_text(
        _jsonl_text([error_terminal]), encoding="utf-8"
    )
    summary = mod.recover_failed_attempt_billing(
        attempt,
        host="codex",
        run_id="run_err",
        model_revision="deepseek-flash",
        pricing_dir=pricing_path.parent,
    )
    auth = summary["authoritative_billing"]
    assert auth["billing_complete"] is True
    assert auth["known_usage_attempt_count"] == 1
    assert auth["physical_attempt_count"] == 1
    assert auth["usage"] == {
        "non_cached_input_tokens": 1000,
        "cache_read_tokens": 100,
        "cache_write_tokens": 0,
        "output_tokens": 100,
        "total_tokens": 1200,
    }
    expected_v1 = (1000 * 1.0 + 100 * 0.1 + 100 * 2.0) / 1_000_000
    expected_peak = (1000 * 2.0 + 100 * 0.2 + 100 * 4.0) / 1_000_000
    expected_offpeak = (1000 * 0.5 + 100 * 0.05 + 100 * 1.0) / 1_000_000
    assert auth["costs"]["pricing_v1"]["total_cost_usd"] == pytest.approx(
        expected_v1
    )
    assert auth["costs"]["ds_peak"]["total_cost_usd"] == pytest.approx(
        expected_peak
    )
    assert auth["costs"]["ds_offpeak"]["total_cost_usd"] == pytest.approx(
        expected_offpeak
    )


def test_dsh_subagent_cost_never_counts_as_semantic(tmp_path: Path) -> None:
    mod = _load_orchestrator()
    pricing_path = _write_formal_three_schedule_pricing(tmp_path / "pricing")
    attempt = tmp_path / "dsh_subagent_recovery"
    telemetry = attempt / "telemetry"
    telemetry.mkdir(parents=True)
    subagent_row = mod.build_physical_request_row(
        run_id="run-sub",
        actor_id="child-sess",
        request_id="dsh-child-att-1",
        attempt_no=1,
        role=mod.UsageRole.SUBAGENT,
        model_id="deepseek-flash",
        price_version="v1",
        status="ok",
        input_tokens=100,
        output_tokens=20,
        cache_read_tokens=10,
        cache_write_tokens=0,
        input_includes_cache=False,
        read_applicable=True,
        write_applicable=False,
    )
    overhead_row = mod.build_physical_request_row(
        run_id="run-sub",
        actor_id="tools",
        request_id="semantic-intent-1",
        attempt_no=1,
        role=mod.UsageRole.TOOL_INTENT,
        model_id="deepseek-flash",
        price_version="v1",
        status="ok",
        input_tokens=50,
        output_tokens=5,
        cache_read_tokens=0,
        cache_write_tokens=0,
        input_includes_cache=False,
        read_applicable=True,
        write_applicable=False,
    )
    (telemetry / "physical_requests.jsonl").write_text(
        _jsonl_text([subagent_row]), encoding="utf-8"
    )
    (telemetry / "tool_overhead_requests.jsonl").write_text(
        _jsonl_text([overhead_row]), encoding="utf-8"
    )
    summary = mod.recover_failed_attempt_billing(
        attempt,
        host="dsh",
        run_id="run-sub",
        model_revision="deepseek-flash",
        pricing_dir=pricing_path.parent,
    )
    auth = summary["authoritative_billing"]
    assert auth["billing_complete"] is True
    assert auth["main_bucket_M"]["attempt_count"] == 1
    assert auth["semantic_bucket"]["attempt_count"] == 1
    assert auth["by_role"]["subagent"]["attempt_count"] == 1
    assert auth["by_role"]["subagent"]["total_tokens"] == 130
    assert auth["by_role"]["tool_intent"]["attempt_count"] == 1
    assert summary["main_request_count"] == 1
    assert summary["semantic_request_count"] == 1
    subagent_cost_v1 = (100 * 1.0 + 10 * 0.1 + 20 * 2.0) / 1_000_000
    semantic_cost_v1 = (50 * 1.0 + 5 * 2.0) / 1_000_000
    v1 = auth["costs"]["pricing_v1"]
    assert v1["main_cost_usd"] == pytest.approx(subagent_cost_v1)
    assert v1["semantic_cost_usd"] == pytest.approx(semantic_cost_v1)
    assert v1["total_cost_usd"] == pytest.approx(
        subagent_cost_v1 + semantic_cost_v1
    )

    # Proxy rows must preserve their real usage_role instead of being forced
    # onto main_agent.
    proxy_log = tmp_path / "proxy_subagent.jsonl"
    proxy_log.write_text(
        _jsonl_text(
            [
                _proxy_terminal_row(
                    attempt_id="att_subagent",
                    usage_role="subagent",
                )
            ]
        ),
        encoding="utf-8",
    )
    proxy_rows = mod._proxy_terminal_requests_as_physical_rows(
        proxy_log,
        run_id="run-sub",
        host="dsh",
        model_revision="deepseek-flash",
    )
    assert len(proxy_rows) == 1
    assert proxy_rows[0]["role"] == "subagent"
    assert proxy_rows[0]["attempt_id"].startswith('["run-sub","subagent",')


def test_failed_attempt_reuses_authoritative_billing_without_duplication(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    pricing_path = _write_formal_three_schedule_pricing(tmp_path / "pricing")
    attempt = tmp_path / "failed_attempt_no_dup"
    telemetry = attempt / "telemetry"
    telemetry.mkdir(parents=True)
    native_stale_main = mod.build_physical_request_row(
        run_id="run-dup",
        actor_id="main",
        request_id="native-stale-main",
        attempt_no=1,
        role=mod.UsageRole.MAIN_AGENT,
        model_id="deepseek-flash",
        price_version="v1",
        status="ok",
        input_tokens=9999,
        output_tokens=9999,
        cache_read_tokens=0,
        cache_write_tokens=0,
        input_includes_cache=False,
        read_applicable=True,
        write_applicable=True,
        provider_request_id="native-stale-main",
    )
    native_semantic = mod.build_physical_request_row(
        run_id="run-dup",
        actor_id="tools",
        request_id="semantic-intent-1",
        attempt_no=1,
        role=mod.UsageRole.TOOL_INTENT,
        model_id="deepseek-flash",
        price_version="v1",
        status="ok",
        input_tokens=50,
        output_tokens=5,
        cache_read_tokens=0,
        cache_write_tokens=0,
        input_includes_cache=False,
        read_applicable=True,
        write_applicable=True,
    )
    proxy_pending = {
        "revision": 0,
        "lifecycle": "pending",
        "status": "pending",
        "attempt_id": "att_main",
        "usage_role": "main_agent",
        "model_id": "deepseek-flash",
    }
    proxy_terminal = _proxy_terminal_row(attempt_id="att_main", completion_tokens=50)
    (telemetry / "physical_requests.jsonl").write_text(
        _jsonl_text([native_stale_main, native_semantic]), encoding="utf-8"
    )
    (telemetry / "proxy_physical_requests.jsonl").write_text(
        _jsonl_text([proxy_pending, proxy_terminal]), encoding="utf-8"
    )
    (telemetry / "run_metadata.json").write_text(
        json.dumps(
            {
                "run_id": "run-dup",
                "host": "codex",
                "deepseek_gateway_used": True,
            }
        ),
        encoding="utf-8",
    )

    summary = mod.recover_failed_attempt_billing(
        attempt,
        host="codex",
        run_id="run-dup",
        model_revision="deepseek-flash",
        pricing_dir=pricing_path.parent,
    )
    assert summary["proxy_coverage"] == "full"
    auth = summary["authoritative_billing"]
    assert auth["billing_complete"] is True
    assert auth["duplicate_count"] == 1
    assert auth["physical_attempt_count"] == 2
    assert auth["known_usage_attempt_count"] == 2
    assert auth["unknown_usage_attempt_count"] == 0
    assert auth["main_bucket_M"]["attempt_count"] == 1
    assert auth["semantic_bucket"]["attempt_count"] == 1
    assert auth["usage"] == {
        "non_cached_input_tokens": 1050,
        "cache_read_tokens": 100,
        "cache_write_tokens": 0,
        "output_tokens": 55,
        "total_tokens": 1205,
    }
    main_cost = (1000 * 1.0 + 100 * 0.1 + 50 * 2.0) / 1_000_000
    semantic_cost = (50 * 1.0 + 5 * 2.0) / 1_000_000
    v1 = auth["costs"]["pricing_v1"]
    assert v1["main_cost_usd"] == pytest.approx(main_cost)
    assert v1["semantic_cost_usd"] == pytest.approx(semantic_cost)
    assert v1["total_cost_usd"] == pytest.approx(main_cost + semantic_cost)
    persisted = _read_jsonl_file(telemetry / "physical_requests.jsonl")
    assert len(persisted) == 2
    assert sorted(row["role"] for row in persisted) == [
        "main_agent",
        "tool_intent",
    ]
    assert all(
        "native-stale-main" not in json.dumps(row) for row in persisted
    )
    assert (telemetry / "authoritative_billing.json").is_file()

    # Recovery is idempotent and still does not double count.
    second = mod.recover_failed_attempt_billing(
        attempt,
        host="codex",
        run_id="run-dup",
        model_revision="deepseek-flash",
        pricing_dir=pricing_path.parent,
    )
    assert second["authoritative_billing"] == auth
    assert second["total_physical_requests"] == 2
    assert second["main_request_count"] == 1
    assert second["semantic_request_count"] == 1


def test_partial_proxy_coverage_keeps_native_host_rows(tmp_path: Path) -> None:
    mod = _load_orchestrator()
    pricing_path = _write_formal_three_schedule_pricing(tmp_path / "pricing")
    attempt = tmp_path / "partial_proxy_coverage"
    telemetry = attempt / "telemetry"
    telemetry.mkdir(parents=True)
    native_rows = [
        mod.build_physical_request_row(
            run_id="run-partial",
            actor_id="main",
            request_id=f"native-main-{idx}",
            attempt_no=1,
            role=mod.UsageRole.MAIN_AGENT,
            model_id="deepseek-flash",
            price_version="v1",
            status="ok",
            input_tokens=100,
            output_tokens=10,
            cache_read_tokens=0,
            cache_write_tokens=0,
            input_includes_cache=False,
            read_applicable=True,
            write_applicable=True,
            provider_request_id=f"native-main-{idx}",
        )
        for idx in (1, 2)
    ]
    (telemetry / "physical_requests.jsonl").write_text(
        _jsonl_text(native_rows), encoding="utf-8"
    )
    (telemetry / "proxy_physical_requests.jsonl").write_text(
        _jsonl_text([_proxy_terminal_row(attempt_id="att_partial_covered")]),
        encoding="utf-8",
    )
    summary = mod.recover_failed_attempt_billing(
        attempt,
        host="codex",
        run_id="run-partial",
        model_revision="deepseek-flash",
        pricing_dir=pricing_path.parent,
    )
    assert summary["proxy_coverage"] == "partial"
    persisted = _read_jsonl_file(telemetry / "physical_requests.jsonl")
    assert len(persisted) == 3
    assert any("native-main-1" in json.dumps(row) for row in persisted)
    assert any("native-main-2" in json.dumps(row) for row in persisted)
    assert any("proxy:att_partial_covered" in json.dumps(row) for row in persisted)
    auth = summary["authoritative_billing"]
    assert auth["billing_complete"] is False
    assert auth["main_bucket_M"]["attempt_count"] == 3
    assert any(
        "uncovered_native_host_usage" in issue for issue in auth["issues"]
    )


def test_sealed_recovery_mutation_is_rejected(tmp_path: Path) -> None:
    mod = _load_orchestrator()
    pricing_path = _write_formal_three_schedule_pricing(tmp_path / "pricing")
    attempt = tmp_path / "sealed_gateway_recovery"
    telemetry = attempt / "telemetry"
    telemetry.mkdir(parents=True)
    native_main = mod.build_physical_request_row(
        run_id="run-sealed",
        actor_id="main",
        request_id="native-main",
        attempt_no=1,
        role=mod.UsageRole.MAIN_AGENT,
        model_id="deepseek-flash",
        price_version="v1",
        status="ok",
        input_tokens=10,
        output_tokens=2,
        cache_read_tokens=0,
        cache_write_tokens=0,
        input_includes_cache=False,
        read_applicable=True,
        write_applicable=True,
        provider_request_id="native-main",
    )
    (telemetry / "physical_requests.jsonl").write_text(
        _jsonl_text([native_main]), encoding="utf-8"
    )
    (telemetry / "proxy_physical_requests.jsonl").write_text(
        _jsonl_text([_proxy_terminal_row(attempt_id="att_sealed_main")]),
        encoding="utf-8",
    )
    (telemetry / "run_metadata.json").write_text(
        json.dumps(
            {
                "run_id": "run-sealed",
                "host": "codex",
                "deepseek_gateway_used": True,
            }
        ),
        encoding="utf-8",
    )
    (attempt / "seal_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "rq4-seal-v1",
                "run_id": "run-sealed",
                "files": {"telemetry/physical_requests.jsonl": {}},
            }
        ),
        encoding="utf-8",
    )

    def snapshot(root: Path) -> dict[str, tuple[int, bytes]]:
        return {
            path.relative_to(root).as_posix(): (
                path.stat().st_mtime_ns,
                path.read_bytes(),
            )
            for path in sorted(root.rglob("*"))
            if path.is_file()
        }

    before = snapshot(attempt)
    summary = mod.recover_failed_attempt_billing(
        attempt,
        host="codex",
        run_id="run-sealed",
        model_revision="deepseek-flash",
        pricing_dir=pricing_path.parent,
    )
    assert summary["authoritative_billing"]["billing_complete"] is True
    assert summary["total_physical_requests"] == 1
    assert snapshot(attempt) == before
    assert not (telemetry / "authoritative_billing.json").exists()
    assert not (telemetry / "failed_attempt_billing.json").exists()


def test_formal_gateway_incomplete_billing_is_blocked(tmp_path: Path) -> None:
    mod = _load_orchestrator()
    pricing_path = _write_formal_three_schedule_pricing(tmp_path / "pricing")
    run_dir = tmp_path / "run_blocked"
    telemetry = run_dir / "telemetry"
    telemetry.mkdir(parents=True)
    (telemetry / "run_metadata.json").write_text(
        json.dumps({"host": "codex"}), encoding="utf-8"
    )
    (telemetry / "physical_requests.jsonl").write_text(
        _jsonl_text(
            [
                mod.build_physical_request_row(
                    run_id="run-blocked",
                    actor_id="main",
                    request_id="native-only",
                    attempt_no=1,
                    role=mod.UsageRole.MAIN_AGENT,
                    model_id="deepseek-flash",
                    price_version="v1",
                    status="ok",
                    input_tokens=100,
                    output_tokens=10,
                    cache_read_tokens=0,
                    cache_write_tokens=0,
                    input_includes_cache=False,
                    read_applicable=True,
                    write_applicable=True,
                )
            ]
        ),
        encoding="utf-8",
    )
    rpaths = SimpleNamespace(run_dir=run_dir, telemetry_dir=telemetry)
    payload = mod._write_run_authoritative_billing(
        rpaths,
        pricing_path=pricing_path,
        require_gateway=True,
        formal_required=True,
    )
    assert payload["billing_complete"] is False
    assert payload["formal_billing_blocked"] is True
    assert payload["formal_three_schedule_billing_verified"] is False
    assert payload["formal_billing_complete"] is False
    assert payload["formal_billing_warnings"]
    assert any(
        "formal_billing_blocked" in warning
        for warning in payload["formal_billing_warnings"]
    )
    artifact = json.loads(
        (telemetry / "authoritative_billing.json").read_text(encoding="utf-8")
    )
    assert artifact["formal_billing_blocked"] is True
    assert artifact["status"] == "blocked_incomplete"


def test_single_pricing_file_records_non_formal_fallback(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    pricing_path = _write_formal_three_schedule_pricing(tmp_path / "pricing")
    (pricing_path.parent / "pricing_v2_ds_public_peak.json").unlink()
    (pricing_path.parent / "pricing_v2_ds_public_offpeak.json").unlink()
    run_dir = tmp_path / "run_fallback"
    telemetry = run_dir / "telemetry"
    telemetry.mkdir(parents=True)
    rpaths = SimpleNamespace(run_dir=run_dir, telemetry_dir=telemetry)
    payload = mod._write_run_authoritative_billing(
        rpaths,
        pricing_path=pricing_path,
        require_gateway=False,
        formal_required=False,
    )
    assert payload["status"] == "non_formal_fallback"
    assert payload["formal_three_schedule_billing_verified"] is False
    assert payload["formal_billing_complete"] is False
    assert payload["billing_complete"] is False
    assert payload["reason"] == "missing_frozen_pricing_tables"
    assert sorted(payload["missing_pricing_files"]) == [
        "pricing_v2_ds_public_offpeak.json",
        "pricing_v2_ds_public_peak.json",
    ]
    assert payload["formal_billing_warnings"]
    artifact = json.loads(
        (telemetry / "authoritative_billing.json").read_text(encoding="utf-8")
    )
    assert artifact["formal_three_schedule_billing_verified"] is False


def test_p0_08_actor_scoped_authorization_never_leaks_to_other_actor() -> None:
    mod = _load_orchestrator()
    tracker = mod.UniversalTrustedFactsTracker(host="claude")
    tracker.record_authorization("actor_a", True)
    assert tracker._authorization_for("actor_a") is True
    assert tracker._authorization_for("actor_b") is None
    tracker.record_authorization("actor_a", False)
    assert tracker._authorization_for("actor_a") is False
    assert tracker._authorization_for("actor_b") is None

    wildcard = mod.UniversalTrustedFactsTracker(host="claude")
    wildcard.record_authorization(True)
    assert wildcard._authorization_for("actor_a") is True
    assert wildcard._authorization_for("actor_b") is True
    wildcard.record_authorization(False)
    assert wildcard.has_explicit_authorization is False
    assert wildcard._authorization_for("actor_a") is False
    assert wildcard._authorization_for("actor_b") is False


def test_p0_08_cross_actor_write_invalidates_other_actor_cached_read(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    cwd = str(tmp_path)
    platform = "windows" if os.name == "nt" else "posix"
    tracker = mod.UniversalTrustedFactsTracker(host="claude")
    target = str(tmp_path / "a.py")

    def actor_session(actor: str) -> Any:
        return SimpleNamespace(
            binding=SimpleNamespace(
                scope=("claude", "run_p0_08", "ses_p0_08", actor, 0),
                path_platform=platform,
            ),
            governor=SimpleNamespace(proof_epoch=0),
        )

    def claude_hook(
        name: str,
        *,
        call_id: str,
        tool_name: str,
        tool_input: dict[str, Any],
        tool_response: object | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "hook_event_name": name,
            "session_id": "ses_p0_08",
            "tool_use_id": call_id,
            "tool_name": tool_name,
            "tool_input": tool_input,
            "cwd": cwd,
        }
        if tool_response is not None:
            payload["tool_response"] = tool_response
        return {"kind": "hook", "payload": payload}

    read_input = {"file_path": target}
    actor_a = actor_session("actor_a")
    actor_b = actor_session("actor_b")

    tracker.enrich_event(
        actor_a,
        claude_hook(
            "PostToolUse",
            call_id="a-read-1",
            tool_name="Read",
            tool_input=read_input,
            tool_response="alpha\nbeta\n",
        ),
    )
    assert "a-read-1" in tracker._reads_by_call_id
    tracker.mark_tool_result_visible("a-read-1")

    before_write = tracker.enrich_event(
        actor_a,
        claude_hook(
            "PreToolUse",
            call_id="a-read-probe-1",
            tool_name="Read",
            tool_input=read_input,
        ),
    )
    before_facts = before_write["trusted_facts"]
    assert before_facts["producer"] == "a-read-1"
    assert before_facts["flags"]["unchanged"] is True
    assert before_facts["flags"]["effects_safe"] is True

    write_input = {
        "file_path": target,
        "old_string": "alpha",
        "new_string": "gamma",
    }
    tracker.enrich_event(
        actor_b,
        claude_hook(
            "PreToolUse",
            call_id="b-write-1",
            tool_name="Edit",
            tool_input=write_input,
        ),
    )
    tracker.enrich_event(
        actor_b,
        claude_hook(
            "PostToolUse",
            call_id="b-write-1",
            tool_name="Edit",
            tool_input=write_input,
            tool_response={
                "filePath": target,
                "oldString": "alpha",
                "newString": "gamma",
            },
        ),
    )
    assert "a-read-1" not in tracker._reads_by_call_id

    after_write = tracker.enrich_event(
        actor_a,
        claude_hook(
            "PreToolUse",
            call_id="a-read-probe-2",
            tool_name="Read",
            tool_input=read_input,
        ),
    )
    after_facts = after_write["trusted_facts"]
    assert "producer" not in after_facts
    after_flags = after_facts.get("flags") or {}
    assert after_flags.get("unchanged") is not True
    assert after_flags.get("effects_safe") is not True


def test_p0_08_attach_decision_batch_id_overrides_forged_payload() -> None:
    mod = _load_orchestrator()
    tracker = mod.UniversalTrustedFactsTracker(host="claude")
    tracker.observe_upstream_evidence(
        {
            "status": "completed",
            "http_status": 200,
            "response_call_batch": {
                "decision_batch_id": "r_ok",
                "emitted_tool_call_ids": ["call_1"],
            },
        }
    )
    assert tracker.decision_batch_id_for("call_1") == "r_ok"
    out = tracker._attach_decision_batch_id(
        {
            "kind": "hook",
            "payload": {
                "decision_batch_id": "forged",
                "tool_use_id": "call_1",
            },
        },
        "call_1",
    )
    assert out["decision_batch_id"] == "r_ok"
    assert out["payload"]["decision_batch_id"] == "r_ok"


def test_p0_09_ranged_read_emdash_summary_and_short_unproven_range() -> None:
    mod = _load_orchestrator()
    tool_input = {"file_path": "/repo/a.py", "offset": 101, "limit": 50}
    short_body = "\n".join(f"line {i}" for i in range(101, 150))
    for summary in (
        "Showing lines 101—149 of 1000",
        "Showing lines 101−149 of 1000",
        "Showing lines 101 to 149 of 1000",
    ):
        ranges, complete, truncated, full_file = mod._read_returned_ranges(
            tool_input, short_body + "\n" + summary
        )
        assert ranges == ()
        assert complete is False
        assert truncated is True
        assert full_file is False
        assert (
            mod._classify_read_completeness(
                complete=complete, truncated=truncated, full_file=full_file
            )
            == "host_truncated"
        )

    ranges, complete, truncated, full_file = mod._read_returned_ranges(
        tool_input, short_body
    )
    assert ranges == ()
    assert complete is False
    assert truncated is False
    assert full_file is False
    assert (
        mod._classify_read_completeness(
            complete=complete, truncated=truncated, full_file=full_file
        )
        == "unknown"
    )


def test_p0_10_enrich_claude_rejects_null_and_explicit_error_read_evidence(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    cwd = str(tmp_path)
    platform = "windows" if os.name == "nt" else "posix"
    tracker = mod.UniversalTrustedFactsTracker(host="claude")
    target = str(tmp_path / "a.py")

    def post_tool_use(call_id: str, tool_response: object) -> dict[str, Any]:
        return {
            "kind": "hook",
            "payload": {
                "hook_event_name": "PostToolUse",
                "session_id": "ses_p0_10",
                "tool_use_id": call_id,
                "tool_name": "Read",
                "tool_input": {"file_path": target},
                "tool_response": tool_response,
                "cwd": cwd,
            },
        }

    null_out = tracker._enrich_claude(
        None,
        post_tool_use("null-read", {"filePath": None}),
        platform=platform,
        actor="main",
        epoch=0,
    )
    assert null_out["trusted_facts"]["call_succeeded"] is None
    assert "null-read" not in tracker._reads_by_call_id

    error_out = tracker._enrich_claude(
        None,
        post_tool_use(
            "error-read",
            {"file": {"content": "x = 1\n"}, "error": "disk full"},
        ),
        platform=platform,
        actor="main",
        epoch=0,
    )
    assert error_out["trusted_facts"]["call_succeeded"] is False
    assert "error-read" not in tracker._reads_by_call_id


def test_p0_10_claude_boolean_or_empty_object_error_never_produces_success_proof(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    from src.engine.agent_adapters import claude_online

    cwd = str(tmp_path)
    target = str(tmp_path / "a.py")
    for index, error_value in enumerate((True, {})):
        tracker = mod.UniversalTrustedFactsTracker(host="claude")
        call_id = f"err-{index}"
        payload = {
            "hook_event_name": "PostToolUse",
            "session_id": "ses_p0_10_bool",
            "tool_use_id": call_id,
            "tool_name": "Read",
            "tool_input": {"file_path": target},
            "tool_response": {
                "file": {"content": "x = 1\n"},
                "error": error_value,
            },
            "cwd": cwd,
        }
        ev = claude_online.parse_claude_hook_payload(payload)
        assert claude_online._result_status(ev) in {"error", "unknown"}
        post = claude_online.to_post_result_event(ev, seq=0)
        assert post.result_status in {"error", "unknown"}
        assert post.status != "success"

        out = tracker.enrich_event(None, {"kind": "hook", "payload": payload})
        facts = out["trusted_facts"]
        assert facts.get("call_succeeded") in (False, None)
        assert facts.get("call_succeeded") is not True
        assert call_id not in tracker._reads_by_call_id

        retry = tracker.enrich_event(
            None,
            {
                "kind": "hook",
                "payload": {
                    "hook_event_name": "PreToolUse",
                    "session_id": "ses_p0_10_bool",
                    "tool_use_id": f"{call_id}-retry",
                    "tool_name": "Read",
                    "tool_input": {"file_path": target},
                    "cwd": cwd,
                },
            },
        )
        assert "producer" not in retry["trusted_facts"]


def test_p0_08a_gateway_exchange_http_200_unknown_status_does_not_mark_visible() -> None:
    mod = _load_orchestrator()
    tracker = mod.UniversalTrustedFactsTracker(host="claude")
    rec = tracker._record_read_completion(
        host="claude",
        call_id="observed-1",
        attempt_id="observed-1",
        target="/repo/a.py",
        selector="read",
        digest="digest-1",
        actor="main",
        epoch=0,
        source_id="claude_post_tool_use",
        ranges=((1, 1),),
        complete=True,
        truncated=False,
        full_file=True,
        operation="file_read",
        status="success",
        tool_name="Read",
    )
    assert rec is not None
    for status in ("unknown", "pending", "in_progress", None):
        tracker.observe_upstream_evidence(
            {
                "http_status": 200,
                "status": status,
                "response_call_batch": {
                    "decision_batch_id": "untrusted-batch",
                    "emitted_tool_call_ids": ["call-unknown"],
                    "observed_tool_result_call_ids": ["observed-1"],
                },
            }
        )
        assert rec.model_visible is False
        assert rec.visibility_source == "unknown"
        assert tracker.decision_batch_id_for("call-unknown") is None

    tracker.observe_upstream_evidence(
        {
            "http_status": 500,
            "status": "completed",
            "response_call_batch": {
                "decision_batch_id": "bad-http-batch",
                "emitted_tool_call_ids": ["call-bad-http"],
                "observed_tool_result_call_ids": ["observed-1"],
            },
        }
    )
    assert rec.model_visible is False
    assert tracker.decision_batch_id_for("call-bad-http") is None

    tracker.observe_upstream_evidence(
        {
            "http_status": 200,
            "status": "completed",
            "response_call_batch": {
                "decision_batch_id": "real-batch",
                "emitted_tool_call_ids": ["call-real"],
                "observed_tool_result_call_ids": ["observed-1"],
            },
        }
    )
    assert rec.model_visible is True
    assert rec.visibility_source == "upstream_evidence"
    assert tracker.decision_batch_id_for("call-real") == "real-batch"


def test_p0_08b_cross_actor_unknown_write_and_late_arriving_read_cannot_block(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    cwd = str(tmp_path)
    platform = "windows" if os.name == "nt" else "posix"
    target = str(tmp_path / "a.py")

    def actor_session(actor: str) -> Any:
        return SimpleNamespace(
            binding=SimpleNamespace(
                scope=("claude", "run_p0_08b", "ses_p0_08b", actor, 0),
                path_platform=platform,
            ),
            governor=SimpleNamespace(proof_epoch=0),
        )

    def claude_hook(
        name: str,
        *,
        call_id: str,
        tool_name: str,
        tool_input: dict[str, Any],
        tool_response: object | None = None,
        include_response: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "hook_event_name": name,
            "session_id": "ses_p0_08b",
            "tool_use_id": call_id,
            "tool_name": tool_name,
            "tool_input": tool_input,
            "cwd": cwd,
        }
        if include_response:
            payload["tool_response"] = tool_response
        return {"kind": "hook", "payload": payload}

    actor_a = actor_session("actor_a")
    actor_b = actor_session("actor_b")
    read_input = {"file_path": target}
    write_input = {"file_path": target, "content": "x"}

    # An unknown write result (null tool_response) invalidates the other
    # actor's cached read and advances the write fence.
    tracker = mod.UniversalTrustedFactsTracker(host="claude")
    tracker.enrich_event(
        actor_a,
        claude_hook(
            "PostToolUse",
            call_id="a-read-1",
            tool_name="Read",
            tool_input=read_input,
            tool_response="alpha\nbeta\n",
        ),
    )
    assert "a-read-1" in tracker._reads_by_call_id
    tracker.mark_tool_result_visible("a-read-1")
    tracker.enrich_event(
        actor_b,
        claude_hook(
            "PreToolUse",
            call_id="b-write-unknown",
            tool_name="Write",
            tool_input=write_input,
            include_response=False,
        ),
    )
    assert ("actor_b", "b-write-unknown") in tracker._pending_side_effects
    tracker.enrich_event(
        actor_b,
        claude_hook(
            "PostToolUse",
            call_id="b-write-unknown",
            tool_name="Write",
            tool_input=write_input,
            tool_response=None,
        ),
    )
    assert "a-read-1" not in tracker._reads_by_call_id
    assert ("actor_b", "b-write-unknown") not in tracker._pending_side_effects
    probe = tracker.enrich_event(
        actor_a,
        claude_hook(
            "PreToolUse",
            call_id="a-probe-1",
            tool_name="Read",
            tool_input=read_input,
            include_response=False,
        ),
    )
    probe_facts = probe["trusted_facts"]
    assert "producer" not in probe_facts
    probe_flags = probe_facts.get("flags") or {}
    assert probe_flags.get("unchanged") is not True
    assert probe_flags.get("effects_safe") is not True

    # An unknown-scope (shell) write invalidates every cached read.
    tracker.enrich_event(
        actor_a,
        claude_hook(
            "PostToolUse",
            call_id="a-read-2",
            tool_name="Read",
            tool_input=read_input,
            tool_response="gamma\n",
        ),
    )
    assert "a-read-2" in tracker._reads_by_call_id
    shell_input = {"command": "python -c 'print(1)'"}
    tracker.enrich_event(
        actor_b,
        claude_hook(
            "PreToolUse",
            call_id="b-shell-unknown",
            tool_name="Bash",
            tool_input=shell_input,
            include_response=False,
        ),
    )
    assert tracker._pending_side_effects[("actor_b", "b-shell-unknown")] is None
    tracker.enrich_event(
        actor_b,
        claude_hook(
            "PostToolUse",
            call_id="b-shell-unknown",
            tool_name="Bash",
            tool_input=shell_input,
            tool_response={},
        ),
    )
    assert "a-read-2" not in tracker._reads_by_call_id

    # A read that arrives after a cross-actor write is stale and can never
    # become a reusable producer.
    late_tracker = mod.UniversalTrustedFactsTracker(host="claude")
    late_tracker.enrich_event(
        actor_a,
        claude_hook(
            "PreToolUse",
            call_id="a-late-read",
            tool_name="Read",
            tool_input=read_input,
            include_response=False,
        ),
    )
    assert ("actor_a", "a-late-read") in late_tracker._in_flight_start_write_seq
    edit_input = {
        "file_path": target,
        "old_string": "alpha",
        "new_string": "gamma",
    }
    late_tracker.enrich_event(
        actor_b,
        claude_hook(
            "PreToolUse",
            call_id="b-edit",
            tool_name="Edit",
            tool_input=edit_input,
            include_response=False,
        ),
    )
    late_tracker.enrich_event(
        actor_b,
        claude_hook(
            "PostToolUse",
            call_id="b-edit",
            tool_name="Edit",
            tool_input=edit_input,
            tool_response={
                "filePath": target,
                "oldString": "alpha",
                "newString": "gamma",
            },
        ),
    )
    late_tracker.enrich_event(
        actor_a,
        claude_hook(
            "PostToolUse",
            call_id="a-late-read",
            tool_name="Read",
            tool_input=read_input,
            tool_response="alpha\nbeta\n",
        ),
    )
    assert "a-late-read" not in late_tracker._reads_by_call_id
    assert (
        "actor_a",
        "a-late-read",
    ) not in late_tracker._in_flight_start_write_seq
    late_probe = late_tracker.enrich_event(
        actor_a,
        claude_hook(
            "PreToolUse",
            call_id="a-probe-late",
            tool_name="Read",
            tool_input=read_input,
            include_response=False,
        ),
    )
    assert "producer" not in late_probe["trusted_facts"]


def test_p0_08c_unmapped_forged_decision_batch_id_is_stripped_and_codex_ignores_unverified_ref_batch_id(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    cwd = str(tmp_path)
    platform = "windows" if os.name == "nt" else "posix"
    tracker = mod.UniversalTrustedFactsTracker(host="claude")
    unmapped_event = {
        "kind": "hook",
        "decision_batch_id": "forged-outer",
        "batch_id": "forged-outer-batch",
        "payload": {
            "decision_batch_id": "forged-inner",
            "batch_id": "forged-inner-batch",
            "tool_use_id": "unmapped-call",
        },
    }
    out = tracker._attach_decision_batch_id(unmapped_event, "unmapped-call")
    assert "decision_batch_id" not in out
    assert "batch_id" not in out
    assert "decision_batch_id" not in out["payload"]
    assert "batch_id" not in out["payload"]
    assert unmapped_event["payload"]["decision_batch_id"] == "forged-inner"

    tracker.observe_upstream_evidence(
        {
            "status": "completed",
            "http_status": 200,
            "response_call_batch": {
                "decision_batch_id": "real-batch",
                "emitted_tool_call_ids": ["mapped-call"],
            },
        }
    )
    mapped = tracker._attach_decision_batch_id(
        {
            "kind": "hook",
            "payload": {
                "decision_batch_id": "forged-inner",
                "batch_id": "forged-inner-batch",
            },
        },
        "mapped-call",
    )
    assert mapped["decision_batch_id"] == "real-batch"
    assert mapped["payload"]["decision_batch_id"] == "real-batch"
    assert "batch_id" not in mapped["payload"]

    cx_tracker = mod.UniversalTrustedFactsTracker(host="codex")
    cx_session = SimpleNamespace(
        binding=SimpleNamespace(
            scope=("codex", "run_p0_08c", "ses_p0_08c", "main", 0),
            path_platform=platform,
        ),
        governor=SimpleNamespace(proof_epoch=0),
    )
    target = str(tmp_path / "cx.py")
    forged_codex = {
        "kind": "hook",
        "payload": {
            "hook_event_name": "PostToolUse",
            "session_id": "ses_p0_08c",
            "turn_id": "turn-1",
            "tool_use_id": "cx-forged",
            "tool_name": "Read",
            "tool_input": {"file_path": target},
            "tool_response": "content",
            "cwd": cwd,
            "decision_batch_id": "forged-ref-batch",
            "references": {"batch_id": "forged-nested-batch"},
        },
    }
    forged_out = cx_tracker.enrich_event(cx_session, forged_codex)
    assert "decision_batch_id" not in forged_out
    assert "decision_batch_id" not in forged_out["payload"]
    assert "batch_id" not in forged_out["payload"]
    assert "decision_batch_id" not in forged_out["payload"]["references"]
    assert "batch_id" not in forged_out["payload"]["references"]
    assert cx_tracker._reads_by_call_id["cx-forged"].batch_id == ""

    cx_tracker.observe_upstream_evidence(
        {
            "status": "completed",
            "http_status": 200,
            "response_call_batch": {
                "decision_batch_id": "real-codex-batch",
                "emitted_tool_call_ids": ["cx-mapped"],
            },
        }
    )
    mapped_codex = cx_tracker.enrich_event(
        cx_session,
        {
            "kind": "hook",
            "payload": {
                "hook_event_name": "PostToolUse",
                "session_id": "ses_p0_08c",
                "turn_id": "turn-1",
                "tool_use_id": "cx-mapped",
                "tool_name": "Read",
                "tool_input": {"file_path": target},
                "tool_response": "content",
                "cwd": cwd,
            },
        },
    )
    assert mapped_codex["payload"]["decision_batch_id"] == "real-codex-batch"
    assert (
        cx_tracker._reads_by_call_id["cx-mapped"].batch_id
        == "real-codex-batch"
    )


def test_p0_09_unrecognized_dotdot_summary_and_contradictory_file_line_metadata_fail_closed() -> None:
    mod = _load_orchestrator()
    tool_input = {"offset": 101, "limit": 50}
    short_body = "\n".join(f"line {i}" for i in range(101, 150))
    for summary in (
        "Showing lines 101..149 of 1000",
        "Showing lines 101...149 of 1000",
    ):
        ranges, complete, truncated, full_file = mod._read_returned_ranges(
            tool_input, short_body + "\n" + summary
        )
        assert ranges == ()
        assert complete is False
        assert truncated is True
        assert full_file is False

    malformed = short_body + "\nShowing lines 101 to ? of 1000"
    ranges, complete, truncated, full_file = mod._read_returned_ranges(
        tool_input, malformed
    )
    assert (ranges, complete, truncated, full_file) == (
        (),
        False,
        False,
        False,
    )

    lines = "\n".join(f"line {i}" for i in range(101, 151))
    contradictory_cases = (
        {
            "content": lines,
            "startLine": 101,
            "numLines": 49,
            "totalLines": 1000,
        },
        {
            "content": lines,
            "startLine": 1,
            "numLines": 50,
            "totalLines": 1000,
        },
        {
            "content": lines,
            "startLine": 101,
            "numLines": 50,
            "totalLines": 120,
        },
        {
            "content": lines,
            "startLine": 0,
            "numLines": 50,
            "totalLines": 1000,
        },
        {
            "content": lines,
            "startLine": 101,
            "numLines": "50",
            "totalLines": 1000,
        },
        {
            "content": lines,
            "startLine": 101,
            "numLines": 50,
            "totalLines": -1,
        },
    )
    for file_meta in contradictory_cases:
        ranges, complete, truncated, full_file = mod._read_returned_ranges(
            tool_input, {"file": file_meta}
        )
        assert (ranges, complete, truncated, full_file) == (
            (),
            False,
            False,
            False,
        )

    summary_text = lines + "\nShowing lines 101-150 of 1000"
    ranges, complete, truncated, full_file = mod._read_returned_ranges(
        tool_input,
        {
            "file": {
                "content": summary_text,
                "startLine": 101,
                "numLines": 50,
                "totalLines": 2000,
            }
        },
    )
    assert (ranges, complete, truncated, full_file) == (
        (),
        False,
        False,
        False,
    )


def test_b5_04_successful_write_records_b1_producer_and_identical_rewrite_passes_proof_chain(
    tmp_path: Path,
) -> None:
    from src.engine.agent_adapters.claude_online import (
        parse_claude_hook_payload,
        to_pending_call_and_event,
    )
    from src.engine.balance.online_proof import ProofIndex, Scope
    from src.engine.balance.safety import CandidateContract

    mod = _load_orchestrator()
    platform = "windows" if os.name == "nt" else "posix"
    cwd = str(tmp_path)
    target = str(tmp_path / "a.py")
    tracker = mod.UniversalTrustedFactsTracker(host="claude")
    tracker.record_authorization("main", True)
    omit = object()

    def hook(
        name: str,
        call_id: str,
        *,
        content: str = "x",
        tool_response: object = omit,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "hook_event_name": name,
            "session_id": "ses_b5_04",
            "tool_use_id": call_id,
            "tool_name": "Write",
            "tool_input": {"file_path": target, "content": content},
            "cwd": cwd,
        }
        if tool_response is not omit:
            payload["tool_response"] = tool_response
        return {"kind": "hook", "payload": payload}

    first_event = hook(
        "PostToolUse",
        "write-1",
        tool_response={"filePath": target, "content": "x"},
    )
    first_out = tracker.enrich_event(None, first_event)
    post_facts = first_out["trusted_facts"]
    assert post_facts.get("operation") == "file_edit"
    assert post_facts.get("selector") == "write"
    assert post_facts.get("status") == "success"
    assert post_facts.get("ref")
    assert "write-1" in tracker._reads_by_call_id

    tracker.observe_upstream_evidence(
        {
            "status": "completed",
            "http_status": 200,
            "response_call_batch": {
                "observed_tool_result_call_ids": ["write-1"],
            },
        }
    )
    assert tracker._reads_by_call_id["write-1"].model_visible is True

    retry_event = hook("PreToolUse", "write-2")
    retry_ev = parse_claude_hook_payload(retry_event["payload"])
    retry_call, _ = to_pending_call_and_event(retry_ev, seq=0)
    retry_out = tracker.enrich_event(None, retry_event)
    pre_facts = retry_out["trusted_facts"]
    assert pre_facts.get("producer") == "write-1"
    assert pre_facts.get("operation") == "file_edit"
    assert pre_facts.get("selector") == "write"
    assert pre_facts["flags"]["effects_safe"] is True
    assert pre_facts["flags"]["unchanged"] is True
    assert pre_facts["flags"]["visible"] is True
    assert pre_facts["flags"]["transport"] is True

    index = ProofIndex(
        Scope(
            host="claude",
            run="run_b5_04",
            session="ses_b5_04",
            actor="main",
            generation=0,
            platform=platform,
        )
    )
    assert index.record_result("write-1", post_facts) is True
    proof = index.prepare("write-2", retry_call, pre_facts)
    assert proof is not None
    assert proof.producer == "write-1"
    assert proof.operation == "file_edit"
    common = index.common_gate(proof, is_final_deliverable=False)
    assert common.passed is True, common.reason
    ref = post_facts["ref"]
    contract = CandidateContract(
        candidate_id="cand-b5-04",
        target_id=proof.target,
        redundancy_type="noop_rewrite",
        detection_evidence={
            "target": proof.target,
            "prior_tool_use_id": ref,
            "source_id": proof.source_id,
        },
        replacement_ref=ref,
        treatment_set=frozenset({proof.target}),
        evidence_level="structural",
    )
    r1 = index.r1_gate(proof, contract, now=time.time())
    assert r1.passed is True, r1.reason

    # An intervening write invalidates the recorded producer.
    tracker.enrich_event(
        None,
        hook(
            "PostToolUse",
            "write-other",
            content="y",
            tool_response={"filePath": target, "content": "y"},
        ),
    )
    assert "write-1" not in tracker._reads_by_call_id
    after_event = hook("PreToolUse", "write-3")
    after_out = tracker.enrich_event(None, after_event)
    after_facts = after_out["trusted_facts"]
    assert "producer" not in after_facts
    after_ev = parse_claude_hook_payload(after_event["payload"])
    after_call, _ = to_pending_call_and_event(after_ev, seq=0)
    assert index.prepare("write-3", after_call, after_facts) is None

    # Partial edits never become safe no-op write producers.
    edit_tracker = mod.UniversalTrustedFactsTracker(host="claude")
    edit_out = edit_tracker.enrich_event(
        None,
        {
            "kind": "hook",
            "payload": {
                "hook_event_name": "PostToolUse",
                "session_id": "ses_b5_04_edit",
                "tool_use_id": "edit-1",
                "tool_name": "Edit",
                "tool_input": {
                    "file_path": target,
                    "old_string": "x",
                    "new_string": "y",
                    "content": "y",
                },
                "tool_response": {
                    "filePath": target,
                    "oldString": "x",
                    "newString": "y",
                },
                "cwd": cwd,
            },
        },
    )
    edit_facts = edit_out["trusted_facts"]
    assert "operation" not in edit_facts
    assert "edit-1" not in edit_tracker._reads_by_call_id


def test_claude_read_hook_denial_via_tool_result_meta_reconciles_unstarted(
    tmp_path: Path,
) -> None:
    from src.harness.native_log_converter import convert_claude_native_logs

    call_id = "call_read_iso_1"
    reason = "Blocked: access outside your isolated workspace is prohibited."
    stream_path = tmp_path / "native_stream.jsonl"
    stream_path.write_text(
        "\n".join(
            json.dumps(row, ensure_ascii=False)
            for row in (
                {
                    "type": "assistant",
                    "session_id": "ses-cl-iso",
                    "requestId": "req-cl-iso-1",
                    "message": {
                        "id": "msg-cl-iso-1",
                        "role": "assistant",
                        "stop_reason": "tool_use",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": call_id,
                                "name": "Read",
                                "input": {"file_path": "C:\\outside\\secret.txt"},
                            }
                        ],
                        "usage": {"input_tokens": 10, "output_tokens": 5},
                    },
                },
                {
                    "type": "user",
                    "session_id": "ses-cl-iso",
                    "message": {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": call_id,
                                "content": reason,
                                "is_error": True,
                            }
                        ],
                    },
                    "tool_result_meta": [
                        {
                            "id": call_id,
                            "non_execution_kind": "permission-rule",
                            "refused_by": "hook",
                            "permission_decision": {
                                "decision": "reject",
                                "source": "hook",
                                "reason_type": "hook",
                            },
                        }
                    ],
                },
            )
        )
        + "\n",
        encoding="utf-8",
    )
    converted = convert_claude_native_logs(
        run_id="run_cl_iso",
        model_revision="claude-sonnet-4-5-mock",
        price_version="v1",
        stream_json_path=stream_path,
    )
    mod = _load_orchestrator()
    flusher = SimpleNamespace(
        _denied_rows=[
            {
                "call_id": call_id,
                "tool_name": "Read",
                "session_id": "ses-cl-iso",
                "reason": reason,
            }
        ]
    )
    observer = mod.UniversalDeniedObserver("claude", flusher)
    warnings = observer.reconcile_execution(converted.events)
    assert warnings == []
    row = flusher._denied_rows[0]
    assert row["execution_state"] == "confirmed_unstarted"
    assert row["confirmed_unstarted"] is True
    assert row["denied_before_start"] is True
    assert "execution_contradicted" not in row


def test_run_reads_private_task_assets_and_formal_task_is_not_judged_in_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round four: assets are copied per run, W1 keeps W0 bytes, formal tasks need no judge."""
    import hashlib

    mod, launchers, exp_root, _w0, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "assets"
    )
    manifest_schema, workspace_packer = _load_packer()
    assets = exp_root / "caches" / "task_assets"
    (assets / "TA").mkdir(parents=True)
    (assets / "TA" / "corpus.jsonl").write_bytes(b"orig\n")
    (assets / "TA" / "stale.tmp.json").write_bytes(b"left by another run")
    (exp_root / "caches" / "task_assets_manifest.json").write_text(json.dumps({"assets": {"TA": {
        "files": {"corpus.jsonl": hashlib.sha256(b"orig\n").hexdigest()}}}}), encoding="utf-8")
    src = exp_root / "_seed_assets"
    src.mkdir()
    index_text = json.dumps({"root": str(assets / "TA")})
    (src / "INDEX.json").write_text(index_text, encoding="utf-8")
    task_dir = exp_root / "tasks_eval" / "T9999_formal"
    meta = manifest_schema.W0Manifest(
        task_id="T9999_formal", origin_mode="exact", source_batch="benchmark_498",
        initial_r_task_big="代码工程", initial_r_task_sub="代码理解与审查",
        prohibitions=(), w0_tree_sha256="0" * 64, source_repo="local/smoke",
    )
    workspace_packer.seal_w0_snapshot(src, "Summarize the corpus.", meta, task_dir)
    (task_dir / "judge_pkg").mkdir()
    (task_dir / "judge_pkg" / "judge_spec.json").write_text(
        json.dumps({"task_id": "T9999_formal", "judge_entry": None, "artifact_modality": "final_response"}),
        encoding="utf-8",
    )
    seen: dict[str, Any] = {}
    inner = _codex_live_executor(launchers, session_id="s-assets")

    def executor(argv, *, stdin_text, env, cwd, timeout_s):
        root = Path(json.loads((Path(cwd) / "INDEX.json").read_text(encoding="utf-8"))["root"])
        seen["root"] = root
        seen["files"] = sorted(p.name for p in root.iterdir())
        return inner(argv, stdin_text=stdin_text, env=env, cwd=cwd, timeout_s=timeout_s)

    result = mod.run_single_live_trial(**_live_trial_kwargs(
        exp_root, task_dir / "W0", pricing_path, fake_bin,
        task_id="T9999_formal", executor=executor, judge_evaluator=None,
    ))
    assert seen["root"] != assets / "TA" and seen["root"].name == "TA"
    assert seen["files"] == ["corpus.jsonl"]
    assert not seen["root"].exists()  # private copy removed after the run
    assert sorted(p.name for p in (assets / "TA").iterdir()) == ["corpus.jsonl", "stale.tmp.json"]
    w1 = json.loads((result.run_paths.w1_dir / "w1_manifest.json").read_text(encoding="utf-8"))
    assert w1["modified_files"] == [] and w1["w1_tree_sha256"] == w1["w0_tree_sha256"]
    assert w1["base_ref"] == "tasks_eval/T9999_formal/W0"
    verdict = json.loads(result.run_paths.verdict_path.read_text(encoding="utf-8"))
    assert verdict["reason"] == "judged_offline_no_in_run_judge_entry"


_AGENT_PY_BASE = Path(r"E:\rq4-experiments\tools\agent-python\base")


@pytest.mark.skipif(
    os.name != "nt" or not (_AGENT_PY_BASE / "python.exe").is_file(),
    reason="agent Python base not built",
)
def test_run_gives_agent_its_own_python_and_deletes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Round four: the agent's python/pip is a per-run venv; the bridge keeps RQ4_PYTHON_BIN."""
    mod, launchers, exp_root, w0, pricing_path, fake_bin = _stage2_fixture(
        tmp_path, monkeypatch, "agentpy"
    )
    seen: dict[str, Any] = {}
    inner = _codex_live_executor(launchers, session_id="s-agentpy")

    def executor(argv, *, stdin_text, env, cwd, timeout_s):
        venv = Path(env["VIRTUAL_ENV"])
        seen["venv"] = venv
        seen["path"] = env["PATH"].split(os.pathsep)
        seen["bridge"] = env["RQ4_PYTHON_BIN"]
        seen["python_ok"] = (venv / "Scripts" / "python.exe").is_file()
        # What an agent's `pip install` would leave behind.
        (venv / "Lib" / "site-packages" / "agent_installed.py").write_text("X = 1\n")
        return inner(argv, stdin_text=stdin_text, env=env, cwd=cwd, timeout_s=timeout_s)

    result = mod.run_single_live_trial(**_live_trial_kwargs(
        exp_root, w0, pricing_path, fake_bin, executor=executor,
        agent_python_base=_AGENT_PY_BASE,
    ))
    norm = lambda p: os.path.normcase(os.path.normpath(str(p)))  # noqa: E731
    assert seen["python_ok"]
    path = [norm(p) for p in seen["path"]]
    assert norm(seen["venv"] / "Scripts") in path
    assert norm(launchers._DEFAULT_PYTHON_EXE.parent) not in path
    assert seen["bridge"] == str(launchers._DEFAULT_PYTHON_EXE)
    assert not seen["venv"].exists()  # deleted after the run
    meta = json.loads(result.run_paths.run_metadata_path.read_text(encoding="utf-8"))
    ap = meta["agent_python"]
    assert norm(ap["venv"]) == norm(seen["venv"])
    assert norm(ap["base"]) == norm(_AGENT_PY_BASE)
    assert ap["site_packages_added"] == ["agent_installed.py"]
    assert ap["bridge_python"] == str(launchers._DEFAULT_PYTHON_EXE)


@pytest.mark.parametrize("focused", [False, True])
def test_reasoning_switch_is_not_inherited(focused: bool) -> None:
    env = {"RQ4_FORWARD_REASONING": "1", "PATH": "p"}
    policy = SimpleNamespace(focused_feedback=focused)
    _load_orchestrator().set_reasoning_switch(env, policy)
    assert env == {"PATH": "p", **({"RQ4_FORWARD_REASONING": "1"} if focused else {})}
