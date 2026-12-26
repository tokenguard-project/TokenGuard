from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from src.engine.detection.redundancy.online_runtime import (
    build_stage25_policy,
    config_digest,
    policy_digest,
)
from src.harness.experiment_storage import (
    ensure_experiment_tree,
    resolve_experiment_root,
)

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "tlo_dev", HERE / "test_live_orchestrator.py"
)
tlo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tlo)


def _rows(path):
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _write_pricing(path):
    data = {
        "price_version": "v1",
        "models": {
            "gpt-6.1-sol": {
                "input_per_1m": 0.5,
                "output_per_1m": 1.5,
                "cache_read_per_1m": 0.05,
                "cache_write_per_1m": 0.5,
            },
            "deepseek-chat": {
                "input_per_1m": 0.27,
                "output_per_1m": 1.1,
                "cache_read_per_1m": 0.07,
                "cache_write_per_1m": 0.27,
            },
        },
    }
    path.write_text(json.dumps(data), encoding="utf-8")


def _make_executor(launchers):
    count = [0]

    def run(argv, *, stdin_text, env, cwd, timeout_s):
        from src.harness.hooks.codex_hook_cli import _runner_event
        from src.harness.native_session import submit

        del argv, stdin_text, timeout_s
        count[0] += 1
        if count[0] == 1:
            target = str(cwd / "notes.txt")
            write_target = str(cwd / "summary.txt")
            state_dir = Path(env["RQ4_STATE_DIR"])
            base = {
                "session_id": "s-dev",
                "cwd": str(cwd),
                "model": "gpt-6.1-sol",
                "permission_mode": "bypassPermissions",
            }
            events = [
                dict(
                    base,
                    turn_id="turn-1",
                    hook_event_name="UserPromptSubmit",
                    prompt=(
                        "Read notes.txt, summarize it, and write the summary "
                        "to summary.txt."
                    ),
                ),
                dict(
                    base,
                    turn_id="turn-1",
                    hook_event_name="PreToolUse",
                    agent_id="build",
                    tool_name="read_file",
                    tool_input={"path": target},
                    tool_use_id="r1",
                ),
                dict(
                    base,
                    turn_id="turn-1",
                    hook_event_name="PostToolUse",
                    agent_id="build",
                    tool_name="read_file",
                    tool_input={"path": target},
                    tool_use_id="r1",
                    tool_response="alpha\nbeta\ngamma\n",
                ),
                dict(
                    base,
                    turn_id="turn-2",
                    hook_event_name="PreToolUse",
                    agent_id="build",
                    tool_name="read_file",
                    tool_input={"path": target},
                    tool_use_id="r2",
                ),
                dict(
                    base,
                    turn_id="turn-2",
                    hook_event_name="PreToolUse",
                    agent_id="build",
                    tool_name="Write",
                    tool_input={
                        "file_path": write_target,
                        "content": "alpha\nbeta\ngamma\n",
                    },
                    tool_use_id="w1",
                ),
                dict(
                    base,
                    turn_id="turn-2",
                    hook_event_name="PostToolUse",
                    agent_id="build",
                    tool_name="Write",
                    tool_input={
                        "file_path": write_target,
                        "content": "alpha\nbeta\ngamma\n",
                    },
                    tool_use_id="w1",
                    tool_response="written",
                ),
            ]
            for event in events:
                submit(state_dir, "codex", _runner_event(event), timeout_ms=2000)
        number = count[0]
        stream = [
            {"type": "thread.started", "thread_id": "s-dev"},
            {"type": "turn.started"},
            {
                "type": "item.completed",
                "item": {
                    "id": "m" + str(number),
                    "type": "agent_message",
                    "text": "done",
                },
            },
            {
                "type": "turn.completed",
                "usage": {
                    "input_tokens": 10 * number,
                    "cached_input_tokens": 0,
                    "cache_write_input_tokens": 0,
                    "output_tokens": 5 * number,
                    "reasoning_output_tokens": 0,
                },
            },
        ]
        stdout = "\n".join(json.dumps(item) for item in stream) + "\n"
        return launchers.SubprocessAttemptResult(
            returncode=0,
            stdout=stdout,
            stderr="",
            final_text="done",
            timed_out=False,
            native_session_id="s-dev",
        )

    return run


def _run_with_policy(tmp_path, monkeypatch, tag, policy):
    mod = tlo._load_orchestrator()
    launchers = mod._load_launchers_mod()
    exp = resolve_experiment_root(tmp_path / ("e" + tag), allow_test_tmp=True)
    ensure_experiment_tree(exp)
    w0 = tlo._prepare_w0_task(exp, "t" + tag)
    price = exp / "p.json"
    _write_pricing(price)
    fake = tmp_path / "codex"
    fake.write_bytes(b"x")
    fake.chmod(0o755)
    monkeypatch.setenv("RQ4_ALLOW_UNVERIFIED_TEST_BINARY", "1")

    def judge(_session, _workdir):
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

    res = mod.run_single_live_trial(
        exp_root=exp,
        batch_id="b" + tag,
        task_id="t" + tag,
        host="codex",
        arm="full",
        repeat_idx=0,
        run_id="r" + tag,
        w0_dir=w0,
        pricing_path=price,
        repo_root=tlo.ROOT,
        model="gpt-6.1-sol",
        executable_path=fake,
        verify_binary=False,
        executor=_make_executor(launchers),
        policy_config=policy,
        judge_evaluator=judge,
    )
    return mod, res


def _run(tmp_path, monkeypatch, variant):
    tag = variant.replace("-", "_").lower()
    policy = build_stage25_policy(variant)
    _, res = _run_with_policy(tmp_path, monkeypatch, tag, policy)
    return res, policy


@pytest.mark.parametrize("variant", ["V0-D", "V1", "V2a", "V2b"])
def test_stage25_real_trial_wiring_and_traceability(tmp_path, monkeypatch, variant):
    res, policy = _run(tmp_path, monkeypatch, variant)
    digest = policy_digest(policy)
    stage25 = policy.canonical_policy_payload()["stage25"]
    meta = json.loads(res.run_paths.run_metadata_path.read_text(encoding="utf-8"))
    assert meta["policy_digest"] == digest
    assert meta["stage25"] == stage25
    assert meta["arm"] == "full"
    for scope_key, expected in meta["config_digest_by_scope"].items():
        parts = scope_key.split("/")
        scope = (parts[0], parts[1], parts[2], parts[3], int(parts[4]))
        assert expected == config_digest(scope, policy)

    audit = _rows(res.run_paths.audit_jsonl_path)
    assert audit
    assert all(
        row.get("policy_digest") == digest
        for row in audit
        if isinstance(row.get("policy_digest"), str)
    )
    detected = [
        row
        for row in audit
        if row.get("detected") is True and row.get("policy_subtype") == "A.1"
    ]
    assert detected

    summary = next(
        row
        for row in _rows(res.run_paths.semantic_evidence_jsonl_path)
        if row.get("kind") == "semantic_runtime_summary"
    )
    overhead_rows = _rows(
        res.run_paths.telemetry_dir / "tool_overhead_requests.jsonl"
    )
    sent_ids = {
        json.dumps(row.get("attempt_id"))
        for row in overhead_rows
        if row.get("attempt_id")
    }
    assert summary["stage25"] == stage25
    assert summary["semantic_requests"] == len(sent_ids)
    assert summary["semantic_requests"] > 0

    denied = _rows(res.run_paths.denied_attempts_jsonl_path)
    if variant == "V0-D":
        assert res.run_paths.receipts_sqlite_path.is_file()
        assert not denied
        assert all(
            row.get("policy_action") == "observe_only"
            and row.get("allow_execution") is True
            for row in audit
        )
    else:
        assert not denied
        r2_rows = [row for row in audit if row.get("call_id") == "r2"]
        assert r2_rows
        assert all(
            row.get("detected") is True
            and row.get("policy_subtype") == "A.1"
            and row.get("reason_code") == "block_pre:proof_missing"
            and row.get("policy_action") == "observe_only"
            and row.get("allow_execution") is True
            for row in r2_rows
        )


def test_default_policy_metadata_has_no_stage25_field(tmp_path, monkeypatch):
    _, res = _run_with_policy(tmp_path, monkeypatch, "default", None)
    meta = json.loads(res.run_paths.run_metadata_path.read_text(encoding="utf-8"))
    assert "stage25" not in meta
    summary = next(
        row
        for row in _rows(res.run_paths.semantic_evidence_jsonl_path)
        if row.get("kind") == "semantic_runtime_summary"
    )
    assert "stage25" not in summary


def test_v2a_b2_off_v2b_b2_on(tmp_path, monkeypatch):
    def skipped(variant):
        res, _ = _run(tmp_path, monkeypatch, variant)
        return sum(
            1
            for row in _rows(res.run_paths.semantic_evidence_jsonl_path)
            if row.get("kind") == "semantic_step_evidence"
            and row.get("outcome") == "policy_skipped"
            and row.get("reason") == "pre_intent_gate_first_or_mutating"
        )

    assert skipped("V2a") == 0
    assert skipped("V2b") >= 1
