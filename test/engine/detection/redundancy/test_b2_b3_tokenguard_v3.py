"""B2c + B3 TokenGuard-v3 deterministic unit tests.

Covers deterministic post-execute log folding (B2-1), exact-repeat lossless
pointer replacement (B2-2), the F.2 chunked-read merge guide (B2-3), the
stagnation breaker (B3-1), the full-write apply_patch guide (B3-2), the DSH
read envelope unwrapping helper and every Stage 2.5 v3 preset.  Every test is
deterministic and offline.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import pytest

from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.balance.lightweight_loop import LightweightBalanceLoop
from src.engine.detection.redundancy.online_engine import (
    IncrementalUnitDelta,
    OnlineDetectionSession,
)
from src.engine.detection.redundancy.online_governor import (
    OnlineGovernor,
    _AttemptResultFacts,
    _PreRegistration,
)
from src.engine.detection.redundancy.online_policy import (
    InterventionAction,
    OnlinePolicyConfig,
)
from src.engine.detection.redundancy.online_runtime import build_stage25_policy
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.modeling.observation.records import (
    ReplayEvent,
    TraceBundle,
)

RUNNER_DIR = Path(__file__).resolve().parents[4] / "tools" / "rq4-runner"
REPO_ROOT = RUNNER_DIR.parents[1]
for _path in (RUNNER_DIR, REPO_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

TID = "t"
ACTOR = "actor-1"
HOST_CAPABILITIES = frozenset(
    {"pre_tool_deny", "prompt_context", "in_flight_cancel"}
)
_POST_SEQ = itertools.count(1)

_FAIL_CONTENT = (
    "FAILED tests/test_a.py::test_x\n"
    "ERROR at line 12 0xABC123\n"
)


# -- shared fixtures --------------------------------------------------------


def _policy(**overrides) -> OnlinePolicyConfig:
    defaults = {
        "enable_post_execute_folding": False,
        "enable_exact_repeat_pointer_replacement": False,
        "enable_f2_chunk_merge_guide": False,
        "enable_stagnation_breaker": False,
        "enable_full_write_patch_guide": False,
        "post_remind_cooldown_turns": 0,
        "balance_receipt_count_mode": "host_aware_receipt",
    }
    defaults.update(overrides)
    return OnlinePolicyConfig(**defaults)


def _governor(
    policy: OnlinePolicyConfig,
    *,
    host: str = "dsh",
    audit_jsonl_path: Path | str | None = None,
) -> tuple[OnlineGovernor, OnlineDetectionSession]:
    trace = TraceBundle(
        trace_id=TID,
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform="posix",
        calls=(),
        events=(),
    )
    session = OnlineDetectionSession(
        offline_graph_context(trace),
        session_id=trace.trace_id,
        policy=policy,
        detector=RQ1Detector(mode="structure-only"),
        message_units={},
    )
    governor = OnlineGovernor(
        session,
        policy=policy,
        host_capabilities=HOST_CAPABILITIES,
        balance=LightweightBalanceLoop(),
        audit_jsonl_path=audit_jsonl_path,
        scope=(host, "run", TID, ACTOR, 0),
    )
    return governor, session


def _post_result(
    monkeypatch,
    governor: OnlineGovernor,
    session: OnlineDetectionSession,
    *,
    tool_name: str,
    tool_input: dict,
    content: str = "",
    status: str = "success",
    result_status: str | None = None,
    call_succeeded: bool | None = None,
    turn_id: str = "turn-1",
    cwd: str = "/repo",
    proof_facts: dict | None = None,
):
    monkeypatch.setattr(
        session,
        "on_post_tool_result",
        lambda event: IncrementalUnitDelta((), (), (), 0.0),
    )
    seq = next(_POST_SEQ)
    is_error = status in {"error", "failed", "failure"}
    if call_succeeded is None:
        call_succeeded = not is_error
    if result_status is None:
        result_status = "error" if is_error else "complete"
    event = ReplayEvent(
        event_id=f"v3-result-{seq}",
        trace_id=TID,
        order_key=(seq,),
        kind="tool_result",
        call_id=f"v3-call-{seq}",
        tool_name_raw=tool_name,
        content=content,
        status=status,
        result_status=result_status,
        cwd=cwd,
        arguments=dict(tool_input),
        source_ref={"host": "dsh", "is_error": is_error},
    )
    return governor.handle_post_tool_result(
        turn_id=turn_id,
        event=event,
        call_succeeded=call_succeeded,
        tool_name=tool_name,
        tool_input=dict(tool_input),
        cwd=cwd,
        path_platform="posix",
        proof_facts=proof_facts,
    )


def _big_output(lines: int = 700) -> str:
    body = ["HEAD-MARKER head line"]
    for index in range(1, lines):
        body.append(f"info line {index} " + "x" * 40)
    body[300] = "ERROR: boom happened"
    body[500] = "FAIL test_case"
    body.append("TAIL-MARKER tail line")
    return "\n".join(body)


def _audit_rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# -- B2-1 deterministic post-execute folding --------------------------------


def test_b2_1_pwsh_fold_preserves_head_tail_errors_and_spill(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("RQ4_NATIVE_ROOT", raising=False)
    monkeypatch.delenv("RQ4_STATE_DIR", raising=False)
    audit_path = tmp_path / "audit" / "audit.jsonl"
    cwd = tmp_path / "work"
    cwd.mkdir()
    policy = _policy(enable_post_execute_folding=True)
    governor, _ = _governor(policy, audit_jsonl_path=audit_path)
    output = _big_output()
    assert len(output) >= 20000

    result = governor.evaluate_post_execute_shaping(
        turn_id="turn-1",
        attempt_id="a1",
        call_id="c1",
        tool_name="pwsh",
        tool_input={"command": "pytest -q"},
        output_text=output,
        is_error=False,
        cwd=str(cwd),
    )
    assert result is not None
    assert result["shaping_kind"] == "deterministic_log_fold"
    folded = result["replacement_content"]
    assert len(folded) < 6000
    assert "TokenGuard deterministic log fold" in folded
    assert "HEAD-MARKER head line" in folded
    assert "TAIL-MARKER tail line" in folded
    assert "ERROR: boom happened" in folded
    assert "FAIL test_case" in folded

    spill = Path(result["spill_path"])
    assert spill.is_file()
    spill_resolved = spill.resolve()
    cwd_resolved = cwd.resolve()
    assert spill_resolved != cwd_resolved
    assert not spill_resolved.is_relative_to(cwd_resolved)
    assert spill.read_text(encoding="utf-8") == output
    assert str(spill) in folded
    assert governor._v3_folded_count == 1

    rows = _audit_rows(audit_path)
    folded_rows = [
        row for row in rows if row["reason_code"] == "v3_post_execute_folded"
    ]
    assert len(folded_rows) == 1
    assert folded_rows[0]["policy_subtype"] == "F.4"
    assert folded_rows[0]["policy_action"] == "observe_only"
    assert folded_rows[0]["allow_execution"] is True


def test_b2_1_grep_output_is_folded_identically(tmp_path, monkeypatch):
    monkeypatch.delenv("RQ4_NATIVE_ROOT", raising=False)
    monkeypatch.setenv("RQ4_STATE_DIR", str(tmp_path / "state"))
    policy = _policy(enable_post_execute_folding=True)
    governor, _ = _governor(policy)
    output = _big_output()

    result = governor.evaluate_post_execute_shaping(
        turn_id="turn-1",
        attempt_id="a1",
        call_id="g1",
        tool_name="grep",
        tool_input={"pattern": "ERROR"},
        output_text=output,
        is_error=False,
        cwd=str(tmp_path / "work"),
    )
    assert result is not None
    assert result["shaping_kind"] == "deterministic_log_fold"
    folded = result["replacement_content"]
    assert len(folded) < 6000
    assert "ERROR: boom happened" in folded
    assert "TAIL-MARKER tail line" in folded
    spill = Path(result["spill_path"])
    assert spill.read_text(encoding="utf-8") == output
    assert spill.resolve().is_relative_to(
        (tmp_path / "state" / "spills").resolve()
    )


@pytest.mark.parametrize("tool_name", ["read", "read_file", "view_file"])
def test_b2_1_never_folds_read_tools(tmp_path, monkeypatch, tool_name):
    monkeypatch.setenv("RQ4_STATE_DIR", str(tmp_path / "state"))
    policy = _policy(enable_post_execute_folding=True)
    governor, _ = _governor(policy)
    output = "x" * 30000

    result = governor.evaluate_post_execute_shaping(
        turn_id="turn-1",
        attempt_id="a1",
        call_id="c1",
        tool_name=tool_name,
        tool_input={"file_path": "/repo/a.py"},
        output_text=output,
        is_error=False,
        cwd="/repo",
    )
    assert result is None
    assert governor._v3_folded_count == 0
    assert not (tmp_path / "state" / "spills").exists()


def test_b2_1_below_threshold_is_not_folded(tmp_path, monkeypatch):
    monkeypatch.setenv("RQ4_STATE_DIR", str(tmp_path / "state"))
    policy = _policy(enable_post_execute_folding=True)
    governor, _ = _governor(policy)

    result = governor.evaluate_post_execute_shaping(
        turn_id="turn-1",
        attempt_id="a1",
        call_id="c1",
        tool_name="pwsh",
        tool_input={"command": "pytest -q"},
        output_text="a" * 19999,
        is_error=False,
        cwd=str(tmp_path / "work"),
    )
    assert result is None
    assert governor._v3_folded_count == 0


def test_b2_1_nofold_preset_does_not_fold(tmp_path, monkeypatch):
    monkeypatch.setenv("RQ4_STATE_DIR", str(tmp_path / "state"))
    policy = build_stage25_policy("W1-V3-B2-NOFOLD")
    assert policy.enable_post_execute_folding is False
    governor, _ = _governor(policy)

    result = governor.evaluate_post_execute_shaping(
        turn_id="turn-1",
        attempt_id="a1",
        call_id="c1",
        tool_name="pwsh",
        tool_input={"command": "pytest -q"},
        output_text=_big_output(),
        is_error=False,
        cwd=str(tmp_path / "work"),
    )
    assert result is None
    assert governor._v3_folded_count == 0


def test_b2_1_detect_only_preset_never_shapes(tmp_path, monkeypatch):
    monkeypatch.setenv("RQ4_STATE_DIR", str(tmp_path / "state"))
    policy = build_stage25_policy("V0-V3")
    assert policy.detect_only is True
    governor, _ = _governor(policy)

    result = governor.evaluate_post_execute_shaping(
        turn_id="turn-1",
        attempt_id="a1",
        call_id="c1",
        tool_name="pwsh",
        tool_input={"command": "pytest -q"},
        output_text=_big_output(),
        is_error=False,
        cwd=str(tmp_path / "work"),
    )
    assert result is None
    assert governor._v3_folded_count == 0
    assert governor._v3_shaping_step_seq == 0


def test_b2_1_spill_reread_within_three_turns_is_tracked(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("RQ4_NATIVE_ROOT", raising=False)
    monkeypatch.delenv("RQ4_STATE_DIR", raising=False)
    audit_path = tmp_path / "audit.jsonl"
    policy = _policy(enable_post_execute_folding=True)
    governor, _ = _governor(policy, audit_jsonl_path=audit_path)
    cwd = str(tmp_path / "work")

    folded = governor.evaluate_post_execute_shaping(
        turn_id="turn-1",
        attempt_id="a1",
        call_id="c1",
        tool_name="pwsh",
        tool_input={"command": "pytest -q"},
        output_text=_big_output(),
        is_error=False,
        cwd=cwd,
    )
    assert folded is not None
    spill_path = folded["spill_path"]
    assert governor._v3_spill_reread_count == 0

    reread = governor.evaluate_post_execute_shaping(
        turn_id="turn-1",
        attempt_id="a2",
        call_id="r1",
        tool_name="read",
        tool_input={"file_path": spill_path},
        output_text="1: full output",
        is_error=False,
        cwd=cwd,
    )
    assert reread is None
    assert governor._v3_spill_reread_count == 1
    rows = _audit_rows(audit_path)
    reread_rows = [
        row
        for row in rows
        if row["reason_code"] == "v3_spill_reread_within_3_turns"
    ]
    assert len(reread_rows) == 1


# -- B2-2 exact-repeat lossless pointer replacement -------------------------


def test_b2_2_exact_repeat_read_pointer_and_invalidation():
    policy = _policy(enable_exact_repeat_pointer_replacement=True)
    governor, _ = _governor(policy)
    output = "def foo():\n    return 42\n" * 30
    assert len(output) >= 400
    tool_input = {"file_path": "/repo/src/app.py"}

    first = governor.evaluate_post_execute_shaping(
        turn_id="turn-1",
        attempt_id="a1",
        call_id="c1",
        tool_name="read",
        tool_input=tool_input,
        output_text=output,
        is_error=False,
        cwd="/repo",
    )
    assert first is None
    assert governor._v3_exact_read_cache

    second = governor.evaluate_post_execute_shaping(
        turn_id="turn-2",
        attempt_id="a2",
        call_id="c2",
        tool_name="read",
        tool_input=tool_input,
        output_text=output,
        is_error=False,
        cwd="/repo",
    )
    assert second is not None
    assert second["shaping_kind"] == "exact_repeat_pointer_read"
    pointer = second["replacement_content"]
    assert pointer.startswith("[TokenGuard lossless pointer]")
    assert "Identical to step 1" in pointer
    assert "already in context above" in pointer
    assert governor._v3_pointer_replaced_count == 1

    different_span = governor.evaluate_post_execute_shaping(
        turn_id="turn-3",
        attempt_id="a3",
        call_id="c3",
        tool_name="read",
        tool_input={
            "file_path": "/repo/src/app.py",
            "offset": 1,
            "limit": 100,
        },
        output_text=output,
        is_error=False,
        cwd="/repo",
    )
    assert different_span is None

    governor._write_mutation_seq += 1
    after_mutation = governor.evaluate_post_execute_shaping(
        turn_id="turn-4",
        attempt_id="a4",
        call_id="c4",
        tool_name="read",
        tool_input=tool_input,
        output_text=output,
        is_error=False,
        cwd="/repo",
    )
    assert after_mutation is None
    assert governor._v3_pointer_replaced_count == 1


def test_b2_2_compaction_prevents_pointer_replacement():
    policy = _policy(enable_exact_repeat_pointer_replacement=True)
    governor, _ = _governor(policy)
    output = "line of read content\n" * 40
    tool_input = {"file_path": "/repo/src/app.py"}

    assert (
        governor.evaluate_post_execute_shaping(
            turn_id="turn-1",
            attempt_id="a1",
            call_id="c1",
            tool_name="read",
            tool_input=tool_input,
            output_text=output,
            is_error=False,
            cwd="/repo",
        )
        is None
    )
    governor._v3_compaction_epoch += 1
    after_compaction = governor.evaluate_post_execute_shaping(
        turn_id="turn-2",
        attempt_id="a2",
        call_id="c2",
        tool_name="read",
        tool_input=tool_input,
        output_text=output,
        is_error=False,
        cwd="/repo",
    )
    assert after_compaction is None
    assert governor._v3_pointer_replaced_count == 0


def test_b2_2_exact_repeat_readonly_shell_command():
    policy = _policy(enable_exact_repeat_pointer_replacement=True)
    governor, _ = _governor(policy)
    output = "line of shell output\n" * 40
    tool_input = {"command": "Get-Content /repo/src/app.py"}

    first = governor.evaluate_post_execute_shaping(
        turn_id="turn-1",
        attempt_id="a1",
        call_id="c1",
        tool_name="pwsh",
        tool_input=tool_input,
        output_text=output,
        is_error=False,
        cwd="/repo",
    )
    assert first is None

    second = governor.evaluate_post_execute_shaping(
        turn_id="turn-2",
        attempt_id="a2",
        call_id="c2",
        tool_name="pwsh",
        tool_input=tool_input,
        output_text=output,
        is_error=False,
        cwd="/repo",
    )
    assert second is not None
    assert second["shaping_kind"] == "exact_repeat_pointer_cmd"
    assert "TokenGuard lossless pointer" in second["replacement_content"]
    assert governor._v3_pointer_replaced_count == 1

    governor._write_mutation_seq += 1
    after_mutation = governor.evaluate_post_execute_shaping(
        turn_id="turn-3",
        attempt_id="a3",
        call_id="c3",
        tool_name="pwsh",
        tool_input=tool_input,
        output_text=output,
        is_error=False,
        cwd="/repo",
    )
    assert after_mutation is None
    assert governor._v3_pointer_replaced_count == 1


# -- B2-3 F.2 chunked-read merge guide --------------------------------------


def test_b2_3_chunk_merge_guide_after_second_chunk(monkeypatch):
    policy = _policy(enable_f2_chunk_merge_guide=True)
    governor, session = _governor(policy)
    tool_input = {"file_path": "/repo/src/big.py"}

    first = _post_result(
        monkeypatch,
        governor,
        session,
        tool_name="read",
        tool_input=tool_input,
        content="1: alpha\n(Showing lines 1-200 of 600. Use offset=201 to continue.)",
    )
    assert first == []

    second = _post_result(
        monkeypatch,
        governor,
        session,
        tool_name="read",
        tool_input=tool_input,
        content="201: beta\n(Showing lines 201-400 of 600. Use offset=401 to continue.)",
    )
    assert len(second) == 1
    decision = second[0]
    assert decision.action is InterventionAction.GUIDE_POST
    assert decision.payload is not None
    assert decision.audit.reason_code == "v3_f2_chunk_merge_guide"
    assert decision.audit.policy_subtype == "F.2"
    assert "401-600" in decision.payload.message
    assert len(decision.payload.message) <= 160
    assert decision.payload.delivery_id in governor._deliveries


def test_b2_3_no_guide_when_remaining_exceeds_cap(monkeypatch):
    policy = _policy(enable_f2_chunk_merge_guide=True)
    governor, session = _governor(policy)
    tool_input = {"file_path": "/repo/src/huge.py"}

    assert (
        _post_result(
            monkeypatch,
            governor,
            session,
            tool_name="read",
            tool_input=tool_input,
            content="1: alpha\n(Showing lines 1-200 of 2000. Use offset=201 to continue.)",
        )
        == []
    )
    second = _post_result(
        monkeypatch,
        governor,
        session,
        tool_name="read",
        tool_input=tool_input,
        content="201: beta\n(Showing lines 201-400 of 2000. Use offset=401 to continue.)",
    )
    assert second == []


def test_b2_3_no_guide_when_file_edited_between_chunks(monkeypatch):
    policy = _policy(enable_f2_chunk_merge_guide=True)
    governor, session = _governor(policy)
    tool_input = {"file_path": "/repo/src/big.py"}

    assert (
        _post_result(
            monkeypatch,
            governor,
            session,
            tool_name="read",
            tool_input=tool_input,
            content="1: alpha\n(Showing lines 1-200 of 600. Use offset=201 to continue.)",
        )
        == []
    )
    assert (
        _post_result(
            monkeypatch,
            governor,
            session,
            tool_name="write",
            tool_input={"file_path": "/repo/src/big.py", "content": "x\n"},
            content="ok",
        )
        == []
    )
    after_edit = _post_result(
        monkeypatch,
        governor,
        session,
        tool_name="read",
        tool_input=tool_input,
        content="201: beta\n(Showing lines 201-400 of 600. Use offset=401 to continue.)",
    )
    assert after_edit == []


# -- B3-1 stagnation breaker -------------------------------------------------


def _fail_pwsh(monkeypatch, governor, session, content=_FAIL_CONTENT):
    return _post_result(
        monkeypatch,
        governor,
        session,
        tool_name="pwsh",
        tool_input={"command": "pytest -q tests/test_a.py"},
        content=content,
        status="error",
        call_succeeded=False,
    )


def test_b3_1_stagnation_breaker_fires_once_on_third_failure(monkeypatch):
    policy = _policy(enable_stagnation_breaker=True)
    governor, session = _governor(policy)

    assert _fail_pwsh(monkeypatch, governor, session) == []
    assert _fail_pwsh(monkeypatch, governor, session) == []
    third = _fail_pwsh(
        monkeypatch,
        governor,
        session,
        content=(
            "FAILED tests/test_a.py::test_x\n"
            "ERROR at line 99 0xDEADBEEF\n"
        ),
    )
    assert len(third) == 1
    decision = third[0]
    assert decision.action is InterventionAction.REMIND_POST
    assert decision.payload is not None
    assert decision.audit.reason_code == "v3_stagnation_breaker"
    assert decision.audit.policy_subtype == "C.2"
    assert decision.payload.message == (
        "Same failure repeated 3 times with no new files read: "
        "change approach or stop and report accurately."
    )
    assert decision.payload.delivery_id in governor._deliveries

    fourth = _fail_pwsh(monkeypatch, governor, session)
    assert fourth == []


def test_b3_1_new_file_read_between_failures_resets_streak(monkeypatch):
    policy = _policy(enable_stagnation_breaker=True)
    governor, session = _governor(policy)

    assert _fail_pwsh(monkeypatch, governor, session) == []
    assert _fail_pwsh(monkeypatch, governor, session) == []
    read = _post_result(
        monkeypatch,
        governor,
        session,
        tool_name="read",
        tool_input={"file_path": "/repo/src/new_file.py"},
        content="1: new content\n",
    )
    assert read == []
    third = _fail_pwsh(monkeypatch, governor, session)
    assert third == []
    assert governor._v3_stagnation_streak == 1


def test_b3_1_successful_shell_call_resets_streak(monkeypatch):
    policy = _policy(enable_stagnation_breaker=True)
    governor, session = _governor(policy)

    assert _fail_pwsh(monkeypatch, governor, session) == []
    assert _fail_pwsh(monkeypatch, governor, session) == []
    success = _post_result(
        monkeypatch,
        governor,
        session,
        tool_name="pwsh",
        tool_input={"command": "pytest -q tests/test_a.py"},
        content="1 passed\n",
        status="success",
    )
    assert success == []
    assert governor._v3_stagnation_streak == 0
    assert governor._v3_stagnation_last_sig is None
    third = _fail_pwsh(monkeypatch, governor, session)
    assert third == []
    assert governor._v3_stagnation_streak == 1


def test_b3_1_nostag_preset_never_fires(monkeypatch):
    policy = build_stage25_policy("W1-V3-FULL-NOSTAG")
    assert policy.enable_stagnation_breaker is False
    governor, session = _governor(policy)

    for _ in range(4):
        assert _fail_pwsh(monkeypatch, governor, session) == []
    assert governor._v3_stagnation_streak == 0
    assert governor._v3_stagnation_emitted_sigs == set()


# -- B3-2 full-write patch guide --------------------------------------------


def test_b3_2_full_write_guide_once_for_already_read_file(monkeypatch):
    policy = _policy(enable_full_write_patch_guide=True)
    governor, session = _governor(policy)

    unread_write = _post_result(
        monkeypatch,
        governor,
        session,
        tool_name="write",
        tool_input={"file_path": "/repo/src/c.py", "content": "x\n"},
        content="ok",
    )
    assert unread_write == []
    assert governor._v3_full_write_guide_emitted is False

    read_a = _post_result(
        monkeypatch,
        governor,
        session,
        tool_name="read",
        tool_input={"file_path": "/repo/src/a.py"},
        content="1: alpha\n",
    )
    assert read_a == []

    write_a = _post_result(
        monkeypatch,
        governor,
        session,
        tool_name="write",
        tool_input={"file_path": "/repo/src/a.py", "content": "y\n"},
        content="ok",
    )
    assert len(write_a) == 1
    decision = write_a[0]
    assert decision.action is InterventionAction.GUIDE_POST
    assert decision.payload is not None
    assert decision.audit.reason_code == "v3_full_write_patch_guide"
    assert decision.audit.policy_subtype == "F.2"
    assert decision.payload.message == (
        "For future localized edits to already-read files, prefer "
        "apply_patch instead of full-file write."
    )
    assert governor._v3_full_write_guide_emitted is True

    assert (
        _post_result(
            monkeypatch,
            governor,
            session,
            tool_name="read",
            tool_input={"file_path": "/repo/src/b.py"},
            content="1: beta\n",
        )
        == []
    )
    write_b = _post_result(
        monkeypatch,
        governor,
        session,
        tool_name="write",
        tool_input={"file_path": "/repo/src/b.py", "content": "z\n"},
        content="ok",
    )
    assert write_b == []


# -- DSH read wrapper unwrapping --------------------------------------------


def test_dsh_read_wrapper_full_file_and_partial_footers():
    import live_orchestrator as orchestrator

    full_lines = [
        f"{index}: line {index} content" for index in range(1, 41)
    ]
    full_output = (
        "<path>/repo/a.py</path>\n"
        "<type>file</type>\n"
        "<content>\n"
        + "\n".join(full_lines)
        + "\n(End of file - total 40 lines)\n</content>"
    )
    assert orchestrator._read_returned_ranges(
        {"file_path": "/repo/a.py"}, full_output
    ) == (((1, 40),), True, False, True)

    partial_lines = [
        f"{index}: line {index} content" for index in range(350, 500)
    ]
    partial_output = (
        "<path>/repo/a.py</path>\n"
        "<type>file</type>\n"
        "<content>\n"
        + "\n".join(partial_lines)
        + "\n(Showing lines 350-499 of 1567. Use offset=500 to continue.)\n"
        "</content>"
    )
    assert orchestrator._read_returned_ranges(
        {"file_path": "/repo/a.py", "offset": 350, "limit": 150},
        partial_output,
    ) == (((350, 499),), True, False, False)


# -- v3 presets and TERSE-PROMPT baseline -----------------------------------


def test_v3_presets_and_terse_prompt_construct():
    import stage25_dev_dsh as dsh

    expected_flags = {
        "V0-V3": (False, False, False, False, False, True, False),
        "W1-V3": (False, False, False, False, False, False, False),
        "W1-V3-F4SILENT": (False, False, False, False, False, False, False),
        "W1-V3-B2": (True, True, True, False, False, False, False),
        "W1-V3-B2-NOFOLD": (False, True, True, False, False, False, False),
        "W1-V3-FULL": (True, True, True, True, True, False, False),
        "W1-V3-FULL-NOSTAG": (True, True, True, False, True, False, False),
        "TERSE-PROMPT": (False, False, False, False, False, True, True),
        "W1-MATURE-EXP": (False, False, False, False, False, False, False),
        "W1-MATURE-V2": (False, False, False, False, False, False, False),
        "W1-MATURE-V2B": (True, True, False, False, False, False, False),
        "W1-MATURE-V22": (False, False, False, False, False, False, False),
        "W1-MATURE-V22-KEEP": (False, False, False, False, False, False, False),
        "W1-MATURE-V22-NOSEM": (False, False, False, False, False, False, False),
        "W1-MATURE-V22-W1ONLY": (False, False, False, False, False, False, False),
        "W1-MATURE-V22-W12": (False, False, False, False, False, False, False),
        "W1-MATURE-V22-PLACEBO": (False, False, False, False, False, False, False),
        "W1-MATURE-V24": (False, False, False, False, False, False, False),
        "W1-MATURE-V25": (False, False, False, False, False, False, False),
        "W1-MATURE-V26": (False, False, False, False, False, False, False),
        "W1-MATURE-V27": (False, False, False, False, False, False, False),
        "W1-MATURE-V28": (False, False, False, False, False, False, False),
        "W1-MATURE-V29": (False, False, False, False, False, False, False),
    }
    assert set(expected_flags) == set(dsh.V3_VARIANTS)

    for variant in dsh.V3_VARIANTS:
        policy = build_stage25_policy(variant)
        assert isinstance(policy, OnlinePolicyConfig)
        flags = (
            policy.enable_post_execute_folding,
            policy.enable_exact_repeat_pointer_replacement,
            policy.enable_f2_chunk_merge_guide,
            policy.enable_stagnation_breaker,
            policy.enable_full_write_patch_guide,
            policy.detect_only,
            policy.terse_prompt_baseline,
        )
        assert flags == expected_flags[variant]
        assert policy.max_intent_llm_calls_per_run == 0
        plan = dsh.plan_v3_dsh_dev(variant)
        assert len(plan) == 12
        assert all(entry.variant == variant for entry in plan)
        assert all(entry.wave == 5 for entry in plan)


def test_v3_presets_explicit_intent_llm_override_and_w1_v3_flags():
    override_policy = build_stage25_policy(
        "W1-V3", max_intent_llm_calls_per_run=3
    )
    assert override_policy.max_intent_llm_calls_per_run == 3
    assert override_policy.enable_post_execute_folding is False
    assert override_policy.enable_stagnation_breaker is False

    w1_v3_policy = build_stage25_policy("W1-V3")
    assert w1_v3_policy.enable_post_execute_folding is False
    assert w1_v3_policy.enable_stagnation_breaker is False


# -- P0-3 governor safety and guardrail regressions -------------------------


@pytest.mark.parametrize(
    "command",
    [
        "cat src/app.py",
        "Get-Content src/app.py",
        "sed -n '1,200p' src/app.py",
    ],
)
def test_p0_3_g3_shell_source_code_viewer_is_never_folded(
    tmp_path, monkeypatch, command
):
    monkeypatch.setenv("RQ4_STATE_DIR", str(tmp_path / "state"))
    policy = _policy(enable_post_execute_folding=True)
    governor, _ = _governor(policy)
    output = "source code line\n" * 1500
    assert len(output) >= 20000

    result = governor.evaluate_post_execute_shaping(
        turn_id="turn-1",
        attempt_id="a1",
        call_id="c1",
        tool_name="pwsh",
        tool_input={"command": command},
        output_text=output,
        is_error=False,
        cwd=str(tmp_path / "work"),
    )
    assert result is None
    assert governor._v3_folded_count == 0
    assert not (tmp_path / "state" / "spills").exists()
    assert governor._v3_command_reads_source_code(command) is True


def test_p0_3_g3_spill_outside_subdir_workspace_and_exclusive(
    tmp_path, monkeypatch
):
    workspace = tmp_path / "w"
    cwd = workspace / "frontend"
    cwd.mkdir(parents=True)
    monkeypatch.setenv("RQ4_STATE_DIR", str(workspace / "state"))
    audit_path = tmp_path / "outside" / "audit.jsonl"
    policy = _policy(enable_post_execute_folding=True)
    governor, _ = _governor(policy, audit_jsonl_path=audit_path)

    result = governor.evaluate_post_execute_shaping(
        turn_id="turn-1",
        attempt_id="a1",
        call_id="c1",
        tool_name="pwsh",
        tool_input={"command": "pytest -q"},
        output_text=_big_output(),
        is_error=False,
        cwd=str(cwd),
    )
    assert result is not None
    spill = Path(result["spill_path"]).resolve()
    assert not spill.is_relative_to(workspace.resolve())
    assert spill.is_relative_to(
        (tmp_path / "outside" / "spills").resolve()
    )

    first = governor._v3_write_spill("A", call_id="dup", cwd=str(cwd))
    second = governor._v3_write_spill("B", call_id="dup", cwd=str(cwd))
    assert first != second
    assert first.name.startswith("spill_step")
    assert first.read_text(encoding="utf-8") == "A"
    assert second.read_text(encoding="utf-8") == "B"


def test_p0_3_exact_repeat_rejects_capped_same_batch_and_spans():
    policy = _policy(enable_exact_repeat_pointer_replacement=True)
    governor, _ = _governor(policy)
    base = "def foo():\n    return 42\n" * 30
    assert len(base) >= 400
    tool_input = {"file_path": "/repo/src/app.py"}

    capped = base + "\nOutput capped at 20000 chars"
    assert (
        governor.evaluate_post_execute_shaping(
            turn_id="t1",
            attempt_id="a1",
            call_id="c1",
            tool_name="read",
            tool_input=tool_input,
            output_text=capped,
            is_error=False,
            cwd="/repo",
        )
        is None
    )
    assert not governor._v3_exact_read_cache
    assert (
        governor.evaluate_post_execute_shaping(
            turn_id="t2",
            attempt_id="a2",
            call_id="c2",
            tool_name="read",
            tool_input=tool_input,
            output_text=capped,
            is_error=False,
            cwd="/repo",
        )
        is None
    )
    assert governor._v3_pointer_replaced_count == 0

    first = governor.evaluate_post_execute_shaping(
        turn_id="t1",
        attempt_id="a3",
        call_id="c3",
        tool_name="read",
        tool_input=tool_input,
        output_text=base,
        is_error=False,
        cwd="/repo",
    )
    assert first is None
    same_turn = governor.evaluate_post_execute_shaping(
        turn_id="t1",
        attempt_id="a4",
        call_id="c4",
        tool_name="read",
        tool_input=tool_input,
        output_text=base,
        is_error=False,
        cwd="/repo",
    )
    assert same_turn is None
    later_turn = governor.evaluate_post_execute_shaping(
        turn_id="t2",
        attempt_id="a5",
        call_id="c5",
        tool_name="read",
        tool_input=tool_input,
        output_text=base,
        is_error=False,
        cwd="/repo",
    )
    assert later_turn is not None
    assert later_turn["shaping_kind"] == "exact_repeat_pointer_read"

    batch_input = {"file_path": "/repo/src/batch.py"}
    assert (
        governor.evaluate_post_execute_shaping(
            turn_id="t3",
            attempt_id="b1",
            call_id="bc1",
            tool_name="read",
            tool_input=batch_input,
            output_text=base,
            is_error=False,
            cwd="/repo",
            proof_facts={"decision_batch_id": "batch-1"},
        )
        is None
    )
    assert (
        governor.evaluate_post_execute_shaping(
            turn_id="t4",
            attempt_id="b2",
            call_id="bc2",
            tool_name="read",
            tool_input=batch_input,
            output_text=base,
            is_error=False,
            cwd="/repo",
            proof_facts={"decision_batch_id": "batch-1"},
        )
        is None
    )

    span_out = "\n".join(f"{i}: line {i}" for i in range(1, 51))
    assert len(span_out) >= 400
    span_input = {
        "file_path": "/repo/src/span.py",
        "start_line": 1,
        "end_line": 50,
    }
    assert (
        governor.evaluate_post_execute_shaping(
            turn_id="t1",
            attempt_id="s1",
            call_id="sc1",
            tool_name="read",
            tool_input=span_input,
            output_text=span_out,
            is_error=False,
            cwd="/repo",
        )
        is None
    )
    span_repeat = governor.evaluate_post_execute_shaping(
        turn_id="t2",
        attempt_id="s2",
        call_id="sc2",
        tool_name="read",
        tool_input=span_input,
        output_text=span_out,
        is_error=False,
        cwd="/repo",
    )
    assert span_repeat is not None
    other_span = governor.evaluate_post_execute_shaping(
        turn_id="t3",
        attempt_id="s3",
        call_id="sc3",
        tool_name="read",
        tool_input={
            "file_path": "/repo/src/span.py",
            "start_line": 51,
            "end_line": 100,
        },
        output_text=span_out,
        is_error=False,
        cwd="/repo",
    )
    assert other_span is None
    assert governor._v3_returned_line_span(span_out) == (1, 50)
    footer = (
        "1: alpha\n"
        "(Showing lines 350-499 of 1567. Use offset=500 to continue.)"
    )
    assert governor._v3_returned_line_span(footer) == (350, 499)
    assert governor._v3_span_key(span_input, span_out) == "1:50|1-50"
    short_out = "\n".join(f"{i}: line {i}" for i in range(1, 26))
    assert governor._v3_span_key(
        {"offset": 1, "limit": 50}, span_out
    ) != governor._v3_span_key({"offset": 1, "limit": 50}, short_out)


def test_p0_3_balance_session_cap_pre_reserves_pending_slots():
    policy = _policy(balance_soft_reminder_session_cap=4)
    governor, _ = _governor(policy)
    for index in range(4):
        assert (
            governor._balance_soft_reminder_circuit_breaker_reason(
                "F.1", None
            )
            is None
        )
        governor._register_soft_reminder_proposal(
            delivery_id=f"pending-{index}",
            subtype="F.1",
            op_family="file_read",
        )
    assert governor._soft_reminder_counted_ids == set()
    assert len(governor._soft_reminder_pending_ids) == 4
    assert (
        governor._balance_soft_reminder_circuit_breaker_reason("F.1", None)
        == "balance_soft_reminder_session_cap"
    )
    governor._rollback_soft_reminder_delivery("pending-0")
    assert (
        governor._balance_soft_reminder_circuit_breaker_reason("F.1", None)
        is None
    )


def test_p0_3_fold_always_keeps_unique_error_line(tmp_path, monkeypatch):
    monkeypatch.setenv("RQ4_STATE_DIR", str(tmp_path / "state"))
    policy = _policy(enable_post_execute_folding=True)
    governor, _ = _governor(policy)
    lines = [
        f"INFO padding line {index} " + "y" * 45 for index in range(800)
    ]
    lines[400] = "ERROR unique_needle_123 in the middle"
    output = "\n".join(lines)
    assert len(output) >= 40000

    result = governor.evaluate_post_execute_shaping(
        turn_id="turn-1",
        attempt_id="a1",
        call_id="c1",
        tool_name="pwsh",
        tool_input={"command": "pytest -q"},
        output_text=output,
        is_error=False,
        cwd=str(tmp_path / "work"),
    )
    assert result is not None
    folded = result["replacement_content"]
    assert len(folded) <= 6000
    assert "ERROR unique_needle_123" in folded


def test_p0_3_spill_reread_turn_ordinal_and_auto_rollback(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("RQ4_STATE_DIR", str(tmp_path / "state"))
    audit_path = tmp_path / "audit.jsonl"
    policy = _policy(enable_post_execute_folding=True)
    governor, _ = _governor(policy, audit_jsonl_path=audit_path)
    cwd = str(tmp_path / "work")

    spill_paths: list[str] = []
    for index in range(5):
        result = governor.evaluate_post_execute_shaping(
            turn_id=f"t{index + 1}",
            attempt_id=f"a{index}",
            call_id=f"c{index}",
            tool_name="pwsh",
            tool_input={"command": "pytest -q"},
            output_text=_big_output() + f"\nunique tail {index}",
            is_error=False,
            cwd=cwd,
        )
        assert result is not None
        spill_paths.append(result["spill_path"])
    assert governor._v3_folded_count == 5
    assert governor._v3_folding_auto_disabled is False

    outside_window = governor.evaluate_post_execute_shaping(
        turn_id="t6",
        attempt_id="r0",
        call_id="r0",
        tool_name="read",
        tool_input={"file_path": spill_paths[0]},
        output_text="1: full output",
        is_error=False,
        cwd=cwd,
    )
    assert outside_window is None
    assert governor._v3_spill_reread_count == 0

    reread = governor.evaluate_post_execute_shaping(
        turn_id="t6",
        attempt_id="r1",
        call_id="r1",
        tool_name="read",
        tool_input={"file_path": spill_paths[-1]},
        output_text="1: full output",
        is_error=False,
        cwd=cwd,
    )
    assert reread is None
    assert governor._v3_spill_reread_count == 1
    again = governor.evaluate_post_execute_shaping(
        turn_id="t6",
        attempt_id="r2",
        call_id="r2",
        tool_name="read",
        tool_input={"file_path": spill_paths[-1]},
        output_text="1: full output",
        is_error=False,
        cwd=cwd,
    )
    assert again is None
    assert governor._v3_spill_reread_count == 1
    assert governor._v3_folding_auto_disabled is True
    rows = _audit_rows(audit_path)
    assert any(
        row["reason_code"] == "v3_folding_auto_rollback_reread_rate"
        for row in rows
    )

    after_rollback = governor.evaluate_post_execute_shaping(
        turn_id="t7",
        attempt_id="a9",
        call_id="c9",
        tool_name="pwsh",
        tool_input={"command": "pytest -q"},
        output_text=_big_output(),
        is_error=False,
        cwd=cwd,
    )
    assert after_rollback is None
    assert governor._v3_folded_count == 5


def test_p0_3_f4_v3_first_failed_call_suppressed_and_cap_prereserved():
    policy = build_stage25_policy("W1-V3")
    assert policy.f4_guidance_mode == "v3_anchored"
    assert policy.f4_session_cap == 1
    governor, _ = _governor(policy)

    def register(attempt_id: str, command: str = "cat /repo/src/app.py"):
        governor._pre_registrations[attempt_id] = _PreRegistration(
            attempt_id=attempt_id,
            turn_id="turn-1",
            call_id=f"call-{attempt_id}",
            tool_name="pwsh",
            tool_input={"command": command},
            cwd="/repo",
            path_platform="posix",
            identity=None,
            targets=None,
            generation=0,
            digest="",
            write_epoch=0,
        )

    register("a1")
    governor._attempt_result_facts["a1"] = _AttemptResultFacts(
        succeeded=False,
        is_error=True,
        exit_code=1,
        truncated=False,
        completion_signalled=True,
        output_chars=100,
    )
    assert (
        governor._f4_suppression_reason("a1")
        == "guide_f4_v3_below_repeat_threshold"
    )

    register("a2")
    governor._register_soft_reminder_proposal(
        delivery_id="f4-pending",
        subtype="F.4",
        op_family="file_read",
    )
    assert "f4-pending" in governor._soft_reminder_f4_pending_ids
    assert governor._f4_suppression_reason("a2") == "guide_f4_v3_session_cap"
    governor._rollback_soft_reminder_delivery("f4-pending")
    assert governor._soft_reminder_f4_pending_ids == set()
    assert (
        governor._f4_suppression_reason("a2")
        == "guide_f4_v3_below_repeat_threshold"
    )


def test_p0_1_p0_2_preset_prompt_stagnation_and_capped_read():
    import live_orchestrator as orchestrator

    nostag = build_stage25_policy("W1-V3-FULL-NOSTAG")
    assert nostag.enable_post_execute_folding is True
    terse = build_stage25_policy("TERSE-PROMPT")
    assert terse.max_intent_llm_calls_per_run == 0

    prompt_text = "Explain how to update a.py. No edits."
    prompt_event = ReplayEvent(
        event_id="prompt",
        trace_id=TID,
        order_key=(0,),
        kind="message",
        role="user",
        origin="human",
        content=prompt_text,
        visible_text=prompt_text,
    )
    trace = TraceBundle(
        trace_id=TID,
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform="posix",
        calls=(),
        events=(prompt_event,),
    )
    policy = OnlinePolicyConfig(pre_intent_gate_mode="scoped_zero_cost")
    session = OnlineDetectionSession(
        offline_graph_context(trace),
        session_id=TID,
        policy=policy,
        detector=RQ1Detector(mode="structure-only"),
        message_units={},
    )
    session.on_lifecycle_event(prompt_event)
    assert session._profile_user_prompt_intent() == "question_only"

    capped_output = (
        "<path>/repo/a.py</path>\n"
        "<type>file</type>\n"
        "<content>\n"
        "1: alpha\n"
        "2: beta\n"
        "Output capped at 20000 chars\n"
        "</content>"
    )
    ranges, complete, truncated, _full_file = (
        orchestrator._read_returned_ranges(
            {"file_path": "/repo/a.py"}, capped_output
        )
    )
    assert ranges == ()
    assert complete is False
    assert truncated is True


def test_p0_2_dsh_exit_code_one_without_is_error_triggers_stagnation(
    monkeypatch,
):
    policy = _policy(enable_stagnation_breaker=True)
    governor, session = _governor(policy)

    def exit_one_failure():
        return _post_result(
            monkeypatch,
            governor,
            session,
            tool_name="pwsh",
            tool_input={"command": "pytest -q tests/test_a.py"},
            content=_FAIL_CONTENT,
            status="success",
            proof_facts={"exit_code": 1, "is_error": False},
        )

    assert exit_one_failure() == []
    assert exit_one_failure() == []
    third = exit_one_failure()
    assert len(third) == 1
    assert third[0].action is InterventionAction.REMIND_POST
    assert third[0].audit.reason_code == "v3_stagnation_breaker"
    assert third[0].audit.policy_subtype == "C.2"


def test_p0_recheck_call_operator_cat_not_folded_and_col241_error_preserved(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("RQ4_STATE_DIR", str(tmp_path / "state"))
    policy = _policy(enable_post_execute_folding=True)
    governor, _ = _governor(policy)
    cwd = str(tmp_path / "work")

    assert (
        governor.evaluate_post_execute_shaping(
            turn_id="t1",
            attempt_id="a1",
            call_id="c1",
            tool_name="pwsh",
            tool_input={"command": "& cat src/app.py"},
            output_text=_big_output(),
            is_error=False,
            cwd=cwd,
        )
        is None
    )

    lines = [f"ok line {i} " + ("x" * 90) for i in range(260)]
    lines[130] = ("z" * 245) + " ERROR unique_col241_needle"
    folded = governor.evaluate_post_execute_shaping(
        turn_id="t2",
        attempt_id="a2",
        call_id="c2",
        tool_name="pwsh",
        tool_input={"command": "pytest -q"},
        output_text="\n".join(lines),
        is_error=False,
        cwd=cwd,
    )
    assert folded is not None
    assert "ERROR unique_col241_needle" in folded["replacement_content"]
    assert len(folded["replacement_content"]) <= 6000


def test_p0_recheck_mismatched_read_span_and_1_of_4_reread_rollback(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("RQ4_STATE_DIR", str(tmp_path / "state"))
    policy = _policy(
        enable_post_execute_folding=True,
        enable_exact_repeat_pointer_replacement=True,
    )
    governor, _ = _governor(policy)
    cwd = str(tmp_path / "work")
    target = tmp_path / "work" / "a.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(f"line {i}" for i in range(1, 120)), encoding="utf-8")

    # Requesting 51-100 while receiving 1-50 must never cache or replace.
    mismatched_body = "\n".join(f"{i}: " + ("x" * 20) for i in range(1, 51))
    assert (
        governor.evaluate_post_execute_shaping(
            turn_id="t1",
            attempt_id="m1",
            call_id="m1",
            tool_name="read",
            tool_input={"file_path": str(target), "offset": 51, "limit": 50},
            output_text=mismatched_body,
            is_error=False,
            cwd=cwd,
        )
        is None
    )
    assert (
        governor.evaluate_post_execute_shaping(
            turn_id="t2",
            attempt_id="m2",
            call_id="m2",
            tool_name="read",
            tool_input={"file_path": str(target), "offset": 51, "limit": 50},
            output_text=mismatched_body,
            is_error=False,
            cwd=cwd,
        )
        is None
    )

    # 1 reread out of 4 folds (25% > 10%) must auto-disable folding immediately.
    spills = []
    for idx in range(4):
        res = governor.evaluate_post_execute_shaping(
            turn_id=f"t{idx + 3}",
            attempt_id=f"f{idx}",
            call_id=f"f{idx}",
            tool_name="pwsh",
            tool_input={"command": "pytest -q"},
            output_text=_big_output() + f"\nfold {idx}",
            is_error=False,
            cwd=cwd,
        )
        assert res is not None
        spills.append(res["spill_path"])
    assert governor._v3_folding_auto_disabled is False
    governor.evaluate_post_execute_shaping(
        turn_id="t7",
        attempt_id="rr1",
        call_id="rr1",
        tool_name="read",
        tool_input={"file_path": spills[-1]},
        output_text="1: read spill",
        is_error=False,
        cwd=cwd,
    )
    assert governor._v3_folding_auto_disabled is True
    assert (
        governor.evaluate_post_execute_shaping(
            turn_id="t8",
            attempt_id="f4",
            call_id="f4",
            tool_name="pwsh",
            tool_input={"command": "pytest -q"},
            output_text=_big_output() + "\nafter rollback",
            is_error=False,
            cwd=cwd,
        )
        is None
    )
