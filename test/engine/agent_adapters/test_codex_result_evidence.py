"""T4-02: a natively truncated Codex result stays a success but is not proof.

The pinned rust-v0.160.0 ``core/src/tools/context.rs:520`` prefixes an
oversized tool output with the fixed native notice
``Warning: truncated output (original token count: N)``.  A result carrying
that header really executed, so it must keep its terminal ``success`` -- but
its observation was cut, so it may never support an R1 complete replacement.
These tests drive the *real* ``PostToolUse`` parser and the same-session result
chain; they do not hand-build a result event.
"""

from __future__ import annotations

import time

import pytest

from src.engine.agent_adapters.codex import (
    CODEX_NATIVE_CAPABILITIES,
    CodexOnlineHookBridge,
    parse_codex_hook_payload,
    to_post_result_event,
)
from src.engine.agent_adapters.native_session import Binding
from src.engine.detection.redundancy.online_policy import AblationArm
from src.engine.detection.redundancy.online_runtime import (
    POLICY_REVISION,
    SemanticRuntime,
)
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger

BOUND_SESSION = "codex-result-evidence"
BOUND_TURN = "codex-result-evidence-turn"
CWD = "/repo"
READ_ARGS = {"path": "/repo/a.py"}

# The exact pinned native truncation header, with a concrete token count.
NATIVE_HEADER = "Warning: truncated output (original token count: 987)"

# The pinned unified-exec head/tail buffer drops a whole line between the kept
# head and tail, formatted as ``... <N> bytes omitted ...``.  Unlike the token
# header this signal is only known for a native Bash string response.
BYTE_OMISSION = "... 42 bytes omitted ..."
BASH_ARGS = {"command": "cat /repo/file.txt"}


class _F6Stub:
    transport = object()
    model_id = "deepseek-flash"

    def __init__(self) -> None:
        self.calls: list[object] = []

    def __call__(self, candidate):
        self.calls.append(candidate)
        return {"verdict": "YES", "reason": "claims completion"}


def _runtime() -> SemanticRuntime:
    return SemanticRuntime(
        None,
        _F6Stub(),
        "deepseek-chat",
        "deepseek-flash",
        POLICY_REVISION,
        lambda: time.monotonic() + 60.0,
        lambda row: None,
        lambda: "attempt",
        True,
    )


def _binding(tmp_path) -> Binding:
    return Binding(
        scope=("codex", "run-1", BOUND_SESSION, "main", 0),
        version="0.160.0",
        arm=AblationArm.NO_INTENT,
        revision=POLICY_REVISION,
        ledger=TrajectoryLedger(
            task_id="task", harness="codex", model_id="main-model"
        ),
        audit_path=tmp_path / "audit.jsonl",
        semantic=_runtime(),
        capabilities=CODEX_NATIVE_CAPABILITIES,
        path_platform="posix",
    )


def _post_payload(call_id: str, response) -> dict:
    return {
        "hook_event_name": "PostToolUse",
        "session_id": BOUND_SESSION,
        "turn_id": BOUND_TURN,
        "cwd": CWD,
        "tool_name": "read_file",
        "tool_input": READ_ARGS,
        "tool_use_id": call_id,
        "tool_response": response,
    }


def _bound(bridge, binding, payload, facts=None):
    event = {"payload": payload}
    if facts is not None:
        event["facts"] = facts
    return bridge.handle_bound(binding, event)


def _bound_pre(bridge, binding, call_id, facts=None):
    return _bound(
        bridge,
        binding,
        {
            "hook_event_name": "PreToolUse",
            "session_id": BOUND_SESSION,
            "turn_id": BOUND_TURN,
            "cwd": CWD,
            "tool_name": "read_file",
            "tool_input": READ_ARGS,
            "tool_use_id": call_id,
        },
        facts,
    )


def _bound_post(bridge, binding, call_id, *, response, facts=None):
    return _bound(bridge, binding, _post_payload(call_id, response), facts)


def _bash_post_payload(call_id, response, *, tool_name="Bash"):
    return {
        "hook_event_name": "PostToolUse",
        "session_id": BOUND_SESSION,
        "turn_id": BOUND_TURN,
        "cwd": CWD,
        "tool_name": tool_name,
        "tool_input": BASH_ARGS,
        "tool_use_id": call_id,
        "tool_response": response,
    }


def _bound_bash_pre(bridge, binding, call_id, facts=None):
    return _bound(
        bridge,
        binding,
        {
            "hook_event_name": "PreToolUse",
            "session_id": BOUND_SESSION,
            "turn_id": BOUND_TURN,
            "cwd": CWD,
            "tool_name": "Bash",
            "tool_input": BASH_ARGS,
            "tool_use_id": call_id,
        },
        facts,
    )


def _bound_bash_post(bridge, binding, call_id, *, response, facts=None):
    return _bound(
        bridge, binding, _bash_post_payload(call_id, response), facts
    )


def _permission_decision(receipt) -> str | None:
    specific = receipt.body.get("hookSpecificOutput", {})
    return specific.get("permissionDecision")


def _verified_proof_flags() -> dict[str, bool]:
    return {
        "authorized": True,
        "recoverable": True,
        "effects_safe": True,
        "unchanged": True,
        "no_new_diagnostics": True,
        "explicit_repeat": False,
        "fresh_required": False,
        "uncertain_commit": False,
        "requires_new_effect": False,
        "deterministic_failure": False,
        "direct_feedback": False,
        "transient_fault": False,
        "diagnostics_equivalent": False,
        "visible": True,
        "transport": True,
    }


def _verified_post_facts(ref: str = "codex_ref_1") -> dict[str, object]:
    return {
        "ref": ref,
        "expires_at": time.time() + 3600.0,
        "input_coverage": True,
    }


# ---------------------------------------------------------------------------
# 1. The real PostToolUse projection keeps success but marks the cut evidence
# ---------------------------------------------------------------------------


def test_native_truncation_header_keeps_success_and_uses_incomplete_state() -> None:
    ev = parse_codex_hook_payload(
        _post_payload("call-x", {"stdout": NATIVE_HEADER + "\nhello\n"})
    )
    result = to_post_result_event(ev, seq=1)

    # The command really ran: the terminal fact is still ``success``.
    assert result.status == "success"
    # But the observation was cut, so the result carries the model's existing
    # incomplete result status rather than ``complete``.
    assert result.result_status != "complete"
    assert result.result_status == "truncated"


def test_a_complete_response_without_the_header_stays_complete() -> None:
    ev = parse_codex_hook_payload(
        _post_payload("call-x", {"stdout": "hello\n"})
    )
    result = to_post_result_event(ev, seq=1)
    assert result.status == "success"
    assert result.result_status == "complete"


# ---------------------------------------------------------------------------
# 2. Same-session chain: truncated result cannot support R1 replacement
# ---------------------------------------------------------------------------


def test_truncated_read_executes_but_cannot_support_r1_replacement(tmp_path) -> None:
    bridge = CodexOnlineHookBridge()
    binding = _binding(tmp_path)

    assert _permission_decision(_bound_pre(bridge, binding, "c0")) is None
    assert (
        _permission_decision(
            _bound_post(
                bridge,
                binding,
                "c0",
                response={"stdout": NATIVE_HEADER + "\nhello\n"},
                facts=_verified_post_facts("codex_ref_c0"),
            )
        )
        is None
    )

    proof = bridge.session_for(binding).governor._proof
    # The execution fact is not dropped: the result is recorded, keeps its
    # target/digest and stays ``success`` -- only the evidence is isolated.
    record = proof._results["c0"]
    assert record.status == "success"
    assert record.target
    assert record.digest
    assert record.complete is False
    assert record.truncated is True

    # A dependent retry reusing c0 as producer cannot be a complete replacement,
    # so it is not blocked as a repeat: the incomplete evidence abstains.
    retry = _bound_pre(
        bridge,
        binding,
        "c1",
        facts={"producer": "c0", "flags": _verified_proof_flags()},
    )
    assert _permission_decision(retry) is None


def test_complete_read_still_supports_r1_replacement(tmp_path) -> None:
    bridge = CodexOnlineHookBridge()
    binding = _binding(tmp_path)

    assert _permission_decision(_bound_pre(bridge, binding, "c0")) is None
    assert (
        _permission_decision(
            _bound_post(
                bridge,
                binding,
                "c0",
                response={"stdout": "hello\n"},
                facts=_verified_post_facts("codex_ref_c0"),
            )
        )
        is None
    )
    proof = bridge.session_for(binding).governor._proof
    record = proof._results["c0"]
    assert record.complete is True
    assert record.truncated is False

    denied = _bound_pre(
        bridge,
        binding,
        "c1",
        facts={
            "producer": "c0",
            "flags": _verified_proof_flags(),
            "is_final_deliverable": False,
        },
    )
    assert _permission_decision(denied) == "deny"


def test_facts_for_another_producer_cannot_block_the_detector_named_repeat(
    tmp_path, monkeypatch
) -> None:
    """T4-04: a pre-built proof must name the detector's own producer.

    Two identical native reads complete; the second carries no proof, so it
    executes.  Rule① then names the most recent producer while the trusted
    facts still form a valid PreProof for the older one.  Handing that
    differently-produced proof to the governor would strongly block a repeat
    the detector never authorized as proven.
    """

    bridge = CodexOnlineHookBridge()
    binding = _binding(tmp_path)
    session = bridge.session_for(binding)

    assert _permission_decision(_bound_pre(bridge, binding, "c0")) is None
    assert (
        _permission_decision(
            _bound_post(
                bridge,
                binding,
                "c0",
                response={"stdout": "hello\n"},
                facts=_verified_post_facts("codex_ref_c0"),
            )
        )
        is None
    )
    # The second identical read really runs: without trusted facts nothing
    # declares it visible or proves a replacement, so the adapter abstains.
    assert _permission_decision(_bound_pre(bridge, binding, "c1")) is None
    assert (
        _permission_decision(
            _bound_post(bridge, binding, "c1", response={"stdout": "hello\n"})
        )
        is None
    )

    # Spy the detector's own prediction to confirm which prior producer Rule①
    # names.  It records the real return value; neither the hit nor the result
    # is fabricated.
    predicted_refs: list[str] = []
    original_predict = session.detection_session.predict_pre_tool

    def recording_predict(call, event):
        step = original_predict(call, event)
        refs = getattr(step.prediction, "evidence_refs", ()) or ()
        predicted_refs.extend(refs)
        return step

    monkeypatch.setattr(
        session.detection_session, "predict_pre_tool", recording_predict
    )

    # Trusted facts name the older producer c0, which still forms a valid
    # PreProof for this identical read; the detector names the newer c1.
    decision = _permission_decision(
        _bound_pre(
            bridge,
            binding,
            "c2",
            facts={"producer": "c0", "flags": _verified_proof_flags()},
        )
    )

    assert predicted_refs == [f"{BOUND_SESSION}:c1"]
    # The facts producer and the detector's producer are genuinely different.
    assert predicted_refs[0] != f"{BOUND_SESSION}:c0"
    # A proof for the other producer must never authorize a strong denial: the
    # unproven repeat is allowed to execute and detection ran exactly once.
    assert decision is None


# ---------------------------------------------------------------------------
# 3. Free text that merely mentions truncation is never trusted as a header
# ---------------------------------------------------------------------------


def test_truncation_phrase_away_from_the_start_does_not_claim_incomplete() -> None:
    # The notice is a fixed header.  A body that merely quotes it mid-text is
    # ordinary output and must not be re-labelled -- no free-text guessing.
    body = "tool said: Warning: truncated output (original token count: 3)\n"
    ev = parse_codex_hook_payload(_post_payload("call-x", {"stdout": body}))
    result = to_post_result_event(ev, seq=1)
    assert result.status == "success"
    assert result.result_status == "complete"


def test_truncation_phrase_without_a_token_count_is_not_the_native_header() -> None:
    ev = parse_codex_hook_payload(
        _post_payload("call-x", {"stdout": "Warning: truncated output\nhello\n"})
    )
    result = to_post_result_event(ev, seq=1)
    assert result.result_status == "complete"


# ---------------------------------------------------------------------------
# 4. Approval refusal and execution failure keep their existing semantics
# ---------------------------------------------------------------------------


def test_execution_error_with_the_header_keeps_error_semantics() -> None:
    ev = parse_codex_hook_payload(
        _post_payload(
            "call-x",
            {"is_error": True, "error": NATIVE_HEADER + "\nboom"},
        )
    )
    result = to_post_result_event(ev, seq=1)
    assert result.status == "error"
    assert result.result_status == "error"


def test_approval_refusal_with_the_header_keeps_denied_semantics() -> None:
    ev = parse_codex_hook_payload(
        _post_payload(
            "call-x",
            {"denied": True, "stdout": NATIVE_HEADER + "\nhello\n"},
        )
    )
    result = to_post_result_event(ev, seq=1)
    assert result.status == "denied"
    assert result.result_status == "complete"


# ---------------------------------------------------------------------------
# 5. A native refusal notification is never a tool observation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "response",
    [
        {"denied": True, "stdout": "secret file body\n"},
        {"approved": False, "content": "secret file body\n"},
    ],
)
def test_native_refusal_projects_no_execution_body(response) -> None:
    ev = parse_codex_hook_payload(_post_payload("call-x", response))
    result = to_post_result_event(ev, seq=1)

    # The refusal is complete as a notification, but it read nothing: neither
    # the JSON wrapper nor an embedded stdout/content may become the body a
    # downstream graph could mistake for a real observation.
    assert result.status == "denied"
    assert result.result_status == "complete"
    assert result.content is None


def test_refused_only_call_does_not_prove_a_same_path_block(tmp_path) -> None:
    bridge = CodexOnlineHookBridge()
    binding = _binding(tmp_path)

    # c0 is refused before it executes and its notification even carries
    # stdout.  Because no read happened, it must not prove a later same-path
    # read as a repeat.
    assert _permission_decision(_bound_pre(bridge, binding, "c0")) is None
    assert (
        _permission_decision(
            _bound_post(
                bridge,
                binding,
                "c0",
                response={"denied": True, "stdout": "hello\n"},
            )
        )
        is None
    )
    assert _permission_decision(_bound_pre(bridge, binding, "c1")) is None


# ---------------------------------------------------------------------------
# 6. Unified-exec head/tail byte omission is a Bash-only standalone line
# ---------------------------------------------------------------------------


def test_bash_byte_omission_between_head_and_tail_marks_truncated() -> None:
    # The pinned head/tail buffer keeps a non-empty head and tail and inserts
    # one whole omission line between them.  The command still succeeded; only
    # the observation is known to be missing content.
    response = f"head line\n{BYTE_OMISSION}\ntail line\n"
    ev = parse_codex_hook_payload(_bash_post_payload("call-bash", response))
    result = to_post_result_event(ev, seq=1)

    assert result.status == "success"
    assert result.result_status == "truncated"
    # The retained head, tail and the marker itself are still the real body.
    assert result.content == response
    assert "head line" in result.content
    assert "tail line" in result.content


def test_bash_byte_omission_at_the_start_marks_truncated() -> None:
    # ``context.rs`` can put the same marker at the very start of the body.
    response = f"{BYTE_OMISSION}\ntail line\n"
    ev = parse_codex_hook_payload(_bash_post_payload("call-bash", response))
    result = to_post_result_event(ev, seq=1)

    assert result.status == "success"
    assert result.result_status == "truncated"
    assert result.content == response
    assert "tail line" in result.content


def test_bash_byte_omission_with_crlf_line_endings_marks_truncated() -> None:
    response = "head\r\n... 7 bytes omitted ...\r\ntail\r\n"
    ev = parse_codex_hook_payload(_bash_post_payload("call-bash", response))
    result = to_post_result_event(ev, seq=1)

    assert result.status == "success"
    assert result.result_status == "truncated"
    assert result.content == response


def test_byte_omission_mentioned_inline_is_not_the_native_line() -> None:
    # A marker that shares its line with other text is ordinary output, not
    # the native head/tail separator.
    body = f"the log said {BYTE_OMISSION} inline\n"
    ev = parse_codex_hook_payload(_bash_post_payload("call-bash", body))
    result = to_post_result_event(ev, seq=1)
    assert result.status == "success"
    assert result.result_status == "complete"


@pytest.mark.parametrize(
    "line",
    [
        ".. 42 bytes omitted ..",
        "... 42 byte omitted ...",
        "... 42 bytes omitted",
        "... -42 bytes omitted ...",
        "... forty-two bytes omitted ...",
        "...  42 bytes omitted ...",
        "text ... 42 bytes omitted ...",
    ],
)
def test_malformed_byte_omission_line_is_ordinary_output(line: str) -> None:
    response = f"head\n{line}\ntail\n"
    ev = parse_codex_hook_payload(_bash_post_payload("call-bash", response))
    result = to_post_result_event(ev, seq=1)
    assert result.status == "success"
    assert result.result_status == "complete"


def test_zero_byte_omission_is_not_a_missing_content_signal() -> None:
    response = "head\n... 0 bytes omitted ...\ntail\n"
    ev = parse_codex_hook_payload(_bash_post_payload("call-bash", response))
    result = to_post_result_event(ev, seq=1)
    assert result.status == "success"
    assert result.result_status == "complete"


def test_same_byte_omission_line_in_a_non_bash_tool_is_not_this_signal() -> None:
    # The byte-omission line is a Bash-specific native signal.  The same line
    # in another tool's output must not be re-labelled through it.
    response = f"head\n{BYTE_OMISSION}\ntail\n"
    ev = parse_codex_hook_payload(_post_payload("call-read", response))
    result = to_post_result_event(ev, seq=1)
    assert result.status == "success"
    assert result.result_status == "complete"


def test_byte_omission_in_a_wrapped_bash_response_is_not_the_string_signal() -> None:
    # Only a native Bash string response is read.  A structured wrapper is a
    # different transport shape and is left to the existing token header.
    response = {"stdout": f"head\n{BYTE_OMISSION}\ntail\n"}
    ev = parse_codex_hook_payload(_bash_post_payload("call-bash", response))
    result = to_post_result_event(ev, seq=1)
    assert result.status == "success"
    assert result.result_status == "complete"


def test_bash_byte_omission_error_keeps_error_semantics() -> None:
    payload = _bash_post_payload(
        "call-bash", f"head\n{BYTE_OMISSION}\ntail\n"
    )
    payload["is_error"] = True
    ev = parse_codex_hook_payload(payload)
    result = to_post_result_event(ev, seq=1)
    assert result.status == "error"
    assert result.result_status == "error"


def test_bash_byte_omission_refusal_keeps_denied_semantics() -> None:
    payload = _bash_post_payload(
        "call-bash",
        {"denied": True, "stdout": f"head\n{BYTE_OMISSION}\ntail\n"},
    )
    ev = parse_codex_hook_payload(payload)
    result = to_post_result_event(ev, seq=1)
    assert result.status == "denied"
    assert result.result_status == "complete"
    assert result.content is None


def test_bash_byte_omission_result_executes_but_its_evidence_is_incomplete(
    tmp_path,
) -> None:
    bridge = CodexOnlineHookBridge()
    binding = _binding(tmp_path)

    assert _permission_decision(_bound_bash_pre(bridge, binding, "c0")) is None
    assert (
        _permission_decision(
            _bound_bash_post(
                bridge,
                binding,
                "c0",
                response=f"head\n{BYTE_OMISSION}\ntail\n",
                facts=_verified_post_facts("codex_ref_c0"),
            )
        )
        is None
    )

    proof = bridge.session_for(binding).governor._proof
    record = proof._results["c0"]
    # The command really ran and its execution/target facts are kept.
    assert record.status == "success"
    assert record.target
    assert record.digest
    # But the observation is known to be missing content, so it is marked
    # truncated and can never support a complete replacement.
    assert record.truncated is True
    assert record.complete is False


def test_codex_complete_pre_facts_does_not_fabricate_visible_or_transport_flags(
    tmp_path,
) -> None:
    bridge = CodexOnlineHookBridge()
    binding = _binding(tmp_path)

    assert _permission_decision(_bound_pre(bridge, binding, "c0")) is None
    assert (
        _permission_decision(
            _bound_post(
                bridge,
                binding,
                "c0",
                response={"stdout": "hello\n"},
                facts=_verified_post_facts("codex_ref_c0"),
            )
        )
        is None
    )

    runtime = bridge._bound_runtime(binding)
    completed = bridge._complete_pre_facts(runtime, {"producer": "c0"})
    assert completed is not None
    flags = completed.get("flags", {})
    assert "visible" not in flags
    assert "transport" not in flags
    assert "authorized" not in flags
    assert completed["is_final_deliverable"] is None

    # Without explicit verified flags, a retry must fail closed (not deny).
    retry = _bound_pre(bridge, binding, "c1", facts={"producer": "c0"})
    assert _permission_decision(retry) is None


def test_codex_complete_post_facts_does_not_fabricate_ref_ttl_or_input_coverage(
    tmp_path,
) -> None:
    bridge = CodexOnlineHookBridge()
    binding = _binding(tmp_path)

    assert _permission_decision(_bound_pre(bridge, binding, "c0")) is None
    assert (
        _permission_decision(
            _bound_post(bridge, binding, "c0", response={"stdout": "hello\n"})
        )
        is None
    )

    runtime = bridge._bound_runtime(binding)
    result_facts = runtime.attempts["c0"]["result_facts"]
    assert result_facts["ref"] is None
    assert result_facts["expires_at"] is None
    assert result_facts["input_coverage"] is False
    assert "c0" not in runtime.governor._proof._results

    # Even if a retry brings explicit pre flags, an unverified producer lacks
    # ref/TTL/input_coverage so R1 replacement stays unblocked.
    retry = _bound_pre(
        bridge,
        binding,
        "c1",
        facts={"producer": "c0", "flags": _verified_proof_flags()},
    )
    assert _permission_decision(retry) is None

    # Invalid C48 reference format (e.g., colon or slash) is also rejected.
    assert _permission_decision(_bound_pre(bridge, binding, "c2")) is None
    _bound_post(
        bridge,
        binding,
        "c2",
        response={"stdout": "hello\n"},
        facts={
            "ref": "codex:bad_colon_ref",
            "expires_at": time.time() + 3600.0,
            "input_coverage": True,
        },
    )
    bad_facts = runtime.attempts["c2"]["result_facts"]
    assert bad_facts["ref"] is None
    assert "c2" not in runtime.governor._proof._results

