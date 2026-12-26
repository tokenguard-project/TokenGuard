"""Unit tests for Codex hook CLI per-candidate ``written`` confirmation.

The runner route is exercised in-process with a monkeypatched ``submit`` so
every acknowledgement can be inspected without a live wire server.  One
subprocess probe keeps the pure-stdlib cold-start invariant honest.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from src.engine.agent_adapters.codex import (
    CODEX_NATIVE_CAPABILITIES,
    CodexOnlineHookBridge,
)
from src.engine.agent_adapters.native_session import Binding
from src.engine.detection.redundancy.online_governor import (
    GovernanceAuditRecord,
    GovernanceDecision,
)
from src.engine.detection.redundancy.online_policy import (
    AblationArm,
    BehaviorMajorClass,
    InterventionAction,
    OnlineDeliveryPayload,
)
from src.engine.detection.redundancy.online_runtime import POLICY_REVISION
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
from src.harness import bridge_protocol
from src.harness.hooks import codex_hook_cli
from src.harness.hooks.codex_hook_cli import (
    InstrumentationFailed,
    _WireReceipt,
    _confirm_written,
    _written_deliveries_to_confirm,
    _written_deny,
    run_codex_hook,
)

ROOT = Path(__file__).resolve().parents[2]

_FORBIDDEN_COLD_MODULES = (
    "sqlalchemy",
    "src.engine.detection.redundancy.online_engine",
    "src.engine.agent_adapters.codex",
    "src.engine.agent_adapters.claude",
    "src.harness.profile.session_profile",
    "src.harness.native_session",
)


def _digest(text: str) -> str:
    return hashlib.sha256(
        text.encode("utf-8", "surrogatepass")
    ).hexdigest()[:32]


def _evidence(bound_text: str, delivery_id: str) -> str:
    return f"codex-out:{_digest(bound_text)}:{delivery_id}"


def _payload(
    event: str = "PreToolUse",
    *,
    session_id: str = "sess-1",
    **extra: object,
) -> str:
    data: dict[str, object] = {
        "hook_event_name": event,
        "session_id": session_id,
        "tool_use_id": "call-1",
        "tool_name": "exec_command",
        "tool_input": {"cmd": "ls"},
    }
    data.update(extra)
    return json.dumps(data)


class _WireStub:
    """Record every wire event; answer runner submits with one receipt."""

    def __init__(
        self,
        receipt: object,
        *,
        raise_on_ack: int | None = None,
    ) -> None:
        self.receipt = receipt
        self.raise_on_ack = raise_on_ack
        self.calls: list[dict] = []

    def __call__(self, root, host, event, *, timeout_ms):
        self.calls.append(dict(event))
        if event.get("kind") == "ack":
            if (
                self.raise_on_ack is not None
                and self.ack_count() == self.raise_on_ack
            ):
                raise InstrumentationFailed("lost")
            return _WireReceipt(seq=len(self.calls), body={}, delivery_ids=())
        return self.receipt

    def acks(self) -> list[dict]:
        return [call for call in self.calls if call.get("kind") == "ack"]

    def ack_count(self) -> int:
        return sum(1 for call in self.calls if call.get("kind") == "ack")


def _run_hook(
    monkeypatch: pytest.MonkeyPatch,
    payload: str,
    receipt: object,
    tmp_path: Path,
    *,
    stdout: object | None = None,
    raise_on_ack: int | None = None,
) -> tuple[int, object, _WireStub, list[dict]]:
    stub = _WireStub(receipt, raise_on_ack=raise_on_ack)
    monkeypatch.setattr(codex_hook_cli, "submit", stub)
    out = stdout if stdout is not None else io.StringIO()
    rc = run_codex_hook(io.StringIO(payload), out, state_dir=tmp_path)
    return rc, out, stub, stub.acks()


class _BrokenStdout:
    def write(self, _text: str) -> int:
        raise BrokenPipeError("broken")

    def flush(self) -> None:
        pass


class _ShortStdout:
    def write(self, text: str) -> int:
        return len(text) - 1

    def flush(self) -> None:
        pass


# -- 1: PreToolUse deny ----------------------------------------------------


def test_pre_tool_use_deny_confirms_written_with_deterministic_ids(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    reason = "The online governor denied this call."
    body = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }
    receipt = _WireReceipt(seq=1, body=body, delivery_ids=("delivery-1",))
    rc, out, _stub, acks = _run_hook(
        monkeypatch, _payload(), receipt, tmp_path
    )
    assert rc == 0
    assert json.loads(out.getvalue()) == body
    assert _written_deny(out.getvalue()) is True
    assert len(acks) == 1
    ack = acks[0]
    assert ack["session_id"] == "sess-1"
    assert ack["delivery_id"] == "delivery-1"
    assert ack["stage"] == "written"
    assert ack["evidence_id"] == _evidence(reason, "delivery-1")
    assert ack["event_id"] == "codex-ack:sess-1:delivery-1:written"
    assert "actor" not in ack

    # A replay of the same native event yields the identical envelope.
    replay_receipt = _WireReceipt(
        seq=1, body=body, delivery_ids=("delivery-1",)
    )
    _rc, _out, _stub, replay_acks = _run_hook(
        monkeypatch, _payload(), replay_receipt, tmp_path
    )
    assert replay_acks == acks


# -- 2: PostToolUse additionalContext (ISSUE-07) ---------------------------


def test_post_tool_use_additional_context_confirms_written(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    context = "Remember to cite the file you just read."
    body = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": context,
        }
    }
    receipt = _WireReceipt(seq=1, body=body, delivery_ids=("delivery-1",))
    rc, out, _stub, acks = _run_hook(
        monkeypatch, _payload("PostToolUse"), receipt, tmp_path
    )
    assert rc == 0
    assert json.loads(out.getvalue()) == body
    assert _written_deny(out.getvalue()) is False
    assert len(acks) == 1
    assert acks[0]["delivery_id"] == "delivery-1"
    assert acks[0]["stage"] == "written"
    assert acks[0]["evidence_id"] == _evidence(context, "delivery-1")


# -- 3: other actionable surfaces -----------------------------------------


@pytest.mark.parametrize(
    ("event", "body", "expected_text"),
    [
        (
            "UserPromptSubmit",
            {
                "hookSpecificOutput": {
                    "hookEventName": "UserPromptSubmit",
                    "additionalContext": "keep the answer short",
                }
            },
            "keep the answer short",
        ),
        (
            "PreToolUse",
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "additionalContext": "prefer read_file",
                }
            },
            "prefer read_file",
        ),
        (
            "PostToolUseFailure",
            {
                "hookSpecificOutput": {
                    "hookEventName": "PostToolUseFailure",
                    "additionalContext": "retry once",
                }
            },
            "retry once",
        ),
        (
            "Stop",
            {"decision": "block", "reason": "finish the remaining test"},
            "finish the remaining test",
        ),
    ],
)
def test_other_actionable_surfaces_confirm_written(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    event: str,
    body: dict,
    expected_text: str,
) -> None:
    receipt = _WireReceipt(seq=1, body=body, delivery_ids=("delivery-1",))
    rc, out, _stub, acks = _run_hook(
        monkeypatch, _payload(event), receipt, tmp_path
    )
    assert rc == 0
    assert json.loads(out.getvalue()) == body
    assert len(acks) == 1
    assert acks[0]["delivery_id"] == "delivery-1"
    assert acks[0]["evidence_id"] == _evidence(
        expected_text, "delivery-1"
    )


# -- 4: non-actionable bodies send no confirmation ------------------------


@pytest.mark.parametrize(
    ("event", "body"),
    [
        ("PreToolUse", {}),
        (
            "PostToolUse",
            {
                "hookSpecificOutput": {
                    "hookEventName": "PostToolUse",
                    "additionalContext": "   \n\t ",
                }
            },
        ),
        (
            "PreToolUse",
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": "  ",
                }
            },
        ),
        (
            "PostToolUse",
            {"hookSpecificOutput": {"hookEventName": "PostToolUse"}},
        ),
        (
            "SessionEnd",
            {
                "hookSpecificOutput": {
                    "hookEventName": "SessionEnd",
                    "additionalContext": "not actionable here",
                }
            },
        ),
        ("Stop", {"decision": "approve", "reason": "not a block"}),
        ("Stop", {"reason": "orphan reason without decision"}),
        ("PostToolUse", {"systemMessage": "only a system message"}),
    ],
)
def test_non_actionable_bodies_send_no_written_ack(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    event: str,
    body: dict,
) -> None:
    receipt = _WireReceipt(
        seq=1, body=body, delivery_ids=("delivery-1", "delivery-2")
    )
    rc, out, stub, acks = _run_hook(
        monkeypatch, _payload(event), receipt, tmp_path
    )
    assert rc == 0
    assert json.loads(out.getvalue()) == body
    assert acks == []
    assert len(stub.calls) == 1


def test_written_deliveries_to_confirm_rejects_malformed_text() -> None:
    for text in ("not json", "[]", "{}", "", "null"):
        assert _written_deliveries_to_confirm(text, ("d1",)) == ()
    assert (
        _written_deliveries_to_confirm(
            json.dumps({"decision": "block", "reason": "x"}), ()
        )
        == ()
    )


# -- 5: multi-candidate without delivery_texts fails closed ---------------


def test_multi_candidate_without_delivery_texts_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": "first paragraph\n\nsecond paragraph",
        }
    }
    receipt = _WireReceipt(
        seq=1, body=body, delivery_ids=("delivery-1", "delivery-2")
    )
    rc, out, stub, acks = _run_hook(
        monkeypatch, _payload("PostToolUse"), receipt, tmp_path
    )
    assert rc == 0
    assert json.loads(out.getvalue()) == body
    assert acks == []
    assert len(stub.calls) == 1


# -- 6: multi-candidate partial write with delivery_texts -----------------


def test_partial_write_with_delivery_texts_confirms_only_written_candidate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": "first paragraph",
        }
    }
    receipt = _WireReceipt(
        seq=1,
        body=body,
        delivery_ids=("delivery-1", "delivery-2"),
        delivery_texts={
            "delivery-1": "first paragraph",
            "delivery-2": "second paragraph",
        },
    )
    rc, _out, _stub, acks = _run_hook(
        monkeypatch, _payload("PostToolUse"), receipt, tmp_path
    )
    assert rc == 0
    assert [ack["delivery_id"] for ack in acks] == ["delivery-1"]
    assert acks[0]["evidence_id"] == _evidence(
        "first paragraph", "delivery-1"
    )


def test_delivery_texts_respects_explicit_written_delivery_ids(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": "first paragraph\n\nsecond paragraph",
        }
    }
    receipt = _WireReceipt(
        seq=1,
        body=body,
        delivery_ids=("delivery-1", "delivery-2"),
        written_delivery_ids=("delivery-2",),
        delivery_texts={
            "delivery-1": "first paragraph",
            "delivery-2": "second paragraph",
        },
    )
    rc, _out, _stub, acks = _run_hook(
        monkeypatch, _payload("PostToolUse"), receipt, tmp_path
    )
    assert rc == 0
    assert [ack["delivery_id"] for ack in acks] == ["delivery-2"]
    assert acks[0]["evidence_id"] == _evidence(
        "second paragraph", "delivery-2"
    )


# -- 7: multi-candidate partial write without delivery_texts --------------


def test_partial_write_without_delivery_texts_confirms_nobody(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": "only one paragraph written",
        }
    }
    receipt = _WireReceipt(
        seq=1, body=body, delivery_ids=("delivery-1", "delivery-2")
    )
    rc, _out, stub, acks = _run_hook(
        monkeypatch, _payload("PostToolUse"), receipt, tmp_path
    )
    assert rc == 0
    assert acks == []
    assert len(stub.calls) == 1


def test_written_deliveries_to_confirm_rule_b_bindings() -> None:
    post = json.dumps(
        {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": "one\n\ntwo",
            }
        }
    )
    assert _written_deliveries_to_confirm(
        post, ("d1", "d2"), written_delivery_ids=("d1",)
    ) == (("d1", "one\n\ntwo"),)
    # Multiple written ids without delivery_texts cannot be split on "\n\n".
    assert (
        _written_deliveries_to_confirm(
            post, ("d1", "d2"), written_delivery_ids=("d1", "d2")
        )
        == ()
    )

    deny_plus_guidance = json.dumps(
        {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": "denied",
                "additionalContext": "guidance",
            }
        }
    )
    assert (
        _written_deliveries_to_confirm(
            deny_plus_guidance,
            ("d1", "d2"),
            written_delivery_ids=("d1", "d2"),
        )
        == ()
    )
    # A single written id is still ambiguous when two surfaces were written.
    assert (
        _written_deliveries_to_confirm(
            deny_plus_guidance,
            ("d1", "d2"),
            written_delivery_ids=("d1",),
        )
        == ()
    )

    ambiguous = json.dumps(
        {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": "one\n\ntwo\n\nthree",
            }
        }
    )
    assert (
        _written_deliveries_to_confirm(
            ambiguous,
            ("d1", "d2", "d3"),
            written_delivery_ids=("d1", "d2"),
        )
        == ()
    )


def test_written_deliveries_to_confirm_dedupes_ids() -> None:
    stop = json.dumps({"decision": "block", "reason": "stop now"})
    assert _written_deliveries_to_confirm(stop, ("d1", "d1")) == (
        ("d1", "stop now"),
    )
    assert _written_deliveries_to_confirm(stop, ("", None)) == ()


# -- 8: broken or short writes --------------------------------------------


def test_broken_or_short_write_sends_no_written_ack(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": "denied",
        }
    }
    receipt = _WireReceipt(seq=1, body=body, delivery_ids=("delivery-1",))
    for sink in (_BrokenStdout(), _ShortStdout()):
        stub = _WireStub(receipt)
        monkeypatch.setattr(codex_hook_cli, "submit", stub)
        rc = run_codex_hook(
            io.StringIO(_payload()), sink, state_dir=tmp_path
        )
        assert rc == 0
        assert stub.acks() == []
        assert len(stub.calls) == 1


def test_confirmation_failure_stops_without_touching_stdout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": "first\n\nsecond",
        }
    }
    receipt = _WireReceipt(
        seq=1,
        body=body,
        delivery_ids=("delivery-1", "delivery-2"),
        delivery_texts={
            "delivery-1": "first",
            "delivery-2": "second",
        },
    )
    rc, out, stub, acks = _run_hook(
        monkeypatch,
        _payload("PostToolUse"),
        receipt,
        tmp_path,
        raise_on_ack=1,
    )
    assert rc == 0
    assert out.getvalue() == json.dumps(dict(body), ensure_ascii=False) + "\n"
    assert [ack["delivery_id"] for ack in acks] == ["delivery-1"]
    assert stub.ack_count() == 1


# -- 9: proven agent_id propagation ---------------------------------------


def test_agent_id_propagates_and_blank_agent_id_is_omitted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": "reminder",
        }
    }
    receipt = _WireReceipt(seq=1, body=body, delivery_ids=("delivery-1",))
    rc, _out, stub, acks = _run_hook(
        monkeypatch,
        _payload("PostToolUse", agent_id="agent-7"),
        receipt,
        tmp_path,
    )
    assert rc == 0
    assert len(acks) == 1
    assert acks[0]["actor"] == "agent-7"
    assert acks[0]["event_id"] == (
        "codex-ack:sess-1:agent-7:delivery-1:written"
    )
    routed = [call for call in stub.calls if call.get("kind") != "ack"]
    assert len(routed) == 1
    assert routed[0].get("actor") == "agent-7"

    blank_receipt = _WireReceipt(
        seq=1, body=body, delivery_ids=("delivery-1",)
    )
    rc, _out, _stub, acks = _run_hook(
        monkeypatch,
        _payload("PostToolUse", agent_id="   "),
        blank_receipt,
        tmp_path,
    )
    assert rc == 0
    assert len(acks) == 1
    assert "actor" not in acks[0]
    assert acks[0]["event_id"] == "codex-ack:sess-1:delivery-1:written"


# -- receipt compatibility, wire parsing, legacy helper -------------------


def test_receipt_without_candidate_binding_fields_still_confirms(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _NativeLikeReceipt:
        seq = 1
        body = {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": "reminder",
            }
        }
        delivery_ids = ("delivery-1",)
        valid = True

    rc, _out, _stub, acks = _run_hook(
        monkeypatch,
        _payload("PostToolUse"),
        _NativeLikeReceipt(),
        tmp_path,
    )
    assert rc == 0
    assert len(acks) == 1
    assert acks[0]["delivery_id"] == "delivery-1"
    assert acks[0]["evidence_id"] == _evidence("reminder", "delivery-1")


def _install_wire_response(
    monkeypatch: pytest.MonkeyPatch, response: dict
) -> None:
    payload = json.dumps(response).encode("utf-8")
    frame = struct.pack(">I", len(payload)) + payload

    class _Connection:
        def send_bytes(self, data: bytes) -> None:
            pass

        def poll(self, timeout: float) -> bool:
            return True

        def recv_bytes(self) -> bytes:
            return frame

        def close(self) -> None:
            pass

    monkeypatch.delitem(
        sys.modules, "src.harness.native_session", raising=False
    )
    monkeypatch.setattr(
        codex_hook_cli, "Client", lambda *args, **kwargs: _Connection()
    )


def test_submit_wires_optional_candidate_binding_fields(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": "reminder",
        }
    }
    _install_wire_response(
        monkeypatch,
        {
            "seq": 4,
            "body": body,
            "delivery_ids": ["d1"],
            "written_delivery_ids": ["d1"],
            "delivery_texts": {"d1": "reminder"},
        },
    )
    receipt = codex_hook_cli.submit(
        tmp_path, "codex", {"event_id": "e1"}, timeout_ms=1000
    )
    assert receipt.seq == 4
    assert receipt.delivery_ids == ("d1",)
    assert receipt.written_delivery_ids == ("d1",)
    assert receipt.delivery_texts == {"d1": "reminder"}


@pytest.mark.parametrize(
    ("extra", "expected_ids", "expected_texts"),
    [
        ({}, None, None),
        ({"written_delivery_ids": []}, (), None),
        (
            {"written_delivery_ids": "d1", "delivery_texts": {"d1": ""}},
            (),
            None,
        ),
        (
            {"written_delivery_ids": ["d1", ""], "delivery_texts": None},
            (),
            None,
        ),
    ],
)
def test_submit_keeps_defaults_for_invalid_candidate_fields(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    extra: dict,
    expected_ids: tuple[str, ...] | None,
    expected_texts: dict | None,
) -> None:
    response = {
        "seq": 1,
        "body": {"decision": "block", "reason": "stop"},
        "delivery_ids": ["d1"],
        **extra,
    }
    _install_wire_response(monkeypatch, response)
    receipt = codex_hook_cli.submit(
        tmp_path, "codex", {"event_id": "e1"}, timeout_ms=1000
    )
    assert receipt.written_delivery_ids == expected_ids
    assert receipt.delivery_texts == expected_texts


def test_confirm_written_legacy_signature_hashes_full_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    stub = _WireStub(_WireReceipt(seq=1, body={}, delivery_ids=()))
    monkeypatch.setattr(codex_hook_cli, "submit", stub)
    text = (
        '{"hookSpecificOutput":{"hookEventName":"PreToolUse",'
        '"permissionDecision":"deny","permissionDecisionReason":"stop"}}\n'
    )
    _confirm_written(
        tmp_path, "sess-1", "agent-7", ("delivery-1", "delivery-2"), text
    )
    acks = stub.acks()
    assert [ack["delivery_id"] for ack in acks] == [
        "delivery-1",
        "delivery-2",
    ]
    for ack in acks:
        assert ack["evidence_id"] == (
            f"codex-out:{_digest(text)}:{ack['delivery_id']}"
        )
        assert ack["actor"] == "agent-7"
        assert ack["event_id"] == (
            f"codex-ack:sess-1:agent-7:{ack['delivery_id']}:written"
        )


# -- P0-05: exact written confirmation ------------------------------------


def test_p0_05_substring_never_confirms_prefix_candidate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": "read a.py again",
        }
    }
    receipt = _WireReceipt(
        seq=1,
        body=body,
        delivery_ids=("d1", "d2"),
        delivery_texts={"d1": "read a.py", "d2": "read a.py again"},
    )
    rc, _out, _stub, acks = _run_hook(
        monkeypatch, _payload("PostToolUse"), receipt, tmp_path
    )
    assert rc == 0
    assert [ack["delivery_id"] for ack in acks] == ["d2"]
    assert acks[0]["evidence_id"] == _evidence("read a.py again", "d2")


def test_p0_05_explicit_empty_written_delivery_ids_fails_closed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": "reminder",
        }
    }
    _install_wire_response(
        monkeypatch,
        {
            "seq": 1,
            "body": body,
            "delivery_ids": ["d1"],
            "written_delivery_ids": [],
        },
    )
    wire_receipt = codex_hook_cli.submit(
        tmp_path, "codex", {"event_id": "e1"}, timeout_ms=1000
    )
    assert wire_receipt.written_delivery_ids == ()
    assert (
        _written_deliveries_to_confirm(
            json.dumps(dict(body)) + "\n",
            wire_receipt.delivery_ids,
            written_delivery_ids=wire_receipt.written_delivery_ids,
            delivery_texts=wire_receipt.delivery_texts,
        )
        == ()
    )

    receipt = _WireReceipt(
        seq=1,
        body=body,
        delivery_ids=("d1",),
        written_delivery_ids=(),
        delivery_texts={"d1": "reminder"},
    )
    rc, _out, stub, acks = _run_hook(
        monkeypatch, _payload("PostToolUse"), receipt, tmp_path
    )
    assert rc == 0
    assert acks == []
    assert len(stub.calls) == 1


def test_p0_05_multi_paragraph_single_message_cannot_forge_two_deliveries() -> (
    None
):
    post = json.dumps(
        {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": "Paragraph 1.\n\nParagraph 2.",
            }
        }
    )
    assert _written_deliveries_to_confirm(post, ("d1", "d2")) == ()


def test_p0_05_multi_paragraph_with_delivery_texts_confirms_only_exact_match() -> (
    None
):
    post = json.dumps(
        {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": "Paragraph 1.\n\nParagraph 2.",
            }
        }
    )
    assert _written_deliveries_to_confirm(
        post,
        ("d1", "d2"),
        delivery_texts={
            "d1": "Paragraph 1.\n\nParagraph 2.",
            "d2": "Other text",
        },
    ) == (("d1", "Paragraph 1.\n\nParagraph 2."),)


def test_p0_05_duplicate_text_single_occurrence_fails_closed_for_extra_candidate() -> (
    None
):
    post = json.dumps(
        {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": "Notice",
            }
        }
    )
    assert (
        _written_deliveries_to_confirm(
            post,
            ("d1", "d2"),
            delivery_texts={"d1": "Notice", "d2": "Notice"},
        )
        == ()
    )


def test_p0_05_overlapping_paragraph_candidates_fail_closed_in_both_orders() -> (
    None
):
    post = json.dumps(
        {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": "read a.py\n\nagain",
            }
        }
    )
    delivery_texts = {"d1": "read a.py", "d2": "read a.py\n\nagain"}
    assert (
        _written_deliveries_to_confirm(
            post, ("d1", "d2"), delivery_texts=delivery_texts
        )
        == ()
    )
    assert (
        _written_deliveries_to_confirm(
            post, ("d2", "d1"), delivery_texts=delivery_texts
        )
        == ()
    )


def test_p0_05_overlapping_component_fails_closed_while_disjoint_candidate_confirms() -> (
    None
):
    post = json.dumps(
        {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": (
                    "read a.py\n\nagain\n\nindependent reminder"
                ),
            }
        }
    )
    delivery_texts = {
        "d1": "read a.py",
        "d2": "read a.py\n\nagain",
        "d3": "independent reminder",
    }
    for order in (
        ("d1", "d2", "d3"),
        ("d2", "d1", "d3"),
        ("d3", "d2", "d1"),
    ):
        assert _written_deliveries_to_confirm(
            post, order, delivery_texts=delivery_texts
        ) == (("d3", "independent reminder"),)


def test_p0_05_two_disjoint_paragraphs_confirm_both_candidates_order_independently() -> (
    None
):
    post = json.dumps(
        {
            "hookSpecificOutput": {
                "hookEventName": "PostToolUse",
                "additionalContext": "First reminder.\n\nSecond reminder.",
            }
        }
    )
    delivery_texts = {
        "d1": "First reminder.",
        "d2": "Second reminder.",
    }
    assert _written_deliveries_to_confirm(
        post, ("d1", "d2"), delivery_texts=delivery_texts
    ) == (
        ("d1", "First reminder."),
        ("d2", "Second reminder."),
    )
    assert _written_deliveries_to_confirm(
        post, ("d2", "d1"), delivery_texts=delivery_texts
    ) == (
        ("d2", "Second reminder."),
        ("d1", "First reminder."),
    )


def test_p0_05_stop_multi_reason_disjoint_span_confirms_each_candidate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = {
        "decision": "block",
        "reason": "Stop reason A\n\nStop reason B",
    }
    delivery_texts = (
        ("d1", "Stop reason A"),
        ("d2", "Stop reason B"),
    )
    assert _written_deliveries_to_confirm(
        json.dumps(body) + "\n",
        ("d1", "d2"),
        written_delivery_ids=("d1", "d2"),
        delivery_texts=delivery_texts,
    ) == (("d1", "Stop reason A"), ("d2", "Stop reason B"))

    receipt = _WireReceipt(
        seq=1,
        body=body,
        delivery_ids=("d1", "d2"),
        written_delivery_ids=("d1", "d2"),
        delivery_texts=delivery_texts,
    )
    rc, out, _stub, acks = _run_hook(
        monkeypatch, _payload("Stop"), receipt, tmp_path
    )
    assert rc == 0
    assert json.loads(out.getvalue()) == body
    assert [ack["delivery_id"] for ack in acks] == ["d1", "d2"]
    assert [ack["evidence_id"] for ack in acks] == [
        _evidence("Stop reason A", "d1"),
        _evidence("Stop reason B", "d2"),
    ]

    overlapping_body = {
        "decision": "block",
        "reason": "Stop reason\n\nStop reason B",
    }
    overlapping_texts = (
        ("d1", "Stop reason"),
        ("d2", "Stop reason\n\nStop reason B"),
    )
    assert (
        _written_deliveries_to_confirm(
            json.dumps(overlapping_body) + "\n",
            ("d1", "d2"),
            written_delivery_ids=("d1", "d2"),
            delivery_texts=overlapping_texts,
        )
        == ()
    )
    overlapping_receipt = _WireReceipt(
        seq=1,
        body=overlapping_body,
        delivery_ids=("d1", "d2"),
        written_delivery_ids=("d1", "d2"),
        delivery_texts=overlapping_texts,
    )
    rc, out, stub, acks = _run_hook(
        monkeypatch, _payload("Stop"), overlapping_receipt, tmp_path
    )
    assert rc == 0
    assert json.loads(out.getvalue()) == overlapping_body
    assert acks == []
    assert len(stub.calls) == 1


def test_p0_05_explicit_empty_written_delivery_ids_never_falls_back_to_single_candidate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = {"decision": "block", "reason": "Stop reason"}
    rendered = json.dumps(body) + "\n"
    assert (
        _written_deliveries_to_confirm(
            rendered,
            ("d1",),
            written_delivery_ids=(),
            delivery_texts=(("d1", "Stop reason"),),
        )
        == ()
    )
    assert (
        _written_deliveries_to_confirm(
            rendered, ("d1",), written_delivery_ids=()
        )
        == ()
    )

    receipt = _WireReceipt(
        seq=1,
        body=body,
        delivery_ids=("d1",),
        written_delivery_ids=(),
        delivery_texts=(("d1", "Stop reason"),),
    )
    rc, out, stub, acks = _run_hook(
        monkeypatch, _payload("Stop"), receipt, tmp_path
    )
    assert rc == 0
    assert json.loads(out.getvalue()) == body
    assert acks == []
    assert len(stub.calls) == 1


def _codex_post_decision(
    delivery_id: str, message: str, *, session_id: str
) -> GovernanceDecision:
    action = InterventionAction.REMIND_POST
    payload = OnlineDeliveryPayload(
        delivery_id=delivery_id,
        session_id=session_id,
        call_id="call-1",
        policy_subtype="F.1",
        raw_subtype="F.1",
        major_class=BehaviorMajorClass.REDUNDANCY,
        action=action,
        message=message,
        policy_revision=POLICY_REVISION,
        stage="post",
        evidence_summary="post-result reminder",
    )
    return GovernanceDecision(
        allow_execution=True,
        action=action,
        hit=None,
        balance=None,
        payload=payload,
        audit=GovernanceAuditRecord(
            delivery_id=delivery_id,
            session_id=session_id,
            turn_id="turn-1",
            call_id="call-1",
            stage="post",
            detected=True,
            policy_subtype="F.1",
            raw_subtype="F.1",
            policy_action=action.value,
            balance_decision=None,
            allow_execution=True,
            decided_at=0.0,
        ),
    )


def test_p0_05_codex_bridge_protocol_propagates_multi_candidate_delivery_texts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    session_id = "sess-1"
    first = "First guidance."
    second = "Second guidance."
    output = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": f"{first}\n\n{second}",
        }
    }
    post_decisions = [
        _codex_post_decision("d1", first, session_id=session_id),
        _codex_post_decision("d2", second, session_id=session_id),
    ]
    stop_decisions = [
        _codex_post_decision("d3", "Stop reminder.", session_id=session_id)
    ]
    binding = Binding(
        scope=("codex", "run-1", session_id, "main", 0),
        version="0.160.0",
        arm=AblationArm.VANILLA,
        revision=POLICY_REVISION,
        ledger=TrajectoryLedger(
            task_id="task", harness="codex", model_id="main-model"
        ),
        audit_path=tmp_path / "audit.jsonl",
        semantic=None,
        capabilities=CODEX_NATIVE_CAPABILITIES,
        path_platform="posix",
    )
    bridge = CodexOnlineHookBridge()

    def dispatch_bound(runtime, ev, seq, facts):
        if ev.hook_event_name == "Stop":
            return {}, stop_decisions
        return output, post_decisions

    monkeypatch.setattr(bridge, "_dispatch_bound", dispatch_bound)

    post_payload = {
        "hook_event_name": "PostToolUse",
        "session_id": session_id,
        "turn_id": "turn-1",
        "cwd": "/repo",
        "tool_name": "exec_command",
        "tool_input": {"cmd": "ls"},
        "tool_use_id": "call-1",
        "tool_response": {"stdout": "ok\n"},
    }
    receipt = bridge.handle_bound(binding, post_payload)
    assert receipt.delivery_ids == ("d1", "d2")
    assert receipt.written_delivery_ids == ("d1", "d2")
    assert receipt.delivery_texts == {"d1": first, "d2": second}

    frame = bridge_protocol._success(1, "req-1", receipt)
    assert frame["written_delivery_ids"] == ["d1", "d2"]
    assert frame["delivery_texts"] == {"d1": first, "d2": second}

    rendered = json.dumps(dict(receipt.body)) + "\n"
    assert _written_deliveries_to_confirm(
        rendered,
        receipt.delivery_ids,
        written_delivery_ids=receipt.written_delivery_ids,
        delivery_texts=receipt.delivery_texts,
    ) == (("d1", first), ("d2", second))

    stop_payload = {
        "hook_event_name": "Stop",
        "session_id": session_id,
        "turn_id": "turn-1",
        "cwd": "/repo",
        "last_assistant_message": "done",
    }
    stop_receipt = bridge.handle_bound(binding, stop_payload)
    assert stop_receipt.body == {}
    assert stop_receipt.written_delivery_ids == ()
    assert stop_receipt.delivery_texts is None
    assert (
        _written_deliveries_to_confirm(
            json.dumps(dict(stop_receipt.body)) + "\n",
            stop_receipt.delivery_ids,
            written_delivery_ids=stop_receipt.written_delivery_ids,
            delivery_texts=stop_receipt.delivery_texts,
        )
        == ()
    )


def test_p0_05_codex_hook_cli_confirms_multi_candidate_via_wire_frame(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    body = {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": "First guidance.\n\nSecond guidance.",
        }
    }
    _install_wire_response(
        monkeypatch,
        {
            "seq": 1,
            "body": body,
            "delivery_ids": ["d1", "d2"],
            "written_delivery_ids": ["d1", "d2"],
            "delivery_texts": {
                "d1": "First guidance.",
                "d2": "Second guidance.",
            },
        },
    )
    wire_receipt = codex_hook_cli.submit(
        tmp_path, "codex", {"event_id": "e1"}, timeout_ms=1000
    )
    rc, out, _stub, acks = _run_hook(
        monkeypatch, _payload("PostToolUse"), wire_receipt, tmp_path
    )
    assert rc == 0
    assert json.loads(out.getvalue()) == body
    assert [ack["delivery_id"] for ack in acks] == ["d1", "d2"]
    assert [ack["evidence_id"] for ack in acks] == [
        _evidence("First guidance.", "d1"),
        _evidence("Second guidance.", "d2"),
    ]
    assert [ack["stage"] for ack in acks] == ["written", "written"]


# -- cold-start stdlib invariant ------------------------------------------


def test_codex_hook_cli_runner_route_stays_pure_stdlib(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "missing_state"
    payload = _payload()
    probe = (
        "import io, json, sys\n"
        "from src.harness.hooks import codex_hook_cli\n"
        "buf_out = io.StringIO()\n"
        "rc = codex_hook_cli.run_codex_hook("
        "io.StringIO(sys.stdin.read()), buf_out, state_dir=%r)\n"
        "loaded = [m for m in sys.modules "
        "if any(m == f or m.startswith(f + '.') for f in %r)]\n"
        "print(json.dumps({'rc': rc, 'out': buf_out.getvalue().strip(), "
        "'loaded': loaded}))\n"
    ) % (str(state_dir), _FORBIDDEN_COLD_MODULES)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        input=payload,
        capture_output=True,
        text=True,
        env=env,
        cwd=str(ROOT),
        timeout=30,
        check=True,
    )
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["rc"] == 0
    assert result["out"] == "{}"
    assert result["loaded"] == []
