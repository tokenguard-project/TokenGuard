"""C36: versioned DSH frame channel, kind/name routing and ACK honesty.

Every case is synthetic and offline.  A recording dispatch returns a C31
``Receipt``; the continuation cases start the real C32 in-process runner on
an isolated temporary directory.  No model request, network listener, real
host session, raw trajectory or process-control call is used.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

from src.engine.agent_adapters.dsh import DshOnlineBridge
from src.engine.agent_adapters.native_session import Binding
from src.engine.detection.redundancy.online_governor import OnlineGovernor
from src.engine.detection.redundancy.online_policy import (
    PROVISIONAL_DEFAULT_ACTIONS,
    AblationArm,
    InterventionAction,
    OnlinePolicyConfig,
)
from src.engine.detection.redundancy.online_runtime import POLICY_REVISION
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
from src.harness import dsh_bridge as bridge_module
from src.harness.native_session import (
    InstrumentationFailed,
    serve_run,
    stop_run,
    submit,
)
from src.harness.receipt_store import Receipt, SessionKey

HOST = "dsh"
RUN = "run-c36"
SESSION = "session-c36"
ACTOR = "actor-c36"
VERSION = "0.2.3-alpha.3"  # locked DSH harness version (J7)
FRAME_V = 2
CALL = "c1"


def _scope(
    *,
    run: str = RUN,
    session: str = SESSION,
    actor: str = ACTOR,
    generation: int = 0,
    producer: str | None = None,
) -> dict[str, object]:
    scope: dict[str, object] = {
        "run": run,
        "session": session,
        "actor": actor,
        "generation": generation,
    }
    if producer is not None:
        scope["producer"] = producer
    return scope


def _event(kind: str, name: str | None = None, **fields: object) -> dict:
    event: dict[str, object] = {"kind": kind}
    if name is not None:
        event["name"] = name
    event.update(fields)
    return event


def _frame(
    *,
    seq: int = 1,
    epoch: int = 1,
    request_id: str = "req-1",
    event_id: str = "evt-1",
    scope: dict[str, object] | None = None,
    event: dict[str, object] | None = None,
    deadline_ms: int = 2000,
    v: int = FRAME_V,
) -> dict[str, object]:
    return {
        "v": v,
        "epoch": epoch,
        "request_id": request_id,
        "seq": seq,
        "event_id": event_id,
        "scope": _scope() if scope is None else scope,
        "event": (
            _event(
                "tool",
                "tools/pre-execute",
                session_id=SESSION,
                run_id=RUN,
                call_id=CALL,
                tool_name="read",
                tool_input={"path": "/repo/a.py"},
            )
            if event is None
            else event
        ),
        "deadline_ms": deadline_ms,
    }


def _recorder(
    calls: list[dict[str, object]],
    *,
    body: dict[str, object] | None = None,
    delivery_ids: tuple[str, ...] = ("delivery-1",),
):
    def dispatch(fact):
        calls.append(dict(fact))
        return Receipt(
            seq=len(calls),
            body=dict(body if body is not None else {"decision": "allow"}),
            delivery_ids=delivery_ids,
        )

    return dispatch


def _adapter_dispatch(bridge: DshOnlineBridge, calls: list[dict[str, object]]):
    def dispatch(fact):
        calls.append(dict(fact))
        return Receipt(
            seq=len(calls),
            body=bridge.handle_event(fact),
            delivery_ids=(),
        )

    return dispatch


def _responses(stdout: io.StringIO) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for line in stdout.getvalue().splitlines()
        if line.strip()
    ]


def _serve(
    payloads: list[object] | None = None,
    *,
    stdin=None,
    dispatch=None,
    allow_in_flight: bool = False,
):
    calls: list[dict[str, object]] = []
    active = dispatch if dispatch is not None else _recorder(calls)
    if stdin is None:
        text = "".join(
            json.dumps(payload, ensure_ascii=False) + "\n"
            for payload in (payloads or [])
        )
        stdin = io.StringIO(text)
    stdout = io.StringIO()
    code = bridge_module.serve_frames(
        stdin,
        stdout,
        host=HOST,
        dispatch=active,
        allow_in_flight=allow_in_flight,
    )
    return code, _responses(stdout), calls


class _ChunkedText:
    def __init__(self, chunks: list[str]) -> None:
        self._chunks = list(chunks)
        self._buffer = ""

    def readline(self, size: int = -1) -> str:
        while "\n" not in self._buffer and self._chunks:
            self._buffer += self._chunks.pop(0)
        if "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            return line + "\n"
        if self._buffer:
            line, self._buffer = self._buffer, ""
            return line
        return ""


class _ChunkedBytes:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = list(chunks)
        self._buffer = b""

    def readline(self, size: int = -1) -> bytes:
        while b"\n" not in self._buffer and self._chunks:
            self._buffer += self._chunks.pop(0)
        if b"\n" in self._buffer:
            line, self._buffer = self._buffer.split(b"\n", 1)
            return line + b"\n"
        if self._buffer:
            line, self._buffer = self._buffer, b""
            return line
        return b""


# -- 1. legacy test bridge and mode separation -----------------------------


def _native(name: str, call_id: str | None = None, **fields: object) -> dict:
    payload = {
        "event": name,
        "session_id": fields.pop("session_id", SESSION),
        "run_id": fields.pop("run_id", RUN),
        "turn_id": fields.pop("turn_id", "turn-1"),
        "tool_name": fields.pop("tool_name", "read"),
        "tool_input": fields.pop("tool_input", {"path": "/repo/a.py"}),
        "cwd": "/repo",
    }
    if call_id is not None:
        payload["call_id"] = call_id
    payload.update(fields)
    return payload


def _legacy(payloads: list[dict], *args, **kwargs) -> tuple[int, list[dict]]:
    stdout = io.StringIO()
    stdin = io.StringIO(
        "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in payloads)
    )
    code = bridge_module.serve_ndjson_stream(stdin, stdout, *args, **kwargs)
    return code, _responses(stdout)


def test_legacy_stream_still_serves_native_events() -> None:
    code, responses = _legacy(
        [_native("tools/pre-execute", CALL), _native("tools/post-execute", CALL)]
    )

    assert code == 0
    assert responses[0]["ok"] is True
    assert responses[0]["result"]["decision"] in {"allow", "deny"}
    assert responses[1] == {"ok": True, "result": {}}


def test_legacy_stream_rejects_a_v2_envelope_instead_of_mixing() -> None:
    code, responses = _legacy([_frame()])

    assert code == 0
    assert len(responses) == 1
    assert responses[0]["ok"] is False
    assert responses[0]["error_code"] == "DSH_V2_MIXED"


# -- 2. v2 framing and correlation -----------------------------------------


def test_v2_frame_returns_correlated_result_and_delivery_ids() -> None:
    code, responses, calls = _serve(
        [_frame(seq=3, epoch=7, request_id="req-7", event_id="evt-7")]
    )

    assert code == 0
    assert len(responses) == 1
    response = responses[0]
    assert response["v"] == FRAME_V
    assert response["epoch"] == 7
    assert response["request_id"] == "req-7"
    assert response["ok"] is True
    assert response["result"] == {"decision": "allow"}
    assert response["delivery_ids"] == ["delivery-1"]
    assert len(calls) == 1
    fact = calls[0]
    assert fact["event"] == "tools/pre-execute"
    assert fact["kind"] == "tool"
    assert fact["event_id"] == "evt-7"
    assert fact["epoch"] == 7
    assert fact["run_id"] == RUN
    assert fact["session_id"] == SESSION
    assert fact["actor"] == ACTOR
    assert fact["generation"] == 0
    assert fact["deadline_ms"] == 2000


def test_utf8_multibyte_split_across_three_byte_chunks() -> None:
    payload = _frame(
        event=_event(
            "tool",
            "tools/post-execute",
            session_id=SESSION,
            run_id=RUN,
            call_id=CALL,
            note="中文内容每字三字节",
        )
    )
    raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    chunks = [raw[index : index + 3] for index in range(0, len(raw), 3)]
    calls: list[dict[str, object]] = []
    stdout = io.StringIO()

    code = bridge_module.serve_frames(
        _ChunkedBytes(chunks),
        stdout,
        host=HOST,
        dispatch=_recorder(calls),
    )

    assert code == 0
    responses = _responses(stdout)
    assert len(responses) == 1
    assert responses[0]["ok"] is True
    assert calls[0]["note"] == "中文内容每字三字节"


def test_half_packet_and_sticky_packets_keep_attribution() -> None:
    first = json.dumps(_frame(seq=1, request_id="req-1", event_id="evt-1"))
    second = json.dumps(_frame(seq=2, request_id="req-2", event_id="evt-2"))
    text = first + "\n" + second + "\n"
    split = text.index('"request_id"')

    code, responses, calls = _serve(
        stdin=_ChunkedText([text[:split], text[split:]])
    )

    assert code == 0
    assert [r["request_id"] for r in responses] == ["req-1", "req-2"]
    assert len(calls) == 2


# -- 3. invalid frames, versions and scope ---------------------------------


def test_bad_json_between_two_legal_frames_is_unclaimable_and_isolated() -> None:
    lines = [
        json.dumps(_frame(seq=1, request_id="req-1", event_id="evt-1")),
        "{not json",
        json.dumps(_frame(seq=2, request_id="req-2", event_id="evt-2")),
    ]
    calls: list[dict[str, object]] = []
    stdout = io.StringIO()

    code = bridge_module.serve_frames(
        io.StringIO("\n".join(lines) + "\n"),
        stdout,
        host=HOST,
        dispatch=_recorder(calls),
    )

    assert code == 0
    responses = _responses(stdout)
    assert len(responses) == 3
    assert responses[0]["request_id"] == "req-1"
    assert responses[0]["ok"] is True
    bad = responses[1]
    assert bad["ok"] is False
    assert bad["error_code"] == "DSH_V2_UNCLAIMABLE"
    assert "request_id" not in bad
    assert "{not json" not in json.dumps(bad)
    assert responses[2]["request_id"] == "req-2"
    assert responses[2]["ok"] is True
    assert len(calls) == 2


def test_unknown_version_is_rejected_with_correlatable_fields() -> None:
    code, responses, calls = _serve(
        [_frame(v=3, epoch=4, request_id="req-v3", event_id="evt-v3")]
    )

    assert code == 0
    response = responses[0]
    assert response["v"] == FRAME_V
    assert response["request_id"] == "req-v3"
    assert response["epoch"] == 4
    assert response["ok"] is False
    assert response["error_code"] == "DSH_V2_UNKNOWN_VERSION"
    assert calls == []


def test_frame_without_request_id_is_unclaimable() -> None:
    frame = _frame()
    del frame["request_id"]
    code, responses, calls = _serve([frame])

    assert code == 0
    assert responses[0]["ok"] is False
    assert responses[0]["error_code"] == "DSH_V2_UNCLAIMABLE"
    assert "request_id" not in responses[0]
    assert calls == []


def test_scope_without_run_is_rejected() -> None:
    frame = _frame(scope={"session": SESSION, "actor": ACTOR, "generation": 0})
    code, responses, calls = _serve([frame])

    assert code == 0
    assert responses[0]["error_code"] == "DSH_V2_SCOPE_INVALID"
    assert calls == []


def test_scope_without_actor_is_rejected() -> None:
    frame = _frame(scope={"run": RUN, "session": SESSION, "generation": 0})
    code, responses, calls = _serve([frame])

    assert code == 0
    assert responses[0]["error_code"] == "DSH_ACTOR_REQUIRED"
    assert calls == []


def test_event_session_must_match_the_scope_session() -> None:
    frame = _frame(
        scope=_scope(session="scope-session"),
        event=_event(
            "tool",
            "tools/pre-execute",
            session_id="event-session",
            run_id=RUN,
            call_id=CALL,
        ),
    )
    code, responses, calls = _serve([frame])

    assert code == 0
    assert responses[0]["error_code"] == "DSH_V2_SCOPE_MISMATCH"
    assert calls == []


def test_event_run_must_match_the_scope_run() -> None:
    frame = _frame(
        scope=_scope(run="scope-run"),
        event=_event(
            "tool",
            "tools/pre-execute",
            session_id=SESSION,
            run_id="event-run",
            call_id=CALL,
        ),
    )
    code, responses, calls = _serve([frame])

    assert code == 0
    assert responses[0]["error_code"] == "DSH_V2_SCOPE_MISMATCH"
    assert calls == []


# -- 4. kind/name admission ------------------------------------------------


def test_unknown_kind_is_rejected_before_dispatch() -> None:
    frame = _frame(
        event=_event(
            "teleport", "tools/pre-execute", session_id=SESSION, call_id=CALL
        )
    )
    code, responses, calls = _serve([frame])

    assert code == 0
    assert responses[0]["error_code"] == "DSH_EVENT_KIND_INVALID"
    assert calls == []


def test_tool_frame_requires_a_call_id() -> None:
    frame = _frame(
        event=_event(
            "tool", "tools/pre-execute", session_id=SESSION, run_id=RUN
        )
    )
    code, responses, calls = _serve([frame])

    assert code == 0
    assert responses[0]["error_code"] == "DSH_CALL_ID_REQUIRED"
    assert calls == []


def test_unknown_native_name_is_rejected_before_dispatch() -> None:
    frame = _frame(
        event=_event(
            "tool", "tools/during", session_id=SESSION, call_id=CALL
        )
    )
    code, responses, calls = _serve([frame])

    assert code == 0
    assert responses[0]["error_code"] == "DSH_UNKNOWN_EVENT"
    assert calls == []


def test_lifecycle_frame_maps_to_its_native_event() -> None:
    frame = _frame(
        event=_event(
            "lifecycle",
            "agent/pre-step",
            session_id=SESSION,
            run_id=RUN,
        )
    )
    code, responses, calls = _serve([frame])

    assert code == 0
    assert responses[0]["ok"] is True
    assert calls[0]["event"] == "agent/pre-step"


# -- 5. terminal snapshot and refusal continuation -------------------------


def test_terminal_snapshot_preserves_is_error_and_source() -> None:
    frame = _frame(
        event=_event(
            "terminal",
            "tools/result",
            session_id=SESSION,
            run_id=RUN,
            call_id=CALL,
            isError=True,
            error="boom",
        )
    )
    code, responses, calls = _serve([frame])

    assert code == 0
    assert responses[0]["ok"] is True
    fact = calls[0]
    assert fact["event"] == "tools/result"
    assert fact["isError"] is True
    assert fact["is_error"] is True
    assert fact["tool_output"] == "boom"
    assert fact["source_ref"] == "error"


def test_terminal_empty_snapshot_is_rejected() -> None:
    frame = _frame(
        event=_event(
            "terminal",
            "tools/result",
            session_id=SESSION,
            run_id=RUN,
            call_id=CALL,
            isError=False,
        )
    )
    code, responses, calls = _serve([frame])

    assert code == 0
    assert responses[0]["error_code"] == "DSH_TERMINAL_INVALID"
    assert calls == []


def test_post_then_final_failure_is_observed_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = DshOnlineBridge()
    calls: list[dict[str, object]] = []
    seen: list[str] = []
    original = OnlineGovernor.handle_post_tool_result

    def spy(self, **kwargs):
        seen.append(kwargs["event"].call_id)
        return original(self, **kwargs)

    monkeypatch.setattr(OnlineGovernor, "handle_post_tool_result", spy)

    payloads = [
        _frame(
            seq=1,
            request_id="req-pre",
            event_id="evt-pre",
            event=_event(
                "tool",
                "tools/pre-execute",
                session_id=SESSION,
                run_id=RUN,
                turn_id="turn-1",
                call_id=CALL,
                tool_name="read",
                tool_input={"path": "/repo/a.py"},
            ),
        ),
        _frame(
            seq=2,
            request_id="req-post",
            event_id="evt-post",
            event=_event(
                "tool",
                "tools/post-execute",
                session_id=SESSION,
                run_id=RUN,
                turn_id="turn-1",
                call_id=CALL,
                isError=False,
                content="a\n",
            ),
        ),
        _frame(
            seq=3,
            request_id="req-result",
            event_id="evt-result",
            event=_event(
                "terminal",
                "tools/result",
                session_id=SESSION,
                run_id=RUN,
                turn_id="turn-1",
                call_id=CALL,
                isError=True,
                error="late failure",
            ),
        ),
    ]
    code, responses, _ = _serve(
        payloads, dispatch=_adapter_dispatch(bridge, calls)
    )

    assert code == 0
    assert all(response["ok"] is True for response in responses)
    # The post/result pair is one terminal observation, not two.
    assert seen == [CALL]
    # The late failure is still carried in the terminal fact.
    assert calls[2]["isError"] is True
    assert calls[2]["source_ref"] == "error"


def test_post_after_a_denial_is_still_forwarded() -> None:
    calls: list[dict[str, object]] = []

    def dispatch(fact):
        calls.append(dict(fact))
        if fact.get("event") == "tools/pre-execute":
            body = {"decision": "deny", "reason": "redundant read"}
        else:
            body = {}
        return Receipt(seq=len(calls), body=body, delivery_ids=())

    payloads = [
        _frame(
            event=_event(
                "tool",
                "tools/pre-execute",
                session_id=SESSION,
                run_id=RUN,
                turn_id="turn-1",
                call_id="call-1",
                tool_name="read",
                tool_input={"path": "/repo/a.py"},
                cwd="/repo",
            )
        ),
        _frame(
            seq=2,
            request_id="req-post",
            event_id="evt-post",
            event=_event(
                "tool",
                "tools/post-execute",
                session_id=SESSION,
                run_id=RUN,
                turn_id="turn-1",
                call_id="call-1",
                cwd="/repo",
                tool_input={"path": "/repo/a.py"},
                content="a\n",
            ),
        ),
    ]
    code, responses, _ = _serve(payloads, dispatch=dispatch)

    assert code == 0
    assert responses[0]["result"]["decision"] == "deny"
    # A denied call can still produce a post receipt; it is forwarded, not
    # rejected by the bridge.
    assert responses[1]["ok"] is True
    assert [fact["event"] for fact in calls] == [
        "tools/pre-execute",
        "tools/post-execute",
    ]


# -- 6. ACK frames, epochs and identity isolation --------------------------


def test_ack_frame_requires_its_own_fields_and_is_not_native() -> None:
    frame = _frame(
        event=_event(
            "ack",
            delivery_id="delivery-1",
            stage="written",
            evidence_id="evt-w",
        )
    )
    code, responses, calls = _serve([frame])

    assert code == 0
    assert responses[0]["ok"] is True
    fact = calls[0]
    assert fact["kind"] == "ack"
    assert fact["delivery_id"] == "delivery-1"
    assert fact["stage"] == "written"
    assert fact["evidence_id"] == "evt-w"
    # A private ACK must not be turned into a native adapter subscription.
    assert "event" not in fact


def test_ack_with_an_unknown_stage_is_rejected() -> None:
    frame = _frame(
        event=_event(
            "ack",
            delivery_id="delivery-1",
            stage="invented",
            evidence_id="evt-w",
        )
    )
    code, responses, calls = _serve([frame])

    assert code == 0
    assert responses[0]["error_code"] == "DSH_ACK_INVALID"
    assert calls == []


def test_stale_epoch_ack_is_refused() -> None:
    fresh = _frame(
        epoch=3,
        seq=1,
        request_id="req-fresh",
        event_id="evt-fresh",
    )
    stale_ack = _frame(
        epoch=2,
        seq=2,
        request_id="req-ack",
        event_id="evt-ack",
        event=_event(
            "ack",
            delivery_id="delivery-1",
            stage="written",
            evidence_id="evt-w",
        ),
    )
    code, responses, calls = _serve([fresh, stale_ack])

    assert code == 0
    assert responses[0]["ok"] is True
    assert responses[1]["ok"] is False
    assert responses[1]["error_code"] == "DSH_V2_STALE_EPOCH"
    assert len(calls) == 1


def test_same_event_id_in_another_session_is_not_replayed() -> None:
    event = _event(
        "tool",
        "tools/pre-execute",
        run_id=RUN,
        call_id=CALL,
    )
    first = _frame(
        scope=_scope(session="session-a"),
        event={**event, "session_id": "session-a"},
        seq=1,
        request_id="req-a",
        event_id="evt-shared",
    )
    second = _frame(
        scope=_scope(session="session-b"),
        event={**event, "session_id": "session-b"},
        seq=1,
        request_id="req-b",
        event_id="evt-shared",
    )
    code, responses, calls = _serve([first, second])

    assert code == 0
    assert [r["ok"] for r in responses] == [True, True]
    assert len(calls) == 2
    assert calls[0]["session_id"] == "session-a"
    assert calls[1]["session_id"] == "session-b"


def test_same_event_id_in_another_run_is_not_replayed() -> None:
    event = _event(
        "tool",
        "tools/pre-execute",
        session_id=SESSION,
        call_id=CALL,
    )
    first = _frame(
        scope=_scope(run="run-a"),
        event={**event, "run_id": "run-a"},
        seq=1,
        request_id="req-a",
        event_id="evt-shared",
    )
    second = _frame(
        scope=_scope(run="run-b"),
        event={**event, "run_id": "run-b"},
        seq=2,
        request_id="req-b",
        event_id="evt-shared",
    )
    code, responses, calls = _serve([first, second])

    assert code == 0
    assert [r["ok"] for r in responses] == [True, True]
    assert len(calls) == 2
    assert calls[0]["run_id"] == "run-a"
    assert calls[1]["run_id"] == "run-b"


def test_same_event_id_same_scope_replays_once() -> None:
    first = _frame(seq=1, request_id="req-1", event_id="evt-1")
    replay = _frame(seq=2, request_id="req-2", event_id="evt-1")
    code, responses, calls = _serve([first, replay])

    assert code == 0
    assert responses[0]["result"] == responses[1]["result"]
    assert len(calls) == 1


# -- 7. in-flight control is refused unless a service is configured --------


def _in_flight_event(**fields: object) -> dict:
    base = {
        "session_id": SESSION,
        "run_id": RUN,
        "call_id": CALL,
        "has_live_handle": True,
    }
    base.update(fields)
    return _event("tool", "tools/in-flight", **base)


def test_in_flight_is_refused_without_an_in_flight_service() -> None:
    frame = _frame(event=_in_flight_event())
    code, responses, calls = _serve([frame])

    assert code == 0
    assert responses[0]["ok"] is False
    assert responses[0]["error_code"] == "DSH_IN_FLIGHT_UNAVAILABLE"
    assert calls == []


def test_in_flight_is_forwarded_when_the_service_is_enabled() -> None:
    frame = _frame(event=_in_flight_event())
    code, responses, calls = _serve([frame], allow_in_flight=True)

    assert code == 0
    assert responses[0]["ok"] is True
    assert len(calls) == 1
    assert calls[0]["event"] == "tools/in-flight"


# -- 8. cancellation never fires without a proven live handle --------------


class _ManagedTopology:
    def get_process_facts(self, session_id: str, call_id: str):
        return {"pids": [1]}


class _EmptyTopology:
    def get_process_facts(self, session_id: str, call_id: str):
        return {}


def _cancel_policy() -> OnlinePolicyConfig:
    actions = dict(PROVISIONAL_DEFAULT_ACTIONS)
    actions["A.1"] = InterventionAction.CANCEL_IN_FLIGHT
    return OnlinePolicyConfig(subtype_actions=actions)


def _cancel_bridge(topology) -> DshOnlineBridge:
    return DshOnlineBridge(
        policy=_cancel_policy(), topology_provider=topology
    )


def _establish_prior_read(bridge: DshOnlineBridge) -> None:
    assert bridge.handle_event(
        _native("tools/pre-execute", "call-0")
    ) == {"decision": "allow"}
    assert bridge.handle_event(_native("tools/post-execute", "call-0")) == {}


def test_impersonating_in_flight_never_cancels() -> None:
    bridge = _cancel_bridge(_ManagedTopology())
    _establish_prior_read(bridge)
    assert bridge.handle_event(_native("tools/pre-execute", CALL)) == {
        "decision": "allow"
    }

    output = bridge.handle_event(
        _native("tools/in-flight", "ghost", has_live_handle=True)
    )

    assert output == {"decision": "noop"}
    assert (SESSION, RUN, CALL) in bridge.live_calls


def test_empty_topology_never_cancels() -> None:
    bridge = _cancel_bridge(_EmptyTopology())
    _establish_prior_read(bridge)
    assert bridge.handle_event(_native("tools/pre-execute", CALL)) == {
        "decision": "allow"
    }

    output = bridge.handle_event(
        _native("tools/in-flight", CALL, has_live_handle=True)
    )

    assert output == {"decision": "noop"}
    assert (SESSION, RUN, CALL) in bridge.live_calls


def test_unknown_run_never_cancels() -> None:
    bridge = _cancel_bridge(_ManagedTopology())
    _establish_prior_read(bridge)
    assert bridge.handle_event(_native("tools/pre-execute", CALL)) == {
        "decision": "allow"
    }

    output = bridge.handle_event(
        _native(
            "tools/in-flight",
            CALL,
            run_id="other-run",
            has_live_handle=True,
        )
    )

    assert output == {"decision": "noop"}
    assert (SESSION, RUN, CALL) in bridge.live_calls


def test_same_call_id_in_another_session_never_cancels() -> None:
    bridge = _cancel_bridge(_ManagedTopology())
    _establish_prior_read(bridge)
    assert bridge.handle_event(_native("tools/pre-execute", CALL)) == {
        "decision": "allow"
    }

    output = bridge.handle_event(
        _native(
            "tools/in-flight",
            CALL,
            session_id="other-session",
            has_live_handle=True,
        )
    )

    assert output == {"decision": "noop"}
    assert (SESSION, RUN, CALL) in bridge.live_calls


# -- 9. production entry and C32 owner continuation ------------------------


def _binding(tmp_path: Path) -> tuple[Binding, SessionKey]:
    binding = Binding(
        scope=(HOST, RUN, SESSION, ACTOR, 0),
        version=VERSION,
        arm=AblationArm.FULL,
        revision=POLICY_REVISION,
        ledger=TrajectoryLedger(
            task_id="task-c36", harness="test", model_id="model"
        ),
        audit_path=tmp_path / "audit.jsonl",
        semantic=None,
        capabilities=frozenset(
            {"pre_tool_deny", "in_flight_cancel", "prompt_context"}
        ),
        path_platform="posix",
    )
    key = SessionKey(
        host=HOST,
        run_id=RUN,
        session_id=SESSION,
        actor=ACTOR,
        generation=0,
        arm=binding.arm.value,
        revision=binding.revision,
        version=binding.version,
    )
    return binding, key


class _FakeSession:
    def __init__(self) -> None:
        self.transaction = None

    def attach_transaction(self, transaction) -> None:
        self.transaction = transaction


def _standing_dispatch(calls: list[dict[str, object]]):
    def dispatch(binding, event):
        calls.append(dict(event))
        return Receipt(
            seq=0,
            body={"decision": "allow", "event_id": event.get("event_id")},
            delivery_ids=("delivery-1",),
        )

    return dispatch


def _submit_dispatch(root: Path):
    def dispatch(fact):
        return submit(
            root,
            HOST,
            fact,
            timeout_ms=int(fact.get("deadline_ms") or 2000),
        )

    return dispatch


def _run_stream(root: Path, payload: dict[str, object]):
    stdout = io.StringIO()
    code = bridge_module.serve_frames(
        io.StringIO(json.dumps(payload) + "\n"),
        stdout,
        host=HOST,
        dispatch=_submit_dispatch(root),
    )
    return code, _responses(stdout)


def test_hot_owner_continuation_only_processes_new_facts(
    tmp_path: Path,
) -> None:
    binding, key = _binding(tmp_path)
    first_calls: list[dict[str, object]] = []
    serve_run(
        tmp_path,
        {key: binding},
        _standing_dispatch(first_calls),
        sessions={key: _FakeSession()},
        owner="owner-1",
    )
    try:
        code, responses = _run_stream(tmp_path, _frame(event_id="evt-1"))
        assert code == 0
        assert responses[0]["ok"] is True
    finally:
        stop_run(tmp_path)
    assert len(first_calls) == 1
    first_body = responses[0]["result"]

    replay_calls: list[dict[str, object]] = []
    serve_run(
        tmp_path,
        {key: binding},
        _standing_dispatch(replay_calls),
        sessions={key: _FakeSession()},
        owner="owner-1",
    )
    try:
        code, responses = _run_stream(
            tmp_path,
            _frame(event_id="evt-1", seq=2, request_id="req-2"),
        )
    finally:
        stop_run(tmp_path)

    assert code == 0
    assert responses[0]["ok"] is True
    assert responses[0]["request_id"] == "req-2"
    assert responses[0]["result"] == first_body
    assert replay_calls == []


def test_lost_owner_is_not_treated_as_a_normal_first_request(
    tmp_path: Path,
) -> None:
    binding, key = _binding(tmp_path)
    serve_run(
        tmp_path,
        {key: binding},
        _standing_dispatch([]),
        sessions={key: _FakeSession()},
        owner="owner-1",
    )
    try:
        code, responses = _run_stream(tmp_path, _frame(event_id="evt-1"))
        assert code == 0
        assert responses[0]["ok"] is True
    finally:
        stop_run(tmp_path)

    lost_calls: list[dict[str, object]] = []
    serve_run(
        tmp_path,
        {key: binding},
        _standing_dispatch(lost_calls),
        sessions={key: _FakeSession()},
        owner="owner-2",
    )
    try:
        code, responses = _run_stream(
            tmp_path,
            _frame(event_id="evt-1", seq=2, request_id="req-2"),
        )
    finally:
        stop_run(tmp_path)

    assert code == 0
    assert len(responses) == 1
    assert responses[0]["ok"] is False
    assert responses[0]["error_code"] == "lost_owner"
    assert "result" not in responses[0]
    assert lost_calls == []


def test_main_without_a_run_context_is_a_config_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RQ4_NATIVE_ROOT", raising=False)
    monkeypatch.delenv("RQ4_STATE_DIR", raising=False)

    assert bridge_module.main() == bridge_module.EXIT_CONFIG


def test_main_routes_frames_through_the_native_submit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RQ4_NATIVE_ROOT", str(tmp_path))
    seen: list[dict[str, object]] = []

    def fake_submit(root, host, event, *, timeout_ms):
        seen.append(
            {
                "root": root,
                "host": host,
                "event": dict(event),
                "timeout": timeout_ms,
            }
        )
        return Receipt(
            seq=1,
            body={"decision": "allow"},
            delivery_ids=("delivery-1",),
        )

    def forbidden_bridge(*args, **kwargs):
        raise AssertionError("production main must not own a bridge instance")

    monkeypatch.setattr(bridge_module, "submit", fake_submit)
    monkeypatch.setattr(bridge_module, "DshOnlineBridge", forbidden_bridge)
    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(json.dumps(_frame(request_id="req-main")) + "\n"),
    )
    stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdout", stdout)

    code = bridge_module.main()

    assert code == 0
    responses = _responses(stdout)
    assert responses[0]["ok"] is True
    assert responses[0]["request_id"] == "req-main"
    assert len(seen) == 1
    assert seen[0]["root"] == tmp_path
    assert seen[0]["host"] == HOST
    assert seen[0]["event"]["event"] == "tools/pre-execute"
    assert seen[0]["event"]["event_id"] == "evt-1"
    assert seen[0]["timeout"] == 2000


def test_main_refuses_in_flight_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RQ4_NATIVE_ROOT", str(tmp_path))
    monkeypatch.delenv("RQ4_DSH_IN_FLIGHT", raising=False)
    seen: list[dict[str, object]] = []

    def fake_submit(root, host, event, *, timeout_ms):
        seen.append(dict(event))
        return Receipt(seq=1, body={}, delivery_ids=())

    monkeypatch.setattr(bridge_module, "submit", fake_submit)
    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(json.dumps(_frame(event=_in_flight_event())) + "\n"),
    )
    stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdout", stdout)

    code = bridge_module.main()

    assert code == 0
    assert _responses(stdout)[0]["error_code"] == (
        "DSH_IN_FLIGHT_UNAVAILABLE"
    )
    assert seen == []


# -- 10. failure isolation --------------------------------------------------


def test_dispatch_exception_does_not_leak_its_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(root, host, event, *, timeout_ms):
        raise RuntimeError("traceback secret-123")

    monkeypatch.setattr(bridge_module, "submit", boom)
    code, responses, _ = _serve(
        [_frame()], dispatch=bridge_module._submit_dispatch(Path("."))
    )

    assert code == 0
    response = responses[0]
    assert response["ok"] is False
    assert response["error_code"] == "DSH_V2_DISPATCH_FAILED"
    assert "secret-123" not in json.dumps(response)


def test_timeout_and_invalid_type_get_distinct_codes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def timeout(root, host, event, *, timeout_ms):
        raise InstrumentationFailed("instrumentation_failed")

    monkeypatch.setattr(bridge_module, "submit", timeout)
    _, timeout_responses, _ = _serve(
        [_frame()], dispatch=bridge_module._submit_dispatch(Path("."))
    )
    timeout_code = timeout_responses[0]["error_code"]

    _, invalid_responses, _ = _serve(
        [_frame(event=_event("tool", session_id=SESSION, call_id=CALL))]
    )
    invalid_code = invalid_responses[0]["error_code"]

    assert timeout_code == "instrumentation_failed"
    assert invalid_code == "DSH_EVENT_INVALID"
    assert timeout_code != invalid_code
