"""C35: versioned NDJSON framing and session continuation for OpenCode.

Every case is synthetic and offline: a recording dispatch returns a C31
``Receipt`` and, for the continuation cases, the real C32 in-process runner
is started on an isolated temporary directory.  No model request, network
listener, real host session or raw trajectory is used.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

from src.engine.agent_adapters.native_session import Binding
from src.engine.detection.redundancy.online_policy import AblationArm
from src.engine.detection.redundancy.online_runtime import POLICY_REVISION
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
from src.harness import opencode_v2_bridge as bridge_module
from src.harness.bridge_protocol import serve_frames
from src.harness.native_session import serve_run, stop_run, submit
from src.harness.opencode_v2_bridge import serve_ndjson_stream
from src.harness.receipt_store import Receipt, SessionKey

HOST = "opencode"
RUN = "run-c35"
SESSION = "session-c35"
ACTOR = "actor-c35"
VERSION = "2.1.2"  # locked OpenCode harness version (J7)
FRAME_V = 2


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


def _event(
    name: str = "session/context",
    *,
    session_id: str = SESSION,
    **fields: object,
) -> dict[str, object]:
    payload: dict[str, object] = {"event": name, "session_id": session_id}
    payload.update(fields)
    return payload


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
        "event": _event() if event is None else event,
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
    host: str = HOST,
    chunker=None,
):
    calls: list[dict[str, object]] = []
    active = dispatch if dispatch is not None else _recorder(calls)
    if stdin is None:
        text = "".join(
            json.dumps(payload, ensure_ascii=False) + "\n"
            for payload in (payloads or [])
        )
        stdin = io.StringIO(text) if chunker is None else chunker(text)
    stdout = io.StringIO()
    code = serve_frames(stdin, stdout, host=host, dispatch=active)
    return code, _responses(stdout), calls


class _ChunkedText:
    """A text stream that hands back arbitrary chunks from ``readline``."""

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
    """A byte stream whose chunks can split a multi-byte UTF-8 codepoint."""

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


class _BrokenStdout:
    def __init__(self) -> None:
        self.attempts: list[str] = []

    def write(self, text: str) -> int:
        self.attempts.append(text)
        raise BrokenPipeError("downstream closed")

    def flush(self) -> None:
        return None


class _ShortStdout:
    def __init__(self) -> None:
        self.attempts: list[str] = []

    def write(self, text: str) -> int:
        self.attempts.append(text)
        return max(0, len(text) - 1)

    def flush(self) -> None:
        return None


# -- 1. framing and correlation --------------------------------------------


def test_v2_frame_returns_correlated_result_and_delivery_ids() -> None:
    code, responses, calls = _serve(
        [
            _frame(
                seq=3,
                epoch=7,
                request_id="req-7",
                event_id="evt-7",
                event=_event("permission/evaluate", call_id="call-1"),
            )
        ]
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
    assert fact["event_id"] == "evt-7"
    assert fact["epoch"] == 7
    assert fact["run_id"] == RUN
    assert fact["session_id"] == SESSION
    assert fact["actor"] == ACTOR
    assert fact["generation"] == 0
    assert fact["deadline_ms"] == 2000


def test_utf8_multibyte_split_across_byte_chunks_round_trips() -> None:
    payload = _frame(
        event=_event("session/context", note="中文内容每字三字节")
    )
    raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    # Three bytes at a time splits Chinese codepoints and JSON syntax alike.
    chunks = [raw[index : index + 3] for index in range(0, len(raw), 3)]
    calls: list[dict[str, object]] = []
    stdout = io.StringIO()

    code = serve_frames(
        _ChunkedBytes(chunks), stdout, host=HOST, dispatch=_recorder(calls)
    )

    assert code == 0
    responses = _responses(stdout)
    assert len(responses) == 1
    assert responses[0]["ok"] is True
    assert calls[0]["note"] == "中文内容每字三字节"


def test_half_packet_and_sticky_packets_keep_frame_attribution() -> None:
    first = json.dumps(
        _frame(seq=1, request_id="req-1", event_id="evt-1"),
        ensure_ascii=False,
    )
    second = json.dumps(
        _frame(seq=2, request_id="req-2", event_id="evt-2"),
        ensure_ascii=False,
    )
    text = first + "\n" + second + "\n"
    # Break the first frame in the middle, then deliver both lines in one blob.
    split = text.index('"request_id"')
    chunks = [text[:split], text[split:]]
    code, responses, calls = _serve(stdin=_ChunkedText(chunks))

    assert code == 0
    assert [response["request_id"] for response in responses] == [
        "req-1",
        "req-2",
    ]
    assert len(calls) == 2


# -- 2. bad lines, versions and events -------------------------------------


def test_bad_json_between_two_legal_lines_is_unclaimable_and_isolated() -> None:
    lines = [
        json.dumps(_frame(seq=1, request_id="req-1", event_id="evt-1")),
        "{not json",
        json.dumps(_frame(seq=2, request_id="req-2", event_id="evt-2")),
    ]
    stdout = io.StringIO()
    calls: list[dict[str, object]] = []

    code = serve_frames(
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
    assert bad["v"] == FRAME_V
    assert bad["ok"] is False
    assert bad["error_code"] == "OPENCODE_V2_UNCLAIMABLE"
    assert "request_id" not in bad
    assert "{not json" not in json.dumps(bad)
    assert responses[2]["request_id"] == "req-2"
    assert responses[2]["ok"] is True
    assert len(calls) == 2


def test_unknown_version_is_rejected_with_correlatable_fields() -> None:
    code, responses, calls = _serve(
        [
            _frame(
                v=3,
                seq=1,
                epoch=4,
                request_id="req-v3",
                event_id="evt-v3",
            )
        ]
    )

    assert code == 0
    assert len(responses) == 1
    response = responses[0]
    assert response["v"] == FRAME_V
    assert response["request_id"] == "req-v3"
    assert response["epoch"] == 4
    assert response["ok"] is False
    assert response["error_code"] == "OPENCODE_V2_UNKNOWN_VERSION"
    assert calls == []


@pytest.mark.parametrize(
    "event_name",
    ["session/teleport", "permission/inspect"],
)
def test_unknown_event_is_rejected_before_dispatch(event_name: str) -> None:
    code, responses, calls = _serve(
        [
            _frame(event_id="evt-unknown", event=_event(event_name))
        ]
    )

    assert code == 0
    assert len(responses) == 1
    assert responses[0]["ok"] is False
    assert responses[0]["error_code"] == "OPENCODE_V2_UNKNOWN_EVENT"
    assert calls == []


def test_v1_dotted_event_keeps_the_explicit_rejection() -> None:
    code, responses, calls = _serve(
        [
            _frame(
                event=_event("tool.execute.before", call_id="call-1")
            )
        ]
    )

    assert code == 0
    assert len(responses) == 1
    assert responses[0]["ok"] is False
    assert responses[0]["error_code"] == "OPENCODE_V1_UNSUPPORTED"
    assert calls == []


def test_legacy_stream_rejects_a_v2_envelope_instead_of_mixing_modes() -> None:
    stdout = io.StringIO()

    code = serve_ndjson_stream(
        io.StringIO(json.dumps(_frame()) + "\n"), stdout
    )

    assert code == 0
    responses = _responses(stdout)
    assert len(responses) == 1
    assert responses[0]["ok"] is False
    assert responses[0]["error_code"] == "OPENCODE_V2_MIXED"


def test_invalid_envelope_with_request_id_is_claimable() -> None:
    frame = _frame(request_id="req-bad-deadline", deadline_ms=0)
    code, responses, calls = _serve([frame])

    assert code == 0
    assert len(responses) == 1
    response = responses[0]
    assert response["request_id"] == "req-bad-deadline"
    assert response["ok"] is False
    assert response["error_code"] == "OPENCODE_V2_INVALID"
    assert calls == []


def test_frame_without_request_id_is_unclaimable() -> None:
    frame = _frame()
    del frame["request_id"]
    code, responses, calls = _serve([frame])

    assert code == 0
    assert len(responses) == 1
    assert responses[0]["ok"] is False
    assert responses[0]["error_code"] == "OPENCODE_V2_UNCLAIMABLE"
    assert "request_id" not in responses[0]
    assert calls == []


# -- 3. identity, ids, epochs and IPC sequence -----------------------------


def test_duplicate_event_id_with_the_same_digest_replays_once() -> None:
    payload = _frame(event_id="evt-1", seq=1, request_id="req-1")
    replay = _frame(event_id="evt-1", seq=2, request_id="req-2")
    code, responses, calls = _serve([payload, replay])

    assert code == 0
    assert len(responses) == 2
    assert responses[0]["ok"] is True
    assert responses[1]["ok"] is True
    assert responses[0]["result"] == responses[1]["result"]
    assert responses[0]["request_id"] == "req-1"
    assert responses[1]["request_id"] == "req-2"
    assert len(calls) == 1


def test_duplicate_event_id_with_a_different_digest_is_rejected() -> None:
    first = _frame(
        event_id="evt-1",
        seq=1,
        request_id="req-1",
        event=_event("session/context", note="first"),
    )
    second = _frame(
        event_id="evt-1",
        seq=2,
        request_id="req-2",
        event=_event("session/context", note="second"),
    )
    third = _frame(event_id="evt-3", seq=3, request_id="req-3")
    code, responses, calls = _serve([first, second, third])

    assert code == 0
    assert len(responses) == 3
    assert responses[0]["ok"] is True
    conflict = responses[1]
    assert conflict["ok"] is False
    assert conflict["request_id"] == "req-2"
    assert conflict["error_code"] == "OPENCODE_V2_EVENT_ID_CONFLICT"
    assert responses[2]["ok"] is True
    assert len(calls) == 2


def test_older_transport_epoch_is_rejected_and_new_generation_resets_seq() -> None:
    fresh = _frame(epoch=3, seq=5, request_id="req-5", event_id="evt-5")
    stale = _frame(epoch=2, seq=6, request_id="req-6", event_id="evt-6")
    new_generation = _frame(
        scope=_scope(generation=1),
        epoch=1,
        seq=1,
        request_id="req-gen1",
        event_id="evt-gen1",
    )
    code, responses, calls = _serve([fresh, stale, new_generation])

    assert code == 0
    assert len(responses) == 3
    assert responses[0]["ok"] is True
    assert responses[1]["ok"] is False
    assert responses[1]["error_code"] == "OPENCODE_V2_STALE_EPOCH"
    assert responses[2]["ok"] is True
    assert responses[2]["request_id"] == "req-gen1"
    assert len(calls) == 2


def test_ipc_sequence_is_scoped_to_producer_generation_and_session() -> None:
    producer_a = _frame(
        scope=_scope(producer="producer-a"),
        seq=1,
        request_id="req-a",
        event_id="evt-a",
    )
    producer_b = _frame(
        scope=_scope(producer="producer-b"),
        seq=1,
        request_id="req-b",
        event_id="evt-b",
    )
    duplicate_seq = _frame(
        scope=_scope(producer="producer-a"),
        seq=1,
        request_id="req-other",
        event_id="evt-other",
    )
    code, responses, calls = _serve([producer_a, producer_b, duplicate_seq])

    assert code == 0
    assert len(responses) == 3
    assert responses[0]["ok"] is True
    assert responses[1]["ok"] is True
    assert responses[2]["ok"] is False
    assert responses[2]["error_code"] == "OPENCODE_V2_SEQ_CONFLICT"
    assert len(calls) == 2


def test_scope_session_must_match_the_event_session() -> None:
    frame = _frame(
        scope=_scope(session="scope-session"),
        event=_event(session_id="event-session"),
    )
    code, responses, calls = _serve([frame])

    assert code == 0
    assert len(responses) == 1
    assert responses[0]["ok"] is False
    assert responses[0]["error_code"] == "OPENCODE_V2_SCOPE_MISMATCH"
    assert calls == []


def test_scope_without_a_session_is_rejected() -> None:
    frame = _frame(scope={"run": RUN, "generation": 0})
    code, responses, calls = _serve([frame])

    assert code == 0
    assert len(responses) == 1
    assert responses[0]["ok"] is False
    assert responses[0]["error_code"] == "OPENCODE_V2_SCOPE_INVALID"
    assert calls == []


# -- 4. transport gaps ------------------------------------------------------


def test_broken_pipe_marks_a_gap_and_never_reports_a_delivered_frame() -> None:
    calls: list[dict[str, object]] = []
    stdout = _BrokenStdout()

    code = serve_frames(
        io.StringIO(json.dumps(_frame()) + "\n"),
        stdout,
        host=HOST,
        dispatch=_recorder(calls),
    )

    assert code != 0
    assert stdout.attempts
    assert len(calls) == 1


def test_short_write_marks_a_gap() -> None:
    calls: list[dict[str, object]] = []
    stdout = _ShortStdout()

    code = serve_frames(
        io.StringIO(json.dumps(_frame()) + "\n"),
        stdout,
        host=HOST,
        dispatch=_recorder(calls),
    )

    assert code != 0
    assert stdout.attempts
    assert len(calls) == 1


def test_eof_half_frame_is_a_gap_and_is_not_dispatched() -> None:
    calls: list[dict[str, object]] = []
    stdout = io.StringIO()

    code = serve_frames(
        io.StringIO(json.dumps(_frame())[:-1]),
        stdout,
        host=HOST,
        dispatch=_recorder(calls),
    )

    assert code != 0
    assert _responses(stdout) == []
    assert calls == []


def test_blank_lines_are_ignored() -> None:
    text = "\n\n" + json.dumps(_frame()) + "\n\n"
    code, responses, calls = _serve(stdin=io.StringIO(text))

    assert code == 0
    assert len(responses) == 1
    assert len(calls) == 1


# -- 5. production entry and C32 owner continuation ------------------------


def _binding(tmp_path: Path) -> tuple[Binding, SessionKey]:
    binding = Binding(
        scope=(HOST, RUN, SESSION, ACTOR, 0),
        version=VERSION,
        arm=AblationArm.FULL,
        revision=POLICY_REVISION,
        ledger=TrajectoryLedger(
            task_id="task-c35", harness="test", model_id="model"
        ),
        audit_path=tmp_path / "audit.jsonl",
        semantic=None,
        capabilities=frozenset({"pre_tool_deny", "prompt_context"}),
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
    code = serve_frames(
        io.StringIO(json.dumps(payload) + "\n"),
        stdout,
        host=HOST,
        dispatch=_submit_dispatch(root),
    )
    return code, _responses(stdout)


def test_hot_owner_continuation_only_processes_new_facts(tmp_path: Path) -> None:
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

    # The same hot owner restarts inside the same runner cell: the stored
    # receipt is replayed and the dispatcher is not invoked for old facts.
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
    monkeypatch.setattr(bridge_module, "OpenCodeOnlineBridge", forbidden_bridge)
    stdin = io.StringIO(json.dumps(_frame(request_id="req-main")) + "\n")
    stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(sys, "stdout", stdout)

    code = bridge_module.main()

    assert code == 0
    responses = _responses(stdout)
    assert responses[0]["ok"] is True
    assert responses[0]["request_id"] == "req-main"
    assert len(seen) == 1
    assert seen[0]["root"] == tmp_path
    assert seen[0]["host"] == HOST
    assert seen[0]["event"]["event_id"] == "evt-1"
    assert seen[0]["timeout"] == 2000
