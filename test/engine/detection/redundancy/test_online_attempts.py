"""C9: every real transport attempt is recorded at the transport boundary."""

from __future__ import annotations

import threading
import time

import httpx
import pytest

from src.engine.agent_adapters.native_session import Binding, bind_sink
from src.engine.detection.redundancy import ineff_semantic_verifier as sv
from src.engine.detection.redundancy import online_runtime as ort
from src.engine.detection.redundancy.online_policy import AblationArm
from src.engine.mining.causal import analysis_provider as ap
from src.engine.modeling.metrics.rq4_accounting import (
    TrajectoryLedger,
    UsageRole,
    make_attempt_id,
)


class _FakeResponse:
    def __init__(self, data: dict, status_code: int = 200):
        self._data = data
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                "boom",
                request=httpx.Request("POST", "https://example.invalid"),
                response=self,
            )

    def json(self) -> dict:
        return self._data


class _FakeHttpClient:
    """Scripted client: each post consumes the next step."""

    def __init__(self, steps: list[object]):
        self.steps = list(steps)
        self.calls: list[dict] = []

    def post(self, url: str, *, headers: dict, json: dict, timeout: float):
        self.calls.append(
            {"url": url, "headers": headers, "json": json, "timeout": timeout}
        )
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def _make_provider(
    steps: list[object], *, api_base: str = "https://example.invalid"
) -> tuple[ap.DeepSeekProvider, _FakeHttpClient]:
    provider = object.__new__(ap.DeepSeekProvider)
    provider._api_key = "fixture-key"
    provider._api_base = api_base
    provider._model = "fixture-model"
    provider._timeout_ms = 30000
    provider._thinking = None
    provider._judge_thinking = None
    provider._repeat_thinking = None
    provider._output_tokens = None
    provider._closed = False
    provider._client_lock = threading.Lock()
    client = _FakeHttpClient(steps)
    provider._client = client
    return provider, client


class _Sink:
    def __init__(self, *, fail_on_revision: int | None = None):
        self.rows: list[dict] = []
        self._counter = 0
        self._fail_on_revision = fail_on_revision

    def emit(self, row: dict) -> None:
        if self._fail_on_revision is not None and row["revision"] == self._fail_on_revision:
            raise RuntimeError("ledger write failed")
        self.rows.append(dict(row))

    def next_id(self) -> str:
        self._counter += 1
        return "a%d" % self._counter

    def deadline_in(self, seconds: float):
        return lambda: __import__("time").monotonic() + seconds

    def attempt_ids(self) -> list[str]:
        return [row["attempt_id"] for row in self.rows if row["revision"] == 0]

    def finals(self) -> list[dict]:
        return [row for row in self.rows if row["revision"] == 1]


def _ok_body(content: str = "hello", usage: dict | None = None) -> dict:
    body = {"choices": [{"message": {"content": content}}]}
    if usage is not None:
        body["usage"] = usage
    return body


def test_provider_records_three_attempts_and_six_revisions(monkeypatch):
    monkeypatch.setenv("ANALYSIS_TRANSIENT_RETRIES", "2")
    monkeypatch.setattr(ap.time, "sleep", lambda _seconds: None)
    provider, client = _make_provider(
        [
            httpx.ConnectError("first"),
            httpx.ConnectError("second"),
            _FakeResponse(
                _ok_body(
                    "done",
                    {
                        "prompt_tokens": 11,
                        "completion_tokens": 7,
                        "total_tokens": 18,
                        "unexpected": 99,
                    },
                )
            ),
        ]
    )
    sink = _Sink()
    provider.bind_attempt_sink(
        emit=sink.emit, next_id=sink.next_id, deadline=sink.deadline_in(30.0)
    )

    result = provider._post([{"role": "user", "content": "hi"}], max_tokens=5)

    assert result.content == "done"
    assert sink.attempt_ids() == ["a1", "a2", "a3"]
    assert len(sink.rows) == 6
    finals = sink.finals()
    assert [row["status"] for row in finals] == ["error", "error", "ok"]
    assert finals[-1]["usage"] == {
        "prompt_tokens": 11,
        "completion_tokens": 7,
        "total_tokens": 18,
    }
    assert "unexpected" not in finals[-1]["usage"]
    for row in sink.rows:
        assert set(row) == {
            "attempt_id",
            "role",
            "model_id",
            "revision",
            "status",
            "latency_ms",
            "usage",
        }
        assert row["model_id"] == "fixture-model"
        assert "hi" not in repr(row)


def test_provider_missing_usage_stays_unknown(monkeypatch):
    monkeypatch.setenv("ANALYSIS_TRANSIENT_RETRIES", "0")
    provider, _client = _make_provider([_FakeResponse(_ok_body("done"))])
    sink = _Sink()
    provider.bind_attempt_sink(
        emit=sink.emit, next_id=sink.next_id, deadline=sink.deadline_in(30.0)
    )

    result = provider._post_once([{"role": "user", "content": "hi"}])

    assert result.content == "done"
    final = sink.finals()[0]
    assert final["usage"] == {}
    assert "prompt_tokens" not in final["usage"]


def test_provider_timeout_is_recorded_as_timeout(monkeypatch):
    monkeypatch.setenv("ANALYSIS_TRANSIENT_RETRIES", "0")
    provider, _client = _make_provider([httpx.ReadTimeout("slow")])
    sink = _Sink()
    provider.bind_attempt_sink(
        emit=sink.emit, next_id=sink.next_id, deadline=sink.deadline_in(30.0)
    )

    result = provider._post_once([{"role": "user", "content": "hi"}])

    assert result.error_kind == "timeout"
    assert sink.finals()[0]["status"] == "timeout"
    assert isinstance(sink.finals()[0]["latency_ms"], float)


def test_provider_empty_budget_never_leaves(monkeypatch):
    monkeypatch.setenv("ANALYSIS_TRANSIENT_RETRIES", "0")
    provider, client = _make_provider([_FakeResponse(_ok_body("done"))])
    sink = _Sink()
    provider.bind_attempt_sink(
        emit=sink.emit, next_id=sink.next_id, deadline=sink.deadline_in(-1.0)
    )

    result = provider._post_once([{"role": "user", "content": "hi"}])

    assert result.error_kind == "timeout"
    assert client.calls == []
    assert sink.rows == []


def test_provider_timeout_is_clamped_to_remaining_budget(monkeypatch):
    monkeypatch.setenv("ANALYSIS_TRANSIENT_RETRIES", "0")
    provider, client = _make_provider([_FakeResponse(_ok_body("done"))])
    sink = _Sink()
    provider.bind_attempt_sink(
        emit=sink.emit, next_id=sink.next_id, deadline=sink.deadline_in(0.05)
    )

    provider._post_once([{"role": "user", "content": "hi"}])

    assert len(client.calls) == 1
    assert 0.0 < client.calls[0]["timeout"] <= 0.05


def test_provider_initial_emit_failure_aborts_before_transport(monkeypatch):
    monkeypatch.setenv("ANALYSIS_TRANSIENT_RETRIES", "2")
    provider, client = _make_provider([_FakeResponse(_ok_body("done"))])
    sink = _Sink(fail_on_revision=0)
    provider.bind_attempt_sink(
        emit=sink.emit, next_id=sink.next_id, deadline=sink.deadline_in(30.0)
    )

    with pytest.raises(RuntimeError, match="ledger write failed"):
        provider._post([{"role": "user", "content": "hi"}])

    assert client.calls == []


def test_provider_final_emit_failure_keeps_result(monkeypatch):
    monkeypatch.setenv("ANALYSIS_TRANSIENT_RETRIES", "0")
    provider, _client = _make_provider([_FakeResponse(_ok_body("done"))])
    sink = _Sink(fail_on_revision=1)
    provider.bind_attempt_sink(
        emit=sink.emit, next_id=sink.next_id, deadline=sink.deadline_in(30.0)
    )

    result = provider._post_once([{"role": "user", "content": "hi"}])

    assert result.content == "done"
    assert provider.attempt_ledger_incomplete is True
    assert len(sink.rows) == 1


def test_provider_unbound_path_is_unchanged():
    provider, client = _make_provider([_FakeResponse(_ok_body("done"))])

    result = provider._post_once([{"role": "user", "content": "hi"}])

    assert result.content == "done"
    assert len(client.calls) == 1
    assert not hasattr(provider, "_attempt_binding")


def _make_client(steps: list[object], **kwargs) -> tuple[sv.DeepSeekClient, list[dict]]:
    calls: list[dict] = []

    def transport(url, payload, headers, timeout):
        calls.append(
            {"url": url, "payload": payload, "headers": headers, "timeout": timeout}
        )
        step = steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    client = sv.DeepSeekClient(api_key="fixture-key", transport=transport, **kwargs)
    return client, calls


def _verdict_body(verdict: str = "YES", usage: dict | None = None) -> dict:
    content = '{"verdict":"%s","reason":"ok"}' % verdict
    body = {"choices": [{"message": {"content": content}}]}
    if usage is not None:
        body["usage"] = usage
    return body


def test_verifier_records_three_attempts_and_six_revisions(monkeypatch):
    monkeypatch.setattr(sv.time, "sleep", lambda _seconds: None)
    client, calls = _make_client(
        [
            TimeoutError("first"),
            TimeoutError("second"),
            _verdict_body("YES", {"prompt_tokens": 4, "total_tokens": 9}),
        ],
        max_retries=3,
        backoff_seconds=1.0,
    )
    sink = _Sink()
    client.bind_attempt_sink(
        emit=sink.emit, next_id=sink.next_id, deadline=sink.deadline_in(30.0)
    )

    assert client.verify_json("prompt")["verdict"] == "YES"

    assert len(calls) == 3
    assert sink.attempt_ids() == ["a1", "a2", "a3"]
    assert len(sink.rows) == 6
    finals = sink.finals()
    assert [row["status"] for row in finals] == ["timeout", "timeout", "ok"]
    assert finals[-1]["usage"] == {"prompt_tokens": 4, "total_tokens": 9}
    assert finals[0]["usage"] == {}
    assert all(isinstance(row["latency_ms"], float) for row in finals)


def test_verifier_format_retry_keeps_bad_content_usage(monkeypatch):
    monkeypatch.setattr(sv.time, "sleep", lambda _seconds: None)
    client, calls = _make_client(
        [
            {
                "choices": [{"message": {"content": "not strict json"}}],
                "usage": {"prompt_tokens": 7, "total_tokens": 7},
            },
            _verdict_body("NO", {"prompt_tokens": 2, "completion_tokens": 1}),
        ],
        max_retries=3,
        backoff_seconds=0,
    )
    sink = _Sink()
    client.bind_attempt_sink(
        emit=sink.emit, next_id=sink.next_id, deadline=sink.deadline_in(30.0)
    )

    assert client.verify_json("prompt")["verdict"] == "NO"

    assert len(calls) == 2
    assert sink.attempt_ids() == ["a1", "a2"]
    finals = sink.finals()
    assert [row["status"] for row in finals] == ["error", "ok"]
    assert finals[0]["usage"] == {"prompt_tokens": 7, "total_tokens": 7}
    assert finals[1]["usage"] == {"prompt_tokens": 2, "completion_tokens": 1}


def test_verifier_empty_budget_raises_before_transport():
    client, calls = _make_client(
        [_verdict_body()], max_retries=3, backoff_seconds=0
    )
    sink = _Sink()
    client.bind_attempt_sink(
        emit=sink.emit, next_id=sink.next_id, deadline=sink.deadline_in(-1.0)
    )

    with pytest.raises(TimeoutError):
        client.verify_json("prompt")

    assert calls == []
    assert sink.rows == []


def test_verifier_backoff_does_not_sleep_past_deadline(monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(sv.time, "sleep", slept.append)
    client, calls = _make_client(
        [TimeoutError("slow")], max_retries=3, backoff_seconds=1.0
    )
    sink = _Sink()
    client.bind_attempt_sink(
        emit=sink.emit, next_id=sink.next_id, deadline=sink.deadline_in(0.1)
    )

    with pytest.raises(RuntimeError, match="verification failed"):
        client.verify_json("prompt")

    assert len(calls) == 1
    assert slept == []
    assert sink.attempt_ids() == ["a1"]
    assert len(sink.rows) == 2


def test_verifier_initial_emit_failure_aborts_before_transport():
    client, calls = _make_client(
        [_verdict_body()], max_retries=3, backoff_seconds=0
    )
    sink = _Sink(fail_on_revision=0)
    client.bind_attempt_sink(
        emit=sink.emit, next_id=sink.next_id, deadline=sink.deadline_in(30.0)
    )

    with pytest.raises(RuntimeError, match="ledger write failed"):
        client.verify_json("prompt")

    assert calls == []


def test_verifier_final_emit_failure_keeps_result():
    client, _calls = _make_client(
        [_verdict_body("YES")], max_retries=3, backoff_seconds=0
    )
    sink = _Sink(fail_on_revision=1)
    client.bind_attempt_sink(
        emit=sink.emit, next_id=sink.next_id, deadline=sink.deadline_in(30.0)
    )

    assert client.verify_json("prompt")["verdict"] == "YES"

    assert client.attempt_ledger_incomplete is True
    assert len(sink.rows) == 1


def test_verifier_unbound_path_is_unchanged():
    client, calls = _make_client(
        [_verdict_body("NO")], max_retries=1, backoff_seconds=0
    )

    assert client.verify_json("prompt")["verdict"] == "NO"
    assert len(calls) == 1


def test_cached_candidates_never_create_attempt_rows(tmp_path):
    client, calls = _make_client(
        [_verdict_body()], max_retries=3, backoff_seconds=0
    )
    sink = _Sink()
    client.bind_attempt_sink(
        emit=sink.emit, next_id=sink.next_id, deadline=sink.deadline_in(30.0)
    )
    cache = sv.JsonlVerdictCache(tmp_path / "cache.jsonl")
    candidate = sv.Candidate(
        uid="u1",
        type="F.5",
        trace_id="t",
        segment="0",
        harness="h",
        y="1",
        old_pred=True,
        source="current",
        score_unit="s1",
        extract_unit="e1",
    )
    cache.put("u1", "F.5", "v1", {"verdict": "YES", "reason": "cached"})

    rows = sv.verify_candidates(
        [candidate],
        cache,
        "v1",
        lambda _candidate: client.verify_json("must not be called"),
    )

    assert rows[0]["from_cache"] is True
    assert calls == []
    assert sink.rows == []


def test_provider_bad_content_keeps_reported_usage(monkeypatch):
    monkeypatch.setenv("ANALYSIS_TRANSIENT_RETRIES", "0")
    provider, _client = _make_provider(
        [_FakeResponse(_ok_body("", {"prompt_tokens": 3, "total_tokens": 3}))]
    )
    sink = _Sink()
    provider.bind_attempt_sink(
        emit=sink.emit, next_id=sink.next_id, deadline=sink.deadline_in(30.0)
    )

    result = provider._post_once([{"role": "user", "content": "hi"}])

    assert result.error_kind == "empty_response"
    final = sink.finals()[0]
    assert final["status"] == "error"
    assert final["usage"] == {"prompt_tokens": 3, "total_tokens": 3}


def test_provider_transient_retry_stops_before_sleeping_past_deadline(monkeypatch):
    monkeypatch.setenv("ANALYSIS_TRANSIENT_RETRIES", "2")
    slept: list[float] = []
    monkeypatch.setattr(ap.time, "sleep", slept.append)
    provider, client = _make_provider([httpx.ConnectError("first")])
    sink = _Sink()
    provider.bind_attempt_sink(
        emit=sink.emit, next_id=sink.next_id, deadline=sink.deadline_in(1.0)
    )

    result = provider._post([{"role": "user", "content": "hi"}])

    assert result.error_kind == "connection_error"
    assert len(client.calls) == 1
    assert slept == []
    assert sink.attempt_ids() == ["a1"]
    assert len(sink.rows) == 2


# ---------------------------------------------------------------------------
# T7-03: the fixed official DeepSeek Chat Completions client proves that the
# provider has no separately priced cache-write column.  Only the explicit
# protocol marker carried on the trusted attempt record may fold the missing
# write column to a structural zero; nothing else may.
# ---------------------------------------------------------------------------


def _trusted_ledger(tmp_path) -> tuple[Binding, TrajectoryLedger]:
    ledger = TrajectoryLedger(
        task_id="task", harness="claude", model_id="deepseek-flash"
    )
    binding = Binding(
        scope=("claude", "run-1", "sess", "actor", 0),
        version="2.1.335.0",
        arm=AblationArm.VANILLA,
        revision=ort.POLICY_REVISION,
        ledger=ledger,
        audit_path=tmp_path / "audit.jsonl",
        semantic=None,
        capabilities=frozenset(),
        path_platform=None,
    )
    return binding, ledger


def _sink_with_rows(binding: Binding) -> tuple[ort._AttemptSink, list[dict]]:
    rows: list[dict] = []
    ledger_sink = bind_sink(binding)

    def emit(row: dict) -> None:
        rows.append(dict(row))
        ledger_sink(row)

    return ort._AttemptSink(
        run_id="run-1", actor_id="actor", emit=emit
    ), rows


def _bind_client_to_sink(client: sv.DeepSeekClient, sink: ort._AttemptSink) -> None:
    client.bind_attempt_sink(
        emit=sink,
        next_id=sink.next_id,
        deadline=lambda: time.monotonic() + 30.0,
    )


def test_fixed_deepseek_client_meters_hit_plus_miss_and_marks_write_not_applicable(
    tmp_path,
):
    client, calls = _make_client(
        [
            _verdict_body(
                "YES",
                {
                    "prompt_tokens": 100,
                    "completion_tokens": 5,
                    "total_tokens": 105,
                    "prompt_cache_hit_tokens": 40,
                    "prompt_cache_miss_tokens": 60,
                },
            )
        ],
        max_retries=1,
        backoff_seconds=0,
    )
    binding, ledger = _trusted_ledger(tmp_path)
    sink, rows = _sink_with_rows(binding)
    sink.begin_request("req-f6")
    _bind_client_to_sink(client, sink)

    assert client.verify_json("prompt")["verdict"] == "YES"

    # Both revisions arrive with the original counter, identity and role.
    assert len(calls) == 1
    assert [row["revision"] for row in rows] == [0, 1]
    assert all(
        row["attempt_id"] == ["run-1", "actor", "req-f6", 1] for row in rows
    )
    assert all(row["role"] == ort.ROLE_F6 for row in rows)
    assert all(row["model_id"] == "deepseek-flash" for row in rows)
    final = rows[-1]
    assert final["raw_usage"] == {
        "prompt_tokens": 100,
        "completion_tokens": 5,
        "total_tokens": 105,
        "prompt_cache_hit_tokens": 40,
        "prompt_cache_miss_tokens": 60,
    }
    # The exact trusted protocol marker is what proves the write column does
    # not apply; it is not inferred from the answer, model id or role.
    assert final["usage"]["write_applicable"] is False
    assert final["usage"]["input_tokens"] == 100
    assert final["usage"]["output_tokens"] == 5
    assert final["usage"]["cache_read_tokens"] == 40
    assert final["usage"]["cache_write_tokens"] is None

    record = ledger.raw_usages[0]
    assert record.attempt_id == make_attempt_id("run-1", "actor", "req-f6", 1)
    assert record.role is UsageRole.TOOL_F6
    assert record.write_applicable is False
    assert record.read_applicable is True
    assert record.input_tokens == 100
    assert record.output_tokens == 5
    assert record.cache_read_tokens == 40
    assert record.cache_write_tokens is None

    usage = ledger.summarize().total_overhead_usage
    assert usage.usage_known is True
    assert usage.write_known is False
    assert usage.non_cached_input_tokens == 60
    assert usage.cache_read_tokens == 40
    assert usage.cache_write_tokens == 0
    assert usage.output_tokens == 5
    assert usage.total_tokens == 105


def test_trusted_protocol_does_not_invent_a_total_when_cache_fields_are_missing(
    tmp_path,
):
    client, _calls = _make_client(
        [
            _verdict_body(
                "YES",
                {
                    "prompt_tokens": 100,
                    "completion_tokens": 5,
                    "total_tokens": 105,
                },
            )
        ],
        max_retries=1,
        backoff_seconds=0,
    )
    binding, ledger = _trusted_ledger(tmp_path)
    sink, _rows = _sink_with_rows(binding)
    sink.begin_request("req-f6")
    _bind_client_to_sink(client, sink)

    assert client.verify_json("prompt")["verdict"] == "YES"

    record = ledger.raw_usages[0]
    assert record.write_applicable is False
    assert record.cache_read_tokens is None
    usage = ledger.summarize().total_overhead_usage
    assert usage.usage_known is False
    assert usage.total_tokens == 0
    assert usage.cache_write_tokens == 0


def test_trusted_protocol_does_not_invent_a_total_when_hit_plus_miss_disagrees(
    tmp_path,
):
    client, _calls = _make_client(
        [
            _verdict_body(
                "YES",
                {
                    "prompt_tokens": 100,
                    "completion_tokens": 5,
                    "prompt_cache_hit_tokens": 40,
                    "prompt_cache_miss_tokens": 50,
                },
            )
        ],
        max_retries=1,
        backoff_seconds=0,
    )
    binding, ledger = _trusted_ledger(tmp_path)
    sink, _rows = _sink_with_rows(binding)
    sink.begin_request("req-f6")
    _bind_client_to_sink(client, sink)

    assert client.verify_json("prompt")["verdict"] == "YES"

    record = ledger.raw_usages[0]
    assert record.write_applicable is False
    assert record.cache_read_tokens is None
    usage = ledger.summarize().total_overhead_usage
    assert usage.usage_known is False
    assert usage.total_tokens == 0


def test_trusted_protocol_failure_without_usage_stays_unknown(tmp_path):
    client, _calls = _make_client(
        [TimeoutError("slow")], max_retries=1, backoff_seconds=0
    )
    binding, ledger = _trusted_ledger(tmp_path)
    sink, _rows = _sink_with_rows(binding)
    sink.begin_request("req-f6")
    _bind_client_to_sink(client, sink)

    with pytest.raises(RuntimeError, match="verification failed"):
        client.verify_json("prompt")

    usage = ledger.summarize().total_overhead_usage
    assert usage.usage_known is False
    assert usage.total_tokens == 0
    assert ledger.raw_usages[0].status == "timeout"


def test_generic_source_without_the_trusted_marker_keeps_write_unknown(
    tmp_path,
):
    # Same public model id and role as the trusted path, but no protocol
    # marker: an OpenAI-compatible route must not borrow the DeepSeek proof.
    binding, ledger = _trusted_ledger(tmp_path)
    sink, rows = _sink_with_rows(binding)
    sink.begin_request("req-generic")
    sink(
        {
            "attempt_id": "run-1:actor:req-generic:1",
            "role": "verifier",
            "model_id": "deepseek-flash",
            "revision": 1,
            "status": "ok",
            "latency_ms": 1.0,
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 5,
                "prompt_cache_hit_tokens": 40,
                "prompt_cache_miss_tokens": 60,
            },
        }
    )

    assert "write_applicable" not in rows[0]["usage"]
    record = ledger.raw_usages[0]
    assert record.write_applicable is True
    usage = ledger.summarize().total_overhead_usage
    assert usage.usage_known is False
    assert usage.total_tokens == 0


# ---------------------------------------------------------------------------
# T7-04: an attempt keeps the logical request identity that allocated it.  A
# late completion can never be re-attributed to a newer request, and concurrent
# requests keep independent identities and per-request retry counters.
# ---------------------------------------------------------------------------


def _attempt_row(attempt_id: str, revision: int) -> dict:
    return {
        "attempt_id": attempt_id,
        "role": "verifier",
        "model_id": "deepseek-flash",
        "revision": revision,
        "status": "ok" if revision else "unknown",
        "latency_ms": 1.0 if revision else None,
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }


def test_late_completion_keeps_the_request_that_allocated_it(tmp_path):
    binding, _ledger_under_test = _trusted_ledger(tmp_path)
    sink, rows = _sink_with_rows(binding)

    sink.begin_request("intent:old")
    old_begin = sink.next_id()
    sink(_attempt_row(old_begin, 0))

    sink.begin_request("intent:new")
    new_begin = sink.next_id()
    sink(_attempt_row(new_begin, 0))

    # The old request only settles after the new one has already begun.
    sink(_attempt_row(old_begin, 1))

    revisions_by_identity: dict[tuple, list[int]] = {}
    for row in rows:
        identity = tuple(row["attempt_id"])
        revisions_by_identity.setdefault(identity, []).append(row["revision"])

    assert revisions_by_identity[("run-1", "actor", "intent:old", 1)] == [0, 1]
    assert revisions_by_identity[("run-1", "actor", "intent:new", 1)] == [0]


def test_concurrent_requests_keep_independent_identity_and_retry_count():
    rows: list[dict] = []
    sink = ort._AttemptSink(
        run_id="run-1", actor_id="actor", emit=lambda row: rows.append(dict(row))
    )
    both_begun = threading.Barrier(2)
    both_allocated = threading.Barrier(2)
    results: dict[str, list[str]] = {}
    failures: list[BaseException] = []

    def worker(request_id: str) -> None:
        try:
            sink.begin_request(request_id)
            both_begun.wait(timeout=5)
            # Both threads have their own request open; allocate two physical
            # attempts each before either one emits.
            results[request_id] = [sink.next_id(), sink.next_id()]
            both_allocated.wait(timeout=5)
            for attempt_id in results[request_id]:
                sink(_attempt_row(attempt_id, 0))
                sink(_attempt_row(attempt_id, 1))
        except BaseException as exc:  # surfaced below, never swallowed
            failures.append(exc)

    threads = [
        threading.Thread(target=worker, args=(request_id,))
        for request_id in ("intent:A", "intent:B")
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert failures == []
    assert [thread.is_alive() for thread in threads] == [False, False]
    assert results["intent:A"] == [
        "run-1:actor:intent:A:1",
        "run-1:actor:intent:A:2",
    ]
    assert results["intent:B"] == [
        "run-1:actor:intent:B:1",
        "run-1:actor:intent:B:2",
    ]

    by_request: dict[str, list[tuple]] = {}
    for row in rows:
        run, actor, request_id, attempt_no = row["attempt_id"]
        assert (run, actor) == ("run-1", "actor")
        by_request.setdefault(request_id, []).append(
            (attempt_no, row["revision"])
        )
    assert by_request["intent:A"] == [(1, 0), (1, 1), (2, 0), (2, 1)]
    assert by_request["intent:B"] == [(1, 0), (1, 1), (2, 0), (2, 1)]


def test_request_identity_may_contain_colons():
    rows: list[dict] = []
    sink = ort._AttemptSink(
        run_id="run-1", actor_id="actor", emit=lambda row: rows.append(dict(row))
    )
    sink.begin_request("intent:tool:retry")

    attempt_id = sink.next_id()
    assert attempt_id == "run-1:actor:intent:tool:retry:1"

    sink(_attempt_row(attempt_id, 0))
    sink(_attempt_row(attempt_id, 1))

    # The request id keeps its embedded colons; only the trailing segment is
    # the physical attempt counter.
    assert [row["attempt_id"] for row in rows] == [
        ["run-1", "actor", "intent:tool:retry", 1],
        ["run-1", "actor", "intent:tool:retry", 1],
    ]


@pytest.mark.parametrize(
    "attempt_id",
    [
        None,
        "",
        "not-an-attempt-id",
        "run-1:actor:req:0",
        "run-1:actor:req:one",
        "run-1:actor::1",
        "other-run:actor:req:1",
        "run-1:actor:req",
    ],
)
def test_malformed_identity_fails_closed_without_forging_a_record(attempt_id):
    rows: list[dict] = []
    sink = ort._AttemptSink(
        run_id="run-1", actor_id="actor", emit=lambda row: rows.append(dict(row))
    )
    sink.begin_request("req")

    with pytest.raises(ValueError, match="attempt_id_invalid"):
        sink(_attempt_row(attempt_id, 1))

    assert rows == []


# ---------------------------------------------------------------------------
# T7-05: the configurable analysis provider reuses the fixed official DeepSeek
# Chat Completions usage protocol only when its resolved request URL is the
# exact official endpoint.  The marker is never inferred from the model id or
# the response body, and any other proxy/custom endpoint keeps the write
# column unknown.
# ---------------------------------------------------------------------------

_OFFICIAL_DEEPSEEK_USAGE = {
    "prompt_tokens": 100,
    "completion_tokens": 5,
    "total_tokens": 105,
    "prompt_cache_hit_tokens": 40,
    "prompt_cache_miss_tokens": 60,
}


def _run_official_provider_attempt(tmp_path, api_base: str):
    provider, _client = _make_provider(
        [_FakeResponse(_ok_body("done", dict(_OFFICIAL_DEEPSEEK_USAGE)))],
        api_base=api_base,
    )
    binding, ledger = _trusted_ledger(tmp_path)
    sink, rows = _sink_with_rows(binding)
    sink.begin_request("intent:req")
    provider.bind_attempt_sink(
        emit=sink,
        next_id=sink.next_id,
        deadline=lambda: time.monotonic() + 30.0,
    )

    result = provider._post_once([{"role": "user", "content": "hi"}])

    assert result.content == "done"
    return ledger, rows


@pytest.mark.parametrize(
    "api_base",
    [
        "https://api.deepseek.com",
        "https://api.deepseek.com/",
        "https://api.deepseek.com/v1",
        "https://api.deepseek.com/v1/",
        "https://api.deepseek.com/v1/chat/completions",
        "https://api.deepseek.com/chat/completions",
    ],
)
def test_official_deepseek_route_reuses_trusted_protocol(tmp_path, api_base):
    ledger, rows = _run_official_provider_attempt(tmp_path, api_base)

    final = rows[-1]
    assert final["role"] == ort.ROLE_INTENT
    assert final["raw_usage"] == _OFFICIAL_DEEPSEEK_USAGE
    assert final["usage"]["write_applicable"] is False
    assert final["usage"]["input_tokens"] == 100
    assert final["usage"]["output_tokens"] == 5
    assert final["usage"]["cache_read_tokens"] == 40
    assert final["usage"]["cache_write_tokens"] is None

    record = ledger.raw_usages[0]
    assert record.role is UsageRole.TOOL_INTENT
    assert record.write_applicable is False
    assert record.read_applicable is True

    usage = ledger.summarize().total_overhead_usage
    assert usage.usage_known is True
    assert usage.write_known is False
    assert usage.non_cached_input_tokens == 60
    assert usage.cache_read_tokens == 40
    assert usage.cache_write_tokens == 0
    assert usage.output_tokens == 5
    assert usage.total_tokens == 105


@pytest.mark.parametrize(
    "api_base",
    [
        "https://example.invalid",
        "https://api.deepseek.com.evil.invalid",
        "https://api.deepseek.com@evil.invalid",
        "http://api.deepseek.com",
        "https://other.deepseek.com",
        "https://api.deepseek.com/v2/chat/completions",
        "https://api.deepseek.com/v1/chat/completions/extra",
    ],
)
def test_non_official_route_keeps_write_unknown(tmp_path, api_base):
    ledger, rows = _run_official_provider_attempt(tmp_path, api_base)

    assert "write_applicable" not in rows[-1]["usage"]
    record = ledger.raw_usages[0]
    assert record.write_applicable is True

    usage = ledger.summarize().total_overhead_usage
    assert usage.usage_known is False
    assert usage.total_tokens == 0


def test_official_route_marker_is_not_inferred_from_model_or_answer(tmp_path):
    # Same model id and body shape as the official route, but a custom base.
    provider, _client = _make_provider(
        [_FakeResponse(_ok_body("done", dict(_OFFICIAL_DEEPSEEK_USAGE)))],
        api_base="https://proxy.example.invalid/v1",
    )
    provider._model = "deepseek-chat"
    binding, ledger = _trusted_ledger(tmp_path)
    sink, rows = _sink_with_rows(binding)
    sink.begin_request("intent:req")
    provider.bind_attempt_sink(
        emit=sink,
        next_id=sink.next_id,
        deadline=lambda: time.monotonic() + 30.0,
    )

    assert provider._post_once([{"role": "user", "content": "hi"}]).content == "done"

    assert "write_applicable" not in rows[-1]["usage"]
    assert ledger.raw_usages[0].write_applicable is True
    assert ledger.summarize().total_overhead_usage.usage_known is False


def test_denied_attempt_record_stores_deep_copied_args_and_full_m07_metadata():
    from src.engine.agent_adapters.offline import offline_graph_context
    from src.engine.detection.redundancy.online_engine import OnlineDetectionSession
    from src.engine.modeling.observation.records import PendingCall, ReplayEvent, TraceBundle

    args = {"path": "/repo/a.py", "nested": ["orig"]}
    call1 = PendingCall(
        trace_id="t-deny",
        call_id="att-1",
        original_call_id="host-call-1",
        message_index=0,
        call_index=0,
        tool_name_raw="Read",
        arguments_raw='{"path":"/repo/a.py"}',
        arguments=args,
        argument_status="valid",
        batch_id="b-raw",
    )
    ev1 = ReplayEvent(
        event_id="e-deny-1",
        trace_id="t-deny",
        order_key=(1,),
        kind="tool_call",
        call_id="att-1",
        original_call_id="host-call-1",
        tool_name_raw="Read",
        arguments_raw='{"path":"/repo/a.py"}',
        arguments=args,
        argument_status="valid",
        cwd="/repo/work",
        batch_id="b-raw",
    )
    call2 = PendingCall(
        trace_id="t-deny",
        call_id="att-2",
        original_call_id="host-call-2",
        message_index=1,
        call_index=0,
        tool_name_raw="Read",
        arguments_raw='{"path":"/repo/b.py"}',
        arguments={"path": "/repo/b.py"},
        argument_status="valid",
    )
    ev2 = ReplayEvent(
        event_id="e-deny-2",
        trace_id="t-deny",
        order_key=(2,),
        kind="tool_call",
        call_id="att-2",
        original_call_id="host-call-2",
        tool_name_raw="Read",
        arguments_raw='{"path":"/repo/b.py"}',
        arguments={"path": "/repo/b.py"},
        argument_status="valid",
        cwd="/repo/work2",
    )
    trace = TraceBundle(trace_id="t-deny", calls=(call1, call2), events=(ev1, ev2))
    session = OnlineDetectionSession(
        offline_graph_context(trace), session_id="t-deny"
    )

    session.commit_tool_call(
        call1,
        ev1,
        denied_before_start=True,
        deny_reason="r1_block",
        turn_id="turn-1",
        resource_version=7,
        model_decision_id="mdec-1",
        decision_batch_id="batch-1",
    )
    # Mutating caller's args after commit must not leak into DeniedAttemptRecord.
    args["nested"].append("mutated")

    rec1 = session._denied_attempts["att-1"]
    assert rec1.raw_arguments == {"path": "/repo/a.py", "nested": ["orig"]}
    assert rec1.arguments_raw == '{"path":"/repo/a.py"}'
    assert rec1.cwd == "/repo/work"
    assert rec1.model_decision_id == "mdec-1"
    assert rec1.decision_batch_id == "batch-1"
    assert rec1.batch_id == "b-raw"
    assert rec1.turn_id == "turn-1"
    assert rec1.resource_version == 7
    assert rec1.original_call_id == "host-call-1"
    assert rec1.attempt_index == 1
    as_dict = rec1.to_dict()
    assert as_dict["raw_arguments"] == {"path": "/repo/a.py", "nested": ["orig"]}
    assert as_dict["arguments_raw"] == '{"path":"/repo/a.py"}'
    assert as_dict["model_decision_id"] == "mdec-1"
    assert as_dict["resource_version"] == 7
    # Never enters behavior graph.
    assert session._builder.observed_events == []

    # Even if att-1 is withdrawn via reconciliation, att-2 keeps monotonic attempt_index=2.
    session.withdraw_denial(attempt_id="att-1", request=ev1, call=call1)
    session.commit_tool_call(call2, ev2, denied_before_start=True, deny_reason="r1_block")
    assert session._denied_attempts["att-2"].attempt_index == 2


def test_governance_audit_record_carries_m07_digests_and_decision_ids(tmp_path):
    import hashlib
    import json
    from src.engine.agent_adapters.offline import offline_graph_context
    from src.engine.detection.redundancy.online_policy import AblationArm
    from src.engine.detection.redundancy.online_runtime import (
        PROMPT_VERSION_F6,
        build_governor,
    )
    from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
    from src.engine.modeling.observation.records import PendingCall, ReplayEvent, TraceBundle

    args = {"file_path": "/repo/a.py"}
    prompt = ReplayEvent(
        event_id="p-audit",
        trace_id="t-audit",
        order_key=(0,),
        kind="message",
        role="user",
        origin="human",
        content="hi",
    )
    call = PendingCall(
        trace_id="t-audit",
        call_id="att-9",
        original_call_id="host-9",
        message_index=0,
        call_index=0,
        tool_name_raw="Read",
        arguments_raw='{"file_path":"/repo/a.py"}',
        arguments=args,
        argument_status="valid",
        batch_id="b-9",
        source_ref={"model_decision_id": "mdec-9"},
    )
    ev = ReplayEvent(
        event_id="e-9",
        trace_id="t-audit",
        order_key=(1,),
        kind="tool_call",
        call_id="att-9",
        original_call_id="host-9",
        tool_name_raw="Read",
        arguments_raw='{"file_path":"/repo/a.py"}',
        arguments=args,
        argument_status="valid",
        batch_id="b-9",
        source_ref={"model_decision_id": "mdec-9"},
    )
    trace = TraceBundle(trace_id="t-audit", calls=(call,), events=(prompt, ev))
    audit_path = tmp_path / "audit.jsonl"
    governor = build_governor(
        scope=("claude", "run-1", "t-audit", "main", 0),
        arm=AblationArm.NO_BALANCE,
        context=offline_graph_context(trace),
        capabilities=frozenset({"pre_tool_deny", "prompt_context"}),
        semantic=build_governor_stub_semantic(tmp_path),
        ledger=TrajectoryLedger(task_id="t", harness="claude", model_id="m"),
        audit_path=audit_path,
    )
    dec = governor.handle_pre_tool_call(
        turn_id="turn-9",
        attempt_id="att-9",
        call=call,
        event=ev,
        tool_name="Read",
        tool_input=args,
        cwd="/repo",
    )
    expected_raw_digest = hashlib.sha256(
        json.dumps(args, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    assert dec.audit.model_decision_id == "mdec-9"
    assert dec.audit.decision_batch_id == "b-9"
    assert dec.audit.raw_arguments_digest == expected_raw_digest
    assert dec.audit.prompt_version == PROMPT_VERSION_F6
    assert dec.audit.protocol_digest == governor._protocol_digest
    assert dec.audit.policy_digest == governor._policy_digest
    row = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert row["model_decision_id"] == "mdec-9"
    assert row["decision_batch_id"] == "b-9"
    assert row["raw_arguments_digest"] == expected_raw_digest
    assert row["prompt_version"] == PROMPT_VERSION_F6
    assert row["protocol_digest"] == governor._protocol_digest
    assert row["policy_digest"] == governor._policy_digest


def build_governor_stub_semantic(tmp_path):
    from src.engine.detection.redundancy.online_runtime import (
        POLICY_REVISION,
        SemanticRuntime,
    )

    class _Prov:
        is_available = True
        model_id = "deepseek-chat"
        transport = object()

    class _F6:
        model_id = "deepseek-flash"
        transport = object()

        def __call__(self, candidate):
            return {"verdict": "NO", "reason": "ok"}

    return SemanticRuntime(
        intent_provider=_Prov(),
        f6_client=_F6(),
        intent_model="deepseek-chat",
        f6_model="deepseek-flash",
        revision=POLICY_REVISION,
        deadline=lambda: 9e18,
        emit=lambda row: None,
        next_id=lambda: "req-stub",
        test_only=True,
    )

