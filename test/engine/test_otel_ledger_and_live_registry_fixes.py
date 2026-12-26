"""Regression tests for Track 7:
1. LiveActionRegistry PostToolUse result_success backfill race (P0)
2. ledger_store atomic save_ledger writes (P1)
3. GA Claude Code OTel compatibility across decoder, persistence, and aggregator (P1)
4. electron-builder.yml otel extraResources relative path fix
"""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
)
from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
    ExportMetricsServiceRequest,
)
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.logs.v1.logs_pb2 import LogRecord, ResourceLogs, ScopeLogs
from opentelemetry.proto.metrics.v1.metrics_pb2 import (
    Gauge,
    Histogram,
    HistogramDataPoint,
    Metric,
    NumberDataPoint,
    ResourceMetrics,
    ScopeMetrics,
    Sum,
)
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.engine.collection.ingestion.otel_persistence import (
    persist_logs,
    persist_metrics,
)
from src.engine.collection.monitoring.process_identity import (
    ProcessIdentity,
    ProcessTreeObservation,
    SessionRootBinding,
)
from src.engine.detection.redundancy.realtime.live_action_registry import (
    LiveActionRegistry,
    NormalizedToolEvent,
)
from src.engine.modeling.metrics.otel_aggregator import (
    detect_otel_session_source,
    get_otel_session_token_totals,
    list_otel_sessions,
)
from src.engine.modeling.normalizer.otel_decoder import (
    decode_log_export,
    decode_metric_export,
)
from src.engine.modeling.tool_action_identity import extract_tool_action
from src.engine.platform.schemas.otel import DecodedLogRecord, DecodedMetricPoint
from src.engine.platform.storage.models import Base, OtelLog, OtelMetric, Session as SessionModel
from src.harness.hooks import ledger_store
from src.harness.hooks.pattern_hook import SessionLedger


def _make_db_session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(bind=engine)
    return factory()


def _kv_str(key: str, value: str) -> KeyValue:
    return KeyValue(key=key, value=AnyValue(string_value=value))


def _kv_int(key: str, value: int) -> KeyValue:
    return KeyValue(key=key, value=AnyValue(int_value=value))


def _encode_varint(value: int) -> bytes:
    out = bytearray()
    while value > 0x7F:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def _encode_log_record_with_event_name(event_name: str, attrs: list[KeyValue], time_ns: int) -> LogRecord:
    """Build a LogRecord with OTLP field 12 (event_name) set, even on older protobuf schemas."""
    record = LogRecord(
        time_unix_nano=time_ns,
        observed_time_unix_nano=time_ns + 100,
        attributes=attrs,
    )
    if hasattr(record, "event_name"):
        record.event_name = event_name
        return record
    payload = event_name.encode("utf-8")
    # Protobuf wire tag for field 12, length-delimited (wire type 2): (12 << 3) | 2 = 0x62
    raw = record.SerializeToString() + bytes([0x62]) + _encode_varint(len(payload)) + payload
    parsed = LogRecord()
    parsed.ParseFromString(raw)
    return parsed


# ---------------------------------------------------------------------------
# Fix 1: LiveActionRegistry PostToolUse result_success backfill race
# ---------------------------------------------------------------------------


def _bash_action(command: str):
    return extract_tool_action(
        {
            "tool_name": "Bash",
            "tool_input": json.dumps({"command": command}),
        }
    )


def test_live_action_registry_backfills_result_success_after_post_tool_use_hook():
    base_time = datetime(2026, 4, 1, 12, 0, 0, tzinfo=timezone.utc)
    mono = [100.0]
    registry = LiveActionRegistry(
        wall_clock=lambda: base_time + timedelta(seconds=mono[0] - 100.0),
        monotonic_clock=lambda: mono[0],
    )
    session_id = "sess-post-hook-race"
    cmd = "pytest -q test_failing.py"
    action = _bash_action(cmd)

    root = SessionRootBinding(
        session_id=session_id,
        status="bound",
        pid=1000,
        create_time=base_time.timestamp() - 5.0,
        generation=1,
        provenance="launcher_or_hook_pid",
        can_authorize_kill=True,
        reason_code="HOOK_BOUND",
    )
    registry.observe_root_binding(root)

    # 1. First Bash decision + PostToolUse hook finishes it with success=None
    registry.observe_tool_event(
        NormalizedToolEvent(
            kind="decision",
            session_id=session_id,
            tool_use_id="call-1",
            event_sequence=1,
            event_at=base_time,
            received_at=base_time,
            tool_action=action,
            decision="accept",
            success=None,
        )
    )
    registry.observe_tool_event(
        NormalizedToolEvent(
            kind="result",
            session_id=session_id,
            tool_use_id="call-1",
            event_sequence=None,  # PostToolUse live hook has no OTel sequence
            event_at=base_time + timedelta(seconds=1),
            received_at=base_time + timedelta(seconds=1),
            tool_action=action,
            decision=None,
            success=None,
        )
    )

    # 2. OTel tool_result arrives later with success=False (even if sequence is also None)
    registry.observe_tool_event(
        NormalizedToolEvent(
            kind="result",
            session_id=session_id,
            tool_use_id="call-1",
            event_sequence=None,
            event_at=base_time + timedelta(seconds=1.5),
            received_at=base_time + timedelta(seconds=1.5),
            tool_action=action,
            decision=None,
            success=False,
        )
    )

    # 3. Second identical Bash call starts running
    t2 = base_time + timedelta(seconds=2)
    mono[0] = 102.0
    registry.observe_tool_event(
        NormalizedToolEvent(
            kind="decision",
            session_id=session_id,
            tool_use_id="call-2",
            event_sequence=3,
            event_at=t2,
            received_at=t2,
            tool_action=action,
            decision="accept",
            success=None,
        )
    )
    registry.observe_process_tree(
        ProcessTreeObservation(
            session_id=session_id,
            root_binding=root,
            observed_at=t2 + timedelta(milliseconds=200),
            processes=(
                ProcessIdentity(
                    pid=2002,
                    create_time=t2.timestamp() + 0.05,
                    ppid=1000,
                    argv=("bash", "-lc", cmd),
                ),
            ),
            root_alive=True,
        )
    )

    reps = registry.list_live_structural_repetitions(session_id)
    assert len(reps) == 1
    assert reps[0].tool_use_id == "call-2"
    assert reps[0].prior_tool_use_id == "call-1"
    assert reps[0].action_command == cmd


def test_live_action_registry_backfill_is_write_once_and_respects_success_true():
    base_time = datetime(2026, 4, 1, 12, 0, 0, tzinfo=timezone.utc)
    registry = LiveActionRegistry(
        wall_clock=lambda: base_time,
        monotonic_clock=lambda: 100.0,
    )
    session_id = "sess-backfill-write-once"
    cmd = "echo ok"
    action = _bash_action(cmd)

    root = SessionRootBinding(
        session_id=session_id,
        status="bound",
        pid=1000,
        create_time=base_time.timestamp() - 5.0,
        generation=1,
        provenance="launcher_or_hook_pid",
        can_authorize_kill=True,
        reason_code="HOOK_BOUND",
    )
    registry.observe_root_binding(root)

    registry.observe_tool_event(
        NormalizedToolEvent(
            kind="decision",
            session_id=session_id,
            tool_use_id="call-1",
            event_sequence=1,
            event_at=base_time,
            received_at=base_time,
            tool_action=action,
            decision="accept",
            success=None,
        )
    )
    # PostToolUse hook finishes with success=None
    registry.observe_tool_event(
        NormalizedToolEvent(
            kind="result",
            session_id=session_id,
            tool_use_id="call-1",
            event_sequence=2,
            event_at=base_time + timedelta(seconds=1),
            received_at=base_time + timedelta(seconds=1),
            tool_action=action,
            decision=None,
            success=None,
        )
    )
    # OTel confirms success=True
    registry.observe_tool_event(
        NormalizedToolEvent(
            kind="result",
            session_id=session_id,
            tool_use_id="call-1",
            event_sequence=3,
            event_at=base_time + timedelta(seconds=1.2),
            received_at=base_time + timedelta(seconds=1.2),
            tool_action=action,
            decision=None,
            success=True,
        )
    )
    # A late contradictory result must not overwrite the already-known True
    registry.observe_tool_event(
        NormalizedToolEvent(
            kind="result",
            session_id=session_id,
            tool_use_id="call-1",
            event_sequence=4,
            event_at=base_time + timedelta(seconds=1.5),
            received_at=base_time + timedelta(seconds=1.5),
            tool_action=action,
            decision=None,
            success=False,
        )
    )

    t2 = base_time + timedelta(seconds=2)
    registry.observe_tool_event(
        NormalizedToolEvent(
            kind="decision",
            session_id=session_id,
            tool_use_id="call-2",
            event_sequence=5,
            event_at=t2,
            received_at=t2,
            tool_action=action,
            decision="accept",
            success=None,
        )
    )
    registry.observe_process_tree(
        ProcessTreeObservation(
            session_id=session_id,
            root_binding=root,
            observed_at=t2 + timedelta(milliseconds=100),
            processes=(
                ProcessIdentity(
                    pid=2003,
                    create_time=t2.timestamp() + 0.05,
                    ppid=1000,
                    argv=("bash", "-lc", cmd),
                ),
            ),
            root_alive=True,
        )
    )

    assert registry.list_live_structural_repetitions(session_id) == ()


# ---------------------------------------------------------------------------
# Fix 2: ledger_store atomic writes
# ---------------------------------------------------------------------------


def test_ledger_store_save_uses_atomic_sibling_temp_fsync_and_replace(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger_store.tempfile, "gettempdir", lambda: str(tmp_path))

    fsync_calls: list[int] = []
    replace_calls: list[tuple[str, str]] = []
    real_fsync = os.fsync
    real_replace = os.replace

    def spy_fsync(fd: int) -> None:
        fsync_calls.append(fd)
        real_fsync(fd)

    def spy_replace(src: str, dst: str) -> None:
        replace_calls.append((src, dst))
        real_replace(src, dst)

    monkeypatch.setattr(ledger_store.os, "fsync", spy_fsync)
    monkeypatch.setattr(ledger_store.os, "replace", spy_replace)

    ledger = SessionLedger(
        last_action={"Read": "foo.py"},
        completed_calls={"call-1", "call-2"},
        target_write_epochs={"foo.py": 2},
        invalidation_events=["write"],
    )
    ledger_store.save_ledger("sess-atomic", ledger)

    assert len(fsync_calls) == 1
    assert len(replace_calls) == 1
    tmp_src, dst = replace_calls[0]
    assert os.path.dirname(tmp_src) == os.path.dirname(dst) == str(tmp_path)
    assert f".{os.getpid()}." in os.path.basename(tmp_src)
    assert tmp_src.endswith(".tmp")
    assert not os.path.exists(tmp_src)
    assert [p.name for p in tmp_path.iterdir()] == ["constrainer_ledger_sess-atomic.json"]

    loaded = ledger_store.load_ledger("sess-atomic")
    assert loaded.last_action == {"Read": "foo.py"}
    assert loaded.completed_calls == {"call-1", "call-2"}
    assert loaded.target_write_epochs == {"foo.py": 2}
    assert loaded.invalidation_events == ["write"]


def test_ledger_store_cleans_up_temp_file_on_replace_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger_store.tempfile, "gettempdir", lambda: str(tmp_path))

    original = SessionLedger(last_action={"Bash": "pytest"}, completed_calls={"c1"})
    ledger_store.save_ledger("sess-fail", original)

    def boom(_src: str, _dst: str) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(ledger_store.os, "replace", boom)

    with pytest.raises(OSError, match="simulated replace failure"):
        ledger_store.save_ledger("sess-fail", SessionLedger(last_action={"Bash": "new"}))

    # Original file remains intact and no stray .tmp files are left behind
    assert [p.name for p in tmp_path.iterdir()] == ["constrainer_ledger_sess-fail.json"]
    loaded = ledger_store.load_ledger("sess-fail")
    assert loaded.last_action == {"Bash": "pytest"}
    assert loaded.completed_calls == {"c1"}


def test_ledger_store_concurrent_writers_and_readers_never_see_torn_json(tmp_path, monkeypatch):
    monkeypatch.setattr(ledger_store.tempfile, "gettempdir", lambda: str(tmp_path))
    session_id = "sess-concurrent"
    ledger_store.save_ledger(session_id, SessionLedger(completed_calls={"seed"}))
    path = ledger_store._ledger_path(session_id)

    errors: list[Exception] = []
    stop = threading.Event()

    def writer(worker_id: int) -> None:
        try:
            for i in range(40):
                ledger_store.save_ledger(
                    session_id,
                    SessionLedger(
                        last_action={"worker": f"{worker_id}-{i}"},
                        completed_calls={f"w{worker_id}-{i}", "seed"},
                    ),
                )
        except Exception as exc:
            errors.append(exc)

    def reader() -> None:
        try:
            while not stop.is_set():
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                assert "seed" in data["completed_calls"]
        except Exception as exc:
            errors.append(exc)

    readers = [threading.Thread(target=reader) for _ in range(2)]
    writers = [threading.Thread(target=writer, args=(idx,)) for idx in range(4)]
    for t in readers + writers:
        t.start()
    for t in writers:
        t.join()
    stop.set()
    for t in readers:
        t.join()

    assert errors == []
    assert [p.name for p in tmp_path.iterdir()] == [f"constrainer_ledger_{session_id}.json"]


# ---------------------------------------------------------------------------
# Fix 3: GA Claude Code OTel compatibility (decoder, persistence, aggregator)
# ---------------------------------------------------------------------------


def test_otel_decoder_log_event_name_fallback_prefix_normalization_and_session_fallback():
    record_from_event_name = _encode_log_record_with_event_name(
        "claude_code.api_request",
        attrs=[_kv_int("input_tokens", 120), _kv_int("output_tokens", 30)],
        time_ns=1_700_000_000_000_000_000,
    )
    record_from_prefixed_attr = LogRecord(
        time_unix_nano=1_700_000_001_000_000_000,
        attributes=[
            _kv_str("event.name", "claude_code.tool_result"),
            _kv_str("tool_use_id", "tu-1"),
        ],
    )
    req = ExportLogsServiceRequest(
        resource_logs=[
            ResourceLogs(
                resource={
                    "attributes": [
                        _kv_str("service.name", "claude-code"),
                        _kv_str("session.id", "ga-sess-resource-1"),
                    ]
                },
                scope_logs=[
                    ScopeLogs(
                        log_records=[record_from_event_name, record_from_prefixed_attr]
                    )
                ],
            )
        ]
    )

    decoded = decode_log_export(req.SerializeToString())
    assert len(decoded) == 2

    first, second = decoded
    assert first.session_id == "ga-sess-resource-1"
    assert first.attributes["event.name"] == "api_request"
    assert first.attributes["input_tokens"] == 120

    assert second.session_id == "ga-sess-resource-1"
    assert second.attributes["event.name"] == "tool_result"


def test_otel_decoder_metric_session_id_falls_back_to_resource_attributes():
    req = ExportMetricsServiceRequest(
        resource_metrics=[
            ResourceMetrics(
                resource={
                    "attributes": [
                        _kv_str("service.name", "claude-code"),
                        _kv_str("session.id", "ga-metric-sess-1"),
                    ]
                },
                scope_metrics=[
                    ScopeMetrics(
                        metrics=[
                            Metric(
                                name="claude_code.token.usage",
                                sum=Sum(
                                    data_points=[
                                        NumberDataPoint(
                                            as_int=500,
                                            start_time_unix_nano=100,
                                            time_unix_nano=200,
                                            attributes=[_kv_str("type", "input")],
                                        )
                                    ]
                                ),
                            ),
                            Metric(
                                name="claude_code.active_time.total",
                                gauge=Gauge(
                                    data_points=[
                                        NumberDataPoint(
                                            as_double=12.5,
                                            time_unix_nano=250,
                                            attributes=[_kv_str("session.id", "override-sess")],
                                        )
                                    ]
                                ),
                            ),
                            Metric(
                                name="claude_code.request.duration",
                                histogram=Histogram(
                                    data_points=[
                                        HistogramDataPoint(
                                            count=2,
                                            sum=1.5,
                                            start_time_unix_nano=100,
                                            time_unix_nano=300,
                                        )
                                    ]
                                ),
                            ),
                        ]
                    )
                ],
            )
        ]
    )

    points = decode_metric_export(req.SerializeToString())
    assert len(points) == 3
    assert points[0].session_id == "ga-metric-sess-1"
    assert points[1].session_id == "override-sess"
    assert points[2].session_id == "ga-metric-sess-1"


def test_otel_persistence_and_aggregator_support_ga_claude_code_logs_and_metrics_without_spans():
    db = _make_db_session()
    try:
        # Session A: logs only (no spans), session.id only in resource_attributes, prefixed event.name
        log_records = [
            DecodedLogRecord(
                event_id="evt-1",
                event_sequence=1,
                session_id=None,
                time_unix_nano=1_000_000_000,
                observed_time_unix_nano=1_000_000_500,
                resource_attributes={
                    "service.name": "claude-code",
                    "session.id": "sess-a-logs",
                },
                attributes={
                    "event.name": "claude_code.api_request",
                    "model": "deepseek-v4-pro",
                    "input_tokens": 1000,
                    "output_tokens": 250,
                    "cache_read_tokens": 400,
                    "cache_creation_tokens": 100,
                },
            )
        ]
        log_res = persist_logs(db, log_records)
        assert log_res.new_count == 1
        assert log_res.changed_session_ids == {"sess-a-logs"}

        stored_log = db.query(OtelLog).filter(OtelLog.session_id == "sess-a-logs").one()
        assert stored_log.attributes_json["event.name"] == "api_request"
        assert db.get(SessionModel, "sess-a-logs") is not None

        # Session B: metrics only (no spans, no logs), session.id only in resource_attributes
        metric_points = [
            DecodedMetricPoint(
                metric_name="claude_code.token.usage",
                data_type="sum",
                value=800,
                start_time_unix_nano=2_000_000_000,
                time_unix_nano=2_000_000_900,
                resource_attributes={
                    "service.name": "claude-code",
                    "session.id": "sess-b-metrics",
                },
                attributes={"type": "input"},
                session_id=None,
            ),
            DecodedMetricPoint(
                metric_name="claude_code.token.usage",
                data_type="sum",
                value=200,
                start_time_unix_nano=2_000_000_000,
                time_unix_nano=2_000_001_200,
                resource_attributes={
                    "service.name": "claude-code",
                    "session.id": "sess-b-metrics",
                },
                attributes={"type": "output"},
                session_id=None,
            ),
        ]
        metric_res = persist_metrics(db, metric_points)
        assert metric_res.new_count == 2
        assert db.query(OtelMetric).filter(OtelMetric.session_id == "sess-b-metrics").count() == 2
        assert db.get(SessionModel, "sess-b-metrics") is not None

        db.commit()

        # Session discovery across union of spans + logs + metrics (0 spans exist!)
        sessions = list_otel_sessions(db)
        by_id = {s.session_id: s for s in sessions}
        assert set(by_id.keys()) == {"sess-a-logs", "sess-b-metrics"}

        sess_a = by_id["sess-a-logs"]
        assert sess_a.span_count == 0
        assert sess_a.trace_count == 0
        assert sess_a.source_kind == "otel_claude_code"
        assert sess_a.pricing_profile == "deepseek_v4_pro"
        assert sess_a.min_start_ns == 1_000_000_000
        assert sess_a.max_end_ns == 1_000_000_500
        assert sess_a.total_input_tokens == 1000
        assert sess_a.total_output_tokens == 250
        assert sess_a.total_cache_read_tokens == 400
        assert sess_a.total_cache_write_tokens == 100
        assert sess_a.total_tokens == 1750

        sess_b = by_id["sess-b-metrics"]
        assert sess_b.span_count == 0
        assert sess_b.trace_count == 0
        assert sess_b.source_kind == "otel_claude_code"
        assert sess_b.min_start_ns == 2_000_000_000
        assert sess_b.max_end_ns == 2_000_001_200
        assert sess_b.total_input_tokens == 800
        assert sess_b.total_output_tokens == 200
        assert sess_b.total_tokens == 1000

        # Pagination works cleanly across the union
        page = list_otel_sessions(db, limit=1, offset=1)
        assert [s.session_id for s in page] == ["sess-b-metrics"]

        # Direct helper checks
        assert detect_otel_session_source(db, "sess-a-logs").source_kind == "otel_claude_code"
        assert detect_otel_session_source(db, "sess-b-metrics").source_kind == "otel_claude_code"
        assert get_otel_session_token_totals(db, "sess-a-logs").total_tokens == 1750
        assert get_otel_session_token_totals(db, "sess-b-metrics").total_tokens == 1000
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Fix 4: electron-builder.yml otel extraResources path
# ---------------------------------------------------------------------------


def test_electron_builder_otel_extra_resource_points_to_repo_root_otel():
    repo_root = Path(__file__).resolve().parents[2]
    builder_yml = repo_root / "src" / "app" / "desktop" / "electron-builder.yml"
    content = builder_yml.read_text(encoding="utf-8")

    assert "from: ../../../otel" in content
    assert "from: ../../otel" not in content

    resolved_otel_dir = (builder_yml.parent / "../../../otel").resolve()
    assert resolved_otel_dir == (repo_root / "otel").resolve()
    assert (resolved_otel_dir / "otelcol.yaml").is_file()
