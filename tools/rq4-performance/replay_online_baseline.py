"""Frozen local **online-core** performance baseline for RQ4 (专题二 阶段 1).

This tool measures the *native local detection core* of the current product
``OnlineDetectionSession`` on J1's normalized trace files.  It is deliberately
narrow:

* It calls the real, unmodified per-event online path
  (``predict_pre_tool`` / ``commit_tool_call`` / ``on_post_tool_result`` /
  ``on_assistant_reply`` / ``on_lifecycle_event`` / ``finalize``).  No
  monkeypatching, no extraction memoization, no legacy ``subtypes`` taxonomy,
  and no offline detector is used to stand in for the online session.
* It runs the ``NO_INTENT`` arm with the F.6 verifier disabled and no semantic
  runtime attached.  That arm is the *native core*: structure-only detection.
  It never builds a provider, never issues a model request, and the CLI also
  installs an audit-hook guard that hard-blocks sockets and subprocesses.  This
  keeps the "native core" measurement separate from a future end-to-end
  (semantic + transport + queueing) measurement.
* Only numbers and ids are emitted.  Judgement outcomes are reported as policy
  small classes, added/revoked/replaced counts, and a stable SHA-256 digest of
  the per-step judgement signature; trace content is never printed.
* ``on_turn_end`` coverage is explicit.  The frozen normalized events carry no
  turn-close boundary, so it is reported ``unavailable`` and never inferred
  from changing indices.  Only a caller-supplied ``turn_boundaries`` list
  invokes it, inserted between events without reordering them.
* Scope is the old J1 structure comparison: ``NO_INTENT``, F.6 disabled, no
  semantics.  A full fixed semantic mode is deliberately *not* implemented
  here; it will be added as a separate mode later.

The J1 sample set and its frozen ``index.json`` are read in place.  Outputs go
to a caller-supplied directory and existing files are never overwritten.
``run_trace`` itself never installs the guard and never spawns a process, so a
timing window contains no git/subprocess work; the CLI takes the commit once
and wraps the whole batch in one guard scope.

Run (module form keeps the repo root importable)::

    python -B -X utf8 tools/rq4-performance/replay_online_baseline.py \
        --list --ids 0 5 12
    python -B -X utf8 tools/rq4-performance/replay_online_baseline.py \
        --ids 0 --out-dir tools/rq4-performance/out
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time
import traceback
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

# The tool lives at <repo>/tools/rq4-performance/.  Import the product package
# from the repository root without relying on the caller's CWD.
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.detection.redundancy.online_engine import OnlineDetectionSession
from src.engine.detection.redundancy.online_policy import (
    AblationArm,
    OnlinePolicyConfig,
)
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.evaluation.units import (
    agent_message_indices,
    is_agent_message,
    model_message_id,
)
from src.engine.modeling.observation.records import (
    PendingCall,
    ReplayEvent,
    TraceBundle,
)

SCHEMA = "rq4-online-baseline/v1"
MODE = "native_core"
SCOPE = "local_detection_core_only"

#: Default J1 artefacts (overridable through the CLI).
_DEFAULT_J1_ROOT = pathlib.Path(
    r"C:/Users/maoru/AppData/Local/rq4-sprint-1212"
)
DEFAULT_INDEX = (
    _DEFAULT_J1_ROOT
    / "rq34-code-redteam-1212"
    / "tmp_data"
    / "replay"
    / "index.json"
)
DEFAULT_TRACES_ROOT = _DEFAULT_J1_ROOT / "traces_842"


class BaselineError(RuntimeError):
    """A reproducible, human-readable baseline failure."""


class SampleNotFound(BaselineError):
    """The normalized events file for a requested sample is missing."""


class TraceMaterialMissing(BaselineError):
    """A required normalized material (trace index / call map) is missing."""

    def __init__(self, material: str, key: str = "") -> None:
        self.material = material
        self.key = key
        prefix = f"{key}: " if key else ""
        super().__init__(f"{prefix}trace material missing: {material}")


# -- network guard ---------------------------------------------------------

_BLOCKED_EVENTS = frozenset({
    "socket.connect",
    "socket.getaddrinfo",
    "socket.gethostbyname",
    "socket.sethostname",
    "subprocess.Popen",
    "os.system",
    "os.exec",
    "os.spawn",
})

_guard_installed = False
_guard_active = False


def _audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if _guard_active and event in _BLOCKED_EVENTS:
        raise PermissionError(f"rq4 baseline: blocked {event}")


def install_network_guard() -> None:
    """Install (once) and activate the process-wide network guard.

    The audit hook cannot be removed, so it is installed once and gated by a
    module flag; the hook stays inert until :func:`install_network_guard` is
    called and can be stood down with :func:`disable_network_guard`.
    """

    global _guard_installed, _guard_active
    if not _guard_installed:
        sys.addaudithook(_audit_hook)
        _guard_installed = True
    _guard_active = True


def disable_network_guard() -> None:
    global _guard_active
    _guard_active = False


@contextmanager
def network_guard() -> Iterator[None]:
    """Keep the guard active for a whole scope, faults included.

    A fault inside the scope never stands the guard down: the ``finally`` only
    runs when the caller leaves the scope.  The CLI wraps the entire batch in
    one such scope so every sample after the first stays protected.
    """

    install_network_guard()
    try:
        yield
    finally:
        disable_network_guard()


# -- trace loading ---------------------------------------------------------


def load_index(index_path: pathlib.Path) -> list[dict[str, Any]]:
    """Read J1's frozen per-segment index (a list ordered by manifest ``n``)."""

    index_path = pathlib.Path(index_path)
    if not index_path.exists():
        raise BaselineError(f"J1 index not found: {index_path}")
    rows = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise BaselineError(f"J1 index is not a non-empty list: {index_path}")
    return rows


def select_samples(
    index: Sequence[Mapping[str, Any]], ids: Iterable[int]
) -> list[Mapping[str, Any]]:
    """Resolve explicit manifest positions to index rows (reproducible)."""

    chosen: list[Mapping[str, Any]] = []
    for n in ids:
        if not isinstance(n, int) or n < 0 or n >= len(index):
            raise BaselineError(f"sample n={n!r} outside 0..{len(index) - 1}")
        chosen.append(index[n])
    if not chosen:
        raise BaselineError("at least one sample id is required")
    return chosen


def _take(
    file: pathlib.Path, span: Sequence[int], trace_id: str
) -> Iterator[dict[str, Any]]:
    with file.open("rb") as handle:
        handle.seek(int(span[0]))
        while handle.tell() < int(span[1]):
            row = json.loads(handle.readline())
            if row["trace_id"] == trace_id:
                yield row


def _resolve_events_path(
    task: Mapping[str, Any], traces_root: pathlib.Path
) -> pathlib.Path:
    rel = str(task["path"]).replace("\\", "/")
    root = traces_root.resolve()
    candidate = traces_root / rel
    resolved = candidate.resolve()
    key = (
        f"n={task.get('n')} trace_id={task.get('trace_id')} "
        f"segment={task.get('segment')}"
    )
    if candidate.name != "events.jsonl":
        raise BaselineError(
            f"{key}: index path does not name events.jsonl: {rel!r}"
        )
    if not resolved.is_relative_to(root):
        raise BaselineError(f"{key}: index path escapes traces root: {rel!r}")
    if not resolved.exists():
        raise SampleNotFound(
            f"{key}: normalized events file missing at {resolved}"
        )
    return candidate


def load_trace(
    task: Mapping[str, Any], traces_root: pathlib.Path
) -> tuple[TraceBundle, int, int]:
    """Load one J1 segment into a ``TraceBundle`` (mirrors J1 ``loadtrace``).

    Returns ``(trace, orphan_result_count, event_call_id_count)``.  Orphaned
    result/background events (a result whose call was never seen) are removed,
    exactly as J1 did, so the online stream stays causally closed.
    """

    path = _resolve_events_path(task, traces_root)
    trace_id = str(task["trace_id"])
    key = (
        f"n={task.get('n')} trace_id={trace_id} "
        f"segment={task.get('segment')}"
    )
    trace_index_path = path.with_name("trace_index.jsonl")
    call_map_path = path.with_name("call_map.jsonl")
    for material, material_path in (
        ("trace_index.jsonl", trace_index_path),
        ("call_map.jsonl", call_map_path),
    ):
        if not material_path.exists():
            raise TraceMaterialMissing(material, key)
    try:
        row = next(
            _take(
                trace_index_path,
                [task["md"], int(task["md"]) + 1],
                trace_id,
            )
        )
    except StopIteration:
        raise TraceMaterialMissing("trace_index row", key) from None

    def _event(raw: dict[str, Any]) -> ReplayEvent:
        raw["order_key"] = tuple(raw["order_key"])
        if raw.get("request_result_ids") is not None:
            raw["request_result_ids"] = tuple(raw["request_result_ids"])
        return ReplayEvent(
            **{k: v for k, v in raw.items() if k in ReplayEvent.__dataclass_fields__}
        )

    events = sorted(
        (_event(raw) for raw in _take(path, task["ev"], trace_id)),
        key=lambda event: (event.order_key, event.event_id),
    )
    call_ids = {event.call_id for event in events if event.kind == "tool_call"}
    calls = {
        raw["call_id"]: PendingCall(
            **{
                k: v
                for k, v in raw.items()
                if k in PendingCall.__dataclass_fields__
            }
        )
        for raw in _take(call_map_path, task["cm"], trace_id)
        if raw["call_id"] in call_ids
    }
    orphan = [
        event.event_id
        for event in events
        if event.kind in ("tool_result", "background_end")
        and event.call_id
        and event.call_id not in calls
    ]
    events = tuple(event for event in events if event.event_id not in orphan)
    fields = {k: v for k, v in row.items() if k in TraceBundle.__dataclass_fields__}
    fields.update(
        events=events,
        calls=tuple(
            calls[event.call_id]
            for event in events
            if event.kind == "tool_call"
        ),
        segment_index=int(task["segment"]),
    )
    return TraceBundle(**fields), len(orphan), len(call_ids)


# -- session construction --------------------------------------------------


def native_policy() -> OnlinePolicyConfig:
    """The frozen native-core policy: structure-only, no semantics, no F.6."""

    return OnlinePolicyConfig(
        ablation_arm=AblationArm.NO_INTENT,
        enable_f6_online=False,
    )


def message_units(trace: TraceBundle) -> dict[str, str]:
    return {
        event_id: model_message_id(trace.trace_id, index)
        for event_id, index in agent_message_indices(
            trace, strict=False
        ).items()
    }


def make_session(
    trace: TraceBundle, *, policy: OnlinePolicyConfig | None = None
) -> OnlineDetectionSession:
    """Build the real session on the native-core arm (no network)."""

    session = OnlineDetectionSession(
        offline_graph_context(trace),
        session_id=trace.trace_id,
        policy=policy or native_policy(),
        detector=RQ1Detector(mode="structure-only"),
        message_units=message_units(trace),
    )
    # No semantic runtime => E and F.6 cannot spend a request.  Combined with
    # NO_INTENT and enable_f6_online=False this is the active network brake.
    session.attach_semantics(None)
    return session


# -- measurement -----------------------------------------------------------


def _hit_small(hit: Any) -> str:
    return str(hit.subtype.policy_subtype)


def _hit_kind(hit: Any) -> str:
    return str(hit.kind)


def _hit_identity(hit: Any) -> list[str]:
    """Identity used only inside the hashed signature; never emitted."""

    return [str(hit.unit_id), _hit_small(hit), _hit_kind(hit)]


def _delta_payload(delta: Any) -> dict[str, Any]:
    return {
        "added": [_hit_identity(hit) for hit in delta.added],
        "revoked": [_hit_identity(hit) for hit in delta.revoked],
        "replaced": [
            [_hit_identity(old), _hit_identity(new)]
            for old, new in delta.replaced
        ],
    }


def _fault_location(exc: BaseException) -> str:
    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return type(exc).__name__
    last = frames[-1]
    return (
        f"{type(exc).__name__}@"
        f"{pathlib.Path(last.filename).name}:{last.lineno}/{last.name}"
    )


def _signature_digest(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _event_order(trace: TraceBundle) -> list[ReplayEvent]:
    return sorted(trace.events, key=lambda event: (event.order_key, event.event_id))


def _sample_meta(
    task: Mapping[str, Any] | None, trace: TraceBundle | None = None
) -> dict[str, Any]:
    if task is not None:
        meta = {
            "n": task.get("n"),
            "trace_id": task.get("trace_id"),
            "segment": task.get("segment"),
            "harness": task.get("harness"),
            "steps": task.get("steps"),
            "tool_calls": task.get("tool_calls"),
            "sub": task.get("sub"),
            "dispatch": task.get("dispatch"),
        }
    else:
        if trace is None:
            raise BaselineError("sample metadata needs a task or a trace")
        meta = {
            "n": None,
            "trace_id": trace.trace_id,
            "segment": trace.segment_index,
            "harness": None,
            "steps": None,
            "tool_calls": len(trace.calls),
            "sub": None,
            "dispatch": None,
        }
    meta["trace_key"] = f"{meta['n']}:{meta['trace_id']}:{meta['segment']}"
    return meta


def _run_once(
    trace: TraceBundle,
    *,
    orphans: int,
    event_call_ids: int | None,
    task: Mapping[str, Any] | None,
    policy: OnlinePolicyConfig,
    turn_boundaries: Sequence[tuple[int, str]] = (),
) -> dict[str, Any]:
    session = make_session(trace, policy=policy)
    calls = {call.call_id: call for call in trace.calls}

    timings: list[dict[str, Any]] = []
    faults: list[dict[str, Any]] = []
    pre_signature: list[dict[str, Any]] = []
    post_signature: list[dict[str, Any]] = []
    reply_signature: list[dict[str, Any]] = []
    turn_end_signature: list[dict[str, Any]] = []
    pre_small: Counter[str] = Counter()
    pre_kinds: Counter[str] = Counter()
    post_added: Counter[str] = Counter()
    post_revoked: Counter[str] = Counter()
    reply_added: Counter[str] = Counter()
    changes = {"added": 0, "revoked": 0, "replaced": 0}

    counts = {
        "events": 0,
        "tool_calls": 0,
        "results": 0,
        "agent_messages": 0,
        "lifecycle": 0,
        "turn_end_calls": 0,
        "orphans": orphans,
        "event_call_ids": event_call_ids,
        "calls_match_index": (
            None
            if task is None or event_call_ids is None
            else int(task.get("tool_calls", -1)) == event_call_ids
        ),
    }

    def call_stage(
        stage: str,
        event_index: int,
        step_index: int,
        seen_calls: int,
        func: Any,
    ) -> tuple[Any, bool]:
        wall0 = time.perf_counter_ns()
        cpu0 = time.process_time_ns()
        ok = True
        value: Any = None
        try:
            value = func()
        except Exception as exc:  # recorded, never silently swallowed
            ok = False
            faults.append(
                {
                    "stage": stage,
                    "event_index": event_index,
                    "step_index": step_index,
                    "seen_calls": seen_calls,
                    "error": _fault_location(exc),
                }
            )
        wall_ns = time.perf_counter_ns() - wall0
        cpu_ns = time.process_time_ns() - cpu0
        timings.append(
            {
                "stage": stage,
                "event_index": event_index,
                "step_index": step_index,
                "seen_calls": seen_calls,
                "wall_ns": wall_ns,
                "cpu_ns": cpu_ns,
                "ok": ok,
            }
        )
        return value, ok

    order = _event_order(trace)
    boundary_map: dict[int, list[str]] = {}
    for position, turn_id in turn_boundaries:
        if (
            not isinstance(position, int)
            or position < -1
            or position >= len(order)
        ):
            raise BaselineError(
                f"turn boundary position out of range: {position!r}"
            )
        boundary_map.setdefault(position, []).append(str(turn_id))

    def emit_turn_end(position: int) -> None:
        # Explicit boundaries only: frozen events carry none, so this is never
        # inferred.  Calls run between events, never reorder the event stream.
        for turn_id in boundary_map.get(position, ()):
            counts["turn_end_calls"] += 1
            delta, ok = call_stage(
                "turn_end",
                position,
                step,
                seen_calls,
                lambda tid=turn_id: session.on_turn_end(tid),
            )
            if ok and delta is not None:
                turn_end_signature.append(
                    {"step": step, "turn_id": turn_id, **_delta_payload(delta)}
                )

    step = 0
    seen_calls = 0
    emit_turn_end(-1)
    for event_index, event in enumerate(order):
        counts["events"] += 1
        if event.kind == "tool_call":
            step += 1
            seen_calls = step
            counts["tool_calls"] += 1
            call = calls.get(event.call_id)
            if call is None:
                faults.append(
                    {
                        "stage": "resolve",
                        "event_index": event_index,
                        "step_index": step,
                        "seen_calls": seen_calls,
                        "error": "MissingPendingCall",
                    }
                )
                emit_turn_end(event_index)
                continue
            pre, pre_ok = call_stage(
                "pre",
                event_index,
                step,
                seen_calls,
                lambda call=call, event=event: session.predict_pre_tool(
                    call, event
                ),
            )
            if pre_ok and pre is not None:
                predicted = bool(
                    pre.prediction is not None and pre.prediction.predicted
                )
                pre_signature.append(
                    {
                        "step": step,
                        "predicted": predicted,
                        "hit": (
                            None if pre.hit is None else _hit_identity(pre.hit)
                        ),
                        "engine": (
                            None
                            if pre.prediction is None
                            else [
                                str(pre.prediction.kind),
                                str(pre.prediction.category),
                                str(pre.prediction.decided_by),
                            ]
                        ),
                    }
                )
                if pre.hit is not None:
                    pre_small[_hit_small(pre.hit)] += 1
                    pre_kinds[_hit_kind(pre.hit)] += 1
            call_stage(
                "commit",
                event_index,
                step,
                seen_calls,
                lambda call=call, event=event: session.commit_tool_call(
                    call, event
                ),
            )
        elif is_agent_message(event):
            counts["agent_messages"] += 1
            delta, ok = call_stage(
                "reply",
                event_index,
                step,
                seen_calls,
                lambda event=event: session.on_assistant_reply(event),
            )
            if ok and delta is not None:
                reply_signature.append({"step": step, **_delta_payload(delta)})
                for _old, new in delta.replaced:
                    changes["replaced"] += 1
                    reply_added[_hit_small(new)] += 1
                for hit in delta.added:
                    reply_added[_hit_small(hit)] += 1
        elif event.kind == "tool_result":
            counts["results"] += 1
            delta, ok = call_stage(
                "post",
                event_index,
                step,
                seen_calls,
                lambda event=event: session.on_post_tool_result(event),
            )
            if ok and delta is not None:
                post_signature.append({"step": step, **_delta_payload(delta)})
                changes["added"] += len(delta.added)
                changes["revoked"] += len(delta.revoked)
                changes["replaced"] += len(delta.replaced)
                for hit in delta.added:
                    post_added[_hit_small(hit)] += 1
                for hit in delta.revoked:
                    post_revoked[_hit_small(hit)] += 1
        else:
            counts["lifecycle"] += 1
            call_stage(
                "lifecycle",
                event_index,
                step,
                seen_calls,
                lambda event=event: session.on_lifecycle_event(event),
            )
        emit_turn_end(event_index)

    final, final_ok = call_stage(
        "finalize",
        counts["events"],
        step,
        seen_calls,
        lambda: session.finalize(mode="structure-only"),
    )
    final_counts: Counter[str] = Counter()
    final_info: dict[str, Any] = {"ok": final_ok}
    if final_ok and final is not None:
        for hit in final.final_hits_by_unit.values():
            final_counts[_hit_small(hit)] += 1
        final_info.update(
            {
                "final_units": len(final.final_hits_by_unit),
                "denied": len(final.denied_attempts),
                "completion_resolved": (
                    0
                    if final.completion_judgment is None
                    else len(final.completion_judgment.resolved)
                ),
                "ineff": len(final.ineff_verdicts),
            }
        )
    final_info["small_classes"] = dict(sorted(final_counts.items()))

    # Stable, content-free judgement signature.  Unit ids stay inside the hash.
    signature_payload = {
        "mode": MODE,
        "pre": pre_signature,
        "post": post_signature,
        "reply": reply_signature,
        "final": {
            "units": final_info.get("final_units"),
            "denied": final_info.get("denied"),
            "completion_resolved": final_info.get("completion_resolved"),
            "ineff": final_info.get("ineff"),
            "small_classes": final_info["small_classes"],
        },
    }
    # Only an explicit boundary adds the key, so samples without one keep the
    # frozen pre-fix digest byte for byte.
    if turn_end_signature:
        signature_payload["turn_end"] = turn_end_signature
    signature = _signature_digest(signature_payload)

    stage_totals: dict[str, dict[str, int]] = {}
    for row in timings:
        bucket = stage_totals.setdefault(
            row["stage"],
            {"calls": 0, "wall_ns": 0, "cpu_ns": 0, "errors": 0},
        )
        bucket["calls"] += 1
        bucket["wall_ns"] += row["wall_ns"]
        bucket["cpu_ns"] += row["cpu_ns"]
        bucket["errors"] += 0 if row["ok"] else 1

    attempts = len(timings) + sum(
        1 for fault in faults if fault["stage"] == "resolve"
    )
    errors = len(faults)
    return {
        "schema": SCHEMA,
        "mode": MODE,
        "scope": SCOPE,
        "sample": _sample_meta(task, trace),
        "counts": counts,
        "error_rate": {
            "attempts": attempts,
            "errors": errors,
            "rate": (errors / attempts) if attempts else 0.0,
        },
        "judgment": {
            "signature": signature,
            "pre_small_classes": dict(sorted(pre_small.items())),
            "pre_kinds": dict(sorted(pre_kinds.items())),
            "post_added": dict(sorted(post_added.items())),
            "post_revoked": dict(sorted(post_revoked.items())),
            "reply_added": dict(sorted(reply_added.items())),
            "changes": dict(changes),
            "final": final_info,
        },
        "stage_totals": stage_totals,
        "faults": faults,
        "timings": timings,
    }


def _status_from_rounds(rounds: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Machine-checkable per-sample state: faults and repeatability."""

    stage_faults = sum(len(result["faults"]) for result in rounds)
    signatures = [result["judgment"]["signature"] for result in rounds]
    repeatable = len(set(signatures)) == 1
    problems: list[str] = []
    if stage_faults:
        problems.append("stage_faults")
    if not repeatable:
        problems.append("signature_not_repeatable")
    return {
        "state": "ok" if not problems else "degraded",
        "problems": problems,
        "stage_faults": stage_faults,
        "signature_repeatable": repeatable,
    }


def _coverage(
    *, provided: bool, rounds: Sequence[Mapping[str, Any]] = ()
) -> dict[str, Any]:
    """Only explicit boundaries make ``on_turn_end`` observable."""

    calls = sum(
        int(result["counts"].get("turn_end_calls", 0)) for result in rounds
    )
    if provided:
        return {
            "turn_end": {
                "status": "available",
                "calls": calls,
                "source": "explicit_boundaries",
                "reason": None,
            }
        }
    return {
        "turn_end": {
            "status": "unavailable",
            "calls": 0,
            "source": "none",
            "reason": (
                "frozen normalized events carry no explicit turn-close "
                "boundary; it is never inferred"
            ),
        }
    }


def _limits(
    arm: OnlinePolicyConfig, coverage: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "scope": SCOPE,
        "ablation_arm": arm.ablation_arm.value,
        "enable_f6_online": arm.enable_f6_online,
        "detector_mode": "structure-only",
        "semantics_attached": False,
        "comparison": "legacy_j1_structure",
        "full_semantic_mode": "not_implemented",
        "turn_end": (
            "coverage_available"
            if coverage["turn_end"]["status"] == "available"
            else "coverage_unavailable"
        ),
    }


def _provenance(
    arm: OnlinePolicyConfig, baseline_commit: str | None
) -> dict[str, Any]:
    return {
        "baseline_commit": baseline_commit,
        "policy_revision": arm.policy_revision,
        "ablation_arm": arm.ablation_arm.value,
        "enable_f6_online": arm.enable_f6_online,
        "detector_mode": "structure-only",
        "semantics_attached": False,
        "network_guard_available": True,
    }


def _percentile(values: Sequence[int], q: float) -> float:
    """Linear-interpolated percentile; empty input is 0.0."""

    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return float(
        ordered[lower]
        + (ordered[upper] - ordered[lower]) * (position - lower)
    )


def _call_bucket(seen_calls: int) -> str:
    value = int(seen_calls)
    if value <= 0:
        return "0"
    if value <= 10:
        return "1-10"
    if value <= 50:
        return "11-50"
    if value <= 100:
        return "51-100"
    return "101+"


def _stage_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def series(key: str) -> dict[str, Any]:
        values = [int(row[key]) for row in rows]
        return {
            "p50": _percentile(values, 0.5),
            "p95": _percentile(values, 0.95),
            "p99": _percentile(values, 0.99),
            "max": max(values) if values else 0,
        }

    return {
        "count": len(rows),
        "errors": sum(0 if row["ok"] else 1 for row in rows),
        "wall_ns": series("wall_ns"),
        "cpu_ns": series("cpu_ns"),
    }


def _aggregate_rows(
    rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    by_stage: dict[str, list[Mapping[str, Any]]] = {}
    by_bucket: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
    for row in rows:
        stage = str(row["stage"])
        by_stage.setdefault(stage, []).append(row)
        by_bucket.setdefault(
            _call_bucket(row["seen_calls"]), {}
        ).setdefault(stage, []).append(row)
    return {
        "by_stage": {
            stage: _stage_stats(group)
            for stage, group in sorted(by_stage.items())
        },
        "by_call_bucket": {
            bucket: {
                stage: _stage_stats(group)
                for stage, group in sorted(stages.items())
            }
            for bucket, stages in sorted(by_bucket.items())
        },
    }


def aggregate_rounds(
    rounds: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Reusable percentile aggregate over every retained round.

    Reported in nanoseconds.  ``by_thermal`` separates the first (cold) round
    from the warm repeats so a later cold/hot comparison stays possible.
    """

    rows = [row for result in rounds for row in result["timings"]]
    aggregate: dict[str, Any] = {
        "unit": "ns",
        "rounds": len(rounds),
        **_aggregate_rows(rows),
    }
    by_thermal: dict[str, Any] = {}
    for label in ("cold", "warm"):
        thermal_rows = [
            row
            for result in rounds
            if result.get("thermal") == label
            for row in result["timings"]
        ]
        if thermal_rows:
            by_thermal[label] = _aggregate_rows(thermal_rows)
    aggregate["by_thermal"] = by_thermal
    return aggregate


def run_trace(
    trace: TraceBundle,
    *,
    task: Mapping[str, Any] | None = None,
    orphans: int = 0,
    event_call_ids: int | None = None,
    policy: OnlinePolicyConfig | None = None,
    repeat: int = 1,
    baseline_commit: str | None = None,
    turn_boundaries: Sequence[tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Measure one trace; every repeat is retained in ``rounds``.

    Contract: this is pure in-process replay.  It never installs the network
    guard and never spawns a process, so calling it directly adds no git or
    subprocess work to a timing window.  ``baseline_commit`` is caller-supplied
    provenance (``None`` means unknown).

    ``turn_boundaries`` is an explicit ``[(after_event_index, turn_id), ...]``.
    ``None`` means no real boundary source exists: ``on_turn_end`` is not
    called and coverage is reported unavailable.  A supplied list is
    authoritative; boundaries are inserted between events, never inferred, and
    the event order is never changed.
    """

    if repeat < 1:
        raise BaselineError("repeat must be >= 1")
    arm = policy or native_policy()
    provided_boundaries = turn_boundaries is not None
    boundaries = tuple(turn_boundaries or ())
    rounds: list[dict[str, Any]] = []
    for round_index in range(repeat):
        round_result = _run_once(
            trace,
            orphans=orphans,
            event_call_ids=event_call_ids,
            task=task,
            policy=arm,
            turn_boundaries=boundaries,
        )
        round_result["round_index"] = round_index
        round_result["thermal"] = "cold" if round_index == 0 else "warm"
        rounds.append(round_result)
    signatures = [
        round_result["judgment"]["signature"]
        for round_result in rounds
    ]
    result = dict(rounds[0])
    result["signatures"] = signatures
    result["signature_repeatable"] = len(set(signatures)) == 1
    result["repeat"] = repeat
    result["rounds"] = rounds
    result["aggregate"] = aggregate_rounds(rounds)
    result["status"] = _status_from_rounds(rounds)
    result["coverage"] = _coverage(
        provided=provided_boundaries, rounds=rounds
    )
    result["limits"] = _limits(arm, result["coverage"])
    result["provenance"] = _provenance(arm, baseline_commit)
    return result


def _git_head() -> str | None:
    """Read the baseline commit without touching the trace or a provider."""

    import subprocess

    try:
        completed = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    head = completed.stdout.strip()
    return head or None


def summarize(result: Mapping[str, Any]) -> dict[str, Any]:
    """A compact, content-free view suitable for stdout."""

    return {
        "schema": result["schema"],
        "mode": result["mode"],
        "scope": result.get("scope"),
        "sample": result["sample"],
        "counts": result["counts"],
        "error_rate": result["error_rate"],
        "judgment": {
            "signature": result["judgment"]["signature"],
            "pre_small_classes": result["judgment"]["pre_small_classes"],
            "post_added": result["judgment"]["post_added"],
            "post_revoked": result["judgment"]["post_revoked"],
            "changes": result["judgment"]["changes"],
            "final": result["judgment"]["final"],
        },
        "status": result.get("status"),
        "coverage": result.get("coverage"),
        "limits": result.get("limits"),
        "aggregate": result.get("aggregate"),
        "stage_totals": result["stage_totals"],
        "faults": result["faults"],
        "signatures": result.get("signatures"),
        "signature_repeatable": result.get("signature_repeatable"),
        "rounds": [
            {
                "round_index": round_result["round_index"],
                "thermal": round_result["thermal"],
                "signature": round_result["judgment"]["signature"],
                "error_rate": round_result["error_rate"],
                "stage_totals": round_result["stage_totals"],
                "faults": round_result["faults"],
            }
            for round_result in result.get("rounds", ())
        ],
        "provenance": result.get("provenance"),
    }


# -- CLI -------------------------------------------------------------------


def _ensure_out_dir(out_dir: pathlib.Path) -> pathlib.Path:
    out_dir = pathlib.Path(out_dir).resolve()
    protected = DEFAULT_INDEX.parent.resolve()
    if out_dir == protected or protected in out_dir.parents:
        raise BaselineError(
            f"refusing to write into J1 replay data dir: {out_dir}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _write_report(
    out_dir: pathlib.Path, report: Any, name: str, *, force: bool
) -> pathlib.Path:
    target = out_dir / name
    part = target.with_suffix(target.suffix + ".part")
    if target.exists() and not force:
        raise BaselineError(f"refusing to overwrite existing report: {target}")
    part.write_text(
        json.dumps(
            report, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ),
        encoding="utf-8",
    )
    part.replace(target)
    return target


def _error_kind(exc: BaseException) -> str:
    if isinstance(exc, SampleNotFound):
        return "sample_not_found"
    if isinstance(exc, TraceMaterialMissing):
        return "missing_material"
    return "baseline_error" if isinstance(exc, BaselineError) else "unexpected"


def _error_record(
    task: Mapping[str, Any],
    exc: BaseException,
    *,
    baseline_commit: str | None,
    kind: str,
) -> dict[str, Any]:
    """A content-free failure record, so no sample is silently dropped."""

    arm = native_policy()
    coverage = _coverage(provided=False)
    detail = _fault_location(exc) if kind == "unexpected" else str(exc)
    return {
        "schema": SCHEMA,
        "mode": MODE,
        "scope": SCOPE,
        "sample": _sample_meta(task),
        "status": {
            "state": "error",
            "problems": [kind],
            "stage_faults": 0,
            "signature_repeatable": False,
        },
        "error": {
            "type": type(exc).__name__,
            "kind": kind,
            "detail": detail,
        },
        "coverage": coverage,
        "limits": _limits(arm, coverage),
        "provenance": _provenance(arm, baseline_commit),
    }


def _write_or_report(
    out_dir: pathlib.Path | None,
    report: Any,
    name: str,
    *,
    force: bool,
) -> bool:
    if out_dir is None:
        return True
    try:
        target = _write_report(out_dir, report, name, force=force)
    except (BaselineError, OSError) as exc:
        print(f"# {name} write error: {exc}", file=sys.stderr)
        return False
    print(f"# wrote {target}", file=sys.stderr)
    return True


def _parse_ids(raw: Sequence[str]) -> list[int]:
    ids: list[int] = []
    for token in raw:
        try:
            ids.append(int(token))
        except ValueError as exc:
            raise BaselineError(f"invalid sample id: {token!r}") from exc
    return ids


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=pathlib.Path, default=DEFAULT_INDEX)
    parser.add_argument(
        "--traces-root", type=pathlib.Path, default=DEFAULT_TRACES_ROOT
    )
    parser.add_argument(
        "--ids", nargs="+", metavar="N", help="manifest positions (reproducible)"
    )
    parser.add_argument(
        "--all", action="store_true", help="every segment in the index"
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument(
        "--list", action="store_true", help="print sample metadata only"
    )
    parser.add_argument("--out-dir", type=pathlib.Path, default=None)
    parser.add_argument("--force", action="store_true")
    options = parser.parse_args(argv)

    index = load_index(options.index)
    if options.all:
        ids = list(range(len(index)))
    elif options.ids:
        ids = _parse_ids(options.ids)
    else:
        parser.error("provide --ids N [N ...] or --all")

    if options.list:
        for task in select_samples(index, ids):
            print(
                json.dumps(
                    {
                        "n": task.get("n"),
                        "trace_id": task.get("trace_id"),
                        "segment": task.get("segment"),
                        "harness": task.get("harness"),
                        "steps": task.get("steps"),
                        "tool_calls": task.get("tool_calls"),
                        "sub": task.get("sub"),
                        "dispatch": task.get("dispatch"),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        return 0

    out_dir = None
    if options.out_dir is not None:
        out_dir = _ensure_out_dir(options.out_dir)

    # Capture provenance before activating the guard, which blocks subprocess.
    # One scope covers the whole batch: a per-sample fault must never stand the
    # guard down for the samples that follow.
    provenance_commit = _git_head()
    tasks = select_samples(index, ids)
    counts = {
        "requested": len(tasks),
        "ok": 0,
        "degraded": 0,
        "errors": 0,
        "stage_faults": 0,
        "signature_not_repeatable": 0,
        "missing_material": 0,
    }
    failed = False

    with network_guard():
        for task in tasks:
            n = task.get("n")
            name = (
                f"baseline_n{int(n)}.json"
                if isinstance(n, int)
                else "baseline_nunknown.json"
            )
            try:
                trace, orphans, event_call_ids = load_trace(
                    task, options.traces_root
                )
                result = run_trace(
                    trace,
                    task=task,
                    orphans=orphans,
                    event_call_ids=event_call_ids,
                    repeat=options.repeat,
                    baseline_commit=provenance_commit,
                )
            except Exception as exc:  # diagnostics continue; exit stays non-zero
                kind = _error_kind(exc)
                counts["errors"] += 1
                counts["missing_material"] += int(
                    kind in ("sample_not_found", "missing_material")
                )
                record = _error_record(
                    task,
                    exc,
                    baseline_commit=provenance_commit,
                    kind=kind,
                )
                print(json.dumps(record, ensure_ascii=False, sort_keys=True))
                failed = True
                failed = (
                    not _write_or_report(
                        out_dir, record, name, force=options.force
                    )
                    or failed
                )
            else:
                status = result["status"]
                if status["state"] == "ok":
                    counts["ok"] += 1
                else:
                    counts["degraded"] += 1
                    failed = True
                counts["stage_faults"] += int(status["stage_faults"])
                counts["signature_not_repeatable"] += int(
                    not status["signature_repeatable"]
                )
                print(
                    json.dumps(
                        summarize(result), ensure_ascii=False, sort_keys=True
                    )
                )
                if not _write_or_report(
                    out_dir, result, name, force=options.force
                ):
                    failed = True

    print(
        json.dumps(
            {"batch": {**counts, "exit": 1 if failed else 0}},
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
