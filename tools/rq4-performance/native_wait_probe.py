"""Synthetic local benchmark for RQ4 native hook structural overhead.

Three strictly local paths run over one deterministic Claude-Code-shaped hook
sequence: ``direct`` (in-process adapter/session/graph), ``empty_collector``
(local AF_PIPE/AF_UNIX round trip only) and ``product_native_run`` (local
transport + C31 receipt store + adapter/session/graph).  Intent and F.6 are
fixed local doubles.  No host process, Agent, trajectory, network or real
semantic model is used, and the numbers are NOT a real Agent wait budget.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import statistics
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from multiprocessing.connection import Client, Listener
from pathlib import Path
from typing import Callable, Mapping, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import arrival_replay  # noqa: E402

from src.engine.agent_adapters.claude_online import (
    CLAUDE_NATIVE_CAPABILITIES,
    ClaudeOnlineHookBridge,
)
from src.engine.agent_adapters.harness_identity import LOCKED_HARNESS_VERSIONS
from src.engine.agent_adapters.native_session import Binding
from src.engine.detection.redundancy.online_policy import AblationArm
from src.engine.detection.redundancy.online_runtime import (
    F6_MODEL_ID,
    INTENT_MODEL_ID,
    POLICY_REVISION,
    SemanticRuntime,
)
from src.engine.mining.causal.analysis_provider import ProviderCallResult
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
from src.harness.native_session import (
    InstrumentationFailed,
    NativeRun,
    _family,
    _recv,
    _send,
    address_for,
    submit,
)
from src.harness.receipt_store import Receipt, SessionKey

PROBE_NAME = "rq4-native-wait-probe"
SCHEMA_VERSION = 1

HOST = "claude_code"
SESSION_ID = "rq4-perf-probe-session"
SESSION_ID_B = "rq4-perf-probe-session-b"
RUN_ID = "rq4-perf-probe-run"
ACTOR = "rq4-perf-probe-actor"
VERSION = next(iter(sorted(LOCKED_HARNESS_VERSIONS["claude"])))
OWNER = "rq4-native-wait-probe"

ARM_NAME = "full"
CLAIM_SCOPE = "synthetic_local_structural_overhead_only_not_agent_wait_budget"
CONTENT_SENTINEL = "RQ4_PROBE_SYNTHETIC_CONTENT_MUST_NOT_BE_EMITTED"

DEFAULT_EVENTS = 24
DEFAULT_ROUNDS = 3
DEFAULT_TIMEOUT_MS = 2000
WARMUP_EVENTS = 6
LOCAL_FAMILY = _family()
MODES = ("direct", "empty_collector", "product_native_run")

OPEN_LOOP_PROBE_NAME = "rq4-native-open-loop-smoke"
OPEN_LOOP_CLAIM_SCOPE = "synthetic_open_loop_diagnostic_budget_not_frozen"
OPEN_LOOP_SCENARIOS = ("single_session_burst", "two_sessions")
DEFAULT_OPEN_LOOP_EVENTS = 12
DEFAULT_BUDGET_MS = 50.0

COVERAGE = {
    "direct": "in_process adapter+session+graph+fixed_semantics",
    "empty_collector": "local_transport_only (fixed empty receipt)",
    "product_native_run": "local_transport+receipt_store+adapter+session+graph+fixed_semantics",
}
UNMEASURED = (
    "host_hook_process_startup",
    "real_agent_inter_arrival",
    "real_semantic_model_wait",
    "network_transport",
    "delivery_ack_round_trip",
)

_EMPTY_BODY: dict[str, object] = {"collector": "empty"}
_EMPTY_SEMANTIC = {
    "ablation_arm": "not_applicable",
    "intent_provider": "not_applicable",
    "f6_client": "not_applicable",
    "f6_verdict": "not_applicable",
    "fixed_f6_calls": 0,
}


@dataclass(frozen=True)
class ProbeConfig:
    """One repeatable probe configuration."""

    events: int = DEFAULT_EVENTS
    rounds: int = DEFAULT_ROUNDS
    timeout_ms: int = DEFAULT_TIMEOUT_MS

    def __post_init__(self) -> None:
        for name in ("events", "rounds", "timeout_ms"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive int")

    @property
    def digest(self) -> str:
        payload = {
            "probe": PROBE_NAME, "schema_version": SCHEMA_VERSION,
            "events": self.events, "rounds": self.rounds,
            "timeout_ms": self.timeout_ms, "warmup_events": WARMUP_EVENTS,
            "host": HOST, "arm": ARM_NAME, "version": VERSION,
        }
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _percentile(ordered: Sequence[float], q: float) -> float:
    """Nearest-rank percentile; input is sorted and non-empty."""
    rank = max(0, math.ceil(q * len(ordered)) - 1)
    return ordered[min(rank, len(ordered) - 1)]


def summarize_elapsed_ms(values: Sequence[float]) -> dict[str, object]:
    """Return count and p50/p95/p99/max for successful elapsed samples."""
    clean = sorted(float(value) for value in values if float(value) >= 0.0)
    if not clean:
        return {
            "count": 0,
            **dict.fromkeys(
                ("min_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms", "mean_ms")
            ),
        }
    return {
        "count": len(clean),
        "min_ms": round(clean[0], 6),
        "p50_ms": round(_percentile(clean, 0.50), 6),
        "p95_ms": round(_percentile(clean, 0.95), 6),
        "p99_ms": round(_percentile(clean, 0.99), 6),
        "max_ms": round(clean[-1], 6),
        "mean_ms": round(statistics.fmean(clean), 6),
    }


def _tool_payload(
    index: int, call_id: str, *, post: bool, session_id: str = SESSION_ID
) -> dict[str, object]:
    payload: dict[str, object] = {
        "hook_event_name": "PostToolUse" if post else "PreToolUse",
        "session_id": session_id,
        "cwd": "/repo",
        "tool_name": "Read",
        "tool_input": {"file_path": f"/repo/{CONTENT_SENTINEL}-{index}.py"},
        "tool_use_id": call_id,
    }
    if post:
        payload["tool_response"] = {
            "content": f"{CONTENT_SENTINEL} result {index}"
        }
        payload["duration_ms"] = 1
    else:
        payload["permission_mode"] = "default"
    return payload


def synthetic_events(
    count: int, *, session_id: str = SESSION_ID
) -> list[dict[str, object]]:
    """Build one deterministic sequence; each six-event block is a user turn,
    two read calls and a stop.  Payload text is never emitted by the probe."""
    if type(count) is not int or count <= 0:
        raise ValueError("count must be a positive int")
    if not isinstance(session_id, str) or not session_id:
        raise ValueError("session_id must be a non-empty string")
    events: list[dict[str, object]] = []
    for index in range(count):
        turn, position = divmod(index, 6)
        if position == 0:
            payload: dict[str, object] = {
                "hook_event_name": "UserPromptSubmit", "session_id": session_id,
                "cwd": "/repo",
                "prompt": f"{CONTENT_SENTINEL} user request {turn}",
                "prompt_id": f"turn-{turn}",
            }
        elif position in (1, 2, 3, 4):
            call_slot = (position - 1) // 2
            call_id = f"call-{turn}-{call_slot}"
            payload = _tool_payload(
                turn * 2 + call_slot,
                call_id,
                post=(position in (2, 4)),
                session_id=session_id,
            )
        else:
            payload = {
                "hook_event_name": "Stop", "session_id": session_id,
                "cwd": "/repo",
                "last_assistant_message": (
                    f"{CONTENT_SENTINEL} assistant reply {turn}"
                ),
                "message_id": f"message-{turn}", "prompt_id": f"turn-{turn}",
            }
        events.append({
            "event_id": f"probe:{index:06d}", "kind": "hook",
            "payload": payload, "session_id": session_id,
        })
    return events


def _clone_events(events: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    return [copy.deepcopy(dict(event)) for event in events]


class _FixedIntentProvider:
    """A deterministic intent double; it never uses a real model or network."""

    is_available = True
    _model = INTENT_MODEL_ID
    transport = object()

    def __init__(self) -> None:
        self.calls: dict[str, int] = {}

    def _hit(self, stage: str) -> None:
        self.calls[stage] = self.calls.get(stage, 0) + 1

    def derive_intent_checklists(self, prefixes, *, timeout_seconds=None):
        del timeout_seconds
        self._hit("derive_intent_checklists")
        rows = [
            {"intent_prefix_id": item["intent_prefix_id"],
             "checklist": ["deliver the requested result"]}
            for item in prefixes
        ]
        return ProviderCallResult(json.dumps({"results": rows}))

    def map_actions_to_checklist(
        self, actions, checklist, *, constraints=(), timeout_seconds=None
    ):
        del checklist, constraints, timeout_seconds
        self._hit("map_actions_to_checklist")
        rows = [
            {"candidate_id": action["candidate_id"], "mapped": True,
             "item": "deliver the requested result", "rationale": ""}
            for action in actions
        ]
        return ProviderCallResult(json.dumps({"results": rows}))


class _FixedF6Verifier:
    """A deterministic F.6 double; it never uses a real model or transport."""

    model_id = F6_MODEL_ID
    transport = object()

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, candidate: object) -> dict[str, str]:
        self.calls += 1
        return {"verdict": "NO", "reason": "fixed synthetic response"}


def _binding(
    workspace: Path, provider: _FixedIntentProvider, f6: _FixedF6Verifier,
    *, session_id: str = SESSION_ID,
) -> Binding:
    workspace.mkdir(parents=True, exist_ok=True)
    runtime = SemanticRuntime(
        provider, f6, INTENT_MODEL_ID, F6_MODEL_ID, POLICY_REVISION,
        lambda: time.monotonic() + 60.0, lambda row: None,
        lambda: "probe-attempt", True,
    )
    return Binding(
        scope=(HOST, RUN_ID, session_id, ACTOR, 0), version=VERSION,
        arm=AblationArm.FULL, revision=POLICY_REVISION,
        ledger=TrajectoryLedger(
            task_id="rq4-perf-probe", harness=HOST, model_id="main"
        ),
        audit_path=workspace / "audit.jsonl", semantic=runtime,
        capabilities=frozenset(CLAUDE_NATIVE_CAPABILITIES),
        path_platform="windows" if os.name == "nt" else "posix",
    )


def _session_key(binding: Binding) -> SessionKey:
    host, run_id, session_id, actor, generation = binding.scope
    return SessionKey(
        host=host, run_id=run_id, session_id=session_id, actor=actor,
        generation=generation, arm=binding.arm.value,
        revision=binding.revision, version=binding.version,
    )


def _semantic_summary(
    provider: _FixedIntentProvider, f6: _FixedF6Verifier
) -> dict[str, object]:
    return {
        "ablation_arm": ARM_NAME, "intent_provider": "fixed_local_double",
        "f6_client": "fixed_local_double", "f6_verdict": "NO",
        "fixed_intent_calls": dict(provider.calls), "fixed_f6_calls": f6.calls,
    }


def _explicit_failure(body: object) -> str | None:
    """Adapter-level rejection carried inside a structurally valid receipt."""
    if isinstance(body, Mapping):
        error = body.get("error")
        if isinstance(error, str) and error:
            return "adapter_rejected"
        if body.get("acked") is False:
            return "adapter_rejected"
    return None


def _classify(result: object) -> tuple[bool, str | None]:
    """A returned object is a success only if it reports no business failure."""
    if isinstance(result, Receipt):
        if not result.valid:
            return False, "receipt_invalid"
        reason = _explicit_failure(result.body)
        if reason is not None:
            return False, reason
    return True, None


def _sanitized_detail(value: object) -> dict[str, int] | None:
    def field(name: str) -> object:
        if isinstance(value, Mapping):
            return value.get(name)
        return getattr(value, name, None)

    detail: dict[str, int] = {}
    seq = field("seq")
    if isinstance(seq, int) and not isinstance(seq, bool):
        detail["seq"] = seq
    delivery_ids = field("delivery_ids")
    if isinstance(delivery_ids, (list, tuple, set, frozenset)):
        detail["delivery_id_count"] = len(delivery_ids)
    return detail or None


def measure_events(
    events: Sequence[Mapping[str, object]],
    action: Callable[[int, Mapping[str, object]], object],
) -> list[dict[str, object]]:
    """Time only the action call; receipt inspection and summarisation follow.

    A fault or invalid business receipt is kept as ``ok=False`` with a short
    reason code, and no payload text is copied into the record.
    """
    samples: list[dict[str, object]] = []
    for index, event in enumerate(events):
        started_at_utc = _utc_now()
        started_ns = time.perf_counter_ns()
        result: object = None
        error: str | None = None
        try:
            result = action(index, event)
        except InstrumentationFailed as exc:
            error = exc.reason or "instrumentation_failed"
        except Exception as exc:  # noqa: BLE001 - code name only, never text
            error = type(exc).__name__
        finished_ns = time.perf_counter_ns()

        ok, failure_reason = (
            (False, error) if error is not None else _classify(result)
        )
        payload = event.get("payload")
        event_kind = (
            str(payload.get("hook_event_name") or "")
            if isinstance(payload, Mapping)
            else ""
        )
        samples.append({
            "index": index, "event_id": str(event.get("event_id") or ""),
            "event_kind": event_kind, "ok": ok,
            "failure_reason": failure_reason,
            "detail": _sanitized_detail(result),
            "started_at_utc": started_at_utc, "finished_at_utc": _utc_now(),
            "started_monotonic_ns": started_ns,
            "finished_monotonic_ns": finished_ns,
            "elapsed_ms": round((finished_ns - started_ns) / 1_000_000.0, 6),
        })
    return samples


def _mode_result(
    mode: str,
    samples: Sequence[Mapping[str, object]],
    *,
    semantic: Mapping[str, object],
    transport_family: str | None = None,
) -> dict[str, object]:
    successful = [float(s["elapsed_ms"]) for s in samples if s["ok"]]
    result: dict[str, object] = {
        "mode": mode,
        "boundary": COVERAGE[mode],
        "samples": list(samples),
        "stats": summarize_elapsed_ms(successful),
        "failure_count": sum(1 for sample in samples if not sample["ok"]),
        "semantic": dict(semantic),
    }
    if transport_family is not None:
        result["transport_family"] = transport_family
    return result


def run_direct(
    events: Sequence[Mapping[str, object]],
    workspace: Path,
    *,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> dict[str, object]:
    """Call the Claude adapter directly; no transport and no C31 store."""
    del timeout_ms
    provider, f6 = _FixedIntentProvider(), _FixedF6Verifier()
    binding = _binding(Path(workspace), provider, f6)
    bridge = ClaudeOnlineHookBridge(binding=binding)

    samples = measure_events(
        _clone_events(events),
        lambda index, event: bridge.handle_bound(binding, event),
    )
    return _mode_result(
        "direct", samples, semantic=_semantic_summary(provider, f6)
    )


def run_empty_collector(
    events: Sequence[Mapping[str, object]],
    workspace: Path,
    *,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> dict[str, object]:
    """Measure the real local pipe/socket round trip with an empty collector."""
    root = Path(workspace) / "empty-collector"
    root.mkdir(parents=True, exist_ok=True)
    listener = Listener(address_for(root), family=LOCAL_FAMILY)
    stop = threading.Event()

    def serve() -> None:
        while not stop.is_set():
            try:
                connection = listener.accept()
            except (OSError, EOFError):
                return
            try:
                _recv(connection)  # decode the frame, discard all content
                _send(
                    connection,
                    {"seq": 0, "body": dict(_EMPTY_BODY), "delivery_ids": []},
                )
            except Exception:  # noqa: BLE001 - one bad peer never stops it
                pass
            finally:
                with contextlib.suppress(OSError):
                    connection.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        samples = measure_events(
            _clone_events(events),
            lambda index, event: submit(
                root, HOST, event, timeout_ms=timeout_ms
            ),
        )
    finally:
        stop.set()
        with contextlib.suppress(Exception):  # noqa: BLE001 - best effort
            wake = Client(address_for(root), family=LOCAL_FAMILY)
            _send(wake, {"host": "", "event": {}})
            wake.poll(0.2)
            wake.close()
        with contextlib.suppress(Exception):  # noqa: BLE001 - best effort
            listener.close()
        thread.join(timeout=2.0)
    return _mode_result(
        "empty_collector",
        samples,
        semantic=_EMPTY_SEMANTIC,
        transport_family=LOCAL_FAMILY,
    )


def run_product_native_run(
    events: Sequence[Mapping[str, object]],
    workspace: Path,
    *,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> dict[str, object]:
    """Measure the same input through the real C32 NativeRun path."""
    workspace = Path(workspace)
    root = workspace / "product-native-run"
    root.mkdir(parents=True, exist_ok=True)
    provider, f6 = _FixedIntentProvider(), _FixedF6Verifier()
    binding = _binding(workspace, provider, f6)
    bridge = ClaudeOnlineHookBridge(binding=binding)
    run = NativeRun(
        root,
        {_session_key(binding): binding},
        session_dispatch=bridge.handle_bound,
        owner=OWNER,
    )
    run.start()
    try:
        samples = measure_events(
            _clone_events(events),
            lambda index, event: submit(
                root, HOST, event, timeout_ms=timeout_ms
            ),
        )
    finally:
        run.stop()
    return _mode_result(
        "product_native_run",
        samples,
        semantic=_semantic_summary(provider, f6),
        transport_family=LOCAL_FAMILY,
    )


def probe_unreachable_runner(
    workspace: Path, *, timeout_ms: int = 50
) -> dict[str, object]:
    """Submit once to a root with no runner; the fault must be recorded."""
    root = Path(workspace) / "unreachable-runner"
    root.mkdir(parents=True, exist_ok=True)
    event = {
        "event_id": "probe:fault:0",
        "kind": "hook",
        "session_id": SESSION_ID,
        "payload": {
            "hook_event_name": "PreToolUse",
            "session_id": SESSION_ID,
            "tool_use_id": "fault-call",
            "tool_name": "Read",
            "tool_input": {},
            "cwd": None,
        },
    }
    sample = measure_events(
        [event],
        lambda index, payload: submit(
            root, HOST, payload, timeout_ms=timeout_ms
        ),
    )[0]
    return {"probe": "unreachable_runner", **sample}


def _scenario_arrivals(scenario, count):
    """Build synthetic events for one open-loop arrival scenario."""
    if type(count) is not int or count <= 0:
        raise ValueError("count must be a positive int")
    if scenario == "single_session_burst":
        raw = synthetic_events(count, session_id=SESSION_ID)
        return [arrival_replay.Event(SESSION_ID, 0.0, e) for e in raw], (SESSION_ID,)
    if scenario == "two_sessions":
        per, session_ids = max(1, count // 2), (SESSION_ID, SESSION_ID_B)
        blocks = [synthetic_events(per, session_id=sid) for sid in session_ids]
        arrivals = [
            arrival_replay.Event(sid, 0.0, blocks[pos][item])
            for item in range(per) for pos, sid in enumerate(session_ids)
        ]
        return arrivals, session_ids
    raise ValueError(f"unknown scenario: {scenario}")


def summarize_open_loop(summary, outcomes, *, budget_ms):
    """Combine replay timing with receipt validation into one report."""
    results = list(summary.results)
    base = results[0].planned_arrival - results[0].offset if results else 0.0
    receipt_failures = not_completed = 0

    def rel(value):
        return None if value is None else round(value - base, 6)

    samples = []
    for result in results:
        outcome = outcomes.get(result.index)
        if result.completion is None:
            ok, reason = False, "not_completed"
            not_completed += 1
        elif result.error is not None:
            ok, reason = False, result.error
        elif outcome is None:
            ok, reason = False, "no_outcome"
        else:
            ok, reason = bool(outcome["ok"]), outcome["failure_reason"]
        if reason == "receipt_invalid":
            receipt_failures += 1
        samples.append({
            "index": result.index, "session": result.session,
            "planned_s": round(result.planned_arrival - base, 6),
            "actual_s": rel(result.actual_arrival),
            "start_s": rel(result.queue_start), "finish_s": rel(result.completion),
            "latency_ms": (None if result.latency is None
                           else round(result.latency * 1000.0, 6)),
            "over_budget": bool(result.over_budget), "ok": ok,
            "failure_reason": reason,
            "timestamp_source": result.timestamp_source,
        })
    latencies = [float(s["latency_ms"]) for s in samples
                 if s["ok"] and s["latency_ms"] is not None]
    return {
        "events": len(results), "synthetic": True,
        "budget_ms_diagnostic_only": budget_ms,
        "peak_outstanding": summary.peak_outstanding,
        "backlog_events": summary.backlog_events,
        "completed": summary.completed,
        "failure_count": sum(1 for s in samples if not s["ok"]),
        "receipt_failure_count": receipt_failures,
        "not_completed_count": not_completed,
        "over_budget_count": summary.over_budget,
        "latency_stats": summarize_elapsed_ms(latencies),
        "timestamp_sources": summary.by_source(), "samples": samples,
    }


def run_open_loop_scenario(
    scenario, events, workspace, *,
    budget_ms=DEFAULT_BUDGET_MS, timeout_ms=DEFAULT_TIMEOUT_MS,
):
    """Replay one synthetic arrival scenario through the real NativeRun path."""
    workspace = Path(workspace)
    root = workspace / "open-loop"
    root.mkdir(parents=True, exist_ok=True)
    arrivals, session_ids = _scenario_arrivals(scenario, events)
    provider, f6 = _FixedIntentProvider(), _FixedF6Verifier()
    bindings = {}
    for session_id in session_ids:
        binding = _binding(workspace / f"session-{session_id}", provider, f6,
                           session_id=session_id)
        bindings[_session_key(binding)] = binding
    bridge = ClaudeOnlineHookBridge(binding=next(iter(bindings.values())))
    run = NativeRun(
        root, bindings, session_dispatch=bridge.handle_bound, owner=OWNER
    )
    outcomes = {}
    index_of = {id(event): index for index, event in enumerate(arrivals)}

    def handler(event):
        receipt = submit(root, HOST, event.payload, timeout_ms=timeout_ms)
        ok, reason = _classify(receipt)
        outcomes[index_of[id(event)]] = {
            "ok": ok, "failure_reason": reason,
            "detail": _sanitized_detail(receipt),
        }
        return receipt

    run.start()
    try:
        summary = arrival_replay.ArrivalReplay(
            arrivals, handler, budget_ms / 1000.0
        ).run()
    finally:
        run.stop()
    result = summarize_open_loop(summary, outcomes, budget_ms=budget_ms)
    result.update({
        "scenario": scenario, "sessions": list(session_ids), "status": "ok",
        "semantic": _semantic_summary(provider, f6),
    })
    return result


def run_open_loop(
    *, events=DEFAULT_OPEN_LOOP_EVENTS, budget_ms=DEFAULT_BUDGET_MS,
    timeout_ms=DEFAULT_TIMEOUT_MS, workspace=None,
):
    """Run every synthetic arrival scenario; the budget is diagnostic only."""
    if type(events) is not int or events <= 0:
        raise ValueError("events must be a positive int")
    if (isinstance(budget_ms, bool) or not isinstance(budget_ms, (int, float))
            or not math.isfinite(budget_ms) or budget_ms < 0):
        raise ValueError("budget_ms must be a finite, non-negative number")

    def build(root):
        scenarios = {}
        for scenario in OPEN_LOOP_SCENARIOS:
            try:
                scenarios[scenario] = run_open_loop_scenario(
                    scenario, events, root / scenario,
                    budget_ms=budget_ms, timeout_ms=timeout_ms,
                )
            except Exception as exc:  # noqa: BLE001 - record type only
                scenarios[scenario] = {
                    "scenario": scenario, "status": "error",
                    "error": type(exc).__name__,
                }
        return {
            "probe": OPEN_LOOP_PROBE_NAME, "schema_version": SCHEMA_VERSION,
            "generated_at_utc": _utc_now(),
            "mode": "open_loop_arrival_replay", "synthetic": True,
            "claim_scope": OPEN_LOOP_CLAIM_SCOPE,
            "disclaimer": (
                "Synthetic open-loop arrival replay only; the budget is a "
                "diagnostic argument, NOT a frozen Agent wait budget."
            ),
            "config": {
                "events": events, "budget_ms_diagnostic_only": budget_ms,
                "timeout_ms": timeout_ms, "host": HOST, "arm": ARM_NAME,
                "local_transport": LOCAL_FAMILY,
                "semantic": "fixed_local_intent_and_f6_doubles",
                "scenarios": list(OPEN_LOOP_SCENARIOS),
            },
            "scenarios": scenarios,
        }

    if workspace is not None:
        root = Path(workspace)
        root.mkdir(parents=True, exist_ok=True)
        return build(root)
    with tempfile.TemporaryDirectory(
        prefix="rq4-open-loop-", ignore_cleanup_errors=True
    ) as temporary:
        return build(Path(temporary))


_RUNNERS = {
    "direct": (run_direct, "direct"),
    "empty_collector": (run_empty_collector, "empty"),
    "product_native_run": (run_product_native_run, "product"),
}


def _aggregate(rounds: Sequence[Mapping[str, object]]) -> dict[str, object]:
    aggregate: dict[str, object] = {}
    for mode in MODES:
        samples: list[Mapping[str, object]] = []
        for round_result in rounds:
            samples.extend(round_result["modes"][mode]["samples"])
        successful = [
            float(sample["elapsed_ms"]) for sample in samples if sample["ok"]
        ]
        aggregate[mode] = {
            "stats": summarize_elapsed_ms(successful),
            "failure_count": sum(1 for s in samples if not s["ok"]),
        }
    return aggregate


def _round_order(number: int) -> tuple[str, ...]:
    shift = (number - 1) % len(MODES)
    return MODES[shift:] + MODES[:shift]


def _warm_up(workspace: Path) -> None:
    """Touch the adapter, graph and fixed semantic code outside the timings."""
    warm_dir = workspace / "warmup"
    warm_dir.mkdir(parents=True, exist_ok=True)
    run_direct(synthetic_events(WARMUP_EVENTS), warm_dir)


def _run(config: ProbeConfig, workspace: Path) -> dict[str, object]:
    events = synthetic_events(config.events)
    _warm_up(workspace)
    rounds: list[dict[str, object]] = []
    for number in range(1, config.rounds + 1):
        round_ws = workspace / f"round-{number}"
        round_ws.mkdir(parents=True, exist_ok=True)
        started_at_utc = _utc_now()
        order = _round_order(number)
        modes: dict[str, object] = {}
        for mode in order:
            runner, subdir = _RUNNERS[mode]
            modes[mode] = runner(
                events, round_ws / subdir, timeout_ms=config.timeout_ms
            )
        fault = probe_unreachable_runner(
            round_ws / "fault", timeout_ms=min(50, config.timeout_ms)
        )
        rounds.append({
            "round": number, "started_at_utc": started_at_utc,
            "finished_at_utc": _utc_now(), "mode_order": list(order),
            "modes": modes, "faults": [fault],
        })
    return {
        "probe": PROBE_NAME,
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": _utc_now(),
        "claim_scope": CLAIM_SCOPE,
        "disclaimer": (
            "Synthetic local structural-overhead benchmark only; these "
            "numbers are NOT a real Agent wait budget. No real host, Agent, "
            "trajectory, network or semantic model was used."
        ),
        "coverage": dict(COVERAGE),
        "unmeasured": list(UNMEASURED),
        "config": {
            "events": config.events, "rounds": config.rounds,
            "timeout_ms": config.timeout_ms,
            "warmup": {"events": WARMUP_EVENTS, "mode": "direct",
                       "included_in_stats": False},
            "host": HOST, "arm": ARM_NAME, "version": VERSION,
            "local_transport": LOCAL_FAMILY,
            "semantic": "fixed_local_intent_and_f6_doubles",
            "config_digest": config.digest,
        },
        "rounds": rounds,
        "aggregate": _aggregate(rounds),
    }


def run_probe(
    *,
    events: int = DEFAULT_EVENTS,
    rounds: int = DEFAULT_ROUNDS,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
    workspace: Path | None = None,
) -> dict[str, object]:
    """Run one configuration for one or more rounds; no path enters the report."""
    config = ProbeConfig(events=events, rounds=rounds, timeout_ms=timeout_ms)
    if workspace is not None:
        root = Path(workspace)
        root.mkdir(parents=True, exist_ok=True)
        return _run(config, root)
    with tempfile.TemporaryDirectory(
        prefix="rq4-native-wait-probe-", ignore_cleanup_errors=True
    ) as temporary:
        return _run(config, Path(temporary))


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure synthetic local RQ4 native hook overhead; "
        "not a real Agent wait budget."
    )
    parser.add_argument("--events", type=int, default=DEFAULT_EVENTS)
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS)
    parser.add_argument("--timeout-ms", type=int, default=DEFAULT_TIMEOUT_MS)
    parser.add_argument(
        "--open-loop", action="store_true",
        help="run synthetic open-loop arrival scenarios through NativeRun",
    )
    parser.add_argument(
        "--budget-ms", type=float, default=DEFAULT_BUDGET_MS,
        help="diagnostic only; NOT a frozen Agent wait budget",
    )
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        if args.open_loop:
            report = run_open_loop(
                events=args.events, budget_ms=args.budget_ms,
                timeout_ms=args.timeout_ms,
            )
        else:
            report = run_probe(
                events=args.events, rounds=args.rounds,
                timeout_ms=args.timeout_ms,
            )
    except Exception as exc:  # noqa: BLE001 - report a code, never payload
        detail = json.dumps({"probe": PROBE_NAME, "error": type(exc).__name__})
        sys.stderr.write(detail + "\n")
        return 1
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
