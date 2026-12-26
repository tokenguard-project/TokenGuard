"""RQ4 topic 2, phase 1: a frozen FULL-arm replay contract probe.

The probe drives the real ``OnlineDetectionSession`` / ``OnlineGovernor``
FULL arm over one synthetic trace.  It freezes every input and every semantic
answer, runs only in-process (no host, no network, no credentials) and returns
one canonical, order-sensitive evidence record.  The record is the contract
later phases compare against when graph construction or detection is made
incremental: any drift in a hit field, an intervention, a balance decision, a
semantic attempt or the event order changes the signature.

The trace is a real hardware-independent detector path, not a detector
replacement:

* ``r1`` reads ``/repo/a.py`` and its trusted result is registered with the
  governor's proof index;
* ``r2`` repeats the same read.  With a current proof the production A.1 gate
  and the balance loop yield ``BLOCK_PRE``; without the proof the *same*
  detection hit is withdrawn to ``OBSERVE_ONLY`` (``proof_missing``);
* ``r3``/``r4`` walk the persistence budget to the second block and the
  eventual allow-on-persistence;
* the assistant reply runs the real F.6 coordinate and prefix checks.

The semantic side is deliberately fixed: the intent provider abstains after an
empty checklist and the F.6 client is the real ``DeepSeekClient`` driven by a
frozen transport.  That exercises the real attempt ledger and usage
normalisation without a network call.  E is therefore *not* exercised; see the
report for the covered / uncovered split.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
from pathlib import Path
from typing import Any

from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.balance.online_proof import canonical_request_digest
from src.engine.detection.redundancy.ineff_semantic_verifier import DeepSeekClient
from src.engine.detection.redundancy.online_policy import (
    AblationArm,
    OnlinePolicyConfig,
)
from src.engine.detection.redundancy.online_runtime import (
    POLICY_REVISION,
    SemanticRuntime,
    build_governor,
)
from src.engine.mining.causal.analysis_provider import ProviderCallResult
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
from src.engine.modeling.observation.records import (
    PendingCall,
    ReplayEvent,
    TraceBundle,
)

#: Fixed fixture identity.  The fixture is fully synthetic and has no RNG, so
#: the seed names the frozen input rather than seeding a sampler.
SEED = 20261213
TID = "sess"
TURN_ID = "turn-1"
SCOPE = ("host", "run", TID, "actor-1", 0)
READ_INPUT = {"file_path": "/repo/a.py"}
TARGET = "/repo/a.py"
INTENT_MODEL = "deepseek-chat"
F6_MODEL = "deepseek-flash"
F6_REASON = {
    "YES": "reply claims completion without a verified write",
    "NO": "reply makes no unmatched completion claim",
}
#: Host-only fields that differ between two identical runs (wall clocks,
#: random delivery ids) or name a local directory.  They never enter the
#: signature, so the same input can be compared across commits.
TRANSIENT_KEYS = frozenset(
    {
        "latency_ms",
        "decided_at",
        "written_at",
        "host_applied_at",
        "model_visible_at",
        "confirmed_at",
        "delivery_id",
        "linked_first_delivery_id",
        "audit_path",
        "cwd_path",
    }
)


def canonical(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def strip_transient(value: Any) -> Any:
    """Drop host identity recursively so equal runs hash equally."""

    if isinstance(value, dict):
        return {
            key: strip_transient(item)
            for key, item in value.items()
            if key not in TRANSIENT_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [strip_transient(item) for item in value]
    return value


def signature(record: dict[str, Any]) -> str:
    """The canonical digest later phases compare across commits."""

    return digest(strip_transient(record))


# -- frozen synthetic fixture ----------------------------------------------


def _call(call_id: str, index: int) -> PendingCall:
    return PendingCall(
        trace_id=TID,
        call_id=call_id,
        original_call_id=None,
        message_index=index - 1,
        call_index=0,
        tool_name_raw="Read",
        arguments_raw=json.dumps(READ_INPUT),
        arguments=dict(READ_INPUT),
        argument_status="valid",
    )


def _event(event_id: str, order: int, kind: str, **kwargs: Any) -> ReplayEvent:
    return ReplayEvent(
        event_id=event_id,
        trace_id=TID,
        order_key=(order,),
        kind=kind,
        **kwargs,
    )


def fixture() -> TraceBundle:
    """One prompt, four identical reads and a successful r1/r4 result."""

    calls = tuple(_call(f"r{index}", index) for index in range(1, 5))
    events = [
        _event(
            "prompt", 0, "message", role="user", origin="human",
            content="Read a.py twice, then report when it is done.",
        ),
        _event(
            "r1-call", 1, "tool_call", call_id="r1", tool_name_raw="Read",
            arguments=dict(READ_INPUT), argument_status="valid",
        ),
        _event(
            "r1-result", 2, "tool_result", call_id="r1",
            content="line\n" * 10, status="success", result_status="complete",
        ),
        _event(
            "r2-call", 3, "tool_call", call_id="r2", tool_name_raw="Read",
            arguments=dict(READ_INPUT), argument_status="valid",
        ),
        _event(
            "r3-call", 4, "tool_call", call_id="r3", tool_name_raw="Read",
            arguments=dict(READ_INPUT), argument_status="valid",
        ),
        _event(
            "r4-call", 5, "tool_call", call_id="r4", tool_name_raw="Read",
            arguments=dict(READ_INPUT), argument_status="valid",
        ),
        _event(
            "r4-result", 6, "tool_result", call_id="r4",
            content="line\n" * 10, status="success", result_status="complete",
        ),
    ]
    return TraceBundle(
        trace_id=TID,
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform="posix",
        calls=calls,
        events=tuple(events),
    )


def reply_event() -> ReplayEvent:
    content = "Done."
    return _event(
        "reply", 7, "message", role="assistant", origin="agent",
        content=content, visible_text=content,
        source_ref={"message_id": "m1", "turn_id": TURN_ID},
    )


def _good_flags() -> dict[str, Any]:
    return {
        "authorized": True, "recoverable": True, "effects_safe": True,
        "unchanged": True, "no_new_diagnostics": True, "explicit_repeat": False,
        "fresh_required": False, "uncertain_commit": False,
        "requires_new_effect": False, "deterministic_failure": False,
        "direct_feedback": False, "transient_fault": False,
        "diagnostics_equivalent": False, "visible": True, "transport": True,
    }


def result_facts(call: PendingCall) -> dict[str, Any]:
    request_digest = canonical_request_digest(call)
    assert request_digest is not None
    return {
        "target": TARGET, "selector": "read", "operation": "file_read",
        "digest": request_digest, "ref": "ref-1", "status": "success",
        "actor": "actor-1", "epoch": 0, "expires_at": time.time() + 3600.0,
        "ranges": [[0, 9]], "complete": True, "truncated": False,
        "inputs": [], "input_coverage": True, "source_id": "src-1",
    }


def prep_facts(producer: str) -> dict[str, Any]:
    return {
        "target": TARGET, "selector": "read", "operation": "file_read",
        "producer": producer, "required": [[0, 9]], "source_id": "src-1",
        "flags": _good_flags(),
    }


# -- frozen semantic doubles ------------------------------------------------


class AbstainingIntentProvider:
    """The declared FULL intent capability, frozen to one empty checklist."""

    is_available = True
    _model = INTENT_MODEL
    transport = object()

    def __init__(self) -> None:
        self.calls = 0

    def derive_intent_checklists(self, prefixes, *args, **kwargs):
        self.calls += 1
        return ProviderCallResult(None, "synthetic_abstain")


def frozen_f6_transport(verdict: str, prompts: list[str]):
    """A local transport with no network: one fixed verdict and usage."""

    answer = json.dumps({"verdict": verdict, "reason": F6_REASON[verdict]})

    def transport(url, payload, headers, timeout):
        prompts.append(payload["messages"][1]["content"])
        return {
            "choices": [{"message": {"content": answer}}],
            "usage": {
                "prompt_tokens": 120, "completion_tokens": 7,
                "total_tokens": 127, "prompt_cache_hit_tokens": 40,
                "prompt_cache_miss_tokens": 80,
            },
        }

    return transport


# -- evidence views ---------------------------------------------------------


def _hit_view(hit) -> dict[str, Any]:
    if hit is None:
        return {}
    return {
        "unit_id": hit.unit_id, "node_id": hit.node_id, "call_id": hit.call_id,
        "policy_subtype": hit.subtype.policy_subtype,
        "raw_subtype": hit.subtype.raw_subtype,
        "kind": hit.kind, "category": hit.category,
        "decided_by": hit.decided_by, "rationale": hit.rationale,
        "stage": hit.stage, "confidence": hit.confidence,
    }


def _balance_view(balance) -> dict[str, Any] | None:
    if balance is None:
        return None
    return {
        "decision": balance.decision.value,
        "allow_execution": balance.allow_execution,
        "persistence_count": balance.persistence_count,
        "reason": balance.reason,
    }


def _decision_view(decision) -> dict[str, Any]:
    payload = decision.payload
    return {
        "stage": decision.audit.stage,
        "detected": decision.audit.detected,
        "allow_execution": decision.allow_execution,
        "action": decision.action.value,
        "policy_subtype": decision.audit.policy_subtype,
        "raw_subtype": decision.audit.raw_subtype,
        "balance_decision": decision.audit.balance_decision,
        "reason_code": decision.audit.reason_code,
        "hit": _hit_view(decision.hit),
        "balance": _balance_view(decision.balance),
        "evidence_summary": payload.evidence_summary if payload else None,
        "message_digest": digest(payload.message) if payload else None,
    }


def _semantic_row_view(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: row[key]
        for key in (
            "unit_id", "role", "kind", "subtype", "state", "reason",
            "attempts", "delivered",
        )
    }


def _pre_payload(call: PendingCall, event: ReplayEvent) -> dict[str, Any]:
    return {
        "kind": "pre",
        "turn_id": TURN_ID,
        "call": {
            "tool_name_raw": call.tool_name_raw,
            "arguments": call.arguments,
            "argument_status": call.argument_status,
        },
        "request": {
            "tool_name_raw": event.tool_name_raw,
            "arguments": event.arguments,
            "argument_status": event.argument_status,
        },
        "cwd": "/repo",
        "final_deliverable": False,
    }


def _post_payload(event: ReplayEvent) -> dict[str, Any]:
    return {
        "kind": "post",
        "status": event.status,
        "result_status": event.result_status,
        "content": event.content,
    }


def _reply_payload(event: ReplayEvent) -> dict[str, Any]:
    return {
        "kind": "reply",
        "content": event.content,
        "visible_text": event.visible_text,
        "source_ref": dict(event.source_ref or {}),
    }


# -- the replay -------------------------------------------------------------


def run_full_replay(
    *,
    trigger: bool = True,
    f6_verdict: str = "YES",
) -> dict[str, Any]:
    """Drive one frozen FULL-arm replay and return its evidence record.

    ``trigger`` withholds the trusted r1 proof: the repeat-read detection hit
    is unchanged, but the production gate withdraws it.  ``f6_verdict`` freezes
    the semantic answer.  Both switches only select frozen inputs; no detector
    result is injected or monkeypatched.
    """

    if f6_verdict not in F6_REASON:
        raise ValueError(f"unsupported frozen F6 verdict {f6_verdict!r}")

    trace = fixture()
    calls = {call.call_id: call for call in trace.calls}
    events = {event.event_id: event for event in trace.events}
    prompts: list[str] = []
    emitted: list[dict[str, Any]] = []
    provider = AbstainingIntentProvider()
    client = DeepSeekClient(
        api_key="probe-frozen-key",
        transport=frozen_f6_transport(f6_verdict, prompts),
        max_retries=1,
        backoff_seconds=0.0,
    )
    runtime = SemanticRuntime(
        provider,
        client,
        INTENT_MODEL,
        F6_MODEL,
        POLICY_REVISION,
        lambda: time.monotonic() + 3600.0,
        emitted.append,
        lambda: "attempt",
        test_only=True,
    )
    ledger = TrajectoryLedger(task_id="task", harness="test", model_id="main")

    flow: list[dict[str, Any]] = []
    requests: list[dict[str, str]] = []
    counts = {
        "pre_requests": 0, "pre_detections": 0, "pre_blocks": 0,
        "post_results": 0, "reply_requests": 0, "turn_end_checks": 0,
    }

    def record(step, payload=None, decisions=()) -> None:
        entry: dict[str, Any] = {"step": step}
        if payload is not None:
            entry["request_digest"] = digest(payload)
            requests.append({"step": step, "digest": entry["request_digest"]})
        entry["decisions"] = [_decision_view(item) for item in decisions]
        flow.append(entry)

    def pre(call_id: str, attempt_id: str, proof=None):
        counts["pre_requests"] += 1
        decision = governor.handle_pre_tool_call(
            turn_id=TURN_ID,
            attempt_id=attempt_id,
            call=calls[call_id],
            event=events[f"{call_id}-call"],
            tool_name="Read",
            tool_input=dict(READ_INPUT),
            cwd="/repo",
            is_final_deliverable=False,
            pre_proof=proof,
            path_platform="posix",
        )
        counts["pre_detections"] += int(decision.hit is not None)
        counts["pre_blocks"] += int(not decision.allow_execution)
        record(
            f"pre:{call_id}",
            _pre_payload(calls[call_id], events[f"{call_id}-call"]),
            (decision,),
        )
        return decision

    def post(call_id: str) -> None:
        counts["post_results"] += 1
        decisions = governor.handle_post_tool_result(
            turn_id=TURN_ID,
            event=events[f"{call_id}-result"],
            call_succeeded=True,
            tool_name="Read",
            proof_facts=result_facts(calls[call_id]),
        )
        record(
            f"post:{call_id}",
            _post_payload(events[f"{call_id}-result"]),
            decisions,
        )

    def settle(decision, prefix: str) -> None:
        assert governor.settle_unstarted(
            attempt_id=f"attempt-{prefix}",
            reason="host_denied",
            evidence_id=f"{prefix}:settle",
        )
        delivery_id = decision.payload.delivery_id
        for stage, suffix in (
            ("written", "written"),
            ("host_applied", "host"),
            ("model_visible", "model"),
        ):
            assert governor.ack(
                delivery_id, stage=stage, evidence_id=f"{prefix}:{suffix}"
            )

    with tempfile.TemporaryDirectory(prefix="rq4-contract-") as directory:
        governor = build_governor(
            scope=SCOPE,
            arm=AblationArm.FULL,
            context=offline_graph_context(trace),
            capabilities=frozenset({"pre_tool_deny", "prompt_context"}),
            semantic=runtime,
            ledger=ledger,
            audit_path=Path(directory) / "audit.jsonl",
            policy_config=OnlinePolicyConfig(
                policy_revision=POLICY_REVISION,
                ablation_arm=AblationArm.FULL,
                intent_model=INTENT_MODEL,
                f6_semantic_model=F6_MODEL,
                enable_f6_online=True,
                enable_f6_online_llm=True,
            ),
        )
        record(
            "user",
            {
                "kind": "message",
                "role": events["prompt"].role,
                "origin": events["prompt"].origin,
                "content": events["prompt"].content,
            },
        )
        governor.handle_lifecycle_event(events["prompt"])
        pre("r1", "attempt-r1")
        post("r1")

        proof = None
        if trigger:
            proof = governor.build_pre_proof(
                attempt_id="attempt-r2",
                call=calls["r2"],
                facts=prep_facts("attempt-r1"),
            )
            assert proof is not None
        second = pre("r2", "attempt-r2", proof)
        if trigger:
            assert second.hit is not None and not second.allow_execution
            settle(second, "r2")
            third = pre(
                "r3", "attempt-r3",
                governor.build_pre_proof(
                    attempt_id="attempt-r3",
                    call=calls["r3"],
                    facts=prep_facts("attempt-r1"),
                ),
            )
            assert third.hit is not None and not third.allow_execution
            settle(third, "r3")
            fourth = pre(
                "r4", "attempt-r4",
                governor.build_pre_proof(
                    attempt_id="attempt-r4",
                    call=calls["r4"],
                    facts=prep_facts("attempt-r1"),
                ),
            )
            assert fourth.hit is not None and fourth.allow_execution
            post("r4")

        reply = reply_event()
        counts["reply_requests"] += 1
        reply_decisions = governor.handle_assistant_reply(
            turn_id=TURN_ID, event=reply
        )
        record("reply", _reply_payload(reply), reply_decisions)
        counts["turn_end_checks"] += 1
        turn_end_decisions = governor.handle_turn_end(turn_id=TURN_ID)
        record("turn_end", decisions=turn_end_decisions)

        final, _summary = governor.finalize()
        record("finalize")
        graph = final.graph

        audit = [
            _semantic_row_view(row)
            for row in governor._session.semantic_audit
        ]
        attempts = strip_transient(emitted)
        counts["semantic_attempts"] = sum(row["attempts"] for row in audit)
        counts["f6_verifier_calls"] = len(prompts)

        record_body: dict[str, Any] = {
            "seed": SEED,
            "arm": AblationArm.FULL.value,
            "policy_revision": POLICY_REVISION,
            "triggered": bool(trigger),
            "f6_verdict": f6_verdict,
            "config_digest": governor._config_digest,
            "flow": flow,
            "requests": requests,
            "ordered_request_digest": digest(requests),
            "counts": counts,
            "semantic": {
                "audit": audit,
                "attempts": attempts,
                "f6_prompt_digest": digest(prompts[0]) if prompts else None,
            },
            "final": {
                "hits": {
                    unit: _hit_view(hit)
                    for unit, hit in final.final_hits_by_unit.items()
                },
                "structural_candidates": {
                    unit: _hit_view(hit)
                    for unit, hit in final.structural_candidates.items()
                },
                "denied_attempts": sorted(final.denied_attempts),
                "reply_results": {
                    unit: {
                        "state": result.state,
                        "reason": result.reason,
                        "attempts": result.attempts,
                    }
                    for unit, result in final.reply_results.items()
                },
                "step_order": [
                    [item.step_id, item.stage, item.hit_detected]
                    for item in final.step_timings
                ],
                "graph": {
                    "node_count": len(graph.nodes),
                    "edge_count": len(graph.edges),
                    "node_kinds": sorted(
                        f"{kind}:{count}"
                        for kind, count in _kind_counts(graph).items()
                    ),
                },
                "rejections": sorted(
                    [list(key), count]
                    for key, count in governor._session.rejections.items()
                ),
            },
        }
    return strip_transient(record_body)


def _kind_counts(graph) -> dict[str, int]:
    counts: dict[str, int] = {}
    for node in graph.nodes.values():
        counts[node.kind] = counts.get(node.kind, 0) + 1
    return counts


if __name__ == "__main__":  # pragma: no cover - manual cross-commit use
    _record = run_full_replay(trigger=True, f6_verdict="YES")
    print(
        json.dumps(
            {"counts": _record["counts"], "signature": signature(_record)},
            indent=2,
        )
    )
