"""Self-contained, zero-external-dependency Third-Party Evaluation Demo.

Runs entirely offline with zero API keys and zero machine-specific paths:
1. Offline redundancy detection & metrics breakdown on ``sample_trace.json``
   via ``OnlineDetectionSession`` + ``RQ1Detector(mode="structure-only")``.
2. Live online governance simulation via ``OnlineGovernor`` demonstrating:
   - repeat-read blocking (``BLOCK_PRE`` / ``allow_execution=False``),
   - write invalidation after both ``Edit`` and ``Bash`` ``sed -i`` so post-write
     reads are safely allowed, and
   - estimated redundant token and USD cost savings summary in JSON.

Usage::

    python -B tools/eval_demo/run_demo.py
    python -B tools/eval_demo/run_demo.py --json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.engine.agent_adapters.offline import offline_graph_context  # noqa: E402
from src.engine.balance.online_proof import canonical_request_digest  # noqa: E402
from src.engine.detection.redundancy.online_engine import (  # noqa: E402
    OnlineDetectionSession,
)
from src.engine.detection.redundancy.online_governor import (  # noqa: E402
    OnlineGovernor,
)
from src.engine.detection.redundancy.online_policy import (  # noqa: E402
    AblationArm,
    OnlinePolicyConfig,
)
from src.engine.detection.redundancy.request_detection import (  # noqa: E402
    RQ1Detector,
)
from src.engine.evaluation.units import (  # noqa: E402
    agent_message_indices,
    model_message_id,
)
from src.engine.modeling.observation.records import (  # noqa: E402
    PendingCall,
    ReplayEvent,
    TraceBundle,
)

DEFAULT_FIXTURE_PATH = Path(__file__).resolve().with_name("sample_trace.json")
_DEMO_ACTOR = "demo-actor"
_DEMO_SCOPE = ("claude", "demo-run", "demo-ratelimit-session-001", _DEMO_ACTOR, 0)
_DEMO_CAPABILITIES = frozenset({"pre_tool_deny", "prompt_context"})


def load_demo_fixture(fixture_path: Path = DEFAULT_FIXTURE_PATH) -> dict[str, Any]:
    """Load the anonymized synthetic trace fixture."""
    data = json.loads(Path(fixture_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
        raise ValueError(f"invalid_demo_fixture: {fixture_path}")
    return data


def _build_trace_bundle(fixture: dict[str, Any]) -> tuple[
    TraceBundle,
    dict[str, PendingCall],
    dict[str, ReplayEvent],
    dict[str, ReplayEvent],
    ReplayEvent,
]:
    trace_id = str(fixture["trace_id"])
    workspace_root = str(fixture.get("workspace_root") or "/demo/repo")
    turns = fixture.get("turns") or []
    user_prompt = (
        str(turns[0].get("user_prompt"))
        if turns and isinstance(turns[0], dict)
        else "Fix bug and verify tests."
    )

    prompt_event = ReplayEvent(
        trace_id=trace_id,
        event_id="prompt-1",
        order_key=(0,),
        kind="message",
        role="user",
        origin="human",
        content=user_prompt,
    )

    calls: list[PendingCall] = []
    events: list[ReplayEvent] = [prompt_event]
    call_by_id: dict[str, PendingCall] = {}
    pre_event_by_id: dict[str, ReplayEvent] = {}
    post_event_by_id: dict[str, ReplayEvent] = {}

    order = 1
    for idx, step in enumerate(fixture["steps"]):
        cid = str(step["call_id"])
        tool_name = str(step["tool_name"])
        arguments = dict(step.get("arguments") or {})
        call = PendingCall(
            trace_id=trace_id,
            call_id=cid,
            original_call_id=None,
            message_index=idx,
            call_index=0,
            tool_name_raw=tool_name,
            arguments_raw=json.dumps(arguments, sort_keys=True),
            arguments=arguments,
            argument_status="valid",
        )
        calls.append(call)
        call_by_id[cid] = call

        pre_ev = ReplayEvent(
            trace_id=trace_id,
            event_id=f"{cid}-call",
            order_key=(order,),
            kind="tool_call",
            call_id=cid,
            tool_name_raw=tool_name,
            arguments=arguments,
            argument_status="valid",
        )
        order += 1
        post_ev = ReplayEvent(
            trace_id=trace_id,
            event_id=f"{cid}-result",
            order_key=(order,),
            kind="tool_result",
            call_id=cid,
            content=str(step.get("output") or ""),
            status=str(step.get("status") or "success"),
            result_status=str(step.get("result_status") or "complete"),
        )
        order += 1

        events.extend((pre_ev, post_ev))
        pre_event_by_id[cid] = pre_ev
        post_event_by_id[cid] = post_ev

    trace = TraceBundle(
        trace_id=trace_id,
        source="github",
        channel="eval-demo",
        dialect="entire-claude",
        cwd=workspace_root,
        path_platform="posix",
        calls=tuple(calls),
        events=tuple(events),
    )
    return trace, call_by_id, pre_event_by_id, post_event_by_id, prompt_event


def _message_units(trace: TraceBundle) -> dict[str, str]:
    return {
        event_id: model_message_id(trace.trace_id, index)
        for event_id, index in agent_message_indices(
            trace, strict=False
        ).items()
    }


def _trusted_read_flags() -> dict[str, bool]:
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


def _read_result_facts(
    call: PendingCall,
    target_path: str,
    output_text: str,
    *,
    source_id: str,
    ref: str,
) -> dict[str, Any]:
    digest = canonical_request_digest(call)
    line_count = max(1, len(output_text.splitlines()))
    return {
        "target": target_path,
        "selector": "read",
        "operation": "file_read",
        "digest": digest,
        "ref": ref,
        "status": "success",
        "actor": _DEMO_ACTOR,
        "epoch": 0,
        "expires_at": time.time() + 3600.0,
        "ranges": [[0, line_count - 1]],
        "complete": True,
        "truncated": False,
        "inputs": [],
        "input_coverage": True,
        "source_id": source_id,
    }


def _read_prep_facts(
    producer_attempt: str,
    target_path: str,
    line_count: int,
    *,
    source_id: str,
) -> dict[str, Any]:
    return {
        "target": target_path,
        "selector": "read",
        "operation": "file_read",
        "producer": producer_attempt,
        "required": [[0, max(0, line_count - 1)]],
        "source_id": source_id,
        "flags": _trusted_read_flags(),
    }


def _subtype_str(subtype: Any) -> str:
    if subtype is None:
        return ""
    policy_sub = getattr(subtype, "policy_subtype", None)
    if policy_sub is not None:
        return str(policy_sub)
    val = getattr(subtype, "value", None)
    return str(val) if val is not None else str(subtype)


def run_offline_detection(fixture: dict[str, Any]) -> dict[str, Any]:
    """Run structure-only offline redundancy detection on the full session trace."""
    trace, call_by_id, pre_by_id, post_by_id, prompt_ev = _build_trace_bundle(fixture)
    policy = OnlinePolicyConfig(
        ablation_arm=AblationArm.FULL,
        enable_f6_online_llm=False,
    )
    session = OnlineDetectionSession(
        offline_graph_context(trace),
        session_id=trace.trace_id,
        policy=policy,
        detector=RQ1Detector(mode="structure-only"),
        message_units=_message_units(trace),
    )
    session.on_lifecycle_event(prompt_ev)

    hits_out: list[dict[str, Any]] = []
    subtype_counts: Counter[str] = Counter()
    redundant_call_ids: set[str] = set()
    step_tokens = {
        str(step["call_id"]): int(step.get("estimated_tokens") or 0)
        for step in fixture["steps"]
    }

    for step in fixture["steps"]:
        cid = str(step["call_id"])
        pre_res = session.predict_pre_tool(call_by_id[cid], pre_by_id[cid])
        if pre_res.hit is not None:
            hit = pre_res.hit
            subtype_key = _subtype_str(hit.subtype)
            subtype_counts[subtype_key] += 1
            redundant_call_ids.add(cid)
            hits_out.append(
                {
                    "stage": "pre",
                    "call_id": cid,
                    "tool_name": step["tool_name"],
                    "subtype": subtype_key,
                    "kind": hit.kind,
                    "decided_by": hit.decided_by,
                    "rationale": hit.rationale,
                }
            )
        session.commit_tool_call(call_by_id[cid], pre_by_id[cid])
        delta = session.on_post_tool_result(post_by_id[cid])
        for hit in delta.added:
            subtype_key = _subtype_str(hit.subtype)
            subtype_counts[subtype_key] += 1
            redundant_call_ids.add(cid)
            hits_out.append(
                {
                    "stage": "post",
                    "call_id": cid,
                    "tool_name": step["tool_name"],
                    "subtype": subtype_key,
                    "kind": hit.kind,
                    "decided_by": hit.decided_by,
                    "rationale": hit.rationale,
                }
            )

    total_tokens = sum(step_tokens.values())
    redundant_tokens = sum(step_tokens[cid] for cid in redundant_call_ids)
    return {
        "trace_id": trace.trace_id,
        "total_tool_calls": len(fixture["steps"]),
        "redundant_call_ids": sorted(redundant_call_ids),
        "redundant_call_count": len(redundant_call_ids),
        "total_hits": len(hits_out),
        "subtype_counts": dict(sorted(subtype_counts.items())),
        "baseline_estimated_tokens": total_tokens,
        "detected_redundant_tokens": redundant_tokens,
        "detected_redundancy_rate_pct": round(
            (100.0 * redundant_tokens / total_tokens) if total_tokens else 0.0, 2
        ),
        "hits": hits_out,
    }


def run_online_governance_simulation(fixture: dict[str, Any]) -> dict[str, Any]:
    """Replay the session through OnlineGovernor with repeat-read blocking & write invalidation."""
    trace, call_by_id, pre_by_id, post_by_id, prompt_ev = _build_trace_bundle(fixture)
    workspace_root = str(fixture.get("workspace_root") or "/demo/repo")
    policy = OnlinePolicyConfig(
        ablation_arm=AblationArm.FULL,
        enable_f6_online_llm=False,
    )
    session = OnlineDetectionSession(
        offline_graph_context(trace),
        session_id=trace.trace_id,
        policy=policy,
        detector=RQ1Detector(mode="structure-only"),
        message_units=_message_units(trace),
    )
    governor = OnlineGovernor(
        session,
        policy=policy,
        host_capabilities=_DEMO_CAPABILITIES,
        scope=_DEMO_SCOPE,
    )
    governor.handle_lifecycle_event(prompt_ev)

    # Track the latest read producer per file path (and let OnlineGovernor itself
    # verify freshness and reject invalidated proofs after Edit / sed -i!).
    latest_read_by_target: dict[str, tuple[str, int, str]] = {}
    step_decisions: list[dict[str, Any]] = []
    blocked_call_ids: list[str] = []
    saved_tokens = 0
    baseline_tokens = 0

    for step in fixture["steps"]:
        cid = str(step["call_id"])
        turn_id = str(step.get("turn_id") or "turn-1")
        tool_name = str(step["tool_name"])
        arguments = dict(step.get("arguments") or {})
        target_path = step.get("target_path")
        mutated_paths = list(step.get("mutated_paths") or [])
        est_tokens = int(step.get("estimated_tokens") or 0)
        baseline_tokens += est_tokens
        attempt_id = f"attempt-{cid}"
        call = call_by_id[cid]

        pre_proof = None
        prior_producer = None
        stale_proof_rejected = False
        if tool_name == "Read" and isinstance(target_path, str):
            prev = latest_read_by_target.get(target_path)
            if prev is not None:
                prior_producer, prev_lines, prev_source_id = prev
                pre_proof = governor.build_pre_proof(
                    attempt_id=attempt_id,
                    call=call,
                    facts=_read_prep_facts(
                        prior_producer,
                        target_path,
                        prev_lines,
                        source_id=prev_source_id,
                    ),
                )
                if pre_proof is None:
                    stale_proof_rejected = True

        decision = governor.handle_pre_tool_call(
            turn_id=turn_id,
            attempt_id=attempt_id,
            call=call,
            event=pre_by_id[cid],
            tool_name=tool_name,
            tool_input=arguments,
            cwd=workspace_root,
            is_final_deliverable=False,
            pre_proof=pre_proof,
            path_platform="posix",
        )

        allowed = bool(decision.allow_execution)
        action_name = decision.action.value
        hit_subtype = (
            _subtype_str(decision.hit.subtype) if decision.hit is not None else None
        )

        if not allowed:
            blocked_call_ids.append(cid)
            saved_tokens += est_tokens
            delivery_id = (
                decision.audit.delivery_id if decision.audit is not None else None
            )
            if delivery_id:
                governor.mark_written(delivery_id)
                governor.mark_confirmed(delivery_id)
            governor.settle_unstarted(
                attempt_id=attempt_id,
                evidence_id=f"unstarted-{cid}",
                reason="host_denied",
            )
        else:
            output_text = str(step.get("output") or "")
            proof_facts = None
            if tool_name == "Read" and isinstance(target_path, str):
                source_id = f"src-{cid}"
                proof_facts = _read_result_facts(
                    call,
                    target_path,
                    output_text,
                    source_id=source_id,
                    ref=f"ref-{cid}",
                )
                latest_read_by_target[target_path] = (
                    attempt_id,
                    max(1, len(output_text.splitlines())),
                    source_id,
                )
            governor.handle_post_tool_result(
                turn_id=turn_id,
                event=post_by_id[cid],
                mutated_paths=mutated_paths or None,
                call_succeeded=(str(step.get("status") or "success") == "success"),
                tool_name=tool_name,
                tool_input=arguments,
                cwd=workspace_root,
                path_platform="posix",
                proof_facts=proof_facts,
            )

        step_decisions.append(
            {
                "step_index": int(step["step_index"]),
                "call_id": cid,
                "tool_name": tool_name,
                "target_path": target_path,
                "mutated_paths": mutated_paths,
                "allow_execution": allowed,
                "action": action_name,
                "hit_subtype": hit_subtype,
                "prior_producer": prior_producer,
                "stale_proof_rejected_after_write": stale_proof_rejected,
                "estimated_tokens": est_tokens,
                "tokens_saved": 0 if allowed else est_tokens,
            }
        )

    pricing = fixture.get("pricing_ds_peak_usd_per_1m") or {}
    input_rate = float(pricing.get("input_per_1m", 0.30))
    saved_usd = round((saved_tokens / 1_000_000.0) * input_rate, 6)
    savings_pct = round(
        (100.0 * saved_tokens / baseline_tokens) if baseline_tokens else 0.0, 2
    )

    by_id = {row["call_id"]: row for row in step_decisions}
    return {
        "trace_id": trace.trace_id,
        "ablation_arm": AblationArm.FULL.value,
        "steps": step_decisions,
        "blocked_call_ids": blocked_call_ids,
        "blocked_call_count": len(blocked_call_ids),
        "verifications": {
            "repeat_read_blocked_before_edit": not by_id["c2"]["allow_execution"],
            "edit_invalidated_read_allowed": (
                by_id["c4"]["allow_execution"]
                and by_id["c4"]["stale_proof_rejected_after_write"]
            ),
            "sed_i_invalidated_read_allowed": (
                by_id["c6"]["allow_execution"]
                and by_id["c6"]["stale_proof_rejected_after_write"]
            ),
            "repeat_read_blocked_after_sed_i": not by_id["c7"]["allow_execution"],
        },
        "estimated_savings": {
            "baseline_tokens": baseline_tokens,
            "governed_tokens": baseline_tokens - saved_tokens,
            "saved_tokens": saved_tokens,
            "savings_pct": savings_pct,
            "pricing_schedule": "ds_peak",
            "estimated_input_usd_saved": saved_usd,
        },
    }


def run_demo(fixture_path: Path = DEFAULT_FIXTURE_PATH) -> dict[str, Any]:
    """Execute both offline detection and online governance demos and return JSON report."""
    fixture = load_demo_fixture(fixture_path)
    offline = run_offline_detection(fixture)
    online = run_online_governance_simulation(fixture)
    return {
        "demo_version": "tokenguard-eval-demo-v1",
        "fixture": str(Path(fixture_path).name),
        "requires_api_key": False,
        "offline_detection": offline,
        "online_governance": online,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Self-contained zero-API-key TokenGuard evaluation demo."
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        default=DEFAULT_FIXTURE_PATH,
        help="Path to synthetic trace fixture JSON (default: sample_trace.json).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit compact machine-readable JSON only.",
    )
    args = parser.parse_args(argv)
    report = run_demo(args.fixture)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
