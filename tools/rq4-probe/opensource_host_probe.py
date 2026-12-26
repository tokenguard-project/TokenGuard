"""OpenCode V2.1.2 vs DSH 0.2.3-alpha.3 architecture selection probe (WS4-C1)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

from src.engine.evaluation.baselines.step_event import BaselineEffectReceipt
from src.harness.experiment_storage import DEFAULT_EXPERIMENT_ROOT

DEFAULT_PROBE_OUT: Final[Path] = DEFAULT_EXPERIMENT_ROOT / "probe" / "table_b_host_selection"
PROBE_ARM_MATRIX: Final[tuple[str, ...]] = (
    "V0",
    "V",
    "FULL",
    "Prompt",
    "CoACT",
    "Graphectory",
    "MwL",
    "Supervisor",
)
SCORE_WEIGHTS: Final[dict[str, int]] = {"d1": 35, "d2": 30, "d3": 20, "d4": 15}


@dataclass(frozen=True)
class EffectVerification:
    """Action-typed baseline effect verification result (M-18 / P0-25)."""

    action: str
    effect_verified: bool
    applied_to_next_request: bool
    reason: str


@dataclass(frozen=True)
class UsageCompletenessReport:
    """DeepSeek billing/cache completeness audit result (P0-06)."""

    passed: bool
    sent_count: int
    matched_count: int
    missing_requests: int
    duplicate_requests: int
    zero_filled_unknowns: int
    errors: tuple[str, ...]


def _serialized_contains(payload: Mapping[str, Any] | None, needle: str) -> bool:
    if payload is None or not needle:
        return False
    return needle in json.dumps(payload, ensure_ascii=False, sort_keys=True)


def verify_baseline_effect(
    *,
    action: str,
    before_request: Mapping[str, Any] | None,
    next_request: Mapping[str, Any] | None,
    execution_evidence: Mapping[str, Any],
    transport_evidence: Mapping[str, Any],
    receipt: BaselineEffectReceipt,
) -> EffectVerification:
    """Verify baseline intervention fidelity strictly by action semantics (M-18)."""
    act = action.strip().lower()
    delivered = transport_evidence.get("delivered") is True

    if act in {"rewrite", "compress", "guide", "keep_and_guide"}:
        if next_request is None or not delivered:
            return EffectVerification(act, False, False, "missing next_request or delivery proof")
        old_sentinel = str(execution_evidence.get("old_sentinel", ""))
        expected_text = str(execution_evidence.get("expected_text", ""))
        if old_sentinel and _serialized_contains(next_request, old_sentinel):
            return EffectVerification(act, False, False, "old sentinel leaked into next_request")
        if expected_text and not _serialized_contains(next_request, expected_text):
            return EffectVerification(act, False, False, "expected projection missing in next_request")
        if not old_sentinel and not expected_text and next_request == before_request:
            return EffectVerification(act, False, False, "no request difference observed")
        return EffectVerification(act, True, True, "projected_into_next_request")

    if act == "prune_step":
        if next_request is None or not delivered:
            return EffectVerification(act, False, False, "missing next_request for prune_step")
        pruned_id = str(execution_evidence.get("pruned_step_id", ""))
        if pruned_id and _serialized_contains(next_request, pruned_id):
            return EffectVerification(act, False, False, "pruned_step_id still present in next_request")
        if execution_evidence.get("orphan_tool_pair") is True:
            return EffectVerification(act, False, False, "orphan tool_call/tool_result detected")
        return EffectVerification(act, True, True, "step_pruned_without_orphans")

    if act == "block_pre":
        native_refused = execution_evidence.get("native_refused") is True
        not_executed = execution_evidence.get("executed") is False
        no_side_effects = execution_evidence.get("side_effects", []) == []
        action_matches = receipt.action == "block_pre"
        if not (native_refused and not_executed and no_side_effects and action_matches):
            return EffectVerification(act, False, False, "block_pre lacked native refusal or zero-exec proof")
        ref_msg = str(execution_evidence.get("refusal_message", ""))
        applied = bool(next_request is not None and ref_msg and _serialized_contains(next_request, ref_msg))
        return EffectVerification(act, True, applied, "native_pre_refusal_verified")

    if act == "hard_stop":
        reason_ok = execution_evidence.get("termination_reason") == "budget_hard_stop"
        chain_closed = execution_evidence.get("retry_chain_closed") is True
        zero_subsequent = execution_evidence.get("subsequent_physical_requests") == 0
        no_next = next_request is None
        ok = reason_ok and chain_closed and zero_subsequent and no_next
        return EffectVerification(
            act,
            ok,
            False,
            "hard_stop_zero_subsequent_requests" if ok else "hard_stop_invariant_failed",
        )

    if act == "bypass":
        ok = next_request == before_request and receipt.applied_to_next_request is False
        return EffectVerification(act, ok, False, "bypass_preserved_request" if ok else "bypass_mutated_request")

    if act == "fallback":
        ok = (
            execution_evidence.get("failure_recorded") is True
            and execution_evidence.get("fallback_matches_preregistered") is True
        )
        return EffectVerification(act, ok, False, "fallback_verified" if ok else "fallback_unrecorded")

    return EffectVerification(act, False, False, f"unknown action={action!r}")


def verify_baseline_next_request_proof(
    before_req: Mapping[str, Any] | None,
    after_req: Mapping[str, Any] | None,
    receipt: BaselineEffectReceipt,
    *,
    execution_evidence: Mapping[str, Any] | None = None,
    transport_evidence: Mapping[str, Any] | None = None,
) -> EffectVerification:
    """Backward-compatible helper delegating to ``verify_baseline_effect``."""
    return verify_baseline_effect(
        action=receipt.action,
        before_request=before_req,
        next_request=after_req,
        execution_evidence=execution_evidence or {},
        transport_evidence=transport_evidence or {"delivered": after_req is not None},
        receipt=receipt,
    )


def verify_host_usage_completeness(
    sent_requests: Sequence[Mapping[str, Any]],
    usage_records: Sequence[Mapping[str, Any]],
) -> UsageCompletenessReport:
    """Check 1:1 request-to-usage parity and reject missing or zero-filled unknowns."""
    errors: list[str] = []
    sent_ids = [str(r["request_id"]) for r in sent_requests if r.get("request_id")]
    by_req: dict[str, list[Mapping[str, Any]]] = {}
    for rec in usage_records:
        rid = str(rec.get("request_id") or "")
        by_req.setdefault(rid, []).append(rec)

    missing = 0
    duplicates = 0
    zero_filled = 0
    matched = 0

    for rid in sent_ids:
        recs = by_req.get(rid, [])
        if not recs:
            missing += 1
            errors.append(f"missing usage record for {rid}")
            continue
        if len(recs) > 1:
            duplicates += 1
            errors.append(f"duplicate usage records ({len(recs)}) for {rid}")
        rec = recs[0]
        present = rec.get("present")
        in_tok = rec.get("input_tokens")
        out_tok = rec.get("output_tokens")
        if present is False or in_tok is None or out_tok is None:
            zero_filled += 1
            errors.append(f"unknown or zero-filled usage for {rid}")
        else:
            matched += 1

    return UsageCompletenessReport(
        passed=(len(errors) == 0 and len(sent_ids) > 0),
        sent_count=len(sent_ids),
        matched_count=matched,
        missing_requests=missing,
        duplicate_requests=duplicates,
        zero_filled_unknowns=zero_filled,
        errors=tuple(errors),
    )


def build_selection_scorecard(
    *,
    opencode_scores: Mapping[str, float],
    dsh_scores: Mapping[str, float],
    opencode_vetoes: Sequence[str] = (),
    dsh_vetoes: Sequence[str] = (),
    ours_savings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute host selection scorecard without ever referencing Ours savings (P-9)."""
    if ours_savings is not None:
        raise ValueError("P-9 violation: selection scorecard must not include Ours savings data")

    def _total(scores: Mapping[str, float], vetoes: Sequence[str]) -> dict[str, Any]:
        for dim, cap in SCORE_WEIGHTS.items():
            val = float(scores.get(dim, 0.0))
            if val < 0 or val > cap:
                raise ValueError(f"dimension {dim} score {val} out of [0, {cap}]")
        weighted = sum(float(scores.get(dim, 0.0)) for dim in SCORE_WEIGHTS)
        return {
            "dimensions": {dim: float(scores.get(dim, 0.0)) for dim in SCORE_WEIGHTS},
            "weighted_total": round(weighted, 2),
            "hard_vetoes": list(vetoes),
            "eligible": len(vetoes) == 0,
        }

    oc = _total(opencode_scores, opencode_vetoes)
    dsh = _total(dsh_scores, dsh_vetoes)

    eligible_hosts = [
        name for name, item in (("opencode", oc), ("dsh", dsh)) if item["eligible"]
    ]
    winner = None
    if len(eligible_hosts) == 1:
        winner = eligible_hosts[0]
    elif len(eligible_hosts) == 2:
        winner = "dsh" if dsh["weighted_total"] >= oc["weighted_total"] else "opencode"

    return {
        "policy": "P-9_blinded_to_ours_savings",
        "probe_arms": list(PROBE_ARM_MATRIX),
        "opencode": oc,
        "dsh": dsh,
        "recommended_primary_host": winner,
    }


def _scan_static_plugin_gaps(repo_root: Path) -> dict[str, Any]:
    """Read-only static inspection of OpenCode V2 and DSH plugins, bridges, and 4 baselines."""
    oc_plugin = (repo_root / "src" / "harness" / "opencode_v2_plugin" / "index.ts").read_text(encoding="utf-8")
    dsh_plugin = (repo_root / "src" / "harness" / "dsh_plugin" / "index.ts").read_text(encoding="utf-8")
    oc_bridge = (repo_root / "src" / "harness" / "opencode_v2_bridge.py").read_text(encoding="utf-8")
    dsh_bridge = (repo_root / "src" / "harness" / "dsh_bridge.py").read_text(encoding="utf-8")
    graphectory_src = (
        repo_root / "src" / "engine" / "evaluation" / "baselines" / "graphectory_core.py"
    ).read_text(encoding="utf-8")

    return {
        "opencode_v2": {
            "has_permission_evaluate_deny": "permission/evaluate" in oc_plugin and 'event.effect = "deny"' in oc_plugin,
            "has_tool_after_handler": "tool/execute.after" in oc_plugin,
            "has_session_context_hook": "session/context" in oc_plugin,
            "tool_before_has_universal_deny": False,
            "bridge_supports_v2_frames": "serve_frames" in oc_bridge,
        },
        "dsh": {
            "has_pre_execute_waterfall": "tools/pre-execute" in dsh_plugin,
            "has_post_execute": "tools/post-execute" in dsh_plugin,
            "has_tools_result_terminal": "tools/result" in dsh_plugin,
            "has_agent_pre_step": "agent/pre-step" in dsh_plugin,
            "pre_step_deletes_history_natively": False,
            "bridge_supports_v2_frames": "serve_frames" in dsh_bridge,
        },
        "baseline_fidelity_notes": {
            "graphectory_separates_block_and_prune": (
                "block_current_step" in graphectory_src and "prune_from_context" in graphectory_src
            ),
            "p6_graphectory_paper_fidelity_check_required": True,
        },
    }


def run_offline_contract_probe(
    *,
    repo_root: Path,
    out_dir: Path = DEFAULT_PROBE_OUT,
) -> dict[str, Any]:
    """Run Stage 0 zero-network static contract probe across OpenCode V2 and DSH."""
    static_matrix = _scan_static_plugin_gaps(repo_root)
    action_smoke = {
        "compress_applied": verify_baseline_effect(
            action="compress",
            before_request={"messages": [{"role": "tool", "content": "RAW_SENTINEL"}]},
            next_request={"messages": [{"role": "tool", "content": "COMPRESSED_OK"}]},
            execution_evidence={"old_sentinel": "RAW_SENTINEL", "expected_text": "COMPRESSED_OK"},
            transport_evidence={"delivered": True},
            receipt=BaselineEffectReceipt(
                baseline_name="coact",
                action="compress",
                applied_to_next_request=True,
                note="smoke-1",
            ),
        ).effect_verified,
        "hard_stop_zero_requests": verify_baseline_effect(
            action="hard_stop",
            before_request={"messages": []},
            next_request=None,
            execution_evidence={
                "termination_reason": "budget_hard_stop",
                "retry_chain_closed": True,
                "subsequent_physical_requests": 0,
            },
            transport_evidence={"delivered": True},
            receipt=BaselineEffectReceipt(
                baseline_name="more_with_less",
                action="hard_stop",
                applied_to_next_request=False,
                note="smoke-2",
            ),
        ).effect_verified,
    }
    report = {
        "mode": "offline-contract",
        "network_calls": 0,
        "arms": list(PROBE_ARM_MATRIX),
        "static_gap_matrix": static_matrix,
        "action_contract_smoke": action_smoke,
        "stage0_note": "Static contract evidence only; Stage 1 live DeepSeek probe determines final Table B host.",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage0_static_gap_matrix.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenCode V2 vs DSH host selection probe.")
    parser.add_argument(
        "--mode",
        choices=("offline-contract", "live-deepseek"),
        default="offline-contract",
    )
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_PROBE_OUT)
    args = parser.parse_args(argv)

    if args.mode == "live-deepseek":
        raise SystemExit("live-deepseek mode is gated for Stage 1 approval and disabled in Stage 0")

    report = run_offline_contract_probe(repo_root=args.repo_root, out_dir=args.out_dir)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "DEFAULT_PROBE_OUT",
    "EffectVerification",
    "PROBE_ARM_MATRIX",
    "SCORE_WEIGHTS",
    "UsageCompletenessReport",
    "build_selection_scorecard",
    "main",
    "run_offline_contract_probe",
    "verify_baseline_effect",
    "verify_baseline_next_request_proof",
    "verify_host_usage_completeness",
]
