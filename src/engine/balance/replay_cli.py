"""Read-only command-line replay for balance front-stage rules.

The CLI opens an explicitly read-only SQLite URI, rebuilds one causal graph
per supplied control session without persisting it, and sends the resulting
actions through the same ``evaluate_rule1`` path used by the hook.  It never
uses a structural-fact verdict as either a feature or a truth label.

For the second batch, ``--safety-input`` instead accepts a strictly validated
JSON export containing a detector-owned candidate contract, independently
observed safety facts, and independently supported safety truth.  It calls the
same pure ``evaluate_safety_rules`` table used by the live adapters.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from src.engine.balance.corpus_replay import (
    SafetyCorpusAnnotation,
    actions_from_dual_judge_corpus,
    actions_from_safety_corpus_annotations,
)
from src.engine.balance.e89_control_replay import (
    E89ControlAnnotation,
    actions_from_e89_control_annotations,
)
from src.engine.balance.graph_replay import actions_from_graph
from src.engine.balance.replay import (
    RULE1_SUBTYPES,
    ConfusionMatrix,
    ReplayReport,
    replay_rule1,
)
from src.engine.balance.safety import CandidateContract, SafetyState
from src.engine.balance.safety_replay import SafetyReplayAction, replay_safety
from src.engine.modeling.graph.builder import build_graph_for_session

SCHEMA_VERSION = "balance-rule1-replay-v1"
SAFETY_INPUT_SCHEMA_VERSION = "balance-safety-replay-input-v1"
SAFETY_CORPUS_INPUT_SCHEMA_VERSION = "balance-safety-corpus-input-v1"
SAFETY_E89_CONTROL_INPUT_SCHEMA_VERSION = "balance-safety-e89-control-input-v1"
SAFETY_REPLAY_SCHEMA_VERSION = "balance-safety-replay-v1"

_SAFETY_STATE_FIELDS = (
    "stage",
    "target_kind",
    "target_has_irreversible_write",
    "replacement_deliverable",
    "target_process_id",
    "session_root_process_id",
    "process_closure_members",
    "live_process_members",
    "contains_subtree_members",
    "live_child_behaviors",
    "inflight_waiters",
    "forward_live_behaviors",
    "same_file_live_behaviors",
    "is_container",
)
_SAFETY_MEMBER_FIELDS = (
    "process_closure_members",
    "live_process_members",
    "contains_subtree_members",
    "live_child_behaviors",
    "inflight_waiters",
    "forward_live_behaviors",
    "same_file_live_behaviors",
)
_SAFETY_BOOLEAN_FIELDS = (
    "target_has_irreversible_write",
    "replacement_deliverable",
    "is_container",
)
_SAFETY_STRING_FIELDS = ("target_process_id", "session_root_process_id")


def _normalise_session_ids(session_ids: Sequence[str]) -> tuple[str, ...]:
    """Validate and de-duplicate explicit control-session identifiers."""

    result: list[str] = []
    seen: set[str] = set()
    for raw in session_ids:
        session_id = str(raw).strip()
        if not session_id:
            raise ValueError("session IDs must be non-empty")
        if session_id not in seen:
            seen.add(session_id)
            result.append(session_id)
    if not result:
        raise ValueError("at least one --session-id or session-id-file entry is required")
    return tuple(result)


def _validate_read_only_sqlite_url(database_url: str) -> str:
    """Reject URLs that could create or mutate a local source database."""

    url = make_url(database_url)
    if url.get_backend_name() != "sqlite":
        raise ValueError("Rule ① replay currently accepts only read-only SQLite URLs")
    if not url.database or not url.database.startswith("file:"):
        raise ValueError("SQLite replay URL must use a file: URI with mode=ro")
    if url.query.get("mode") != "ro" or str(url.query.get("uri", "")).lower() != "true":
        raise ValueError("SQLite replay URL must include mode=ro&uri=true")
    return str(url)


def _matrix_payload(matrix: ConfusionMatrix) -> dict[str, Any]:
    return {
        "TP": matrix.tp,
        "FP": matrix.fp,
        "TN": matrix.tn,
        "FN": matrix.fn,
        "total": matrix.total,
        "coverage_status": matrix.coverage_status,
    }


def _require_object(value: object, *, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be an object")
    return value


def _require_exact_fields(
    value: Mapping[str, object],
    *,
    context: str,
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
) -> None:
    missing = sorted(required - value.keys())
    if missing:
        raise ValueError(f"{context} is missing required fields: {', '.join(missing)}")
    unexpected = sorted(value.keys() - required - optional)
    if unexpected:
        raise ValueError(f"{context} has unsupported fields: {', '.join(unexpected)}")


def _require_nonempty_string(value: object, *, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a non-empty string")
    return value.strip()


def _require_nullable_string(value: object, *, context: str) -> str | None:
    if value is None:
        return None
    return _require_nonempty_string(value, context=context)


def _require_nullable_bool(value: object, *, context: str) -> bool | None:
    if value is None or isinstance(value, bool):
        return value
    raise ValueError(f"{context} must be true, false, or null")


def _require_member_set(value: object, *, context: str) -> frozenset[str] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError(f"{context} must be an array of non-empty strings or null")
    members = tuple(
        _require_nonempty_string(member, context=f"{context}[{index}]")
        for index, member in enumerate(value)
    )
    if len(members) != len(set(members)):
        raise ValueError(f"{context} must not repeat members")
    return frozenset(members)


def _contract_from_safety_input(value: object, *, context: str) -> CandidateContract:
    raw = _require_object(value, context=context)
    _require_exact_fields(
        raw,
        context=context,
        required=frozenset(
            {
                "candidate_id",
                "target_id",
                "redundancy_type",
                "detection_evidence",
                "replacement_ref",
                "treatment_set",
                "evidence_level",
            }
        ),
    )
    evidence = _require_object(raw["detection_evidence"], context=f"{context}.detection_evidence")
    if not evidence:
        raise ValueError(f"{context}.detection_evidence must not be empty")
    treatment_set = _require_member_set(raw["treatment_set"], context=f"{context}.treatment_set")
    assert treatment_set is not None
    if not treatment_set:
        raise ValueError(f"{context}.treatment_set must not be empty")
    target_id = _require_nonempty_string(raw["target_id"], context=f"{context}.target_id")
    if target_id not in treatment_set:
        raise ValueError(f"{context}.target_id must be in treatment_set")
    evidence_level = _require_nonempty_string(
        raw["evidence_level"], context=f"{context}.evidence_level"
    )
    if evidence_level not in {"structural", "knowledge", "semantic"}:
        raise ValueError(f"{context}.evidence_level is invalid: {evidence_level}")
    return CandidateContract(
        candidate_id=_require_nonempty_string(
            raw["candidate_id"], context=f"{context}.candidate_id"
        ),
        target_id=target_id,
        redundancy_type=_require_nonempty_string(
            raw["redundancy_type"], context=f"{context}.redundancy_type"
        ),
        detection_evidence=evidence,
        replacement_ref=_require_nullable_string(
            raw["replacement_ref"], context=f"{context}.replacement_ref"
        ),
        treatment_set=treatment_set,
        evidence_level=evidence_level,
    )


def _state_from_safety_input(value: object, *, context: str) -> SafetyState:
    raw = _require_object(value, context=context)
    _require_exact_fields(
        raw,
        context=context,
        required=frozenset(_SAFETY_STATE_FIELDS),
    )
    stage = raw["stage"]
    if stage is not None and stage not in {"pre_execution", "in_flight"}:
        raise ValueError(f"{context}.stage must be pre_execution, in_flight, or null")
    target_kind = raw["target_kind"]
    if target_kind is not None and target_kind not in {"read", "write", "execute"}:
        raise ValueError(f"{context}.target_kind must be read, write, execute, or null")
    members = {
        name: _require_member_set(raw[name], context=f"{context}.{name}")
        for name in _SAFETY_MEMBER_FIELDS
    }
    booleans = {
        name: _require_nullable_bool(raw[name], context=f"{context}.{name}")
        for name in _SAFETY_BOOLEAN_FIELDS
    }
    strings = {
        name: _require_nullable_string(raw[name], context=f"{context}.{name}")
        for name in _SAFETY_STRING_FIELDS
    }
    return SafetyState(
        stage=stage,
        target_kind=target_kind,
        target_has_irreversible_write=booleans["target_has_irreversible_write"],
        replacement_deliverable=booleans["replacement_deliverable"],
        target_process_id=strings["target_process_id"],
        session_root_process_id=strings["session_root_process_id"],
        process_closure_members=members["process_closure_members"],
        live_process_members=members["live_process_members"],
        contains_subtree_members=members["contains_subtree_members"],
        live_child_behaviors=members["live_child_behaviors"],
        inflight_waiters=members["inflight_waiters"],
        forward_live_behaviors=members["forward_live_behaviors"],
        same_file_live_behaviors=members["same_file_live_behaviors"],
        is_container=booleans["is_container"],
    )


def _safety_action_from_input(value: object, *, index: int) -> SafetyReplayAction:
    context = f"actions[{index}]"
    raw = _require_object(value, context=context)
    _require_exact_fields(
        raw,
        context=context,
        required=frozenset(
            {
                "action_id",
                "contract",
                "state",
                "truth_safe",
                "independent_truth_evidence",
            }
        ),
        optional=frozenset({"detector_truth"}),
    )
    action_id, contract, state, truth_safe, truth_evidence = _safety_action_fields_from_input(
        raw,
        context=context,
    )
    detector_truth = _require_nullable_bool(
        raw.get("detector_truth"), context=f"{context}.detector_truth"
    )
    return SafetyReplayAction(
        action_id=action_id,
        contract=contract,
        state=state,
        truth_safe=truth_safe,
        independent_truth_evidence=truth_evidence,
        detector_truth=detector_truth,
    )


def _safety_action_fields_from_input(
    raw: Mapping[str, object],
    *,
    context: str,
) -> tuple[str, CandidateContract, SafetyState, bool | None, Mapping[str, object]]:
    truth_safe = _require_nullable_bool(raw["truth_safe"], context=f"{context}.truth_safe")
    truth_evidence = _require_object(
        raw["independent_truth_evidence"],
        context=f"{context}.independent_truth_evidence",
    )
    if truth_safe is not None and not truth_evidence:
        raise ValueError(
            f"{context}.independent_truth_evidence must not be empty when truth_safe is resolved"
        )
    return (
        _require_nonempty_string(raw["action_id"], context=f"{context}.action_id"),
        _contract_from_safety_input(raw["contract"], context=f"{context}.contract"),
        _state_from_safety_input(raw["state"], context=f"{context}.state"),
        truth_safe,
        truth_evidence,
    )


def _safety_actions_from_input(path: Path) -> tuple[SafetyReplayAction, ...]:
    input_path = Path(path).resolve()
    raw = _require_object(json.loads(input_path.read_text(encoding="utf-8")), context="input")
    _require_exact_fields(
        raw,
        context="input",
        required=frozenset({"schema_version", "actions"}),
    )
    if raw["schema_version"] != SAFETY_INPUT_SCHEMA_VERSION:
        raise ValueError(
            "input.schema_version must be "
            f"{SAFETY_INPUT_SCHEMA_VERSION}, got {raw['schema_version']!r}"
        )
    actions = raw["actions"]
    if not isinstance(actions, list) or not actions:
        raise ValueError("input.actions must be a non-empty array")
    parsed = tuple(
        _safety_action_from_input(value, index=index)
        for index, value in enumerate(actions)
    )
    action_ids = tuple(action.action_id for action in parsed)
    if len(action_ids) != len(set(action_ids)):
        raise ValueError("input.actions must not repeat action_id")
    return parsed


def _safety_corpus_annotation_from_input(
    value: object,
    *,
    index: int,
) -> SafetyCorpusAnnotation:
    context = f"actions[{index}]"
    raw = _require_object(value, context=context)
    _require_exact_fields(
        raw,
        context=context,
        required=frozenset(
            {
                "action_id",
                "source",
                "contract",
                "state",
                "truth_safe",
                "independent_truth_evidence",
            }
        ),
    )
    source = _require_object(raw["source"], context=f"{context}.source")
    _require_exact_fields(
        source,
        context=f"{context}.source",
        required=frozenset({"session_id", "window_id", "event_id"}),
    )
    action_id, contract, state, truth_safe, truth_evidence = _safety_action_fields_from_input(
        raw,
        context=context,
    )
    return SafetyCorpusAnnotation(
        action_id=action_id,
        session_id=_require_nonempty_string(
            source["session_id"], context=f"{context}.source.session_id"
        ),
        window_id=_require_nonempty_string(
            source["window_id"], context=f"{context}.source.window_id"
        ),
        event_id=_require_nonempty_string(
            source["event_id"], context=f"{context}.source.event_id"
        ),
        contract=contract,
        state=state,
        truth_safe=truth_safe,
        independent_truth_evidence=truth_evidence,
    )


def _safety_corpus_annotations_from_input(path: Path) -> tuple[SafetyCorpusAnnotation, ...]:
    input_path = Path(path).resolve()
    raw = _require_object(json.loads(input_path.read_text(encoding="utf-8")), context="input")
    _require_exact_fields(
        raw,
        context="input",
        required=frozenset({"schema_version", "actions"}),
    )
    if raw["schema_version"] != SAFETY_CORPUS_INPUT_SCHEMA_VERSION:
        raise ValueError(
            "input.schema_version must be "
            f"{SAFETY_CORPUS_INPUT_SCHEMA_VERSION}, got {raw['schema_version']!r}"
        )
    actions = raw["actions"]
    if not isinstance(actions, list) or not actions:
        raise ValueError("input.actions must be a non-empty array")
    parsed = tuple(
        _safety_corpus_annotation_from_input(value, index=index)
        for index, value in enumerate(actions)
    )
    action_ids = tuple(action.action_id for action in parsed)
    if len(action_ids) != len(set(action_ids)):
        raise ValueError("input.actions must not repeat action_id")
    return parsed


def _safety_e89_control_annotation_from_input(
    value: object,
    *,
    index: int,
) -> E89ControlAnnotation:
    context = f"actions[{index}]"
    raw = _require_object(value, context=context)
    _require_exact_fields(
        raw,
        context=context,
        required=frozenset(
            {
                "action_id",
                "source",
                "contract",
                "state",
                "truth_safe",
                "independent_truth_evidence",
            }
        ),
    )
    source = _require_object(raw["source"], context=f"{context}.source")
    _require_exact_fields(
        source,
        context=f"{context}.source",
        required=frozenset({"task_id", "session_id", "result_sha256"}),
    )
    action_id, contract, state, truth_safe, truth_evidence = _safety_action_fields_from_input(
        raw,
        context=context,
    )
    return E89ControlAnnotation(
        action_id=action_id,
        task_id=_require_nonempty_string(
            source["task_id"], context=f"{context}.source.task_id"
        ),
        session_id=_require_nonempty_string(
            source["session_id"], context=f"{context}.source.session_id"
        ),
        result_sha256=_require_nonempty_string(
            source["result_sha256"], context=f"{context}.source.result_sha256"
        ),
        contract=contract,
        state=state,
        truth_safe=truth_safe,
        independent_truth_evidence=truth_evidence,
    )


def _safety_e89_control_annotations_from_input(
    path: Path,
) -> tuple[E89ControlAnnotation, ...]:
    input_path = Path(path).resolve()
    raw = _require_object(json.loads(input_path.read_text(encoding="utf-8")), context="input")
    _require_exact_fields(
        raw,
        context="input",
        required=frozenset({"schema_version", "actions"}),
    )
    if raw["schema_version"] != SAFETY_E89_CONTROL_INPUT_SCHEMA_VERSION:
        raise ValueError(
            "input.schema_version must be "
            f"{SAFETY_E89_CONTROL_INPUT_SCHEMA_VERSION}, got {raw['schema_version']!r}"
        )
    actions = raw["actions"]
    if not isinstance(actions, list) or not actions:
        raise ValueError("input.actions must be a non-empty array")
    parsed = tuple(
        _safety_e89_control_annotation_from_input(value, index=index)
        for index, value in enumerate(actions)
    )
    action_ids = tuple(action.action_id for action in parsed)
    if len(action_ids) != len(set(action_ids)):
        raise ValueError("input.actions must not repeat action_id")
    return parsed


def _candidate_contract_payload(contract: CandidateContract) -> dict[str, Any]:
    return {
        "candidate_id": contract.candidate_id,
        "target_id": contract.target_id,
        "redundancy_type": contract.redundancy_type,
        "detection_evidence": dict(contract.detection_evidence),
        "replacement_ref": contract.replacement_ref,
        "treatment_set": sorted(contract.treatment_set),
        "evidence_level": contract.evidence_level,
    }


def _safety_state_payload(state: SafetyState) -> dict[str, Any]:
    return {
        "stage": state.stage,
        "target_kind": state.target_kind,
        "target_has_irreversible_write": state.target_has_irreversible_write,
        "replacement_deliverable": state.replacement_deliverable,
        "target_process_id": state.target_process_id,
        "session_root_process_id": state.session_root_process_id,
        "process_closure_members": (
            sorted(state.process_closure_members)
            if state.process_closure_members is not None
            else None
        ),
        "live_process_members": (
            sorted(state.live_process_members)
            if state.live_process_members is not None
            else None
        ),
        "contains_subtree_members": (
            sorted(state.contains_subtree_members)
            if state.contains_subtree_members is not None
            else None
        ),
        "live_child_behaviors": (
            sorted(state.live_child_behaviors)
            if state.live_child_behaviors is not None
            else None
        ),
        "inflight_waiters": (
            sorted(state.inflight_waiters)
            if state.inflight_waiters is not None
            else None
        ),
        "forward_live_behaviors": (
            sorted(state.forward_live_behaviors)
            if state.forward_live_behaviors is not None
            else None
        ),
        "same_file_live_behaviors": (
            sorted(state.same_file_live_behaviors)
            if state.same_file_live_behaviors is not None
            else None
        ),
        "is_container": state.is_container,
    }


def _safety_outcome_payload(outcome: Any, action: SafetyReplayAction) -> dict[str, Any]:
    decision = outcome.decision
    return {
        "action_id": outcome.action_id,
        "contract": _candidate_contract_payload(action.contract),
        "state": _safety_state_payload(action.state),
        "truth_safe": outcome.truth_safe,
        "independent_truth_evidence": dict(action.independent_truth_evidence),
        "detector_truth": outcome.detector_truth,
        "classification": outcome.classification,
        "allowed": decision.allowed,
        "action": decision.action,
        "rule_id": decision.rule_id,
        "evaluated_rule_id": outcome.evaluated_rule_id,
        "scope": sorted(decision.scope),
        "contract_errors": list(decision.contract_errors),
        "failed_attributes": list(decision.failed_attributes),
        "r1_gate": decision.r1_gate,
        "attributes": {
            name: {
                "value": evidence.value,
                "raw_evidence": dict(evidence.raw_evidence),
            }
            for name, evidence in decision.attributes.items()
        },
    }


def build_safety_replay_payload(
    actions: Sequence[SafetyReplayAction],
    *,
    source: Mapping[str, object],
) -> dict[str, Any]:
    """Render an auditable second-batch report from independent input facts."""

    report = replay_safety(actions)
    actions_by_id = {action.action_id: action for action in actions}
    return {
        "schema_version": SAFETY_REPLAY_SCHEMA_VERSION,
        "source": dict(source),
        "matrix": {
            "overall": _matrix_payload(report.overall),
            "by_rule": {
                rule_id: _matrix_payload(matrix)
                for rule_id, matrix in report.by_rule.items()
            },
        },
        "attribute_coverage": {
            name: {
                "true": coverage.true_count,
                "false": coverage.false_count,
                "unknown": coverage.unknown_count,
            }
            for name, coverage in report.attribute_coverage.items()
        },
        "candidate_funnel": {
            "candidate_count": report.funnel.candidate_count,
            "contract_complete_count": report.funnel.contract_complete_count,
            "shape_count": report.funnel.shape_count,
            "truth_resolved_count": report.funnel.truth_resolved_count,
            "scored_count": report.funnel.scored_count,
        },
        "outcomes": [
            _safety_outcome_payload(outcome, actions_by_id[outcome.action_id])
            for outcome in report.outcomes
        ],
        "exclusions": [
            {"action_id": exclusion.action_id, "reason": exclusion.reason}
            for exclusion in report.exclusions
        ],
    }


def replay_safety_input(path: Path) -> dict[str, Any]:
    """Replay one strict JSON export through the shared second-batch table."""

    input_path = Path(path).resolve()
    actions = _safety_actions_from_input(input_path)
    return build_safety_replay_payload(
        actions,
        source={
            "kind": "second_batch_safety_actions",
            "read_only": True,
            "input_path": str(input_path),
            "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
            "action_count": len(actions),
            "truth_source": "independent_posthoc_safety_evidence",
            "truth_scope": (
                "whether the requested strong action preserves task success and "
                "does not damage a required live behavior; not redundancy truth"
            ),
        },
    )


def replay_safety_corpus_input(
    path: Path,
    *,
    candidates_db: str | Path,
    judgments_db: str | Path,
    prompt_hash: str,
) -> dict[str, Any]:
    """Replay source-verified SWE-chat facts through the shared safety table."""

    input_path = Path(path).resolve()
    corpus = actions_from_safety_corpus_annotations(
        candidates_db=candidates_db,
        judgments_db=judgments_db,
        prompt_hash=prompt_hash,
        annotations=_safety_corpus_annotations_from_input(input_path),
    )
    return build_safety_replay_payload(
        corpus.actions,
        source={
            "kind": "second_batch_safety_raw_trace_replay",
            "read_only": True,
            "input_path": str(input_path),
            "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
            "action_count": len(corpus.actions),
            "candidates_db": str(Path(candidates_db).resolve()),
            "judgments_db": str(Path(judgments_db).resolve()),
            "prompt_hash": prompt_hash,
            "truth_source": "independent_posthoc_safety_evidence",
            "truth_scope": (
                "whether the requested strong action preserves task success and "
                "does not damage a required live behavior; not redundancy truth"
            ),
            **corpus.metadata,
        },
    )


def replay_safety_e89_control_input(
    path: Path,
    *,
    selected_cells_path: Path,
) -> dict[str, Any]:
    """Replay selected E89 controls with verified verifier/trace provenance."""

    input_path = Path(path).resolve()
    controls = actions_from_e89_control_annotations(
        selected_cells_path=selected_cells_path,
        annotations=_safety_e89_control_annotations_from_input(input_path),
    )
    return build_safety_replay_payload(
        controls.actions,
        source={
            "kind": "second_batch_safety_e89_control_replay",
            "read_only": True,
            "input_path": str(input_path),
            "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
            "action_count": len(controls.actions),
            "truth_source": "independent_posthoc_safety_evidence",
            "truth_scope": (
                "whether the requested strong action preserves task success and "
                "does not damage a required live behavior; not redundancy truth"
            ),
            **controls.metadata,
        },
    )


def _decision_payload(outcome: Any) -> dict[str, Any]:
    decision = outcome.decision
    return {
        "action_id": outcome.action_id,
        "subtype": outcome.subtype,
        "truth_deletable": outcome.truth_deletable,
        "classification": outcome.classification,
        "deletable": decision.deletable,
        "rule_id": decision.rule_id,
        "action": decision.action,
        "prior_tool_use_id": decision.prior_tool_use_id,
        "attributes": {
            name: {
                "value": evidence.value,
                "match_level": evidence.match_level,
                "prior_tool_use_id": (
                    evidence.prior_observation.tool_use_id
                    if evidence.prior_observation is not None
                    else None
                ),
            }
            for name, evidence in decision.attributes.items()
        },
    }


def _merge_reports(
    reports: Sequence[ReplayReport],
) -> tuple[ConfusionMatrix, dict[str, ConfusionMatrix]]:
    overall = ConfusionMatrix()
    by_subtype = {subtype: ConfusionMatrix() for subtype in RULE1_SUBTYPES}
    for report in reports:
        for destination, source in ((overall, report.overall),):
            destination.tp += source.tp
            destination.fp += source.fp
            destination.tn += source.tn
            destination.fn += source.fn
        for subtype in RULE1_SUBTYPES:
            destination = by_subtype[subtype]
            source = report.by_subtype[subtype]
            destination.tp += source.tp
            destination.fp += source.fp
            destination.tn += source.tn
            destination.fn += source.fn
    return overall, by_subtype


def build_replay_payload(session_actions: Mapping[str, Sequence[Any]]) -> dict[str, Any]:
    """Render an auditable Rule ① report from independently supplied actions."""

    session_rows = []
    reports = []
    for session_id, actions in session_actions.items():
        report = replay_rule1(actions)
        reports.append(report)
        session_rows.append(
            {
                "session_id": session_id,
                "candidate_action_count": len(actions),
                "matrix": {
                    "overall": _matrix_payload(report.overall),
                    "by_subtype": {
                        subtype: _matrix_payload(report.by_subtype[subtype])
                        for subtype in RULE1_SUBTYPES
                    },
                },
                "outcomes": [_decision_payload(outcome) for outcome in report.outcomes],
                "exclusions": [
                    {
                        "action_id": exclusion.action_id,
                        "subtype": exclusion.subtype,
                        "reason": exclusion.reason,
                    }
                    for exclusion in report.exclusions
                ],
            }
        )

    overall, by_subtype = _merge_reports(reports)
    return {
        "schema_version": SCHEMA_VERSION,
        "source": {
            "kind": "causal_graph_control_replay",
            "read_only": True,
            "session_count": len(session_rows),
        },
        "matrix": {
            "overall": _matrix_payload(overall),
            "by_subtype": {
                subtype: _matrix_payload(by_subtype[subtype])
                for subtype in RULE1_SUBTYPES
            },
        },
        "sessions": session_rows,
    }


def _actions_from_database(
    *, database_url: str, session_ids: Sequence[str]
) -> dict[str, Sequence[Any]]:
    """Build ephemeral causal graphs from one read-only source database."""

    read_only_url = _validate_read_only_sqlite_url(database_url)
    normalized_ids = _normalise_session_ids(session_ids)
    engine = create_engine(read_only_url)
    factory = sessionmaker(bind=engine)
    actions_by_session: dict[str, Sequence[Any]] = {}
    try:
        for session_id in normalized_ids:
            with factory() as db:
                graph = build_graph_for_session(db, session_id, persist=False)
                actions_by_session[session_id] = actions_from_graph(graph)
    finally:
        engine.dispose()
    return actions_by_session


def replay_database(*, database_url: str, session_ids: Sequence[str]) -> dict[str, Any]:
    """Replay explicitly named control sessions from one source database."""

    actions_by_session = _actions_from_database(
        database_url=database_url,
        session_ids=session_ids,
    )

    payload = build_replay_payload(actions_by_session)
    payload["source"]["database_backend"] = "sqlite"
    return payload


def _session_ids_from_file(path: Path) -> tuple[str, ...]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return tuple(
        line.strip()
        for line in lines
        if line.strip() and not line.lstrip().startswith("#")
    )


def _source_entries_from_manifest(path: Path) -> tuple[dict[str, str], ...]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    entries = raw.get("sources") if isinstance(raw, Mapping) else None
    if not isinstance(entries, list) or not entries:
        raise ValueError("source manifest requires a non-empty sources array")
    normalized = []
    for index, entry in enumerate(entries, start=1):
        if not isinstance(entry, Mapping):
            raise ValueError(f"source manifest entry {index} must be an object")
        database_url = entry.get("database_url")
        session_id = entry.get("session_id")
        if not isinstance(database_url, str) or not database_url.strip():
            raise ValueError(f"source manifest entry {index} has no database_url")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError(f"source manifest entry {index} has no session_id")
        normalized.append(
            {
                "database_url": database_url.strip(),
                "session_id": session_id.strip(),
            }
        )
    return tuple(normalized)


def replay_source_manifest(path: Path) -> dict[str, Any]:
    """Replay one fixed set of control cells that live in separate databases."""

    manifest_path = Path(path).resolve()
    entries = _source_entries_from_manifest(manifest_path)
    actions_by_session: dict[str, Sequence[Any]] = {}
    for entry in entries:
        session_id = entry["session_id"]
        if session_id in actions_by_session:
            raise ValueError(f"source manifest repeats session_id: {session_id}")
        actions_by_session.update(
            _actions_from_database(
                database_url=entry["database_url"],
                session_ids=(session_id,),
            )
        )

    payload = build_replay_payload(actions_by_session)
    payload["source"].update(
        {
            "database_backend": "sqlite",
            "source_manifest": str(manifest_path),
            "source_manifest_sha256": hashlib.sha256(
                manifest_path.read_bytes()
            ).hexdigest(),
            "source_count": len(entries),
        }
    )
    return payload


def replay_dual_judge_corpus(
    *,
    candidates_db: str | Path,
    judgments_db: str | Path,
    prompt_hash: str,
) -> dict[str, Any]:
    """Replay raw corpus actions with only dual-judge contribution labels."""

    corpus = actions_from_dual_judge_corpus(
        candidates_db=candidates_db,
        judgments_db=judgments_db,
        prompt_hash=prompt_hash,
    )
    payload = build_replay_payload(corpus.actions_by_session)
    payload["source"].update(
        {
            "kind": "dual_judge_raw_trace_replay",
            "truth_source": "dual_judge_segment_consensus",
            "truth_scope": (
                "posthoc contribution verdict on the same raw tool-use turn; "
                "not a Rule ① attribute or candidate-selection fact"
            ),
            "candidates_db": str(Path(candidates_db).resolve()),
            "judgments_db": str(Path(judgments_db).resolve()),
            **corpus.metadata,
        }
    )
    return payload


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--database-url")
    parser.add_argument("--session-id", action="append", default=[])
    parser.add_argument("--session-id-file", type=Path)
    parser.add_argument("--source-manifest", type=Path)
    parser.add_argument("--corpus-candidates-db", type=Path)
    parser.add_argument("--corpus-judgments-db", type=Path)
    parser.add_argument("--prompt-hash")
    parser.add_argument("--safety-input", type=Path)
    parser.add_argument("--safety-corpus-input", type=Path)
    parser.add_argument("--safety-e89-control-input", type=Path)
    parser.add_argument("--e89-selected-cells", type=Path)
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    session_ids = list(args.session_id)
    if args.session_id_file is not None:
        session_ids.extend(_session_ids_from_file(args.session_id_file))
    try:
        corpus_args = (
            args.corpus_candidates_db,
            args.corpus_judgments_db,
            args.prompt_hash,
        )
        has_corpus_args = any(value is not None for value in corpus_args)
        safety_inputs = (
            args.safety_input,
            args.safety_corpus_input,
            args.safety_e89_control_input,
        )
        if sum(value is not None for value in safety_inputs) > 1:
            raise ValueError("safety replay inputs cannot be combined")
        if args.source_manifest is not None:
            if (
                session_ids
                or args.database_url
                or has_corpus_args
                or any(value is not None for value in safety_inputs)
                or args.e89_selected_cells is not None
            ):
                raise ValueError("--source-manifest cannot be combined with another replay source")
            payload = replay_source_manifest(args.source_manifest)
        elif has_corpus_args:
            if not all(value is not None for value in corpus_args):
                raise ValueError(
                    "dual-judge replay requires candidates DB, judgments DB, and prompt hash"
                )
            if (
                session_ids
                or args.database_url
                or args.safety_input is not None
                or args.safety_e89_control_input is not None
                or args.e89_selected_cells is not None
            ):
                raise ValueError("dual-judge replay cannot be combined with another replay source")
            if args.safety_corpus_input is not None:
                payload = replay_safety_corpus_input(
                    args.safety_corpus_input,
                    candidates_db=args.corpus_candidates_db,
                    judgments_db=args.corpus_judgments_db,
                    prompt_hash=args.prompt_hash,
                )
            else:
                payload = replay_dual_judge_corpus(
                    candidates_db=args.corpus_candidates_db,
                    judgments_db=args.corpus_judgments_db,
                    prompt_hash=args.prompt_hash,
                )
        elif args.safety_corpus_input is not None:
            raise ValueError(
                "--safety-corpus-input requires candidates DB, judgments DB, and prompt hash"
            )
        elif args.safety_e89_control_input is not None:
            if args.e89_selected_cells is None:
                raise ValueError("--safety-e89-control-input requires --e89-selected-cells")
            if session_ids or args.database_url:
                raise ValueError(
                    "--safety-e89-control-input cannot be combined with a database source"
                )
            payload = replay_safety_e89_control_input(
                args.safety_e89_control_input,
                selected_cells_path=args.e89_selected_cells,
            )
        elif args.e89_selected_cells is not None:
            raise ValueError("--e89-selected-cells requires --safety-e89-control-input")
        elif args.safety_input is not None:
            if session_ids or args.database_url:
                raise ValueError("--safety-input cannot be combined with another replay source")
            payload = replay_safety_input(args.safety_input)
        else:
            if not args.database_url:
                raise ValueError(
                    "--database-url is required without --source-manifest or --safety-input"
                )
            payload = replay_database(
                database_url=args.database_url,
                session_ids=session_ids,
            )
    except (OSError, ValueError) as error:
        print(f"balance_rule1_replay: {type(error).__name__}: {error}", file=sys.stderr)
        return 2

    rendered = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.output is None:
        sys.stdout.write(rendered)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
