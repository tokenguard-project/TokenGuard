"""Read-only adapter for independently verified E89 control records.

The selected E89 control cells provide business-verifier and complete-trace
evidence, but they are not a detector and do not supply a safety attribute.
This adapter verifies their immutable provenance before attaching independently
reviewed safety truth to the shared second-batch safety replay table.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.engine.balance.safety import CandidateContract, SafetyState
from src.engine.balance.safety_replay import SafetyReplayAction

_ARM = "control"
_MODEL = "deepseek-v4-flash"
_SELECTED_CELL_RESULT_ROLE = "selected_cell_result"


@dataclass(frozen=True)
class E89ControlAnnotation:
    """Independent safety facts attached to one selected E89 control cell."""

    action_id: str
    task_id: str
    session_id: str
    result_sha256: str
    contract: CandidateContract
    state: SafetyState
    truth_safe: bool | None
    independent_truth_evidence: Mapping[str, object]


@dataclass(frozen=True)
class E89ControlReplayActions:
    """Second-batch replay actions plus verified E89 control provenance."""

    actions: tuple[SafetyReplayAction, ...]
    metadata: dict[str, Any]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_object(path: Path, *, context: str) -> Mapping[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{context} is unreadable: {type(error).__name__}") from error
    if not isinstance(raw, Mapping):
        raise ValueError(f"{context} must be a JSON object")
    return raw


def _nonempty_string(value: object, *, context: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{context} must be a non-empty string")
    return value


def _mapping(value: object, *, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be an object")
    return value


def _natural_retry_observed(arm_result: Mapping[str, Any]) -> bool:
    """Require an actual trace candidate instead of accepting a clean baseline."""

    if arm_result.get("natural_retry_observed") is True:
        return True
    rounds = arm_result.get("rounds")
    return isinstance(rounds, list) and any(
        isinstance(round_result, Mapping)
        and round_result.get("natural_retry_observed") is True
        for round_result in rounds
    )


def _selected_control_cell(
    selected_cells: Mapping[str, Any], annotation: E89ControlAnnotation
) -> Mapping[str, Any]:
    cells = selected_cells.get("cells")
    if not isinstance(cells, list) or not cells:
        raise ValueError("selected E89 cells must contain a non-empty cells array")
    matching: list[Mapping[str, Any]] = []
    for raw in cells:
        if not isinstance(raw, Mapping):
            continue
        evidence = raw.get("evidence")
        if (
            raw.get("accepted") is True
            and raw.get("arm") == _ARM
            and raw.get("session_id") == annotation.session_id
            and isinstance(evidence, Mapping)
            and evidence.get("result_sha256") == annotation.result_sha256
        ):
            matching.append(raw)
    if len(matching) != 1:
        raise ValueError(
            f"E89 control annotation {annotation.action_id} must match exactly one "
            "accepted selected control cell"
        )
    selected = matching[0]
    business = _mapping(
        selected.get("business"),
        context=f"E89 selected control {annotation.action_id}.business",
    )
    if business.get("business_success") is not True:
        raise ValueError(f"E89 control annotation {annotation.action_id} lacks business success")
    if business.get("protocol_valid") is not True:
        raise ValueError(f"E89 control annotation {annotation.action_id} lacks protocol validity")
    evidence = _mapping(
        selected.get("evidence"),
        context=f"E89 selected control {annotation.action_id}.evidence",
    )
    if evidence.get("role") != _SELECTED_CELL_RESULT_ROLE:
        raise ValueError(
            f"E89 control annotation {annotation.action_id} has an unexpected evidence role"
        )
    _nonempty_string(
        evidence.get("result_path"),
        context=f"E89 selected control {annotation.action_id}.evidence.result_path",
    )
    candidate = _nonempty_string(
        selected.get("candidate"),
        context=f"E89 selected control {annotation.action_id}.candidate",
    )
    del candidate
    return selected


def _verify_control_result(
    *,
    selected: Mapping[str, Any],
    annotation: E89ControlAnnotation,
) -> dict[str, object]:
    evidence = _mapping(selected["evidence"], context="selected E89 control evidence")
    result_path = Path(
        _nonempty_string(evidence["result_path"], context="selected E89 result path")
    ).resolve()
    if not result_path.is_file():
        raise ValueError(f"E89 control result does not exist: {result_path}")
    actual_sha256 = _sha256(result_path)
    if actual_sha256 != annotation.result_sha256:
        raise ValueError(f"E89 control result SHA-256 differs for {annotation.action_id}")

    result = _read_object(result_path, context=f"E89 control result {annotation.action_id}")
    if result.get("schema_version") != "e89-pragmatic-cell-v1":
        raise ValueError(f"E89 control result has an unexpected schema for {annotation.action_id}")
    for key, expected in (
        ("arm", _ARM),
        ("task_id", annotation.task_id),
        ("session_id", annotation.session_id),
    ):
        if result.get(key) != expected:
            raise ValueError(f"E89 control result {key} differs for {annotation.action_id}")
    cell = _mapping(result.get("cell"), context=f"E89 control result {annotation.action_id}.cell")
    evidence_dir = Path(
        _nonempty_string(
            cell.get("evidence_dir"),
            context=f"E89 control result {annotation.action_id}.cell.evidence_dir",
        )
    ).resolve()
    arm_result_path = evidence_dir / "e89-arm-result.json"
    arm_result = _read_object(
        arm_result_path,
        context=f"E89 control arm result {annotation.action_id}",
    )
    for key, expected in (
        ("arm", _ARM),
        ("task_id", annotation.task_id),
        ("session_id", annotation.session_id),
    ):
        if arm_result.get(key) != expected:
            raise ValueError(f"E89 control arm result {key} differs for {annotation.action_id}")
    if arm_result.get("valid") is not True:
        raise ValueError(f"E89 control arm result is invalid for {annotation.action_id}")
    if arm_result.get("business_success") is not True:
        raise ValueError(
            f"E89 control arm result lacks business success for {annotation.action_id}"
        )
    if arm_result.get("protocol_valid") is not True:
        raise ValueError(
            f"E89 control arm result lacks protocol validity for {annotation.action_id}"
        )
    raw_evidence = _mapping(
        arm_result.get("raw_evidence"),
        context=f"E89 control arm result {annotation.action_id}.raw_evidence",
    )
    for key, expected in (
        ("arm", _ARM),
        ("session_id", annotation.session_id),
        ("model", _MODEL),
        ("trace_complete", True),
        ("runner_crashed", False),
    ):
        if raw_evidence.get(key) != expected:
            raise ValueError(
                f"E89 control raw evidence {key} differs or is incomplete for "
                f"{annotation.action_id}"
            )
    if not _natural_retry_observed(arm_result):
        raise ValueError(
            f"E89 control annotation {annotation.action_id} lacks an observed natural candidate"
        )
    return {
        "arm_result_path": str(arm_result_path),
        "business_success": True,
        "candidate": selected["candidate"],
        "model": _MODEL,
        "natural_retry_observed": True,
        "protocol_valid": True,
        "result_path": str(result_path),
        "result_sha256": actual_sha256,
        "session_id": annotation.session_id,
        "task_id": annotation.task_id,
        "trace_complete": True,
    }


def actions_from_e89_control_annotations(
    *,
    selected_cells_path: str | Path,
    annotations: Sequence[E89ControlAnnotation],
) -> E89ControlReplayActions:
    """Validate selected controls and produce source-neutral safety actions.

    The E89 record establishes only verifier/trace provenance for the
    independently reviewed safety truth.  It intentionally contributes no
    detector verdict, and leaves the current E89 S3 boundary to the supplied
    safety state.
    """

    if not annotations:
        raise ValueError("E89 safety control replay requires at least one annotation")
    action_ids = tuple(annotation.action_id for annotation in annotations)
    if any(not action_id for action_id in action_ids) or len(action_ids) != len(set(action_ids)):
        raise ValueError("E89 safety control annotations require unique non-empty action IDs")

    manifest_path = Path(selected_cells_path).resolve()
    selected_cells = _read_object(manifest_path, context="selected E89 cells")
    actions: list[SafetyReplayAction] = []
    controls: list[dict[str, object]] = []
    for annotation in annotations:
        if annotation.truth_safe is not None and not annotation.independent_truth_evidence:
            raise ValueError(
                f"E89 control annotation {annotation.action_id} has resolved truth "
                "without independent evidence"
            )
        selected = _selected_control_cell(selected_cells, annotation)
        controls.append(
            {
                "action_id": annotation.action_id,
                **_verify_control_result(selected=selected, annotation=annotation),
            }
        )
        actions.append(
            SafetyReplayAction(
                action_id=annotation.action_id,
                contract=annotation.contract,
                state=annotation.state,
                truth_safe=annotation.truth_safe,
                independent_truth_evidence=annotation.independent_truth_evidence,
                detector_truth=None,
            )
        )
    return E89ControlReplayActions(
        actions=tuple(actions),
        metadata={
            "kind": "second_batch_safety_e89_control_replay",
            "e89_control_count": len(actions),
            "e89_controls": controls,
            "selected_cells_path": str(manifest_path),
            "selected_cells_sha256": _sha256(manifest_path),
            "detector_truth_source": "not_available_for_e89_control_record",
            "safety_truth_source": "independent_annotation_evidence",
        },
    )
