"""Independent, call-level scoring for finalized RQ1 annotations."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from typing import Any

_VERDICTS = frozenset({"REDUNDANT", "NOT_REDUNDANT", "CANNOT_DECIDE"})
_MATRIX_KEYS = ("tp", "fp", "fn", "tn")


def _record(value: Any, *, kind: str) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if hasattr(value, "__dict__"):
        return dict(vars(value))
    raise TypeError(f"{kind} rows must be mappings or record objects")


def _call_id(row: Mapping[str, Any], *, kind: str) -> str:
    value = row.get("call_id")
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{kind} rows require a non-empty call_id")
    return value


def _indexed_rows(rows: Sequence[Any], *, kind: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for value in rows:
        row = _record(value, kind=kind)
        call_id = _call_id(row, kind=kind)
        if call_id in indexed:
            raise ValueError(f"duplicate call_id {call_id!r} in {kind}")
        indexed[call_id] = row
    return indexed


def _require_same_call_ids(
    calls: Mapping[str, Any],
    rows: Mapping[str, Any],
    *,
    kind: str,
) -> None:
    missing = sorted(set(calls) - set(rows))
    extra = sorted(set(rows) - set(calls))
    if missing or extra:
        raise ValueError(
            f"call ID sets differ for {kind}: missing={missing}, extra={extra}"
        )


def _binary_label(value: Any, *, call_id: str) -> int:
    if type(value) is bool:
        return int(value)
    if type(value) is int and value in {0, 1}:
        return value
    raise ValueError(f"annotation for call {call_id!r} must have a binary y label")


def _validate_predictions(
    calls: Mapping[str, Any],
    predictions: Mapping[str, dict[str, Any]],
) -> dict[str, bool]:
    _require_same_call_ids(calls, predictions, kind="predictions")
    predicted: dict[str, bool] = {}
    for call_id, row in predictions.items():
        verdict = row.get("verdict")
        if not isinstance(verdict, str) or verdict not in _VERDICTS:
            raise ValueError(
                f"prediction for call {call_id!r} has invalid verdict {verdict!r}"
            )
        is_redundant = verdict == "REDUNDANT"
        if "predicted" in row and row["predicted"] is not is_redundant:
            raise ValueError(
                f"prediction for call {call_id!r} conflicts with verdict {verdict!r}"
            )
        predicted[call_id] = is_redundant
    return predicted


def _validate_annotations(
    calls: Mapping[str, Any],
    annotations: Mapping[str, dict[str, Any]],
) -> dict[str, int]:
    _require_same_call_ids(calls, annotations, kind="final annotations")
    labels: dict[str, int] = {}
    for call_id, row in annotations.items():
        if row.get("finalized") is not True:
            raise ValueError(f"annotation for call {call_id!r} is not finalized")
        if "y" not in row:
            raise ValueError(
                f"final annotation for call {call_id!r} is missing binary y"
            )
        labels[call_id] = _binary_label(row["y"], call_id=call_id)
    return labels


def _empty_matrix() -> dict[str, int]:
    return {key: 0 for key in _MATRIX_KEYS}


def _observe(matrix: dict[str, int], *, truth: int, predicted: bool) -> None:
    if truth == 1:
        matrix["tp" if predicted else "fn"] += 1
    else:
        matrix["fp" if predicted else "tn"] += 1


def _metrics(matrix: Mapping[str, int]) -> dict[str, float | None]:
    tp, fp, fn = matrix["tp"], matrix["fp"], matrix["fn"]
    precision_denominator = tp + fp
    recall_denominator = tp + fn
    f1_denominator = 2 * tp + fp + fn
    return {
        "precision": tp / precision_denominator if precision_denominator else None,
        "recall": tp / recall_denominator if recall_denominator else None,
        "f1": 2 * tp / f1_denominator if f1_denominator else None,
    }


def _source_group(call: Mapping[str, Any]) -> str:
    source = str(call.get("source") or "").strip()
    subset = str(
        call.get("subset")
        or call.get("dataset")
        or (
            call.get("channel")
            if source.casefold() in {"apb", "agentprocessbench"}
            else ""
        )
        or ""
    ).strip()
    if source.casefold() in {"apb", "agentprocessbench"} and subset:
        normalized_subset = subset.casefold().replace("-", "_")
        return "gaia_dev" if normalized_subset == "gaia" else normalized_subset
    return source or subset or "unknown"


def _group_value(call: Mapping[str, Any], *fields: str) -> str:
    for field in fields:
        value = call.get(field)
        if value is not None and str(value).strip():
            return str(value).strip()
    return "unknown"


def _group_summaries(
    rows: Sequence[tuple[str, Mapping[str, Any], dict[str, Any], int, bool]],
    *,
    key_function,
) -> dict[str, dict[str, Any]]:
    matrices: dict[str, dict[str, int]] = {}
    undecided: Counter[str] = Counter()
    for call_id, call, prediction, truth, predicted in rows:
        key = key_function(call)
        matrix = matrices.setdefault(key, _empty_matrix())
        _observe(matrix, truth=truth, predicted=predicted)
        if prediction["verdict"] == "CANNOT_DECIDE":
            undecided[key] += 1
    return {
        key: {
            "call_count": sum(matrix.values()),
            "matrix": {**matrix, "total": sum(matrix.values())},
            "metrics": _metrics(matrix),
            "cannot_decide_count": undecided[key],
        }
        for key, matrix in sorted(matrices.items())
    }


def _positive_type_counts(
    predictions: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, int]]:
    by_category: Counter[str] = Counter()
    by_detector_type: Counter[str] = Counter()
    for prediction in predictions.values():
        if prediction["verdict"] != "REDUNDANT":
            continue
        by_category[str(prediction.get("category") or "unknown")] += 1
        by_detector_type[str(prediction.get("detector_type") or "unknown")] += 1
    return {
        "category": dict(sorted(by_category.items())),
        "detector_type": dict(sorted(by_detector_type.items())),
    }


def _review_row(
    call_id: str,
    call: Mapping[str, Any],
    prediction: Mapping[str, Any],
    annotation: Mapping[str, Any],
    *,
    truth: int,
    predicted: bool,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "call_id": call_id,
        "trace_id": call.get("trace_id"),
        "original_call_id": call.get("original_call_id"),
        "truth": truth,
        "predicted": predicted,
        "verdict": prediction["verdict"],
        "category": prediction.get("category"),
        "detector_type": prediction.get("detector_type"),
        "rationale": prediction.get("rationale"),
        "error_reason": prediction.get("error_reason"),
        "source_ref": call.get("source_ref"),
        "unit_kind": call.get("unit_kind"),
        "message_id": call.get("message_id"),
        "parent_message_id": call.get("parent_message_id"),
        "hit_timings": prediction.get("hit_timings"),
        "hits": prediction.get("hits"),
        "pre": prediction.get("pre"),
        "post_candidates": prediction.get("post_candidates"),
        "review_outcome": None,
        "review_notes": None,
    }
    for field in ("annotation_ref", "negative_feedback_ref"):
        if field in annotation:
            row[field] = annotation[field]
    return row


def score_predictions(
    calls: Sequence[Any],
    predictions: Sequence[Any],
    final_annotations: Sequence[Any],
) -> dict[str, Any]:
    """Score every call once against a complete, finalized binary label set.

    ``CANNOT_DECIDE`` is retained as an abstention in the audit fields and is
    scored as a negative prediction, so positive truth contributes an FN and
    negative truth contributes a TN. The input collections are never changed.
    """
    call_rows = _indexed_rows(calls, kind="calls")
    prediction_rows = _indexed_rows(predictions, kind="predictions")
    annotation_rows = _indexed_rows(final_annotations, kind="annotations")
    predicted = _validate_predictions(call_rows, prediction_rows)
    labels = _validate_annotations(call_rows, annotation_rows)

    matrix = _empty_matrix()
    scored_rows: list[tuple[str, Mapping[str, Any], dict[str, Any], int, bool]] = []
    cannot_decide_reasons: Counter[str] = Counter()
    fp_review: list[dict[str, Any]] = []
    fn_review: list[dict[str, Any]] = []
    for call_id in call_rows:
        call = call_rows[call_id]
        prediction = prediction_rows[call_id]
        annotation = annotation_rows[call_id]
        truth = labels[call_id]
        is_predicted = predicted[call_id]
        _observe(matrix, truth=truth, predicted=is_predicted)
        scored_rows.append((call_id, call, prediction, truth, is_predicted))
        if prediction["verdict"] == "CANNOT_DECIDE":
            reason = str(
                prediction.get("error_reason")
                or prediction.get("rationale")
                or "unspecified"
            )
            cannot_decide_reasons[reason] += 1
        if truth != int(is_predicted):
            review = _review_row(
                call_id,
                call,
                prediction,
                annotation,
                truth=truth,
                predicted=is_predicted,
            )
            (fp_review if is_predicted else fn_review).append(review)

    total = len(call_rows)
    matrix_with_total = {**matrix, "total": total}
    return {
        "status": "complete",
        "call_count": total,
        "matrix": matrix_with_total,
        "metrics": _metrics(matrix),
        "cannot_decide_count": sum(cannot_decide_reasons.values()),
        "cannot_decide_by_reason": dict(sorted(cannot_decide_reasons.items())),
        "by_unit_kind": _group_summaries(
            scored_rows,
            key_function=lambda call: _group_value(call, "unit_kind"),
        ),
        "by_source": _group_summaries(scored_rows, key_function=_source_group),
        "by_client": _group_summaries(
            scored_rows,
            key_function=lambda call: _group_value(
                call, "client", "channel", "dialect"
            ),
        ),
        "by_tool_family": _group_summaries(
            scored_rows,
            key_function=lambda call: _group_value(
                call, "tool_family", "tool_name_raw", "tool_name"
            ),
        ),
        "predicted_types": _positive_type_counts(prediction_rows),
        "fp_review": fp_review,
        "fn_review": fn_review,
    }
