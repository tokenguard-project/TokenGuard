# -*- coding: utf-8 -*-
"""Read-only RQ4 bypass audit for historical attribution and operation coverage.

This is a standalone verification entry point.  It never opens the raw event
store, never runs the release pipeline and never writes a file.  It only
consumes compact row iterators supplied by the caller and returns plain dicts.

Two frozen RQ3 behaviours are unsafe as RQ4 inputs and are exposed here:

* ``score_all_closing.infer_red_subtype`` defaults every unmapped detector to
  ``A.1``.  ``idle_loop`` and ``blind_retry`` are really ``C.1`` and
  ``create_existing`` is really ``B.1``.
* ``compute_benchmark_842.classify_op("", "", "tool")`` silently buckets a tool
  with no operation map into ``Agent 回复``.

``audit_prediction`` reports the attribution difference for review, while
``validate_operations`` / ``audit_inputs`` refuse to run unless every in-scope
tool unit has a non-empty, conflict-free operation mapping.  A failed coverage
check never yields a layered RQ4 explanation, and no frozen table, score or
reward is ever recomputed or written back.
"""
from __future__ import annotations

import re
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
for _path in (str(_ROOT), str(_HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from compute_benchmark_842 import classify_op  # noqa: E402
from src.engine.evaluation.units import taxonomy_variant  # noqa: E402

__all__ = [
    "MATCH",
    "MISMATCH",
    "UNRESOLVED",
    "audit_prediction",
    "validate_operations",
    "audit_inputs",
    "classify_op",
]

MATCH = "match"
MISMATCH = "mismatch"
UNRESOLVED = "unresolved"

# Only these detectors may be upgraded to ``<name>:v1`` without an explicit
# kind.  Every other detector, including ``known_premise``, needs evidence.
_BLIND_V1 = {
    "idle_loop": "idle_loop:v1",
    "blind_retry": "blind_retry:v1",
    "create_existing": "create_existing:v1",
}

# ``known_premise`` must declare its paper variant.  Reuse the structural
# rationale convention that ``taxonomy_variant`` already understands.
_KNOWN_PREMISE_BASIS = re.compile(r"^structural: known_premise (C\.[12]);")

_REPLY_KIND = "reply"
_TOOL_KINDS = frozenset({"tool", "event", "other"})
_MODEL_PREFIX = "model:"

# ``det_string`` renders ``<detector>:<detail>`` joined by ``;``.
_DETECTOR_SPLIT = re.compile(r"[;,]")


def _detector_names(detector: str) -> list[str]:
    """Split a detector string into unique names, dropping any detail suffix."""
    names: list[str] = []
    for token in _DETECTOR_SPLIT.split(str(detector or "")):
        token = token.strip()
        if not token:
            continue
        name = token.split(":", 1)[0].strip()
        if name and name not in names:
            names.append(name)
    return names


def _known_premise_basis(rationale: str | None) -> str | None:
    match = _KNOWN_PREMISE_BASIS.match(rationale or "")
    return match.group(1) if match else None


def _resolve_kind(kind: str, rationale: str | None,
                  action_class: str | None) -> str | None:
    kind = str(kind).strip()
    if not kind:
        return None
    if kind == "known_premise:v1" and _known_premise_basis(rationale) is None:
        return None
    return taxonomy_variant("structural", kind, action_class, rationale)


def audit_prediction(detector: str, old: str, *, kind: str | None = None,
                     rationale: str | None = None,
                     action_class: str | None = None) -> tuple[str, str | None, str]:
    """Return ``(old value, bypass suggestion, status)`` for one prediction.

    ``status`` is ``match`` when the taxonomy agrees with ``old``, ``mismatch``
    when it disagrees and ``unresolved`` when no variant can be stated without
    guessing.  Unknown detectors and ambiguous multi-detector strings stay
    ``unresolved``; ``A.1`` is never used as a fallback.
    """
    old_value = str(old)
    if kind is not None:
        suggestion = _resolve_kind(kind, rationale, action_class)
    else:
        names = _detector_names(detector)
        suggestions: list[str | None] = []
        for name in names:
            if name in _BLIND_V1:
                suggestions.append(
                    _resolve_kind(_BLIND_V1[name], rationale, action_class))
            elif name == "known_premise":
                if _known_premise_basis(rationale) is None:
                    suggestions.append(None)
                else:
                    suggestions.append(
                        _resolve_kind("known_premise:v1", rationale, action_class))
            else:
                suggestions.append(None)
        resolved = {value for value in suggestions if value is not None}
        if (not names or any(value is None for value in suggestions)
                or len(resolved) != 1):
            suggestion = None
        else:
            suggestion = resolved.pop()
    if suggestion is None:
        status = UNRESOLVED
    elif suggestion == old_value:
        status = MATCH
    else:
        status = MISMATCH
    return (old_value, suggestion, status)


def _mapping_value(row: Mapping[str, str]) -> tuple[str, str]:
    return (str(row.get("operation") or ""), str(row.get("tool_name_raw") or ""))


def _index_mapping(mapping: Iterable[Mapping[str, str]]) -> dict[str, tuple[str, str]]:
    """Index operation rows by unit; identical rows merge, conflicts raise."""
    index: dict[str, tuple[str, str]] = {}
    for row in mapping:
        unit = str(row.get("unit") or "").strip()
        if not unit:
            raise ValueError("operation mapping row is missing a unit id")
        value = _mapping_value(row)
        previous = index.get(unit)
        if previous is None:
            index[unit] = value
        elif previous != value:
            raise ValueError(
                f"unit {unit!r} has conflicting operation mappings: "
                f"{previous!r} != {value!r}")
    return index


def _unit_and_kind(row: Mapping[str, str]) -> tuple[str, str]:
    unit = str(row.get("unit") or "").strip()
    if not unit:
        raise ValueError("unit row is missing a unit id")
    raw_kind = row.get("unit_kind")
    unit_kind = str(raw_kind).strip() if raw_kind is not None else ""
    if unit.startswith(_MODEL_PREFIX) or unit_kind == _REPLY_KIND:
        return unit, _REPLY_KIND
    if not unit_kind or unit_kind in _TOOL_KINDS:
        return unit, "tool"
    raise ValueError(f"unit {unit!r} has unknown unit_kind {unit_kind!r}")


def _validate_units(unit_rows: Iterable[Mapping[str, str]],
                    index: Mapping[str, tuple[str, str]]) -> dict[str, int]:
    tools = replies = resolved = 0
    for row in unit_rows:
        unit, unit_type = _unit_and_kind(row)
        if unit_type == _REPLY_KIND:
            replies += 1
            continue
        tools += 1
        entry = index.get(unit)
        if entry is None:
            raise ValueError(f"tool unit {unit!r} has no operation mapping")
        if not entry[0].strip():
            raise ValueError(f"tool unit {unit!r} has an empty operation mapping")
        resolved += 1
    return {"tools": tools, "replies": replies, "resolved_tools": resolved}


def validate_operations(units: Iterable[Mapping[str, str]],
                        mapping: Iterable[Mapping[str, str]]) -> dict[str, int]:
    """Require a non-empty operation for every passed-in tool unit.

    Only confirmed replies may appear without a mapping.  A missing tool, an
    empty operation and an unknown unit kind all raise ``ValueError`` naming the
    offending unit, so a partial mapping can never slip through.
    """
    index = _index_mapping(mapping)
    return _validate_units(list(units), index)


def _fp_attribution(unit_rows: Iterable[Mapping[str, str]],
                    index: Mapping[str, tuple[str, str]]) -> dict[str, object]:
    fp_units = 0
    actual: dict[str, int] = {}
    counterfactual: dict[str, int] = {}
    differences: list[dict[str, str]] = []
    empty_bucket = classify_op("", "", "tool")
    for row in unit_rows:
        if str(row.get("result") or "") != "FP":
            continue
        fp_units += 1
        unit = str(row.get("unit") or "").strip()
        operation, raw = index.get(unit, ("", ""))
        actual_bucket = classify_op(operation, raw, "tool")
        actual[actual_bucket] = actual.get(actual_bucket, 0) + 1
        counterfactual[empty_bucket] = counterfactual.get(empty_bucket, 0) + 1
        if actual_bucket != empty_bucket:
            differences.append({
                "unit": unit,
                "counterfactual": empty_bucket,
                "actual": actual_bucket,
            })
    differences.sort(key=lambda item: item["unit"])
    return {
        "fp_units": fp_units,
        "actual": dict(sorted(actual.items())),
        "counterfactual_missing": dict(sorted(counterfactual.items())),
        "differences": differences,
    }


def audit_inputs(units: Iterable[Mapping[str, str]],
                 mapping: Iterable[Mapping[str, str]]) -> dict[str, object]:
    """Return coverage and FP attribution only after coverage has passed.

    If any in-scope tool lacks a non-empty operation, ``validate_operations``
    raises first and no attribution table is produced.  This is what blocks the
    J1 missing-map counterfactual from folding every tool into ``Agent 回复``.
    """
    unit_rows = list(units)
    index = _index_mapping(mapping)
    coverage = _validate_units(unit_rows, index)
    return {
        "coverage": coverage,
        "fp_attribution": _fp_attribution(unit_rows, index),
    }
