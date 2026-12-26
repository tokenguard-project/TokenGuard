# -*- coding: utf-8 -*-
"""Offline tests for the standalone RQ4 input audit.

Everything here is minimal and synthetic.  The J1 corpus is referenced only as
a review cross-check (7 idle_loop false predictions previously attributed to
A.1, and the 10997-TP "everything is a reply" counterfactual when the operation
map is missing).  No frozen table, score, reward, real trajectory, model or
process is read or written: the tests only assert that the new read-only entry
points flag or block those cases and never mutate their inputs.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import MappingProxyType

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))

import rq4_input_audit as audit  # noqa: E402
import compute_benchmark_842 as cb  # noqa: E402
import score_all_closing as legacy  # noqa: E402
from src.engine.evaluation.units import taxonomy_variant  # noqa: E402


# ---------------------------------------------------------------------------
# AC16: the legacy prediction attribution really is wrong (red evidence).
# ---------------------------------------------------------------------------
def test_legacy_infer_red_subtype_defaults_to_a1() -> None:
    # Characterization of the old path, not a target: it files idle_loop,
    # blind_retry, create_existing and any unmapped detector under A.1.
    assert legacy.infer_red_subtype([("idle_loop",)]) == "A.1"
    assert legacy.infer_red_subtype([("blind_retry",)]) == "A.1"
    assert legacy.infer_red_subtype([("create_existing",)]) == "A.1"
    assert legacy.infer_red_subtype([("repetition_read",)]) == "A.1"
    # The RQ4 taxonomy disagrees, which is exactly the AC16 conflict.
    assert taxonomy_variant("structural", "idle_loop:v1", None) == "C.1"
    assert taxonomy_variant("structural", "blind_retry:v1", None) == "C.1"
    assert taxonomy_variant("structural", "create_existing:v1", None) == "B.1"
    # Without evidence there is no variant at all; A.1 must not be guessed.
    assert taxonomy_variant("structural", "repetition_read", None) is None


@pytest.mark.parametrize(
    ("detector", "old", "expected"),
    [
        ("idle_loop", "A.1", ("A.1", "C.1", "mismatch")),
        ("idle_loop", "C.1", ("C.1", "C.1", "match")),
        ("blind_retry", "A.1", ("A.1", "C.1", "mismatch")),
        ("blind_retry", "C.1", ("C.1", "C.1", "match")),
        ("create_existing", "A.1", ("A.1", "B.1", "mismatch")),
        ("create_existing", "B.1", ("B.1", "B.1", "match")),
    ],
)
def test_audit_prediction_whitelisted_detectors(
    detector: str, old: str, expected: tuple[str, str | None, str]
) -> None:
    assert audit.audit_prediction(detector, old) == expected


def test_audit_prediction_known_premise_needs_declared_basis() -> None:
    c1 = "structural: known_premise C.1; user restated a premise already given"
    assert audit.audit_prediction("known_premise", "A.1", rationale=c1) == (
        "A.1", "C.1", "mismatch")
    assert audit.audit_prediction("known_premise", "C.1", rationale=c1) == (
        "C.1", "C.1", "match")
    c2 = "structural: known_premise C.2; contradicted an earlier contract"
    assert audit.audit_prediction("known_premise", "C.2", rationale=c2) == (
        "C.2", "C.2", "match")
    # No explicit C.1/C.2 basis: unresolved, neither C.2 nor A.1 is guessed.
    assert audit.audit_prediction("known_premise", "C.2") == ("C.2", None, "unresolved")
    assert audit.audit_prediction("known_premise", "A.1", rationale="") == (
        "A.1", None, "unresolved")


@pytest.mark.parametrize(
    "detector",
    ["repetition_read", "web_repeat", "wrapper_configuration_retry", "noop_write", ""],
)
def test_audit_prediction_unknown_is_unresolved(detector: str) -> None:
    # None of these are on the blind :v1 whitelist; the audit refuses to guess A.1.
    assert audit.audit_prediction(detector, "A.1") == ("A.1", None, "unresolved")


def test_audit_prediction_multiple_detectors() -> None:
    # Conflicting detectors are ambiguous, not resolved to either side.
    assert audit.audit_prediction("idle_loop;noop_write", "A.1") == (
        "A.1", None, "unresolved")
    # Detectors that agree on the variant are not ambiguous.
    assert audit.audit_prediction("idle_loop;blind_retry", "A.1") == (
        "A.1", "C.1", "mismatch")
    # A detector string carrying its observed detail still resolves by name.
    assert audit.audit_prediction("idle_loop:A.1", "A.1") == (
        "A.1", "C.1", "mismatch")


def test_audit_prediction_explicit_kind_uses_taxonomy() -> None:
    assert audit.audit_prediction("rule", "A.1", kind="idle_loop:v1") == (
        "A.1", "C.1", "mismatch")
    assert audit.audit_prediction("rule", "B.1", kind="noop_write:v1") == (
        "B.1", "B.1", "match")
    # Unknown explicit kinds stay unresolved instead of being coerced.
    assert audit.audit_prediction("rule", "A.1", kind="made_up:v9") == (
        "A.1", None, "unresolved")
    # known_premise is guarded even when the kind is supplied explicitly.
    assert audit.audit_prediction("rule", "C.2", kind="known_premise:v1") == (
        "C.2", None, "unresolved")


def test_audit_prediction_action_class_reaches_taxonomy() -> None:
    # repetition_read:v1 is A.1 only for observation-style actions.
    assert audit.audit_prediction(
        "rule", "A.1", kind="repetition_read:v1", action_class="file_read",
    ) == ("A.1", "A.1", "match")
    assert audit.audit_prediction(
        "rule", "A.1", kind="repetition_read:v1", action_class="write",
    ) == ("A.1", None, "unresolved")


def test_audit_prediction_is_deterministic() -> None:
    first = audit.audit_prediction("idle_loop", "A.1")
    second = audit.audit_prediction("idle_loop", "A.1")
    assert first == second


# ---------------------------------------------------------------------------
# AC17: per-tool operation coverage.
# ---------------------------------------------------------------------------
def test_validate_operations_counts_tools_and_replies() -> None:
    units = [
        {"unit": "u1", "unit_kind": "tool"},
        {"unit": "u2", "unit_kind": "event"},
        {"unit": "model:trace:m0001", "unit_kind": "reply"},
    ]
    mapping = [
        {"unit": "u1", "operation": "file_read", "tool_name_raw": "Read"},
        {"unit": "u2", "operation": "shell_command", "tool_name_raw": "Bash"},
    ]
    units_before, mapping_before = copy.deepcopy(units), copy.deepcopy(mapping)
    assert audit.validate_operations(units, mapping) == {
        "tools": 2, "replies": 1, "resolved_tools": 2}
    assert units == units_before
    assert mapping == mapping_before


def test_validate_operations_blocks_one_missing_tool() -> None:
    units = [
        {"unit": "read-1", "unit_kind": "tool"},
        {"unit": "write-1", "unit_kind": "tool"},
    ]
    mapping = [{"unit": "read-1", "operation": "file_read"}]
    with pytest.raises(ValueError, match="write-1"):
        audit.validate_operations(units, mapping)


def test_validate_operations_blocks_all_missing_tools() -> None:
    units = [{"unit": "lonely-tool", "unit_kind": "tool"}]
    with pytest.raises(ValueError, match="lonely-tool"):
        audit.validate_operations(units, [])


def test_validate_operations_blocks_empty_operation() -> None:
    units = [{"unit": "empty-op", "unit_kind": "tool"}]
    mapping = [{"unit": "empty-op", "operation": "", "tool_name_raw": "Bash"}]
    with pytest.raises(ValueError, match="empty-op.*empty operation mapping"):
        audit.validate_operations(units, mapping)


def test_validate_operations_rejects_conflicting_mapping() -> None:
    mapping = [
        {"unit": "dup", "operation": "file_read"},
        {"unit": "dup", "operation": "shell_command"},
    ]
    with pytest.raises(ValueError, match="dup.*conflicting"):
        audit.validate_operations([{"unit": "dup", "unit_kind": "tool"}], mapping)


def test_validate_operations_merges_identical_mapping() -> None:
    mapping = [
        {"unit": "dup", "operation": "file_read", "tool_name_raw": "Read"},
        {"unit": "dup", "operation": "file_read", "tool_name_raw": "Read"},
    ]
    assert audit.validate_operations(
        [{"unit": "dup", "unit_kind": "tool"}], mapping)["resolved_tools"] == 1


def test_confirmed_reply_needs_no_mapping() -> None:
    replies = [
        {"unit": "model:trace:m0001", "unit_kind": "reply"},
        {"unit": "reply-7", "unit_kind": "reply"},
    ]
    assert audit.validate_operations(replies, []) == {
        "tools": 0, "replies": 2, "resolved_tools": 0}


def test_unknown_unit_kind_raises_with_unit() -> None:
    units = [{"unit": "mystery-9", "unit_kind": "mystery"}]
    mapping = [{"unit": "mystery-9", "operation": "file_read"}]
    with pytest.raises(ValueError, match="mystery-9.*unknown unit_kind"):
        audit.validate_operations(units, mapping)


def test_precomputed_mapping_only_is_enough() -> None:
    mapping = [{"unit": "u1", "operation": "search", "tool_name_raw": "Grep"}]
    assert audit.validate_operations([{"unit": "u1", "unit_kind": "tool"}], mapping) == {
        "tools": 1, "replies": 0, "resolved_tools": 1}


def test_validate_operations_is_deterministic() -> None:
    units = [{"unit": "u1", "unit_kind": "tool"}]
    mapping = [{"unit": "u1", "operation": "file_read"}]
    assert audit.validate_operations(units, mapping) == audit.validate_operations(
        units, mapping)


# ---------------------------------------------------------------------------
# Old shared classifier: golden behavior must not drift.
# ---------------------------------------------------------------------------
def test_classify_op_empty_mapping_falls_back_to_reply() -> None:
    assert cb.classify_op("", "", "tool") == "Agent 回复"
    # The audit reuses the frozen classifier, so buckets cannot silently drift.
    for op in ("file_read", "search", "file_edit", "shell_command",
               "generic_tool", "read_only_query"):
        assert audit.classify_op(op, "x", "tool") == cb.classify_op(op, "x", "tool")


# ---------------------------------------------------------------------------
# audit_inputs: coverage + FP attribution, withheld when coverage fails.
# ---------------------------------------------------------------------------
def test_audit_inputs_reports_fp_attribution_when_coverage_passes() -> None:
    units = [
        {"unit": "u1", "unit_kind": "tool", "result": "FP"},
        {"unit": "u2", "unit_kind": "tool", "result": "TP"},
        {"unit": "model:trace:m0001", "unit_kind": "reply", "result": "FP"},
    ]
    mapping = [
        {"unit": "u1", "operation": "file_read", "tool_name_raw": "Read"},
        {"unit": "u2", "operation": "shell_command", "tool_name_raw": "Bash"},
    ]
    units_before, mapping_before = copy.deepcopy(units), copy.deepcopy(mapping)
    out = audit.audit_inputs(units, mapping)
    assert out["coverage"] == {"tools": 2, "replies": 1, "resolved_tools": 2}
    fp = out["fp_attribution"]
    assert fp["fp_units"] == 2
    assert fp["actual"] == {"读文件": 1, "Agent 回复": 1}
    assert fp["counterfactual_missing"] == {"Agent 回复": 2}
    diffs = {d["unit"]: d for d in fp["differences"]}
    assert diffs["u1"]["counterfactual"] == "Agent 回复"
    assert diffs["u1"]["actual"] == "读文件"
    # A reply is correctly a reply under both views, so it is not a difference.
    assert "model:trace:m0001" not in diffs
    assert units == units_before
    assert mapping == mapping_before


def test_audit_inputs_withholds_attribution_when_coverage_fails() -> None:
    units = [{"unit": "lonely-fp", "unit_kind": "tool", "result": "FP"}]
    units_before = copy.deepcopy(units)
    with pytest.raises(ValueError, match="lonely-fp"):
        audit.audit_inputs(units, [])
    assert units == units_before


def test_missing_map_counterfactual_cannot_emit_attribution() -> None:
    # J1's missing-map counterfactual funneled all 10997 TPs into "Agent 回复".
    # The standalone gate must refuse the run before any attribution exists.
    tp_units = [{"unit": f"tp-{i}", "unit_kind": "tool", "result": "TP"}
                for i in range(3)]
    frozen = copy.deepcopy(tp_units)
    with pytest.raises(ValueError):
        audit.audit_inputs(tp_units, [])
    assert tp_units == frozen


# ---------------------------------------------------------------------------
# J1 review cross-check: the seven idle_loop predictions stay a separate diff.
# ---------------------------------------------------------------------------
def test_j1_seven_idle_loop_fp_predictions_are_a_mismatch() -> None:
    results = [audit.audit_prediction("idle_loop", "A.1") for _ in range(7)]
    assert len(results) == 7
    assert {r[1] for r in results} == {"C.1"}
    assert {r[2] for r in results} == {"mismatch"}
    # Unrecognised predictions are listed separately instead of folded into A.1.
    assert audit.audit_prediction("unclassified", "A.1")[2] == "unresolved"


def test_read_only_proxy_inputs_are_accepted() -> None:
    units = [MappingProxyType({"unit": "u1", "unit_kind": "tool", "result": "FP"})]
    mapping = [MappingProxyType(
        {"unit": "u1", "operation": "file_read", "tool_name_raw": "Read"})]
    out = audit.audit_inputs(units, mapping)
    assert out["coverage"]["resolved_tools"] == 1
    assert out["fp_attribution"]["fp_units"] == 1
