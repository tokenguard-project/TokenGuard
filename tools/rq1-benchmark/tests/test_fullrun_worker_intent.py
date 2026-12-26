import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fullrun_intent import (canonical_request_hash, compare_request_rows, classify_intent_result,
                            package_intent_results)
from fullrun_worker import detector_type, merge_trace_results


def test_detector_type_mapping():
    assert detector_type("reuse_missed") == "A.2"
    assert detector_type("detour") == "F.4"
    assert detector_type("overfetch") == "F.1"
    assert detector_type("oversplit") == "F.2"
    assert detector_type("subagent_overdispatch") == "F.3"
    assert detector_type("ask_findable") == "F.5"
    assert detector_type("unverified_claim") == "F.6"
    assert detector_type("repetition_read") is None


def test_merge_trace_results_zero_hit_and_hits():
    shards = [
        {"trace": "T1", "ok": True, "units": ["U1"], "ineff_hits": [], "events": 4},
        {"trace": "T2", "ok": True, "units": ["U2"], "ineff_hits": [{"unit": "U2", "type": "F.1", "detector": "overfetch", "trace": "T2", "harness": "H"}], "events": 7},
        {"trace": "T3", "ok": False, "error": "boom", "events": 2},
    ]
    hits, complete = merge_trace_results(shards)
    assert hits == [{"unit": "U2", "type": "F.1", "detector": "overfetch", "trace": "T2", "harness": "H"}]
    assert complete[0]["status"] == "done" and complete[0]["hits"] == "0"
    assert complete[1]["status"] == "done" and complete[1]["hits"] == "1"
    assert complete[2]["status"] == "failed" and complete[2]["reason"] == "runner_error"


def test_request_hash_is_stable_for_semantically_same_json():
    left = {"request": {"a": [1, {"b": "x"}], "c": {"d": 2}}, "model": "m", "system": "s"}
    right = {"system": "s", "model": "m", "request": {"c": {"d": 2}, "a": [1, {"b": "x"}]}}
    assert canonical_request_hash(left) == canonical_request_hash(right)
    changed = json.loads(json.dumps(right))
    changed["request"]["c"]["d"] = 3
    assert canonical_request_hash(left) != canonical_request_hash(changed)


def test_compare_request_rows_by_unit():
    old = [{"unit": "U1", "request": {"a": 1}, "model": "m", "system": "s"}, {"unit": "U2", "request": {"a": 2}, "model": "m", "system": "s"}]
    new = [{"unit": "U1", "request": {"a": 1}, "model": "m", "system": "s"}, {"unit": "U2", "request": {"a": 3}, "model": "m", "system": "s"}]
    rows = compare_request_rows(old, new)
    assert rows[0]["comparison"] == "same"
    assert rows[1]["comparison"] == "different"
    assert rows[1]["uid"] == "U2"


def test_classify_intent_result():
    assert classify_intent_result({"verdict": "REDUNDANT", "kind": ""}) == "answered_hit_hard"
    assert classify_intent_result({"verdict": "REDUNDANT", "kind": "reply_repeat:v3"}) == "answered_hit_hard"
    assert classify_intent_result({"verdict": "REDUNDANT", "kind": "intent_violation:v1"}) == "answered_hit_soft"
    assert classify_intent_result({"verdict": "NOT_REDUNDANT"}) == "answered_no_hit"
    assert classify_intent_result({"error": "x"}) == "parse_failed"
    assert classify_intent_result(None) == "missing_answer"


def test_package_intent_results_distinguishes_answers_and_missing():
    send = [
        {"unit": "U1", "trace": "T1"},
        {"unit": "U2", "trace": "T1"},
        {"unit": "U3", "trace": "T1"},
        {"unit": "U4", "trace": "T1"},
        {"unit": "U5", "trace": "T1"},
        {"unit": "U6", "trace": "T1", "status": "no_case", "reason": "product:no_case"},
    ]
    results = [
        {"unit": "U1", "verdict": "REDUNDANT", "kind": ""},
        {"unit": "U3", "error": "bad json"},
        {"unit": "U4", "verdict": "CANNOT_DECIDE"},
        {"unit": "U5", "verdict": "REDUNDANT", "kind": "reply_repeat:v3"},
        {"unit": "U5", "verdict": "NOT_REDUNDANT"},
    ]
    labels = [{"uid": "U1", "trace_id": "T1", "segment": "0"},
              {"uid": "U2", "trace_id": "T1", "segment": "0"}]
    rows, summary = package_intent_results(send, results, labels, source="results.jsonl")
    by_unit = {row["unit"]: row for row in rows}
    assert by_unit["U1"]["status"] == "done" and by_unit["U1"]["hits"] == "1"
    assert by_unit["U1"]["segment"] == "0"
    assert by_unit["U2"]["status"] == "missing_answer"
    assert by_unit["U3"]["status"] == "parse_failed"
    assert by_unit["U4"]["status"] == "cannot_decide"
    assert by_unit["U5"]["status"] == "cannot_decide"
    assert by_unit["U5"]["reason"] == "conflicting_retries"
    assert by_unit["U6"]["status"] == "no_case"
    assert summary["total"] == 6 and summary["done"] == 1 and summary["missing_answer"] == 1


class _FakeView:
    def __init__(self, unit):
        self._unit = unit

    def unit(self, _node):
        return self._unit


class _FakeNode:
    def __init__(self, node_id):
        self.node_id = node_id
        self.entity_keys = {}


def test_low_efficiency_hit_unit_prefers_label_event_id_for_model_nodes():
    from fullrun_worker import attributed_unit
    node = _FakeNode("prompt:TRACE:TRACE-e000007")
    assert attributed_unit(_FakeView("model:TRACE:m0001"), node, "TRACE") == "TRACE-e000007"
    assert attributed_unit(_FakeView("TRACE-m0001c00"), node, "TRACE") == "TRACE-m0001c00"
    assert attributed_unit(_FakeView(""), node, "TRACE") == "TRACE-e000007"
