import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from intent_replay import allocate, family_of, fingerprint_json, classify_answer


def test_family_order_and_minimum_cap_allocation():
    assert family_of(["ASK", "E3", "L2", "Q1"]) == "ASK+E3+L+Q"
    quotas, infeasible = allocate({"big": 1000, "small": 2}, 100, 30)
    assert quotas["small"] == 2
    assert quotas["big"] == 98
    assert not infeasible


def test_fingerprint_is_semantic_json_not_ordering():
    a = {"b": [1, {"x": True}], "a": None}
    b = {"a": None, "b": [1, {"x": True}]}
    assert fingerprint_json(a) == fingerprint_json(b)


def test_answer_classification_boundaries():
    assert classify_answer(None) == "missing_answer"
    assert classify_answer({"verdict": "CANNOT_DECIDE"}) == "cannot_decide"
    assert classify_answer({"verdict": None, "error": "invalid_response"}) == "bad_response"
    assert classify_answer({"verdict": "REDUNDANT", "kind": "intent_violation:v1"}) == "answered_violation_only"
    assert classify_answer({"verdict": "REDUNDANT", "kind": "goal_inflation"}) == "answered_hit"
    assert classify_answer({"verdict": "NOT_REDUNDANT"}) == "answered_miss"
