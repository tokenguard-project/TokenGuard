"""Acceptance tests for the phase-1 FULL replay contract probe.

Offline only: the probe builds no host and opens no network.  These tests pin
the determinism contract, the real A.1 gate contrast, the real F.6 reply path
with ledger usage, the balance persistence budget, and the signature's
sensitivity to evidence fields and event order.
"""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

_MODULE_PATH = Path(__file__).with_name("full_replay_contract.py")
_SPEC = importlib.util.spec_from_file_location(
    "rq4_full_replay_contract", _MODULE_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)


@pytest.fixture(scope="module")
def canonical() -> dict:
    return probe.run_full_replay(trigger=True, f6_verdict="YES")


def _steps(record: dict, step: str) -> list[dict]:
    return [entry for entry in record["flow"] if entry["step"] == step]


def _decision(record: dict, step: str) -> dict:
    entries = _steps(record, step)
    assert len(entries) == 1
    assert len(entries[0]["decisions"]) == 1
    return entries[0]["decisions"][0]


def _walk_keys(value, keys: set[str]) -> None:
    if isinstance(value, dict):
        keys.update(value)
        for item in value.values():
            _walk_keys(item, keys)
    elif isinstance(value, list):
        for item in value:
            _walk_keys(item, keys)


def test_signature_is_stable_and_transient_identity_never_enters(canonical):
    second = probe.run_full_replay(trigger=True, f6_verdict="YES")

    # Two independent runs allocate different UUID delivery ids and wall-clock
    # stamps; the frozen evidence record and its signature must not move.
    assert second == canonical
    assert probe.signature(second) == probe.signature(canonical)

    keys: set[str] = set()
    _walk_keys(canonical, keys)
    assert keys.isdisjoint(probe.TRANSIENT_KEYS)
    encoded = probe.canonical(canonical)
    for transient in ("latency_ms", "delivery_id", "decided_at", "Temp"):
        assert transient not in encoded


def test_real_a1_gate_blocks_only_with_a_current_proof(canonical):
    untriggered = probe.run_full_replay(trigger=False, f6_verdict="YES")
    blocked = _decision(canonical, "pre:r2")
    withdrawn = _decision(untriggered, "pre:r2")

    # The detector fact is identical: this is not a factory-replaced result.
    assert blocked["detected"] is True and withdrawn["detected"] is True
    assert blocked["hit"]["policy_subtype"] == withdrawn["hit"]["policy_subtype"] == "A.1"
    assert blocked["hit"]["kind"] == withdrawn["hit"]["kind"] == "repetition_read:v1"
    assert blocked["hit"]["rationale"] == withdrawn["hit"]["rationale"]

    # Only the production proof gate and the balance loop separate them.
    assert blocked["action"] == "block_pre"
    assert blocked["allow_execution"] is False
    assert blocked["balance"]["decision"] == "block_first"
    assert blocked["balance"]["persistence_count"] == 1
    assert blocked["evidence_summary"].startswith("source=tool-execution:sess:attempt-r2")
    assert blocked["message_digest"]

    assert withdrawn["action"] == "observe_only"
    assert withdrawn["allow_execution"] is True
    assert withdrawn["balance"] is None
    assert withdrawn["evidence_summary"] is None
    assert withdrawn["message_digest"] is None
    assert "proof_missing" in withdrawn["reason_code"]
    assert probe.signature(untriggered) != probe.signature(canonical)


def test_balance_budget_walks_to_allow_on_persistence(canonical):
    second = _decision(canonical, "pre:r3")
    third = _decision(canonical, "pre:r4")

    assert second["balance"]["decision"] == "block_second_with_correction"
    assert second["balance"]["persistence_count"] == 2
    assert second["allow_execution"] is False
    assert third["balance"]["decision"] == "allow_on_persistence"
    assert third["balance"]["persistence_count"] == 3
    assert third["allow_execution"] is True
    assert third["action"] == "block_pre"
    assert third["message_digest"] is None
    assert canonical["final"]["denied_attempts"] == ["attempt-r2", "attempt-r3"]


def test_real_f6_reply_path_records_usage_and_verdict(canonical):
    reply = _decision(canonical, "reply")
    assert reply["stage"] == "reply"
    assert reply["action"] == "guide_post"
    assert reply["policy_subtype"] == "F.6"
    assert reply["hit"]["decided_by"] == "llm"
    assert reply["hit"]["kind"] == "unverified_claim:v1"
    assert reply["evidence_summary"].startswith("source=prompt:sess:reply")

    audit = canonical["semantic"]["audit"]
    assert [row["role"] for row in audit] == ["tool_intent", "tool_f6"]
    assert audit[0]["state"] == "unknown"
    assert audit[0]["reason"] == "empty_checklist"
    assert audit[1]["state"] == "yes"
    assert audit[1]["attempts"] == 1
    assert audit[1]["delivered"] is True
    assert canonical["counts"]["semantic_attempts"] == 1

    attempts = canonical["semantic"]["attempts"]
    assert [row["revision"] for row in attempts] == [0, 1]
    assert [row["status"] for row in attempts] == ["unknown", "ok"]
    assert attempts[1]["model_id"] == probe.F6_MODEL
    assert attempts[1]["usage"] == {
        "input_tokens": 120,
        "output_tokens": 7,
        "cache_read_tokens": 40,
        "cache_write_tokens": None,
        "write_applicable": False,
        "input_includes_cache": True,
    }
    assert canonical["semantic"]["f6_prompt_digest"]

    rejected = probe.run_full_replay(trigger=True, f6_verdict="NO")
    rejected_audit = rejected["semantic"]["audit"]
    assert rejected_audit[1]["state"] == "no"
    assert rejected_audit[1]["attempts"] == 1
    assert rejected_audit[1]["delivered"] is False
    assert _steps(rejected, "reply")[0]["decisions"] == []
    assert rejected["final"]["hits"] == {}
    assert rejected["final"]["reply_results"]["turn-1:m1"]["state"] == "no"
    assert probe.signature(rejected) != probe.signature(canonical)


def test_counts_and_ordered_requests_capture_hits_and_misses(canonical):
    assert canonical["counts"] == {
        "pre_requests": 4,
        "pre_detections": 3,
        "pre_blocks": 2,
        "post_results": 2,
        "reply_requests": 1,
        "turn_end_checks": 1,
        "semantic_attempts": 1,
        "f6_verifier_calls": 1,
    }
    assert [entry["step"] for entry in canonical["requests"]] == [
        "user",
        "pre:r1",
        "post:r1",
        "pre:r2",
        "pre:r3",
        "pre:r4",
        "post:r4",
        "reply",
    ]
    assert [entry["decisions"][0]["detected"] for entry in canonical["flow"]
            if entry["step"].startswith("pre:")] == [False, True, True, True]
    assert canonical["ordered_request_digest"] == probe.digest(
        canonical["requests"]
    )
    assert [item[1] for item in canonical["final"]["step_order"]] == [
        "pre", "post", "pre", "pre", "pre", "post", "reply", "turn_end",
        "finalize",
    ]


def test_signature_detects_evidence_field_and_order_drift(canonical):
    baseline = probe.signature(canonical)

    changed_field = copy.deepcopy(canonical)
    hit = _decision(changed_field, "pre:r2")["hit"]
    hit["rationale"] = hit["rationale"] + " (drifted)"
    assert probe.signature(changed_field) != baseline

    changed_subtype = copy.deepcopy(canonical)
    _decision(changed_subtype, "pre:r2")["hit"]["policy_subtype"] = "B.1"
    assert probe.signature(changed_subtype) != baseline

    reordered = copy.deepcopy(canonical)
    reordered["flow"][3], reordered["flow"][4] = (
        reordered["flow"][4],
        reordered["flow"][3],
    )
    assert probe.signature(reordered) != baseline

    reordered_requests = copy.deepcopy(canonical)
    reordered_requests["requests"].reverse()
    reordered_requests["ordered_request_digest"] = probe.digest(
        reordered_requests["requests"]
    )
    assert probe.signature(reordered_requests) != baseline

    changed_semantics = copy.deepcopy(canonical)
    changed_semantics["semantic"]["audit"][1]["reason"] += " (drifted)"
    assert probe.signature(changed_semantics) != baseline

    changed_balance = copy.deepcopy(canonical)
    changed_balance["flow"][3]["decisions"][0]["balance"]["persistence_count"] = 9
    assert probe.signature(changed_balance) != baseline


def test_transient_keys_are_regenerated_but_ignored(canonical):
    # The record already omits host identity; stripping is idempotent and the
    # signature ignores an injected transient field instead of failing.
    injected = copy.deepcopy(canonical)
    injected["final"]["delivery_id"] = "deadbeef"
    injected["final"]["latency_ms"] = 123.4
    assert probe.signature(injected) == probe.signature(canonical)
    assert json.loads(json.dumps(canonical)) == canonical
