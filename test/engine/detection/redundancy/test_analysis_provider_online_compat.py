"""Regression tests for C1 online compatibility in DeepSeekProvider.

These tests stay offline: providers are constructed with ``__new__`` and the
network helper is patched, so no config, credentials or HTTP are touched.
"""
from __future__ import annotations

import json
from unittest.mock import patch

from src.engine.mining.causal import analysis_provider as A


def _provider(*, online: bool = False, min_records_output_tokens: int = 1200):
    provider = A.DeepSeekProvider.__new__(A.DeepSeekProvider)
    provider._api_key = "test-key"
    provider._output_tokens = None
    provider._thinking = None
    provider._judge_thinking = None
    provider._online_compat = online
    provider._online_min_records_output_tokens = min_records_output_tokens
    return provider


def _ask_row(**overrides):
    row = {
        "id": "ASK",
        "answer": "yes",
        "user_quote": "show me the repo",
        "action_quote": "git status",
        "rationale": "read-only check",
    }
    row.update(overrides)
    return {"results": [row]}


def test_provider_call_result_keeps_positional_compat_and_adds_error_detail():
    legacy = A.ProviderCallResult("c", "http_error", False, 429, 2, 1, 1)
    assert legacy.error_detail is None
    detailed = A.ProviderCallResult("c", error_detail="json_decode_error")
    assert detailed.error_detail == "json_decode_error"


def test_enable_online_compat_sets_switch_and_floor():
    provider = _provider(online=False)
    assert getattr(provider, "_online_compat", False) is False
    provider.enable_online_compat(min_records_output_tokens=1500)
    assert provider._online_compat is True
    assert provider._online_min_records_output_tokens == 1500
    provider.enable_online_compat(min_records_output_tokens=100)
    assert provider._online_min_records_output_tokens == 300


def test_validate_with_reason_offline_matches_legacy_and_reports_reason():
    content = json.dumps(_ask_row())
    rows, reason = A.DeepSeekProvider._validate_trigger_results_with_reason(
        content, ["ASK"], online_compat=False
    )
    assert rows is not None
    assert reason is None
    assert A.DeepSeekProvider._validate_trigger_results(content, ["ASK"]) == rows

    rows, reason = A.DeepSeekProvider._validate_trigger_results_with_reason(
        "not json", ["ASK"], online_compat=False
    )
    assert rows is None
    assert reason == "json_decode_error"
    assert A.DeepSeekProvider._validate_trigger_results("not json", ["ASK"]) is None

    rows, reason = A.DeepSeekProvider._validate_trigger_results_with_reason(
        json.dumps({"results": []}), ["ASK"], online_compat=False
    )
    assert rows is None
    assert reason == "missing_checks:ASK"


def test_validate_online_strips_markdown_code_block():
    body = json.dumps(_ask_row())
    rows, reason = A.DeepSeekProvider._validate_trigger_results_with_reason(
        f"```json\n{body}\n```", ["ASK"], online_compat=True
    )
    assert rows is not None
    assert reason is None


def test_validate_online_rejects_fence_with_trailing_garbage():
    body = json.dumps(_ask_row())
    for content in (
        f"```json\n{body}\n``` trailing",
        f"```json\n{body}\n```\nextra",
        f"```\n{body}\n```\ngarbage",
    ):
        rows, reason = A.DeepSeekProvider._validate_trigger_results_with_reason(
            content, ["ASK"], online_compat=True
        )
        assert rows is None
        assert reason == "json_decode_error"


def test_validate_offline_rejects_online_fence_format():
    body = json.dumps(_ask_row())
    for content in (f"```json\n{body}\n```", f"```\n{body}\n```"):
        rows, reason = A.DeepSeekProvider._validate_trigger_results_with_reason(
            content, ["ASK"], online_compat=False
        )
        assert rows is None
        assert reason == "json_decode_error"
        assert A.DeepSeekProvider._validate_trigger_results(content, ["ASK"]) is None


def test_validate_online_normalizes_null_string_and_id_fields():
    content = json.dumps({"results": [{
        "id": "ASK",
        "answer": "yes",
        "user_quote": None,
        "action_quote": None,
        "rationale": None,
        "request_id": None,
        "source_span_id": None,
        "action_span_id": None,
    }]})
    rows, reason = A.DeepSeekProvider._validate_trigger_results_with_reason(
        content, ["ASK"], online_compat=True
    )
    assert rows is not None
    assert reason is None
    assert rows[0]["user_quote"] == ""
    assert rows[0]["action_quote"] == ""
    assert rows[0]["rationale"] == ""
    assert "request_id" not in rows[0]
    assert "source_span_id" not in rows[0]
    assert "action_span_id" not in rows[0]

    content = json.dumps({"results": [{
        "id": "ASK",
        "answer": "yes",
        "user_quote": 1,
        "action_quote": "a",
        "rationale": "r",
    }]})
    rows, reason = A.DeepSeekProvider._validate_trigger_results_with_reason(
        content, ["ASK"], online_compat=True
    )
    assert rows is None
    assert reason == "invalid_type:user_quote"


def test_validate_online_normalizes_ask_beyond_when_scope_parts():
    rows, reason = A.DeepSeekProvider._validate_trigger_results_with_reason(
        json.dumps(_ask_row(beyond="false", scope_quote="s", beyond_quote="b")),
        ["ASK"],
        scope_parts=True,
        online_compat=True,
    )
    assert rows is not None and reason is None
    assert rows[0]["beyond"] is False

    rows, reason = A.DeepSeekProvider._validate_trigger_results_with_reason(
        json.dumps(_ask_row(beyond="TRUE", scope_quote="", beyond_quote="")),
        ["ASK"],
        scope_parts=True,
        online_compat=True,
    )
    assert rows is not None and reason is None
    assert rows[0]["beyond"] is True

    rows, reason = A.DeepSeekProvider._validate_trigger_results_with_reason(
        json.dumps(_ask_row(scope_quote="", beyond_quote="")),
        ["ASK"],
        scope_parts=True,
        online_compat=True,
    )
    assert rows is None
    assert reason == "missing_beyond"

    rows, reason = A.DeepSeekProvider._validate_trigger_results_with_reason(
        json.dumps(_ask_row(beyond=None, scope_quote="", beyond_quote="")),
        ["ASK"],
        scope_parts=True,
        online_compat=True,
    )
    assert rows is None
    assert reason == "missing_beyond"

    rows, reason = A.DeepSeekProvider._validate_trigger_results_with_reason(
        json.dumps(_ask_row(scope_quote="", beyond_quote="extra edit")),
        ["ASK"],
        scope_parts=True,
        online_compat=True,
    )
    assert rows is None
    assert reason == "missing_beyond"


def test_validate_online_still_enforces_core_constraints():
    rows, reason = A.DeepSeekProvider._validate_trigger_results_with_reason(
        json.dumps(_ask_row(answer="maybe")), ["ASK"], online_compat=True
    )
    assert rows is None
    assert reason == "invalid_answer"

    content = json.dumps({"results": [{
        "id": "E3",
        "answer": "crossed",
        "only_reply": "yes",
        "serves_unfinished": "no",
        "state_change": "no",
        "user_quote": "u",
        "action_quote": "a",
        "rationale": "r",
    }]})
    rows, reason = A.DeepSeekProvider._validate_trigger_results_with_reason(
        content, ["E3"], online_compat=True
    )
    assert rows is None
    assert reason == "e3_inconsistent"


def test_derive_intent_records_online_raises_output_budget_and_appends_repair():
    provider = _provider(online=True, min_records_output_tokens=1200)
    calls = []

    def fake_post(messages, *, max_tokens, response_format=None, timeout_seconds=None):
        calls.append((list(messages), max_tokens))
        if len(calls) == 1:
            return A.ProviderCallResult("{not json")
        return A.ProviderCallResult(
            json.dumps({"new": [], "ended": [], "open_authorization": None})
        )

    with patch.object(provider, "_post", fake_post):
        result = provider.derive_intent_records({"records_in_force": [], "entry": {}})

    assert result.error_kind is None
    assert result.format_retry_count == 1
    assert calls[0][1] >= 1200
    assert calls[0][1] <= 2400
    assert calls[1][1] == min(2400, max(calls[0][1] * 2, 1800))
    assert len(calls[1][0]) == len(calls[0][0]) + 1
    assert "valid JSON" in calls[1][0][-1]["content"]


def test_derive_intent_records_online_final_failure_reports_reason():
    provider = _provider(online=True)

    def fake_post(messages, *, max_tokens, response_format=None, timeout_seconds=None):
        return A.ProviderCallResult("{not json")

    with patch.object(provider, "_post", fake_post):
        result = provider.derive_intent_records({"records_in_force": [], "entry": {}})

    assert result.error_kind == "invalid_response"
    assert result.format_retry_count == 1
    assert result.error_detail in ("json_decode_error", "suspected_truncation")


def test_derive_intent_records_online_retry_prompt_names_parsed_fields():
    from src.engine.detection.redundancy.intent import parse_records_answer

    required = {"new", "ended", "open_authorization"}
    valid = {"new": [], "ended": [], "open_authorization": None}
    assert parse_records_answer(json.dumps(valid)) is not None
    for missing in required:
        payload = dict(valid)
        del payload[missing]
        assert parse_records_answer(json.dumps(payload)) is None

    for first_content in (
        "{not json",
        json.dumps({"new": [], "ended": []}),
    ):
        provider = _provider(online=True)
        calls = []

        def fake_post(messages, *, max_tokens, response_format=None, timeout_seconds=None):
            calls.append(list(messages))
            if len(calls) == 1:
                return A.ProviderCallResult(first_content)
            return A.ProviderCallResult(json.dumps(valid))

        with patch.object(provider, "_post", fake_post):
            result = provider.derive_intent_records({"records_in_force": [], "entry": {}})
        assert result.error_kind is None
        assert len(calls) == 2
        repair = calls[1][-1]["content"]
        assert all(field in repair for field in required)


def test_judge_triggered_action_online_appends_context_and_reports_reason():
    provider = _provider(online=True)
    calls = []
    bad = json.dumps(_ask_row(answer="maybe"))

    def fake_post(messages, *, max_tokens, response_format=None, timeout_seconds=None, thinking=None):
        calls.append((list(messages), max_tokens))
        return A.ProviderCallResult(bad)

    with patch.object(provider, "_post", fake_post):
        result = provider.judge_triggered_action({"checks": ["ASK"], "scope_parts": True})

    assert result.error_kind == "invalid_response"
    assert result.format_retry_count == 1
    assert result.error_detail == "invalid_answer"
    assert len(calls) == 2
    assert calls[1][0][-2]["role"] == "assistant"
    assert calls[1][0][-2]["content"] == bad[:2000]
    repair = calls[1][0][-1]["content"]
    assert "invalid_answer" in repair
    assert "ASK" in repair
    assert "beyond" in repair


def test_judge_triggered_action_offline_keeps_legacy_retry_prompt():
    provider = _provider(online=False)
    calls = []
    bad = json.dumps(_ask_row(answer="maybe"))

    def fake_post(messages, *, max_tokens, response_format=None, timeout_seconds=None, thinking=None):
        calls.append((list(messages), max_tokens))
        return A.ProviderCallResult(bad)

    with patch.object(provider, "_post", fake_post):
        result = provider.judge_triggered_action({"checks": ["ASK"]})

    assert result.error_kind == "invalid_response"
    assert result.error_detail is None
    assert len(calls) == 2
    assert "E3 boolean" in calls[1][0][-1]["content"]
