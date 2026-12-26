"""Online provider error detail passthrough regression tests.

A ``ProviderCallResult`` may carry a short error code in ``error_detail``.
The recording wrapper must copy it onto every ``ProviderErrorRecord`` so the
online engine can explain a failure without exposing model output or private
payload text.  Old results without the field and successful format retries
must keep their existing behavior.
"""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

from src.engine.detection.redundancy.judge import RedundancyVerdict
from src.engine.detection.redundancy.provider_runtime import (
    ProviderErrorRecord,
    _RecordingProvider,
    _prediction,
)


_ALL_METHODS = frozenset({
    "derive_intent_checklists",
    "map_actions_to_checklist",
    "judge_premise_rework",
    "judge_repeat_error",
    "judge_refusal_lift",
    "judge_low_yield",
    "confirm_intent_flag",
    "derive_intent_records",
    "judge_triggered_action",
    "judge_single_question",
})


class _StubProvider:
    is_available = True

    def __init__(self, result):
        self.result = result
        self.called: list[str] = []

    def __getattr__(self, name):
        if name not in _ALL_METHODS:
            raise AttributeError(name)

        def call(*args, **kwargs):
            self.called.append(name)
            if isinstance(self.result, Exception):
                raise self.result
            return self.result

        return call


def _result(**overrides):
    values = {
        "content": None,
        "error_kind": "http_error",
        "retryable": False,
        "http_status": 403,
        "initial_request_count": 1,
        "format_retry_count": 0,
        "format_retry_recovered": 0,
        "error_detail": "upstream_http_status_403",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _invoke(recording: _RecordingProvider, stage: str) -> None:
    if stage == "derive_intent_checklists":
        recording.derive_intent_checklists([{"intent_prefix_id": "p1"}])
    elif stage == "map_actions_to_checklist":
        recording.map_actions_to_checklist([{"candidate_id": "c1"}], [])
    elif stage == "judge_premise_rework":
        recording.judge_premise_rework([{"candidate_id": "c1"}])
    elif stage == "judge_repeat_error":
        recording.judge_repeat_error({"candidate_id": "c1"})
    elif stage == "judge_refusal_lift":
        recording.judge_refusal_lift({"candidate_id": "c1"})
    elif stage == "judge_low_yield":
        recording.judge_low_yield({"candidate_id": "c1"})
    elif stage == "confirm_intent_flag":
        recording.confirm_intent_flag(
            "violates", "item", [], "summary", candidate_id="c1"
        )
    elif stage == "derive_intent_records":
        recording.derive_intent_records({"entry": {}})
    elif stage == "judge_triggered_action":
        recording.judge_triggered_action({"checks": ["ASK"]})
    elif stage == "judge_single_question":
        recording.judge_single_question({"question": "NEEDED"})
    else:  # pragma: no cover - guard for typos in the table below
        raise AssertionError(stage)


class ProviderErrorDetailTests(unittest.TestCase):
    def test_error_detail_is_passed_through_for_every_semantic_stage(self):
        cases = {
            "derive_intent_checklists": "derive_intent_checklists",
            "map_actions_to_checklist": "map_actions_to_checklist",
            "judge_premise_rework": "judge_premise_rework",
            "judge_repeat_error": "judge_repeat_error",
            "judge_refusal_lift": "refusal_lift",
            "judge_low_yield": "judge_low_yield",
            "confirm_intent_flag": "confirm_intent_flag",
            "derive_intent_records": "derive_intent_records",
            "judge_triggered_action": "judge_triggered_action",
            "judge_single_question": "judge_triggered_action",
        }
        result = _result(error_detail="upstream_http_status_403")
        for method, record_stage in cases.items():
            with self.subTest(method=method):
                recording = _RecordingProvider(_StubProvider(result), "call-1")
                _invoke(recording, method)
                self.assertEqual(len(recording.errors), 1)
                error = recording.errors[0]
                self.assertEqual(error.call_id, "call-1")
                self.assertEqual(error.stage, record_stage)
                self.assertEqual(error.error_kind, "http_error")
                self.assertEqual(error.error_detail, "upstream_http_status_403")
                self.assertEqual(error.http_status, 403)

    def test_non_code_error_detail_is_not_recorded(self):
        leaks = (
            "Authorization: Bearer sk-secret-value",
            "model output leaked here",
            '{"rationale": "private content"}',
            "x" * 200,
        )
        for detail in leaks:
            with self.subTest(detail=detail[:20]):
                result = _result(error_detail=detail)
                recording = _RecordingProvider(_StubProvider(result), "call-1")
                recording.derive_intent_checklists(
                    [{"intent_prefix_id": "p1"}]
                )
                error = recording.errors[0]
                self.assertEqual(error.error_kind, "http_error")
                self.assertIsNone(error.error_detail)

    def test_model_row_detail_and_content_are_never_copied(self):
        content = json.dumps({
            "results": [{
                "intent_prefix_id": "p1",
                "error_kind": "invalid_item",
                "error_detail": "secret model output",
            }]
        })
        result = _result(
            content=content,
            error_kind=None,
            http_status=None,
            error_detail=None,
        )
        recording = _RecordingProvider(_StubProvider(result), "call-1")
        recording.derive_intent_checklists([{"intent_prefix_id": "p1"}])
        self.assertEqual(len(recording.errors), 1)
        error = recording.errors[0]
        self.assertEqual(error.error_kind, "invalid_item")
        self.assertIsNone(error.error_detail)

    def test_exception_detail_does_not_leak_exception_text(self):
        provider = _StubProvider(ValueError("private prompt value"))
        recording = _RecordingProvider(provider, "call-1")
        with self.assertRaises(ValueError):
            recording.derive_intent_checklists(
                [{"intent_prefix_id": "p1"}]
            )
        error = recording.errors[0]
        self.assertEqual(error.error_kind, "unexpected_error")
        self.assertIsNone(error.error_detail)

    def test_successful_format_retry_records_no_error_or_detail(self):
        content = json.dumps({
            "results": [{
                "intent_prefix_id": "p1",
                "checklist": ["do x"],
            }]
        })
        result = _result(
            content=content,
            error_kind=None,
            http_status=None,
            error_detail="previous_invalid_json",
            format_retry_count=1,
            format_retry_recovered=1,
        )
        recording = _RecordingProvider(_StubProvider(result), "call-1")
        recording.derive_intent_checklists([{"intent_prefix_id": "p1"}])
        self.assertEqual(recording.errors, [])
        self.assertEqual(recording.requests_by_stage["derive_intent_checklists"], 2)
        self.assertEqual(recording.format_retry_count_by_stage["derive_intent_checklists"], 1)
        self.assertEqual(recording.format_retry_recovered_by_stage["derive_intent_checklists"], 1)

    def test_old_result_without_detail_keeps_error_kind_and_prediction(self):
        result = _result(
            error_kind="server_error",
            http_status=503,
        )
        del result.error_detail
        recording = _RecordingProvider(_StubProvider(result), "call-1")
        recording.derive_intent_checklists([{"intent_prefix_id": "p1"}])
        error = recording.errors[0]
        self.assertEqual(error.error_kind, "server_error")
        self.assertIsNone(error.error_detail)

        legacy = ProviderErrorRecord(
            "call-1", "derive_intent_checklists", "server_error",
            "p1", None, 503,
        )
        self.assertEqual(
            (
                legacy.call_id,
                legacy.stage,
                legacy.error_kind,
                legacy.intent_prefix_id,
                legacy.candidate_id,
                legacy.http_status,
            ),
            ("call-1", "derive_intent_checklists", "server_error", "p1", None, 503),
        )
        self.assertIsNone(legacy.error_detail)
        prediction = _prediction(
            call_id="call-1",
            verdict=RedundancyVerdict("CANNOT_DECIDE", category="goal_inflation"),
            decided_by="llm",
            detector_type="llm",
            provider_errors=(error,),
        )
        self.assertTrue(prediction.incomplete)
        self.assertEqual(prediction.provider_errors[0].error_kind, "server_error")
        self.assertIsNone(prediction.provider_errors[0].error_detail)


if __name__ == "__main__":
    unittest.main()
