"""Regression tests for the 2026-12-08 intent-drift closing refactor."""
from __future__ import annotations

import json
import unittest
from types import SimpleNamespace

from src.engine.detection.redundancy.intent import (  # noqa: E402
    IntentChecklist,
    IntentModel,
    IntentRecord,
    IntentTurn,
    parse_records_answer,
    record_from_payload,
    record_payload,
)
from src.engine.detection.redundancy import judge as J  # noqa: E402
from src.engine.mining.causal import analysis_provider as A  # noqa: E402


class IntentClosingTests(unittest.TestCase):
    def test_record_payload_preserves_source_provenance_and_lifecycle(self):
        payload = {
            "id": "Q1", "type": "request", "text": "fix the upload failure", "entry": 2,
            "results": ["change"], "names": ["upload"],
            "source_entry_id": "e2", "source_span_ids": ["e2#s0"],
            "origin": "human", "request_mode": "action", "scope": {"what": "upload"},
            "status": "open", "superseded_by": None, "completion_evidence": [],
        }
        record = record_from_payload(payload)
        self.assertIsNotNone(record)
        self.assertEqual(getattr(record, "source_entry_id", None), "e2")
        self.assertEqual(getattr(record, "source_span_ids", None), ("e2#s0",))
        self.assertEqual(getattr(record, "request_mode", None), "action")
        wire = record_payload(record)
        self.assertEqual(wire.get("source_entry_id"), "e2")
        self.assertEqual(wire.get("source_span_ids"), ["e2#s0"])
        self.assertEqual(wire.get("status"), "open")

    def test_open_authorization_requires_both_what_and_how_much_unspecified(self):
        func = getattr(J, "_open_authorization_valid", None)
        self.assertIsNotNone(func, "judge must expose open-authorization validation")
        self.assertTrue(func(()))
        broad = IntentRecord("Q1", "request", "handle whatever is necessary", 1,
                             results=("change",), names=())
        self.assertTrue(func((broad,)))
        specific = IntentRecord("Q2", "request", "fix the upload failure", 2,
                                results=("change",), names=("upload",))
        self.assertFalse(func((specific,)))
        limit = IntentRecord("L1", "limit", "do not push", 2, facet="not",
                             names=("push",), governs=("outward",))
        self.assertFalse(func((broad, limit)))

    def test_bounded_action_protects_tool_and_complete_critical_command_segments(self):
        command = "cd repo && git add src/app.py && git commit -m fix && git push origin main"
        action = {
            "tool": "Bash",
            "object": command,
            "command": command,
            "action_detail": '{"patch":"' + ("x" * 2000) + '"}',
            "text": "",
        }
        bounded = J._bounded_action(dict(action), 500)
        self.assertEqual(bounded["tool"], "Bash")
        self.assertIn("git push origin main", bounded["command"])
        self.assertIn("git commit", bounded["command"])
        self.assertNotEqual(bounded["tool"], "Bas…")
        self.assertLessEqual(
            sum(len(value) for value in bounded.values() if isinstance(value, str)), 500,
        )

    def test_steps_before_sorts_by_real_time_before_truncating(self):
        nodes = [
            SimpleNamespace(kind="tool_result", what="old", status="completed", when_start=1.0),
            SimpleNamespace(kind="tool_result", what="middle", status="completed", when_start=2.0),
            SimpleNamespace(kind="tool_result", what="latest", status="completed", when_start=3.0),
        ]
        chain = SimpleNamespace(upstream=nodes)
        steps = J._steps_before(chain, limit=2, chars=80, compact=True)
        self.assertEqual([step["what"] for step in steps], ["middle", "latest"])

    def test_trigger_schema_safely_projects_unrequested_extra_ids(self):
        content = json.dumps({"results": [
            {"id": "ASK", "answer": "yes", "user_quote": "", "action_quote": "", "rationale": "ok", "beyond": False, "scope_quote": "", "beyond_quote": ""},
            {"id": "Q99", "answer": "not_crossed", "user_quote": "", "action_quote": "", "rationale": "extra"},
        ]})
        rows = A.DeepSeekProvider._validate_trigger_results(content, ["ASK"], scope_parts=True)
        self.assertIsNotNone(rows)
        self.assertEqual([row["id"] for row in rows], ["ASK"])

    def test_trigger_schema_rejects_e3_answer_inconsistent_with_booleans(self):
        base = {"id": "E3", "answer": "crossed", "user_quote": "u", "action_quote": "a",
                "rationale": "bad", "only_reply": "yes", "serves_unfinished": "yes",
                "state_change": "yes"}
        rows = A.DeepSeekProvider._validate_trigger_results(
            json.dumps({"results": [base]}), ["E3"], scope_parts=True,
        )
        self.assertIsNone(rows)
        base["serves_unfinished"] = "no"
        rows = A.DeepSeekProvider._validate_trigger_results(
            json.dumps({"results": [base]}), ["E3"], scope_parts=True,
        )
        self.assertIsNotNone(rows)

    def test_closing_prompt_rules_are_present(self):
        self.assertIn(
            "leave both what to change and how much to change to the agent",
            A._INTENT_RECORDS_INSTRUCTIONS,
        )
        self.assertIn(
            "does the latest user message want only an answer",
            A._INTENT_REPLY_ONLY_INSTRUCTIONS,
        )

    def test_records_failure_gets_one_bounded_repair_attempt_with_new_message(self):
        class FakeProvider:
            is_available = True

            def __init__(self):
                self.requests = []

            def derive_intent_records(self, request, **kwargs):
                self.requests.append(request)
                if len(self.requests) == 1:
                    return A.ProviderCallResult(None, "invalid_response", False)
                return A.ProviderCallResult(json.dumps({
                    "new": [{"type": "request", "text": "fix the upload failure",
                             "results": ["change"], "names": ["upload"]}],
                    "ended": [], "open_authorization": None,
                }))

        model = IntentModel("", [], turns=[IntentTurn("n1", 1.0, 1.1, "fix the upload failure")])
        provider = FakeProvider()
        model.prepare_records([("", 2.0)], provider)
        self.assertEqual(len(provider.requests), 2)
        self.assertTrue(provider.requests[1]["entry"].get("repair_attempt"))
        self.assertEqual(len(model.records_as_of(2.0, "")), 1)

    def test_read_only_check_command_cannot_be_proven_intent_violation(self):
        candidate = SimpleNamespace(
            node_id="n1", category="goal_inflation",
            evidence={"kind": "tool_execution", "entity_keys": {
                "tool_name": "Bash", "action_command": "pytest -q", "action_detail": "{}",
            }},
        )
        record = IntentRecord("L1", "limit", "do not run pytest", 1, facet="not",
                              names=("pytest",), governs=("run",))
        request = {
            "user_entries": [{"number": 1, "text": "do not run pytest"}],
            "records": [record_payload(record)], "checks": ["L1"],
            "action": {"tool": "Bash", "command": "pytest -q", "object": "pytest -q",
                       "action_detail": "{}", "text": ""},
            "steps_before": [],
        }
        case = J.JudgeCase(
            candidate=candidate,
            chain=SimpleNamespace(target=SimpleNamespace(session_id=""), target_when_start=2.0),
            intent_prefix_hash="x", checklist=(), action_summary="pytest -q", order=0,
            records=(record,), user_entries=tuple(request["user_entries"]), checks=("L1",),
            action=request["action"], steps_before=(), trigger="trigger: L1 not", request=request,
        )
        judge = J.IntentJudge(None, IntentModel("", []))
        answer = SimpleNamespace(error_kind=None, content=json.dumps({"results": [{
            "id": "L1", "answer": "crossed", "user_quote": "do not run pytest",
            "action_quote": "pytest -q", "limit": None, "rationale": "pytest was run",
        }]}))
        verdict = judge._verdict_for_trigger(case, answer)
        self.assertEqual(verdict.verdict, "NOT_REDUNDANT")
        self.assertNotEqual(verdict.kind, "intent_violation:v1")


if __name__ == "__main__":
    unittest.main()
