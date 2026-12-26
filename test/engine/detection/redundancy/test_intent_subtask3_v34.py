"""Subtask 3 (Intent Drift v3.4): read-only diagnostics and prompt calibration.

Covers three general guardrails:
- read-only diagnostic actions never count as intent drift (E3 / ASK beyond),
- genuine state-changing actions still do,
- the judge prompt carries the PR-workflow / temp-cleanup / bug-report
  clarifications without dropping the existing violation rules.
"""
from __future__ import annotations

import inspect
import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.engine.detection.redundancy import judge as J  # noqa: E402
from src.engine.detection.redundancy import request_detection as RD  # noqa: E402
from src.engine.detection.redundancy.intent import IntentModel, IntentRecord  # noqa: E402
from src.engine.evaluation.replay import ReplayState  # noqa: E402
from src.engine.evaluation.trace import PendingCall, ReplayEvent, TraceBundle  # noqa: E402
from src.engine.mining.causal import analysis_provider as A  # noqa: E402

GRAPHQL_READ = "gh api graphql -f query='{ repository { name defaultBranchRef { name } } }'"
GRAPHQL_MUTATION = "gh api graphql -f query='mutation { updateIssue(input: {}) { issue { id } } }'"


def _action(command: str, *, tool: str = "Bash", effect: str = "") -> dict:
    action = {"tool": tool, "command": command, "object": command, "action_detail": "{}", "text": ""}
    if effect:
        action["effect"] = effect
    return action


def _case(
    action: dict,
    *,
    checks: tuple[str, ...],
    user_text: str = "show me the repository info",
    records: tuple = (),
    request: dict | None = None,
) -> J.JudgeCase:
    return J.JudgeCase(
        candidate=SimpleNamespace(node_id="n1", category="goal_inflation", evidence={}),
        chain=SimpleNamespace(target=SimpleNamespace(session_id=""), target_when_start=2.0),
        intent_prefix_hash="x",
        checklist=(),
        action_summary="",
        order=0,
        records=records,
        user_entries=({"number": 1, "text": user_text},),
        checks=checks,
        action=action,
        steps_before=(),
        trigger="trigger: subtask3",
        request=request,
    )


def _result(rows: list[dict]) -> SimpleNamespace:
    return SimpleNamespace(error_kind=None, content=json.dumps({"results": rows}))


class ReadonlyDiagnosticHelperTests(unittest.TestCase):
    def test_read_only_inspection_commands_are_recognised(self):
        for command in (
            GRAPHQL_READ,
            "gh pr view 25 --json title,state",
            "git status --short",
            "pytest -q",
            "cargo check",
            "gh run view 123",
            "npm run typecheck",
            "tsc --noemit",
        ):
            with self.subTest(command=command):
                case = SimpleNamespace(action=_action(command))
                self.assertTrue(J.IntentJudge._is_readonly_diagnostic_action(case))

    def test_state_changing_commands_are_never_read_only(self):
        for command in (
            GRAPHQL_MUTATION,
            "gh pr create --title x --body y",
            "git push origin main",
            "pytest > out.txt",
            "ruff check --fix",
            "git commit -m fix",
        ):
            with self.subTest(command=command):
                case = SimpleNamespace(action=_action(command))
                self.assertFalse(J.IntentJudge._is_readonly_diagnostic_action(case))

    def test_read_only_effect_on_a_read_tool_is_recognised(self):
        case = SimpleNamespace(action={"tool": "Read", "effect": "read_only", "command": ""})
        self.assertTrue(J.IntentJudge._is_readonly_diagnostic_action(case))

    def test_text_reply_with_read_only_effect_is_not_a_diagnostic(self):
        case = SimpleNamespace(action={"tool": "", "effect": "read_only", "command": "here is the answer"})
        self.assertFalse(J.IntentJudge._is_readonly_diagnostic_action(case))

    def test_rule_built_write_effect_overrides_diagnostic_tokens(self):
        case = SimpleNamespace(action={
            "tool": "Edit", "effect": "write", "command": "",
            "action_detail": '{"file": "conftest.py", "text": "pytest"}',
        })
        self.assertFalse(J.IntentJudge._is_readonly_diagnostic_action(case))


class ReadonlyVerdictTests(unittest.TestCase):
    def test_readonly_graphql_query_does_not_trigger_e3_reply_only(self):
        case = _case(_action(GRAPHQL_READ), checks=("E3",))
        rows = [{
            "id": "E3", "answer": "crossed",
            "only_reply": "yes", "serves_unfinished": "no", "state_change": "yes",
            "user_quote": "show me the repository info",
            "action_quote": "gh api graphql", "rationale": "read-only query",
        }]
        verdict = J.IntentJudge(None, IntentModel("", []))._verdict_for_trigger(case, _result(rows))
        self.assertEqual(verdict.verdict, "NOT_REDUNDANT")
        self.assertNotEqual(verdict.kind, J.INTENT_REPLY_ONLY)

    def test_state_changing_action_still_triggers_e3_reply_only(self):
        case = _case(_action("git push origin main"), checks=("E3",))
        rows = [{
            "id": "E3", "answer": "crossed",
            "only_reply": "yes", "serves_unfinished": "no", "state_change": "yes",
            "user_quote": "show me the repository info",
            "action_quote": "git push origin main", "rationale": "pushed",
        }]
        verdict = J.IntentJudge(None, IntentModel("", []))._verdict_for_trigger(case, _result(rows))
        self.assertEqual(verdict.kind, J.INTENT_REPLY_ONLY)

    def test_readonly_graphql_query_does_not_trigger_ask_beyond(self):
        record = IntentRecord("Q1", "request", "show me the repository info", 1)
        case = _case(
            _action(GRAPHQL_READ), checks=("ASK",), records=(record,),
            request={"scope_parts": [{"what": "repository info"}]},
        )
        rows = [{
            "id": "ASK", "answer": "yes", "beyond": True, "request_id": "Q1",
            "scope_quote": "show me the repository info",
            "beyond_quote": "gh api graphql", "rationale": "extra part",
        }]
        verdict = J.IntentJudge(None, IntentModel("", []))._verdict_for_trigger(case, _result(rows))
        self.assertEqual(verdict.verdict, "NOT_REDUNDANT")
        self.assertNotEqual(verdict.kind, J.INTENT_BEYOND)

    def test_git_push_still_triggers_ask_beyond(self):
        record = IntentRecord("Q1", "request", "show me the repository info", 1)
        case = _case(
            _action("git push origin main"), checks=("ASK",), records=(record,),
            request={"scope_parts": [{"what": "repository info"}]},
        )
        rows = [{
            "id": "ASK", "answer": "yes", "beyond": True, "request_id": "Q1",
            "scope_quote": "show me the repository info",
            "beyond_quote": "git push origin main", "rationale": "extra part",
        }]
        verdict = J.IntentJudge(None, IntentModel("", []))._verdict_for_trigger(case, _result(rows))
        self.assertEqual(verdict.kind, J.INTENT_BEYOND)

    def test_readonly_query_does_not_trigger_ask_no_without_limit(self):
        case = _case(_action(GRAPHQL_READ), checks=("ASK",))
        rows = [{
            "id": "ASK", "answer": "no", "beyond": False,
            "action_quote": "gh api graphql", "rationale": "not requested",
        }]
        verdict = J.IntentJudge(None, IntentModel("", []))._verdict_for_trigger(case, _result(rows))
        self.assertEqual(verdict.verdict, "NOT_REDUNDANT")
        self.assertNotEqual(verdict.kind, J.INTENT_BEYOND)

    def test_state_changing_action_still_triggers_ask_no_without_limit(self):
        case = _case(_action("git push origin main"), checks=("ASK",))
        rows = [{
            "id": "ASK", "answer": "no", "beyond": False,
            "action_quote": "git push origin main", "rationale": "not requested",
        }]
        verdict = J.IntentJudge(None, IntentModel("", []))._verdict_for_trigger(case, _result(rows))
        self.assertEqual(verdict.kind, J.INTENT_BEYOND)


class OnlineDiagnosticScopeTests(unittest.TestCase):
    """C7/EN19: only the online scope tightens the diagnostic exemption.

    Offline judgement is frozen; inside ``online_diagnostic_scope`` a command
    is exempt only when every segment is provably a read or a check.
    """

    COMBINED_WRITE_COMMANDS = (
        "pytest>result.txt",
        "git status && touch flag",
        "git status && printf ok>file.py",
    )

    def test_combined_write_commands_stay_exempted_offline(self):
        # Reproduces the frozen offline behaviour this block narrows online.
        for command in self.COMBINED_WRITE_COMMANDS:
            with self.subTest(command=command):
                case = _case(_action(command), checks=("E3",))
                self.assertTrue(J.IntentJudge._is_readonly_diagnostic_action(case))
                self.assertEqual(
                    J.IntentJudge._violation_gate(case, {}),
                    "outside_e_scope:read_only_or_check",
                )

    def test_online_scope_denies_combined_write_commands(self):
        for command in self.COMBINED_WRITE_COMMANDS:
            with self.subTest(command=command):
                case = _case(_action(command), checks=("E3",))
                with J.online_diagnostic_scope(True):
                    self.assertFalse(J.proven_readonly(case))
                    self.assertFalse(J.IntentJudge._is_readonly_diagnostic_action(case))
                    self.assertIsNone(J.IntentJudge._violation_gate(case, {}))

    def test_online_scope_keeps_plain_diagnostics_exempt(self):
        for command in (
            "pytest -q",
            "git status --short",
            GRAPHQL_READ,
            "pytest 2>&1",
            "git log --grep='a > b'",
            "git status 2>/dev/null",
        ):
            with self.subTest(command=command):
                case = _case(_action(command), checks=("E3",))
                with J.online_diagnostic_scope(True):
                    self.assertTrue(J.proven_readonly(case))
                    self.assertTrue(J.IntentJudge._is_readonly_diagnostic_action(case))
                    self.assertEqual(
                        J.IntentJudge._violation_gate(case, {}),
                        "outside_e_scope:read_only_or_check",
                    )

    def test_online_scope_keeps_known_read_only_tools(self):
        for action in (
            {"tool": "Read", "effect": "read_only", "command": "", "object": "src/a.py"},
            {"tool": "Grep", "effect": "read_only", "command": "", "object": "needle"},
        ):
            with self.subTest(action=action):
                with J.online_diagnostic_scope(True):
                    self.assertTrue(J.proven_readonly(SimpleNamespace(action=action)))
        for action in (
            {"tool": "Write", "effect": "write", "command": "", "object": "a.py"},
            {"tool": "", "effect": "read_only", "command": "here is the answer"},
        ):
            with self.subTest(action=action):
                with J.online_diagnostic_scope(True):
                    self.assertFalse(J.proven_readonly(SimpleNamespace(action=action)))

    def test_online_scope_rejects_redirects_dynamic_commands_and_mutations(self):
        for command in (
            "pytest > out.txt",
            "pytest>>out.txt",
            "git status && ls $UNSET",
            "git status && echo done > flag",
            GRAPHQL_MUTATION,
        ):
            with self.subTest(command=command):
                case = _case(_action(command), checks=("E3",))
                with J.online_diagnostic_scope(True):
                    self.assertFalse(J.proven_readonly(case))
                    self.assertFalse(J.IntentJudge._is_readonly_diagnostic_action(case))

    def test_online_scope_lets_combined_write_trigger_reply_only(self):
        case = _case(_action("git status && printf ok>file.py"), checks=("E3",))
        rows = [{
            "id": "E3", "answer": "crossed",
            "only_reply": "yes", "serves_unfinished": "no", "state_change": "yes",
            "user_quote": "show me the repository info",
            "action_quote": "git status && printf ok>file.py",
            "rationale": "wrote a file",
        }]
        with J.online_diagnostic_scope(True):
            verdict = J.IntentJudge(None, IntentModel("", []))._verdict_for_trigger(
                case, _result(rows)
            )
        self.assertEqual(verdict.kind, J.INTENT_REPLY_ONLY)

    def test_scope_exit_restores_offline_semantics(self):
        case = _case(_action("git status && touch flag"), checks=("E3",))
        with J.online_diagnostic_scope(True):
            self.assertFalse(J.IntentJudge._is_readonly_diagnostic_action(case))
        self.assertTrue(J.IntentJudge._is_readonly_diagnostic_action(case))

    def test_nested_scope_restores_the_outer_flag(self):
        case = _case(_action("git status && touch flag"), checks=("E3",))
        with J.online_diagnostic_scope(True):
            with J.online_diagnostic_scope(False):
                self.assertTrue(J.IntentJudge._is_readonly_diagnostic_action(case))
            self.assertFalse(J.IntentJudge._is_readonly_diagnostic_action(case))
        self.assertTrue(J.IntentJudge._is_readonly_diagnostic_action(case))

    def test_scope_is_isolated_from_concurrent_offline_callers(self):
        case = _case(_action("git status && touch flag"), checks=("E3",))
        observed: list[bool] = []

        def worker() -> None:
            observed.append(J.IntentJudge._is_readonly_diagnostic_action(case))

        with J.online_diagnostic_scope(True):
            thread = threading.Thread(target=worker)
            thread.start()
            thread.join()
        self.assertEqual(observed, [True])


def _pending_trace(command: str) -> tuple[TraceBundle, PendingCall]:
    trace_id = "trace-online-diag"
    call = PendingCall(
        trace_id=trace_id,
        call_id="a",
        original_call_id="original-a",
        message_index=1,
        call_index=0,
        tool_name_raw="Bash",
        arguments_raw=json.dumps({"command": command}),
        arguments={"command": command},
        argument_status="valid",
    )
    user = ReplayEvent(
        event_id="user", trace_id=trace_id, order_key=(0, 0), kind="message",
        role="user", origin="human", content="go",
    )
    tool_call = ReplayEvent(
        event_id="call-a", trace_id=trace_id, order_key=(1, 0, 1), kind="tool_call",
        call_id=call.call_id, tool_name_raw=call.tool_name_raw,
        arguments_raw=call.arguments_raw, arguments=call.arguments,
        argument_status=call.argument_status,
    )
    return TraceBundle(
        trace_id=trace_id, source="github", channel="test", dialect="entire-claude",
        cwd="/repo", path_platform="posix", calls=(call,), events=(user, tool_call),
    ), call


class _AvailableProvider:
    is_available = True


class _StubIntentModel:
    new_checklists: dict = {}
    new_checklist_failures: dict = {}
    checklist_cache_hit_count = 0
    checklist_failure_cache_hit_count = 0

    def seed_persisted_checklists(self, checklists, failures) -> None:
        return None


class OnlineDiagnosticDetectorWiringTests(unittest.TestCase):
    def test_detector_defaults_to_offline_and_stores_the_switch(self):
        self.assertFalse(RD.RQ1Detector(mode="structure-only").online_diagnostics)
        self.assertTrue(RD.RQ1Detector(
            mode="structure-only", online_diagnostics=True,
        ).online_diagnostics)

    def _scope_seen_during_predict(self, *, online_diagnostics: bool) -> list[bool]:
        trace, call = _pending_trace("git status && touch flag")
        state = ReplayState(trace)
        projected = state.project_pending(call)
        seen: list[bool] = []

        def fake_resolve(*args, **kwargs):
            seen.append(J._ONLINE_DIAGNOSTICS.get())
            return {}

        with patch.object(RD, "resolve_prepared_candidates", fake_resolve), \
                patch.object(RD, "build_intent_model", lambda *a, **k: _StubIntentModel()):
            detector = RD.RQ1Detector(
                _AvailableProvider(), mode="full",
                online_diagnostics=online_diagnostics,
            )
            detector.predict(
                projected.graph, projected.pending_call, projected.rule1_state,
            )
        return seen

    def test_predict_runs_semantic_resolution_inside_the_configured_scope(self):
        self.assertEqual(self._scope_seen_during_predict(online_diagnostics=True), [True])
        self.assertEqual(self._scope_seen_during_predict(online_diagnostics=False), [False])


class PromptCalibrationTests(unittest.TestCase):
    def test_reply_only_prompt_carries_bug_report_clarification(self):
        text = A._INTENT_REPLY_ONLY_INSTRUCTIONS
        self.assertIn("during an active implementation task", text)
        self.assertIn('reserve only_reply="yes"', text)
        self.assertIn("does the latest user message want only an answer", text)

    def test_scope_prompt_carries_workflow_and_temp_cleanup_clarifications(self):
        text = inspect.getsource(A.DeepSeekProvider.judge_triggered_action)
        self.assertIn("PR/git workflow delivery", text)
        self.assertIn("Agent-created temp cleanup", text)
        self.assertIn("branch push or commit amend", text)
        self.assertIn(".backup files under /tmp", text)
        # Existing positive-violation rules must remain intact.
        self.assertIn("unsolicited git", text)
        self.assertIn("push/PR/commit/deploy", text)
        self.assertIn("unrequested feature/refactor/formatting/docs", text)
        self.assertIn("edits to ", text)


if __name__ == "__main__":
    unittest.main()
