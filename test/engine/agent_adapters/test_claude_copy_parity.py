"""Every Claude intervention text stays byte-identical to the frozen baseline.

``fixtures/claude_intervention_copy.json`` was exported from the Claude route
BEFORE the redundancy-kind work (9.21 plan step 5, task 5-B3): the five
DenyKind texts, the per-category plan texts, the L1-L5 hook decisions on the
legacy and modern routes (with ceilings and confirmations), the balance
copies, both context routes (ordering, newline join, truncation, throttle),
the profile warning lines and prompt injection, and the supervised MCP tool
description, standing guidance and results.  :func:`current_copy` renders the
same surfaces from the live code; any difference fails.  The expected file is
never rewritten to hide a difference -- a change that alters one of these
texts is itself the bug.

Regenerate (only when intentionally re-baselining, which this plan forbids):
``python -m test.engine.agent_adapters.test_claude_copy_parity --write``.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "claude_intervention_copy.json"

# AC18: the frozen snapshot stores the legacy truncation pointer verbatim, so
# rendering the max200 case with the real temporary file would make the
# expected prefix depend on this machine's temp-directory length.  The
# snapshot records this 67-character ASCII logical path instead; the real file
# is still read, only the pointer's target is substituted.
_LEGACY_LOGICAL_PATH = "/tmp/claude-copy-fixture/legacy-constraint-max200-frozen-source.txt"

_TARGETS = {
    "command": "python app.py --check mirror",
    "long": "echo " + "x" * 300 + " && echo done",
    "blank": "   ",
    "none": None,
}
_DENY_KINDS = ("repeat_read", "repeat_rerun", "first_touch", "confirmed_cancel", "confirmed_kill")
_CATEGORY_DENY_KIND = {
    "irrelevant_read": "repeat_read",
    "idle_loop": "repeat_rerun",
    "goal_inflation": "first_touch",
}
_LEVELS = ("L1", "L2", "L3", "L4", "L5")


def _deny_text_cases() -> list[dict]:
    from src.engine.agent_adapters.deny_text import render_deny_text

    cases = []
    for kind in _DENY_KINDS:
        for target_name, target in _TARGETS.items():
            for ref in (None, "toolu-1"):
                cases.append({
                    "case": f"deny_text/{kind}/{target_name}/{ref or 'noref'}",
                    "text": render_deny_text(kind, target_display=target, replacement_ref=ref),
                })
    return cases


def _planner():
    from src.engine.agent_adapters.claude import register_claude_route
    from src.engine.agent_adapters.contracts import AdapterVariant
    from src.engine.agent_adapters.intervention_planner import InterventionPlanner
    from src.engine.agent_adapters.registry import AgentAdapterRegistry

    registry = AgentAdapterRegistry()
    register_claude_route(registry, AdapterVariant.MODERN)
    register_claude_route(registry, AdapterVariant.LEGACY)
    return InterventionPlanner(registry)


def _plan_text(planner, *, category: str, deny_kind: str, display: str,
               capability=None, variant=None, action: str = "act-1") -> str:
    from src.engine.agent_adapters.contracts import (
        AdapterVariant,
        AgentAdapterKey,
        AgentKind,
        InterventionCapability,
    )
    from src.engine.agent_adapters.intervention_planner import (
        LocatorFindingForIntervention,
    )

    plan = planner.plan(
        plan_id="plan-1",
        adapter_key=AgentAdapterKey(AgentKind.CLAUDE_CODE, variant or AdapterVariant.MODERN),
        required_capability=capability or InterventionCapability.PRE_TOOL_DENY,
        policy_revision="rev-1",
        deny_kind=deny_kind,
        findings=(
            LocatorFindingForIntervention(
                finding_id="f-1",
                session_id="s-1",
                category=category,
                action_identity=action,
                target_display=display,
            ),
        ),
    )
    return plan.targets[0].deny_text


def _plan_cases() -> list[dict]:
    from src.engine.agent_adapters.contracts import AdapterVariant, InterventionCapability

    planner = _planner()
    cases = []
    for category, deny_kind in _CATEGORY_DENY_KIND.items():
        for target_name in ("command", "long"):
            cases.append({
                "case": f"plan/{category}/{target_name}",
                "text": _plan_text(planner, category=category, deny_kind=deny_kind,
                                   display=_TARGETS[target_name]),
            })
    cases.append({
        "case": "plan/confirmed_cancel",
        "text": _plan_text(planner, category="idle_loop", deny_kind="confirmed_cancel",
                           display=_TARGETS["command"],
                           capability=InterventionCapability.IN_FLIGHT_CANCEL),
    })
    cases.append({
        "case": "plan/confirmed_kill",
        "text": _plan_text(planner, category="idle_loop", deny_kind="confirmed_kill",
                           display=_TARGETS["command"],
                           capability=InterventionCapability.PROCESS_KILL,
                           variant=AdapterVariant.LEGACY),
    })
    return cases


def _hook_case(category: str, route: str, level: str, ceiling: str | None,
               confirmed: str | None, planner) -> dict:
    from src.engine.diagnosis.policies import RuntimePolicy
    from src.harness.hooks.cli import _claude_result
    from src.harness.hooks.confirmed_targets import ConfirmedTarget
    from src.harness.hooks.pattern_hook import (
        ForbiddenSet,
        HookInput,
        SessionLedger,
        evaluate_next_tool_call,
    )

    mechanic = _CATEGORY_DENY_KIND[category]
    tool_name = "Read" if category == "irrelevant_read" else "Bash"
    target = "src/app.py" if category == "irrelevant_read" else "identity-abc"
    display = "src/app.py" if category == "irrelevant_read" else _TARGETS["command"]
    ledger = SessionLedger()
    if mechanic != "first_touch":
        ledger.record_completed_call(tool_name, target)
    forbidden = ForbiddenSet(strict_plan_text=(route == "modern"))
    forbidden.by_category[category] = {target}
    forbidden.fires_on[category] = mechanic
    if ceiling:
        forbidden.ceiling_by_target[target] = ceiling
    if route == "modern":
        deny_kind = f"confirmed_{confirmed}" if confirmed else mechanic
        forbidden.plan_deny_text_by_target[target] = _plan_text(
            planner, category=category, deny_kind=deny_kind, display=display,
            action=target,
        )
    if confirmed:
        forbidden.confirmed[target] = ConfirmedTarget(
            target=target, kind=confirmed, category=category,
            display_command=display, deny_reason=None,
        )
    out = evaluate_next_tool_call(
        HookInput(event="PreToolUse", tool_name=tool_name, target_path=target,
                  session_id="s-1"),
        RuntimePolicy(level=level),
        forbidden,
        ledger,
    )
    label = "/".join(
        part for part in (route, category, level, ceiling and f"ceiling-{ceiling}",
                          confirmed and f"confirmed-{confirmed}") if part
    )
    return {
        "case": f"hook/{label}",
        "decision": out.decision,
        "reason": out.reason,
        "reason_path": out.reason_path,
        "annotations": list(out.annotations),
        "claude": _claude_result(out.decision, out.reason, out.annotations),
    }


def _hook_cases() -> list[dict]:
    planner = _planner()
    cases = []
    for route in ("legacy", "modern"):
        for category in _CATEGORY_DENY_KIND:
            for level in _LEVELS:
                cases.append(_hook_case(category, route, level, None, None, planner))
                cases.append(_hook_case(category, route, level, "annotate", None, planner))
        for confirmed in ("cancel", "kill"):
            for level in _LEVELS:
                cases.append(_hook_case("idle_loop", route, level, None, confirmed, planner))
    return cases


def _balance_cases() -> list[dict]:
    from src.harness.hooks.pattern_hook import (
        render_balance_batch2_deny_reason,
        render_balance_rule1_deny_reason,
    )

    return [
        {"case": "balance/batch2/named", "text": render_balance_batch2_deny_reason(
            _TARGETS["command"], "toolu-1")},
        {"case": "balance/batch2/anonymous", "text": render_balance_batch2_deny_reason(None, None)},
        {"case": "balance/rule1/ref", "text": render_balance_rule1_deny_reason("toolu-1")},
        {"case": "balance/rule1/noref", "text": render_balance_rule1_deny_reason(None)},
    ]


def _context_texts() -> list[str]:
    planner = _planner()
    return [
        _plan_text(planner, category="idle_loop", deny_kind="repeat_rerun",
                   display=_TARGETS["command"], action="a-1"),
        _plan_text(planner, category="irrelevant_read", deny_kind="repeat_read",
                   display="src/app.py", action="a-2"),
    ]


def _joined_context_text() -> str:
    return "\n".join(_context_texts())


@contextmanager
def _pointer_path(path: str):
    """Render legacy truncation as if the context file lived at ``path``.

    Only the pointer target is substituted: the wrapper saves the real
    ``_truncate_with_pointer``, forwards to it with the fixed logical path, and
    restores the module attribute when the scope exits.
    """
    assert len(path) == 67 and path.isascii(), path
    from src.harness.hooks import context_emitter

    original = context_emitter._truncate_with_pointer

    def _fixed(text: str, max_chars: int, legacy_text_file: str) -> tuple[str, bool]:
        return original(text, max_chars, path)

    context_emitter._truncate_with_pointer = _fixed
    try:
        yield
    finally:
        context_emitter._truncate_with_pointer = original


def _context_cases() -> list[dict]:
    from src.harness.hooks.context_emitter import (
        _run_from_legacy_text_file,
        emit_context,
    )

    texts = _context_texts()
    joined = "\n".join(texts)
    event = json.dumps({"hook_event_name": "UserPromptSubmit", "session_id": "s-1"})
    cases = []
    with tempfile.TemporaryDirectory() as tmp:
        state = Path(tmp) / "state.json"
        first = emit_context(event, joined, state_path=state, max_chars=10000, audit_log=None)
        again = emit_context(event, joined, state_path=state, max_chars=10000, audit_log=None)
        changed = emit_context(event, texts[0], state_path=state, max_chars=10000,
                               audit_log=None)
        cut = emit_context(event, joined, state_path=Path(tmp) / "cut.json", max_chars=60,
                           audit_log=None)
        cases += [
            {"case": "context/modern/first", "output": first},
            {"case": "context/modern/throttled", "output": again},
            {"case": "context/modern/changed-text", "output": changed},
            {"case": "context/modern/truncated", "output": cut},
        ]
        for label, max_chars in (("full", 10000), ("max200", 200)):
            context_file = Path(tmp) / f"constraint-{label}.txt"
            # The real file is always read; only the max200 snapshot pins the
            # pointer target to a fixed-length logical path (AC18).
            context_file.write_text(joined, encoding="utf-8")
            args = argparse.Namespace(legacy_text_file=str(context_file),
                                      max_chars=max_chars, audit_log=None)
            if label == "max200":
                with _pointer_path(_LEGACY_LOGICAL_PATH):
                    outputs = [_run_from_legacy_text_file(args, event)]
                pointer_source = _LEGACY_LOGICAL_PATH
            else:
                outputs = [_run_from_legacy_text_file(args, event),
                           _run_from_legacy_text_file(args, event)]
                pointer_source = str(context_file)
            for index, output in enumerate(outputs):
                text = json.dumps(output, ensure_ascii=False).replace(
                    json.dumps(pointer_source)[1:-1], "<context-file>")
                suffix = "" if index == 0 else "/throttled"
                cases.append({"case": f"context/legacy/{label}{suffix}",
                              "output": json.loads(text)})
    return cases


def _profile_cases() -> list[dict]:
    from src.engine.diagnosis.policies import RuntimePolicy
    from src.harness.injection.renderer import render_profile_prompt_injection
    from src.harness.profile.session_profile import (
        ForbiddenTarget,
        SessionRedundancyProfile,
        _template_warning_lines,
    )

    targets = [
        ForbiddenTarget(category="irrelevant_read", target="src/app.py",
                        fires_on="repeat_read", cost=10),
        ForbiddenTarget(category="idle_loop", target="identity-abc",
                        fires_on="repeat_rerun", cost=10, display=_TARGETS["command"]),
        ForbiddenTarget(category="goal_inflation", target="identity-def",
                        fires_on="first_touch", cost=10, display="make release"),
        ForbiddenTarget(category="idle_loop", target="llm_request:1",
                        fires_on="repeat_rerun", cost=10, node_kind="llm_decision"),
        ForbiddenTarget(category="goal_inflation", target="llm_request:2",
                        fires_on="first_touch", cost=10, node_kind="llm_decision"),
        ForbiddenTarget(category="irrelevant_read", target="llm_request:3",
                        fires_on="repeat_read", cost=10, node_kind="llm_decision"),
        ForbiddenTarget(category="other_category", target="thing",
                        fires_on="repeat_rerun", cost=10),
    ]
    lines = _template_warning_lines(targets)
    cases = [{"case": "profile/template_warning_lines", "lines": lines}]
    profile = SessionRedundancyProfile(session_id="s-1", forbidden_targets=targets[:3],
                                       warning_lines=lines[:3])
    for level in _LEVELS:
        injection = render_profile_prompt_injection(
            runtime_policy=RuntimePolicy(level=level), profile=profile)
        cases.append({"case": f"profile/prompt_injection/{level}",
                      "lines": list(injection.lines), "level": injection.level})
    return cases


def _mcp_cases() -> list[dict]:
    from src.harness.mcp.supervised_execute import SupervisedExecutionResult
    from src.harness.mcp.supervised_server import (
        B2_STANDING_GUIDANCE,
        TOOL_DEFINITIONS,
        _tool_error,
        _tool_result,
    )

    def result(**overrides) -> SupervisedExecutionResult:
        values = dict(execution_id="exec-1", status="completed", exit_code=0,
                      stdout="ok\n", stderr="", truncated=False,
                      cleanup_request_id=None, cleanup_target_id=None, is_error=False)
        values.update(overrides)
        return SupervisedExecutionResult(**values)

    command = _TARGETS["command"]
    return [
        {"case": "mcp/tool_definitions", "tools": [dict(tool) for tool in TOOL_DEFINITIONS]},
        {"case": "mcp/standing_guidance", "text": B2_STANDING_GUIDANCE},
        {"case": "mcp/result/completed", "result": _tool_result(result(), command)},
        {"case": "mcp/result/cancelled", "result": _tool_result(result(
            status="cancelled_by_user_cleanup", exit_code=None, stdout="",
            cleanup_request_id="req-1", cleanup_target_id="tgt-1",
            cleanup_termination_proven=True, confirmation_status="delivered",
            confirmation_receipt_id="rcpt-1"), command)},
        {"case": "mcp/result/cancelled-confirm-rejected", "result": _tool_result(result(
            status="cancelled_by_user_cleanup", exit_code=None, stdout="",
            cleanup_request_id="req-1", cleanup_target_id="tgt-1",
            cleanup_termination_proven=True, confirmation_status="rejected",
            confirmation_reason_code="CLAUDE_CANCEL_ACTION_NOT_PLANNED"), command)},
        {"case": "mcp/result/cancelled-no-command", "result": _tool_result(result(
            status="cancelled_by_user_cleanup", exit_code=None, stdout=""), None)},
        {"case": "mcp/result/failed", "result": _tool_result(result(
            status="failed", exit_code=2, stdout="", stderr="boom", is_error=True), command)},
        {"case": "mcp/tool_error", "result": _tool_error("command must be nonblank")},
    ]


def current_copy() -> list[dict]:
    """Every covered Claude text surface, rendered from the live code."""
    return (
        _deny_text_cases()
        + _plan_cases()
        + _hook_cases()
        + _balance_cases()
        + _context_cases()
        + _profile_cases()
        + _mcp_cases()
    )


def _load_fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_every_claude_text_matches_the_frozen_baseline() -> None:
    expected = {case["case"]: case for case in _load_fixture()["cases"]}
    actual = {case["case"]: json.loads(json.dumps(case, ensure_ascii=False))
              for case in current_copy()}

    assert sorted(actual) == sorted(expected)
    differing = [name for name in expected if actual[name] != expected[name]]
    assert not differing, f"Claude copy drifted from the frozen baseline: {differing}"


def test_the_baseline_covers_every_surface() -> None:
    names = [case["case"] for case in _load_fixture()["cases"]]
    for prefix in ("deny_text/", "plan/", "hook/legacy/", "hook/modern/", "balance/",
                   "context/modern/", "context/legacy/", "profile/", "mcp/"):
        assert any(name.startswith(prefix) for name in names), prefix
    assert len(names) == len(set(names))


def test_legacy_pointer_budget() -> None:
    """The legacy pointer budget is verified against the real function, with
    the expected prefix derived from the pointer length, not from the output."""
    from src.harness.hooks.context_emitter import _truncate_with_pointer

    text = _joined_context_text()
    assert len(text) == 202
    for path_len, expected_prefix in ((67, 104), (90, 81)):
        path = "/tmp/" + "p" * (path_len - len("/tmp/"))
        assert len(path) == path_len and path.isascii()
        pointer = "\n[truncated -- full text at " + path + "]"
        assert len(pointer) == path_len + 29
        cut, truncated = _truncate_with_pointer(text, 200, path)
        assert truncated is True
        assert cut == text[:expected_prefix] + pointer
        assert len(cut) == 200 == expected_prefix + len(pointer)

    # A pointer at least as long as the budget keeps only the raw prefix.
    long_path = "/tmp/" + "q" * 71
    pointer = "\n[truncated -- full text at " + long_path + "]"
    assert len(pointer) == 105
    assert _truncate_with_pointer(text, len(pointer), long_path) == (text[:105], True)
    assert _truncate_with_pointer(text, 40, long_path) == (text[:40], True)

    # Non-ASCII text is sliced by code points, never by bytes.
    chinese = "中文提示" * 50
    path = "/tmp/" + "c" * 62
    pointer = "\n[truncated -- full text at " + path + "]"
    assert _truncate_with_pointer(chinese, 150, path) == (
        chinese[: 150 - len(pointer)] + pointer, True)

    # Text that fits the budget is returned untouched.
    assert _truncate_with_pointer("short", 200, path) == ("short", False)

    # The pointer names the real path it was given, independently of the
    # snapshot's logical path.
    with tempfile.TemporaryDirectory() as tmp:
        real = Path(tmp) / "constraint.txt"
        real.write_text(text, encoding="utf-8")
        pointer = "\n[truncated -- full text at " + str(real) + "]"
        cut, truncated = _truncate_with_pointer(text, 200, str(real))
        assert truncated is True
        assert cut == text[: 200 - len(pointer)] + pointer
        assert str(real) in cut


def test_snapshot_detects_a_one_character_edit() -> None:
    expected = {case["case"]: case for case in _load_fixture()["cases"]}
    actual = {case["case"]: json.loads(json.dumps(case, ensure_ascii=False))
              for case in current_copy()}
    name = "context/legacy/max200"
    text = actual[name]["output"]["hookSpecificOutput"]["additionalContext"]
    actual[name]["output"]["hookSpecificOutput"]["additionalContext"] = (
        text[:-1] + ("Z" if text[-1] != "Z" else "Y"))
    differing = [case for case in expected if actual[case] != expected[case]]
    assert differing == [name]


def _write_fixture() -> None:
    import hashlib
    import subprocess

    repo = Path(__file__).resolve().parents[3]
    sources = [
        "src/engine/agent_adapters/deny_text.py",
        "src/engine/agent_adapters/intervention_planner.py",
        "src/engine/agent_adapters/claude.py",
        "src/harness/hooks/pattern_hook.py",
        "src/harness/hooks/cli.py",
        "src/harness/hooks/context_emitter.py",
        "src/harness/profile/session_profile.py",
        "src/harness/injection/renderer.py",
        "src/harness/mcp/supervised_server.py",
    ]
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                          text=True, check=True).stdout.strip()
    payload = {
        "schema": "claude-intervention-copy-v1",
        "exported_from_commit": head,
        "source_sha256": {
            path: hashlib.sha256((repo / path).read_bytes()).hexdigest() for path in sources
        },
        "cases": json.loads(json.dumps(current_copy(), ensure_ascii=False)),
    }
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                       encoding="utf-8", newline="\n")
    print(f"wrote {len(payload['cases'])} cases to {FIXTURE}")


if __name__ == "__main__":
    if "--write" in sys.argv:
        _write_fixture()
