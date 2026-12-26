"""W1-MATURE-V26: notes and blocks state only what the records show."""

from __future__ import annotations

import json
import re

import pytest

from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.balance.lightweight_loop import LightweightBalanceLoop
from src.engine.detection.redundancy import online_policy, staged_levers
from src.engine.detection.redundancy.check_evidence import check_results
from src.engine.detection.redundancy.online_engine import (
    OnlineDetectionSession,
    PreToolStepResult,
)
from src.engine.detection.redundancy.online_governor import OnlineGovernor
from src.engine.detection.redundancy.online_policy import (
    ACTIVE_SUBTYPES,
    SUBTYPE_TO_TIER,
    _TIER_TO_MAJOR,
    ExecutionState,
    InterventionAction,
    NormalizedSubtype,
    render_safe,
)
from src.engine.detection.redundancy.online_runtime import build_stage25_policy
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.detection.redundancy.staged_levers import (
    CallFacts,
    StagedLeverEngine,
)
from src.engine.detection.redundancy.verified_finish import (
    VerifiedFinishTracker,
    parse_checked_items,
)
from test_online_governor_constraints import (
    HOST_CAPABILITIES,
    TID,
    _call,
    _e2_predict,
    _prompt,
    _tool_call,
    _trace,
)
from test_staged_finish import _Disk, _write
from test_w1_mature_v2 import (
    _FinishClientStub,
    _delivered,
    _post_result,
    _read_batches,
    _v2_governor,
    _v2_rows,
    _v23_codes,
)

#: Wording that tells the agent to end its work instead of what to do next.
_STOP_WORDS = re.compile(
    r"\bstop|\bhalt|\bcease|\babort|\bquit\b|\bskip\b|\?|do not (?:re-?run|repeat|"
    r"continue|verify|check)|停",
    re.I,
)

ESLINT_CRASH = (
    " app/layouts/default.vue | 4 +-\n[stderr]\n\nOops! Something went wrong! :(\n\n"
    "ESLint: 9.39.1\n\nError [ERR_MODULE_NOT_FOUND]: Cannot find package "
    "'@antfu/eslint-config' imported from E:\\w\\eslint.config.mjs\n"
)
ESLINT_THEN_DIFF = (
    "pnpm exec eslint app/layouts/default.vue unocss.config.ts; git diff --stat; "
    "git diff -- app/layouts/default.vue unocss.config.ts package.json"
)


def _status(command: str, output: str = "", tool: str = "pwsh") -> list[str]:
    results = check_results(tool, {"command": command}, output, True)
    return [result.status for result in results]


# -- 1. what a command shows about its checks -------------------------------


@pytest.mark.parametrize(
    ("command", "output", "expected"),
    [
        # T0417 r0: the last sub-command succeeded, ESLint did not.
        (ESLINT_THEN_DIFF, ESLINT_CRASH, ["fail"]),
        # Same command without any visible result: the exit code is git's.
        (ESLINT_THEN_DIFF, " 1 file changed", ["unproven"]),
        ("npx eslint src", "(no output)", ["pass"]),
        ("npx tsc --noEmit 2>&1 | Select-Object -Last 20", "", ["pass"]),
        ("npx eslint src", "src/a.js\n  1:1  error\n[exit code: 1]", ["fail"]),
        ("npm run lint && npm run build", "", ["pass", "pass"]),
        ("npm run lint; npm run build", "✓ built in 787ms", ["unproven", "pass"]),
        ("npm run lint || echo failed", "", ["unproven"]),
        (
            "npm run lint; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; git status",
            "",
            ["pass"],
        ),
        # T0464 r2: the call exits with the check's own exit code.
        ("npx eslint src 2>&1 | Tee-Object -FilePath lint.log; exit $LASTEXITCODE", "", ["pass"]),
        (
            "python build\\fetch.py 2>&1 | Tee-Object -FilePath fetch.log; exit $LASTEXITCODE",
            "OK: 98 debs",
            ["ran"],
        ),
        ("npx eslint src; exit $LASTEXITCODE", "a.js\n  1:1  error\n[exit code: 1]", ["fail"]),
        (
            "npm test; if ($LASTEXITCODE -eq 0) { npm run build }",
            "✓ built in 45ms",
            ["pass", "pass"],
        ),
        ("npm test; if ($LASTEXITCODE -eq 0) { npm run build }", "", ["unproven"] * 2),
        (
            'npx eslint a.js; Write-Output "eslint exit=$LASTEXITCODE"; git diff',
            "eslint exit=0\n",
            ["pass"],
        ),
        (
            'npx eslint a.js; Write-Output "eslint exit=$LASTEXITCODE"; git diff',
            "eslint exit=2\n",
            ["fail"],
        ),
        (
            "python -m compileall -q src; if ($LASTEXITCODE -eq 0) { 'compile ok' }; ls",
            "compile ok\n",
            ["pass"],
        ),
        # T0410 r0: the check sat in a branch that was not taken.
        (
            "if (Test-Path node_modules) { npx tsc --noEmit } else { "
            "Write-Output 'node_modules missing' }",
            "node_modules missing",
            ["unproven"],
        ),
        ("pytest -q; git diff --stat", "12 passed in 0.3s\n 1 file changed", ["pass"]),
        # Vitest prints two lines per run, which still speak for one run only.
        (
            "npx vitest run a; npx vitest run b; ls",
            " Test Files  1 passed (1)\n      Tests  9 passed (9)",
            ["unproven"] * 2,
        ),
        (
            'npx tsc; "exit=$LASTEXITCODE"; npx eslint a; "exit=$LASTEXITCODE"',
            "exit=0\nexit=1",
            ["fail"] * 2,
        ),
        ("pytest -q a; pytest -q b; ls", "12 passed in 0.3s", ["unproven"] * 2),
        ("node simulate.mjs", "round 1 -> 3 repeats", ["ran"]),
        ("node simulate.mjs", "round 1\nfailures: 0", ["pass"]),
        ("python -c \"import json; json.load(open('a'))\"", "MISMATCH a", ["unproven"]),
        ("python -m pip list | Select-String 'pytest'", "pytest 9.0", []),
        ("rg 'npm test' README.md", "npm test", []),
        ("npm test", "[still running after 120000ms; moved to background job x]", []),
    ],
)
def test_each_check_is_judged_from_its_own_result(command, output, expected) -> None:
    assert _status(command, output) == expected


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("npx eslint src | tail -5", ["unproven"]),
        ("set -o pipefail; npx eslint src | tail -5", ["pass"]),
        ("npx eslint src; echo done", ["unproven"]),
        ("set -e\nnpx eslint src\necho done", ["pass"]),
        ("npx eslint src || true", ["unproven"]),
        ("npx eslint src; echo exit=$?; ls", ["unproven"]),
        ("npx eslint src; exit $?", ["pass"]),
        ("npx eslint src | tail -5; exit $?", ["unproven"]),
        ("for f in *.sh; do bash -n $f; done", ["unproven"]),
    ],
)
def test_bash_exit_codes_only_cover_what_bash_reports(command, expected) -> None:
    assert _status(command, tool="bash") == expected


@pytest.mark.parametrize(
    ("tool", "command", "output", "expected"),
    [
        # Skipped, negated or only listed: the exit code is not the check's.
        ("bash", "git --version || pytest -q", "git version 2", ["unproven"]),
        ("bash", "true || pytest -q && echo done", "done", ["unproven"]),
        ("bash", "exit 0; pytest -q", "", ["unproven"]),
        ("bash", "! pytest -q", "", ["unproven"]),
        ("bash", "(true || pytest -q)", "", ["unproven"]),
        ("bash", "set -e; if false; then pytest -q; fi; ls", "", ["unproven"]),
        ("bash", "true # pytest", "", []),
        ("bash", "pytest --collect-only", "2 tests collected", []),
        ("pwsh", "bash install.sh --help; \"exit=$LASTEXITCODE\"", "exit=0", []),
        ("pwsh", "bash -c 'true||pytest'", "", []),
        (
            "pwsh",
            "if (-not (Test-Path a)) { 'none'; exit 0 }; pytest -q",
            "",
            ["unproven"],
        ),
        ("bash", "echo 'exit 0' > a.sh; pytest -q", "", ["pass"]),
        # PowerShell: ``exit $?`` ends with 0 after a failure.
        ("pwsh", "pytest -q; exit $?", "", ["unproven"]),
        ("pwsh", "pytest -q; if ($LASTEXITCODE -ne 0) { exit 0 }", "", ["unproven"]),
        (
            "pwsh",
            "pytest -q; if ($LASTEXITCODE -ne 0) { Write-Host 'exit' }; ls",
            "",
            ["unproven"],
        ),
        ("pwsh", "pytest -q; $rc=$LASTEXITCODE; $rc=0; exit $rc", "", ["unproven"]),
        ("pwsh", "pytest -q; $rc=$LASTEXITCODE; ls; exit $rc", "", ["pass"]),
        (
            "pwsh",
            "pytest -q; $rc=$LASTEXITCODE; if ($rc -ne 0) { exit $rc }; ls",
            "",
            ["pass"],
        ),
        # A later program in the pipeline sets the exit code, a cmdlet does not.
        ("pwsh", "pytest -q | python tail.py; exit $LASTEXITCODE", "", ["unproven"]),
        ("pwsh", "pytest -q | Out-Null; exit $LASTEXITCODE", "", ["pass"]),
        ("bash", "set +o pipefail; pytest -q | tail -1", "", ["unproven"]),
        ("bash", "set -euo pipefail; pytest -q | tail -1; ls", "", ["pass"]),
        ("bash", "set -e; set +e; pytest -q; true", "", ["unproven"]),
        # A stated failure outweighs a success line or a printed 0.
        ("pwsh", "pytest -q", "1 passed in 0.1s\n[exit code: 2]", ["fail"]),
        ("pwsh", 'pytest -q; "exit=$LASTEXITCODE"', "1 failed\nexit=0", ["fail"]),
        ("pwsh", 'node report.js; "exit=$LASTEXITCODE"', "MISMATCH: 1\nexit=0", ["unproven"]),
        # T0421 r2: a script that prints sizes and its exit code.
        ("pwsh", 'node mobile.mjs; "exit: $LASTEXITCODE"', "width 358\nexit: 0", ["ran"]),
        ("pwsh", "pytest -q; git diff", "+ 2 passed", ["unproven"]),
        ("pwsh", "pytest -q; git foo", "2 passed\n[exit code: 1]", ["pass"]),
    ],
)
def test_no_pass_without_proof_that_the_check_ran_and_passed(
    tool, command, output, expected
) -> None:
    assert _status(command, output, tool) == expected


# -- 2. finish note ---------------------------------------------------------


class _Session:
    def __init__(self) -> None:
        self.now = 100.0
        self.tracker = VerifiedFinishTracker(clock=lambda: self.now)
        self.tracker.set_request("Add an icon preset and use it in the layout.")
        self.tracker.set_root("/repo")
        self.tracker.workspace = _Disk()
        self.batch = -1

    def step(self, *calls) -> str | None:
        self.batch += 1
        self.now += 10
        for tool, args, output, success in calls:
            self.tracker.observe(self.batch, tool, args, output, success)
        return self.tracker.blocked_by()


def _run(command: str, output: str = "", description: str = ""):
    return ("pwsh", {"command": command, "description": description}, output, True)


def test_a_failed_lint_hidden_by_git_diff_is_no_finish_evidence() -> None:
    session = _Session()
    session.step(_write())
    assert session.step(_run(ESLINT_THEN_DIFF, ESLINT_CRASH)) == "recent_error"
    assert session.step(_run("git status")) == "failed_check_open"
    assert session.tracker.checks[-1][2] is False


def test_a_check_with_no_visible_result_does_not_open_the_note() -> None:
    session = _Session()
    session.step(_write())
    assert session.step(_run(ESLINT_THEN_DIFF, "ok")) == "no_check_after_edit"


def test_a_later_pass_in_the_same_command_does_not_hide_a_failure() -> None:
    session = _Session()
    session.step(_write())
    session.step(
        _run(
            'npx eslint a; "lint=$LASTEXITCODE"; npx tsc; "types=$LASTEXITCODE"',
            "lint=1\ntypes=0",
        )
    )
    assert session.step(_run("git status")) == "failed_check_open"
    assert session.step(_run("npx eslint a", "(no output)")) is None


def test_a_clean_rerun_of_the_same_command_clears_the_failure() -> None:
    session = _Session()
    session.step(_write())
    command = "zig fmt --check a.zig; zig test a.zig"
    session.step(_run(command, "a.zig:4:1: error: shadows 'row'\n[exit code: 1]"))
    assert session.step(_run("git status")) == "failed_check_open"
    assert session.step(_run(command, "All 3 tests passed.")) is None
    assert session.tracker._unshown_after_edit() == ["zig fmt --check a.zig"]


@pytest.mark.parametrize(
    ("first", "output", "later", "blocked"),
    [
        # A rerun whose result is not shown does not answer the failure.
        ("npm test", "1 failed", [("npm test; git status", ""), ("npm run lint", "")], True),
        ("pytest -q", "1 failed", [("node aux.js", "")], True),
        ("pytest -q", "1 failed", [("pytest -q tests/a.py", "3 passed")], False),
        ("npm run lint", "[exit code: 1]", [("npm run build", ""), ("npx eslint .", "")], False),
        ("npm run lint", "[exit code: 1]", [("npm run build", "")], True),
        ("python -m ruff check .", "[exit code: 1]", [("python -m compileall src", "")], True),
        # A throwaway script is often replaced by another one.
        ("node a.mjs", "Error\n[exit code: 1]", [("node b.mjs", "ok")], False),
    ],
)
def test_a_failure_is_only_settled_by_a_check_that_answers_it(
    first, output, later, blocked
) -> None:
    session = _Session()
    session.step(_write())
    session.step(_run(first, output))
    for command, shown in later:
        reason = session.step(_run(command, shown))
    assert (reason == "failed_check_open") is blocked


def test_source_rewritten_by_a_command_needs_a_new_check() -> None:
    session = _Session()
    session.step(_write())
    disk = session.tracker.workspace
    session.step(_run("Set-Content src/b.py good"))
    made = session.now
    for path in ("src/b.py", "out/table.csv"):
        disk.files[path] = (made, made, "")
    assert session.step(_run("pytest -q", "3 passed")) is None
    session.step(_run("Set-Content src/b.py broken; python gen.py"))
    for path in ("src/b.py", "out/table.csv"):
        disk.files[path] = (made, session.now, "")
    assert session.step(_run("git status")) == "no_check_after_edit"


def test_build_as_a_verb_is_not_about_the_build() -> None:
    session = _Session()
    session.step(_write())
    session.step(_run("npm run build", "built in 3 ms"))
    note = session.tracker.verified_message(
        [("Build a signup form", "met", "a.js"), ("npm run build passes", "met", "C1")],
        [1, 1],
    )
    assert "changed files only: Build a signup form." in note
    assert "matched to `npm run build`: npm run build passes." in note


ITEMS = [
    ("add icon preset", "met", "unocss.config.ts"),
    ("use it in the layout", "met", "default.vue"),
]


def test_note_does_not_claim_readiness_when_items_have_no_check() -> None:
    session = _Session()
    session.step(_write())
    assert session.step(_run("npm run lint", description="Lint and verify all")) is None
    note = session.tracker.verified_message(ITEMS, [0, 0])
    assert note == (
        "Passed since the last edit: `npm run lint`. Matched to the changed files "
        "only: add icon preset; use it in the layout. Cover the items without a "
        "matching check with one short command if that is possible here, and list "
        "the rest as unverified in the final answer."
    )


def test_a_lint_pass_does_not_verify_a_feature() -> None:
    session = _Session()
    session.step(_write())
    session.step(_run("npm run lint"))
    note = session.tracker.verified_message([*ITEMS[:1], ("lint passes", "met", "C1")], [1, 1])
    assert "items matched to `npm run lint`: lint passes." in note
    assert "Matched to the changed files only: add icon preset." in note


def test_unshown_item_is_named_and_no_readiness_is_claimed() -> None:
    """T0302 r1, T0424 r1, T0464 r0: one item had no evidence at all."""
    session = _Session()
    session.step(_write())
    session.step(_run("npm test", "Tests  9 passed (9)"))
    note = session.tracker.verified_message(
        [("chat works", "met", "C1"), ("minimal fix", "unclear", "")], [1, 0]
    )
    assert note.startswith("Passed since the last edit: `npm test`. ")
    assert "Not matched to any file or check: minimal fix." in note
    assert not re.search(r"everything|in place|ready", note, re.I)


def test_note_with_every_item_matched_still_claims_no_completion() -> None:
    session = _Session()
    session.step(_write())
    session.step(_run("npm test", "Tests  9 passed (9)"))
    assert session.tracker.verified_message(ITEMS, [1, 1]) == (
        "Passed since the last edit: `npm test`. Requested items matched to `npm "
        "test`: add icon preset; use it in the layout. Name these checks in the "
        "final answer."
    )
    # A number that points to no passing check verifies nothing.
    assert "changed files only" in session.tracker.verified_message(ITEMS, [1, 2])


def test_an_opened_image_is_not_reported_as_a_passed_check() -> None:
    session = _Session()
    session.step(_write())
    shot = ("read_image", {"file_path": "E:\\w\\.preview\\top.png"}, "image", True)
    assert session.step(shot) is None
    note = session.tracker.verified_message(ITEMS, [1, 1])
    assert note.startswith("No check has a passing result since the last edit. ")
    assert "Images opened: top.png." in note
    assert "Passed" not in note


def test_a_script_that_only_ran_is_reported_as_such() -> None:
    session = _Session()
    session.step(_write())
    assert session.step(_run("node simulate.mjs", "round 1 -> 3 repeats")) is None
    note = session.tracker.verified_message(ITEMS, [1, 0])
    assert "Ran with exit 0 but stated no result: `node simulate.mjs`." in note
    assert "Verified" not in note and "Passed" not in note


def test_checks_before_the_last_edit_are_not_offered_as_evidence() -> None:
    session = _Session()
    session.step(_write())
    session.step(_run("npm test", "Tests  9 passed (9)"))
    session.step(_write())
    session.step(_run("npm run build", "built in 3 ms"))
    prompt = session.tracker.prompt()
    assert "[C1] static | pass | npm run build" in prompt
    assert "npm test" not in prompt
    assert '"check":<N or 0>' in prompt


def test_parse_checked_items_ignores_unusable_numbers() -> None:
    raw = json.dumps(
        {
            "items": [
                {"need": "a", "status": "met", "evidence": "x", "check": 2},
                {"need": "b", "status": "met", "evidence": "x", "check": "C1"},
                {"need": "c", "status": "met", "evidence": "x"},
                {"need": "d", "status": "met", "evidence": "x", "check": True},
            ]
        }
    )
    assert parse_checked_items(raw)["checks"] == [2, 0, 0, 0]


@pytest.mark.parametrize(
    ("number", "part"),
    [(1, "items matched to `pytest -q`"), (0, "Matched to the changed files only")],
)
def test_finish_note_full_path(monkeypatch, number, part) -> None:
    client = _FinishClientStub(
        '{"items": [{"need": "change src/app.py", "status": "met", '
        f'"evidence": "src/app.py", "check": {number}}}]}}'
    )
    governor, session = _v2_governor(
        monkeypatch, build_stage25_policy("W1-MATURE-V26"), client
    )
    results = []
    for index, (batch, tool, args, content) in enumerate(
        [
            ("b1", "Write", {"file_path": "/repo/src/app.py", "content": "x"}, "ok"),
            ("b2", "pwsh", {"command": "pytest -q"}, "3 passed in 0.1s"),
            ("b3", "Read", {"file_path": "/repo/README.md"}, "text"),
        ],
        1,
    ):
        results.append(
            _post_result(
                governor,
                index=index,
                batch_id=batch,
                tool_name=tool,
                tool_input=args,
                content=content,
            )
        )
    assert _v23_codes(results) == ["v23_finish"]
    payload = _delivered(results)[0].payload
    assert payload.message.startswith("Passed since the last edit: `pytest -q`. ")
    assert part in payload.message
    assert payload.template_version == "gov-tpl-v26"
    row = _v2_rows(session, "v2_finish_check")[0]
    assert row["outcome"] == "delivered"
    assert row["items"] == [("change src/app.py", "met", "src/app.py")]
    assert row["item_checks"] == [number]


# -- 3. user prohibitions ---------------------------------------------------

T0226_COMMANDS = [
    "$t = Join-Path $env:TEMP \"rbtree_review_$([guid]::NewGuid().ToString('N'))\"; "
    "New-Item -ItemType Directory -Path $t | Out-Null; gcc -std=c23 -Wall -Werror -g "
    '-O1 -Iinclude src/rbtree.c tests/test_rbtree.c -o "$t\\test_rbtree.exe"; if '
    "($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }; & \"$t\\test_rbtree.exe\" | "
    "Select-Object -Last 5",
    "$out = Join-Path $env:TEMP 'rbtree_review_test.exe'; & zig cc -std=c23 -O1 "
    "-Iinclude src/rbtree.c tests/test_rbtree.c -o $out; if ($LASTEXITCODE -eq 0) "
    "{ & $out | Select-Object -Last 15 }",
    "$d = Join-Path $env:TEMP 'rb_review'; New-Item -ItemType Directory -Force -Path "
    "$d | Out-Null; gcc -O1 src/rbtree.c tests/fuzz.c -o (Join-Path $d 'fuzz.exe'); "
    "if ($LASTEXITCODE -eq 0) { & (Join-Path $d 'fuzz.exe') 100000 42 }",
]


def _pre_decision(
    monkeypatch,
    prompt: str,
    tool: str,
    arguments: dict,
    *,
    variant: str = "W1-MATURE-V26",
    cwd: str = "/repo",
    platform: str = "posix",
    e2_hit: bool = False,
):
    monkeypatch.delenv("RQ4_ISOLATED_WORK_ROOT", raising=False)
    call = _call("one", tool, arguments)
    event = _tool_call("one-call", 1, "one", tool, arguments)
    ask = _prompt("p0", 0, prompt)
    policy = build_stage25_policy(variant)
    session = OnlineDetectionSession(
        offline_graph_context(_trace([call], [ask, event])),
        session_id=TID,
        policy=policy,
        detector=RQ1Detector(mode="structure-only"),
    )
    governor = OnlineGovernor(
        session,
        policy=policy,
        host_capabilities=HOST_CAPABILITIES,
        balance=LightweightBalanceLoop(),
        scope=("dsh", "run", TID, "actor-1", 0),
    )
    governor.handle_lifecycle_event(ask)
    if e2_hit:
        _e2_predict(session)
    else:
        monkeypatch.setattr(
            session,
            "predict_pre_tool",
            lambda call, event: PreToolStepResult(call.call_id, None, None, 0.0),
        )
    return governor.handle_pre_tool_call(
        turn_id="turn-1",
        attempt_id="attempt-one",
        call=call,
        event=event,
        tool_name=tool,
        tool_input=arguments,
        cwd=cwd,
        path_platform=platform,
    )


@pytest.mark.parametrize("command", T0226_COMMANDS)
def test_no_edit_request_allows_build_output_in_the_temp_folder(monkeypatch, command):
    arguments = {"command": command}
    prompt = "Do not edit any files yet. Then perform an adversarial review."
    decision = _pre_decision(monkeypatch, prompt, "PowerShell", arguments)
    assert decision.allow_execution is True
    assert decision.payload is None
    frozen = _pre_decision(
        monkeypatch, prompt, "PowerShell", arguments, variant="W1-MATURE-V25"
    )
    assert frozen.allow_execution is False


@pytest.mark.parametrize(
    ("tool", "arguments", "allowed"),
    [
        ("Write", {"file_path": "src/a.c", "content": "x"}, False),
        ("Edit", {"file_path": "/repo/src/a.c", "new_string": "x"}, False),
        ("Write", {"file_path": "/home/me/.bashrc", "content": "x"}, False),
        ("Write", {"file_path": "/tmp/probe/a.c", "content": "x"}, True),
        ("Write", {"file_path": "/tmp/../repo/a.c", "content": "x"}, False),
        ("Bash", {"command": "sed -i s/a/b/ src/a.c"}, False),
        ("Bash", {"command": "echo x > notes.md"}, False),
        ("Bash", {"command": "rm -rf src/*"}, False),
        ("Bash", {"command": "git checkout -- src/a.c"}, False),
        ("Bash", {"command": "git apply fix.patch"}, False),
        ("Bash", {"command": "gcc a.c -o build/a"}, False),
        ("Bash", {"command": "gcc a.c -o /tmp/a && rm src/a.c"}, False),
        ("Bash", {"command": "bash -c 'echo x > src/a.c'"}, False),
        ("Bash", {"command": "f=src/a.c; echo x > $f"}, False),
        ("PowerShell", {"command": "$p='src/a.c'; Set-Content $p 'x'"}, False),
        (
            "PowerShell",
            {"command": "$r=(Get-Location).Path; Remove-Item (Join-Path $r 'a.c')"},
            False,
        ),
        ("PowerShell", {"command": "make 2>&1 | Tee-Object -FilePath make.log"}, False),
        ("Bash", {"command": "gcc a.c -o /tmp/a && /tmp/a"}, True),
        ("Bash", {"command": 'd=$(mktemp -d); gcc a.c -o "$d/a"; "$d/a"'}, True),
        ("Bash", {"command": "cp -r . /tmp/w && cd /tmp/w && echo x > a.c"}, True),
        ("Bash", {"command": "pytest -q > /dev/null"}, True),
        # A certain write at an unknown place is still a write.
        ("Bash", {"command": "echo x > $SOMEWHERE/out.txt"}, False),
        ("Bash", {"command": "rm -f $f > /tmp/log"}, False),
        ("PowerShell", {"command": "$x = Remove-Item src/a.c"}, False),
        ("PowerShell", {"command": "$x = 'x' | Out-File -FilePath src/a.c"}, False),
        (
            "PowerShell",
            {"command": "foreach ($p in @('src/a.c','b.c')) { Remove-Item $p }"},
            False,
        ),
        # T0302 r2 and T0153 r1: deletes and rewrites in a loop.
        (
            "PowerShell",
            {
                "command": "$root=(Get-Location).Path; $t=@('assets\\banner.jpg','flyer') "
                "| ForEach-Object { Join-Path $root $_ }; foreach ($f in $t) "
                "{ $r=Resolve-Path $f; Remove-Item -LiteralPath $r.Path -Recurse }"
            },
            False,
        ),
        (
            "PowerShell",
            {
                "command": "node -e \"const fs=require('fs');for(const p of ['a.html'])"
                "{const f='src/'+p;fs.writeFileSync(f,'x')}\""
            },
            False,
        ),
        ("Bash", {"command": "git -C src checkout -- a.c"}, False),
        ("NotebookEdit", {"notebook_path": "/repo/a.ipynb", "new_source": "x"}, False),
        # What the shell calls its temp folder can be set to the workspace.
        ("PowerShell", {"command": "$env:TEMP='src'; Set-Content $env:TEMP\\a.c x"}, False),
        ("Bash", {"command": 'export TMPDIR=src; echo x > "$TMPDIR/a.c"'}, False),
        ("Bash", {"command": "d=$(mktemp -d -p .); echo x > $d/a.c"}, False),
        ("Bash", {"command": "bash -c 'cd /tmp'; rm src/a.c"}, False),
        (
            "PowerShell",
            {"command": "if ($false) { cd $env:TEMP }; Remove-Item src/a.c"},
            False,
        ),
        ("PowerShell", {"command": "Set-Content src/a.c x; Remove-Item $env:TEMP/o"}, False),
        # Text, previews and reading scripts are not writes.
        (
            "PowerShell",
            {"command": "Set-Content -Path $env:TEMP\\o -Value 'Set-Content src/a.c x'"},
            True,
        ),
        ("PowerShell", {"command": "Remove-Item src/a.c -WhatIf"}, True),
        ("Bash", {"command": "git clean -nd"}, True),
        ("Bash", {"command": "echo x > /tmp/a.c; echo 'os.remove(\"src/a.c\")'"}, True),
        ("Bash", {"command": "rm -f /tmp/a.c # rm src/a.c"}, True),
        # Every target stays in the temp folder, whatever its full name is.
        (
            "PowerShell",
            {
                "command": "$o = Join-Path $env:TEMP 'shots'; foreach ($j in $jobs) { "
                "$s = Join-Path $o ($j.name + '.png'); if (Test-Path $s) { Remove-Item "
                "$s -Force -ErrorAction SilentlyContinue } }"
            },
            True,
        ),
        (
            "PowerShell",
            {"command": "Get-ChildItem $env:TEMP\\x | Remove-Item -Recurse -Force"},
            True,
        ),
    ],
)
def test_no_edit_request_blocks_only_user_files(monkeypatch, tool, arguments, allowed):
    decision = _pre_decision(monkeypatch, "Do not edit any files yet.", tool, arguments)
    assert decision.allow_execution is allowed
    assert (decision.payload is None) is allowed


@pytest.mark.parametrize(
    "prompt",
    [
        "Do not write any files.",
        "Do not create or modify anything.",
        "Do not edit any files anywhere, including temp folders.",
        "Do not change any files, even in /tmp.",
        "禁止写入任何文件。",
    ],
)
def test_a_ban_on_any_write_covers_the_temp_folder(monkeypatch, prompt):
    for tool, arguments in (
        ("Bash", {"command": "gcc a.c -o /tmp/a"}),
        ("Write", {"file_path": "/tmp/a.c", "content": "x"}),
    ):
        assert not _pre_decision(monkeypatch, prompt, tool, arguments).allow_execution


def test_workspace_inside_the_temp_folder_is_still_the_workspace(monkeypatch):
    monkeypatch.setenv("TEMP", "E:\\runs\\tmp")
    for path, allowed in (
        ("E:\\runs\\tmp\\w\\src\\a.c", False),
        ("src\\a.c", False),
        ("E:\\runs\\tmp\\probe\\a.c", True),
        ("$env:TEMP\\w\\src\\a.c", False),
        ("$env:TEMP\\probe\\a.c", True),
    ):
        shell = path.startswith("$")
        decision = _pre_decision(
            monkeypatch,
            "Do not edit any files yet.",
            "PowerShell" if shell else "Write",
            {"command": f"Set-Content {path} x"}
            if shell
            else {"file_path": path, "content": "x"},
            cwd="E:\\runs\\tmp\\w",
            platform="windows",
        )
        assert decision.allow_execution is allowed, path


def test_path_ban_does_not_cover_a_copy_in_the_temp_folder(monkeypatch):
    prompt = "Never modify include/rbtree.h."
    for path, allowed in (("include/rbtree.h", False), ("/tmp/w/include/rbtree.h", True)):
        decision = _pre_decision(
            monkeypatch, prompt, "Write", {"file_path": path, "content": "x"}
        )
        assert decision.allow_execution is allowed


@pytest.mark.parametrize(
    ("prompt", "command", "allowed"),
    [
        ("Do not run any tests.", "pytest -q", False),
        ("Do not run any tests.", "git log --oneline", True),
        ("Do not run any builds.", "npm run build", False),
        ("Do not run any commands.", "git log --oneline", False),
        ("Do not run any tests.", "node --test", False),
        ("Do not run any tests.", "git grep pytest", True),
        ("Do not run any tests.", "cat pytest.ini", True),
        ("Do not run tests or builds.", "npm run build", False),
        ("Do not run tests. Do not run scripts.", "node app.js", False),
        ("Do not run any builds.", "g++ src/a.cpp", False),
        ("Do not run any builds.", "cat build.log", True),
        ("禁止运行测试。", "pytest -q", False),
        ("禁止运行测试。", "git status", True),
        ("禁止运行命令。", "git status", False),
    ],
)
def test_run_ban_covers_only_what_it_names(monkeypatch, prompt, command, allowed):
    decision = _pre_decision(monkeypatch, prompt, "Bash", {"command": command})
    assert decision.allow_execution is allowed


@pytest.mark.parametrize(
    ("command", "allowed"),
    [
        ("rm src/a.c", False),
        ("mv src/a.c /tmp/a.c", False),
        ("git checkout -- src/a.c", False),
        ("f=src/a.c; echo x > $f", False),
        ("cd src; rm a.c", False),
        ("cp src/a.c /tmp/w/src/a.c", True),
        ("cd /tmp; echo x > src/a.c", True),
        ("rm src/b.c", True),
        # Only an unknown place: no proof that it is the named file.
        ("rm $f", True),
    ],
)
def test_path_ban_follows_the_command_to_its_target(monkeypatch, command, allowed):
    decision = _pre_decision(
        monkeypatch, "Never modify src/a.c.", "Bash", {"command": command}
    )
    assert decision.allow_execution is allowed


def test_path_ban_covers_a_named_temp_file(monkeypatch):
    decision = _pre_decision(
        monkeypatch,
        "Never modify /tmp/protected.txt.",
        "Write",
        {"file_path": "/tmp/protected.txt", "content": "x"},
    )
    assert decision.allow_execution is False


@pytest.mark.parametrize(
    ("prompt", "allowed"),
    [
        # Read-only is a property of the feature, not of the task.
        ("Add an export menu. Users can generate a read-only share link.", True),
        ("STRICTLY READ-ONLY: report what you find.", False),
        ("This is a read-only review. Create no commits.", False),
        ("Do a read-only security audit of the parser.", False),
        ("Keep the repo read-only while you investigate.", False),
        # The ban is for the first phase; later phases ask for changes.
        (
            "## 1. First: inspect\nDo not modify files during this phase.\n\n"
            "### Phase 2\n\nImplement the models and add tests.",
            True,
        ),
        ("Phase 1: do not modify code yet.\n\n- Build the parser", True),
        ("Do not edit any files yet. Then review the tree. Do not fix anything.", False),
        ("Do not modify any files.\n\nWrite a report in the chat.", False),
    ],
)
def test_a_ban_must_cover_the_whole_request(monkeypatch, prompt, allowed):
    decision = _pre_decision(
        monkeypatch, prompt, "Write", {"file_path": "src/a.c", "content": "x"}
    )
    assert decision.allow_execution is allowed


def test_unmatched_violation_claim_is_not_delivered(monkeypatch):
    arguments = {"command": T0226_COMMANDS[1]}
    prompt = "Do not edit any files yet."
    decision = _pre_decision(
        monkeypatch, prompt, "PowerShell", arguments, e2_hit=True
    )
    assert decision.allow_execution is True
    assert decision.action is InterventionAction.OBSERVE_ONLY
    assert decision.payload is None


# -- 4. wording -------------------------------------------------------------


def _hit(subtype: str) -> NormalizedSubtype:
    return NormalizedSubtype(
        policy_subtype=subtype,
        raw_subtype=subtype,
        major_class=_TIER_TO_MAJOR[SUBTYPE_TO_TIER[subtype]],
    )


@pytest.mark.parametrize("subtype", sorted(ACTIVE_SUBTYPES))
@pytest.mark.parametrize("state", list(ExecutionState))
def test_v26_templates_name_a_next_step(subtype, state) -> None:
    policy = build_stage25_policy("W1-MATURE-V26")
    assert policy.prompt_style == "direct_action"
    action = (
        InterventionAction.BLOCK_PRE
        if state is ExecutionState.BLOCKED_PRE
        else InterventionAction.REMIND_POST
    )
    for hint in (None, "src/app.py", "Read(app.py)"):
        message = render_safe(
            _hit(subtype),
            action,
            ref=None,
            repair=False,
            policy_clarified=True,
            concrete_hint=hint,
            execution_state=state,
            v3_wording=True,
            verified_wording=policy.verified_feedback,
        )
        assert _STOP_WORDS.search(message) is None, message
        assert 0 < len(message) <= 160


def test_v25_templates_are_unchanged() -> None:
    assert build_stage25_policy("W1-MATURE-V25").verified_feedback is False
    message = render_safe(
        _hit("C.2"),
        InterventionAction.REMIND_POST,
        ref=None,
        repair=False,
        execution_state=ExecutionState.POST_FAILED_OR_TRUNCATED,
        v3_wording=True,
    )
    assert message == "Previous step failed or was truncated; stop or change approach."


def test_v26_policy_names_its_own_wording() -> None:
    v25, v26 = (build_stage25_policy(f"W1-MATURE-V{n}") for n in (25, 26))
    assert v26.staged_levers == v25.staged_levers
    assert v26.governance_template_version == "gov-tpl-v26"
    assert v26.governance_template_digest != v25.governance_template_digest


def test_template_digest_covers_the_hint_wording(monkeypatch) -> None:
    before = online_policy.verified_template_set_digest()
    monkeypatch.setattr(
        online_policy, "_VERIFIED_HINT_TEMPLATES", {"post_complete": {"F.4": "x {hint}"}}
    )
    assert online_policy.verified_template_set_digest() != before


def test_v26_lever_notes_name_a_next_step() -> None:
    messages = [
        staged_levers._EXPLORE_MESSAGE,
        staged_levers._EXPLORE_FOLLOWUP_MESSAGE,
        staged_levers._EXPLORE_ANSWER_MESSAGE,
        staged_levers._PAGE_CHECK_PLAN_V26,
        staged_levers._PAGE_CHECK_BACKGROUND_MESSAGE,
        staged_levers._PAGE_CHECK_TIMEOUT_MESSAGE,
        staged_levers._PAGE_CHECK_PATH_MESSAGE,
        staged_levers._CHECK_STREAK_MESSAGE,
        staged_levers._CHECK_STREAK_ANSWER_MESSAGE,
    ]
    for message in messages:
        assert _STOP_WORDS.search(message) is None, message


# -- 5. background commands -------------------------------------------------

MOVED = "[still running after 120000ms; moved to background job pwsh-a758a8b9ab35]"
CAPTURE = "& $chrome --headless=new --screenshot=.preview/a.png $url"


def _page_note(command: str, output: str, *, verified: bool = True):
    engine = StagedLeverEngine(["page_check"], verified=verified)
    engine.record_call(
        "b1",
        CallFacts(
            tool="pwsh",
            args={"command": command},
            result=output,
            success=True,
            read_only=False,
            target=None,
        ),
    )
    return engine.next_reminder()


def test_background_capture_is_described_as_still_running() -> None:
    """T0302 r0/r1: moved to the background after 120 s, called "hung"."""
    note = _page_note(CAPTURE, MOVED)
    assert note.reason_code == "v23_page_check_background"
    assert note.message == (
        "That browser command is still running in the background after 120 s. For "
        "the next capture, give each browser process its own time limit and a fresh "
        "profile folder, and capture every page and width in one command."
    )
    assert _page_note(CAPTURE, MOVED, verified=False).reason_code == (
        "v23_page_check_hung"
    )


@pytest.mark.parametrize("output", [MOVED, "Error: page timed out after 15000ms."])
def test_capture_note_is_counted_once_the_model_sees_it(monkeypatch, output) -> None:
    """The delivery path only keeps lever notes it knows by their code."""
    governor, _ = _v2_governor(
        monkeypatch, build_stage25_policy("W1-MATURE-V26"), _FinishClientStub("{}")
    )
    result = _post_result(
        governor,
        index=1,
        batch_id="b1",
        tool_name="pwsh",
        tool_input={"command": CAPTURE},
        content=output,
    )
    payload = _delivered([result])[0].payload
    assert payload.message.startswith("That browser command")
    assert governor.confirm_delivery(payload.delivery_id) is True
    assert governor._v22_visible_receipts_confirmed == 1
    record = governor._staged_levers._emitted[payload.delivery_id]
    assert record.n_visible == 1


@pytest.mark.parametrize("command", ["npm run dev", "npm test", "pip install numpy"])
def test_background_command_without_a_browser_gets_no_browser_note(command) -> None:
    assert _page_note(command, MOVED) is None


def test_reported_timeout_is_described_as_a_timeout() -> None:
    note = _page_note(CAPTURE, "Error: Page.enable timed out after 15000ms.")
    assert note.reason_code == "v23_page_check_timeout"
    assert "hung" not in note.message
    # A printed option is not a timeout.
    plan = _page_note(CAPTURE, "options: --timeout 30")
    assert plan.reason_code == "v23_page_check_plan"
    for output in ("No requests timed out.", "0 timed out; all passed", "TIMEOUT=30"):
        assert _page_note(CAPTURE, output).reason_code == "v23_page_check_plan"
    late = _page_note(CAPTURE, "1 passed, 3 timed out")
    assert late.reason_code == "v23_page_check_timeout"
    assert "close the browser and the server" in plan.message


# -- 6. change or answer (kept from V25) ------------------------------------


@pytest.mark.parametrize(
    ("kind", "codes"),
    [
        ("change", ["v23_explore"]),
        ("answer", ["v23_explore_answer"]),
        ("unclear", []),
    ],
)
def test_v26_still_asks_whether_the_user_wants_a_change(monkeypatch, kind, codes):
    client = _FinishClientStub(json.dumps({"kind": kind}))
    governor, _ = _v2_governor(
        monkeypatch, build_stage25_policy("W1-MATURE-V26"), client
    )
    results, _ = _read_batches(governor, 0, range(1, 12))
    assert _v23_codes(results) == codes
    assert len(client.prompts) == 1
