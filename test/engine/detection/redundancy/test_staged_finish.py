"""Finish lever: when the delivery check is asked and what its note says."""

from __future__ import annotations

import json

import pytest

from src.engine.detection.redundancy.staged_finish import (
    FinishTracker,
    Workspace,
    classify_check,
    delivered,
    is_product_file,
    named_outputs,
    parse_items,
)
from src.engine.detection.redundancy.staged_levers import (
    CallFacts,
    StagedLeverEngine,
)

MET = [("login page", "met", "src/login.py"), ("tests", "unclear", "")]


class _Disk:
    """Stands in for the workspace: path -> (created, modified, text)."""

    def __init__(self) -> None:
        self.files: dict[str, tuple[float, float, str]] = {}

    def read(self, path: str) -> str:
        return self.files.get(path, (0, 0, ""))[2]

    def exists(self, path: str) -> bool:
        return path in self.files

    def changes(self, named, since) -> list[tuple[str, float, float]]:
        return [
            (path, created, modified)
            for path, (created, modified, _) in self.files.items()
            if is_product_file(path, named, existed=created < since)
        ]


class _Session:
    def __init__(self, request: str = "Add a login page.") -> None:
        self.now = 100.0
        self.disk = _Disk()
        self.tracker = FinishTracker(clock=lambda: self.now)
        self.tracker.set_request(request)
        self.tracker.set_root("/repo")
        self.tracker.workspace = self.disk
        self.batch = -1

    def step(self, *calls) -> str | None:
        self.batch += 1
        self.now += 10
        for tool, args, output, success in calls:
            self.tracker.observe(self.batch, tool, args, output, success)
        return self.tracker.blocked_by()


def _write(path: str = "src/login.py"):
    return ("write", {"file_path": path, "content": "x"}, "Created file", True)


def _run(command: str, output: str = "ok", success: bool = True):
    return ("pwsh", {"command": command, "description": command}, output, success)


READ = ("read", {"file_path": "README.md"}, "text", True)


def test_one_passing_check_after_the_edit_is_enough_to_ask() -> None:
    session = _Session()
    session.step(_run("ruff check src"))
    assert session.step(_write()) == "no_check_after_edit"
    assert session.step(_run("ruff check src")) is None


def test_later_edit_needs_new_checks() -> None:
    session = _Session()
    session.step(_write())
    session.step(_run("pytest -q"), _run("ruff check src"))
    assert session.step(READ) is None
    assert session.step(_write()) == "no_check_after_edit"


@pytest.mark.parametrize(
    ("output", "success"),
    [
        ("1 failed, 2 passed", True),
        ("Traceback (most recent call last)", True),
        ("done [exit code: 1]", True),
        ("boom", False),
    ],
)
def test_open_failure_blocks_until_a_check_passes(output, success) -> None:
    session = _Session()
    session.step(_write())
    session.step(_run("pytest -q"), _run("ruff check src"))
    assert session.step(_run("pytest tests/b.py", output, success)) == "recent_error"
    assert session.step(READ) == "failed_check_open"
    session.step(_run("pytest tests/b.py"))
    assert session.step(READ) is None


def test_pass_of_another_kind_does_not_clear_a_failure() -> None:
    session = _Session()
    session.step(_write())
    session.step(_run("pytest -q", "1 failed"))
    session.step(_run("ruff check src"), _run("npx tsc --noEmit"))
    assert session.step(READ) == "failed_check_open"
    session.step(_run("pytest -q", "3 passed"))
    assert session.step(READ) is None


@pytest.mark.parametrize(
    ("command", "kind"),
    [
        ("rg pytest docs", None),
        ("Get-Command tsc; Test-Path node_modules/.bin/eslint", None),
        ("git status; pytest -q", "behavior"),
        ("npm test | Select-Object -Last 5", "behavior"),
        ("curl http://localhost:3000", "static"),
    ],
)
def test_only_commands_that_run_a_check_count(command, kind) -> None:
    assert classify_check("pwsh", {"command": command}, "", True)[0] == kind


def test_files_made_only_by_commands_are_a_delivery() -> None:
    session = _Session("Convert it.\n- out/data.json")
    session.step(READ)
    session.disk.files["out/data.json"] = (session.now + 10, session.now + 10, "{}")
    session.step(_run("node convert.js"))
    session.step(_run("pytest -q"), _run("ruff check src"))
    assert session.step(READ) is None
    assert "- produced by commands: out/data.json" in session.tracker.prompt()


def test_named_output_removed_later_no_longer_counts() -> None:
    session = _Session("Write it.\n- report.md")
    session.disk.files["docs/report.md"] = (50.0, 50.0, "# R")
    session.step(_write("docs/report.md"))
    session.step(_run("pytest -q"), _run("ruff check src"))
    assert session.step(READ) is None
    del session.disk.files["docs/report.md"]
    assert session.step(READ) == "named_output_missing"


def test_request_facts_block_until_they_hold() -> None:
    session = _Session(
        "Build it.\n- docs/guide.md\nAll of `npm run lint` must pass."
    )
    session.step(_write())
    session.step(_run("pytest -q"), _run("ruff check src"))
    assert session.step(READ) == "named_command_not_passed"
    session.step(_run("npm run lint"))
    assert session.step(READ) == "named_output_missing"
    session.disk.files["docs/guide.md"] = (50.0, 50.0, "# Guide")
    assert session.step(READ) is None


def test_file_changed_by_a_command_counts_as_an_edit() -> None:
    session = _Session()
    session.step(_write())
    session.step(_run("pytest -q"), _run("ruff check src"))
    session.disk.files["data/out.csv"] = (session.now + 10, session.now + 10, "a")
    assert session.step(_run("Copy-Item a data/out.csv")) == "no_check_after_edit"


def test_new_module_nobody_imports_blocks() -> None:
    session = _Session()
    session.step(_write("src/App.tsx"), _write("src/Panel.tsx"))
    session.disk.files["src/Panel.tsx"] = (50.0, 50.0, "export function Panel() {}")
    session.disk.files["src/App.tsx"] = (50.0, 50.0, "const a = 1")
    session.step(_run("npm test"), _run("npm run lint"))
    assert session.step(READ) == "new_module_not_used"
    session.disk.files["src/App.tsx"] = (50.0, 50.0, "import {Panel} from './Panel'")
    assert session.step(READ) is None


def test_scratch_files_are_not_product_edits() -> None:
    session = _Session()
    session.step(_write("tmp/shot.mjs"), _write("_probe.py"))
    session.step(_run("pytest -q"), _run("ruff check src"))
    assert session.step(READ) == "no_product_edit"


@pytest.mark.parametrize(
    "path",
    [
        "src/login.py",
        "src/logic.ts",
        "templates/index.html",
        "src/cache/store.py",
        "src/build/plan.py",
        "src/components/preview-card.ts",
        "pages/_app.js",
        "pkg/__init__.py",
        "temperature.py",
        ".env.example",
    ],
)
def test_ordinary_names_are_product_files(path) -> None:
    assert is_product_file(path)


@pytest.mark.parametrize(
    "path",
    ["tmp/a.py", "frontend/tmp-shot.mjs", "_probe.py", ".preview/capture.mjs",
     "check.mjs", "shots/run.js", "dist/app.js", "out/server.log"],
)
def test_helper_names_are_scratch_only_when_new(path) -> None:
    assert not is_product_file(path)
    # Asked for in the request, so it is part of the delivery.
    assert is_product_file(path, {path})
    generated = path.startswith("dist/") or path.endswith(".log")
    assert is_product_file(path, existed=True) is not generated


def test_editing_an_existing_helper_name_is_a_product_edit() -> None:
    session = _Session()
    edit = ("edit", {"file_path": "tools/check.py", "new_string": "x"}, "Updated", True)
    session.step(edit)
    assert list(session.tracker.files) == ["tools/check.py"]
    # A helper made in this session stays a helper when it is edited later.
    session.step(_write("probe.py"))
    session.step(("edit", {"file_path": "probe.py", "new_string": "x"}, "Updated", True))
    assert list(session.tracker.files) == ["tools/check.py"]


def test_file_replaced_by_delete_and_add_is_not_new() -> None:
    session = _Session()
    patch = (
        "*** Begin Patch\n*** Delete File: src/App.jsx\n"
        "*** Add File: src/App.jsx\n+export default 1\n*** End Patch"
    )
    session.step(("apply_patch", {"input": patch}, "ok", True))
    assert list(session.tracker.files) == ["src/App.jsx"]
    assert session.tracker.created == set()


def test_one_question_per_version_and_two_in_total() -> None:
    session = _Session()
    tracker = session.tracker
    for expected in ("already_asked", "semantic_budget"):
        session.step(_write())
        session.step(_run("pytest -q"), _run("ruff check src"))
        assert session.step(READ) is None
        tracker.record_answer(False)
        assert session.step(READ) == expected
    tracker.reopen()
    assert session.step(READ) == "semantic_budget"


def test_absolute_paths_outside_the_workspace_are_ignored() -> None:
    session = _Session()
    session.step(_write("/elsewhere/a.py"), _write("/repo/src/a.py"))
    assert list(session.tracker.files) == ["src/a.py"]


def test_apply_patch_adds_updates_and_deletes() -> None:
    session = _Session()
    patch = (
        "*** Begin Patch\n*** Add File: src/a.py\n+x\n"
        "*** Update File: /repo/src/b.py\n@@\n-a\n+b\n*** End Patch"
    )
    session.step(("apply_patch", {"input": patch}, "A src/a.py", True))
    assert set(session.tracker.files) == {"src/a.py", "src/b.py"}
    assert session.tracker.created == {"src/a.py"}
    gone = "*** Begin Patch\n*** Delete File: src/a.py\n*** End Patch"
    session.step(("apply_patch", {"input": gone}, "D src/a.py", True))
    assert set(session.tracker.files) == {"src/b.py"}


def test_background_and_capture_commands_are_not_checks() -> None:
    assert classify_check(
        "pwsh", {"command": "pytest -q"}, "moved to background job 1", True
    ) == (None, False)
    assert classify_check(
        "pwsh", {"command": "chrome --headless --screenshot=a.png x"}, "", True
    ) == (None, False)
    assert classify_check("read_image", {"file_path": "a.png"}, "", True) == (
        "view",
        True,
    )


def test_named_outputs_come_from_lists_and_output_verbs() -> None:
    request = "See src/old.py for context.\n- report.md\nSave the table to out/t.csv."
    assert named_outputs(request) == {"report.md", "out/t.csv"}


def test_workspace_reads_only_below_its_root(tmp_path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "b.js").write_text("y", encoding="utf-8")
    space = Workspace(tmp_path)
    assert space.read("src/a.py").strip() == "x = 1"
    assert space.read("missing.py") == ""
    assert space.exists("src/") and not space.exists("docs/")
    assert [row[0] for row in space.changes((), 0.0)] == ["src/a.py"]


def test_answer_parsing_and_the_delivery_rule() -> None:
    def parsed(*rows):
        return parse_items(
            "noise " + json.dumps({"items": [dict(zip(("need", "status", "evidence"), r)) for r in rows]})
        )["items"]

    assert delivered(parsed(*MET))
    assert not delivered(parsed(("a", "met", "x"), ("b", "missing", "")))
    assert not delivered(parsed(("a", "met", "x"), ("b", "unclear", ""), ("c", "unclear", "")))
    assert not delivered(parsed(("a", "met", "")))
    assert not delivered(parsed(("a", "unclear", "")))
    for raw in ("oops", '{"items": []}', '{"items": [{"need": "a", "status": "yes"}]}'):
        with pytest.raises(ValueError):
            parse_items(raw)


def test_prompt_and_note_carry_the_evidence() -> None:
    session = _Session("Add a login page.")
    session.disk.files["src/login.py"] = (50.0, 50.0, "def login():\n    pass\n")
    session.step(_write())
    session.step(_run("pytest -q"), _run("ruff check src"))
    session.step(READ)
    prompt = session.tracker.prompt()
    assert "Add a login page." in prompt
    assert "- src/login.py | new | 3 lines | last edit step 1 | login" in prompt
    assert "- step 2 | behavior | pass | pytest -q" in prompt
    note = session.tracker.message(MET)
    assert note == (
        "Everything requested is in place: login page. No recorded check shows: "
        "tests. Passed since the last edit: pytest -q; ruff check src. The work "
        "is ready for the final answer."
    )
    for banned in ("stop", "do not", "don't", "no need", "?"):
        assert banned not in note.lower()


def test_engine_keeps_one_place_for_finish_and_is_silent_after_it() -> None:
    engine = StagedLeverEngine(("explore", "check_streak", "finish"))
    assert engine.finish is not None
    engine.set_request("Add a login page.")
    assert engine.finish.request == "Add a login page."
    engine.finish.set_root("/repo")
    engine.finish.workspace = _Disk()

    def record(batch: int, tool: str, args: dict, read_only: bool, written=()):
        engine.record_call(
            f"b{batch}",
            CallFacts(tool, args, "ok", True, read_only, None, tuple(written)),
        )

    record(1, "write", {"file_path": "src/login.py"}, False, ["src/login.py"])
    assert not engine.finish_due()
    record(2, "pwsh", {"command": "pytest -q"}, False)
    assert engine.finish_due()
    engine.finish.record_answer(True)
    reminder = engine.finish_reminder(MET)
    assert (reminder.lever, reminder.reason_code) == ("finish", "v23_finish")
    engine.mark_emitted(reminder, "d1")
    assert not engine.finish_due()
    # Withdrawn before the model saw it: the check may be asked again.
    engine.drop("d1")
    assert engine.finish_due()
    engine.finish.record_answer(True)
    engine.mark_emitted(engine.finish_reminder(MET), "d2")
    engine.mark_visible("d2")
    for batch in range(4, 30):
        record(batch, "write", {"file_path": f"src/{batch}.py"}, False, [f"src/{batch}.py"])
        assert engine.next_reminder() is None
        assert not engine.finish_due()


def test_explore_note_is_dropped_when_a_script_already_wrote_the_change() -> None:
    for written, expected in ((None, "explore"), ("out/data.json", None)):
        engine = StagedLeverEngine(("explore", "finish"))
        assert engine.finish is not None
        engine.finish.set_root("/repo")
        disk = engine.finish.workspace = _Disk()
        if written:
            later = engine.finish._started_at + 5
            disk.files[written] = (later, later, "{}")
        for batch in range(1, 8):
            for part in range(2):
                engine.record_call(
                    f"b{batch}",
                    CallFacts("read", {}, "", True, True, f"{batch}{part}"),
                )
        reminder = engine.next_reminder()
        assert (reminder.lever if reminder else None) == expected
