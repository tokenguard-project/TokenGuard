"""W1-MATURE-V27: finish evidence is bound to proof, order and file version."""

from __future__ import annotations

from src.engine.detection.redundancy import staged_levers
from src.engine.detection.redundancy.check_evidence import check_results
from src.engine.detection.redundancy.online_runtime import build_stage25_policy
from src.engine.detection.redundancy.verified_finish import VerifiedFinishTracker

V27 = "W1-MATURE-V27"


def _statuses(command: str, output: str, success: bool = False) -> list[str]:
    return [
        result.status
        for result in check_results(
            "pwsh", {"command": command}, output, success, separate=True
        )
    ]


# -- 1. a failed call proves nothing by a success summary alone --------------


def test_a_success_summary_in_a_failed_call_is_not_a_pass() -> None:
    output = (
        "> web@1.0.0 test\n> vitest run\n4 passed\n"
        "ERROR: Coverage threshold not met\n[exit code: 1]\n"
    )
    assert _statuses("pnpm test && pnpm run build", output) == ["fail", "unproven"]


def test_an_unassigned_failure_after_the_boundary_keeps_the_test_failed() -> None:
    output = (
        " RUN  v2.0.0\n2 passed\n"
        "> app@2.0.0 build\n> vite build\nBuild succeeded\n1 failed\n"
        "[exit code: 1]\n"
    )
    assert _statuses("npx vitest run && npm run build", output) == ["fail", "fail"]


def test_a_failed_check_stays_open_until_that_check_passes_again() -> None:
    output = (
        "> web@1.0.0 test\n> vitest run\n4 passed\n"
        "ERROR: Coverage threshold not met\n[exit code: 1]\n"
    )
    tracker = VerifiedFinishTracker(separate=True)
    tracker.observe(0, "write", {"file_path": "src/app.py"}, "ok", True)
    tracker.observe(1, "pwsh", {"command": "pnpm test && pnpm run build"}, output, False)
    assert "pnpm test" in tracker._failing
    tracker.observe(2, "pwsh", {"command": "pnpm run build"}, "Build succeeded", True)
    assert "pnpm test" in tracker._failing
    tracker.observe(3, "pwsh", {"command": "pnpm test"}, "4 passed", True)
    assert not tracker._failing


# -- 2. a check short-circuited by ``&&`` is unproven -------------------------


def test_a_check_short_circuited_by_and_is_unproven() -> None:
    output = "1 failed\n[exit code: 1]\n"
    assert _statuses("pnpm test && npx vitest run", output) == ["fail", "unproven"]


def test_a_rerun_in_the_same_step_clears_the_failure() -> None:
    tracker = VerifiedFinishTracker(separate=True)
    tracker.observe(0, "write", {"file_path": "src/app.py"}, "ok", True, 0)
    tracker.observe(1, "pwsh", {"command": "pytest -q"}, "1 failed", False, 1)
    assert "pytest -q" in tracker._failing
    tracker.observe(1, "write", {"file_path": "src/app.py"}, "ok", True, 2)
    tracker.observe(1, "pwsh", {"command": "pytest -q"}, "3 passed", True, 3)
    assert not tracker._failing


# -- 3. finish evidence is bound to the file version -------------------------


def test_a_same_step_rewrite_on_disk_removes_the_earlier_pass() -> None:
    tracker = VerifiedFinishTracker(separate=True)
    tracker.set_root("C:/work")
    tracker.observe(0, "write", {"file_path": "src/ui.py"}, "ok", True)
    tracker.observe(0, "pwsh", {"command": "pytest -q"}, "2 passed", True)
    tracker.observe(0, "pwsh", {"command": "npm run build"}, "Build succeeded", True)
    tracker.workspace.changes = lambda *args: [
        ("src/ui.py", tracker._started_at - 30, tracker.batch_ends[0])
    ]
    tracker.blocked_by()
    passed = [check[3] for check in tracker._after_edit()[0]]
    assert "pytest -q" not in passed


def test_a_check_that_started_before_the_edit_is_not_after_it() -> None:
    tracker = VerifiedFinishTracker(separate=True)
    tracker.observe(2, "write", {"file_path": "src/view.py"}, "ok", True, 1)
    tracker.observe(3, "pwsh", {"command": "pytest -q"}, "1 passed", True, 0)
    assert not tracker._after_edit()[0]


def test_a_disk_rewrite_reopens_a_settled_finish() -> None:
    tracker = VerifiedFinishTracker(separate=True)
    tracker.set_root("C:/work")
    tracker.observe(0, "write", {"file_path": "src/app.py"}, "ok", True)
    tracker.observe(1, "pwsh", {"command": "pytest -q"}, "1 passed", True)
    assert tracker.blocked_by() is None
    tracker.record_answer(True)
    assert tracker.blocked_by() == "settled"
    tracker.workspace.changes = lambda *args: [
        ("src/app.py", tracker._started_at - 30, tracker.batch_ends[1] + 60)
    ]
    tracker.blocked_by()
    assert tracker.last_edit > 0 and not tracker.settled


def test_an_unknown_step_size_holds_the_finish_note() -> None:
    tracker = VerifiedFinishTracker(separate=True)
    tracker.observe(0, "write", {"file_path": "src/app.py"}, "ok", True, 0)
    tracker.observe(1, "pwsh", {"command": "pytest -q"}, "1 passed", True, 1)
    assert tracker.blocked_by() is None
    tracker.whole_step = False
    assert tracker.blocked_by() == "step_not_whole"


# -- 4. what restarts the finish question and what is new evidence -----------


def test_the_finish_question_backoff_restarts_after_an_edit() -> None:
    tracker = VerifiedFinishTracker(separate=True)
    tracker.observe(0, "write", {"file_path": "src/app.py"}, "ok", True)
    for step in range(1, 6):
        tracker.observe(step, "pwsh", {"command": "pytest -q"}, "1 passed", True)
    assert tracker.blocked_by() is None
    tracker.record_answer(False)
    tracker.record_answer(False)
    tracker.observe(6, "write", {"file_path": "src/app.py"}, "ok", True)
    tracker.observe(7, "pwsh", {"command": "pytest -q"}, "1 passed", True)
    assert tracker.blocked_by() is None


def test_an_image_or_an_unstated_script_is_not_new_evidence() -> None:
    tracker = VerifiedFinishTracker(separate=True)
    tracker.observe(0, "write", {"file_path": "src/app.py"}, "ok", True)
    tracker.observe(1, "pwsh", {"command": "pytest -q"}, "1 passed", True)
    assert tracker.blocked_by() is None
    tracker.record_answer(False)
    tracker.observe(3, "read_image", {"file_path": "shot.png"}, "ok", True)
    assert tracker.blocked_by() == "already_asked"
    tracker.observe(4, "pwsh", {"command": "python scripts/make.py"}, "done", True)
    assert tracker.blocked_by() == "already_asked"


# -- 5. delivery state is bound to its id and version ------------------------


def test_withdrawing_an_old_note_leaves_a_newer_confirmed_one_alone() -> None:
    tracker = VerifiedFinishTracker(separate=True)
    tracker.observe(0, "write", {"file_path": "src/app.py"}, "ok", True)
    tracker.observe(1, "pwsh", {"command": "pytest -q"}, "1 passed", True)
    assert tracker.blocked_by() is None
    tracker.record_answer(True)
    tracker.note_delivered("old")
    tracker.observe(2, "write", {"file_path": "src/app.py"}, "ok", True)
    tracker.observe(3, "pwsh", {"command": "npm run build"}, "Build succeeded", True)
    assert tracker.blocked_by() is None
    tracker.record_answer(True)
    tracker.note_delivered("new")
    tracker.note_visible("new")
    confirmed = tracker._asked_for_edit
    tracker.reopen("old")
    assert tracker.settled and tracker._asked_for_edit == confirmed
    tracker.reopen("new")
    assert tracker.settled and tracker._asked_for_edit == confirmed


def test_a_queued_note_is_stale_after_a_new_edit() -> None:
    tracker = VerifiedFinishTracker(separate=True)
    tracker.observe(0, "write", {"file_path": "src/app.py"}, "ok", True)
    tracker.observe(1, "pwsh", {"command": "pytest -q"}, "1 passed", True)
    tracker.record_answer(True)
    tracker.note_delivered("queued")
    assert tracker.note_still_valid("queued")
    tracker.observe(2, "write", {"file_path": "src/app.py"}, "ok", True)
    assert not tracker.note_still_valid("queued")


def test_withdrawing_the_current_unseen_note_reopens_it() -> None:
    tracker = VerifiedFinishTracker(separate=True)
    tracker.observe(0, "write", {"file_path": "src/app.py"}, "ok", True)
    tracker.observe(1, "pwsh", {"command": "pytest -q"}, "1 passed", True)
    tracker.record_answer(True)
    tracker.note_delivered("current")
    tracker.reopen("current")
    assert not tracker.settled and tracker._asked_for_edit is None


# -- 6. the note never asks for something the user forbade -------------------


def test_the_finish_note_drops_items_the_user_forbade() -> None:
    tracker = VerifiedFinishTracker(separate=True)
    tracker.runs_banned = True
    items = [
        ("Run pytest -q", "met", "src/a.py"),
        ("Add the page", "met", "src/page.py"),
    ]
    note = tracker.verified_message(items, [0, 0])
    assert "pytest" not in note and "Add the page" in note
    tracker.item_forbidden = lambda need: "screenshot" in need.lower()
    items = [
        ("Capture a screenshot", "met", "src/a.py"),
        ("Add the page", "met", "src/page.py"),
    ]
    note = tracker.verified_message(items, [0, 0])
    assert "screenshot" not in note.lower() and "Add the page" in note


# -- 7. the fixed labels are covered by the V27 template digest --------------


def test_finish_note_labels_are_part_of_the_v27_digest_only(monkeypatch) -> None:
    assert "Images opened" in staged_levers.focused_texts().values()
    before = {
        variant: build_stage25_policy(variant).governance_template_digest
        for variant in ("W1-MATURE-V26", V27)
    }
    monkeypatch.setitem(staged_levers.FINISH_LABELS, "opened", "Pictures opened")
    assert build_stage25_policy(V27).governance_template_digest != before[V27]
    assert (
        build_stage25_policy("W1-MATURE-V26").governance_template_digest
        == before["W1-MATURE-V26"]
    )
