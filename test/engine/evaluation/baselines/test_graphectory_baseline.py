from __future__ import annotations

import pytest

from src.engine.evaluation.baselines.graphectory_core import (
    GraphectoryController,
    GraphectoryStage,
    classify_step_stage,
)
from src.engine.evaluation.baselines.step_event import StepEvent

CWD = "C:/work/project"


def _event(
    tool_name: str,
    tool_input: dict[str, object] | None = None,
    *,
    message_id: str = "msg-1",
    call_id: str | None = "call-1",
    cwd: str | None = CWD,
    status: str = "ok",
) -> StepEvent:
    return StepEvent(
        session_id="session-1",
        message_id=message_id,
        call_id=call_id,
        tool_name=tool_name,
        tool_input=tool_input or {},
        status=status,
        cwd=cwd,
    )


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("sed -n '1,20p' foo.py", GraphectoryStage.EXPLORE),
        ("sed -i 's/a/b/g' foo.py", GraphectoryStage.EDIT),
        ("pytest -q 2>&1", GraphectoryStage.TEST),
        ("echo x > foo.py", GraphectoryStage.EDIT),
        ("cat foo.py | head -20", GraphectoryStage.EXPLORE),
        ("go test ./...", GraphectoryStage.TEST),
    ],
)
def test_shell_stage_classification(
    command: str, expected: GraphectoryStage
) -> None:
    event = _event("Bash", {"command": command})

    assert classify_step_stage(event) is expected


def test_shell_read_and_fd_redirect_are_not_edits() -> None:
    read_event = _event("Bash", {"command": "sed -n '1,20p' foo.py"})
    redirected_test = _event("Bash", {"command": "pytest -q 2>&1"})
    in_place_edit = _event("Bash", {"command": "sed -i 's/a/b/' foo.py"})

    assert classify_step_stage(read_event) is GraphectoryStage.EXPLORE
    assert classify_step_stage(redirected_test) is GraphectoryStage.TEST
    assert classify_step_stage(in_place_edit) is GraphectoryStage.EDIT


def test_oscillation_blocks_and_prunes_as_separate_flags() -> None:
    controller = GraphectoryController()
    edit = {"file_path": "foo.py"}
    test = {"command": "pytest -q"}

    first = controller.on_step(_event("Edit", edit, call_id="c1"))
    second = controller.on_step(_event("Bash", test, call_id="c2"))
    third = controller.on_step(_event("Edit", edit, call_id="c3"))

    assert first.pattern == "none"
    assert second.pattern == "none"
    assert third.pattern == "oscillation"
    assert third.action == "block_and_prune_step"
    assert third.block_current_step is True
    assert third.prune_from_context is True
    assert third.stage is GraphectoryStage.EDIT


def test_oscillation_does_not_fire_when_targets_keep_changing() -> None:
    controller = GraphectoryController()

    controller.on_step(_event("Edit", {"file_path": "a.py"}, call_id="c1"))
    controller.on_step(
        _event("Bash", {"command": "pytest -q"}, call_id="c2")
    )
    decision = controller.on_step(
        _event("Edit", {"file_path": "b.py"}, call_id="c3")
    )

    assert decision.pattern == "none"


def test_oscillation_fires_on_repeated_same_target_operation() -> None:
    controller = GraphectoryController()
    edit = {"file_path": "foo.py"}

    controller.on_step(_event("Edit", edit, call_id="c1"))
    controller.on_step(_event("Edit", edit, call_id="c2"))
    decision = controller.on_step(_event("Edit", edit, call_id="c3"))

    assert decision.pattern == "oscillation"
    assert decision.block_current_step is True
    assert decision.prune_from_context is True


def test_repeated_explore_reads_are_stagnation_not_oscillation() -> None:
    controller = GraphectoryController()
    read = {"file_path": "foo.py"}

    for index in range(3):
        decision = controller.on_step(
            _event("Read", read, call_id=f"c{index}")
        )
        assert decision.pattern == "none"

    decision = controller.on_step(_event("Read", read, call_id="c3"))

    assert decision.pattern == "stagnation"
    assert decision.action == "keep_and_guide"


def test_stagnation_keeps_step_and_guides_without_blocking() -> None:
    controller = GraphectoryController()

    for index in range(3):
        decision = controller.on_step(
            _event(
                "Read",
                {"file_path": f"module_{index}.py"},
                call_id=f"c{index}",
            )
        )
        assert decision.pattern == "none"

    decision = controller.on_step(
        _event("Read", {"file_path": "module_3.py"}, call_id="c3")
    )

    assert decision.pattern == "stagnation"
    assert decision.action == "keep_and_guide"
    assert decision.block_current_step is False
    assert decision.prune_from_context is False
    assert decision.guidance_message
    assert decision.stage is GraphectoryStage.EXPLORE


def test_plan_violation_is_disabled_by_default() -> None:
    controller = GraphectoryController()

    assert controller.plan_violation_enabled is False

    decision = controller.on_step(
        _event("Write", {"file_path": "orphan.py"}, call_id="c1")
    )

    assert decision.pattern == "none"
    assert decision.action == "allow"


def test_parallel_tool_calls_share_one_logical_message_id() -> None:
    first = _event("Read", {"file_path": "a.py"}, message_id="reply-1", call_id="c1")
    second = _event("Read", {"file_path": "b.py"}, message_id="reply-1", call_id="c2")

    assert first.message_id == second.message_id
    assert first.call_id != second.call_id


# --- AC09: rejected steps must not advance history -------------------------


def test_rejected_step_does_not_advance_history_so_next_read_is_allowed() -> None:
    controller = GraphectoryController()

    assert (
        controller.on_step(_event("Edit", {"file_path": "a.py"}, call_id="c1")).pattern
        == "none"
    )
    assert (
        controller.on_step(_event("Read", {"file_path": "b.py"}, call_id="c2")).pattern
        == "none"
    )

    third = controller.on_step(
        _event("Edit", {"file_path": "a.py"}, call_id="c3")
    )
    assert third.pattern == "oscillation"
    assert third.action == "block_and_prune_step"
    assert third.guidance_message

    # The blocked step was never executed, so the next read sees the same tail
    # as if the rejected edit had been deleted.
    fourth = controller.on_step(
        _event("Read", {"file_path": "b.py"}, call_id="c4")
    )
    assert fourth.pattern == "none"
    assert fourth.block_current_step is False


def test_preview_commit_does_not_record_blocked_step() -> None:
    controller = GraphectoryController()

    first, first_record = controller.preview(
        _event("Edit", {"file_path": "a.py"}, call_id="c1")
    )
    assert first.pattern == "none"
    controller.commit("msg-1:c1", first_record)

    second, second_record = controller.preview(
        _event("Read", {"file_path": "b.py"}, call_id="c2")
    )
    assert second.pattern == "none"
    controller.commit("msg-1:c2", second_record)

    third, _ = controller.preview(
        _event("Edit", {"file_path": "a.py"}, call_id="c3")
    )
    assert third.pattern == "oscillation"
    assert third.action == "block_and_prune_step"
    assert third.guidance_message
    # A blocked step is not executed, so it is never committed.

    fourth, _ = controller.preview(
        _event("Read", {"file_path": "b.py"}, call_id="c4")
    )
    assert fourth.pattern == "none"
    assert fourth.block_current_step is False


def test_redelivery_of_same_call_id_is_not_double_counted() -> None:
    controller = GraphectoryController()
    edit = _event("Edit", {"file_path": "a.py"}, call_id="c1")

    controller.on_step(edit)
    controller.on_step(edit)  # identical redelivery, same call id

    decision = controller.on_step(
        _event("Edit", {"file_path": "a.py"}, call_id="c2")
    )

    # Two real commits only, so the third distinct edit does not oscillate.
    assert decision.pattern == "none"


def test_local_sequence_ids_are_assigned_when_call_id_is_missing() -> None:
    controller = GraphectoryController()
    edit = _event("Edit", {"file_path": "a.py"}, call_id=None)

    assert controller.on_step(edit).pattern == "none"
    assert controller.on_step(edit).pattern == "none"
    assert controller.on_step(edit).pattern == "oscillation"


def test_conflicting_call_id_raises() -> None:
    controller = GraphectoryController()

    _, first_record = controller.preview(
        _event("Edit", {"file_path": "a.py"}, call_id="c1")
    )
    controller.commit("msg-1:c1", first_record)

    _, other_record = controller.preview(
        _event("Edit", {"file_path": "b.py"}, call_id="c2")
    )

    with pytest.raises(ValueError):
        controller.commit("msg-1:c1", other_record)


def test_unknown_signature_is_not_committed() -> None:
    controller = GraphectoryController()

    decision, record = controller.preview(
        _event("apply_patch", {"patch": ""}, call_id="c1")
    )
    assert decision.pattern == "none"
    assert record.signature is None

    controller.commit("msg-1:c1", record)

    assert controller._history == []


def test_error_is_committed_but_denied_is_not() -> None:
    controller = GraphectoryController()
    edit = {"file_path": "a.py"}

    controller.on_step(_event("Edit", edit, call_id="ok-1", status="ok"))
    controller.on_step(_event("Edit", edit, call_id="denied-1", status="denied"))

    after_error = controller.on_step(
        _event("Edit", edit, call_id="error-1", status="error")
    )
    assert after_error.pattern == "none"

    decision = controller.on_step(
        _event("Edit", edit, call_id="error-2", status="error")
    )
    assert decision.pattern == "oscillation"


def test_reset_clears_history_and_dedup_index() -> None:
    controller = GraphectoryController()
    edit = _event("Edit", {"file_path": "a.py"}, call_id="c1")

    _, record = controller.preview(edit)
    controller.commit("msg-1:c1", record)

    controller.reset()

    assert controller._history == []
    # The dedup index is gone, so the key can be committed again.
    controller.commit("msg-1:c1", record)
    assert len(controller._history) == 1


# --- AC10: edit signatures must not collide --------------------------------


def test_three_distinct_patches_are_not_an_oscillation() -> None:
    controller = GraphectoryController()
    patches = [
        "*** Begin Patch\n*** Add File: 0.py\n+zero\n*** End Patch",
        "*** Begin Patch\n*** Add File: 1.py\n+one\n*** End Patch",
        "*** Begin Patch\n*** Add File: 2.py\n+two\n*** End Patch",
    ]

    for index, patch in enumerate(patches):
        decision = controller.on_step(
            _event("apply_patch", {"patch": patch}, call_id=f"c{index}")
        )
        assert decision.pattern == "none"


def test_same_path_with_different_content_is_not_an_oscillation() -> None:
    controller = GraphectoryController()

    for index in range(3):
        decision = controller.on_step(
            _event(
                "Edit",
                {
                    "file_path": "a.py",
                    "old_string": "value",
                    "new_string": f"value-{index}",
                },
                call_id=f"c{index}",
            )
        )
        assert decision.pattern == "none"


def test_same_filename_in_different_directories_is_not_an_oscillation() -> None:
    controller = GraphectoryController()

    for index, path in enumerate(["src/foo.py", "lib/foo.py", "test/foo.py"]):
        decision = controller.on_step(
            _event("Edit", {"file_path": path}, call_id=f"c{index}")
        )
        assert decision.pattern == "none"


def test_path_case_is_preserved_in_the_signature() -> None:
    controller = GraphectoryController()

    for index, path in enumerate(["Foo.py", "foo.py", "FOO.py"]):
        decision = controller.on_step(
            _event("Edit", {"file_path": path}, call_id=f"c{index}")
        )
        assert decision.pattern == "none"


def test_empty_patches_are_not_treated_as_identical() -> None:
    controller = GraphectoryController()

    for index in range(3):
        decision, record = controller.preview(
            _event("apply_patch", {"patch": ""}, call_id=f"c{index}")
        )
        assert record.signature is None
        assert decision.pattern == "none"


def test_relative_path_without_cwd_is_unknown() -> None:
    controller = GraphectoryController()

    for index in range(3):
        decision = controller.on_step(
            _event(
                "Edit",
                {"file_path": "a.py"},
                cwd=None,
                call_id=f"c{index}",
            )
        )
        assert decision.pattern == "none"


def test_absolute_path_is_known_without_cwd() -> None:
    controller = GraphectoryController()

    controller.on_step(
        _event("Edit", {"file_path": "C:/p/a.py"}, cwd=None, call_id="c1")
    )
    controller.on_step(
        _event("Edit", {"file_path": "C:/p/a.py"}, cwd=None, call_id="c2")
    )
    decision = controller.on_step(
        _event("Edit", {"file_path": "C:/p/a.py"}, cwd=None, call_id="c3")
    )

    assert decision.pattern == "oscillation"


def test_read_only_shell_commands_stay_unknown_and_never_oscillate() -> None:
    # A viewer such as ``sed -n`` has no writable target, so its identity is
    # unknown; unknown records must never be compared as equal.
    controller = GraphectoryController()

    for index in range(4):
        decision, record = controller.preview(
            _event(
                "Bash",
                {"command": f"sed -n '1,20p' module_{index}.py"},
                call_id=f"c{index}",
            )
        )
        assert record.signature is None
        assert decision.pattern == "none"
