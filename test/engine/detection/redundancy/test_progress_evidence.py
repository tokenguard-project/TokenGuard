"""Unit tests for runtime progress evidence and staged policy controls.

Every test is deterministic and offline; no live transport or filesystem is
touched.
"""

from __future__ import annotations

import pytest

from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.balance.lightweight_loop import LightweightBalanceLoop
from src.engine.detection.redundancy.online_engine import (
    IncrementalUnitDelta,
    OnlineDetectionSession,
)
from src.engine.detection.redundancy.online_governor import (
    OnlineGovernor,
    _PreRegistration,
)
from src.engine.detection.redundancy.online_policy import OnlinePolicyConfig
from src.engine.detection.redundancy.online_runtime import (
    build_stage25_policy,
    policy_digest,
)
from src.engine.detection.redundancy.progress_evidence import (
    SessionProgressTracker,
    StagedTriggerCandidate,
    _is_download_or_env_probe,
    _is_scratch_or_meta_path,
    _is_v22_diagnostic_or_scratch_path,
    _is_v22_verification_command,
    _is_verification_command,
    _normalize_verify_output,
    _parse_v22_verification_command,
)
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.modeling.observation.records import ReplayEvent, TraceBundle

#: Default policy digest pinned before the V2-1 inert controls were added.
DEFAULT_POLICY_DIGEST = (
    "3277a7e7a4e7df23f012c3a2ff56140243a5f6c23cdbaa3d36127fe8111c6e7b"
)

_NEW_V2_FIELDS = (
    "enable_staged_behavior_governance",
    "staged_max_semantic_calls",
    "staged_max_visible_reminders",
    "f4_narrow_stage2_filter",
    "enable_selective_append_narrowing",
)


# -- helpers ----------------------------------------------------------------


def _read(
    tracker: SessionProgressTracker,
    batch_key: str,
    path: str,
    *,
    summary: str = "read file",
    success: bool = True,
) -> None:
    tracker.record_step(
        batch_key=batch_key,
        tool_name="Read",
        is_write=False,
        is_readonly=True,
        target_path=path,
        command=None,
        success=success,
        summary=summary,
    )


def _read_batches(
    tracker: SessionProgressTracker,
    start: int,
    stop: int,
    *,
    reads_per_batch: int = 1,
) -> None:
    for batch_index in range(start, stop):
        for offset in range(reads_per_batch):
            _read(
                tracker,
                f"b{batch_index}",
                f"/repo/src/module_{batch_index}_{offset}.py",
            )


def _env_probe(tracker: SessionProgressTracker, batch_key: str) -> None:
    tracker.record_step(
        batch_key=batch_key,
        tool_name="Bash",
        is_write=False,
        is_readonly=False,
        target_path=None,
        command="npm install left-pad",
        success=True,
        summary="install package",
    )


def _edit(
    tracker: SessionProgressTracker,
    batch_key: str,
    path: str = "/repo/src/app.py",
    *,
    success: bool = True,
) -> None:
    tracker.record_step(
        batch_key=batch_key,
        tool_name="Edit",
        is_write=True,
        is_readonly=False,
        target_path=path,
        command=None,
        success=success,
        summary="edit product file",
    )


def _verify(
    tracker: SessionProgressTracker,
    batch_key: str,
    command: str = "pytest -q",
    *,
    success: bool = True,
    output_text: str | None = None,
) -> None:
    tracker.record_step(
        batch_key=batch_key,
        tool_name="Bash",
        is_write=False,
        is_readonly=False,
        target_path=None,
        command=command,
        success=success,
        summary=f"run {command}",
        output_text=output_text,
    )


# -- 1. parallel calls share one batch --------------------------------------


def test_parallel_calls_sharing_batch_key_count_as_one_batch():
    tracker = SessionProgressTracker()
    for index in range(12):
        _read(
            tracker,
            "parallel-batch",
            f"/repo/src/parallel_{index}.py",
        )

    assert tracker.total_tool_calls == 12
    assert len(tracker.batch_order) == 1
    assert len(tracker.seen_targets) == 12
    assert tracker.evaluate_trigger() is None


# -- 2. Window 1 fires once and is permanently sealed -----------------------


def test_window1_fires_at_batch9_and_is_sealed_after_negative_check():
    tracker = SessionProgressTracker()
    _read_batches(tracker, 1, 10, reads_per_batch=2)

    candidate = tracker.evaluate_trigger()
    assert candidate is not None
    assert candidate.window == "exploration_stagnation"
    assert candidate.subtype == "E.1"
    assert candidate.reason_code == "v2_exploration_stagnation"
    assert candidate.batch_count == 9
    assert candidate.product_edit_count == 0

    tracker.mark_checked("exploration_stagnation", delivered=False)
    assert tracker.semantic_calls_used == 1
    assert tracker.visible_reminders_delivered == 0
    assert "exploration_stagnation" in tracker.window_checked

    _read_batches(tracker, 10, 16, reads_per_batch=2)
    for _ in range(1, 7):
        result = tracker.evaluate_trigger()
        assert result is None
    assert tracker.semantic_calls_used == 1


# -- 3. scratch/meta writes are not product edits ---------------------------


def test_scratch_writes_and_meta_tools_do_not_count_as_product_edits():
    tracker = SessionProgressTracker()
    _read_batches(tracker, 1, 11)

    for batch_index in range(11, 17):
        batch_key = f"b{batch_index}"
        tracker.record_step(
            batch_key=batch_key,
            tool_name="Write",
            is_write=True,
            is_readonly=False,
            target_path="tmp/debug_check.py",
            command=None,
            success=True,
            summary="write scratch script",
        )
        tracker.record_step(
            batch_key=batch_key,
            tool_name="todo_write",
            is_write=True,
            is_readonly=False,
            target_path="todo/plan.md",
            command=None,
            success=True,
            summary="update todo list",
        )

    assert tracker.product_edit_count == 0
    assert tracker.product_edit_seq == 0
    assert tracker.last_product_edit_batch_idx == -1

    candidate = tracker.evaluate_trigger()
    assert candidate is not None
    assert candidate.window == "non_convergence"
    assert candidate.reason_code == "v2_non_convergence"
    assert candidate.product_edit_count == 0

    assert _is_scratch_or_meta_path("tmp/debug_check.py") is True
    assert _is_scratch_or_meta_path("tmp-mobile-check.mjs") is True
    assert _is_scratch_or_meta_path("plan.md") is True
    assert _is_scratch_or_meta_path("/repo/src/app.py") is False
    assert _is_scratch_or_meta_path("/repo/src/template.py") is False
    assert _is_scratch_or_meta_path("/repo/src/checkout.ts") is False
    assert _is_scratch_or_meta_path("/repo/src/planner.py") is False
    assert _is_scratch_or_meta_path("/repo/src/debug_logger.py") is False


# -- 4. Window 2 fires at batch 16 and obeys cooldown -----------------------


def test_window2_fires_at_batch16_and_obeys_cooldown_after_window1():
    tracker = SessionProgressTracker()
    _read_batches(tracker, 1, 10, reads_per_batch=2)
    window1 = tracker.evaluate_trigger()
    assert window1 is not None and window1.window == "exploration_stagnation"
    tracker.mark_checked("exploration_stagnation", delivered=False)

    for batch_index in range(10, 17):
        _env_probe(tracker, f"b{batch_index}")
        result = tracker.evaluate_trigger()
        if batch_index < 16:
            assert result is None
        else:
            assert result is not None
            assert result.window == "non_convergence"
            assert result.subtype == "E.1"
            assert result.reason_code == "v2_non_convergence"
            assert result.batch_count == 16
            assert result.product_edit_count == 0


def test_window2_respects_five_batch_cooldown_after_window1():
    tracker = SessionProgressTracker()
    for batch_index in range(1, 6):
        _env_probe(tracker, f"b{batch_index}")
    for batch_index in range(6, 10):
        _read(tracker, f"b{batch_index}", f"/repo/src/core_{batch_index}.py")
        _read(tracker, f"b{batch_index}", f"/repo/src/core_{batch_index}_b.py")
    # Batch 6 also carries an env probe so the last-6 retry count can mature.
    _env_probe(tracker, "b6")
    window1 = tracker.evaluate_trigger()
    assert window1 is not None and window1.window == "exploration_stagnation"
    tracker.mark_checked("exploration_stagnation", delivered=False)

    for batch_index in range(10, 14):
        _env_probe(tracker, f"b{batch_index}")
        assert tracker.evaluate_trigger(elapsed_ratio=0.9) is None

    _env_probe(tracker, "b14")
    candidate = tracker.evaluate_trigger(elapsed_ratio=0.9)
    assert candidate is not None
    assert candidate.window == "non_convergence"


# -- 5. Window 3 verification saturation ------------------------------------


def test_window3_does_not_fire_for_distinct_verification_commands():
    tracker = SessionProgressTracker()
    _edit(tracker, "b1")
    _verify(tracker, "b2", "pytest -q")
    _verify(tracker, "b3", "npm test")
    _verify(tracker, "b4", "eslint .")

    assert tracker.evaluate_trigger() is None


def test_window3_fires_for_same_verification_in_distinct_batches():
    tracker = SessionProgressTracker()
    _edit(tracker, "b1")
    _verify(tracker, "b2", "pytest -q")
    _verify(tracker, "b3", "pytest -q")

    candidate = tracker.evaluate_trigger()
    assert candidate is not None
    assert candidate.window == "verification_saturation"
    assert candidate.subtype == "A.1"
    assert candidate.reason_code == "v2_verification_saturation"
    assert candidate.product_edit_count == 1
    assert candidate.verify_repeat_count == 2


def test_window3_requires_distinct_batches():
    tracker = SessionProgressTracker()
    _edit(tracker, "b1")
    _verify(tracker, "b2", "pytest -q")
    _verify(tracker, "b2", "pytest -q")

    assert tracker.evaluate_trigger() is None


def test_window3_clean_passes_reset_after_failure():
    tracker = SessionProgressTracker()
    _edit(tracker, "b1")
    _verify(tracker, "b2", "pytest -q")
    _verify(tracker, "b3", "pytest -q", success=False)
    _verify(tracker, "b4", "pytest -q")

    assert tracker.evaluate_trigger() is None

    _verify(tracker, "b5", "pytest -q")
    candidate = tracker.evaluate_trigger()
    assert candidate is not None
    assert candidate.window == "verification_saturation"
    assert candidate.subtype == "A.1"
    assert candidate.verify_repeat_count == 2


def test_non_verification_commands_are_not_detected():
    for command in (
        "Get-Process chrome",
        "Stop-Process -Name chrome",
        "Get-Content package.json | Select-String pytest",
        "Get-Content pytest.ini",
        "curl -s http://localhost:3000",
        "Start-Job { npm test }",
    ):
        assert _is_verification_command(command) is False
    assert _is_verification_command("cd /repo && npm run typecheck") is True


def test_long_verification_commands_do_not_collide():
    prefix = (
        "pytest -q tests/some/very/deeply/nested/directory/structure/for/"
        "collision/checks/"
    )
    cmd_a = prefix + "test_alpha.py"
    cmd_b = prefix + "test_beta.py"
    assert len(cmd_a) > 80 and len(cmd_b) > 80
    assert cmd_a[:80] == cmd_b[:80]
    assert cmd_a != cmd_b

    tracker = SessionProgressTracker()
    _edit(tracker, "b1")
    _verify(tracker, "b2", cmd_a)
    _verify(tracker, "b3", cmd_b)

    assert tracker.evaluate_trigger() is None


def test_window3_does_not_fire_after_new_edit_or_failed_latest_verification():
    new_edit = SessionProgressTracker()
    _edit(new_edit, "b1")
    _verify(new_edit, "b2")
    _verify(new_edit, "b3")
    _verify(new_edit, "b4")
    assert new_edit.evaluate_trigger() is not None
    _edit(new_edit, "b5", "/repo/src/other.py")
    assert new_edit.product_edit_seq == 2
    assert new_edit.evaluate_trigger() is None

    failed_latest = SessionProgressTracker()
    _edit(failed_latest, "b1")
    _verify(failed_latest, "b2")
    _verify(failed_latest, "b3")
    _verify(failed_latest, "b4", success=False)
    assert failed_latest.evaluate_trigger() is None


# -- 6. global caps ---------------------------------------------------------


def test_global_semantic_call_and_visible_reminder_caps_enforced():
    reminder_capped = SessionProgressTracker()
    _edit(reminder_capped, "b1")
    _verify(reminder_capped, "b2")
    _verify(reminder_capped, "b3")
    _verify(reminder_capped, "b4")
    assert reminder_capped.evaluate_trigger() is not None
    reminder_capped.mark_checked("exploration_stagnation", delivered=True)
    reminder_capped.mark_checked("non_convergence", delivered=True)
    assert reminder_capped.visible_reminders_delivered == 2
    assert reminder_capped.evaluate_trigger() is None

    call_capped = SessionProgressTracker(max_semantic_calls=2)
    _edit(call_capped, "b1")
    _verify(call_capped, "b2")
    _verify(call_capped, "b3")
    _verify(call_capped, "b4")
    assert call_capped.evaluate_trigger() is not None
    call_capped.mark_checked("exploration_stagnation", delivered=False)
    call_capped.mark_checked("non_convergence", delivered=False)
    assert call_capped.semantic_calls_used == 2
    assert call_capped.visible_reminders_delivered == 0
    assert call_capped.evaluate_trigger() is None


# -- 7. prompt building -----------------------------------------------------


def test_build_prompt_preserves_head_and_tail_within_char_budget():
    tracker = SessionProgressTracker()
    _read_batches(tracker, 1, 10, reads_per_batch=2)
    candidate = tracker.evaluate_trigger()
    assert candidate is not None
    assert isinstance(candidate, StagedTriggerCandidate)

    body = "a" * (2500 - len("HEAD_MARKER") - len("TAIL_CONSTRAINT: Do not edit files."))
    user_prompt = f"HEAD_MARKER{body}TAIL_CONSTRAINT: Do not edit files."
    assert len(user_prompt) == 2500

    prompt = tracker.build_prompt(candidate=candidate, user_prompt=user_prompt)

    assert len(prompt) <= 3200
    assert user_prompt[:700] in prompt
    assert user_prompt[-400:] in prompt
    assert "Do not edit files." in prompt
    assert candidate.window in prompt
    for token in (
        "batches=",
        "total_tool_calls=",
        "product_edits=",
        "verify_on_current_version=",
    ):
        assert token in prompt
    assert '{"verdict":"YES"|"NO","reason":"..."}' in prompt


# -- 8. policy validation and inert defaults --------------------------------


def test_new_v2_policy_fields_validate_types_and_ranges():
    for field in (
        "enable_staged_behavior_governance",
        "f4_narrow_stage2_filter",
        "enable_selective_append_narrowing",
    ):
        with pytest.raises(ValueError, match=f"invalid_{field}"):
            OnlinePolicyConfig(**{field: 1})
    for field in ("staged_max_semantic_calls", "staged_max_visible_reminders"):
        with pytest.raises(ValueError, match=f"invalid_{field}"):
            OnlinePolicyConfig(**{field: True})
        with pytest.raises(ValueError, match=f"invalid_{field}"):
            OnlinePolicyConfig(**{field: -1})


def test_new_v2_policy_fields_are_inert_and_legacy_digests_unchanged():
    default = OnlinePolicyConfig()
    assert default.enable_staged_behavior_governance is False
    assert default.staged_max_semantic_calls == 3
    assert default.staged_max_visible_reminders == 2
    assert default.f4_narrow_stage2_filter is False
    assert default.enable_selective_append_narrowing is False
    assert policy_digest(default) == DEFAULT_POLICY_DIGEST
    assert "v3_controls" not in default.canonical_policy_payload()

    for variant in ("V0-V3", "W1-V3", "W1-MATURE-EXP"):
        policy = build_stage25_policy(variant)
        for field in _NEW_V2_FIELDS:
            assert field not in policy.canonical_policy_payload().get(
                "v3_controls", {}
            )

        configured = OnlinePolicyConfig(
            **{field: getattr(policy, field) for field in _NEW_V2_FIELDS}
        )
        assert configured.canonical_policy_payload() == (
            default.canonical_policy_payload()
        )

    enabled = OnlinePolicyConfig(
        enable_staged_behavior_governance=True,
        staged_max_semantic_calls=4,
        staged_max_visible_reminders=1,
        f4_narrow_stage2_filter=True,
        enable_selective_append_narrowing=True,
    )
    controls = enabled.canonical_policy_payload()["v3_controls"]
    assert controls["enable_staged_behavior_governance"] is True
    assert controls["staged_max_semantic_calls"] == 4
    assert controls["staged_max_visible_reminders"] == 1
    assert controls["f4_narrow_stage2_filter"] is True
    assert controls["enable_selective_append_narrowing"] is True
    assert policy_digest(enabled) != DEFAULT_POLICY_DIGEST

    assert _is_verification_command("pytest -q") is True
    assert _is_verification_command("npm run build") is True
    assert _is_download_or_env_probe("pip install requests") is True
    assert _is_download_or_env_probe("Get-ChildItem") is False


# -- 9. V2.2 helpers ---------------------------------------------------------


_V22_POLICY_FIELDS = (
    "staged_v22_mode",
    "staged_enable_w1",
    "staged_enable_w2",
    "staged_enable_w3",
    "staged_enable_semantic",
    "staged_drop_low_leverage",
    "staged_placebo_mode",
)


def _verify_v22(
    tracker: SessionProgressTracker,
    batch_key: str,
    command: str = "pytest -q",
    *,
    success: bool = True,
    output_text: str | None = None,
) -> None:
    tracker.record_step(
        batch_key=batch_key,
        tool_name="Bash",
        is_write=False,
        is_readonly=False,
        target_path=None,
        command=command,
        success=success,
        summary=f"run {command}",
        output_text=output_text,
    )


def _failed_read(
    tracker: SessionProgressTracker,
    batch_key: str,
    path: str = "/repo/src/module_err.py",
) -> None:
    tracker.record_step(
        batch_key=batch_key,
        tool_name="Read",
        is_write=False,
        is_readonly=True,
        target_path=path,
        command=None,
        success=False,
        summary="read failed",
    )


def test_v22_diagnostic_or_scratch_path_classification():
    for path in (
        "_inspect.mjs",
        "frontend/e2e/_inspect.mjs",
        "_probe.py",
        "_debug_check.py",
        "scripts/inspect.mjs",
        "tmp/debug_check.py",
    ):
        assert _is_v22_diagnostic_or_scratch_path(path) is True
    for path in (
        "_app.tsx",
        "_config.yml",
        "_helpers.py",
        "_layout.tsx",
        "_document.tsx",
        "WorkspaceInspector.tsx",
        "__init__.py",
        "__main__.py",
        "/repo/src/__init__.py",
        "app.tsx",
    ):
        assert _is_v22_diagnostic_or_scratch_path(path) is False
    assert (
        _is_v22_diagnostic_or_scratch_path(
            "inspect.mjs", declared_targets=frozenset({"inspect.mjs"})
        )
        is False
    )
    assert (
        _is_v22_diagnostic_or_scratch_path(
            "frontend/e2e/inspect.mjs",
            declared_targets=frozenset({"inspect.mjs"}),
        )
        is False
    )


def test_v22_m1_framework_files_are_product_edits_and_scratch_is_not():
    tracker = SessionProgressTracker(v22_mode=True)
    for index, path in enumerate(
        (
            "_app.tsx",
            "_config.yml",
            "_helpers.py",
            "_layout.tsx",
            "_document.tsx",
        ),
        start=1,
    ):
        _edit(tracker, f"b{index}", path)
    assert tracker.product_edit_count == 5

    scratch = SessionProgressTracker(v22_mode=True)
    for index, path in enumerate(
        ("_inspect.mjs", "scripts/inspect.mjs", "_probe.py"), start=1
    ):
        _edit(scratch, f"b{index}", path)
    assert scratch.product_edit_count == 0
    assert all(
        scratch.batch_records[f"b{index}"]["has_scratch_write"]
        for index in range(1, 4)
    )

    declared = SessionProgressTracker(
        v22_mode=True, declared_targets=frozenset({"inspect.mjs"})
    )
    _edit(declared, "b1", "frontend/e2e/inspect.mjs")
    assert declared.product_edit_count == 1


def test_v22_mode_off_preserves_legacy_behavior_and_thresholds():
    legacy = SessionProgressTracker()
    _edit(legacy, "b1", "frontend/e2e/_inspect.mjs")
    assert legacy.product_edit_count == 1
    assert legacy.verify_output_history == []

    _verify_v22(legacy, "b2", "bash -n script.sh")
    assert legacy.batch_records["b2"]["has_verify"] is False
    assert legacy.verify_output_history == []

    legacy_reads = SessionProgressTracker()
    _read_batches(legacy_reads, 1, 7, reads_per_batch=2)
    assert legacy_reads.evaluate_trigger() is None


def test_v22_verification_command_includes_extra_script_checks():
    for command in (
        "bash -n script.sh",
        "sh -n script.sh",
        "node --check app.js",
        "python -m py_compile app.py",
        "python verify.py",
        "python run_pipeline.py",
        "python run.py --profile fast",
        "python validate.py",
        "python check.py",
        "make build",
    ):
        assert _is_v22_verification_command(command) is True
    assert _is_verification_command("bash -n script.sh") is False
    assert _is_v22_verification_command("Get-Content verify.py") is False
    assert _is_v22_verification_command(
        "Start-Job { bash -n script.sh }"
    ) is False


def test_v22_m2_structured_verification_command_parser():
    assert _parse_v22_verification_command(
        "pytest tests/test_adapter.py"
    ) == ("pytest", "tests/test_adapter.py")
    assert _parse_v22_verification_command("playwright test") == (
        "playwright test",
        "",
    )
    assert _parse_v22_verification_command("pytest -q") == (
        "pytest",
        "",
    )
    assert _parse_v22_verification_command(
        "python -m pytest -q"
    ) == _parse_v22_verification_command("pytest -q")
    assert _is_v22_verification_command(
        "pytest tests/test_adapter.py"
    ) is True
    assert _is_v22_verification_command("playwright test") is True
    for command in (
        "npm i jest",
        "npm install eslint",
        "npm ci",
        "pip download pytest",
        "pip install pytest",
        "python check.py --help",
        "node -e \"fetch('https://example.invalid/shellcheck')\"",
        (
            "const r = await fetch("
            "'https://api.github.com/repos/koalaman/shellcheck/releases/latest')"
        ),
        "Get-Content verify.py",
        "Start-Job { bash -n script.sh }",
    ):
        assert _parse_v22_verification_command(command) is None, command
        assert _is_v22_verification_command(command) is False, command
    assert _parse_v22_verification_command("cypress run") == (
        "cypress run",
        "",
    )
    assert _parse_v22_verification_command("npm run test") == (
        "npm test",
        "",
    )
    assert _parse_v22_verification_command("pytest -v") is not None
    assert _parse_v22_verification_command("eslint -v") is None
    assert _parse_v22_verification_command("pytest --version") is None
    assert _parse_v22_verification_command("pytest -q | tail -20") == (
        "pytest",
        "",
    )
    assert _parse_v22_verification_command("cat f | grep pytest") is None
    assert _parse_v22_verification_command(
        "cd /repo && npm run typecheck"
    ) == ("npm typecheck", "")


def test_v22_normalize_verify_output_strips_noise():
    raw = (
        "\x1b[32mPASS\x1b[0m 2026-12-22T10:11:12Z pid=4321 "
        "took 12.3 ms at 0x7f3a9b and 0.42s 12:34:56"
    )
    normalized = _normalize_verify_output(raw)
    assert "PASS" in normalized
    for noise in (
        "\x1b",
        "2026-12-22",
        "4321",
        "12.3",
        "0x7f3a9b",
        "0.42",
        "12:34:56",
    ):
        assert noise not in normalized
    assert len(_normalize_verify_output("x" * 1000)) == 300
    assert _normalize_verify_output(None) == ""
    assert _normalize_verify_output("   ") == ""


def test_v22_diagnostic_paths_are_not_product_edits():
    tracker = SessionProgressTracker(v22_mode=True)
    _edit(tracker, "b1", "frontend/e2e/_inspect.mjs")
    assert tracker.product_edit_count == 0
    _edit(tracker, "b2", "frontend/src/WorkspaceInspector.tsx")
    assert tracker.product_edit_count == 1


# -- 10. V2.2 Window 1 -------------------------------------------------------


def _v22_window1_tracker() -> SessionProgressTracker:
    tracker = SessionProgressTracker(v22_mode=True)
    for index in range(1, 4):
        _read(tracker, f"b{index}", f"/repo/src/module_{index}.py")
    for batch, paths in (
        ("b4", ("/repo/src/module_1.py", "/repo/src/module_2.py")),
        ("b5", ("/repo/src/module_1.py", "/repo/src/module_3.py")),
        ("b6", ("/repo/src/module_2.py", "/repo/src/module_3.py")),
    ):
        for path in paths:
            _read(tracker, batch, path)
    return tracker


def test_v22_window1_fires_at_batch6_with_8_calls():
    tracker = SessionProgressTracker(v22_mode=True)
    for index in range(1, 4):
        _read(tracker, f"b{index}", f"/repo/src/module_{index}.py")
    _read(tracker, "b4", "/repo/src/module_1.py")
    _read(tracker, "b5", "/repo/src/module_2.py")
    _read(tracker, "b6", "/repo/src/module_1.py")
    _read(tracker, "b6", "/repo/src/module_2.py")
    assert len(tracker.batch_order) == 6
    assert tracker.total_tool_calls == 7
    assert tracker.evaluate_trigger() is None

    _read(tracker, "b6", "/repo/src/module_3.py")
    assert tracker.total_tool_calls == 8
    candidate = tracker.evaluate_trigger()
    assert candidate is not None
    assert candidate.window == "exploration_stagnation"
    assert candidate.subtype == "E.1"
    assert candidate.reason_code == "v22_exploration_stagnation"
    assert candidate.batch_count == 6
    assert candidate.product_edit_count == 0


def test_v22_window1_suppressed_when_last_two_batches_have_error():
    assert _v22_window1_tracker().evaluate_trigger() is not None

    for error_batch in (5, 6):
        tracker = _v22_window1_tracker()
        _failed_read(tracker, f"b{error_batch}")
        assert tracker.evaluate_trigger() is None

    older_error = _v22_window1_tracker()
    _failed_read(older_error, "b3")
    assert older_error.evaluate_trigger() is not None


def test_v22_m7_fresh_distinct_reads_do_not_fire_stagnation():
    tracker = SessionProgressTracker(v22_mode=True)
    for batch in range(1, 7):
        _read(tracker, f"b{batch}", f"/repo/src/fresh_{batch}_a.py")
        _read(tracker, f"b{batch}", f"/repo/src/fresh_{batch}_b.py")
    assert tracker.total_tool_calls == 12
    assert tracker.batch_records["b6"]["has_new_target"] is True
    assert tracker.product_edit_count == 0
    assert tracker.evaluate_trigger() is None


def test_v22_m7_repeated_target_reads_fire_stagnation():
    tracker = SessionProgressTracker(v22_mode=True)
    _read(tracker, "b1", "/repo/src/a_1.py")
    _read(tracker, "b1", "/repo/src/a_1b.py")
    _read(tracker, "b2", "/repo/src/a_2.py")
    _read(tracker, "b3", "/repo/src/a_3.py")
    _read(tracker, "b4", "/repo/src/a_1.py")
    _read(tracker, "b5", "/repo/src/a_2.py")
    _read(tracker, "b6", "/repo/src/a_1.py")
    _read(tracker, "b6", "/repo/src/a_7.py")
    assert tracker.total_tool_calls == 8
    assert tracker.batch_records["b4"]["has_repeated_target"] is True
    assert tracker.batch_records["b5"]["has_repeated_target"] is True
    candidate = tracker.evaluate_trigger()
    assert candidate is not None
    assert candidate.window == "exploration_stagnation"
    assert candidate.reason_code == "v22_exploration_stagnation"


# -- 11. V2.2 Window 2 -------------------------------------------------------


def test_v22_window2_fires_at_batch12():
    tracker = SessionProgressTracker(v22_mode=True)
    for index in range(1, 12):
        _env_probe(tracker, f"b{index}")
        assert tracker.evaluate_trigger() is None
    _env_probe(tracker, "b12")
    candidate = tracker.evaluate_trigger()
    assert candidate is not None
    assert candidate.window == "non_convergence"
    assert candidate.subtype == "E.1"
    assert candidate.reason_code == "v22_non_convergence"
    assert candidate.batch_count == 12
    assert candidate.product_edit_count == 0


def test_v22_window2_fires_early_with_elapsed_ratio_and_5_non_edit_batches():
    tracker = SessionProgressTracker(v22_mode=True)
    for index in range(1, 8):
        _env_probe(tracker, f"b{index}")
        assert tracker.evaluate_trigger(elapsed_ratio=0.45) is None
    _env_probe(tracker, "b8")
    candidate = tracker.evaluate_trigger(elapsed_ratio=0.45)
    assert candidate is not None
    assert candidate.window == "non_convergence"
    assert candidate.reason_code == "v22_non_convergence"


def test_v22_m8_core_debugging_errors_do_not_fire_non_convergence():
    tracker = SessionProgressTracker(v22_mode=True)
    for batch in range(1, 8):
        _read(tracker, f"b{batch}", f"/repo/src/core_{batch}.py")
    for batch in range(8, 13):
        _failed_read(tracker, f"b{batch}", "/repo/src/core_1.py")
    assert len(tracker.batch_order) == 12
    assert all(
        tracker.batch_records[f"b{batch}"]["has_core_error"] is True
        for batch in range(8, 13)
    )
    assert tracker.evaluate_trigger() is None


def test_v22_m8_peripheral_retries_fire_non_convergence():
    tracker = SessionProgressTracker(v22_mode=True)
    for batch in range(1, 13):
        if batch % 2 == 0:
            _env_probe(tracker, f"b{batch}")
        else:
            tracker.record_step(
                batch_key=f"b{batch}",
                tool_name="Write",
                is_write=True,
                is_readonly=False,
                target_path=f"/repo/tmp/scratch_{batch}.py",
                command=None,
                success=True,
                summary="write scratch script",
            )
    candidate = tracker.evaluate_trigger()
    assert candidate is not None
    assert candidate.window == "non_convergence"
    assert candidate.reason_code == "v22_non_convergence"


# -- 12. V2.2 Window 3a ------------------------------------------------------


def test_v22_window3a_fires_on_repeated_normalized_output_summary():
    tracker = SessionProgressTracker(v22_mode=True)
    _edit(tracker, "b1")
    out_a = "All 12 tests passed successfully in 0.42s at 2026-12-22T10:11:12Z"
    out_b = "All 12 tests passed successfully in 1.90s at 2026-12-23T11:12:13Z"
    _verify_v22(tracker, "b2", "pytest -q", output_text=out_a)
    assert tracker.evaluate_trigger() is None
    _verify_v22(
        tracker, "b3", "python -m pytest -q", output_text=out_b
    )
    candidate = tracker.evaluate_trigger()
    assert candidate is not None
    assert candidate.window == "verification_saturation"
    assert candidate.subtype == "A.1"
    assert candidate.reason_code == "v22_verification_repeat"
    assert candidate.verify_repeat_count == 2


def test_v22_window3a_fires_on_repeated_custom_verification_commands():
    for command in (
        "bash -n scripts/run.sh",
        "python verify.py",
        "python run_pipeline.py",
    ):
        tracker = SessionProgressTracker(v22_mode=True)
        _edit(tracker, "b1")
        _verify_v22(tracker, "b2", command)
        assert tracker.evaluate_trigger() is None
        _verify_v22(tracker, "b3", command)
        candidate = tracker.evaluate_trigger()
        assert candidate is not None
        assert candidate.window == "verification_saturation"
        assert candidate.subtype == "A.1"
        assert candidate.reason_code == "v22_verification_repeat"


def test_v22_window3a_suppressed_when_last_two_batches_have_error():
    tracker = SessionProgressTracker(v22_mode=True)
    _edit(tracker, "b1")
    _verify_v22(tracker, "b2", "pytest -q")
    _verify_v22(tracker, "b3", "pytest -q")
    assert tracker.evaluate_trigger() is not None
    _failed_read(tracker, "b4")
    assert tracker.evaluate_trigger() is None


def test_v22_window3_suppressed_after_failed_verification():
    tracker = SessionProgressTracker(v22_mode=True)
    _edit(tracker, "b1")
    _verify_v22(tracker, "b2", "pytest -q")
    _verify_v22(tracker, "b3", "pytest -q")
    _verify_v22(tracker, "b4", "pytest -q", success=False)
    assert tracker.evaluate_trigger() is None


def test_v22_m4_distinct_targets_with_identical_output_do_not_collide():
    tracker = SessionProgressTracker(v22_mode=True)
    _edit(tracker, "b1")
    output = "All 12 tests passed successfully"
    _verify_v22(tracker, "b2", "pytest tests/a.py", output_text=output)
    _verify_v22(tracker, "b3", "pytest tests/b.py", output_text=output)
    assert tracker.evaluate_trigger() is None


def test_v22_m4_digest_covers_output_beyond_300_char_truncation():
    tracker = SessionProgressTracker(v22_mode=True)
    _edit(tracker, "b1")
    prefix = "All 12 tests passed successfully " + "x" * 400 + " "
    out_a = prefix + "tail-one"
    out_b = prefix + "tail-two"
    assert _normalize_verify_output(out_a) == _normalize_verify_output(out_b)
    _verify_v22(tracker, "b2", "pytest -q", output_text=out_a)
    _verify_v22(tracker, "b3", "pytest -q", output_text=out_b)
    assert tracker.evaluate_trigger() is None


def test_v22_m4_normalized_pytest_forms_collide_in_same_cwd():
    tracker = SessionProgressTracker(v22_mode=True)
    _edit(tracker, "b1")
    out_a = "All 12 tests passed successfully in 0.42s at 2026-12-22T10:11:12Z"
    out_b = "All 12 tests passed successfully in 1.90s at 2026-12-23T11:12:13Z"
    tracker.record_step(
        batch_key="b2",
        tool_name="Bash",
        is_write=False,
        is_readonly=False,
        target_path=None,
        command="pytest -q",
        success=True,
        summary="run pytest",
        output_text=out_a,
        cwd="/repo",
    )
    tracker.record_step(
        batch_key="b3",
        tool_name="Bash",
        is_write=False,
        is_readonly=False,
        target_path=None,
        command="python -m pytest -q",
        success=True,
        summary="run pytest",
        output_text=out_b,
        cwd="/repo",
    )
    candidate = tracker.evaluate_trigger()
    assert candidate is not None
    assert candidate.window == "verification_saturation"
    assert candidate.reason_code == "v22_verification_repeat"

    other_cwd = SessionProgressTracker(v22_mode=True)
    _edit(other_cwd, "b1")
    other_cwd.record_step(
        batch_key="b2",
        tool_name="Bash",
        is_write=False,
        is_readonly=False,
        target_path=None,
        command="pytest -q",
        success=True,
        summary="run pytest",
        output_text=out_a,
        cwd="/repo",
    )
    other_cwd.record_step(
        batch_key="b3",
        tool_name="Bash",
        is_write=False,
        is_readonly=False,
        target_path=None,
        command="pytest -q",
        success=True,
        summary="run pytest",
        output_text=out_b,
        cwd="/other",
    )
    assert other_cwd.evaluate_trigger() is None


def test_v22_m5_unresolved_failure_blocks_w3a_and_w3b_until_new_edit():
    tracker = SessionProgressTracker(v22_mode=True)
    _edit(tracker, "b1")
    _verify_v22(tracker, "b2", "pytest tests/a.py", output_text="1 passed")
    _verify_v22(
        tracker,
        "b3",
        "pytest tests/b.py",
        success=False,
        output_text="1 failed",
    )
    assert len(tracker.unresolved_verify_failures) == 1
    assert tracker.batch_records["b3"]["has_verify_failure"] is True
    _read(tracker, "b4", "/repo/src/other.py")
    _verify_v22(tracker, "b5", "pytest tests/a.py", output_text="1 passed")
    assert tracker.evaluate_trigger() is None
    _read(tracker, "b6", "/repo/src/other_2.py")
    _read(tracker, "b7", "/repo/src/other_3.py")
    _read(tracker, "b8", "/repo/src/other_4.py")
    assert tracker.evaluate_trigger() is None
    assert tracker.unresolved_verify_failures

    _edit(tracker, "b9", "/repo/src/app_fix.py")
    assert tracker.unresolved_verify_failures == set()


# -- 13. V2.2 Window 3b ------------------------------------------------------


def test_v22_window3b_fires_after_clean_pass_and_wrap_up_batches():
    tracker = SessionProgressTracker(v22_mode=True)
    _edit(tracker, "b1")
    _verify_v22(tracker, "b2", "pytest -q", output_text="42 passed")
    _read(tracker, "b3", "/repo/src/a.py")
    _read(tracker, "b4", "/repo/src/b.py")
    assert tracker.evaluate_trigger() is None
    _read(tracker, "b5", "/repo/src/c.py")
    _read(tracker, "b6", "/repo/src/d.py")
    candidate = tracker.evaluate_trigger()
    assert candidate is not None
    assert candidate.window == "verification_saturation"
    assert candidate.subtype == "A.1"
    assert candidate.reason_code == "v22_post_verify_idle"


def test_v22_window3b_suppressed_by_product_edit():
    tracker = SessionProgressTracker(v22_mode=True)
    _edit(tracker, "b1")
    _verify_v22(tracker, "b2", "pytest -q")
    _read(tracker, "b3", "/repo/src/a.py")
    _read(tracker, "b4", "/repo/src/b.py")
    _edit(tracker, "b5", "/repo/src/app.py")
    _read(tracker, "b6", "/repo/src/c.py")
    assert tracker.evaluate_trigger() is None


def test_v22_window3b_suppressed_by_error():
    tracker = SessionProgressTracker(v22_mode=True)
    _edit(tracker, "b1")
    _verify_v22(tracker, "b2", "pytest -q")
    _read(tracker, "b3", "/repo/src/a.py")
    _read(tracker, "b4", "/repo/src/b.py")
    _read(tracker, "b5", "/repo/src/c.py")
    _failed_read(tracker, "b6", "/repo/src/d.py")
    assert tracker.evaluate_trigger() is None


def test_v22_m6_chained_verifications_do_not_fire_idle_clock():
    tracker = SessionProgressTracker(v22_mode=True)
    _edit(tracker, "b1")
    for batch_key, target in (
        ("b2", "tests/a.py"),
        ("b3", "tests/b.py"),
        ("b4", "tests/c.py"),
        ("b5", "tests/d.py"),
    ):
        _verify_v22(
            tracker,
            batch_key,
            f"pytest {target}",
            output_text="1 passed",
        )
        assert tracker.evaluate_trigger() is None


def test_v22_m6_three_clean_batches_after_latest_pass_fire_idle():
    tracker = SessionProgressTracker(v22_mode=True)
    _edit(tracker, "b1")
    _verify_v22(tracker, "b2", "pytest -q", output_text="42 passed")
    _read(tracker, "b3", "/repo/src/a.py")
    _read(tracker, "b4", "/repo/src/b.py")
    assert tracker.evaluate_trigger() is None
    _read(tracker, "b5", "/repo/src/c.py")
    candidate = tracker.evaluate_trigger()
    assert candidate is not None
    assert candidate.window == "verification_saturation"
    assert candidate.reason_code == "v22_post_verify_idle"


def test_v22_m6_new_verification_resets_idle_clock():
    tracker = SessionProgressTracker(v22_mode=True)
    _edit(tracker, "b1")
    _verify_v22(tracker, "b2", "pytest -q", output_text="42 passed")
    _read(tracker, "b3", "/repo/src/a.py")
    _read(tracker, "b4", "/repo/src/b.py")
    _verify_v22(
        tracker,
        "b5",
        "pytest tests/new_target.py",
        output_text="2 passed",
    )
    _read(tracker, "b6", "/repo/src/c.py")
    _read(tracker, "b7", "/repo/src/d.py")
    assert tracker.evaluate_trigger() is None
    _read(tracker, "b8", "/repo/src/e.py")
    candidate = tracker.evaluate_trigger()
    assert candidate is not None
    assert candidate.reason_code == "v22_post_verify_idle"


def test_v22_b2_evaluate_trigger_requires_complete_batch_and_current_key():
    tracker = _v22_window1_tracker()
    assert tracker.batch_order[-1] == "b6"
    assert tracker.evaluate_trigger() is not None
    assert tracker.evaluate_trigger(batch_complete=False) is None
    assert tracker.evaluate_trigger(current_batch_key="stale-batch") is None
    assert tracker.evaluate_trigger(current_batch_key="b6") is not None


# -- 14. V2.2 per-window switches --------------------------------------------


def test_v22_window_switches_isolate_windows():
    w1_disabled = SessionProgressTracker(v22_mode=True, enable_w1=False)
    _read_batches(w1_disabled, 1, 3, reads_per_batch=2)
    _read_batches(w1_disabled, 3, 7)
    assert w1_disabled.evaluate_trigger() is None

    w2_disabled = SessionProgressTracker(v22_mode=True, enable_w2=False)
    for index in range(1, 13):
        _env_probe(w2_disabled, f"b{index}")
    assert w2_disabled.evaluate_trigger() is None

    w3_disabled = SessionProgressTracker(v22_mode=True, enable_w3=False)
    _edit(w3_disabled, "b1")
    _verify_v22(w3_disabled, "b2", "pytest -q")
    _verify_v22(w3_disabled, "b3", "pytest -q")
    assert w3_disabled.evaluate_trigger() is None


# -- 15. V2.2 policy fields --------------------------------------------------


def test_v22_policy_fields_validate_types_and_preserve_legacy_digest():
    default = OnlinePolicyConfig()
    assert default.staged_v22_mode is False
    assert default.staged_enable_w1 is True
    assert default.staged_enable_w2 is True
    assert default.staged_enable_w3 is True
    assert default.staged_enable_semantic is True
    assert default.staged_drop_low_leverage is False
    assert default.staged_placebo_mode is False
    assert policy_digest(default) == DEFAULT_POLICY_DIGEST
    assert "v3_controls" not in default.canonical_policy_payload()

    for field in _V22_POLICY_FIELDS:
        with pytest.raises(ValueError, match=f"invalid_{field}"):
            OnlinePolicyConfig(**{field: 1})

    configured = OnlinePolicyConfig(
        staged_v22_mode=True,
        staged_drop_low_leverage=True,
        staged_placebo_mode=True,
    )
    controls = configured.canonical_policy_payload()["v3_controls"]
    assert controls["staged_v22_mode"] is True
    assert controls["staged_drop_low_leverage"] is True
    assert controls["staged_placebo_mode"] is True
    assert "staged_enable_w1" not in controls
    assert policy_digest(configured) != DEFAULT_POLICY_DIGEST


def test_v22_verification_command_excludes_downloads_and_installs():
    from src.engine.detection.redundancy.progress_evidence import (
        _is_v22_verification_command,
    )

    assert not _is_v22_verification_command(
        "const r = await fetch('https://api.github.com/repos/koalaman/shellcheck/releases/latest')"
    )
    assert not _is_v22_verification_command("pip install pytest")
    assert not _is_v22_verification_command("npm install eslint")
    assert not _is_v22_verification_command("npm ci")
    assert _is_v22_verification_command("shellcheck -x install.sh")
    assert _is_v22_verification_command("bash -n install.sh")
    assert _is_v22_verification_command("python -m pytest tests/")


# -- 16. V2.2 governor complete-batch gating and M3 -------------------------


def _v22_parallel_governor(monkeypatch, *, prompt: str | None = None):
    policy = OnlinePolicyConfig(
        enable_staged_behavior_governance=True,
        staged_v22_mode=True,
        staged_enable_semantic=False,
        post_remind_cooldown_turns=0,
    )
    events = ()
    if prompt is not None:
        events = (
            ReplayEvent(
                event_id="prompt",
                trace_id="t",
                order_key=(0,),
                kind="message",
                role="user",
                origin="human",
                content=prompt,
                visible_text=prompt,
            ),
        )
    trace = TraceBundle(
        trace_id="t",
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform="posix",
        calls=(),
        events=events,
    )
    session = OnlineDetectionSession(
        offline_graph_context(trace),
        session_id="t",
        policy=policy,
        detector=RQ1Detector(mode="structure-only"),
        message_units={},
    )
    if events:
        session.on_lifecycle_event(events[0])
    monkeypatch.setattr(
        session,
        "on_post_tool_result",
        lambda event: IncrementalUnitDelta((), (), (), 0.0),
    )
    governor = OnlineGovernor(
        session,
        policy=policy,
        host_capabilities=frozenset(
            {"pre_tool_deny", "prompt_context", "in_flight_cancel"}
        ),
        balance=LightweightBalanceLoop(),
        scope=("host", "run", "t", "actor", 1),
    )
    return governor, session


def _v22_post_event(
    governor: OnlineGovernor,
    *,
    index: int,
    batch_id: str,
    tool_name: str,
    tool_input: dict,
    call_id: str | None = None,
    status: str = "success",
    content: str = "ok",
):
    event = ReplayEvent(
        event_id=f"result-{index}",
        trace_id="t",
        order_key=(index,),
        kind="tool_result",
        call_id=call_id or f"call-{index}",
        tool_name_raw=tool_name,
        arguments=dict(tool_input),
        content=content,
        status=status,
        result_status=(
            "complete"
            if status in {"success", "completed"}
            else "error"
        ),
        cwd="/repo",
        source_ref={},
        batch_id=batch_id,
    )
    return governor.handle_post_tool_result(
        turn_id="turn-1",
        event=event,
        call_succeeded=status in {"success", "completed"},
        tool_name=tool_name,
        tool_input=tool_input,
        cwd="/repo",
        path_platform="posix",
    )


def _delivered_v22(results) -> list:
    return [
        decision
        for batch in results
        for decision in batch
        if decision is not None and decision.payload is not None
    ]


def test_v22_b2_parallel_batch_result_does_not_trigger_before_siblings_settle(
    monkeypatch,
):
    governor, session = _v22_parallel_governor(monkeypatch)
    index = 0
    for batch, paths in (
        ("b1", ("module_1.py", "module_2.py")),
        ("b2", ("module_3.py", "module_4.py")),
        ("b3", ("module_5.py", "module_6.py")),
        ("b4", ("module_1.py", "module_2.py")),
        ("b5", ("module_3.py", "module_4.py")),
    ):
        for name in paths:
            index += 1
            _v22_post_event(
                governor,
                index=index,
                batch_id=batch,
                tool_name="Read",
                tool_input={"file_path": f"/repo/src/{name}"},
            )
    tracker = governor._v2_progress
    assert len(tracker.batch_order) == 5
    assert tracker.total_tool_calls == 10
    assert tracker.product_edit_count == 0

    batch6_calls = (
        (
            "a1",
            "call-a1",
            "Read",
            {"file_path": "/repo/src/module_1.py"},
            "success",
            "ok",
        ),
        (
            "a2",
            "call-a2",
            "Bash",
            {"command": "pytest -q"},
            "error",
            "FAILED tests/test_x.py",
        ),
        (
            "a3",
            "call-a3",
            "Edit",
            {
                "file_path": "/repo/src/app.py",
                "old_string": "a",
                "new_string": "b",
            },
            "success",
            "ok",
        ),
    )
    for attempt_id, call_id, tool_name, tool_input, _status, _content in (
        batch6_calls
    ):
        governor._pre_registrations[attempt_id] = _PreRegistration(
            attempt_id=attempt_id,
            turn_id="turn-1",
            call_id=call_id,
            tool_name=tool_name,
            tool_input=tool_input,
            cwd="/repo",
            path_platform="posix",
            identity=None,
            targets=None,
            generation=0,
            digest="",
            write_epoch=0,
            model_decision_id="m6",
            decision_batch_id="b6",
        )
        governor._attempt_by_original[call_id] = {attempt_id}
    assert governor._has_unsettled_batch_siblings(
        attempt_id="a1",
        decision_batch_id="b6",
        model_decision_id="m6",
    ) is True

    results = []
    for offset, (
        attempt_id,
        call_id,
        tool_name,
        tool_input,
        status,
        content,
    ) in enumerate(batch6_calls, start=1):
        index += 1
        results.append(
            _v22_post_event(
                governor,
                index=index,
                batch_id="b6",
                tool_name=tool_name,
                tool_input=tool_input,
                call_id=call_id,
                status=status,
                content=content,
            )
        )
        if offset == 1:
            assert tracker.batch_records["b6"]["has_error"] is False
            assert tracker.product_edit_count == 0
            assert _delivered_v22(results) == []
            assert tracker.window_checked == set()
            assert tracker.semantic_calls_used == 0
            assert governor._has_unsettled_batch_siblings(
                attempt_id="a2",
                decision_batch_id="b6",
                model_decision_id="m6",
            ) is True
        elif offset == 2:
            assert tracker.batch_records["b6"]["has_error"] is True
            assert tracker.unresolved_verify_failures
            assert _delivered_v22(results) == []
            assert tracker.window_checked == set()
            assert tracker.semantic_calls_used == 0
            assert governor._has_unsettled_batch_siblings(
                attempt_id="a2",
                decision_batch_id="b6",
                model_decision_id="m6",
            ) is True

    assert tracker.product_edit_count == 1
    assert tracker.unresolved_verify_failures == set()
    assert _delivered_v22(results) == []
    assert tracker.window_checked == set()
    assert tracker.semantic_calls_used == 0
    assert governor._has_unsettled_batch_siblings(
        attempt_id="a3",
        decision_batch_id="b6",
        model_decision_id="m6",
    ) is False
    assert not session.semantic_evidence


def test_v22_m3_verification_output_failure_ignores_readonly_inspection(
    monkeypatch,
):
    verify_governor, _ = _v22_parallel_governor(monkeypatch)
    verify_governor._record_v2_progress_step(
        low_tool="bash",
        input_map={"command": "pytest -q"},
        norm_path=None,
        success=True,
        model_decision_id="m1",
        decision_batch_id="b1",
        output_text="1 failed, 2 passed",
    )
    assert verify_governor._v2_progress.batch_records["b1"]["has_error"] is True

    inspect_governor, _ = _v22_parallel_governor(monkeypatch)
    inspect_governor._record_v2_progress_step(
        low_tool="bash",
        input_map={"command": "cat error.log"},
        norm_path=None,
        success=True,
        model_decision_id="m1",
        decision_batch_id="b1",
        output_text="1 failed, 2 passed",
    )
    assert inspect_governor._v2_progress.batch_records["b1"]["has_error"] is False


def test_v22_prompt_declared_target_is_product_edit(monkeypatch):
    governor, _ = _v22_parallel_governor(
        monkeypatch, prompt="Please fix frontend/e2e/inspect.mjs now."
    )
    _v22_post_event(
        governor,
        index=1,
        batch_id="b1",
        tool_name="Edit",
        tool_input={
            "file_path": "/repo/frontend/e2e/inspect.mjs",
            "old_string": "a",
            "new_string": "b",
        },
    )
    tracker = governor._v2_progress
    assert "inspect.mjs" in tracker.declared_targets
    assert tracker.product_edit_count == 1
