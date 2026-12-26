from __future__ import annotations

from dataclasses import replace
import inspect
import json
import runpy
import sys
from pathlib import Path

import pytest

RUNNER_DIR = Path(__file__).resolve().parents[3] / "tools" / "rq4-runner"
REPO_ROOT = RUNNER_DIR.parents[1]
for _path in (RUNNER_DIR, REPO_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import stage25_dev_dsh as dsh  # noqa: E402
from src.harness.experiment_storage import run_artifact_paths  # noqa: E402


def _capture_runner(calls, result="ok"):
    def runner(**kwargs):
        calls.append(kwargs)
        return result

    return runner


def test_plan_wave2_is_restricted_to_four_v2b_runs_and_wave3_uses_whitelist():
    specs = dsh.load_dev25_specs()
    spec_ids = {s.task_id for s in specs}
    by_index = {s.index: s for s in specs}

    plan2 = dsh.build_plan(2)
    assert [e.task_id for e in plan2] == [
        by_index[i].task_id for i in (469, 294, 1, 410)
    ]
    assert all(e.variant == "V2b" and e.arm == "full" for e in plan2)
    assert all("V2b" in e.run_id for e in plan2)

    plan3 = dsh.build_plan(3)
    assert len(plan3) == len(specs) * len(dsh.VARIANTS)
    assert {e.task_id for e in plan3} == spec_ids
    assert {e.variant for e in plan3} == set(dsh.VARIANTS)

    for bad_wave in (1, 4):
        with pytest.raises(ValueError):
            dsh.build_plan(bad_wave)


def test_wave2_and_whitelist_validation():
    entry = dsh.plan_for(2, "T0469", "V2b")
    assert entry.task_id == "T0469_zcode-campus-pipeline"
    assert entry.arm == "full"

    with pytest.raises(ValueError):
        dsh.plan_for(2, "T0469_zcode-campus-pipeline", "V2a")
    with pytest.raises(ValueError):
        dsh.plan_for(2, "T0017_fight-ai", "V2b")
    with pytest.raises(ValueError):
        dsh.plan_for(2, "T9999_not_in_whitelist", "V2b")
    with pytest.raises(ValueError):
        dsh.plan_for(3, "T0469_zcode-campus-pipeline", "V9")
    assert dsh.plan_for(3, "T0469_zcode-campus-pipeline", "V1").arm == "full"


def test_execute_v0_passes_exact_vanilla_args_to_stub(tmp_path):
    runner_calls = []
    builder_calls = []
    entry = dsh.plan_for(3, "T0001_autoapprover", "V0")
    result = dsh.execute_plan(
        entry,
        exp_root=tmp_path,
        runner=_capture_runner(runner_calls, result="stub-result"),
        policy_builder=lambda *a, **k: builder_calls.append((a, k)),
    )
    assert result == "stub-result"
    assert builder_calls == []
    assert len(runner_calls) == 1
    kwargs = runner_calls[0]
    assert kwargs["exp_root"] == tmp_path
    assert kwargs["batch_id"] == dsh.DEFAULT_BATCH_ID
    assert kwargs["task_id"] == "T0001_autoapprover"
    assert kwargs["host"] == "dsh"
    assert kwargs["arm"] == "vanilla"
    assert kwargs["repeat_idx"] == 0
    assert "V0" in kwargs["run_id"]
    assert kwargs["w0_dir"] == tmp_path / "tasks" / "T0001_autoapprover" / "W0"
    assert kwargs["pricing_path"] == (
        tmp_path / "registry" / "pricing" / "pricing_v1.json"
    )
    assert kwargs["model"] == "deepseek-official/deepseek-flash"
    assert kwargs["executable_path"] == Path(r"D:\node.exe")
    assert str(kwargs["dsh_entry_js"]).replace("\\", "/") == (
        "E:/rq4-experiments/pinned-harnesses/dsh-0.2.3-alpha.3/"
        "node_modules/@deepseek-ai/dsh/lib/bin.js"
    )
    assert kwargs["verify_binary"] is True
    assert kwargs["timeout_s"] is None
    assert kwargs["use_live_semantic"] is True
    assert kwargs["enable_f6_online_llm"] is False
    assert kwargs["policy_config"] is None
    assert "api_key" not in kwargs


@pytest.mark.parametrize("variant", ["V0-D", "V1", "V2a", "V2b"])
def test_execute_full_variants_build_stage25_policy_with_stub(tmp_path, variant):
    runner_calls = []
    builder_calls = []
    sentinel_policy = object()

    def builder(v, **kwargs):
        builder_calls.append((v, kwargs))
        return sentinel_policy

    entry = dsh.plan_for(3, "T0017_fight-ai", variant)
    runner = _capture_runner(runner_calls, result="ok")
    assert dsh.execute_plan(
        entry,
        exp_root=tmp_path,
        runner=runner,
        policy_builder=builder,
    ) == "ok"
    assert builder_calls == [(variant, {"enable_f6_online_llm": False})]
    assert len(runner_calls) == 1
    kwargs = runner_calls[0]
    assert kwargs["arm"] == "full"
    assert kwargs["policy_config"] is sentinel_policy
    assert kwargs["verify_binary"] is True
    assert kwargs["timeout_s"] is None
    assert kwargs["use_live_semantic"] is True
    assert kwargs["enable_f6_online_llm"] is False
    assert kwargs["model"] == "deepseek-official/deepseek-flash"
    assert "api_key" not in kwargs


def test_no_overwrite_existing_or_failed_run(tmp_path):
    entry = dsh.plan_for(3, "T0469_zcode-campus-pipeline", "V2b")
    existing = dsh.run_dir_for(entry, tmp_path, dsh.DEFAULT_BATCH_ID)
    existing.mkdir(parents=True)
    marker = existing / "old_failure.json"
    marker.write_text('{"kept": true}\n', encoding="utf-8")

    calls = []
    with pytest.raises(FileExistsError):
        dsh.execute_plan(
            entry,
            exp_root=tmp_path,
            runner=_capture_runner(calls),
            policy_builder=lambda *a, **k: pytest.fail("builder must not run"),
        )
    assert calls == []
    assert marker.read_text(encoding="utf-8") == '{"kept": true}\n'

    exp2 = tmp_path / "exp2"
    partial_dir_holder = {}

    def failing_runner(**kwargs):
        run_dir = dsh.run_dir_for(entry, kwargs["exp_root"], kwargs["batch_id"])
        run_dir.mkdir(parents=True)
        (run_dir / "partial.txt").write_text("failed-run-artifact", encoding="utf-8")
        partial_dir_holder["dir"] = run_dir
        raise RuntimeError("stub failure")

    with pytest.raises(RuntimeError, match="stub failure"):
        dsh.execute_plan(
            entry,
            exp_root=exp2,
            runner=failing_runner,
            policy_builder=lambda *a, **k: object(),
        )
    partial = partial_dir_holder["dir"] / "partial.txt"
    assert partial.is_file()
    assert partial.read_text(encoding="utf-8") == "failed-run-artifact"

    second_calls = []
    with pytest.raises(FileExistsError):
        dsh.execute_plan(
            entry,
            exp_root=exp2,
            runner=_capture_runner(second_calls),
            policy_builder=lambda *a, **k: object(),
        )
    assert second_calls == []
    assert partial.is_file()


def test_cli_defaults_to_plan_and_execute_is_single_stubbed_run(monkeypatch, capsys):
    monkeypatch.setattr(
        dsh,
        "execute_plan",
        lambda *a, **k: pytest.fail("plan listing must not execute"),
    )
    assert dsh.main(["--wave", "2"]) == 0
    rows = [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if line.strip()
    ]
    assert len(rows) == 4
    assert {r["variant"] for r in rows} == {"V2b"}
    assert {r["task_id"] for r in rows} == {
        "T0469_zcode-campus-pipeline",
        "T0294_invertix-take-home",
        "T0001_autoapprover",
        "T0410_budgetcab",
    }

    for argv in (
        ["--wave", "1"],
        ["--execute", "--wave", "2"],
        ["--execute", "--wave", "2", "--task", "T0469", "--variant", "V2a"],
        ["--execute", "--wave", "2", "--task", "T0017_fight-ai", "--variant", "V2b"],
    ):
        with pytest.raises(SystemExit):
            dsh.main(argv)

    seen = []

    def fake_execute(entry):
        seen.append(entry)
        return "stub-result"

    monkeypatch.setattr(dsh, "execute_plan", fake_execute)
    assert dsh.main(
        ["--execute", "--wave", "2", "--task", "T0469", "--variant", "V2b"]
    ) == 0
    assert len(seen) == 1
    assert seen[0].task_id == "T0469_zcode-campus-pipeline"
    assert seen[0].variant == "V2b"
    assert "V2b" in seen[0].run_id


def _run_real_cli(monkeypatch, capsys, argv):
    script = RUNNER_DIR / "stage25_dev_dsh.py"
    monkeypatch.setattr(sys, "argv", [str(script), *argv])
    with pytest.raises(SystemExit) as exc_info:
        runpy.run_path(str(script), run_name="__main__")
    assert exc_info.value.code == 0
    return [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if line.strip()
    ]


def test_real_cli_entrypoint_lists_plan_only(monkeypatch, capsys):
    rows2 = _run_real_cli(monkeypatch, capsys, ["--wave", "2"])
    assert len(rows2) == 4
    assert {r["variant"] for r in rows2} == {"V2b"}
    assert {r["arm"] for r in rows2} == {"full"}
    assert {r["task_id"] for r in rows2} == {
        "T0469_zcode-campus-pipeline",
        "T0294_invertix-take-home",
        "T0001_autoapprover",
        "T0410_budgetcab",
    }

    rows3 = _run_real_cli(monkeypatch, capsys, ["--wave", "3"])
    assert len(rows3) == 125
    assert {r["variant"] for r in rows3} == set(dsh.VARIANTS)


def test_execute_plan_rejects_forged_or_inconsistent_entries(tmp_path):
    calls = []
    builder_calls = []
    entry = dsh.plan_for(3, "T0001_autoapprover", "V2b")
    forged_entries = [
        replace(entry, run_id=entry.run_id + "_forged"),
        replace(entry, arm="vanilla"),
        replace(entry, repeat_idx=1),
        replace(entry, task_id="T0017_fight-ai"),
        replace(entry, variant="V0"),
    ]
    for forged in forged_entries:
        with pytest.raises(ValueError):
            dsh.execute_plan(
                forged,
                exp_root=tmp_path,
                runner=_capture_runner(calls),
                policy_builder=lambda *a, **k: builder_calls.append((a, k)),
            )
    assert calls == []
    assert builder_calls == []

    wave2 = dsh.plan_for(2, "T0469", "V2b")
    with pytest.raises(ValueError):
        dsh.execute_plan(
            replace(wave2, task_id="T0017_fight-ai"),
            exp_root=tmp_path,
            runner=_capture_runner(calls),
            policy_builder=lambda *a, **k: builder_calls.append((a, k)),
        )
    assert calls == []
    assert builder_calls == []


def test_run_dir_matches_actual_run_artifact_paths(tmp_path):
    for wave, task, variant in (
        (2, "T0469", "V2b"),
        (3, "T0001_autoapprover", "V0"),
        (3, "T0017_fight-ai", "V2b"),
    ):
        entry = dsh.plan_for(wave, task, variant)
        rpaths = run_artifact_paths(
            tmp_path,
            dsh.DEFAULT_BATCH_ID,
            entry.task_id,
            dsh.DSH_HOST,
            entry.arm,
            entry.repeat_idx,
            entry.run_id,
        )
        assert dsh.run_dir_for(entry, tmp_path, dsh.DEFAULT_BATCH_ID) == (
            rpaths.run_dir
        )

    entry = dsh.plan_for(3, "T0001_autoapprover", "V1")
    rpaths = run_artifact_paths(
        tmp_path,
        dsh.DEFAULT_BATCH_ID,
        entry.task_id,
        dsh.DSH_HOST,
        entry.arm,
        entry.repeat_idx,
        entry.run_id,
    )
    rpaths.run_dir.mkdir(parents=True)
    calls = []
    with pytest.raises(FileExistsError):
        dsh.execute_plan(
            entry,
            exp_root=tmp_path,
            runner=_capture_runner(calls),
            policy_builder=lambda *a, **k: object(),
        )
    assert calls == []


def test_real_policy_builder_and_runner_signatures_bind_planned_calls(tmp_path):
    policy_builder = dsh._default_policy_builder()
    runner = dsh._default_runner()
    builder_calls = []
    runner_calls = []

    def stub_builder(*args, **kwargs):
        builder_calls.append((args, kwargs))
        return object()

    entry = dsh.plan_for(2, "T0469", "V2b")
    dsh.execute_plan(
        entry,
        exp_root=tmp_path,
        runner=_capture_runner(runner_calls),
        policy_builder=stub_builder,
    )

    assert len(builder_calls) == 1
    b_args, b_kwargs = builder_calls[0]
    inspect.signature(policy_builder).bind(*b_args, **b_kwargs)
    assert len(runner_calls) == 1
    inspect.signature(runner).bind(**runner_calls[0])
