"""W1-7: W1 optimized strategy presets and Core-18 hemostasis runner support."""

from __future__ import annotations

from dataclasses import replace
import json
import sys
from pathlib import Path

import pytest

RUNNER_DIR = Path(__file__).resolve().parents[3] / "tools" / "rq4-runner"
REPO_ROOT = RUNNER_DIR.parents[1]
for _path in (RUNNER_DIR, REPO_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import stage25_dev_dsh as dsh  # noqa: E402
from src.engine.detection.redundancy.online_policy import (  # noqa: E402
    AblationArm,
    InterventionAction,
    OnlinePolicyConfig,
    RetryReleaseRule,
    STAGE2_DEFAULT_ACTIONS,
    normalize_hit_to_subtype,
)
from src.engine.detection.redundancy.online_runtime import (  # noqa: E402
    build_stage25_policy,
    policy_digest,
)


def _hit(subtype: str):
    hit = normalize_hit_to_subtype(subtype_override=subtype)
    assert hit is not None
    return hit


def _capture_runner(calls, result="ok"):
    def runner(**kwargs):
        calls.append(kwargs)
        return result

    return runner


def _assert_w1_common_overhead(policy: OnlinePolicyConfig) -> None:
    assert policy.ablation_arm is AblationArm.FULL
    assert policy.pre_intent_gate_mode == "mutating_only"
    assert policy.enable_reply_intent_online is False
    assert policy.post_remind_cooldown_turns == 2
    assert policy.stage25_balance_enabled is True
    assert policy.is_balance_enabled() is True
    assert policy.retry_release_rule is RetryReleaseRule.FIRST_GENUINE_RETRY
    assert policy.balance_persistence_limit == 2
    assert policy.semantic_block_requires_structural_match is True
    assert policy.detect_only is False
    assert policy.subtype_actions["E.2"] is InterventionAction.BLOCK_PRE
    assert policy.enable_f6_online is True
    assert policy.enable_f6_online_llm is False


def test_w1_opt_preset_is_differentiated_with_w1_overhead_controls():
    policy = build_stage25_policy("W1-OPT")
    _assert_w1_common_overhead(policy)
    assert policy.strategy_mode == "differentiated"
    assert policy.stage25_variant == "W1-OPT"
    assert policy.max_intent_llm_calls_per_run == 3
    assert policy.prompt_style == "explicit_no_recheck"

    custom = build_stage25_policy("W1-OPT", max_intent_llm_calls_per_run=7)
    assert custom.max_intent_llm_calls_per_run == 7
    assert (
        build_stage25_policy("W1-OPT", prompt_style="direct_action").prompt_style
        == "direct_action"
    )

    for alias in ("W1-OPT", "W1_opt", "w1_opt", "w1opt"):
        alias_policy = build_stage25_policy(alias)
        assert alias_policy.stage25_variant == "W1-OPT"
        assert policy_digest(alias_policy) == policy_digest(policy)

    # E.2 floor stays BLOCK_PRE; differentiated A.1 still blocks pre.
    assert (
        policy.resolve_action(
            _hit("E.2"),
            stage="pre",
            host_capabilities=frozenset({"pre_tool_deny", "prompt_context"}),
        )
        is InterventionAction.BLOCK_PRE
    )
    assert (
        policy.resolve_action(
            _hit("A.1"),
            stage="pre",
            host_capabilities=frozenset({"pre_tool_deny", "prompt_context"}),
        )
        is InterventionAction.BLOCK_PRE
    )
    assert (
        policy.resolve_action(
            _hit("D.1"),
            stage="post",
            host_capabilities=frozenset({"prompt_context"}),
        )
        is InterventionAction.REMIND_POST
    )

    # Custom subtype action downgrades of E.2 are still rejected.
    with pytest.raises(ValueError, match="e2"):
        build_stage25_policy(
            "W1-OPT", subtype_actions={"E.2": InterventionAction.REMIND_POST}
        )
    # W1 presets are fixed; diagnostic B-flag overrides are rejected.
    with pytest.raises(ValueError):
        build_stage25_policy("W1-OPT", b1=False)


@pytest.mark.parametrize(
    ("variant", "aliases", "strategy_mode"),
    (
        ("W1-UREM", ("w1_urem", "uniform_remind"), "uniform_remind"),
        ("W1-UESC", ("w1_uesc", "uniform_escalate"), "uniform_escalate"),
        ("W1-UBLK", ("w1_ublk", "uniform_block"), "uniform_block"),
    ),
)
def test_w1_baselines_set_exact_strategy_mode_and_shared_overhead(
    variant, aliases, strategy_mode
):
    policy = build_stage25_policy(variant)
    _assert_w1_common_overhead(policy)
    assert policy.strategy_mode == strategy_mode
    assert policy.stage25_variant == variant
    assert policy.max_intent_llm_calls_per_run == 3
    assert policy.prompt_style == "explicit_no_recheck"
    for alias in aliases:
        assert policy_digest(build_stage25_policy(alias)) == policy_digest(policy)


def test_w1_strategy_modes_route_distinct_actions_and_distinct_digests():
    policies = {
        name: build_stage25_policy(name)
        for name in ("W1-OPT", "W1-UREM", "W1-UESC", "W1-UBLK")
    }
    assert len({policy_digest(p) for p in policies.values()}) == 4

    caps = frozenset({"pre_tool_deny", "prompt_context"})
    assert (
        policies["W1-UREM"].resolve_action(
            _hit("A.1"), stage="pre", host_capabilities=caps
        )
        is InterventionAction.REMIND_POST
    )
    assert (
        policies["W1-UBLK"].resolve_action(
            _hit("A.1"), stage="pre", host_capabilities=caps
        )
        is InterventionAction.BLOCK_PRE
    )
    assert (
        policies["W1-UBLK"].resolve_action(
            _hit("D.1"), stage="post", host_capabilities=caps
        )
        is InterventionAction.REMIND_POST
    )
    assert (
        policies["W1-UESC"].resolve_action(
            _hit("A.1"), stage="pre", host_capabilities=caps
        )
        is InterventionAction.REMIND_POST
    )
    assert (
        policies["W1-OPT"].resolve_action(
            _hit("A.1"), stage="pre", host_capabilities=caps
        )
        is InterventionAction.BLOCK_PRE
    )


def _expected_legacy_policy(
    variant: str, *, detect_only: bool, b1: bool, b2: bool, b3: bool
) -> OnlinePolicyConfig:
    actions = dict(STAGE2_DEFAULT_ACTIONS)
    actions["E.2"] = InterventionAction.BLOCK_PRE
    return OnlinePolicyConfig(
        policy_revision="rq4-v1.1-provisional",
        ablation_arm=AblationArm.FULL,
        subtype_actions=actions,
        intent_model="deepseek-chat",
        f6_semantic_model="deepseek-flash",
        enable_f6_online=True,
        enable_f6_online_llm=False,
        retry_release_rule=(
            RetryReleaseRule.FIRST_GENUINE_RETRY
            if b1
            else RetryReleaseRule.LEGACY_THIRD_ATTEMPT
        ),
        balance_persistence_limit=2 if b1 else 3,
        semantic_block_requires_structural_match=True,
        pre_intent_gate_mode="first_or_mutating" if b2 else "always",
        max_intent_llm_calls_per_run=12,
        post_remind_cooldown_turns=2 if b3 else 0,
        stage25_variant=variant,
        detect_only=detect_only,
        stage25_balance_enabled=b1,
    )


@pytest.mark.parametrize(
    ("variant", "detect_only", "b1", "b2", "b3"),
    (
        ("V0-D", True, False, False, False),
        ("V1", False, False, False, False),
        ("V2a", False, True, False, False),
        ("V2b", False, True, True, True),
    ),
)
def test_legacy_stage25_variants_stay_byte_identical(
    variant, detect_only, b1, b2, b3
):
    actual = build_stage25_policy(variant)
    expected = _expected_legacy_policy(
        variant, detect_only=detect_only, b1=b1, b2=b2, b3=b3
    )
    assert actual == expected
    assert actual.canonical_policy_payload() == expected.canonical_policy_payload()
    assert policy_digest(actual) == policy_digest(expected)
    assert actual.enable_reply_intent_online is True
    assert actual.strategy_mode == "differentiated"
    assert actual.stage25_variant == variant
    assert actual.detect_only is detect_only


def test_core18_indices_are_18_unique_dev25_tasks():
    indices = dsh.CORE18_DEV25_INDICES
    assert len(indices) == 18
    assert len(set(indices)) == 18
    specs = dsh.load_dev25_specs()
    by_index = {spec.index: spec for spec in specs}
    assert all(index in by_index for index in indices)
    assert {153, 464, 421}.issubset(set(indices))

    plan = dsh.plan_w1_core18("W1-OPT")
    assert len(plan) == 18
    assert len({entry.task_id for entry in plan}) == 18
    assert {entry.task_id for entry in plan} == {
        by_index[index].task_id for index in indices
    }
    assert all(entry.wave == 4 for entry in plan)
    assert all(entry.variant == "W1-OPT" for entry in plan)
    assert all(entry.arm == "full" for entry in plan)
    assert all("W1-OPT" in entry.run_id for entry in plan)
    assert len({entry.run_id for entry in plan}) == 18

    v0_plan = dsh.plan_w1_core18("V0")
    assert all(entry.arm == "vanilla" for entry in v0_plan)
    assert all("V0" in entry.run_id for entry in v0_plan)

    for selector in ("T0153", "153"):
        narrowed = dsh.plan_w1_core18("W1-OPT", task=selector)
        assert len(narrowed) == 1
        assert narrowed[0].task_id.startswith("T0153")
        assert narrowed[0].wave == 4
    repeated = dsh.plan_w1_core18("W1-OPT", task="T0464", repeat_idx=1)[0]
    assert repeated.repeat_idx == 1
    assert repeated.run_id.endswith("_r1")

    with pytest.raises(ValueError):
        dsh.plan_w1_core18("W1-NOPE")
    with pytest.raises(ValueError):
        dsh.plan_w1_core18("W1-OPT", task="34")
    with pytest.raises(ValueError):
        dsh.plan_w1_core18("W1-OPT", repeat_idx=-1)


def test_plan_and_legacy_surface_untouched():
    assert dsh.VARIANTS == ("V0", "V0-D", "V1", "V2a", "V2b")
    assert dsh.WAVES == (2, 3)
    with pytest.raises(ValueError):
        dsh.build_plan(4)
    with pytest.raises(ValueError):
        dsh.execute_plan(
            dsh.plan_w1_core18("W1-OPT", task="153")[0],
            exp_root=Path("unused"),
            runner=_capture_runner([]),
            policy_builder=lambda *a, **k: object(),
        )


def test_execute_w1_plan_v0_passes_vanilla_args_without_policy(tmp_path):
    calls = []
    entry = dsh.plan_w1_core18("V0", task="153")[0]
    result = dsh.execute_w1_plan(
        entry,
        exp_root=tmp_path,
        runner=_capture_runner(calls, result="stub-result"),
        policy_builder=lambda *a, **k: pytest.fail("builder must not run for V0"),
    )
    assert result == "stub-result"
    assert len(calls) == 1
    kwargs = calls[0]
    assert kwargs["exp_root"] == tmp_path
    assert kwargs["batch_id"] == "stage25_w1_core18_dsh"
    assert kwargs["task_id"] == entry.task_id
    assert kwargs["host"] == "dsh"
    assert kwargs["arm"] == "vanilla"
    assert kwargs["repeat_idx"] == 0
    assert kwargs["run_id"] == entry.run_id
    assert "V0" in kwargs["run_id"]
    assert kwargs["w0_dir"] == tmp_path / "tasks" / entry.task_id / "W0"
    assert kwargs["pricing_path"] == (
        tmp_path / "registry" / "pricing" / "pricing_v1.json"
    )
    assert kwargs["model"] == "deepseek-official/deepseek-flash"
    assert kwargs["executable_path"] == Path(r"D:\node.exe")
    assert kwargs["verify_binary"] is True
    assert kwargs["timeout_s"] is None
    assert kwargs["use_live_semantic"] is True
    assert kwargs["enable_f6_online_llm"] is False
    assert kwargs["policy_config"] is None
    assert "api_key" not in kwargs


@pytest.mark.parametrize(
    ("variant", "strategy_mode"),
    (("W1-OPT", "differentiated"), ("W1-UESC", "uniform_escalate")),
)
def test_execute_w1_plan_full_variants_build_policy_with_stub(
    tmp_path, variant, strategy_mode
):
    calls = []
    builder_calls = []
    sentinel_policy = object()

    def stub_builder(v, **kwargs):
        builder_calls.append((v, kwargs))
        return sentinel_policy

    entry = dsh.plan_w1_core18(variant, task="421")[0]
    custom_pricing = tmp_path / "pricing_custom.json"
    result = dsh.execute_w1_plan(
        entry,
        exp_root=tmp_path,
        runner=_capture_runner(calls),
        policy_builder=stub_builder,
        pricing_path=custom_pricing,
    )
    assert result == "ok"
    assert builder_calls == [(variant, {"enable_f6_online_llm": False})]
    assert len(calls) == 1
    kwargs = calls[0]
    assert kwargs["arm"] == "full"
    assert kwargs["policy_config"] is sentinel_policy
    assert kwargs["pricing_path"] == custom_pricing
    assert kwargs["batch_id"] == "stage25_w1_core18_dsh"
    assert kwargs["enable_f6_online_llm"] is False
    assert "api_key" not in kwargs

    # Real policy builder produces the exact W1 preset.
    real_calls = []
    dsh.execute_w1_plan(
        entry,
        exp_root=tmp_path,
        batch_id="real_policy_probe",
        runner=_capture_runner(real_calls),
        policy_builder=dsh._default_policy_builder(),
    )
    real_policy = real_calls[0]["policy_config"]
    assert isinstance(real_policy, OnlinePolicyConfig)
    assert real_policy.stage25_variant == variant
    assert real_policy.strategy_mode == strategy_mode
    assert real_policy.pre_intent_gate_mode == "mutating_only"
    assert real_policy.enable_reply_intent_online is False
    assert real_policy.post_remind_cooldown_turns == 2


def test_execute_w1_plan_rejects_forged_entries_and_never_overwrites(tmp_path):
    entry = dsh.plan_w1_core18("W1-OPT", task="153")[0]
    forged_entries = [
        replace(entry, wave=3),
        replace(entry, variant="V1"),
        replace(entry, arm="vanilla"),
        replace(entry, run_id=entry.run_id + "_forged"),
        replace(entry, repeat_idx=1),
        replace(entry, task_id="T0034_mesh-talk"),
    ]
    calls = []
    builder_calls = []
    for forged in forged_entries:
        with pytest.raises(ValueError):
            dsh.execute_w1_plan(
                forged,
                exp_root=tmp_path,
                runner=_capture_runner(calls),
                policy_builder=lambda *a, **k: builder_calls.append((a, k)),
            )
    assert calls == []
    assert builder_calls == []

    existing = dsh.run_dir_for(entry, tmp_path, "stage25_w1_core18_dsh")
    existing.mkdir(parents=True)
    marker = existing / "old_failure.json"
    marker.write_text('{"kept": true}\n', encoding="utf-8")
    with pytest.raises(FileExistsError):
        dsh.execute_w1_plan(
            entry,
            exp_root=tmp_path,
            runner=_capture_runner(calls),
            policy_builder=lambda *a, **k: pytest.fail("builder must not run"),
        )
    assert calls == []
    assert marker.read_text(encoding="utf-8") == '{"kept": true}\n'

    exp2 = tmp_path / "exp2"
    partial_holder = {}

    def failing_runner(**kwargs):
        run_dir = dsh.run_dir_for(entry, kwargs["exp_root"], kwargs["batch_id"])
        run_dir.mkdir(parents=True)
        (run_dir / "partial.txt").write_text("failed-run-artifact", encoding="utf-8")
        partial_holder["dir"] = run_dir
        raise RuntimeError("stub failure")

    with pytest.raises(RuntimeError, match="stub failure"):
        dsh.execute_w1_plan(
            entry,
            exp_root=exp2,
            runner=failing_runner,
            policy_builder=lambda *a, **k: object(),
        )
    partial = partial_holder["dir"] / "partial.txt"
    assert partial.is_file()
    assert partial.read_text(encoding="utf-8") == "failed-run-artifact"

    second_calls = []
    with pytest.raises(FileExistsError):
        dsh.execute_w1_plan(
            entry,
            exp_root=exp2,
            runner=_capture_runner(second_calls),
            policy_builder=lambda *a, **k: object(),
        )
    assert second_calls == []
    assert partial.is_file()


def test_cli_wave4_lists_plans_and_executes_single_run(monkeypatch, capsys):
    assert dsh.main(["--wave", "4", "--variant", "W1-OPT"]) == 0
    rows = [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if line.strip()
    ]
    assert len(rows) == 18
    assert {r["variant"] for r in rows} == {"W1-OPT"}
    assert {r["wave"] for r in rows} == {4}
    assert {r["arm"] for r in rows} == {"full"}

    assert dsh.main(["--w1-core18", "--variant", "W1-UESC"]) == 0
    rows = [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if line.strip()
    ]
    assert len(rows) == 18
    assert {r["variant"] for r in rows} == {"W1-UESC"}

    assert dsh.main(["--wave", "4"]) == 0
    rows = [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if line.strip()
    ]
    assert len(rows) == 18 * len(dsh.W1_VARIANTS)
    assert {r["variant"] for r in rows} == set(dsh.W1_VARIANTS)

    for bad_argv in (
        ["--wave", "4", "--variant", "W1-NOPE"],
        ["--execute", "--wave", "4", "--task", "34", "--variant", "W1-OPT"],
        ["--execute", "--wave", "4", "--task", "T0153"],
    ):
        with pytest.raises(SystemExit):
            dsh.main(bad_argv)
    capsys.readouterr()

    seen = []

    def fake_execute_w1(entry):
        seen.append(entry)
        return "stub-result"

    monkeypatch.setattr(dsh, "execute_w1_plan", fake_execute_w1)
    monkeypatch.setattr(
        dsh,
        "execute_plan",
        lambda *a, **k: pytest.fail("wave 4 must route to execute_w1_plan"),
    )
    assert (
        dsh.main(
            ["--execute", "--wave", "4", "--task", "T0153", "--variant", "W1-OPT"]
        )
        == 0
    )
    assert len(seen) == 1
    assert seen[0].task_id.startswith("T0153")
    assert seen[0].variant == "W1-OPT"
    assert seen[0].wave == 4
    assert "W1-OPT" in seen[0].run_id
    capsys.readouterr()
