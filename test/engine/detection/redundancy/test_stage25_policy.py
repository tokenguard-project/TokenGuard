"""Stage 2.5 C6c: configurable governance-policy presets and digests."""

from __future__ import annotations

import pytest

from src.engine.detection.redundancy.online_policy import (
    ACTIVE_SUBTYPES,
    AblationArm,
    InterventionAction,
    RetryReleaseRule,
    STAGE2_DEFAULT_ACTIONS,
    normalize_hit_to_subtype,
)
from src.engine.detection.redundancy.online_runtime import (
    build_stage25_policy,
    policy_digest,
    stage2_policy_for_arm,
)


def _hit(policy_subtype: str):
    hit = normalize_hit_to_subtype(subtype_override=policy_subtype)
    assert hit is not None
    return hit


def test_v0_d_detect_only_keeps_v1_detection_but_no_action_on_any_fallback():
    v0 = build_stage25_policy("V0-D")
    v1 = build_stage25_policy("V1")

    assert v0.ablation_arm is AblationArm.FULL
    assert v0.ablation_arm not in {AblationArm.VANILLA, AblationArm.EMPTY_PLUGIN}
    assert (
        v0.should_run_any_detection(),
        v0.should_run_intent_detector(),
        v0.should_run_ineff_detectors(),
        v0.should_run_f6_verifier(),
        v0.should_run_f6_llm_verifier(),
    ) == (
        v1.should_run_any_detection(),
        v1.should_run_intent_detector(),
        v1.should_run_ineff_detectors(),
        v1.should_run_f6_verifier(),
        v1.should_run_f6_llm_verifier(),
    ) == (True, True, True, True, False)

    caps_cases = (
        None,
        frozenset(),
        frozenset({"prompt_context"}),
        frozenset({"pre_tool_deny", "in_flight_cancel", "prompt_context"}),
    )
    for subtype in sorted(ACTIVE_SUBTYPES):
        hit = _hit(subtype)
        for stage in ("pre", "post", "reply", "turn_end"):
            for caps in caps_cases:
                assert (
                    v0.resolve_action(hit, stage=stage, host_capabilities=caps)
                    is InterventionAction.OBSERVE_ONLY
                )
    for action in InterventionAction:
        for caps in caps_cases:
            assert (
                v0.constrain_final(action, host_capabilities=caps)
                is InterventionAction.OBSERVE_ONLY
            )


def test_v1_core_only_disables_all_three_b_knobs_but_keeps_core_actions_and_e2_floor():
    v1 = build_stage25_policy("core_only")
    assert v1.retry_release_rule is RetryReleaseRule.LEGACY_THIRD_ATTEMPT
    assert v1.balance_persistence_limit == 3
    assert v1.is_balance_enabled() is False
    assert v1.pre_intent_gate_mode == "always"
    assert v1.post_remind_cooldown_turns == 0
    assert v1.semantic_block_requires_structural_match is True
    assert v1.subtype_actions["E.2"] is InterventionAction.BLOCK_PRE

    assert (
        v1.resolve_action(
            _hit("A.1"),
            stage="pre",
            host_capabilities=frozenset({"pre_tool_deny"}),
        )
        is InterventionAction.BLOCK_PRE
    )
    assert (
        v1.resolve_action(
            _hit("E.2"),
            stage="pre",
            host_capabilities=frozenset({"pre_tool_deny"}),
        )
        is InterventionAction.BLOCK_PRE
    )
    assert (
        v1.resolve_action(
            _hit("D.1"),
            stage="post",
            host_capabilities=frozenset({"prompt_context"}),
        )
        is InterventionAction.REMIND_POST
    )


def test_v2a_only_enables_b1_and_v2b_enables_all_three():
    v2a = build_stage25_policy("V2a")
    assert v2a.retry_release_rule is RetryReleaseRule.FIRST_GENUINE_RETRY
    assert v2a.balance_persistence_limit == 2
    assert v2a.is_balance_enabled() is True
    assert v2a.pre_intent_gate_mode == "always"
    assert v2a.post_remind_cooldown_turns == 0

    v2b = build_stage25_policy("V2b")
    assert v2b.retry_release_rule is RetryReleaseRule.FIRST_GENUINE_RETRY
    assert v2b.balance_persistence_limit == 2
    assert v2b.is_balance_enabled() is True
    assert v2b.pre_intent_gate_mode == "first_or_mutating"
    assert v2b.post_remind_cooldown_turns == 2

    for variant in (v2a, v2b):
        assert variant.subtype_actions["E.2"] is InterventionAction.BLOCK_PRE
        assert variant.semantic_block_requires_structural_match is True
        assert (
            variant.resolve_action(
                _hit("E.2"),
                stage="pre",
                host_capabilities=frozenset({"pre_tool_deny"}),
            )
            is InterventionAction.BLOCK_PRE
        )


def test_b2_and_b3_can_be_disabled_independently_for_diagnosis():
    b2_off = build_stage25_policy("V2b", b2=False)
    assert b2_off.pre_intent_gate_mode == "always"
    assert b2_off.post_remind_cooldown_turns == 2
    assert b2_off.retry_release_rule is RetryReleaseRule.FIRST_GENUINE_RETRY
    assert b2_off.is_balance_enabled() is True

    b3_off = build_stage25_policy("V2b", b3=False)
    assert b3_off.pre_intent_gate_mode == "first_or_mutating"
    assert b3_off.post_remind_cooldown_turns == 0
    assert b3_off.retry_release_rule is RetryReleaseRule.FIRST_GENUINE_RETRY
    assert b3_off.is_balance_enabled() is True

    both_off = build_stage25_policy("V2b", b2=False, b3=False)
    assert both_off.pre_intent_gate_mode == "always"
    assert both_off.post_remind_cooldown_turns == 0

    b1_off = build_stage25_policy("V2b", b1=False)
    assert b1_off.retry_release_rule is RetryReleaseRule.LEGACY_THIRD_ATTEMPT
    assert b1_off.balance_persistence_limit == 3
    assert b1_off.is_balance_enabled() is False
    assert b1_off.pre_intent_gate_mode == "first_or_mutating"
    assert b1_off.post_remind_cooldown_turns == 2


def test_stage25_policy_digests_bind_variant_flags_and_balance():
    variants = {
        name: policy_digest(build_stage25_policy(name))
        for name in ("V0-D", "V1", "V2a", "V2b")
    }
    assert len(set(variants.values())) == 4
    assert policy_digest(build_stage25_policy("V2b", b2=False)) != variants["V2b"]
    assert policy_digest(build_stage25_policy("V2b", b3=False)) != variants["V2b"]
    assert policy_digest(build_stage25_policy("V2b", b1=False)) != variants["V2b"]
    assert (
        policy_digest(build_stage25_policy("V2b", b2=False, b3=False))
        != variants["V2b"]
    )
    assert variants["V0-D"] != variants["V1"]


def test_stage25_preserves_stage2_configuration_and_defaults():
    stage2 = stage2_policy_for_arm("FULL_METHOD")
    assert "stage25" not in stage2.canonical_policy_payload()
    assert stage2.ablation_arm is AblationArm.FULL
    assert stage2.retry_release_rule is RetryReleaseRule.FIRST_GENUINE_RETRY
    assert stage2.balance_persistence_limit == 2
    assert stage2.subtype_actions["E.2"] is STAGE2_DEFAULT_ACTIONS["E.2"]
    assert stage2.is_balance_enabled() is True
    v2b = build_stage25_policy("V2b")
    assert policy_digest(v2b) != policy_digest(stage2)
    assert "stage25" in v2b.canonical_policy_payload()


def test_stage25_rejects_unknown_variant_and_e2_downgrade():
    with pytest.raises(ValueError, match="invalid_stage25_variant"):
        build_stage25_policy("V9")
    with pytest.raises(ValueError, match="invalid_stage25_variant"):
        build_stage25_policy("")
    with pytest.raises(ValueError, match="e2"):
        build_stage25_policy(
            "V2b", subtype_actions={"E.2": InterventionAction.REMIND_POST}
        )
