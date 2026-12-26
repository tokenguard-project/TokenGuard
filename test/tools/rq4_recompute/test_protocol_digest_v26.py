"""V26 carries its own governance template digest; the runner's metadata and the
strict recompute must derive the protocol digest the way the governors do."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from src.engine.agent_adapters.dsh import DSH_NATIVE_CAPABILITIES
from src.engine.detection.redundancy.online_runtime import (
    GOVERNANCE_PROMPT_VERSION,
    build_stage25_policy,
    protocol_digest,
    protocol_digest_inputs,
)

ROOT = Path(__file__).resolve().parents[3]
DRILL_PATH = ROOT / "tools" / "rq4-recompute" / "offline_recompute_drill.py"
RUNNER_PATH = ROOT / "tools" / "rq4-runner" / "stage25_dev_dsh.py"
CAPS = DSH_NATIVE_CAPABILITIES - {"in_flight_cancel"}
SCOPE = ("dsh", "run-v26", "sess-1", "main", 0)
SUB = ("dsh", "run-v26", "sub-sess", "sub-actor", 0)


def _drill():
    spec = importlib.util.spec_from_file_location("drill_v26_digest", DRILL_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _runner():
    if "stage25_dev_dsh" in sys.modules:
        return sys.modules["stage25_dev_dsh"]
    spec = importlib.util.spec_from_file_location("stage25_dev_dsh", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("preset", ["V0-V3", "W1-MATURE-V24", "W1-MATURE-V25"])
def test_older_presets_keep_the_default_protocol_digest(preset: str) -> None:
    policy = build_stage25_policy(preset, enable_f6_online_llm=False)
    assert protocol_digest(SCOPE, capabilities=CAPS, **protocol_digest_inputs(policy)) == (
        protocol_digest(SCOPE, capabilities=CAPS)
    )


def test_v26_protocol_digest_uses_its_template_digest() -> None:
    policy = build_stage25_policy("W1-MATURE-V26", enable_f6_online_llm=False)
    inputs = protocol_digest_inputs(policy)
    assert inputs["governance_template_digest"] == policy.governance_template_digest
    v26 = protocol_digest(SCOPE, capabilities=CAPS, **inputs)
    assert v26 != protocol_digest(SCOPE, capabilities=CAPS)
    assert v26 == protocol_digest(
        SCOPE, capabilities=CAPS, governance_template_digest=policy.governance_template_digest
    )


def test_strict_audit_check_accepts_v26_rows_only_with_recorded_inputs() -> None:
    drill = _drill()
    policy = build_stage25_policy("W1-MATURE-V26", enable_f6_online_llm=False)
    inputs = protocol_digest_inputs(policy)
    root_proto = protocol_digest(SCOPE, capabilities=CAPS, **inputs)
    sub_proto = protocol_digest(SUB, capabilities=CAPS, **inputs)
    meta = {
        "protocol_digest": root_proto,
        "protocol_digest_inputs": inputs,
        "policy_digest": "b" * 64,
        "config_digest_by_scope": {"dsh/run-v26/sub-sess/sub-actor/0": "c" * 64},
    }
    rows = [{"protocol_digest": root_proto, "policy_digest": "b" * 64},
            {"protocol_digest": sub_proto, "policy_digest": "b" * 64}]
    drill._verify_denied_and_audit_integrity(meta=meta, denied_rows=[], audit_rows=rows)

    legacy = {k: v for k, v in meta.items() if k != "protocol_digest_inputs"}
    with pytest.raises(ValueError, match="audit_digest_mismatch: protocol_digest at row 1"):
        drill._verify_denied_and_audit_integrity(meta=legacy, denied_rows=[], audit_rows=rows)


_V27_V28_CASES = (
    ("W1-MATURE-V26", "gov-tpl-v26"),
    ("W1-MATURE-V27", "gov-tpl-v27"),
    ("W1-MATURE-V28", "gov-tpl-v28"),
    ("W1-MATURE-V29", "gov-tpl-v29"),
)


@pytest.mark.parametrize("preset,gov_version", _V27_V28_CASES)
def test_v27_v28_protocol_digest_and_audit_integrity(
    preset: str, gov_version: str
) -> None:
    drill = _drill()
    policy = build_stage25_policy(preset, enable_f6_online_llm=False)
    inputs = protocol_digest_inputs(policy)
    assert policy.governance_template_version == gov_version
    assert inputs["governance_template_digest"] == policy.governance_template_digest
    assert inputs["governance_prompt_version"] == GOVERNANCE_PROMPT_VERSION

    proto = protocol_digest(SCOPE, capabilities=CAPS, **inputs)
    assert proto == protocol_digest(
        SCOPE,
        capabilities=CAPS,
        governance_prompt_version=GOVERNANCE_PROMPT_VERSION,
        governance_template_digest=policy.governance_template_digest,
    )
    default = protocol_digest(SCOPE, capabilities=CAPS)
    assert proto != default

    others = {
        protocol_digest(
            SCOPE,
            capabilities=CAPS,
            **protocol_digest_inputs(build_stage25_policy(p, enable_f6_online_llm=False)),
        )
        for p, _ in _V27_V28_CASES
        if p != preset
    }
    assert proto not in others
    assert default not in others

    root_proto = proto
    sub_proto = protocol_digest(SUB, capabilities=CAPS, **inputs)
    meta = {
        "protocol_digest": root_proto,
        "protocol_digest_inputs": inputs,
        "policy_digest": "b" * 64,
        "config_digest_by_scope": {"dsh/run-v26/sub-sess/sub-actor/0": "c" * 64},
    }
    rows = [{"protocol_digest": root_proto, "policy_digest": "b" * 64},
            {"protocol_digest": sub_proto, "policy_digest": "b" * 64}]
    drill._verify_denied_and_audit_integrity(meta=meta, denied_rows=[], audit_rows=rows)

    legacy = {k: v for k, v in meta.items() if k != "protocol_digest_inputs"}
    with pytest.raises(ValueError, match="audit_digest_mismatch: protocol_digest at row 1"):
        drill._verify_denied_and_audit_integrity(meta=legacy, denied_rows=[], audit_rows=rows)

    mismatched = dict(meta)
    mismatched["protocol_digest_inputs"] = {
        "governance_prompt_version": gov_version,
        "governance_template_digest": "0" * 64,
    }
    with pytest.raises(ValueError, match="audit_digest_mismatch: protocol_digest at row 1"):
        drill._verify_denied_and_audit_integrity(
            meta=mismatched, denied_rows=[], audit_rows=rows
        )


def test_v28_preset_registered_in_runner() -> None:
    assert "W1-MATURE-V28" in _runner().V3_VARIANTS


def test_v29_preset_registered_in_runner() -> None:
    assert "W1-MATURE-V29" in _runner().V3_VARIANTS
