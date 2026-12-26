"""W1-MATURE-V28: constraint-first reminder quality gate preset."""

from __future__ import annotations

import hashlib
import json
import time
from types import SimpleNamespace

import pytest

from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.detection.redundancy import online_runtime
from src.engine.detection.redundancy.online_engine import IncrementalUnitDelta
from src.engine.detection.redundancy.online_policy import (
    AblationArm,
    InterventionAction,
    OnlinePolicyConfig,
    verified_template_set_digest,
)
from src.engine.detection.redundancy.online_runtime import (
    POLICY_REVISION,
    build_governor,
    build_stage25_policy,
    policy_digest,
    protocol_digest,
    protocol_digest_inputs,
)
from src.engine.detection.redundancy.reminder_balance import (
    CHECK_STREAK_NO_DELIVER_MESSAGE,
    EDIT_STALL_NO_DELIVER_MESSAGE,
    quality_gate_texts,
)
from src.engine.detection.redundancy.staged_levers import focused_texts
from src.engine.modeling.observation.records import TraceBundle
import test_b1_tokenguard_v3 as b1
from test_w1_mature_v2 import (
    HOST_CAPABILITIES,
    TID,
    _FinishClientStub,
    _RuntimeF6ClientDouble,
    _delivered,
    _ledger,
    _post_result,
    _prompt,
    _runtime,
    _v23_codes,
    _v2_rows,
)

V28 = "W1-MATURE-V28"
SCOPE = ("host", "run", TID, "actor-1", 0)


def _expected_v28_template_digest() -> str:
    return hashlib.sha256(
        json.dumps(
            [verified_template_set_digest(), focused_texts(), quality_gate_texts()],
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def _built_governor(
    tmp_path,
    policy: OnlinePolicyConfig,
    trace: TraceBundle,
    *,
    host: str = "host",
):
    runtime = _runtime(POLICY_REVISION, _RuntimeF6ClientDouble())
    return build_governor(
        scope=(host, "run", TID, "actor-1", 0),
        arm=AblationArm.FULL,
        context=offline_graph_context(trace),
        capabilities=HOST_CAPABILITIES,
        semantic=runtime,
        ledger=_ledger(),
        audit_path=tmp_path / "audit.jsonl",
        policy_config=policy,
    )


def _v28_post_governor(monkeypatch, tmp_path, policy: OnlinePolicyConfig):
    prompt_event = _prompt("Implement the requested change in src/app.py.")
    trace = TraceBundle(
        trace_id=TID,
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform="posix",
        calls=(),
        events=(prompt_event,),
    )
    governor = _built_governor(tmp_path, policy, trace)
    session = governor._session
    session.on_lifecycle_event(prompt_event)
    client = _FinishClientStub(json.dumps({"kind": "change"}))
    session.attach_semantics(
        SimpleNamespace(
            f6_client=client,
            deadline=lambda: time.monotonic() + 60.0,
        )
    )
    monkeypatch.setattr(
        session,
        "on_post_tool_result",
        lambda event: IncrementalUnitDelta((), (), (), 0.0),
    )
    return governor, session


def _decisions(results) -> list:
    return [decision for batch in results for decision in batch if decision is not None]


# -- 1. the preset ----------------------------------------------------------


def test_v28_builds_under_canonical_and_alias() -> None:
    canonical = build_stage25_policy(V28)
    alias = build_stage25_policy("w1_mature_v28")
    assert canonical.stage25_variant == V28
    assert alias.canonical_policy_payload() == canonical.canonical_policy_payload()
    assert policy_digest(alias) == policy_digest(canonical)
    assert canonical.staged_levers == (
        "explore,page_check,check_streak,finish,request_kind,write_check,"
        "unasked_edit,edit_stall"
    )


def test_v28_settings_and_digests() -> None:
    policy = build_stage25_policy(V28)
    v27 = build_stage25_policy("W1-MATURE-V27")

    assert policy.verified_feedback is True
    assert policy.focused_feedback is True
    assert policy.balance_quality_gate is True
    assert policy.staged_drop_low_leverage is True
    for subtype in ("F.1", "F.2", "F.4", "A.1"):
        assert policy.subtype_actions[subtype] is InterventionAction.OBSERVE_ONLY
    assert policy.balance_soft_reminder_session_cap == 0
    assert policy.governance_template_version == "gov-tpl-v28"
    assert policy.canonical_policy_payload()["governance_template_version"] == (
        "gov-tpl-v28"
    )
    assert policy.canonical_policy_payload()["v3_controls"][
        "balance_quality_gate"
    ] is True

    expected = _expected_v28_template_digest()
    assert policy.governance_template_digest == expected
    assert policy.governance_template_digest != v27.governance_template_digest
    assert policy_digest(policy) != policy_digest(v27)

    inputs = protocol_digest_inputs(policy)
    assert inputs["governance_template_digest"] == expected
    assert inputs != protocol_digest_inputs(v27)
    assert protocol_digest(
        SCOPE, capabilities=HOST_CAPABILITIES, **inputs
    ) != protocol_digest(
        SCOPE,
        capabilities=HOST_CAPABILITIES,
        **protocol_digest_inputs(v27),
    )


def test_v28_template_digest_changes_with_quality_gate_texts(monkeypatch) -> None:
    v28_before = build_stage25_policy(V28).governance_template_digest
    v27_before = build_stage25_policy("W1-MATURE-V27").governance_template_digest
    monkeypatch.setattr(
        online_runtime,
        "quality_gate_texts",
        lambda: {"OTHER_MESSAGE": "Different words."},
    )
    assert build_stage25_policy(V28).governance_template_digest != v28_before
    assert (
        build_stage25_policy("W1-MATURE-V27").governance_template_digest
        == v27_before
    )


def test_balance_quality_gate_needs_focused_feedback() -> None:
    with pytest.raises(
        ValueError, match="^balance_quality_gate_needs_focused_feedback$"
    ):
        OnlinePolicyConfig(
            balance_quality_gate=True,
            focused_feedback=False,
        )
    OnlinePolicyConfig(
        verified_feedback=True,
        focused_feedback=True,
        balance_quality_gate=True,
    )


# -- 2. frozen historical presets ------------------------------------------


@pytest.mark.parametrize(
    ("variant", "prefix"),
    [
        ("V0-V3", "0f5abb2c7df81daa"),
        ("W1-MATURE-V26", "92244e36bb49fa2d"),
        ("W1-MATURE-V27", "d2a4a5e939011191"),
    ],
)
def test_historical_policy_digests_are_frozen(variant: str, prefix: str) -> None:
    assert policy_digest(build_stage25_policy(variant)).startswith(prefix)


@pytest.mark.parametrize(
    "variant",
    [
        "V0-V3",
        "V1",
        "V2a",
        "V2b",
        "W1-MATURE-V24",
        "W1-MATURE-V25",
        "W1-MATURE-V26",
        "W1-MATURE-V27",
    ],
)
def test_balance_quality_gate_is_absent_from_historical_payloads(
    variant: str,
) -> None:
    payload = build_stage25_policy(variant).canonical_policy_payload()
    assert "balance_quality_gate" not in payload.get("v3_controls", {})


# -- 3. governor smoke ------------------------------------------------------


@pytest.mark.parametrize(
    ("variant", "blocked_fifth"),
    [(V28, False), ("W1-MATURE-V27", True)],
)
def test_v28_session_cap_does_not_block_the_fifth_reminder(
    tmp_path, variant: str, blocked_fifth: bool
) -> None:
    policy = build_stage25_policy(variant)
    specs = [
        (
            f"c{index}",
            "Read",
            {"file_path": f"/repo/file{index}.py"},
            f"md-{index}",
            None,
        )
        for index in range(1, 6)
    ]
    trace = b1._tool_trace(specs)
    governor = _built_governor(tmp_path, policy, trace, host="dsh")
    calls, events = b1._index(trace)
    governor.handle_lifecycle_event(events["prompt"])
    for index in range(1, 6):
        b1._pre(governor, (calls, events), f"c{index}")

    decisions = []
    for index, subtype in enumerate(("D.1", "E.1", "E.3", "F.3", "F.6"), 1):
        decision = governor._deliver_hit(
            b1._hit(subtype, f"c{index}"), turn_id="turn-1"
        )
        decisions.append(decision)
        if decision.payload is not None:
            governor.ack(
                decision.payload.delivery_id,
                stage="written",
                evidence_id=f"ev-c{index}",
            )

    assert all(decision.payload is not None for decision in decisions[:4])
    fifth = decisions[-1]
    if blocked_fifth:
        assert fifth.action is InterventionAction.OBSERVE_ONLY
        assert fifth.audit.reason_code == "balance_soft_reminder_session_cap"
    else:
        assert fifth.action in (
            InterventionAction.REMIND_POST,
            InterventionAction.GUIDE_POST,
        )
        assert fifth.payload is not None
        assert fifth.audit.reason_code != "balance_soft_reminder_session_cap"
    assert all(
        decision.action
        not in (InterventionAction.BLOCK_PRE, InterventionAction.CANCEL_IN_FLIGHT)
        for decision in decisions
    )


def test_v28_quality_gate_rewrites_unverified_check_streak(
    monkeypatch, tmp_path
) -> None:
    policy = build_stage25_policy(V28)
    governor, session = _v28_post_governor(monkeypatch, tmp_path, policy)
    results = [
        _post_result(
            governor,
            index=1,
            batch_id="b0",
            tool_name="Write",
            tool_input={"file_path": "/repo/src/app.py", "content": "x"},
        )
    ]
    for step in range(1, 5):
        results.append(
            _post_result(
                governor,
                index=step + 1,
                batch_id=f"b{step}",
                tool_name="pwsh",
                tool_input={"command": "ls"},
                content="ok",
            )
        )

    assert _v23_codes(results) == ["v23_check_streak"]
    sent = _delivered(results)
    assert len(sent) == 1
    message = sent[0].payload.message
    assert message == CHECK_STREAK_NO_DELIVER_MESSAGE.format(streak=4)
    assert "or deliver" not in message

    rows = _v2_rows(session, "v28_balance_quality_gate")
    assert len(rows) == 1
    row = rows[0]
    assert row["outcome"] == "rewrite"
    assert row["reason"] == "unverified_or_open_failure_no_deliver"
    assert row["lever"] == "check_streak"
    assert row["encourages_delivery"] is False
    assert row["has_verified_pass"] is False

    decisions = _decisions(results)
    assert decisions
    assert all(decision.allow_execution for decision in decisions)
    assert all(
        decision.action
        not in (InterventionAction.BLOCK_PRE, InterventionAction.CANCEL_IN_FLIGHT)
        for decision in decisions
    )


def test_v28_quality_gate_rewrites_unverified_edit_stall(
    monkeypatch, tmp_path
) -> None:
    policy = build_stage25_policy(V28)
    governor, session = _v28_post_governor(monkeypatch, tmp_path, policy)
    results = [
        _post_result(
            governor,
            index=1,
            batch_id="b0",
            tool_name="Write",
            tool_input={"file_path": "/repo/src/app.py", "content": "x"},
        )
    ]
    index = 1
    for batch in range(1, 8):
        for offset in range(2):
            index += 1
            results.append(
                _post_result(
                    governor,
                    index=index,
                    batch_id=f"b{batch}",
                    tool_name="Read",
                    tool_input={
                        "file_path": f"/repo/src/mod_{batch}_{offset}.py"
                    },
                )
            )

    assert _v23_codes(results) == ["v23_edit_stall"]
    sent = _delivered(results)
    assert len(sent) == 1
    message = sent[0].payload.message
    assert message == EDIT_STALL_NO_DELIVER_MESSAGE.format(since=7)
    assert "or deliver what works" not in message

    rows = _v2_rows(session, "v28_balance_quality_gate")
    assert len(rows) == 1
    row = rows[0]
    assert row["outcome"] == "rewrite"
    assert row["reason"] == "unverified_or_open_failure_no_deliver"
    assert row["lever"] == "edit_stall"
    assert row["encourages_delivery"] is False
    assert row["has_verified_pass"] is False

    decisions = _decisions(results)
    assert decisions
    assert all(decision.allow_execution for decision in decisions)
    assert all(
        decision.action
        not in (InterventionAction.BLOCK_PRE, InterventionAction.CANCEL_IN_FLIGHT)
        for decision in decisions
    )
