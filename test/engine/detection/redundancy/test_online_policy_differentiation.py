"""C6a behavioural regression tests for online-policy copy differentiation.

These tests pin the Stage 2.5 copy contract: the six misaligned subtype
descriptions follow the taxonomy bridge, REMIND_POST gives natural targeted
checks, and GUIDE_POST gives an actionable alternative strategy for each
low-efficiency subtype.  They are intentionally independent of the legacy
exact-message fixtures so a corrected wording change is visible as a failure
before implementation.
"""

from __future__ import annotations

import pytest

from src.engine.detection.redundancy.online_policy import (
    _SUBTYPE_DESCRIPTIONS,
    InterventionAction,
    normalize_hit_to_subtype,
    render_safe,
)


def _hit(policy_subtype: str):
    hit = normalize_hit_to_subtype(subtype_override=policy_subtype)
    assert hit is not None
    return hit


def _render(policy_subtype: str, action: InterventionAction) -> str:
    return render_safe(_hit(policy_subtype), action, ref=None, repair=False)


def test_six_misaligned_descriptions_match_bridge_taxonomy():
    descriptions = {
        code: _SUBTYPE_DESCRIPTIONS[code].casefold()
        for code in ("C.2", "D.1", "E.2", "F.2", "F.3", "F.6")
    }

    # C.2 is an already-proven-infeasible continuation, not a repeated search.
    assert "infeasible" in descriptions["C.2"]
    assert "repository search" not in descriptions["C.2"]

    # D.1 is unused output, not a repeated inspection.
    assert "recent turns never use" in descriptions["D.1"]
    assert "inspection" not in descriptions["D.1"]

    # E.2 is an explicit-constraint violation, not generic task-scope drift.
    assert "explicit constraint" in descriptions["E.2"]
    assert "user's request" in descriptions["E.2"]
    assert "requested task scope" not in descriptions["E.2"]
    assert "drifting away" not in descriptions["E.2"]

    # F.2 is same-target oversplitting, not indirect shell commands.
    assert "same-target" in descriptions["F.2"]
    assert "indirect shell" not in descriptions["F.2"]

    # F.3 is subagent overdispatch, not tiny partial reads.
    assert "subagent" in descriptions["F.3"]
    assert "directly" in descriptions["F.3"]
    assert "partial slices" not in descriptions["F.3"]

    # F.6 reports completion without verification, not repeated verification.
    assert "reporting completion" in descriptions["F.6"]
    assert "without running verification" in descriptions["F.6"]
    assert "repeating verification steps" not in descriptions["F.6"]


def test_remind_post_uses_natural_targeted_checks():
    messages = {
        code: _render(code, InterventionAction.REMIND_POST)
        for code in ("A.1", "D.1", "E.2")
    }
    for code, message in messages.items():
        folded = message.casefold()
        assert folded.startswith("keep this result"), code
        assert folded.endswith("."), code
        assert "check whether" not in folded, code
        assert "?" not in message, code
        assert "instead," not in folded, code
        assert "before continuing" not in folded, code
        assert code not in message

    d1 = messages["D.1"].casefold()
    assert "use it next" in d1
    assert "do not repeat" in d1

    e2 = messages["E.2"].casefold()
    assert "respect" in e2
    assert "explicit constraint" in e2
    assert "violating" not in e2
    assert "drifting away" not in e2
    assert "requested task scope" not in e2

    a1 = messages["A.1"].casefold()
    assert "do not repeat" in a1
    assert "read" in a1


@pytest.mark.parametrize(
    ("subtype", "actionable_fragment"),
    [
        ("F.1", "narrow"),
        ("F.2", "combine"),
        ("F.3", "directly"),
        ("F.4", "native tool"),
        ("F.6", "verify if permitted"),
    ],
)
def test_guide_post_gives_actionable_alternative(subtype, actionable_fragment):
    message = _render(subtype, InterventionAction.GUIDE_POST)
    folded = message.casefold()

    if subtype == "F.4":
        assert "reuse this output" in folded and "do not re-run" in folded
    if subtype == "F.6":
        assert "not verified" in folded
    assert "instead," not in folded
    assert "check whether" not in folded
    assert "?" not in message
    assert folded.endswith(".")
    assert actionable_fragment in folded
    assert subtype not in message
    assert "\n" not in message
    assert len(message) <= 160


def test_f6_guide_verifies_only_when_permitted_and_discloses_gap():
    message = _render("F.6", InterventionAction.GUIDE_POST)
    folded = message.casefold()

    assert "reporting completion" not in folded
    assert "verif" in folded
    assert "repeating verification" not in folded
    assert "if permitted" in folded
    assert "else" in folded
    assert "not verified" in folded
    assert "must run" not in folded
    assert "check whether" not in folded
    assert "?" not in message


def test_remind_and_guide_use_distinct_templates():
    reminder = _render("E.2", InterventionAction.REMIND_POST)
    guide = _render("F.4", InterventionAction.GUIDE_POST)

    assert reminder != guide
    assert "respect" in reminder.casefold()
    assert "check whether" not in reminder.casefold()
    assert "?" not in reminder
    assert "reuse this output" in guide.casefold()
