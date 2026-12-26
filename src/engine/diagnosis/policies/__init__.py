"""L1-L5 policy contracts, default matrix, and runtime policy translation.

Defines the typed contracts for the future-state L1-L5 intervention policy
engine per ``docs/specs/07-future-constraints-L1-L5.md``.

The default matrix encodes five strictness levels (L1–L5) with per-level
trigger conditions and action configurations.  These are designed to be
combined with KB query results at runtime — the level determines *how
tightly* the harness intervenes; the KB determines *which chains / spans*
are targeted.

Policy matching is pure engine logic with no DB or side effects, making it
testable and reusable by the current-state Harness, SSE, and API layers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

LevelStr = Literal["L1", "L2", "L3", "L4", "L5"]
"""User-selected intervention strictness level."""

ActionStr = Literal["observe", "alert", "pause", "block", "confirm"]
"""Action a policy can prescribe.  Ordered from least to most intrusive."""

VerdictStr = Literal["negative", "candidate", "confirmed"]
"""Redundancy verdict from the KB / redundancy judge.

* ``negative`` — the behaviour is *not* redundant (high-resource but necessary)
* ``candidate`` — possibly redundant, needs further review
* ``confirmed`` — confirmed redundant
"""


# ---------------------------------------------------------------------------
# Policy contracts (dataclasses)
# ---------------------------------------------------------------------------


@dataclass
class TriggerCondition:
    """When a policy should fire.

    Encodes the ``trigger_condition_json`` column of the
    ``intervention_policies`` table.
    """

    level: LevelStr
    pressure_min: float = 0.0
    pressure_max: float | None = None  # None → no upper bound
    required_verdicts: list[VerdictStr] = field(default_factory=list)
    min_confidence: float = 0.5

    def __post_init__(self) -> None:
        if not is_valid_level(self.level):
            raise ValueError(f"Invalid level: {self.level!r}")
        for v in self.required_verdicts:
            if v not in ("negative", "candidate", "confirmed"):
                raise ValueError(f"Invalid verdict: {v!r}")


@dataclass
class ActionConfig:
    """What a policy does when triggered.

    Encodes the ``action_config_json`` column of the
    ``intervention_policies`` table.
    """

    action: ActionStr
    message_template: str = ""
    rollback_options: list[str] = field(default_factory=list)
    inject_prompt: bool = False

    def __post_init__(self) -> None:
        if self.action not in _ACTION_SEVERITY:
            raise ValueError(f"Invalid action: {self.action!r}")


@dataclass
class RuntimePolicy:
    """Session-scoped policy configuration produced from level + KB results.

    Represents the resolved intervention posture for a single session.
    Does **not** write files, register hooks, or kill processes — those
    side effects belong to the current-state Harness guard/executor.
    """

    level: LevelStr
    actions: list[Action] = field(default_factory=list)

    @property
    def max_action(self) -> ActionStr:
        """Highest-severity action allowed at this level."""
        if not self.actions:
            return "observe"
        order: list[ActionStr] = ["observe", "alert", "pause", "block", "confirm"]
        best_idx = 0
        for a in self.actions:
            try:
                idx = order.index(a.action)
                if idx > best_idx:
                    best_idx = idx
            except ValueError:
                pass
        return order[best_idx]


@dataclass
class Action:
    """A single resolved policy action bound to a specific span / verdict.

    Produced by ``match_action`` — the message template placeholders have
    already been rendered.
    """

    action: ActionStr
    message: str
    policy_id: str
    pressure: float
    verdict: VerdictStr
    rollback_options: list[str] = field(default_factory=list)
    should_inject_prompt: bool = False


# ---------------------------------------------------------------------------
# Default L1-L5 policy matrix (pure data)
# ---------------------------------------------------------------------------
#
# Each entry maps to one InterventionPolicy row.  The matrix encodes the
# five levels per the L1-L5 matrix in
# ``docs/specs/07-future-constraints-L1-L5.md``:
#
#   L1  观察  只记录,不提醒,不干预
#   L2  轻提醒  高消耗时提醒,用户自行决定
#   L3  平衡   疑似冗余时暂停确认,不直接终止
#   L4  严格   明显异常自动阻塞
#   L5  极省   高消耗路径默认需确认或停止
#
# Key design rules:
#   - L1 must *never* produce anything above "observe".
#   - L2 must *never* produce "pause", "block", or "confirm".
#   - L5 thresholds are lower (more aggressive) than L3/L4.
#   - Non-observe actions must explicitly set ``inject_prompt=True``.
#   - ``verdict=negative`` never escalates to block/confirm/kill.

DEFAULT_POLICY_MATRIX: dict[LevelStr, list[dict]] = {
    "L1": [
        {
            "trigger": {
                "level": "L1",
                "pressure_min": 0.0,
                "pressure_max": None,
                "required_verdicts": ["negative", "candidate", "confirmed"],
                "min_confidence": 0.0,
            },
            "action": {
                "action": "observe",
                "message_template": "",
                "rollback_options": [],
                "inject_prompt": False,
            },
        },
    ],
    "L2": [
        {
            "trigger": {
                "level": "L2",
                "pressure_min": 0.5,
                "pressure_max": None,
                "required_verdicts": ["candidate", "confirmed"],
                "min_confidence": 0.5,
            },
            "action": {
                "action": "alert",
                "message_template": "当前步骤「{span}」消耗偏高,可能存在重复行为,请注意检查。",
                "rollback_options": [],
                "inject_prompt": True,
            },
        },
        # Fallback: high-resource but negative → alert
        {
            "trigger": {
                "level": "L2",
                "pressure_min": 1.5,
                "pressure_max": None,
                "required_verdicts": ["negative"],
                "min_confidence": 0.0,
            },
            "action": {
                "action": "alert",
                "message_template": "当前步骤「{span}」资源消耗偏高。",
                "rollback_options": [],
                "inject_prompt": False,
            },
        },
    ],
    "L3": [
        {
            "trigger": {
                "level": "L3",
                "pressure_min": 1.0,
                "pressure_max": None,
                "required_verdicts": ["candidate", "confirmed"],
                "min_confidence": 0.5,
            },
            "action": {
                "action": "pause",
                "message_template": "「{span}」看起来与之前的步骤重复,是否继续?(暂停确认中)",
                "rollback_options": ["continue", "skip", "replan"],
                "inject_prompt": True,
            },
        },
        # Negative + high pressure → alert only (no pause)
        {
            "trigger": {
                "level": "L3",
                "pressure_min": 1.0,
                "pressure_max": None,
                "required_verdicts": ["negative"],
                "min_confidence": 0.0,
            },
            "action": {
                "action": "alert",
                "message_template": "当前步骤「{span}」资源消耗偏高,但属于必要操作。",
                "rollback_options": [],
                "inject_prompt": False,
            },
        },
    ],
    "L4": [
        # confirmed + high pressure → block
        {
            "trigger": {
                "level": "L4",
                "pressure_min": 2.0,
                "pressure_max": None,
                "required_verdicts": ["confirmed"],
                "min_confidence": 0.7,
            },
            "action": {
                "action": "block",
                "message_template": (
                    "已自动阻塞「{span}」,该步骤确认为冗余操作。"
                    "请选择: 继续 / 跳过 / 重规划"
                ),
                "rollback_options": ["continue", "skip", "replan"],
                "inject_prompt": True,
            },
        },
        # candidate + moderate pressure → pause
        {
            "trigger": {
                "level": "L4",
                "pressure_min": 1.5,
                "pressure_max": None,
                "required_verdicts": ["candidate"],
                "min_confidence": 0.5,
            },
            "action": {
                "action": "pause",
                "message_template": "「{span}」疑似冗余且资源消耗较高,暂停等待确认。",
                "rollback_options": ["continue", "skip", "replan"],
                "inject_prompt": True,
            },
        },
        # negative at any pressure → alert only
        {
            "trigger": {
                "level": "L4",
                "pressure_min": 0.5,
                "pressure_max": None,
                "required_verdicts": ["negative"],
                "min_confidence": 0.0,
            },
            "action": {
                "action": "alert",
                "message_template": "「{span}」资源消耗偏高(必要操作)。",
                "rollback_options": [],
                "inject_prompt": False,
            },
        },
    ],
    "L5": [
        # confirmed at low pressure → block (most aggressive)
        {
            "trigger": {
                "level": "L5",
                "pressure_min": 0.5,
                "pressure_max": None,
                "required_verdicts": ["confirmed"],
                "min_confidence": 0.7,
            },
            "action": {
                "action": "block",
                "message_template": (
                    "极省模式: 「{span}」确认为冗余操作,已阻塞。"
                    "请选择: 继续 / 跳过 / 重规划(默认跳过)"
                ),
                "rollback_options": ["continue", "skip", "replan"],
                "inject_prompt": True,
            },
        },
        # candidate at low pressure → confirm (L5 is aggressive for candidate too)
        {
            "trigger": {
                "level": "L5",
                "pressure_min": 1.0,
                "pressure_max": None,
                "required_verdicts": ["candidate", "confirmed"],
                "min_confidence": 0.5,
            },
            "action": {
                "action": "confirm",
                "message_template": "极省模式: 「{span}」疑似冗余,此步骤需要您明确放行。",
                "rollback_options": ["continue", "skip", "replan"],
                "inject_prompt": True,
            },
        },
        # High resource + negative → pause at L5 level
        {
            "trigger": {
                "level": "L5",
                "pressure_min": 2.0,
                "pressure_max": None,
                "required_verdicts": ["negative"],
                "min_confidence": 0.0,
            },
            "action": {
                "action": "pause",
                "message_template": "极省模式: 「{span}」资源消耗极高,虽属必要但请确认。",
                "rollback_options": ["continue", "skip", "replan"],
                "inject_prompt": True,
            },
        },
    ],
}

# Validation helpers

_VALID_LEVELS: frozenset[str] = frozenset({"L1", "L2", "L3", "L4", "L5"})


def is_valid_level(value: str) -> bool:
    """Return True if *value* is a recognised L1-L5 level string."""
    return value in _VALID_LEVELS


def validate_level(value: str) -> LevelStr:
    """Cast *value* to :type:`LevelStr`, raising :class:`ValueError` on invalid input."""
    if not is_valid_level(value):
        raise ValueError(
            f"Invalid intervention level {value!r}; must be one of L1, L2, L3, L4, L5"
        )
    return value  # type: ignore[return-value]


_ACTION_SEVERITY: dict[ActionStr, int] = {
    "observe": 0,
    "alert": 1,
    "pause": 2,
    "block": 3,
    "confirm": 4,
}


def action_severity(action: ActionStr) -> int:
    """Return the numeric severity of *action* (0 = observe, 4 = confirm)."""
    return _ACTION_SEVERITY.get(action, 0)
