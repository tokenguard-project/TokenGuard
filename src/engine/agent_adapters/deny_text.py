"""The single source of deny/cancel copy for every enforcement carrier.

Every enforcement carrier — hook evaluators, supervised execution routes,
and supervised execution servers — renders its rejection text through
:func:`render_deny_text`, so a denied or cancelled call always reads the
same way. Every text carries the same four elements, in this order:

1. Name the concrete target (backtick-quoted, head/tail-truncated when long).
2. State the fact (already read / already succeeded / cancelled mid-run…).
3. Say this is an intentional harness rejection — not a command, tool, or
   environment failure — and must not be troubleshot or retried.
4. Point back at what is already known and say to continue from it.

No text may attribute the rejection to the user (pinned by
``test_deny_text.py``): the harness decided, and saying "the user cancelled"
reads as a spurious external interruption.
"""

from __future__ import annotations

from typing import Literal

DenyKind = Literal[
    "repeat_read",
    "repeat_rerun",
    "first_touch",
    "confirmed_cancel",
    "confirmed_kill",
]

DENY_TARGET_MAX = 240
DENY_TARGET_HEAD = 120
DENY_TARGET_TAIL = 100

_UNNAMED_TARGET = "刚才那条动作"

_TEXTS: dict[str, str] = {
    "repeat_read": (
        "{target} 本会话已读取过且此后没有被写入，重复读取不会得到新的信息。"
        "这是省耗 harness 的有意拒绝，不是文件或工具故障，不要排查、不要重试。"
        "请直接使用已读到的内容继续。"
    ),
    "repeat_rerun": (
        "{target} 本会话已执行过并成功，再执行一次不会得到新的信息。"
        "这是省耗 harness 的有意拒绝，不是命令本身的问题，不要排查、不要重试。"
        "请复用那次的结果继续{pointer}。"
    ),
    "first_touch": (
        "{target} 已被判定为与当前任务无关，本次不执行。"
        "这是省耗 harness 的有意拒绝，不是工具故障，不要重试。"
        "请回到原计划的下一步。"
    ),
    "confirmed_cancel": (
        "{target} 刚刚在本会话中执行过，那次执行已被中止、没有产生结果。"
        "再执行一次同样的命令不会得到新的信息。"
        "这不是命令本身的问题，不要排查、不要重试。"
        "请基于已有内容继续；如果你需要的是别的信息，请改用不同的命令。"
    ),
    "confirmed_kill": (
        "{target} 刚刚在本会话中执行过并被终止。"
        "再执行一次同样的命令不会得到新的信息。"
        "这不是命令本身的问题，不要排查、不要重试。"
        "请基于已有内容继续；如果你需要的是别的信息，请改用不同的命令。"
    ),
}


class DenyTextContractError(ValueError):
    code: str

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        message = code if not detail else f"{code}: {detail}"
        super().__init__(message)


# The one category -> mechanic table.  The mechanic names the planning deny
# kind and the hook's fires_on for that category; a redundancy kind never
# changes it (wording and matching stay per category).
_FIRES_ON_BY_CATEGORY: dict[str, DenyKind] = {
    "irrelevant_read": "repeat_read",
    "idle_loop": "repeat_rerun",
    "goal_inflation": "first_touch",
}


def fires_on_for(category: str, kind: str | None = None) -> DenyKind:
    """The mechanic for *category*; *kind* is only checked against it.

    A known kind must belong to *category*, and an unknown one is refused,
    but the returned value is always the category's own mechanic -- one of
    ``repeat_read``/``repeat_rerun``/``first_touch``.
    """
    mechanic = _FIRES_ON_BY_CATEGORY.get(category) if isinstance(category, str) else None
    if mechanic is None:
        raise DenyTextContractError(
            "UNKNOWN_FIRES_ON_CATEGORY",
            f"category {category!r} not in {sorted(_FIRES_ON_BY_CATEGORY)}",
        )
    if kind is not None:
        from src.engine.detection.redundancy.kinds import (  # noqa: PLC0415
            RedundancyKindError,
            validate_kind,
        )

        try:
            validate_kind(kind, category)
        except RedundancyKindError as exc:
            raise DenyTextContractError(exc.code, str(exc)) from None
    return mechanic


def format_target(target_display: str | None) -> str:
    """Render the target as a backtick-quoted name, truncating long ones."""
    name = (target_display or "").strip() or _UNNAMED_TARGET
    name = " ".join(name.split())
    if len(name) > DENY_TARGET_MAX:
        name = (
            name[:DENY_TARGET_HEAD]
            + "……"
            + name[-DENY_TARGET_TAIL:]
        )
    return f"`{name}`"


def render_deny_text(
    kind: DenyKind,
    *,
    target_display: str | None,
    replacement_ref: str | None = None,
) -> str:
    """Render the deny/cancel text for *kind*, naming *target_display*."""
    if not (isinstance(kind, str) and kind in _TEXTS):
        raise DenyTextContractError(
            "UNKNOWN_DENY_KIND",
            f"unknown deny kind {kind!r}; expected one of {sorted(_TEXTS)}",
        )
    template = _TEXTS[kind]
    pointer = f"（结果见 {replacement_ref}）" if replacement_ref else ""
    return template.format(target=format_target(target_display), pointer=pointer)
