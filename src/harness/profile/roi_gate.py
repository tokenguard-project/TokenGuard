"""Evidence and readability gate for compiled constraint entries."""

from __future__ import annotations

from dataclasses import dataclass

from src.harness.hooks.pattern_hook import FiresOn

FORM_OF_FIRES_ON: dict[str, str] = {
    "repeat_read": "F1",
    "repeat_rerun": "F2",
    "first_touch": "F4",
}

OP_OF_FORM: dict[str, set[str]] = {
    "F1": {"read"},
    "F2": {"execute"},
    "F4": {"read", "write", "execute"},
}

VERB_CEILING: dict[str, str] = {
    "F1": "deny",
    "F2": "deny",
    "F4": "annotate",
}

AMBIENT_LINE = (
    "[Token Saver] 本会话已记录 {n} 项被判定为冗余的动作；此处不逐条列出。"
    "除此之外不受任何限制。"
)


@dataclass(frozen=True)
class GateVerdict:
    """The delivery verdict and enforcement ceiling for one entry."""

    verdict: str
    reason: str
    ceiling: str | None = None


def _field(entry: object, name: str, default: object = None) -> object:
    """Read a field from either an object or a plain dictionary."""
    if isinstance(entry, dict):
        return entry.get(name, default)
    return getattr(entry, name, default)


def _nameable(display: str | None) -> str:
    """Return the shortest human-readable name for a display value."""
    if not display:
        return ""
    text = display.strip()
    if "/" in text or "\\" in text:
        return text.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    return text


def _operation_matches_form(
    form: str,
    operation: str | None,
    target: str | None,
    proven_failed_artifact_retry: bool = False,
) -> bool:
    """Keep F2 narrow while admitting proven failed artifact retries.

    The structural detector emits ``idle_loop`` for an artifact writer only
    after two failed calls have the same stable ``file:`` target and the same
    non-empty result hash.  Those writers are writes rather than shell
    executions, so retaining an execute-only F2 would silently discard the
    evidence before it could reach the constraint prompt.  The caller must carry
    that proof explicitly; a generic write (or any non-file target) remains
    outside F2.
    """
    if operation is None or operation in OP_OF_FORM[form]:
        return True
    return (
        form == "F2"
        and operation == "write"
        and isinstance(target, str)
        and target.startswith("file:")
        and proven_failed_artifact_retry
    )


def gate_entry(
    *,
    category: str,
    fires_on: FiresOn | str,
    operation: str | None,
    provenance: str,
    target: str | None,
    display: str | None,
    proven_failed_artifact_retry: bool = False,
    instruction_text: str | None = None,
    allow_named_advisory: bool = False,
) -> GateVerdict:
    """Decide whether a constraint entry may be named, ambient, or dropped."""
    del category

    form = FORM_OF_FIRES_ON.get(str(fires_on))
    if form is None:
        return GateVerdict("drop", "L0_UNKNOWN_FIRES_ON")

    if target is None or not str(target).strip():
        return GateVerdict("drop", "L0_UNRESOLVABLE_TARGET")
    if display is None or not str(display).strip():
        return GateVerdict("drop", "L0_UNNAMEABLE")

    if not _operation_matches_form(
        form,
        operation,
        target,
        proven_failed_artifact_retry,
    ):
        return GateVerdict("drop", "L1_FORM_OPERATION_MISMATCH")

    name = _nameable(display)
    if instruction_text and name and name.casefold() in instruction_text.casefold():
        return GateVerdict("drop", "L1_NAMED_BY_INSTRUCTION")

    ceiling = VERB_CEILING[form]
    if provenance == "llm":
        ceiling = "annotate"

    if fires_on in ("repeat_read", "repeat_rerun"):
        return GateVerdict("named", "L2_NAMED", ceiling)
    if allow_named_advisory:
        return GateVerdict(
            "named_advisory", "L2_NAMED_ADVISORY_FIRST_TOUCH", ceiling
        )
    return GateVerdict("ambient", "L2_AMBIENT_FIRST_TOUCH", ceiling)


def gate_all(
    entries,
    instruction_text: str | None = None,
    allow_named_advisory: bool = False,
) -> list[tuple[object, GateVerdict]]:
    """Gate entries in order, accepting both objects and dictionaries."""
    out: list[tuple[object, GateVerdict]] = []
    for entry in entries:
        out.append(
            (
                entry,
                gate_entry(
                    category=str(_field(entry, "category", "") or ""),
                    fires_on=str(_field(entry, "fires_on", "") or ""),
                    operation=_field(entry, "operation"),  # type: ignore[arg-type]
                    provenance=str(
                        _field(entry, "provenance", "structural") or "structural"
                    ),
                    target=_field(entry, "target"),  # type: ignore[arg-type]
                    display=_field(entry, "display"),  # type: ignore[arg-type]
                    proven_failed_artifact_retry=(
                        _field(entry, "proven_failed_artifact_retry", False) is True
                    ),
                    instruction_text=instruction_text,
                    allow_named_advisory=allow_named_advisory,
                ),
            )
        )
    return out


def ambient_line(n: int) -> str:
    """Render the single ambient line standing in for unnamed entries."""
    if n <= 0:
        return ""
    return AMBIENT_LINE.format(n=n)
