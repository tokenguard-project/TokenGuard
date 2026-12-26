# Design context: docs/specs/08-redundancy-locator-architecture.md
#
# Each detection function is a pure function:
#   input:  list of lightweight event dicts (sorted by time)
#   output: list of detection result dicts
#
# Event shape expected (derived from agent_actions ORM rows):
#   {
#     "id": str,           # agent_action.id
#     "index": int,        # position in sequence
#     "action_type": str,  # e.g. "file_read", "file_write", "shell_command"
#     "name": str,         # tool name e.g. "Read", "Write", "Bash"
#     "target": str|None,  # file path or command
#     "status": str,       # "completed" | "failed"
#     "error_message": str|None,
#     "result_summary": str|None,
#   }

from __future__ import annotations

from typing import Any


def _is_write_action(ev: dict[str, Any]) -> bool:
    """Check if an event is a write/file-write action."""
    action_type = ev.get("action_type", "")
    name = ev.get("name", "")
    return action_type == "file_write" or "write" in name.lower() or "Write" in name


def _is_read_action(ev: dict[str, Any]) -> bool:
    """Check if an event is a read/file-read action."""
    action_type = ev.get("action_type", "")
    name = ev.get("name", "")
    return action_type == "file_read" or "read" in name.lower() or "Read" in name


def _is_analyze_action(ev: dict[str, Any]) -> bool:
    """Check if an event is a diagnostic/analyze step (read or search)."""
    action_type = ev.get("action_type", "")
    name = ev.get("name", "")
    return (
        action_type in ("file_read", "search_query")
        or "read" in name.lower()
        or "Read" in name
        or "search" in name.lower()
        or "grep" in name.lower()
        or "grep" in (ev.get("target") or "").lower()
    )


def _is_similar_tool_call(ev_a: dict[str, Any], ev_b: dict[str, Any]) -> bool:
    """Check if two events use the same tool with the same or similar target."""
    if ev_a.get("name") != ev_b.get("name"):
        return False
    target_a = ev_a.get("target") or ""
    target_b = ev_b.get("target") or ""
    # Same target, or one is a substring of the other
    return target_a == target_b or target_a in target_b or target_b in target_a


def _same_target(ev_a: dict[str, Any], ev_b: dict[str, Any]) -> bool:
    """Check if two events share the same target (file path or command)."""
    target_a = ev_a.get("target")
    target_b = ev_b.get("target")
    if not target_a or not target_b:
        return False
    return target_a.strip() == target_b.strip()


# ── Public detection functions ────────────────────────────────────────────────


def detect_verification_gap(
    events: list[dict[str, Any]],
    window: int = 50,
) -> list[dict[str, Any]]:
    """write(path=X) → [gap: no read(path=X)] → write(path=X)

    A file is written twice without an intermediate read to verify the content.
    Returns list of dicts with pattern_type, evidence_indices, description.
    """
    results: list[dict[str, Any]] = []

    for i, ev in enumerate(events):
        if not _is_write_action(ev):
            continue
        target = ev.get("target")
        if not target:
            continue

        # Look forward within window for another write to same target
        end = min(i + window, len(events))
        found_read = False

        for j in range(i + 1, end):
            later = events[j]

            # Check for intermediate read of same target
            if _is_read_action(later) and _same_target(ev, later):
                found_read = True
                break

            # If another write before any read → verification gap
            if _is_write_action(later) and _same_target(ev, later):
                gap_size = j - i
                results.append({
                    "pattern_type": "verification_gap",
                    "evidence_indices": [i, j],
                    "file": target,
                    "gap_size": gap_size,
                    "description": (
                        f"write({target}) → [{gap_size} events, no read] "
                        f"→ write({target}): file written twice without "
                        f"intermediate verification read"
                    ),
                })
                break  # found gap for this write, move to next event

            # If we found a read in between, no gap for this write event
            if found_read:
                break

    return results


def detect_blind_retry(
    events: list[dict[str, Any]],
    window: int = 5,
) -> list[dict[str, Any]]:
    """toolResult.isError=True → no analyze/read step → similar tool call

    After a tool returns an error, the agent retries without diagnosing the failure.
    Returns list of dicts with pattern_type, evidence_indices, description.
    """
    results: list[dict[str, Any]] = []

    for i, ev in enumerate(events):
        # Check if this event has an error/failure status
        status = ev.get("status", "")
        error_msg = ev.get("error_message")
        if status != "failed" and not error_msg:
            continue

        # Look at the next window events
        end = min(i + window, len(events))
        saw_analyze = False

        for j in range(i + 1, end):
            later = events[j]

            # Check for diagnostic step
            if _is_analyze_action(later):
                saw_analyze = True
                break

            # Check for similar tool call without diagnosis
            if _is_similar_tool_call(ev, later):
                if not saw_analyze:
                    results.append({
                        "pattern_type": "blind_retry",
                        "evidence_indices": [i, j],
                        "tool": ev.get("name"),
                        "error": error_msg or status,
                        "retry_gap": j - i,
                        "description": (
                            f"{ev.get('name')} failed ({_short_error(error_msg or status)}) "
                            f"→ retried {ev.get('name')} after {j - i} events "
                            f"without diagnostic step"
                        ),
                    })
                    break  # found retry for this error

    return results


def detect_post_success_verify(
    events: list[dict[str, Any]],
    window: int = 5,
) -> list[dict[str, Any]]:
    """exec(cmd, exit_code=0) → exec(same_cmd)

    Detects re-running the same successful command shortly after it already
    succeeded. This is a proactive redundant verification pattern.
    """
    results: list[dict[str, Any]] = []

    for i, ev in enumerate(events):
        status = ev.get("status", "")
        error_msg = ev.get("error_message")
        if status != "completed" or error_msg:
            continue

        end = min(i + window, len(events))
        for j in range(i + 1, end):
            later = events[j]
            if later.get("status") != "completed":
                continue
            if not _is_similar_tool_call(ev, later):
                continue

            command = ev.get("target") or ev.get("name") or "unknown"
            results.append({
                "pattern_type": "post_success_verify",
                "evidence_indices": [i, j],
                "command": command,
                "rerun_gap": j - i,
                "description": (
                    f"{command} succeeded → rerun after {j - i} events "
                    "without an intervening need signal"
                ),
            })
            break

    return results


def _short_error(msg: str, max_len: int = 60) -> str:
    if len(msg) <= max_len:
        return msg
    return msg[:max_len] + "..."
