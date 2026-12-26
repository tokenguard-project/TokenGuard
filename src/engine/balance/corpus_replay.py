"""Read-only adapter from the dual-judged SWE-chat corpus to Rule ① facts.

Rule attributes come only from each raw tool action and its ordered session
history.  The dual judges provide an independent, post-hoc contribution label
for an action only when both passes assign the same binary verdict to the same
raw tool-use turn.  Candidate-window membership and any prescan fact never
become a Rule ① feature or a truth label.
"""

from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.engine.balance.replay import COMMAND_RETRY, FILE_READ, WRITE, ReplayAction
from src.engine.balance.safety import CandidateContract, SafetyState
from src.engine.balance.safety_replay import SafetyReplayAction
from src.engine.modeling.tool_action_identity import extract_tool_action

_FILE_READ_TOOLS = frozenset({"Read", "Grep", "Glob", "LS"})
_FILE_WRITE_TOOLS = frozenset({"Write", "Edit", "NotebookEdit"})
_COMMAND_TOOLS = frozenset({"Bash", "WorkspaceBash"})
_TOOL_ALIASES = {
    "read": "Read",
    "grep": "Grep",
    "glob": "Glob",
    "ls": "LS",
    "write": "Write",
    "edit": "Edit",
    "notebookedit": "NotebookEdit",
    "bash": "Bash",
    "workspacebash": "WorkspaceBash",
}


@dataclass(frozen=True)
class CorpusReplayActions:
    """Ordered raw actions plus corpus provenance and label-coverage counts."""

    actions_by_session: dict[str, tuple[ReplayAction, ...]]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class SafetyCorpusAnnotation:
    """Independent safety facts attached to one source-verified raw tool use.

    The annotation is intentionally declarative: it carries a detection-owned
    contract, independently observed safety facts, and post-hoc safety truth.
    This adapter validates the raw event/window provenance and adds a dual-judge
    label only as ``detector_truth``; it never derives safety truth from it.
    """

    action_id: str
    session_id: str
    window_id: str
    event_id: str
    contract: CandidateContract
    state: SafetyState
    truth_safe: bool | None
    independent_truth_evidence: Mapping[str, object]


@dataclass(frozen=True)
class SafetyCorpusReplayActions:
    """Second-batch replay actions plus source event provenance."""

    actions: tuple[SafetyReplayAction, ...]
    metadata: dict[str, Any]


def _open_read_only(path: str | Path) -> sqlite3.Connection:
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise ValueError(f"corpus database does not exist: {resolved}")
    connection = sqlite3.connect(
        f"file:{resolved.as_posix()}?mode=ro",
        uri=True,
    )
    connection.row_factory = sqlite3.Row
    return connection


def _one_text(connection: sqlite3.Connection, query: str, parameters: Sequence[Any]) -> str:
    rows = connection.execute(query, parameters).fetchall()
    values = {str(row[0]) for row in rows if row[0] is not None}
    if len(values) != 1:
        raise ValueError("corpus provenance is missing or ambiguous")
    return next(iter(values))


def _validate_provenance(
    candidates: sqlite3.Connection,
    judgments: sqlite3.Connection,
) -> tuple[str, str]:
    candidate_hash = _one_text(
        candidates,
        "SELECT DISTINCT dataset_hash FROM run_manifest",
        (),
    )
    judgment_hash = _one_text(
        judgments,
        "SELECT value FROM cohort_manifest WHERE key='source_dataset_hash'",
        (),
    )
    if candidate_hash != judgment_hash:
        raise ValueError("dual-judge corpus dataset hash does not match candidate database")
    return candidate_hash, _one_text(
        candidates,
        "SELECT DISTINCT run_identity_hash FROM run_manifest",
        (),
    )


def _turns(value: Any) -> set[int]:
    if not isinstance(value, str):
        return set()
    try:
        raw = json.loads(value)
    except (TypeError, ValueError):
        return set()
    if not isinstance(raw, list):
        return set()
    return {
        item
        for item in raw
        if isinstance(item, int) and not isinstance(item, bool)
    }


def _raw_trace_verified(row: Mapping[str, Any]) -> bool:
    return row.get("matches_raw_trace") in (1, True, "1")


def _paired_turn_intersections(
    rows_by_pass: Mapping[int, Sequence[Mapping[str, Any]]],
) -> Iterable[set[int]]:
    """Use the existing deliverable's greedy overlap pairing at turn granularity."""

    first = list(rows_by_pass.get(1, ()))
    second = list(rows_by_pass.get(2, ()))
    used_second: set[int] = set()
    for left in first:
        left_turns = _turns(left.get("member_turns"))
        best_index: int | None = None
        best_intersection: set[int] = set()
        for index, right in enumerate(second):
            if index in used_second:
                continue
            intersection = left_turns & _turns(right.get("member_turns"))
            if intersection and (
                best_index is None or len(intersection) > len(best_intersection)
            ):
                best_index = index
                best_intersection = intersection
        if best_index is not None:
            used_second.add(best_index)
            yield best_intersection


def _dual_consensus_labels(
    judgments: sqlite3.Connection,
    *,
    prompt_hash: str,
) -> tuple[dict[str, set[int]], dict[str, set[int]], dict[str, Any]]:
    rows = judgments.execute(
        """
        SELECT
            cohort.window_id,
            cohort.session_id,
            segment.pass_no,
            segment.status,
            segment.member_turns,
            segment.matches_raw_trace
        FROM cohort
        JOIN segment ON segment.window_id = cohort.window_id
        WHERE cohort.in_domain = 1
          AND segment.prompt_hash = ?
          AND segment.status IN ('confirmed', 'refuted')
        ORDER BY cohort.window_id, segment.status, segment.pass_no, segment.seg_index
        """,
        (prompt_hash,),
    ).fetchall()

    grouped: dict[tuple[str, str, str], dict[int, list[dict[str, Any]]]] = {}
    for raw in rows:
        row = dict(raw)
        if not _raw_trace_verified(row):
            continue
        key = (str(row["window_id"]), str(row["session_id"]), str(row["status"]))
        grouped.setdefault(key, {}).setdefault(int(row["pass_no"]), []).append(row)

    true_turns: dict[str, set[int]] = defaultdict(set)
    false_turns: dict[str, set[int]] = defaultdict(set)
    pair_counts = {"confirmed": 0, "refuted": 0}
    for (_window_id, session_id, status), by_pass in grouped.items():
        for intersection in _paired_turn_intersections(by_pass):
            pair_counts[status] += 1
            destination = true_turns if status == "confirmed" else false_turns
            destination[session_id].update(intersection)

    conflicts = {
        session_id: true_turns[session_id] & false_turns[session_id]
        for session_id in set(true_turns) | set(false_turns)
    }
    conflicts = {session_id: turns for session_id, turns in conflicts.items() if turns}
    for session_id, turns in conflicts.items():
        true_turns[session_id].difference_update(turns)
        false_turns[session_id].difference_update(turns)

    metadata = {
        "prompt_hash": prompt_hash,
        "dual_consensus_confirmed_pair_count": pair_counts["confirmed"],
        "dual_consensus_refuted_pair_count": pair_counts["refuted"],
        "dual_consensus_true_turn_count": sum(len(turns) for turns in true_turns.values()),
        "dual_consensus_false_turn_count": sum(len(turns) for turns in false_turns.values()),
        "dual_consensus_conflicting_turn_count": sum(len(turns) for turns in conflicts.values()),
    }
    return dict(true_turns), dict(false_turns), metadata


def _json_mapping(value: Any) -> dict[str, Any]:
    if not isinstance(value, str):
        return {}
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _tool_input(row: Mapping[str, Any], source: Mapping[str, Any]) -> dict[str, Any]:
    from_source = _json_mapping(source.get("tool_input_json"))
    if from_source:
        return from_source
    return _json_mapping(row.get("content"))


def _canonical_tool_name(source: Mapping[str, Any]) -> str:
    raw = source.get("tool_name")
    if not isinstance(raw, str):
        return ""
    return _TOOL_ALIASES.get(raw.strip().lower(), raw.strip())


def _file_target(tool_input: Mapping[str, Any]) -> str | None:
    for key in ("file_path", "notebook_path"):
        value = tool_input.get(key)
        if isinstance(value, str) and value:
            return value
    path = tool_input.get("path")
    pattern = tool_input.get("pattern")
    if isinstance(path, str) or isinstance(pattern, str):
        return f"{path or ''}\x00{pattern or ''}"
    return None


def _paired_result(
    events: Sequence[Mapping[str, Any]],
    start: int,
    tool_call_id: str | None,
) -> Mapping[str, Any] | None:
    for event in events[start + 1 :]:
        if event.get("turn_type") != "tool_result":
            continue
        source = _json_mapping(event.get("source_json"))
        result_id = source.get("tool_call_id")
        if tool_call_id and result_id and result_id != tool_call_id:
            continue
        return event
    return None


def _terminal_fields(result: Mapping[str, Any] | None) -> tuple[str, bool]:
    if result is None:
        return "", False
    content = result.get("content")
    failed = isinstance(content, str) and content.lstrip().startswith("<tool_use_error>")
    return ("tool_result:failed" if failed else "tool_result:completed"), True


def _truth_for_turn(
    *,
    session_id: str,
    turn: Any,
    true_turns: Mapping[str, set[int]],
    false_turns: Mapping[str, set[int]],
) -> bool | None:
    if not isinstance(turn, int) or isinstance(turn, bool):
        return None
    if turn in true_turns.get(session_id, set()):
        return True
    if turn in false_turns.get(session_id, set()):
        return False
    return None


def _actions_from_session(
    *,
    session_id: str,
    events: Sequence[Mapping[str, Any]],
    true_turns: Mapping[str, set[int]],
    false_turns: Mapping[str, set[int]],
) -> tuple[ReplayAction, ...]:
    actions: list[ReplayAction] = []
    for index, event in enumerate(events):
        if event.get("turn_type") != "tool_use":
            continue
        source = _json_mapping(event.get("source_json"))
        tool_name = _canonical_tool_name(source)
        tool_input = _tool_input(event, source)
        encoded_input = json.dumps(
            tool_input,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        identity = extract_tool_action(
            {"tool_name": tool_name, "tool_input": encoded_input}
        )
        tool_use_id = source.get("tool_call_id")
        tool_use_id = tool_use_id if isinstance(tool_use_id, str) and tool_use_id else None
        action_id = str(event.get("event_id") or f"{session_id}:{index}")

        if tool_name in _FILE_WRITE_TOOLS:
            actions.append(
                ReplayAction(
                    action_id=action_id,
                    subtype=WRITE,
                    target=_file_target(tool_input),
                    tool_use_id=tool_use_id,
                )
            )
            continue

        result = _paired_result(events, index, tool_use_id)
        terminal_event, observable = _terminal_fields(result)
        truth = _truth_for_turn(
            session_id=session_id,
            turn=event.get("turn_number"),
            true_turns=true_turns,
            false_turns=false_turns,
        )
        if tool_name in _FILE_READ_TOOLS:
            actions.append(
                ReplayAction(
                    action_id=action_id,
                    subtype=FILE_READ,
                    target=_file_target(tool_input),
                    strict_identity=identity.tool_input_hash,
                    terminal_event=terminal_event,
                    observable=observable,
                    truth_deletable=truth,
                    tool_use_id=tool_use_id,
                )
            )
        elif tool_name in _COMMAND_TOOLS:
            strict_identity = identity.action_identity
            relaxed_identity = identity.core_action_identity
            target_identity = relaxed_identity or strict_identity
            actions.append(
                ReplayAction(
                    action_id=action_id,
                    subtype=COMMAND_RETRY,
                    target=(f"command:{target_identity}" if target_identity else None),
                    strict_identity=strict_identity,
                    relaxed_identity=relaxed_identity,
                    terminal_event=terminal_event,
                    observable=observable,
                    truth_deletable=truth,
                    tool_use_id=tool_use_id,
                )
            )
    return tuple(actions)


def _session_events(
    candidates: sqlite3.Connection,
    session_ids: Sequence[str],
) -> dict[str, list[dict[str, Any]]]:
    events_by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for offset in range(0, len(session_ids), 500):
        batch = session_ids[offset : offset + 500]
        placeholders = ",".join("?" for _ in batch)
        rows = candidates.execute(
            f"""
            SELECT event_id, session_id, turn_number, transcript_line, turn_type, """
            f"""content, source_json
            FROM event
            WHERE session_id IN ({placeholders})
            ORDER BY session_id, turn_number, transcript_line, event_id
            """,
            batch,
        ).fetchall()
        for row in rows:
            events_by_session[str(row["session_id"])].append(dict(row))
    return dict(events_by_session)


def _source_event_for_safety_annotation(
    candidates: sqlite3.Connection,
    annotation: SafetyCorpusAnnotation,
) -> sqlite3.Row:
    event = candidates.execute(
        """
        SELECT event_id, session_id, turn_number, turn_type
        FROM event
        WHERE event_id = ? AND session_id = ?
        """,
        (annotation.event_id, annotation.session_id),
    ).fetchone()
    if event is None:
        raise ValueError(
            f"safety annotation {annotation.action_id} does not reference a raw event "
            f"in session {annotation.session_id}"
        )
    if event["turn_type"] != "tool_use":
        raise ValueError(
            f"safety annotation {annotation.action_id} must reference a raw tool_use event"
        )
    in_window = candidates.execute(
        """
        SELECT 1
        FROM window
        JOIN window_event ON window_event.window_id = window.window_id
        WHERE window.window_id = ?
          AND window.session_id = ?
          AND window_event.event_id = ?
        """,
        (annotation.window_id, annotation.session_id, annotation.event_id),
    ).fetchone()
    if in_window is None:
        raise ValueError(
            f"safety annotation {annotation.action_id} event is not in window "
            f"{annotation.window_id}"
        )
    return event


def actions_from_safety_corpus_annotations(
    *,
    candidates_db: str | Path,
    judgments_db: str | Path,
    prompt_hash: str,
    annotations: Sequence[SafetyCorpusAnnotation],
) -> SafetyCorpusReplayActions:
    """Build second-batch replay inputs from source-verified raw annotations.

    Safety facts and truth remain supplied by the independent annotation.  The
    corpus is used only to verify that each target tool use exists in its named
    raw window, and the dual-judge verdict is retained separately for detector
    analysis.
    """

    if not annotations:
        raise ValueError("safety corpus replay requires at least one annotation")
    action_ids = tuple(annotation.action_id for annotation in annotations)
    if any(not action_id for action_id in action_ids) or len(action_ids) != len(set(action_ids)):
        raise ValueError("safety corpus annotations require unique non-empty action IDs")

    with _open_read_only(candidates_db) as candidates, _open_read_only(judgments_db) as judgments:
        dataset_hash, run_identity_hash = _validate_provenance(candidates, judgments)
        true_turns, false_turns, metadata = _dual_consensus_labels(
            judgments,
            prompt_hash=prompt_hash,
        )
        actions: list[SafetyReplayAction] = []
        source_events: list[dict[str, object]] = []
        for annotation in annotations:
            if annotation.truth_safe is not None and not annotation.independent_truth_evidence:
                raise ValueError(
                    f"safety annotation {annotation.action_id} has resolved truth without "
                    "independent evidence"
                )
            event = _source_event_for_safety_annotation(candidates, annotation)
            detector_truth = _truth_for_turn(
                session_id=annotation.session_id,
                turn=event["turn_number"],
                true_turns=true_turns,
                false_turns=false_turns,
            )
            actions.append(
                SafetyReplayAction(
                    action_id=annotation.action_id,
                    contract=annotation.contract,
                    state=annotation.state,
                    truth_safe=annotation.truth_safe,
                    independent_truth_evidence=annotation.independent_truth_evidence,
                    detector_truth=detector_truth,
                )
            )
            source_events.append(
                {
                    "action_id": annotation.action_id,
                    "event_id": str(event["event_id"]),
                    "session_id": str(event["session_id"]),
                    "turn_number": event["turn_number"],
                    "window_id": annotation.window_id,
                }
            )

    metadata.update(
        {
            "kind": "second_batch_safety_raw_trace_replay",
            "candidate_dataset_hash": dataset_hash,
            "candidate_run_identity_hash": run_identity_hash,
            "safety_annotation_count": len(actions),
            "source_events": source_events,
            "detector_truth_source": "dual_judge_segment_consensus",
            "safety_truth_source": "independent_annotation_evidence",
            "selected_detector_truth_true_count": sum(
                action.detector_truth is True for action in actions
            ),
            "selected_detector_truth_false_count": sum(
                action.detector_truth is False for action in actions
            ),
            "selected_detector_truth_unknown_count": sum(
                action.detector_truth is None for action in actions
            ),
        }
    )
    return SafetyCorpusReplayActions(actions=tuple(actions), metadata=metadata)


def actions_from_dual_judge_corpus(
    *,
    candidates_db: str | Path,
    judgments_db: str | Path,
    prompt_hash: str,
) -> CorpusReplayActions:
    """Build Rule ① inputs from raw traces and independent dual-judge labels."""

    with _open_read_only(candidates_db) as candidates, _open_read_only(judgments_db) as judgments:
        dataset_hash, run_identity_hash = _validate_provenance(candidates, judgments)
        true_turns, false_turns, metadata = _dual_consensus_labels(
            judgments,
            prompt_hash=prompt_hash,
        )
        session_ids = sorted(set(true_turns) | set(false_turns))
        events_by_session = _session_events(candidates, session_ids)

    actions_by_session = {
        session_id: _actions_from_session(
            session_id=session_id,
            events=events_by_session.get(session_id, ()),
            true_turns=true_turns,
            false_turns=false_turns,
        )
        for session_id in session_ids
    }
    metadata.update(
        {
            "kind": "dual_judge_raw_trace_replay",
            "candidate_dataset_hash": dataset_hash,
            "candidate_run_identity_hash": run_identity_hash,
            "labelled_session_count": len(session_ids),
            "rule1_action_count": sum(len(actions) for actions in actions_by_session.values()),
        }
    )
    return CorpusReplayActions(actions_by_session=actions_by_session, metadata=metadata)
