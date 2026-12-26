"""Deterministic recall of pre-failure windows from a local AgentRx dataset.

The dataset is a failure corpus: every annotated trajectory carries a root
cause that points at one step. This script recalls, for each of those
trajectories, the window from the first step through the root-cause step, and
records redundancy-suggestive signals over every step of every trajectory.

It recalls; it does not judge. No table records whether anything is redundant.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import statistics
import struct
import sys
import tempfile
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROFILE_VERSION = "agentrx-profile-v1"
MANIFEST_VERSION = "agentrx-stage-manifest-v1"
BUNDLE_SCHEMA_VERSION = "agentrx-bundle-schema-v1"
BUNDLE_MANIFEST_VERSION = "agentrx-bundle-manifest-v1"
CONTENT_HASH_VERSION = "agentrx-content-hash-v1"
RULES_SCHEMA_VERSION = "agentrx-rules-v1"
NORMALIZATION_VERSION = "nfkc-casefold-collapse-v1"
WINDOW_POLICY_VERSION = "agentrx-window-policy-v1"
CODE_VERSION = "agentrx-miner-v1"
# The AgentRx dataset card's own terms, carried into every bundle we hand on.
SOURCE_LICENSE = "CC-BY-4.0"
RULES_PATH = Path(__file__).with_name("rules.v1.json")
BUNDLE_NAME = "candidates.sqlite"
STAGES = ("profile", "recall", "verify")
# A stage records the hashes it knows; a downstream stage requires every value
# it needs to be present and identical.
GUARD_FIELDS = (
    "dataset_hash",
    "implementation_hash",
    "rules_hash",
    "schema_hash",
    "window_hash",
)
# The dataset ships no token counts, so windows carry a declared proxy instead.
# It is descriptive only: no rule reads it, and no claim about token limits
# should rest on it when the corpus states its own exhaustion markers.
CHARS_PER_APPROX_TOKEN = 4

SPLITS = ("magentic_one", "tau_retail")
# (relative_path, file_role, split). Pinned: a missing or extra file is fatal.
DATASET_FILES = (
    ("magentic_dataset.jsonl", "trajectories", "magentic_one"),
    ("magentic_one.jsonl", "annotations", "magentic_one"),
    ("tau_retail.jsonl", "annotations", "tau_retail"),
    ("tau_retail_dataset.jsonl", "trajectories", "tau_retail"),
)
# tau annotations identify a trajectory as "2"; the trajectory file calls the
# same trace "tau_retail_2". Joining on the raw value matches nothing.
TAU_ANNOTATION_ID_PREFIX = "tau_retail_"

# Roles are stored raw and additionally classified. An unrecognized shape is
# fatal rather than bucketed, so a dataset revision cannot pass silently.
PLAIN_ROLE_KINDS = {
    "Assistant": "agent_response",
    "ComputerTerminal": "agent_response",
    "FileSurfer": "agent_response",
    "WebSurfer": "agent_response",
    "assistant": "assistant",
    "human": "human",
    "system": "system",
    "tool": "tool",
    "user": "user",
}
QUALIFIED_ROLE_BASE = "Orchestrator"
QUALIFIED_ROLE_KINDS = {
    "termination condition": "orchestrator_termination",
    "thought": "orchestrator_thought",
}
DELEGATION_QUALIFIER_PREFIX = "->"
ROLE_KINDS = (
    "agent_response",
    "assistant",
    "human",
    "orchestrator_delegation",
    "orchestrator_termination",
    "orchestrator_thought",
    "system",
    "tool",
    "user",
)

# Vocabulary repair for the dataset's own labels. Casefolding already merges
# "Intent not supported" with "Intent Not Supported"; the alias below merges
# the one pair that differs by wording. Raw values are always stored beside
# the canonical ones.
CATEGORY_ALIASES = {"instruction/plan adherence failure": "instruction adherence failure"}
AGENT_ALIASES = {"Websurfer": "WebSurfer"}

LEDGER_MARKER = "Updated Ledger:"
# Terminal-state classification for trajectories the dataset did not annotate.
# There is deliberately no success state: the corpus ships no correctness label.
TERMINAL_STATES = (
    "annotated_failure",
    "final_answer",
    "max_rounds_reached",
    "max_time_reached",
    "no_terminal_marker",
)
TERMINAL_MARKERS = (
    ("max time", "reached", "max_time_reached"),
    ("max rounds", "reached", "max_rounds_reached"),
)
FINAL_ANSWER_MARKER = "final answer"
TERMINAL_SCAN_STEPS = 3


class ProfileError(RuntimeError):
    """A concise, safe-to-report input or output problem."""


# --------------------------------------------------------------------------
# Canonical encoding, hashing and atomic writes
# --------------------------------------------------------------------------


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _length_prefixed(value: bytes) -> bytes:
    return struct.pack(">Q", len(value)) + value


def canonical_hash(*fields: Any) -> str:
    """Hash scalar fields with unambiguous canonical JSON length prefixes."""
    digest = hashlib.sha256()
    for field in fields:
        if field is not None and not isinstance(field, (str, int, float, bool)):
            raise TypeError("canonical hash fields must be JSON scalars")
        encoded = json.dumps(
            field,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        digest.update(struct.pack(">Q", len(encoded)))
        digest.update(encoded)
    return digest.hexdigest()


def stream_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    encoded = _canonical_json(payload)
    file_descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(file_descriptor, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except OSError:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def normalize_text(value: str) -> str:
    """NFKC-normalize, casefold, and collapse Unicode whitespace."""
    if not isinstance(value, str):
        raise TypeError("text must be a string")
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def approx_tokens(chars: int) -> int:
    """Declared proxy for the token counts this dataset does not record."""
    if chars <= 0:
        return 0
    return -(-chars // CHARS_PER_APPROX_TOKEN)


def _sql_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _text_key(value: str) -> bytes:
    return value.encode("utf-8")


# --------------------------------------------------------------------------
# Reading the dataset
# --------------------------------------------------------------------------


def _read_jsonl(path: Path) -> tuple[list[tuple[int, str, dict[str, Any]]], bool]:
    """Read one JSONL file; a malformed line is fatal, not skipped."""
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise ProfileError(f"cannot read {path.name}") from error
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ProfileError(f"{path.name} is not valid UTF-8") from error
    records: list[tuple[int, str, dict[str, Any]]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise ProfileError(f"{path.name} line {number} is not valid JSON") from error
        if not isinstance(value, dict):
            raise ProfileError(f"{path.name} line {number} is not a JSON object")
        records.append((number, line, value))
    return records, text.endswith("\n")


def dataset_files(dataset_dir: Path) -> list[dict[str, Any]]:
    """Fingerprint the four pinned input files."""
    dataset_dir = Path(dataset_dir)
    files: list[dict[str, Any]] = []
    for relative_path, file_role, split in DATASET_FILES:
        path = dataset_dir / relative_path
        if not path.is_file():
            raise ProfileError(f"dataset file is missing: {relative_path}")
        records, trailing_newline = _read_jsonl(path)
        files.append(
            {
                "byte_size": path.stat().st_size,
                "file_role": file_role,
                "record_count": len(records),
                "relative_path": relative_path,
                "sha256": stream_sha256(path),
                "split": split,
                "trailing_newline": 1 if trailing_newline else 0,
            }
        )
    return files


def dataset_hash(files: list[dict[str, Any]]) -> str:
    digest_fields: list[Any] = ["agentrx-dataset-hash-v1"]
    for entry in sorted(files, key=lambda item: _text_key(item["relative_path"])):
        digest_fields.extend((entry["relative_path"], entry["byte_size"], entry["sha256"]))
    return canonical_hash(*digest_fields)


def _field_paths(value: Any, prefix: str, into: set[str]) -> None:
    if isinstance(value, dict):
        for key in value:
            path = f"{prefix}.{key}" if prefix else str(key)
            into.add(path)
            _field_paths(value[key], path, into)
    elif isinstance(value, list):
        for item in value:
            _field_paths(item, f"{prefix}[]", into)


def observed_schema(dataset_dir: Path) -> dict[str, list[str]]:
    """Map each input file to the JSON field paths it actually contains."""
    schema: dict[str, list[str]] = {}
    for relative_path, _, _ in DATASET_FILES:
        records, _ = _read_jsonl(Path(dataset_dir) / relative_path)
        paths: set[str] = set()
        for _, _, value in records:
            _field_paths(value, "", paths)
        schema[relative_path] = sorted(paths)
    return schema


def schema_hash(schema: dict[str, list[str]]) -> str:
    return canonical_hash(
        "agentrx-schema-hash-v1", _canonical_json(schema).decode("utf-8")
    )


# --------------------------------------------------------------------------
# Parsing steps, roles and embedded structure
# --------------------------------------------------------------------------


def parse_role(role: Any) -> tuple[str, str | None, str]:
    """Split a raw role into (role_base, role_target, role_kind)."""
    if not isinstance(role, str) or not role.strip():
        raise ProfileError("step role must be a nonempty string")
    if role.endswith(")") and "(" in role:
        opening = role.index("(")
        base = role[:opening].strip()
        qualifier = role[opening + 1 : -1].strip()
        if base != QUALIFIED_ROLE_BASE:
            raise ProfileError(f"unknown qualified role: {role}")
        if qualifier.startswith(DELEGATION_QUALIFIER_PREFIX):
            target = qualifier[len(DELEGATION_QUALIFIER_PREFIX) :].strip()
            if not target:
                raise ProfileError(f"delegation role names no target: {role}")
            return base, target, "orchestrator_delegation"
        kind = QUALIFIED_ROLE_KINDS.get(qualifier)
        if kind is None:
            raise ProfileError(f"unknown role qualifier: {role}")
        return base, None, kind
    kind = PLAIN_ROLE_KINDS.get(role)
    if kind is None:
        raise ProfileError(f"unknown role: {role}")
    return role, None, kind


def parse_tool_calls(content: str) -> tuple[str | None, int | None, str | None]:
    """Recover a serialized tool-call list from an assistant step.

    Returns (stored JSON, call count, repeat key). The repeat key drops the
    per-call ``id``, which is unique to every invocation: keying on it would
    make two identical calls look different.
    """
    try:
        value = json.loads(content)
    except (json.JSONDecodeError, ValueError):
        return None, None, None
    if not isinstance(value, list) or not value:
        return None, None, None
    signature: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            return None, None, None
        function = item.get("function")
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            return None, None, None
        signature.append(
            {"arguments": function.get("arguments"), "name": function["name"]}
        )
    return (
        _canonical_json(value).decode("utf-8"),
        len(value),
        _canonical_json(signature).decode("utf-8"),
    )


def parse_ledger(content: str) -> str | None:
    """Recover the orchestrator's ``Updated Ledger`` JSON, if it parses.

    Free text follows the object, so the decoder is asked for one value rather
    than for the whole remainder. A step that does not parse is not an error:
    the ledger is prose-embedded, and the miner records how often that happens.
    """
    position = content.find(LEDGER_MARKER)
    if position < 0:
        return None
    brace = content.find("{", position + len(LEDGER_MARKER))
    if brace < 0:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(content[brace:])
    except ValueError:
        return None
    if not isinstance(value, dict):
        return None
    return _canonical_json(value).decode("utf-8")


def ledger_flag(ledger_json: str, field: str, expected: bool) -> str | None:
    """Return the ledger's stated reason when a self-report flag matches."""
    value = json.loads(ledger_json)
    entry = value.get(field)
    if not isinstance(entry, dict):
        return None
    if entry.get("answer") is not expected:
        return None
    reason = entry.get("reason")
    return reason if isinstance(reason, str) else ""


def _is_json(content: str) -> bool:
    try:
        json.loads(content)
    except (json.JSONDecodeError, ValueError):
        return False
    return True


def _parse_steps(record: dict[str, Any], trajectory_id: str, split: str) -> list[dict[str, Any]]:
    steps = record.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ProfileError(f"{trajectory_id} records no steps")
    events: list[dict[str, Any]] = []
    for position, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            raise ProfileError(f"{trajectory_id} step {position} is not an object")
        if step.get("index") != position:
            raise ProfileError(
                f"{trajectory_id} step {position} index is not its array position"
            )
        substeps = step.get("substeps")
        if not isinstance(substeps, list) or len(substeps) != 1:
            raise ProfileError(f"{trajectory_id} step {position} has {len(substeps or [])} substeps")
        substep = substeps[0]
        if not isinstance(substep, dict):
            raise ProfileError(f"{trajectory_id} step {position} substep is not an object")
        content = substep.get("content")
        if not isinstance(content, str):
            raise ProfileError(f"{trajectory_id} step {position} has no string content")
        sub_index = substep.get("sub_index")
        if not isinstance(sub_index, int) or isinstance(sub_index, bool):
            raise ProfileError(f"{trajectory_id} step {position} has no integer sub_index")
        role_base, role_target, role_kind = parse_role(substep.get("role"))
        tool_call_json, tool_call_count, tool_call_key = (None, None, None)
        if role_kind == "assistant":
            tool_call_json, tool_call_count, tool_call_key = parse_tool_calls(content)
        ledger_json = parse_ledger(content) if role_kind == "orchestrator_thought" else None
        events.append(
            {
                "content": content,
                "content_chars": len(content),
                "event_id": f"{trajectory_id}#{position}",
                "json_parseable": 1 if _is_json(content) else 0,
                "ledger_json": ledger_json,
                "normalized": normalize_text(content),
                "role": substep["role"],
                "role_base": role_base,
                "role_kind": role_kind,
                "role_target": role_target,
                "source_json": _canonical_json(step).decode("utf-8"),
                "split": split,
                "step_index": position,
                "sub_index": sub_index,
                "tool_call_count": tool_call_count,
                "tool_call_json": tool_call_json,
                "tool_call_key": tool_call_key,
                "trajectory_id": trajectory_id,
            }
        )
    return events


def _canonical_id(value: Any) -> str:
    if isinstance(value, str):
        return value
    return _canonical_json(value).decode("utf-8")


def _required_text(record: dict[str, Any], field: str, where: str) -> str:
    value = record.get(field)
    if not isinstance(value, str):
        raise ProfileError(f"{where} has no string {field}")
    return value


def _parse_annotation(
    record: dict[str, Any], source_file: str, source_line: int, split: str
) -> dict[str, Any]:
    raw_id = _canonical_id(record.get("trajectory_id"))
    where = f"{source_file} line {source_line}"
    failures = record.get("failures")
    if not isinstance(failures, list) or not failures:
        raise ProfileError(f"{where} records no failures")
    root_cause = record.get("root_cause")
    if not isinstance(root_cause, dict):
        raise ProfileError(f"{where} records no root_cause")
    root_id = _canonical_id(root_cause.get("failure_id"))
    if root_id != _canonical_id(record.get("root_cause_failure_id")):
        raise ProfileError(f"{where} root_cause_failure_id disagrees with root_cause")
    root_reason = _required_text(root_cause, "reason_for_root_cause", where)
    if root_reason != record.get("root_cause_reason"):
        raise ProfileError(f"{where} root_cause_reason disagrees with root_cause")
    if record.get("num_failures") != len(failures):
        raise ProfileError(f"{where} num_failures disagrees with failures")

    parsed: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, failure in enumerate(failures):
        if not isinstance(failure, dict):
            raise ProfileError(f"{where} failure {index} is not an object")
        failure_id = _canonical_id(failure.get("failure_id"))
        if failure_id in seen:
            raise ProfileError(f"{where} repeats failure_id {failure_id}")
        seen.add(failure_id)
        step_number = failure.get("step_number")
        if not isinstance(step_number, int) or isinstance(step_number, bool):
            raise ProfileError(f"{where} failure {failure_id} has no integer step_number")
        category_raw = _required_text(failure, "failure_category", where)
        agent_raw = _required_text(failure, "failed_agent", where)
        normalized_category = normalize_text(category_raw)
        parsed.append(
            {
                "category_reason": _required_text(failure, "category_reason", where),
                "failed_agent": AGENT_ALIASES.get(agent_raw, agent_raw),
                "failed_agent_raw": agent_raw,
                "failure_category": CATEGORY_ALIASES.get(
                    normalized_category, normalized_category
                ),
                "failure_category_raw": category_raw,
                "failure_id": failure_id,
                "failure_index": index,
                "is_root_cause": 1 if failure_id == root_id else 0,
                "source_json": _canonical_json(failure).decode("utf-8"),
                "step_index": step_number,
                "step_reason": _required_text(failure, "step_reason", where),
            }
        )
    if root_id not in seen:
        raise ProfileError(f"{where} root_cause_failure_id names no failure")
    root_step = next(item["step_index"] for item in parsed if item["is_root_cause"])

    trimmed = {key: value for key, value in record.items() if key != "failures"}
    return {
        "annotation_json": _canonical_json(trimmed).decode("utf-8"),
        "failure_count": len(parsed),
        "failure_summary": _required_text(record, "failure_summary", where),
        "failures": parsed,
        "record_json": None,
        "root_cause_failure_id": root_id,
        "root_cause_reason": root_reason,
        "root_cause_step": root_step,
        "source_file": source_file,
        "source_line": source_line,
        "split": split,
        "trajectory_id": (
            TAU_ANNOTATION_ID_PREFIX + raw_id if split == "tau_retail" else raw_id
        ),
        "trajectory_id_raw": raw_id,
    }


def _terminal_state(events: list[dict[str, Any]]) -> str:
    for event in events[-TERMINAL_SCAN_STEPS:]:
        text = event["normalized"]
        for prefix, marker, state in TERMINAL_MARKERS:
            if text.startswith(prefix) and marker in text:
                return state
    for event in events[-TERMINAL_SCAN_STEPS:]:
        if FINAL_ANSWER_MARKER in event["normalized"]:
            return "final_answer"
    return "no_terminal_marker"


def load_dataset(dataset_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load, validate and join every trajectory with its annotation, if any.

    Returns (trajectories, source records). An annotation without a trajectory
    is fatal; a trajectory without an annotation is expected and kept.
    """
    dataset_dir = Path(dataset_dir)
    source_records: list[dict[str, Any]] = []
    annotations: dict[str, dict[str, Any]] = {}
    trajectories: list[dict[str, Any]] = []

    for relative_path, file_role, split in DATASET_FILES:
        records, _ = _read_jsonl(dataset_dir / relative_path)
        for line, raw, record in records:
            if file_role == "annotations":
                parsed = _parse_annotation(record, relative_path, line, split)
                if parsed["trajectory_id"] in annotations:
                    raise ProfileError(
                        f"{relative_path} repeats trajectory {parsed['trajectory_id']}"
                    )
                annotations[parsed["trajectory_id"]] = parsed
                canonical_id = parsed["trajectory_id"]
                raw_id = parsed["trajectory_id_raw"]
            else:
                canonical_id = _canonical_id(record.get("trajectory_id"))
                raw_id = canonical_id
                trajectories.append(
                    {
                        "record": record,
                        "source_file": relative_path,
                        "source_line": line,
                        "split": split,
                        "trajectory_id": canonical_id,
                    }
                )
            source_records.append(
                {
                    "record_json": raw,
                    "record_role": "annotation" if file_role == "annotations" else "trajectory",
                    "source_file": relative_path,
                    "source_line": line,
                    "split": split,
                    "trajectory_id": canonical_id,
                    "trajectory_id_raw": raw_id,
                }
            )

    known = {entry["trajectory_id"] for entry in trajectories}
    if len(known) != len(trajectories):
        raise ProfileError("trajectory ids are not unique")
    missing = sorted(set(annotations) - known)
    if missing:
        raise ProfileError(f"annotation names no trajectory: {missing[0]}")

    built: list[dict[str, Any]] = []
    for entry in trajectories:
        trajectory_id = entry["trajectory_id"]
        record = entry["record"]
        events = _parse_steps(record, trajectory_id, entry["split"])
        annotation = annotations.get(trajectory_id)
        if annotation is not None:
            for failure in annotation["failures"]:
                if not 1 <= failure["step_index"] <= len(events):
                    raise ProfileError(
                        f"{trajectory_id} failure {failure['failure_id']} names step"
                        f" {failure['step_index']} of {len(events)}"
                    )
        total_chars = sum(event["content_chars"] for event in events)
        trimmed = {key: value for key, value in record.items() if key != "steps"}
        built.append(
            {
                "annotation": annotation,
                "annotation_json": annotation["annotation_json"] if annotation else None,
                "events": events,
                "instruction": _required_text(record, "instruction", trajectory_id),
                "source_file": entry["source_file"],
                "source_json": _canonical_json(trimmed).decode("utf-8"),
                "source_line": entry["source_line"],
                "split": entry["split"],
                "step_count": len(events),
                "terminal_state": (
                    "annotated_failure" if annotation else _terminal_state(events)
                ),
                "total_content_chars": total_chars,
                "trajectory_id": trajectory_id,
            }
        )
    built.sort(key=lambda item: (item["split"], _text_key(item["trajectory_id"])))
    source_records.sort(key=lambda item: (item["source_file"], item["source_line"]))
    return built, source_records


# --------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------

_BASE_RULE_FIELDS = {
    "enabled_by_default",
    "fields",
    "match",
    "rule_id",
    "signal_origin",
    "splits",
}
_MATCH_VALUE_FIELD = {
    "annotated_failure": "literals",
    "ledger_flag_false": "literals",
    "ledger_flag_true": "literals",
    "repeated_content": "literals",
    "repeated_delegation": "literals",
    "repeated_tool_call": "literals",
    "root_cause_step": "literals",
    "self_correction_patterns": "patterns",
    "tool_error_patterns": "patterns",
    "user_pushback_patterns": "patterns",
}
# ``patterns`` are tunable natural-language wordlists and live in
# rules.v1.json, where rules_hash keeps them auditable. ``literals`` stay
# pinned here because they name structural matchers and dataset field names,
# not phrasing choices.
_TUNABLE_VALUE_MATCHES = {
    "self_correction_patterns",
    "tool_error_patterns",
    "user_pushback_patterns",
}
_TUNABLE_EXCLUSION_MATCHES = {"repeated_content"}
_BOTH_SPLITS = ("magentic_one", "tau_retail")
# rule_id -> (match, signal_origin, fields, splits, enabled, pinned values)
_RULE_CONTRACTS: dict[str, tuple[str, str, tuple[str, ...], tuple[str, ...], bool, tuple[str, ...]]] = {
    "A1.annotated_failure": (
        "annotated_failure",
        "dataset_annotation",
        ("failures",),
        _BOTH_SPLITS,
        True,
        ("annotated failure step",),
    ),
    "A2.root_cause_step": (
        "root_cause_step",
        "dataset_annotation",
        ("root_cause",),
        _BOTH_SPLITS,
        True,
        ("root cause step",),
    ),
    "S1.repeated_step_content": (
        "repeated_content",
        "independent_script",
        ("content",),
        _BOTH_SPLITS,
        True,
        ("repeated normalized step content",),
    ),
    "S2.repeated_tool_call": (
        "repeated_tool_call",
        "independent_script",
        ("tool_call_json",),
        ("tau_retail",),
        True,
        ("repeated tool call name and arguments",),
    ),
    "S3.repeated_delegation": (
        "repeated_delegation",
        "independent_script",
        ("content",),
        ("magentic_one",),
        True,
        ("repeated delegation target and instruction",),
    ),
    "S4.tool_error": (
        "tool_error_patterns",
        "independent_script",
        ("content",),
        _BOTH_SPLITS,
        True,
        (),
    ),
    "S5.self_correction_text": (
        "self_correction_patterns",
        "independent_script",
        ("content",),
        _BOTH_SPLITS,
        True,
        (),
    ),
    "S6.ledger_in_loop": (
        "ledger_flag_true",
        "independent_script",
        ("ledger_json",),
        ("magentic_one",),
        True,
        ("is_in_loop",),
    ),
    "S7.ledger_no_progress": (
        "ledger_flag_false",
        "independent_script",
        ("ledger_json",),
        ("magentic_one",),
        True,
        ("is_progress_being_made",),
    ),
    "S8.user_pushback": (
        "user_pushback_patterns",
        "independent_script",
        ("content",),
        ("tau_retail",),
        True,
        (),
    ),
}
# Which steps each text rule reads. Role scope is matcher semantics, so it is
# pinned here rather than in the tunable rules document.
_RULE_ROLE_KINDS = {
    "S4.tool_error": ("agent_response", "tool"),
    "S5.self_correction_text": ("agent_response", "assistant", "orchestrator_thought"),
    "S8.user_pushback": ("user",),
}


def load_rules(path: Path) -> tuple[list[dict[str, Any]], str]:
    """Load a strict agentrx-rules-v1 document and derive its canonical hash."""
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ProfileError("malformed rules JSON") from error
    if not isinstance(document, dict) or set(document) != {"schema_version", "rules"}:
        raise ProfileError("rules must be an agentrx-rules-v1 object")
    if document["schema_version"] != RULES_SCHEMA_VERSION or not isinstance(
        document["rules"], list
    ):
        raise ProfileError("rules schema version is invalid")

    rules = document["rules"]
    rule_ids: list[str] = []
    for rule in rules:
        if not isinstance(rule, dict) or not isinstance(rule.get("rule_id"), str):
            raise ProfileError("each rule requires a rule_id")
        rule_ids.append(rule["rule_id"])
    if len(rule_ids) != len(set(rule_ids)):
        raise ProfileError("rule IDs must be unique")
    if set(rule_ids) != set(_RULE_CONTRACTS):
        raise ProfileError("rules must contain the exact agentrx-rules-v1 rule IDs")

    validated: list[dict[str, Any]] = []
    for rule in rules:
        if not _BASE_RULE_FIELDS <= set(rule):
            raise ProfileError("rule is missing required fields")
        match = rule["match"]
        if not isinstance(match, str) or match not in _MATCH_VALUE_FIELD:
            raise ProfileError("rule matcher is invalid")
        value_field = _MATCH_VALUE_FIELD[match]
        allowed = _BASE_RULE_FIELDS | {value_field}
        if match in _TUNABLE_EXCLUSION_MATCHES:
            allowed.add("excluded_prefixes")
        if set(rule) != allowed:
            raise ProfileError("rule contains missing or unexpected configuration")

        expected = _RULE_CONTRACTS[rule["rule_id"]]
        expected_match, expected_origin, expected_fields, expected_splits, enabled, values = (
            expected
        )
        if match != expected_match:
            raise ProfileError("rule matcher does not match its rule ID")
        if rule["signal_origin"] != expected_origin:
            raise ProfileError("rule signal origin does not match its rule ID")
        if rule["fields"] != list(expected_fields):
            raise ProfileError("rule fields do not match its rule ID")
        if rule["splits"] != list(expected_splits):
            raise ProfileError("rule splits do not match its rule ID")
        if type(rule["enabled_by_default"]) is not bool:
            raise ProfileError("rule enabled flag must be boolean")
        if rule["enabled_by_default"] is not enabled:
            raise ProfileError("rule enabled flag does not match its rule ID")
        entries = rule[value_field]
        if (
            not isinstance(entries, list)
            or not entries
            or not all(isinstance(item, str) and item.strip() for item in entries)
        ):
            raise ProfileError(f"rule {value_field} must be nonempty strings")
        if match not in _TUNABLE_VALUE_MATCHES and tuple(entries) != values:
            raise ProfileError(f"rule {value_field} do not match its canonical sequence")
        if "excluded_prefixes" in rule:
            excluded = rule["excluded_prefixes"]
            if (
                not isinstance(excluded, list)
                or not excluded
                or not all(isinstance(item, str) and item.strip() for item in excluded)
            ):
                raise ProfileError("rule excluded prefixes must be nonempty strings")
        validated.append(dict(rule))
    validated.sort(key=lambda rule: _text_key(rule["rule_id"]))
    canonical = {"schema_version": RULES_SCHEMA_VERSION, "rules": validated}
    return validated, canonical_hash(
        "agentrx-rules-hash-v1", _canonical_json(canonical).decode("utf-8")
    )


def _hit(
    event: dict[str, Any],
    rule: dict[str, Any],
    source_field: str,
    matched_value: str,
    detail: dict[str, Any],
) -> dict[str, Any]:
    return {
        "detail_json": _canonical_json(detail).decode("utf-8"),
        "event_id": event["event_id"],
        "matched_value": matched_value,
        "rule_id": rule["rule_id"],
        "signal_origin": rule["signal_origin"],
        "source_field": source_field,
        "split": event["split"],
        "step_index": event["step_index"],
        "trajectory_id": event["trajectory_id"],
    }


def _first_pattern(text: str, patterns: list[str]) -> str | None:
    for pattern in patterns:
        if normalize_text(pattern) in text:
            return pattern
    return None


def _repeat_hits(
    trajectory: dict[str, Any],
    rule: dict[str, Any],
    key_of,
    source_field: str,
    extra,
) -> list[dict[str, Any]]:
    """Hit the later step whenever a key has already been seen in this trace."""
    seen: dict[str, list[int]] = {}
    hits: list[dict[str, Any]] = []
    for event in trajectory["events"]:
        key = key_of(event)
        if key is None:
            continue
        previous = seen.get(key)
        if previous:
            detail = {
                "distance": event["step_index"] - previous[-1],
                "occurrence": len(previous) + 1,
                "prior_step_index": previous[-1],
            }
            detail.update(extra(event))
            digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
            hits.append(_hit(event, rule, source_field, digest, detail))
            previous.append(event["step_index"])
        else:
            seen[key] = [event["step_index"]]
    return hits


def _content_repeat_key(rule: dict[str, Any]):
    excluded = tuple(normalize_text(prefix) for prefix in rule.get("excluded_prefixes", ()))

    def key_of(event: dict[str, Any]) -> str | None:
        text = event["normalized"]
        if not text or text.startswith(excluded):
            return None
        return text

    return key_of


def _rule_hits(trajectory: dict[str, Any], rule: dict[str, Any]) -> list[dict[str, Any]]:
    match = rule["match"]
    annotation = trajectory["annotation"]
    events = {event["step_index"]: event for event in trajectory["events"]}

    if match == "annotated_failure":
        if annotation is None:
            return []
        return [
            _hit(
                events[failure["step_index"]],
                rule,
                "failures",
                failure["failure_category"],
                {
                    "failed_agent": failure["failed_agent"],
                    "failed_agent_raw": failure["failed_agent_raw"],
                    "failure_category_raw": failure["failure_category_raw"],
                    "failure_id": failure["failure_id"],
                    "failure_index": failure["failure_index"],
                    "is_root_cause": failure["is_root_cause"],
                },
            )
            for failure in annotation["failures"]
        ]

    if match == "root_cause_step":
        if annotation is None:
            return []
        return [
            _hit(
                events[annotation["root_cause_step"]],
                rule,
                "root_cause",
                annotation["root_cause_failure_id"],
                {"failure_id": annotation["root_cause_failure_id"]},
            )
        ]

    if match == "repeated_content":
        return _repeat_hits(
            trajectory,
            rule,
            _content_repeat_key(rule),
            "content",
            lambda event: {"normalized_chars": len(event["normalized"])},
        )

    if match == "repeated_tool_call":
        return _repeat_hits(
            trajectory,
            rule,
            lambda event: event["tool_call_key"],
            "tool_call_json",
            lambda event: {"call_count": event["tool_call_count"]},
        )

    if match == "repeated_delegation":
        def key_of(event: dict[str, Any]) -> str | None:
            if event["role_kind"] != "orchestrator_delegation" or not event["normalized"]:
                return None
            return f"{event['role_target']}\n{event['normalized']}"

        return _repeat_hits(
            trajectory,
            rule,
            key_of,
            "content",
            lambda event: {"target": event["role_target"]},
        )

    if match in ("ledger_flag_true", "ledger_flag_false"):
        field = rule["literals"][0]
        expected = match == "ledger_flag_true"
        hits: list[dict[str, Any]] = []
        for event in trajectory["events"]:
            if event["ledger_json"] is None:
                continue
            reason = ledger_flag(event["ledger_json"], field, expected)
            if reason is None:
                continue
            value = "true" if expected else "false"
            hits.append(
                _hit(event, rule, "ledger_json", f"{field}={value}", {"reason": reason})
            )
        return hits

    patterns = rule["patterns"]
    role_kinds = _RULE_ROLE_KINDS[rule["rule_id"]]
    first_user_step = next(
        (event["step_index"] for event in trajectory["events"] if event["role_kind"] == "user"),
        None,
    )
    hits = []
    for event in trajectory["events"]:
        if event["role_kind"] not in role_kinds:
            continue
        if match == "user_pushback_patterns" and event["step_index"] == first_user_step:
            continue
        pattern = _first_pattern(event["normalized"], patterns)
        if pattern is None:
            continue
        hits.append(_hit(event, rule, "content", pattern, {}))
    return hits


def evaluate_signal_hits(
    trajectories: list[dict[str, Any]], rules: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Apply every enabled rule to every step of every trajectory."""
    hits: list[dict[str, Any]] = []
    for trajectory in trajectories:
        for rule in rules:
            if not rule["enabled_by_default"]:
                continue
            if trajectory["split"] not in rule["splits"]:
                continue
            hits.extend(_rule_hits(trajectory, rule))
    hits.sort(
        key=lambda hit: (
            hit["split"],
            _text_key(hit["trajectory_id"]),
            hit["step_index"],
            _text_key(hit["rule_id"]),
            _text_key(hit["matched_value"]),
            _text_key(hit["detail_json"]),
        )
    )
    return hits


def rule_availability(rules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Record which rules ran, and why any of them could not."""
    availability: list[dict[str, Any]] = []
    for rule in sorted(rules, key=lambda item: _text_key(item["rule_id"])):
        enabled = bool(rule["enabled_by_default"])
        availability.append(
            {
                "disabled_reason": None if enabled else "disabled_by_rules_document",
                "enabled": 1 if enabled else 0,
                "missing_fields": _canonical_json([]).decode("utf-8"),
                "rule_id": rule["rule_id"],
                "rule_version": RULES_SCHEMA_VERSION,
            }
        )
    return availability


# --------------------------------------------------------------------------
# Windows
# --------------------------------------------------------------------------


def window_policy() -> dict[str, Any]:
    """State the one window rule this corpus supports.

    The dataset localizes a root cause for every annotated trajectory, so the
    window needs no recovered boundary: it runs from the trajectory's first
    step through the root-cause step, which is included because it is the
    outcome the preceding steps led to.
    """
    return {
        "anchor": "root_cause_step",
        "end": "root_cause_step_inclusive",
        "policy_version": WINDOW_POLICY_VERSION,
        "scope": "annotated_trajectories_only",
        "start": "trajectory_start",
    }


def window_hash(policy: dict[str, Any]) -> str:
    return canonical_hash(
        "agentrx-window-hash-v1", _canonical_json(policy).decode("utf-8")
    )


def build_windows(trajectories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build one pre-failure window per annotated trajectory."""
    windows: list[dict[str, Any]] = []
    for trajectory in trajectories:
        annotation = trajectory["annotation"]
        if annotation is None:
            continue
        end_step = annotation["root_cause_step"]
        events = trajectory["events"][:end_step]
        chars = sum(event["content_chars"] for event in events)
        windows.append(
            {
                "anchor_event_id": f"{trajectory['trajectory_id']}#{end_step}",
                "anchor_step": end_step,
                "approx_tokens": approx_tokens(chars),
                "boundary_source": "dataset_root_cause_annotation",
                "char_count": chars,
                "end_step": end_step,
                "event_count": len(events),
                "split": trajectory["split"],
                "start_step": 1,
                "trajectory_id": trajectory["trajectory_id"],
                "window_id": f"prefail:{trajectory['trajectory_id']}",
                "window_kind": "candidate",
            }
        )
    windows.sort(key=lambda window: _text_key(window["window_id"]))
    return windows


# --------------------------------------------------------------------------
# Dataset summary, shared by profile.json and the bundle's source_stat table
# --------------------------------------------------------------------------


def _histogram(values: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def _distribution(values: list[int]) -> dict[str, float] | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, -(-len(ordered) * 9 // 10) - 1)
    return {
        "count": len(ordered),
        "max": ordered[-1],
        "median": statistics.median(ordered),
        "min": ordered[0],
        "p90": ordered[index],
    }


def summarize_dataset(
    trajectories: list[dict[str, Any]], schema: dict[str, list[str]]
) -> dict[str, dict[str, Any]]:
    """Describe what the actual data contains, per split."""
    summary: dict[str, dict[str, Any]] = {
        "categories": {},
        "counts": {},
        "failed_agents": {},
        "join": {},
        "observed_schema": {},
        "quirks": {},
        "roles": {},
        "root_cause_step": {},
        "step_count": {},
        "terminal_state": {},
    }
    for path, paths in schema.items():
        summary["observed_schema"][path] = paths

    for split in SPLITS:
        subset = [item for item in trajectories if item["split"] == split]
        annotated = [item for item in subset if item["annotation"] is not None]
        failures = [
            failure for item in annotated for failure in item["annotation"]["failures"]
        ]
        events = [event for item in subset for event in item["events"]]
        summary["counts"][split] = {
            "annotated_trajectories": len(annotated),
            "content_chars": sum(event["content_chars"] for event in events),
            "failures": len(failures),
            "steps": len(events),
            "trajectories": len(subset),
        }
        summary["join"][split] = {
            "matched_annotations": len(annotated),
            "orphan_annotations": 0,
            "unannotated_trajectories": len(subset) - len(annotated),
        }
        summary["roles"][split] = _histogram([event["role"] for event in events])
        summary["categories"][split] = {
            "canonical": _histogram([item["failure_category"] for item in failures]),
            "raw": _histogram([item["failure_category_raw"] for item in failures]),
        }
        summary["failed_agents"][split] = {
            "canonical": _histogram([item["failed_agent"] for item in failures]),
            "raw": _histogram([item["failed_agent_raw"] for item in failures]),
        }
        summary["terminal_state"][split] = _histogram(
            [item["terminal_state"] for item in subset]
        )
        summary["step_count"][split] = _distribution([item["step_count"] for item in subset])
        summary["root_cause_step"][split] = _distribution(
            [item["annotation"]["root_cause_step"] for item in annotated]
        )
        summary["quirks"][split] = {
            "empty_content_steps": sum(1 for event in events if not event["content"]),
            "json_parseable_steps": sum(event["json_parseable"] for event in events),
            "ledger_marker_steps": sum(
                1 for event in events if LEDGER_MARKER in event["content"]
            ),
            "ledger_parsed_steps": sum(
                1 for event in events if event["ledger_json"] is not None
            ),
            "next_speaker_steps": sum(
                1 for event in events if event["normalized"].startswith("next speaker")
            ),
            "tool_call_parsed_steps": sum(
                1 for event in events if event["tool_call_json"] is not None
            ),
        }
    return summary


# --------------------------------------------------------------------------
# Bundle
# --------------------------------------------------------------------------

_BUNDLE_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE run_manifest (
        run_id TEXT PRIMARY KEY,
        dataset_hash TEXT NOT NULL,
        rules_hash TEXT NOT NULL,
        schema_hash TEXT NOT NULL,
        window_hash TEXT NOT NULL,
        run_identity_hash TEXT,
        implementation_hash TEXT NOT NULL,
        bundle_schema_version TEXT NOT NULL,
        code_version TEXT NOT NULL,
        parameters_json TEXT NOT NULL,
        source_license TEXT NOT NULL,
        started_at TEXT NOT NULL,
        finished_at TEXT,
        status TEXT NOT NULL CHECK (status IN ('running', 'complete', 'failed'))
    )
    """,
    """
    CREATE TABLE source_file (
        source_file_id INTEGER PRIMARY KEY,
        relative_path TEXT NOT NULL UNIQUE,
        file_role TEXT NOT NULL CHECK (file_role IN ('trajectories', 'annotations')),
        split TEXT NOT NULL CHECK (split IN ('magentic_one', 'tau_retail')),
        byte_size INTEGER NOT NULL,
        sha256 TEXT NOT NULL,
        record_count INTEGER NOT NULL,
        trailing_newline INTEGER NOT NULL CHECK (trailing_newline IN (0, 1)),
        UNIQUE (file_role, split)
    )
    """,
    """
    CREATE TABLE source_record (
        source_record_id INTEGER PRIMARY KEY,
        source_file TEXT NOT NULL,
        source_line INTEGER NOT NULL,
        record_role TEXT NOT NULL CHECK (record_role IN ('trajectory', 'annotation')),
        split TEXT NOT NULL,
        trajectory_id TEXT NOT NULL,
        trajectory_id_raw TEXT NOT NULL,
        record_json TEXT NOT NULL,
        UNIQUE (source_file, source_line)
    )
    """,
    """
    CREATE TABLE trajectory (
        trajectory_id TEXT PRIMARY KEY,
        split TEXT NOT NULL CHECK (split IN ('magentic_one', 'tau_retail')),
        source_file TEXT NOT NULL,
        source_line INTEGER NOT NULL,
        instruction TEXT NOT NULL,
        step_count INTEGER NOT NULL,
        total_content_chars INTEGER NOT NULL,
        approx_tokens INTEGER NOT NULL,
        annotated INTEGER NOT NULL CHECK (annotated IN (0, 1)),
        -- There is no success state: the corpus ships no correctness label,
        -- and an unannotated trajectory is unannotated, not successful.
        terminal_state TEXT NOT NULL CHECK (terminal_state IN (
            'annotated_failure',
            'final_answer',
            'max_rounds_reached',
            'max_time_reached',
            'no_terminal_marker'
        )),
        annotation_source_file TEXT,
        annotation_source_line INTEGER,
        annotation_trajectory_id_raw TEXT,
        failure_count INTEGER,
        failure_summary TEXT,
        root_cause_failure_id TEXT,
        root_cause_step INTEGER,
        root_cause_reason TEXT,
        -- The trace record without ``steps`` and the annotation record without
        -- ``failures``; both are stored whole, row by row, in their own tables.
        source_json TEXT NOT NULL,
        annotation_json TEXT
    )
    """,
    """
    CREATE TABLE event (
        event_id TEXT PRIMARY KEY,
        trajectory_id TEXT NOT NULL REFERENCES trajectory (trajectory_id),
        split TEXT NOT NULL,
        step_index INTEGER NOT NULL,
        sub_index INTEGER NOT NULL,
        role TEXT NOT NULL,
        role_base TEXT NOT NULL,
        role_target TEXT,
        role_kind TEXT NOT NULL CHECK (role_kind IN (
            'agent_response',
            'assistant',
            'human',
            'orchestrator_delegation',
            'orchestrator_termination',
            'orchestrator_thought',
            'system',
            'tool',
            'user'
        )),
        content TEXT NOT NULL,
        content_chars INTEGER NOT NULL,
        approx_tokens INTEGER NOT NULL,
        json_parseable INTEGER NOT NULL CHECK (json_parseable IN (0, 1)),
        tool_call_json TEXT,
        tool_call_count INTEGER,
        ledger_json TEXT,
        source_line INTEGER NOT NULL,
        source_json TEXT NOT NULL,
        UNIQUE (trajectory_id, step_index)
    )
    """,
    """
    CREATE TABLE failure_annotation (
        failure_annotation_id INTEGER PRIMARY KEY,
        trajectory_id TEXT NOT NULL REFERENCES trajectory (trajectory_id),
        failure_id TEXT NOT NULL,
        failure_index INTEGER NOT NULL,
        step_index INTEGER NOT NULL,
        event_id TEXT NOT NULL REFERENCES event (event_id),
        step_reason TEXT NOT NULL,
        failure_category_raw TEXT NOT NULL,
        failure_category TEXT NOT NULL,
        category_reason TEXT NOT NULL,
        failed_agent_raw TEXT NOT NULL,
        failed_agent TEXT NOT NULL,
        is_root_cause INTEGER NOT NULL CHECK (is_root_cause IN (0, 1)),
        root_cause_reason TEXT,
        source_json TEXT NOT NULL,
        UNIQUE (trajectory_id, failure_index),
        UNIQUE (trajectory_id, failure_id)
    )
    """,
    """
    CREATE TABLE "window" (
        window_id TEXT PRIMARY KEY,
        window_kind TEXT NOT NULL CHECK (window_kind IN ('candidate')),
        trajectory_id TEXT NOT NULL UNIQUE REFERENCES trajectory (trajectory_id),
        split TEXT NOT NULL,
        start_step INTEGER NOT NULL CHECK (start_step = 1),
        end_step INTEGER NOT NULL,
        anchor_step INTEGER NOT NULL,
        anchor_event_id TEXT NOT NULL REFERENCES event (event_id),
        boundary_source TEXT NOT NULL
            CHECK (boundary_source = 'dataset_root_cause_annotation'),
        event_count INTEGER NOT NULL,
        char_count INTEGER NOT NULL,
        approx_tokens INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE rule_definition (
        rule_id TEXT PRIMARY KEY,
        rule_version TEXT NOT NULL,
        signal_origin TEXT NOT NULL,
        fields_json TEXT NOT NULL,
        splits_json TEXT NOT NULL,
        match_kind TEXT NOT NULL,
        normalization TEXT NOT NULL,
        values_json TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE rule_availability (
        rule_id TEXT PRIMARY KEY REFERENCES rule_definition (rule_id),
        rule_version TEXT NOT NULL,
        enabled INTEGER NOT NULL CHECK (enabled IN (0, 1)),
        disabled_reason TEXT,
        missing_fields TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE signal_hit (
        signal_hit_id INTEGER PRIMARY KEY,
        trajectory_id TEXT NOT NULL REFERENCES trajectory (trajectory_id),
        split TEXT NOT NULL,
        step_index INTEGER NOT NULL,
        event_id TEXT NOT NULL REFERENCES event (event_id),
        rule_id TEXT NOT NULL REFERENCES rule_definition (rule_id),
        signal_origin TEXT NOT NULL
            CHECK (signal_origin IN ('dataset_annotation', 'independent_script')),
        source_field TEXT NOT NULL,
        matched_value TEXT NOT NULL,
        detail_json TEXT NOT NULL,
        UNIQUE (event_id, rule_id, matched_value, detail_json)
    )
    """,
    """
    CREATE TABLE source_stat (
        source_stat_id INTEGER PRIMARY KEY,
        stat_scope TEXT NOT NULL,
        stat_key TEXT NOT NULL,
        stat_value TEXT NOT NULL,
        UNIQUE (stat_scope, stat_key)
    )
    """,
    """
    CREATE TABLE stage_metric (
        stage_metric_id INTEGER PRIMARY KEY,
        stage TEXT NOT NULL,
        metric_name TEXT NOT NULL,
        metric_value TEXT NOT NULL,
        UNIQUE (stage, metric_name)
    )
    """,
    "CREATE INDEX signal_hit_trajectory_step ON signal_hit (trajectory_id, step_index)",
    "CREATE INDEX signal_hit_rule ON signal_hit (rule_id)",
)

BUNDLE_TABLES = (
    "event",
    "failure_annotation",
    "rule_availability",
    "rule_definition",
    "run_manifest",
    "signal_hit",
    "source_file",
    "source_record",
    "source_stat",
    "stage_metric",
    "trajectory",
    "window",
)

# Surrogate integer keys are layout, not content, so none of them appear here.
_CONTENT_HASH_PROJECTION = (
    (
        "source_file",
        (
            "relative_path",
            "file_role",
            "split",
            "byte_size",
            "sha256",
            "record_count",
            "trailing_newline",
        ),
    ),
    (
        "source_record",
        (
            "source_file",
            "source_line",
            "record_role",
            "split",
            "trajectory_id",
            "trajectory_id_raw",
            "record_json",
        ),
    ),
    (
        "trajectory",
        (
            "trajectory_id",
            "split",
            "source_file",
            "source_line",
            "instruction",
            "step_count",
            "total_content_chars",
            "approx_tokens",
            "annotated",
            "terminal_state",
            "annotation_source_file",
            "annotation_source_line",
            "annotation_trajectory_id_raw",
            "failure_count",
            "failure_summary",
            "root_cause_failure_id",
            "root_cause_step",
            "root_cause_reason",
            "source_json",
            "annotation_json",
        ),
    ),
    (
        "event",
        (
            "event_id",
            "trajectory_id",
            "split",
            "step_index",
            "sub_index",
            "role",
            "role_base",
            "role_target",
            "role_kind",
            "content",
            "content_chars",
            "approx_tokens",
            "json_parseable",
            "tool_call_json",
            "tool_call_count",
            "ledger_json",
            "source_line",
            "source_json",
        ),
    ),
    (
        "failure_annotation",
        (
            "trajectory_id",
            "failure_id",
            "failure_index",
            "step_index",
            "event_id",
            "step_reason",
            "failure_category_raw",
            "failure_category",
            "category_reason",
            "failed_agent_raw",
            "failed_agent",
            "is_root_cause",
            "root_cause_reason",
            "source_json",
        ),
    ),
    (
        "window",
        (
            "window_id",
            "window_kind",
            "trajectory_id",
            "split",
            "start_step",
            "end_step",
            "anchor_step",
            "anchor_event_id",
            "boundary_source",
            "event_count",
            "char_count",
            "approx_tokens",
        ),
    ),
    (
        "rule_availability",
        ("rule_id", "rule_version", "enabled", "disabled_reason", "missing_fields"),
    ),
    (
        "signal_hit",
        (
            "trajectory_id",
            "split",
            "step_index",
            "event_id",
            "rule_id",
            "signal_origin",
            "source_field",
            "matched_value",
            "detail_json",
        ),
    ),
    ("source_stat", ("stat_scope", "stat_key", "stat_value")),
)


def connect_bundle(path: Path) -> sqlite3.Connection:
    """Open a bundle database with foreign keys and durable writes enabled."""
    connection = sqlite3.connect(path, isolation_level=None)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA synchronous = FULL")
    return connection


def create_bundle_schema(connection: sqlite3.Connection) -> None:
    for statement in _BUNDLE_SCHEMA_STATEMENTS:
        connection.execute(statement)


def content_hash(connection: sqlite3.Connection) -> str:
    """Hash a bundle's semantic content, independent of how it was written."""
    digest = hashlib.sha256()
    digest.update(_length_prefixed(CONTENT_HASH_VERSION.encode("utf-8")))
    for table, fields in _CONTENT_HASH_PROJECTION:
        digest.update(_length_prefixed(table.encode("utf-8")))
        columns = ", ".join(_sql_identifier(field) for field in fields)
        rows: list[bytes] = []
        cursor = connection.execute(f"SELECT {columns} FROM {_sql_identifier(table)}")
        while batch := cursor.fetchmany(1000):
            for values in batch:
                encoded = b""
                for field, value in zip(fields, values, strict=True):
                    encoded += _length_prefixed(field.encode("utf-8"))
                    encoded += _length_prefixed(_canonical_json(value))
                rows.append(_length_prefixed(encoded))
        rows.sort()
        for row in rows:
            digest.update(row)
    return digest.hexdigest()


def run_identity_hash(guards: dict[str, Any]) -> str:
    """Combine the four stable research inputs of a run."""
    return canonical_hash(
        "agentrx-run-identity-v1",
        guards["dataset_hash"],
        guards["rules_hash"],
        guards["schema_hash"],
        guards["window_hash"],
    )


def implementation_hash() -> str:
    return canonical_hash(
        "agentrx-implementation-hash-v1",
        stream_sha256(Path(__file__)),
        BUNDLE_SCHEMA_VERSION,
    )


def _bundle_counts(connection: sqlite3.Connection) -> dict[str, int]:
    counts: dict[str, int] = {}
    for table, _ in _CONTENT_HASH_PROJECTION:
        counts[table] = int(
            connection.execute(
                f"SELECT COUNT(*) FROM {_sql_identifier(table)}"
            ).fetchone()[0]
        )
    counts["trajectory.annotated"] = int(
        connection.execute("SELECT COUNT(*) FROM trajectory WHERE annotated = 1").fetchone()[0]
    )
    return counts


def _materialize(
    connection: sqlite3.Connection,
    files: list[dict[str, Any]],
    source_records: list[dict[str, Any]],
    trajectories: list[dict[str, Any]],
    windows: list[dict[str, Any]],
    rules: list[dict[str, Any]],
    hits: list[dict[str, Any]],
    summary: dict[str, dict[str, Any]],
) -> None:
    connection.executemany(
        "INSERT INTO source_file (relative_path, file_role, split, byte_size, sha256,"
        " record_count, trailing_newline) VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (
                entry["relative_path"],
                entry["file_role"],
                entry["split"],
                entry["byte_size"],
                entry["sha256"],
                entry["record_count"],
                entry["trailing_newline"],
            )
            for entry in sorted(files, key=lambda item: _text_key(item["relative_path"]))
        ],
    )
    connection.executemany(
        "INSERT INTO source_record (source_file, source_line, record_role, split,"
        " trajectory_id, trajectory_id_raw, record_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (
                entry["source_file"],
                entry["source_line"],
                entry["record_role"],
                entry["split"],
                entry["trajectory_id"],
                entry["trajectory_id_raw"],
                entry["record_json"],
            )
            for entry in source_records
        ],
    )
    connection.executemany(
        "INSERT INTO trajectory (trajectory_id, split, source_file, source_line,"
        " instruction, step_count, total_content_chars, approx_tokens, annotated,"
        " terminal_state, annotation_source_file, annotation_source_line,"
        " annotation_trajectory_id_raw, failure_count, failure_summary,"
        " root_cause_failure_id, root_cause_step, root_cause_reason, source_json,"
        " annotation_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                item["trajectory_id"],
                item["split"],
                item["source_file"],
                item["source_line"],
                item["instruction"],
                item["step_count"],
                item["total_content_chars"],
                approx_tokens(item["total_content_chars"]),
                1 if item["annotation"] else 0,
                item["terminal_state"],
                item["annotation"]["source_file"] if item["annotation"] else None,
                item["annotation"]["source_line"] if item["annotation"] else None,
                item["annotation"]["trajectory_id_raw"] if item["annotation"] else None,
                item["annotation"]["failure_count"] if item["annotation"] else None,
                item["annotation"]["failure_summary"] if item["annotation"] else None,
                item["annotation"]["root_cause_failure_id"] if item["annotation"] else None,
                item["annotation"]["root_cause_step"] if item["annotation"] else None,
                item["annotation"]["root_cause_reason"] if item["annotation"] else None,
                item["source_json"],
                item["annotation_json"],
            )
            for item in trajectories
        ],
    )
    connection.executemany(
        "INSERT INTO event (event_id, trajectory_id, split, step_index, sub_index, role,"
        " role_base, role_target, role_kind, content, content_chars, approx_tokens,"
        " json_parseable, tool_call_json, tool_call_count, ledger_json, source_line,"
        " source_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                event["event_id"],
                event["trajectory_id"],
                event["split"],
                event["step_index"],
                event["sub_index"],
                event["role"],
                event["role_base"],
                event["role_target"],
                event["role_kind"],
                event["content"],
                event["content_chars"],
                approx_tokens(event["content_chars"]),
                event["json_parseable"],
                event["tool_call_json"],
                event["tool_call_count"],
                event["ledger_json"],
                item["source_line"],
                event["source_json"],
            )
            for item in trajectories
            for event in item["events"]
        ],
    )
    connection.executemany(
        "INSERT INTO failure_annotation (trajectory_id, failure_id, failure_index,"
        " step_index, event_id, step_reason, failure_category_raw, failure_category,"
        " category_reason, failed_agent_raw, failed_agent, is_root_cause,"
        " root_cause_reason, source_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                item["trajectory_id"],
                failure["failure_id"],
                failure["failure_index"],
                failure["step_index"],
                f"{item['trajectory_id']}#{failure['step_index']}",
                failure["step_reason"],
                failure["failure_category_raw"],
                failure["failure_category"],
                failure["category_reason"],
                failure["failed_agent_raw"],
                failure["failed_agent"],
                failure["is_root_cause"],
                item["annotation"]["root_cause_reason"] if failure["is_root_cause"] else None,
                failure["source_json"],
            )
            for item in trajectories
            if item["annotation"]
            for failure in item["annotation"]["failures"]
        ],
    )
    connection.executemany(
        'INSERT INTO "window" (window_id, window_kind, trajectory_id, split, start_step,'
        " end_step, anchor_step, anchor_event_id, boundary_source, event_count,"
        " char_count, approx_tokens) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                window["window_id"],
                window["window_kind"],
                window["trajectory_id"],
                window["split"],
                window["start_step"],
                window["end_step"],
                window["anchor_step"],
                window["anchor_event_id"],
                window["boundary_source"],
                window["event_count"],
                window["char_count"],
                window["approx_tokens"],
            )
            for window in windows
        ],
    )
    connection.executemany(
        "INSERT INTO rule_definition (rule_id, rule_version, signal_origin, fields_json,"
        " splits_json, match_kind, normalization, values_json)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                rule["rule_id"],
                RULES_SCHEMA_VERSION,
                rule["signal_origin"],
                _canonical_json(rule["fields"]).decode("utf-8"),
                _canonical_json(rule["splits"]).decode("utf-8"),
                rule["match"],
                NORMALIZATION_VERSION,
                _canonical_json(rule[_MATCH_VALUE_FIELD[rule["match"]]]).decode("utf-8"),
            )
            for rule in sorted(rules, key=lambda item: _text_key(item["rule_id"]))
        ],
    )
    connection.executemany(
        "INSERT INTO rule_availability (rule_id, rule_version, enabled, disabled_reason,"
        " missing_fields) VALUES (?, ?, ?, ?, ?)",
        [
            (
                entry["rule_id"],
                entry["rule_version"],
                entry["enabled"],
                entry["disabled_reason"],
                entry["missing_fields"],
            )
            for entry in rule_availability(rules)
        ],
    )
    connection.executemany(
        "INSERT INTO signal_hit (trajectory_id, split, step_index, event_id, rule_id,"
        " signal_origin, source_field, matched_value, detail_json)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                hit["trajectory_id"],
                hit["split"],
                hit["step_index"],
                hit["event_id"],
                hit["rule_id"],
                hit["signal_origin"],
                hit["source_field"],
                hit["matched_value"],
                hit["detail_json"],
            )
            for hit in hits
        ],
    )
    connection.executemany(
        "INSERT INTO source_stat (stat_scope, stat_key, stat_value) VALUES (?, ?, ?)",
        [
            (scope, key, _canonical_json(value).decode("utf-8"))
            for scope in sorted(summary)
            for key, value in sorted(summary[scope].items())
        ],
    )


def _write_stage_metrics(
    connection: sqlite3.Connection, stage: str, metrics: dict[str, Any]
) -> None:
    connection.executemany(
        "INSERT INTO stage_metric (stage, metric_name, metric_value) VALUES (?, ?, ?)",
        [
            (stage, name, _canonical_json(metrics[name]).decode("utf-8"))
            for name in sorted(metrics)
        ],
    )


# --------------------------------------------------------------------------
# Stage manifests
# --------------------------------------------------------------------------


def stage_manifest_path(output_dir: Path, stage: str) -> Path:
    if stage not in STAGES:
        raise ProfileError(f"unknown stage: {stage}")
    return Path(output_dir) / f"{stage}-stage-manifest.json"


def read_stage_manifest(output_dir: Path, stage: str) -> dict[str, Any] | None:
    path = stage_manifest_path(output_dir, stage)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as error:
        raise ProfileError(f"malformed {stage} stage manifest") from error
    if not isinstance(document, dict):
        raise ProfileError(f"malformed {stage} stage manifest")
    return document


def require_complete_stage(
    output_dir: Path, stage: str, guards: dict[str, Any]
) -> dict[str, Any]:
    """Accept an upstream stage only if it completed with identical guards."""
    manifest = read_stage_manifest(output_dir, stage)
    if manifest is None or manifest.get("status") != "complete":
        raise ProfileError(f"stage {stage} has not completed in this output directory")
    recorded = manifest.get("guards")
    if not isinstance(recorded, dict):
        raise ProfileError(f"stage {stage} recorded no guards")
    for field, value in guards.items():
        if recorded.get(field) != value:
            raise ProfileError(f"stage {stage} guard {field} does not match this run")
    return manifest


def write_stage_manifest(
    output_dir: Path,
    stage: str,
    guards: dict[str, Any],
    *,
    outputs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest = {
        "guards": {field: guards[field] for field in GUARD_FIELDS if field in guards},
        "manifest_version": MANIFEST_VERSION,
        "outputs": outputs or {},
        "stage": stage,
        "status": "complete",
    }
    _atomic_write_json(stage_manifest_path(output_dir, stage), manifest)
    return manifest


def _write_failure_manifest(output_dir: Path, stage: str, error: ProfileError) -> None:
    try:
        _atomic_write_json(
            stage_manifest_path(output_dir, stage),
            {
                "error": str(error),
                "manifest_version": MANIFEST_VERSION,
                "stage": stage,
                "status": "failed",
            },
        )
    except OSError:
        pass


def _validate_output_location(dataset_dir: Path, output_dir: Path) -> None:
    dataset = os.path.normcase(str(Path(dataset_dir).resolve(strict=False)))
    output = os.path.normcase(str(Path(output_dir).resolve(strict=False)))
    try:
        inside = os.path.commonpath((dataset, output)) == dataset
    except ValueError:
        inside = False
    if inside:
        raise ProfileError("output directory must not sit inside the dataset directory")


def write_bundle_manifest(
    output_dir: Path, guards: dict[str, Any]
) -> dict[str, Any]:
    """Register the bundle so ``verify`` can find and check it unaided."""
    output_dir = Path(output_dir)
    bundle_path = output_dir / BUNDLE_NAME
    connection = connect_bundle(bundle_path)
    try:
        counts = _bundle_counts(connection)
        digest = content_hash(connection)
    finally:
        connection.close()
    manifest = {
        "bundle_schema_version": BUNDLE_SCHEMA_VERSION,
        "content_hash": digest,
        "content_hash_version": CONTENT_HASH_VERSION,
        "counts": counts,
        "databases": [
            {
                "bytes": bundle_path.stat().st_size,
                "path": BUNDLE_NAME,
                "role": "core",
                "sha256": stream_sha256(bundle_path),
            }
        ],
        "guards": {field: guards[field] for field in GUARD_FIELDS if field in guards},
        "implementation_hash": guards["implementation_hash"],
        "manifest_version": BUNDLE_MANIFEST_VERSION,
        "run_identity_hash": run_identity_hash(guards),
        "source_license": SOURCE_LICENSE,
    }
    _atomic_write_json(output_dir / "bundle-manifest.json", manifest)
    return manifest


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------


def profile_dataset(dataset_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Describe the dataset and pin its fingerprint for later stages."""
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    _validate_output_location(dataset_dir, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = dataset_files(dataset_dir)
    schema = observed_schema(dataset_dir)
    trajectories, _ = load_dataset(dataset_dir)
    summary = summarize_dataset(trajectories, schema)
    guards = {
        "dataset_hash": dataset_hash(files),
        "implementation_hash": implementation_hash(),
        "schema_hash": schema_hash(schema),
    }
    profile = {
        "files": files,
        "hashes": guards,
        "summary": summary,
        "version": PROFILE_VERSION,
    }
    _atomic_write_json(output_dir / "profile.json", profile)
    write_stage_manifest(
        output_dir, "profile", guards, outputs={"profile": "profile.json"}
    )
    return {
        "command": "profile",
        "counts": {split: summary["counts"][split] for split in SPLITS},
        "hashes": guards,
        "status": "ok",
    }


def recall_dataset(
    dataset_dir: Path, output_dir: Path, rules_path: Path | None = None
) -> dict[str, Any]:
    """Build the candidate bundle from a dataset the profile stage pinned."""
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    _validate_output_location(dataset_dir, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = dataset_files(dataset_dir)
    schema = observed_schema(dataset_dir)
    guards = {
        "dataset_hash": dataset_hash(files),
        "implementation_hash": implementation_hash(),
        "schema_hash": schema_hash(schema),
    }
    require_complete_stage(output_dir, "profile", guards)

    rules, rules_digest = load_rules(rules_path or RULES_PATH)
    policy = window_policy()
    guards["rules_hash"] = rules_digest
    guards["window_hash"] = window_hash(policy)

    trajectories, source_records = load_dataset(dataset_dir)
    summary = summarize_dataset(trajectories, schema)
    windows = build_windows(trajectories)
    hits = evaluate_signal_hits(trajectories, rules)

    bundle_path = output_dir / BUNDLE_NAME
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(bundle_path) + suffix)
        if candidate.exists():
            candidate.unlink()

    started_at = datetime.now(timezone.utc).isoformat()
    connection = connect_bundle(bundle_path)
    try:
        create_bundle_schema(connection)
        connection.execute(
            "INSERT INTO run_manifest (run_id, dataset_hash, rules_hash, schema_hash,"
            " window_hash, run_identity_hash, implementation_hash, bundle_schema_version,"
            " code_version, parameters_json, source_license, started_at, status)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'running')",
            (
                run_identity_hash(guards),
                guards["dataset_hash"],
                guards["rules_hash"],
                guards["schema_hash"],
                guards["window_hash"],
                run_identity_hash(guards),
                guards["implementation_hash"],
                BUNDLE_SCHEMA_VERSION,
                CODE_VERSION,
                _canonical_json(
                    {
                        "chars_per_approx_token": CHARS_PER_APPROX_TOKEN,
                        "normalization": NORMALIZATION_VERSION,
                        "rules_path": Path(rules_path or RULES_PATH).name,
                        "window_policy": policy,
                    }
                ).decode("utf-8"),
                SOURCE_LICENSE,
                started_at,
            ),
        )
        _materialize(
            connection, files, source_records, trajectories, windows, rules, hits, summary
        )
        ledger_markers = sum(
            1
            for item in trajectories
            for event in item["events"]
            if LEDGER_MARKER in event["content"]
        )
        ledger_parsed = sum(
            1
            for item in trajectories
            for event in item["events"]
            if event["ledger_json"] is not None
        )
        _write_stage_metrics(
            connection,
            "recall",
            {
                "events": sum(item["step_count"] for item in trajectories),
                "ledger_parse_failures": ledger_markers - ledger_parsed,
                "ledger_parsed": ledger_parsed,
                "signal_hits": len(hits),
                "trajectories": len(trajectories),
                "windows": len(windows),
            },
        )
        connection.execute(
            "UPDATE run_manifest SET status = 'complete', finished_at = ?",
            (datetime.now(timezone.utc).isoformat(),),
        )
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        connection.close()

    manifest = write_bundle_manifest(output_dir, guards)
    write_stage_manifest(
        output_dir,
        "recall",
        guards,
        outputs={"bundle": BUNDLE_NAME, "manifest": "bundle-manifest.json"},
    )
    return {
        "command": "recall",
        "content_hash": manifest["content_hash"],
        "counts": manifest["counts"],
        "hashes": guards,
        "run_identity_hash": manifest["run_identity_hash"],
        "status": "ok",
    }


def verify_bundle(bundle_dir: Path) -> dict[str, Any]:
    """Check a delivered bundle against its own manifest."""
    bundle_dir = Path(bundle_dir)
    try:
        manifest = json.loads(
            (bundle_dir / "bundle-manifest.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise ProfileError("cannot read bundle-manifest.json") from error

    problems: list[str] = []
    counts: dict[str, int] = {}
    digest = None
    for database in manifest.get("databases", []):
        path = bundle_dir / database["path"]
        if not path.is_file():
            problems.append(f"missing database: {database['path']}")
            continue
        if stream_sha256(path) != database["sha256"]:
            problems.append(f"sha256 mismatch: {database['path']}")
        connection = connect_bundle(path)
        try:
            integrity = connection.execute("PRAGMA integrity_check").fetchone()[0]
            if integrity != "ok":
                problems.append(f"integrity_check: {database['path']}: {integrity}")
            if connection.execute("PRAGMA foreign_key_check").fetchall():
                problems.append(f"foreign key violations: {database['path']}")
            if database.get("role") == "core":
                counts = _bundle_counts(connection)
                digest = content_hash(connection)
        finally:
            connection.close()
    if digest is not None and digest != manifest.get("content_hash"):
        problems.append("content_hash mismatch")
    if counts and counts != manifest.get("counts"):
        problems.append("counts mismatch")
    return {
        "command": "verify",
        "content_hash": digest,
        "counts": counts,
        "guards": manifest.get("guards", {}),
        "problems": sorted(problems),
        "run_identity_hash": manifest.get("run_identity_hash"),
        "status": "ok" if not problems else "failed",
    }


def show_trajectory(
    bundle_dir: Path,
    trajectory_id: str | None,
    *,
    max_steps: int | None = None,
    max_chars: int | None = None,
) -> dict[str, Any]:
    """Render one window, or list them all, from the bundle alone.

    Truncation is a terminal preview only: the database keeps every step
    whole, and the reported window bounds are always the real ones.
    """
    bundle_dir = Path(bundle_dir)
    connection = connect_bundle(bundle_dir / BUNDLE_NAME)
    try:
        if trajectory_id is None:
            rows = connection.execute(
                'SELECT window_id, split, trajectory_id, end_step, event_count, char_count'
                ' FROM "window" ORDER BY window_id'
            ).fetchall()
            listing = []
            for window_id, split, item_id, end_step, event_count, char_count in rows:
                hits = connection.execute(
                    "SELECT rule_id, COUNT(*) FROM signal_hit WHERE trajectory_id = ?"
                    " AND step_index <= ? GROUP BY rule_id ORDER BY rule_id",
                    (item_id, end_step),
                ).fetchall()
                listing.append(
                    {
                        "char_count": char_count,
                        "event_count": event_count,
                        "hits": {rule: count for rule, count in hits},
                        "split": split,
                        "trajectory_id": item_id,
                        "window_id": window_id,
                    }
                )
            return {"command": "show", "status": "ok", "windows": listing}

        window = connection.execute(
            'SELECT window_id, split, start_step, end_step, event_count, char_count'
            ' FROM "window" WHERE trajectory_id = ?',
            (trajectory_id,),
        ).fetchone()
        if window is None:
            raise ProfileError(f"no window for trajectory: {trajectory_id}")
        window_id, split, start_step, end_step, event_count, char_count = window
        rows = connection.execute(
            "SELECT step_index, role, role_kind, content FROM event"
            " WHERE trajectory_id = ? AND step_index BETWEEN ? AND ?"
            " ORDER BY step_index",
            (trajectory_id, start_step, end_step),
        ).fetchall()
        hits: dict[int, list[dict[str, Any]]] = {}
        for step_index, rule_id, matched_value in connection.execute(
            "SELECT step_index, rule_id, matched_value FROM signal_hit"
            " WHERE trajectory_id = ? AND step_index BETWEEN ? AND ?"
            " ORDER BY step_index, rule_id, matched_value",
            (trajectory_id, start_step, end_step),
        ):
            hits.setdefault(step_index, []).append(
                {"matched_value": matched_value, "rule_id": rule_id}
            )
        steps = []
        for step_index, role, role_kind, content in rows[: max_steps or len(rows)]:
            preview = content if max_chars is None else content[:max_chars]
            steps.append(
                {
                    "content": preview,
                    "hits": hits.get(step_index, []),
                    "preview_truncated": len(preview) < len(content),
                    "role": role,
                    "role_kind": role_kind,
                    "step_index": step_index,
                }
            )
        annotation = connection.execute(
            "SELECT failure_summary, root_cause_failure_id, root_cause_step,"
            " root_cause_reason FROM trajectory WHERE trajectory_id = ?",
            (trajectory_id,),
        ).fetchone()
        return {
            "command": "show",
            "failure_summary": annotation[0],
            "root_cause_failure_id": annotation[1],
            "root_cause_reason": annotation[3],
            "root_cause_step": annotation[2],
            "split": split,
            "status": "ok",
            "steps": steps,
            "steps_omitted": len(rows) - len(steps),
            "trajectory_id": trajectory_id,
            "window": {
                "char_count": char_count,
                "end_step": end_step,
                "event_count": event_count,
                "start_step": start_step,
                "window_id": window_id,
            },
        }
    finally:
        connection.close()


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _run_profile(arguments: argparse.Namespace) -> dict[str, Any]:
    return profile_dataset(arguments.dataset_dir, arguments.out)


def _run_recall(arguments: argparse.Namespace) -> dict[str, Any]:
    return recall_dataset(arguments.dataset_dir, arguments.out, arguments.rules)


def _run_verify(arguments: argparse.Namespace) -> dict[str, Any]:
    return verify_bundle(arguments.bundle_dir)


def _run_all(arguments: argparse.Namespace) -> dict[str, Any]:
    profile = profile_dataset(arguments.dataset_dir, arguments.out)
    recall = recall_dataset(arguments.dataset_dir, arguments.out, arguments.rules)
    verification = verify_bundle(arguments.out)
    return {
        "command": "run",
        "profile": profile,
        "recall": recall,
        "status": verification["status"],
        "verify": verification,
    }


def _run_show(arguments: argparse.Namespace) -> dict[str, Any]:
    return show_trajectory(
        arguments.bundle_dir,
        arguments.trajectory_id,
        max_steps=arguments.max_steps,
        max_chars=arguments.max_chars,
    )


_COMMANDS = {
    "profile": _run_profile,
    "recall": _run_recall,
    "run": _run_all,
    "show": _run_show,
    "verify": _run_verify,
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name in ("profile", "recall", "run"):
        stage = subcommands.add_parser(name)
        stage.add_argument("--dataset-dir", required=True, type=Path)
        stage.add_argument("--out", required=True, type=Path)
        if name != "profile":
            stage.add_argument("--rules", type=Path, default=None)
    verify = subcommands.add_parser("verify")
    verify.add_argument("--bundle-dir", required=True, type=Path)
    show = subcommands.add_parser("show")
    show.add_argument("--bundle-dir", required=True, type=Path)
    show.add_argument("--trajectory-id", default=None)
    show.add_argument("--max-steps", type=int, default=None)
    show.add_argument("--max-chars", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    command = _COMMANDS[arguments.command]
    try:
        summary = command(arguments)
    except ProfileError as error:
        if arguments.command in STAGES and hasattr(arguments, "out"):
            _write_failure_manifest(Path(arguments.out), arguments.command, error)
        print(f"{arguments.command}: {error}", file=sys.stderr)
        return 1
    sys.stdout.buffer.write(_canonical_json(summary) + b"\n")
    return 0 if summary.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
