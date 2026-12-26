"""Deterministic, actual-data-first profiling for a local SWE-chat dataset."""

from __future__ import annotations

import argparse
import datetime
import decimal
import hashlib
import json
import math
import os
import shlex
import sqlite3
import struct
import sys
import tempfile
import unicodedata
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from time import monotonic
from typing import Any

import duckdb

PROFILE_VERSION = "swe-chat-profile-v1"
SCHEMA_CONTRACT_VERSION = "swe-chat-schema-contract-v1"
MANIFEST_VERSION = "swe-chat-stage-manifest-v1"
CHECKPOINT_FORMAT_VERSION = "swe-chat-recall-checkpoint-v1"
RULES_PATH = Path(__file__).with_name("rules.v1.json")
# The SWE-chat dataset's own terms, carried into every bundle we hand on.
SOURCE_LICENSE = "ODC-By-1.0"
STAGES = ("profile", "pilot", "recall", "materialize", "verify")
# The five research hashes plus the runtime resume guard of plan §三. A stage
# records the subset it knows; a downstream stage requires every value it needs
# to be present and identical.
RESUME_GUARD_FIELDS = (
    "checkpoint_format_version",
    "dataset_hash",
    "implementation_hash",
    "matching_hash",
    "rules_hash",
    "schema_hash",
    "window_hash",
)
INTERRUPT_LITERALS = (
    "[Request interrupted by user]",
    "[Request interrupted by user for tool use]",
)
DECLARED_PRIMARY_KEYS = {
    "conversations": "turn_id",
    "sessions": "session_id",
    "session_logs": "session_id",
    "checkpoints": "checkpoint_pk",
    "commits": "commit_sha",
    "repositories": "repo_id",
}


class ProfileError(RuntimeError):
    """A concise, safe-to-report input or output problem."""


class ProgressReporter:
    """Write sparse progress only at stage boundaries or after a minute."""

    def __init__(self) -> None:
        self._last_report = 0.0

    def report(self, message: str, *, boundary: bool = False) -> None:
        now = monotonic()
        if boundary or now - self._last_report >= 60:
            print(f"profile: {message}", file=sys.stderr)
            self._last_report = now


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


RULES_SCHEMA_VERSION = "rules-v1"
# The single text normalization every pattern rule applies; see normalize_text.
NORMALIZATION_VERSION = "nfkc-casefold-collapse-v1"
DEFAULT_MEMORY_LIMIT = "2GiB"
_RECALL_BASE_RULE_FIELDS = {
    "enabled_by_default",
    "fields",
    "match",
    "rule_id",
    "signal_origin",
}
_MATCH_VALUE_FIELD = {
    "artifact_file_path": "literals",
    "assistant_text_patterns": "patterns",
    "command_patterns": "patterns",
    "content_literal": "literals",
    "disabled": "literals",
    "pushback_literal": "literals",
    "pushback_unknown_nonempty": "literals",
    "queue_literal": "literals",
    "repeated_normalized_command": "literals",
    "tool_result_error": "patterns",
    "user_text_patterns": "patterns",
}
# ``patterns`` are tunable natural-language wordlists and live in rules.v1.json,
# where rules_hash keeps them auditable. ``literals`` stay pinned here because
# they are dataset enum values and exact agent markers, not phrasing choices.
_TUNABLE_VALUE_MATCHES = frozenset(
    match for match, field in _MATCH_VALUE_FIELD.items() if field == "patterns"
)
# R1 mirrors the label schema the dataset's own classifier prompt authorises
# (paper §E.2.4): correction, rejection, failure_report, non_pushback. The
# README's requirement_change and pacing_complaint were never emitted, and
# takeover/pushback are out-of-schema values the 9B model produced; both kinds
# stay recallable through R1.unknown_nonempty rather than becoming fake classes.
_RULE_CONTRACTS = {
    "R1.correction": (
        "pushback_literal",
        "dataset_llm_annotation",
        ("prompt_pushback",),
        True,
        ("correction",),
        None,
    ),
    "R1.rejection": (
        "pushback_literal",
        "dataset_llm_annotation",
        ("prompt_pushback",),
        True,
        ("rejection",),
        None,
    ),
    "R1.failure_report": (
        "pushback_literal",
        "dataset_llm_annotation",
        ("prompt_pushback",),
        True,
        ("failure_report",),
        None,
    ),
    "R1.unknown_nonempty": (
        "pushback_unknown_nonempty",
        "dataset_llm_annotation",
        ("prompt_pushback",),
        True,
        (
            "correction",
            "rejection",
            "failure_report",
        ),
        ("non_pushback",),
    ),
    "R2.user_prompt_text": (
        "user_text_patterns",
        "independent_script",
        ("content",),
        True,
        None,
        None,
    ),
    "R3.interrupt_user": (
        "content_literal",
        "independent_script",
        ("content",),
        True,
        ("[Request interrupted by user]",),
        None,
    ),
    "R3.interrupt_user_for_tool_use": (
        "content_literal",
        "independent_script",
        ("content",),
        True,
        ("[Request interrupted by user for tool use]",),
        None,
    ),
    "R3.queue_user_prompt_discarded": (
        "queue_literal",
        "independent_script",
        ("queue_op_subtype",),
        True,
        ("user_prompt_discarded",),
        None,
    ),
    "R4.self_correction": (
        "assistant_text_patterns",
        "independent_script",
        ("content",),
        True,
        None,
        None,
    ),
    "R5.tool_error": (
        "tool_result_error",
        "independent_script",
        ("content",),
        True,
        None,
        None,
    ),
    "R5.rollback_command": (
        "command_patterns",
        "independent_script",
        ("command",),
        True,
        None,
        None,
    ),
    "R5.repeated_normalized_command": (
        "repeated_normalized_command",
        "independent_script",
        ("command",),
        True,
        ("adjacent normalized command",),
        None,
    ),
    "R6.agent_change_overwritten": (
        "artifact_file_path",
        "artifact",
        ("file_path",),
        True,
        ("human_only",),
        None,
    ),
    "R6.agent_change_uncommitted": (
        "artifact_file_path",
        "artifact",
        ("file_path",),
        True,
        ("absent_from_file_attribution",),
        None,
    ),
    "R7.cross_session_evidence": (
        "disabled",
        "cross_session",
        ("cross_session",),
        False,
        ("cross_session_evidence",),
        None,
    ),
}
# The actual turn_type enum, confirmed against conversations.parquet:
# tool_use carries command/tool_name, tool_result carries the outcome.
_TOOL_TURN_TYPES = {"tool_use", "tool_result"}


class SignalHits(list[dict[str, Any]]):
    """A deterministic list of actual hits with core-stage availability."""

    def __init__(self, values: list[dict[str, Any]], availability: dict[str, dict[str, str]]):
        super().__init__(values)
        self.availability = availability


def normalize_text(value: str) -> str:
    """NFKC-normalize, casefold, and collapse Unicode whitespace."""
    if not isinstance(value, str):
        raise TypeError("text must be a string")
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _recall_sort_text(value: Any) -> bytes:
    if value is None:
        return b""
    if isinstance(value, str):
        return value.encode("utf-8")
    if isinstance(value, (bool, int, float)):
        return _canonical_json(value)
    return repr(value).encode("utf-8")


def _recall_turn_key(value: Any) -> tuple[int, Any]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (0, value)
    if value is None:
        return (2, b"")
    return (1, _recall_sort_text(value))


def _nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _event_identity(record: dict[str, Any]) -> str:
    turn_id = record.get("turn_id")
    if _nonempty_string(turn_id):
        return turn_id
    source_locator = record.get("source_locator")
    if _nonempty_string(source_locator):
        return source_locator
    raise ProfileError("event requires a nonempty turn_id or source_locator")


def _physical_key(record: dict[str, Any]) -> tuple[str, str]:
    return record["session_id"], _event_identity(record)


def _validate_event(event: Any) -> dict[str, Any]:
    if not isinstance(event, dict):
        raise ProfileError("event must be a dictionary")
    row = dict(event)
    if not _nonempty_string(row.get("session_id")):
        raise ProfileError("event session_id must be a nonempty string")
    turn_number = row.get("turn_number")
    if type(turn_number) is not int or turn_number < 0:
        raise ProfileError("event turn_number must be a nonnegative integer")
    for field in ("turn_id", "source_locator"):
        value = row.get(field)
        if value is not None and not isinstance(value, str):
            raise ProfileError(f"event {field} must be a string or null")
    identity = _event_identity(row)
    supplied_identity = row.get("event_identity")
    if supplied_identity is not None and supplied_identity != identity:
        raise ProfileError("event event_identity does not match its physical identity")
    return row


def _validated_events(events: Any) -> list[dict[str, Any]]:
    try:
        iterator = iter(events)
    except TypeError as error:
        raise ProfileError("events must be iterable") from error
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for event in iterator:
        row = _validate_event(event)
        key = _physical_key(row)
        if key in by_key:
            if row != by_key[key]:
                raise ProfileError("conflicting event payload for physical identity")
            continue
        by_key[key] = row
    return sorted(by_key.values(), key=_event_sort_key)


def _source_locator(event: dict[str, Any]) -> str:
    locator = event.get("source_locator")
    if _nonempty_string(locator):
        return locator
    return _event_identity(event)


def _event_sort_key(event: dict[str, Any]) -> tuple[bytes, int, bytes]:
    session_id, identity = _physical_key(event)
    return (
        session_id.encode("utf-8"),
        event["turn_number"],
        identity.encode("utf-8"),
    )


def _hit_identity(hit: dict[str, Any]) -> str:
    identity = hit.get("event_identity")
    if _nonempty_string(identity):
        if _nonempty_string(hit.get("turn_id")) or _nonempty_string(hit.get("source_locator")):
            if identity != _event_identity(hit):
                raise ProfileError("hit event_identity does not match its physical identity")
        return identity
    return _event_identity(hit)


def _hit_physical_key(hit: dict[str, Any]) -> tuple[str, str]:
    return hit["session_id"], _hit_identity(hit)


def _validate_hit(hit: Any, *, require_turn_number: bool) -> dict[str, Any]:
    if not isinstance(hit, dict):
        raise ProfileError("hit must be a dictionary")
    row = dict(hit)
    if not _nonempty_string(row.get("session_id")):
        raise ProfileError("hit session_id must be a nonempty string")
    for field in ("turn_id", "source_locator", "event_identity"):
        value = row.get(field)
        if value is not None and not isinstance(value, str):
            raise ProfileError(f"hit {field} must be a string or null")
    _hit_identity(row)
    if not _nonempty_string(row.get("rule_id")):
        raise ProfileError("hit rule_id must be a nonempty string")
    if require_turn_number:
        turn_number = row.get("turn_number")
        if type(turn_number) is not int or turn_number < 0:
            raise ProfileError("hit turn_number must be a nonnegative integer")
    return row


def _deduplicate_hits(hits: Any, *, require_turn_number: bool) -> list[dict[str, Any]]:
    try:
        iterator = iter(hits)
    except TypeError as error:
        raise ProfileError("hits must be iterable") from error
    by_key: dict[tuple[tuple[str, str], str], dict[str, Any]] = {}
    for hit in iterator:
        row = _validate_hit(hit, require_turn_number=require_turn_number)
        key = (_hit_physical_key(row), row["rule_id"])
        if key in by_key:
            if row != by_key[key]:
                raise ProfileError("conflicting hit payload for physical identity and rule")
            continue
        by_key[key] = row
    rows = list(by_key.values())
    if require_turn_number:
        rows.sort(key=_hit_sort_key)
    return rows


def _hit_sort_key(hit: dict[str, Any]) -> tuple[bytes, int, bytes, bytes]:
    session_id, identity = _hit_physical_key(hit)
    return (
        session_id.encode("utf-8"),
        hit["turn_number"],
        identity.encode("utf-8"),
        hit["rule_id"].encode("utf-8"),
    )


def _nonempty_value(value: Any) -> bool:
    return value is not None and (not isinstance(value, str) or bool(value.strip()))


def _is_tool_event(event: dict[str, Any]) -> bool:
    return event.get("turn_type") in _TOOL_TURN_TYPES or event.get("tool_name") is not None


def _normalized_command(event: dict[str, Any]) -> str | None:
    command = event.get("command")
    if not isinstance(command, str) or not command.strip() or not _is_tool_event(event):
        return None
    return normalize_text(command)


def _rollback_command_match(event: dict[str, Any]) -> str | None:
    command = event.get("command")
    argv = event.get("command_argv")
    if (
        not _is_tool_event(event)
        or not isinstance(command, str)
        or not command.strip()
        or not isinstance(argv, list)
        or not argv
        or not all(isinstance(token, str) for token in argv)
    ):
        return None
    normalized_argv = [normalize_text(token) for token in argv]
    if normalized_argv[:2] == ["git", "revert"]:
        return "git revert"
    if normalized_argv[:3] == ["git", "reset", "--hard"]:
        return "git reset --hard"
    if normalized_argv[:3] == ["git", "checkout", "--"]:
        return "git checkout --"
    if normalized_argv[0] in {"revert", "rollback"}:
        return normalized_argv[0]
    return None


def _hit(
    event: dict[str, Any],
    rule: dict[str, Any],
    raw_field: str,
    raw_value: Any,
    normalized_match: str,
) -> dict[str, Any]:
    excerpt = raw_value if isinstance(raw_value, str) else str(raw_value)
    return {
        "excerpt": excerpt,
        "normalized_match": normalized_match,
        "raw_field": raw_field,
        "raw_value": raw_value,
        "rule_id": rule["rule_id"],
        "session_id": event.get("session_id"),
        "signal_origin": rule["signal_origin"],
        "event_identity": _event_identity(event),
        "source_locator": _source_locator(event),
        "source_row": dict(event),
        "turn_id": event.get("turn_id"),
        "turn_number": event.get("turn_number"),
    }


def load_rules(path: Path) -> tuple[list[dict[str, Any]], str]:
    """Load a strict rules-v1 document and derive its canonical typed hash."""
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ProfileError("malformed rules JSON") from error
    if not isinstance(document, dict) or set(document) != {"schema_version", "rules"}:
        raise ProfileError("rules must be a rules-v1 object")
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
        raise ProfileError("rules must contain the exact rules-v1 rule IDs")

    validated: list[dict[str, Any]] = []
    for rule in rules:
        if not _RECALL_BASE_RULE_FIELDS <= set(rule):
            raise ProfileError("rule is missing required fields")
        match = rule["match"]
        if not isinstance(match, str) or not match or match not in _MATCH_VALUE_FIELD:
            raise ProfileError("rule matcher is invalid")
        value_field = _MATCH_VALUE_FIELD[match]
        allowed_fields = _RECALL_BASE_RULE_FIELDS | {value_field}
        if match == "pushback_unknown_nonempty":
            allowed_fields.add("excluded_literals")
        if set(rule) != allowed_fields:
            raise ProfileError("rule contains missing or unexpected configuration")

        (
            expected_match,
            expected_origin,
            expected_fields,
            expected_enabled,
            expected_values,
            expected_excluded,
        ) = _RULE_CONTRACTS[rule["rule_id"]]
        if match != expected_match:
            raise ProfileError("rule matcher does not match its rule ID")
        if rule["signal_origin"] != expected_origin:
            raise ProfileError("rule signal origin does not match its rule ID")
        if rule["fields"] != list(expected_fields) or not all(
            isinstance(field, str) and field for field in rule["fields"]
        ):
            raise ProfileError("rule fields do not match its rule ID")
        if type(rule["enabled_by_default"]) is not bool:
            raise ProfileError("rule enabled flag must be boolean")
        if rule["enabled_by_default"] is not expected_enabled:
            raise ProfileError("rule enabled flag does not match its rule ID")
        values = rule[value_field]
        if not isinstance(values, list) or not values or not all(
            isinstance(value, str) and bool(value.strip()) for value in values
        ):
            raise ProfileError(f"rule {value_field} must be nonempty strings")
        if match not in _TUNABLE_VALUE_MATCHES and tuple(values) != expected_values:
            raise ProfileError(f"rule {value_field} do not match its canonical sequence")
        if match == "pushback_unknown_nonempty":
            excluded = rule["excluded_literals"]
            if not isinstance(excluded, list) or not excluded or not all(
                isinstance(value, str) and bool(value.strip()) for value in excluded
            ):
                raise ProfileError("rule excluded literals must be nonempty strings")
            if tuple(excluded) != expected_excluded:
                raise ProfileError("rule excluded literals do not match its canonical sequence")
        validated.append(dict(rule))
    validated.sort(key=lambda rule: rule["rule_id"].encode("utf-8"))
    canonical_rules = {"schema_version": RULES_SCHEMA_VERSION, "rules": validated}
    return validated, canonical_hash(
        "rules-hash-v1", _canonical_json(canonical_rules).decode("utf-8")
    )


def signal_availability(availability: dict[str, Any] | None = None) -> dict[str, dict[str, str]]:
    """Report which rules the actual data did not let run.

    R7 stays off permanently: plan §七 requires explicit abandonment evidence,
    and nothing in this corpus records that a session was abandoned. Adjacency
    of user, repo and time is not evidence, so the reason is stated rather than
    approximated.
    """
    reported = {
        "R7.cross_session_evidence": {
            "reason": "disabled_insufficient_abandonment_evidence",
            "status": "disabled",
        },
    }
    if not availability:
        for rule_id in ("R6.agent_change_overwritten", "R6.agent_change_uncommitted"):
            reported[rule_id] = {
                "reason": "no artifact index was supplied to this recall",
                "status": "disabled",
            }
    return reported


def _rule_hit(
    event: dict[str, Any],
    rule: dict[str, Any],
    previous_event: dict[str, Any] | None,
    artifact_index: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    match = rule["match"]
    if match == "artifact_file_path":
        # conversations.file_path holds the same absolute paths as
        # agent_changes, so an artifact signal anchors on the turn that
        # actually touched the file rather than floating without a window.
        value = event.get("file_path")
        session_signals = (artifact_index or {}).get(event.get("session_id")) or {}
        signal = session_signals.get(value) if isinstance(value, str) else None
        if signal is not None and signal.get("rule_id") == rule["rule_id"]:
            return {
                **_hit(event, rule, "file_path", value, signal["commit_locator"]),
                "artifact_attribution": signal.get("attribution"),
                "artifact_commit_locator": signal["commit_locator"],
            }
        return None
    if match == "pushback_literal":
        value = event.get("prompt_pushback")
        for literal in rule.get("literals", []):
            if value == literal:
                return _hit(event, rule, "prompt_pushback", value, literal)
    elif match == "pushback_unknown_nonempty":
        value = event.get("prompt_pushback")
        normalized = normalize_text(value) if isinstance(value, str) else str(value)
        excluded = {normalize_text(item) for item in rule.get("excluded_literals", [])}
        known = {normalize_text(item) for item in rule.get("literals", [])}
        if _nonempty_value(value) and normalized not in excluded | known:
            return _hit(event, rule, "prompt_pushback", value, normalized)
    elif match == "user_text_patterns":
        value = event.get("content")
        if (
            event.get("role") == "user"
            and event.get("turn_type") == "user_prompt"
            and isinstance(value, str)
        ):
            normalized = normalize_text(value)
            for pattern in rule.get("patterns", []):
                normalized_pattern = normalize_text(pattern)
                if normalized_pattern in normalized:
                    return _hit(event, rule, "content", value, normalized_pattern)
    elif match == "content_literal":
        value = event.get("content")
        for literal in rule.get("literals", []):
            if value == literal:
                return _hit(event, rule, "content", value, literal)
    elif match == "queue_literal":
        value = event.get("queue_op_subtype")
        for literal in rule.get("literals", []):
            if value == literal:
                return _hit(event, rule, "queue_op_subtype", value, literal)
    elif match == "assistant_text_patterns":
        value = event.get("content")
        if (
            event.get("role") == "assistant"
            and event.get("turn_type") in {"assistant_thinking", "assistant_response"}
            and isinstance(value, str)
        ):
            normalized = normalize_text(value)
            for pattern in rule.get("patterns", []):
                normalized_pattern = normalize_text(pattern)
                if normalized_pattern in normalized:
                    return _hit(event, rule, "content", value, normalized_pattern)
    elif match == "tool_result_error":
        value = event.get("content")
        if event.get("turn_type") == "tool_result" and isinstance(value, str):
            normalized = normalize_text(value)
            for pattern in rule.get("patterns", []):
                normalized_pattern = normalize_text(pattern)
                if normalized_pattern in normalized:
                    return _hit(event, rule, "content", value, normalized_pattern)
    elif match == "command_patterns":
        matched_form = _rollback_command_match(event)
        if matched_form is not None:
            return _hit(
                event,
                rule,
                "command",
                event.get("command"),
                matched_form,
            )
    elif match == "repeated_normalized_command":
        normalized = _normalized_command(event)
        if normalized is not None and previous_event is not None:
            if normalized == _normalized_command(previous_event):
                return _hit(event, rule, "command", event.get("command"), normalized)
    return None


def evaluate_signal_hits(
    events: Any,
    rules: list[dict[str, Any]],
    availability: dict[str, Any] | None = None,
    *,
    artifact_signals: dict[str, dict[str, Any]] | None = None,
) -> SignalHits:
    """Evaluate independent rule hits without scoring or ranking them."""
    event_rows = _validated_events(events)
    enabled_rules = [rule for rule in rules if rule.get("enabled_by_default")]
    enabled_rules.sort(key=lambda rule: _recall_sort_text(rule.get("rule_id")))
    hits: list[dict[str, Any]] = []
    previous_by_session: dict[Any, dict[str, Any]] = {}
    for event in event_rows:
        session_id = event.get("session_id")
        previous_event = previous_by_session.get(session_id)
        for rule in enabled_rules:
            hit = _rule_hit(event, rule, previous_event, artifact_signals)
            if hit is not None:
                hits.append(hit)
        previous_by_session[session_id] = event
    unique_hits = _deduplicate_hits(hits, require_turn_number=True)
    return SignalHits(
        unique_hits, signal_availability(availability if artifact_signals is None else True)
    )


_CATCH_ALL_RULE_IDS = frozenset(
    rule_id
    for rule_id, contract in _RULE_CONTRACTS.items()
    if contract[0] == "pushback_unknown_nonempty"
)


def summarize_out_of_schema_signals(hits: Any) -> dict[str, dict[str, int]]:
    """Count catch-all hits by their actual value, per plan B2.

    The dataset's classifier emitted labels its own prompt did not authorise
    (``takeover``, ``pushback``). They are recalled by the catch-all rule, so
    the run summary has to say which values that rule actually absorbed rather
    than reporting one opaque total.
    """
    counts: defaultdict[str, defaultdict[str, int]] = defaultdict(lambda: defaultdict(int))
    for hit in _deduplicate_hits(hits, require_turn_number=False):
        rule_id = str(hit.get("rule_id"))
        if rule_id in _CATCH_ALL_RULE_IDS:
            raw_value = hit.get("raw_value")
            value = raw_value if isinstance(raw_value, str) else str(raw_value)
            counts[rule_id][value] += 1
    return {
        rule_id: dict(sorted(values.items(), key=lambda item: item[0].encode("utf-8")))
        for rule_id, values in sorted(counts.items(), key=lambda item: item[0].encode("utf-8"))
    }


def audit_signal_sources(hits: Any) -> dict[str, Any]:
    """Count signal provenance by source row, without reporting research rates."""
    by_source: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for hit in _deduplicate_hits(hits, require_turn_number=False):
        by_source[_hit_physical_key(hit)].append(hit)
    counts = {
        "both": 0,
        "dataset_llm_annotation_only": 0,
        "independent_script_or_artifact_only": 0,
    }
    overlaps: defaultdict[str, int] = defaultdict(int)
    for source_hits in by_source.values():
        origins = {hit.get("signal_origin") for hit in source_hits}
        annotation = "dataset_llm_annotation" in origins
        independent = bool(origins & {"independent_script", "artifact"})
        if annotation and independent:
            counts["both"] += 1
            for rule_id in {str(hit.get("rule_id")) for hit in source_hits}:
                overlaps[rule_id] += 1
        elif annotation:
            counts["dataset_llm_annotation_only"] += 1
        elif independent:
            counts["independent_script_or_artifact_only"] += 1
    return {
        "per_rule_overlaps": [
            {"overlap_count": count, "rule_id": rule_id}
            for rule_id, count in sorted(overlaps.items(), key=lambda item: item[0].encode("utf-8"))
        ],
        "pipeline_provenance": counts,
    }


# v1 kept one control window per session, anchored on a user message, and
# deleted the controls nothing matched. v2 gives every eligible task a window
# spanning the work that message opened, and retains the whole pool. The two
# are not comparable and must not share a matching_hash.
CONTROL_MATCHING_VERSION = "control-matching-v2"
# Plan §六: an agent with fewer valid sessions than this borrows the global Q75.
CONTROL_MIN_AGENT_SAMPLE = 20


def control_matching_policy() -> dict[str, Any]:
    """State the control policy of plan §六 and §九 as one hashable document."""
    return {
        "control_anchors": "every_eligible_user_prompt_whose_task_holds_work",
        "control_window_span": "the_message_through_the_end_of_the_task_it_opens",
        "distance": "abs(log1p(event_count) delta) + abs(log1p(char_count) delta)",
        "match_levels": ["repo_and_agent", "agent"],
        "min_agent_sample": CONTROL_MIN_AGENT_SAMPLE,
        "policy_version": CONTROL_MATCHING_VERSION,
        "unmatched_controls": "retained",
        "retention_metric": "code_survival_rate",
        "retention_threshold": "agent_q75_else_global_q75",
        "reuse_controls": False,
        "tie_break": "canonical_hash(candidate_control_tiebreak, candidate_id, control_id)",
    }


def matching_hash(policy: dict[str, Any]) -> str:
    """Hash the matching policy itself; measured thresholds are reported apart."""
    return canonical_hash("matching-hash-v1", _canonical_json(policy).decode("utf-8"))


def control_thresholds(retention: dict[str, Any]) -> dict[str | None, float]:
    """Map each agent to the survival rate a control session must reach.

    Measured caveat worth carrying: every agent's Q75 in this corpus is
    exactly 1.0, so the threshold admits 65.5% of valid sessions. That is
    recorded rather than replaced, because inventing a different cut would be
    harder to defend than a clean "the agent's code was never touched again".
    """
    if retention.get("status") != "available":
        return {}
    global_q75 = retention.get("global_q75")
    if not isinstance(global_q75, (int, float)):
        return {}
    thresholds: dict[str | None, float] = {None: float(global_q75)}
    for item in retention.get("per_agent", []):
        sample_count = item.get("sample_count")
        q75 = item.get("q75")
        usable = (
            isinstance(sample_count, int)
            and sample_count >= CONTROL_MIN_AGENT_SAMPLE
            and isinstance(q75, (int, float))
        )
        thresholds[item["agent"]] = float(q75) if usable else float(global_q75)
    return thresholds


def _eligible_control_prompt(event: dict[str, Any]) -> bool:
    """A user message clean enough to open a control window."""
    if event.get("turn_type") != "user_prompt" or event.get("role") != "user":
        return False
    if not _nonempty_string(event.get("content")) or bool(event.get("is_continuation")):
        return False
    pushback = event.get("prompt_pushback")
    return pushback is None or pushback == "non_pushback"


def control_anchors(
    events: Any, boundary_policy: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Anchor one control window on the last event of each eligible task.

    Every eligible user message yields a window, with no cap: any cap is a
    number the paper would have to justify, and keeping one per session made
    controls one-per-session while candidates are one-per-window. That
    asymmetry, not a shortage of clean sessions, is what starved the pool.

    The anchor is the end of the task a message opens, not the message itself.
    Anchoring on the message builds the task it *closes*, which leaves the
    session's first message with nothing before it and the last task's work in
    no window at all: 20 of the pilot's 48 controls came out as a lone user
    message holding zero agent behaviour. Ending each window where the next
    task begins also makes control windows disjoint, so they need none of the
    merging the candidate anchors require.

    A task with no event after its message is skipped -- there is no agent
    behaviour in it to compare against.
    """
    ordered = list(events)
    policy = boundary_policy or {}
    boundaries = [
        index
        for index, event in enumerate(ordered)
        if _is_task_boundary(event, policy)[0]
    ]
    anchors: list[dict[str, Any]] = []
    for position, index in enumerate(boundaries):
        if not _eligible_control_prompt(ordered[index]):
            continue
        end = (
            boundaries[position + 1] - 1
            if position + 1 < len(boundaries)
            else len(ordered) - 1
        )
        if end <= index:
            continue
        anchors.append(ordered[end])
    return anchors


def _size_distance(candidate: dict[str, Any], control: dict[str, Any]) -> float:
    return abs(
        math.log1p(candidate["event_count"]) - math.log1p(control["event_count"])
    ) + abs(math.log1p(candidate["char_count"]) - math.log1p(control["char_count"]))


def match_control_windows(
    candidates: Any, controls: Any
) -> tuple[list[dict[str, Any]], list[str]]:
    """Match candidates to controls deterministically, per plan §九.3.

    Candidates are ordered by ``window_id`` first, so the result does not
    depend on read order, batch size or thread count. A control is never
    reused and the levels never widen past ``agent``: a candidate with no
    same-agent control stays unmatched rather than being paired with anything.
    """
    ordered = sorted(candidates, key=lambda window: window["window_id"].encode("utf-8"))
    available = {control["window_id"]: control for control in controls}
    matches: list[dict[str, Any]] = []
    unmatched: list[str] = []
    for candidate in ordered:
        chosen: dict[str, Any] | None = None
        level = ""
        for level_name in ("repo_and_agent", "agent"):
            pool = [
                control
                for control in available.values()
                if control.get("agent") == candidate.get("agent")
                and (
                    level_name == "agent"
                    or control.get("repo_id") == candidate.get("repo_id")
                )
            ]
            if not pool:
                continue
            chosen = min(
                pool,
                key=lambda control: (
                    _size_distance(candidate, control),
                    canonical_hash(
                        "candidate_control_tiebreak",
                        candidate["window_id"],
                        control["window_id"],
                    ).encode("utf-8"),
                ),
            )
            level = level_name
            break
        if chosen is None:
            unmatched.append(candidate["window_id"])
            continue
        del available[chosen["window_id"]]
        matches.append(
            {
                "agent_id": candidate.get("agent"),
                "candidate_char_count": candidate["char_count"],
                "candidate_event_count": candidate["event_count"],
                "candidate_id": candidate["window_id"],
                "control_char_count": chosen["char_count"],
                "control_event_count": chosen["event_count"],
                "control_id": chosen["window_id"],
                "match_level": level,
                "repo_id": candidate.get("repo_id"),
                "size_distance": _size_distance(candidate, chosen),
            }
        )
    return matches, unmatched


WINDOW_POLICY_VERSION = "window-policy-v1"


def window_policy(profile: dict[str, Any]) -> dict[str, Any]:
    """Decide the boundary policy from measured evidence, per plan §八.2.

    ``user_prompt_delivered`` may start a window only when it actually carries
    the user's task text. In the real corpus every one of its 169,517 rows is
    ``queue_operation``/``metadata`` with empty content, and a single session
    pairs 68,940 of them with three real prompts, so treating them as
    boundaries would shatter windows around starts that say nothing.
    """
    evidence = (profile.get("conversations") or {}).get("delivered_boundary") or {}
    delivered_rows = evidence.get("delivered_rows")
    nonempty_rows = evidence.get("delivered_nonempty_content_rows")
    duplicate_rows = evidence.get("delivered_duplicate_of_user_prompt_rows")
    delivered_is_boundary = (
        evidence.get("status") == "available"
        and isinstance(delivered_rows, int)
        and delivered_rows > 0
        and delivered_rows == nonempty_rows
        and duplicate_rows == 0
    )
    return {
        "delivered_is_task_boundary": delivered_is_boundary,
        "evidence": evidence,
        "policy_version": WINDOW_POLICY_VERSION,
    }


def window_hash(policy: dict[str, Any]) -> str:
    """Hash the boundary policy itself; measured evidence is reported, not hashed."""
    configuration = {
        key: value for key, value in policy.items() if key != "evidence"
    }
    return canonical_hash("window-hash-v1", _canonical_json(configuration).decode("utf-8"))


def _is_task_boundary(event: dict[str, Any], policy: dict[str, Any]) -> tuple[bool, str]:
    if event.get("role") == "user" and event.get("turn_type") == "user_prompt":
        return True, "user_task_boundary"
    delivered = event.get("queue_op_subtype") == "user_prompt_delivered" or event.get(
        "turn_type"
    ) == "user_prompt_delivered"
    if delivered and bool(policy.get("delivered_is_task_boundary")):
        return True, "delivered_task_boundary"
    return False, ""


def _boundary_index_table(
    events: list[dict[str, Any]], policy: dict[str, Any]
) -> list[tuple[int, str]]:
    """Map each index to the nearest task boundary strictly before it.

    An anchor that is itself a user task message must not become its own start,
    otherwise every pushback, user-text and interrupt window would collapse to
    the single event carrying the complaint.
    """
    table: list[tuple[int, str]] = []
    last_index = 0
    last_status = "boundary_fallback"
    for index, event in enumerate(events):
        table.append((last_index, last_status))
        is_boundary, status = _is_task_boundary(event, policy)
        if is_boundary:
            last_index = index
            last_status = status
    return table


def recover_candidate_windows(
    events: Any,
    hits: Any,
    dataset_hash: str,
    rules_hash: str,
    boundary_policy: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Recover deterministic, session-contained candidate windows around hits."""
    del rules_hash
    policy = boundary_policy or {}
    events_by_session: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in _validated_events(events):
        events_by_session[event["session_id"]].append(event)
    for session_events in events_by_session.values():
        session_events.sort(key=_event_sort_key)

    identity_indexes: dict[tuple[str, str], tuple[str, int]] = {}
    boundaries_by_session: dict[str, list[tuple[int, str]]] = {}
    for session_id, session_events in events_by_session.items():
        boundaries_by_session[session_id] = _boundary_index_table(session_events, policy)
        for index, event in enumerate(session_events):
            identity_indexes[_physical_key(event)] = (session_id, index)

    intervals_by_session: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for hit in _deduplicate_hits(hits, require_turn_number=True):
        location = identity_indexes.get(_hit_physical_key(hit))
        if location is None:
            raise ProfileError("hit physical identity has no matching event")
        session_id, anchor_index = location
        session_events = events_by_session[session_id]
        if hit["turn_number"] != session_events[anchor_index]["turn_number"]:
            raise ProfileError("hit turn_number does not match its physical event")
        start_index, boundary_status = boundaries_by_session[session_id][anchor_index]
        intervals_by_session[session_id].append(
            {
                "boundary_status": boundary_status,
                "end_index": anchor_index,
                "hits": [dict(hit)],
                "start_index": start_index,
            }
        )

    windows: list[dict[str, Any]] = []
    for session_id, intervals in intervals_by_session.items():
        session_events = events_by_session[session_id]
        intervals.sort(key=lambda item: (item["start_index"], item["end_index"]))
        merged: list[dict[str, Any]] = []
        for interval in intervals:
            if merged and interval["start_index"] <= merged[-1]["end_index"]:
                merged[-1]["end_index"] = max(merged[-1]["end_index"], interval["end_index"])
                merged[-1]["hits"].extend(interval["hits"])
            else:
                merged.append(interval)
        for interval in merged:
            selected_events = session_events[interval["start_index"] : interval["end_index"] + 1]
            start_event = selected_events[0]
            anchor_event = selected_events[-1]
            start_turn = start_event.get("turn_number")
            end_turn = anchor_event.get("turn_number")
            signal_hits = sorted(interval["hits"], key=_hit_sort_key)
            windows.append(
                {
                    "anchor": {
                        "source_locator": _source_locator(anchor_event),
                        "turn_id": anchor_event.get("turn_id"),
                        "turn_number": end_turn,
                    },
                    "boundary_status": interval["boundary_status"],
                    "char_count": sum(
                        len(event["content"])
                        for event in selected_events
                        if isinstance(event.get("content"), str)
                    ),
                    "end_turn": end_turn,
                    "event_count": len(selected_events),
                    "events": selected_events,
                    "session_id": session_id,
                    "signal_hits": signal_hits,
                    "start_turn": start_turn,
                    "window_id": canonical_hash(
                        dataset_hash, session_id, start_turn, end_turn, "candidate"
                    ),
                    "window_kind": "candidate",
                }
            )
    windows.sort(
        key=lambda window: (
            _recall_sort_text(window["session_id"]),
            _recall_turn_key(window["start_turn"]),
            _recall_turn_key(window["end_turn"]),
        )
    )
    return windows


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _value_sort_key(value: Any) -> tuple[int, bytes]:
    if value is None:
        return (0, b"")
    return (1, _canonical_json(value))


def _sql_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


BUNDLE_SCHEMA_VERSION = "swe-chat-bundle-schema-v1"
# Plan §四 names the fifteen tables. ``window`` collides with the SQL keyword, so
# every statement quotes its identifiers rather than relying on bare names.
_BUNDLE_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE run_manifest (
        run_id TEXT PRIMARY KEY,
        dataset_hash TEXT NOT NULL,
        rules_hash TEXT NOT NULL,
        schema_hash TEXT NOT NULL,
        window_hash TEXT NOT NULL,
        -- Both are only knowable once control matching has run, so they stay
        -- null while status is 'running' and are filled in before 'complete'.
        matching_hash TEXT,
        run_identity_hash TEXT,
        implementation_hash TEXT NOT NULL,
        checkpoint_format_version TEXT NOT NULL,
        output_schema_implementation_version TEXT NOT NULL,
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
        byte_size INTEGER NOT NULL,
        sha256 TEXT NOT NULL,
        file_kind TEXT NOT NULL,
        row_count INTEGER,
        readable INTEGER NOT NULL CHECK (readable IN (0, 1)),
        error TEXT
    )
    """,
    """
    CREATE TABLE source_schema (
        source_schema_id INTEGER PRIMARY KEY,
        table_name TEXT NOT NULL,
        column_name TEXT NOT NULL,
        source_type TEXT NOT NULL,
        nullable INTEGER,
        null_count INTEGER,
        duplicate_count INTEGER,
        sqlite_type TEXT NOT NULL,
        UNIQUE (table_name, column_name)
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
    CREATE TABLE rule_definition (
        rule_id TEXT PRIMARY KEY,
        rule_version TEXT NOT NULL,
        signal_origin TEXT NOT NULL,
        fields_json TEXT NOT NULL,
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
    CREATE TABLE stage_metric (
        stage_metric_id INTEGER PRIMARY KEY,
        stage TEXT NOT NULL,
        metric_name TEXT NOT NULL,
        metric_value TEXT NOT NULL,
        UNIQUE (stage, metric_name)
    )
    """,
    """
    CREATE TABLE pipeline_error (
        pipeline_error_id INTEGER PRIMARY KEY,
        stage TEXT NOT NULL,
        severity TEXT NOT NULL CHECK (severity IN ('recoverable', 'fatal')),
        message TEXT NOT NULL,
        context_json TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE event (
        event_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        turn_id TEXT,
        turn_number INTEGER,
        source_locator TEXT NOT NULL,
        turn_type TEXT,
        role TEXT,
        content TEXT,
        source_json TEXT NOT NULL,
        transcript_locator TEXT,
        transcript_line INTEGER,
        content_source TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE "window" (
        window_id TEXT PRIMARY KEY,
        window_kind TEXT NOT NULL CHECK (window_kind IN ('candidate', 'control')),
        session_id TEXT NOT NULL,
        start_turn INTEGER,
        end_turn INTEGER,
        anchor_turn INTEGER,
        anchor_event_id TEXT REFERENCES event (event_id),
        boundary_status TEXT NOT NULL,
        event_count INTEGER NOT NULL,
        char_count INTEGER NOT NULL,
        content_complete INTEGER NOT NULL CHECK (content_complete IN (0, 1))
    )
    """,
    """
    CREATE TABLE signal_hit (
        signal_hit_id INTEGER PRIMARY KEY,
        session_id TEXT NOT NULL,
        turn_id TEXT,
        source_locator TEXT NOT NULL,
        event_id TEXT NOT NULL REFERENCES event (event_id),
        rule_id TEXT NOT NULL REFERENCES rule_definition (rule_id),
        signal_origin TEXT NOT NULL,
        source_field TEXT NOT NULL,
        source_value TEXT,
        matched_text TEXT NOT NULL,
        UNIQUE (event_id, rule_id)
    )
    """,
    """
    CREATE TABLE window_signal (
        window_id TEXT NOT NULL REFERENCES "window" (window_id),
        signal_hit_id INTEGER NOT NULL REFERENCES signal_hit (signal_hit_id),
        session_id TEXT NOT NULL,
        turn_id TEXT,
        source_locator TEXT NOT NULL,
        rule_id TEXT NOT NULL REFERENCES rule_definition (rule_id),
        signal_origin TEXT NOT NULL,
        PRIMARY KEY (window_id, signal_hit_id)
    )
    """,
    """
    CREATE TABLE window_event (
        window_id TEXT NOT NULL REFERENCES "window" (window_id),
        event_id TEXT NOT NULL REFERENCES event (event_id),
        ordinal INTEGER NOT NULL,
        PRIMARY KEY (window_id, event_id),
        UNIQUE (window_id, ordinal)
    )
    """,
    """
    CREATE TABLE source_record (
        source_record_id INTEGER PRIMARY KEY,
        source_table TEXT NOT NULL,
        record_locator TEXT NOT NULL,
        session_id TEXT,
        repo_id TEXT,
        checkpoint_pk TEXT,
        commit_index INTEGER,
        record_json TEXT NOT NULL,
        availability TEXT NOT NULL
            CHECK (availability IN ('available', 'session_metadata_unavailable')),
        UNIQUE (source_table, record_locator)
    )
    """,
    """
    CREATE TABLE control_match (
        control_match_id INTEGER PRIMARY KEY,
        candidate_id TEXT NOT NULL UNIQUE REFERENCES "window" (window_id),
        control_id TEXT NOT NULL UNIQUE REFERENCES "window" (window_id),
        match_level TEXT NOT NULL,
        agent_id TEXT,
        repo_id TEXT,
        candidate_event_count INTEGER NOT NULL,
        control_event_count INTEGER NOT NULL,
        candidate_char_count INTEGER NOT NULL,
        control_char_count INTEGER NOT NULL,
        size_distance REAL NOT NULL,
        retention_metric TEXT NOT NULL,
        retention_value REAL
    )
    """,
    # Recovery state, deliberately outside content-hash-v1: a bundle that was
    # resumed and one that ran straight through describe the same corpus, so
    # how many attempts it took must not change the bundle's identity.
    """
    CREATE TABLE recall_checkpoint (
        session_id TEXT PRIMARY KEY,
        completed_at TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE resume_state (
        resume_state_id INTEGER PRIMARY KEY CHECK (resume_state_id = 1),
        checkpoint_format_version TEXT NOT NULL,
        dataset_hash TEXT NOT NULL,
        implementation_hash TEXT NOT NULL,
        matching_hash TEXT NOT NULL,
        rules_hash TEXT NOT NULL,
        schema_hash TEXT NOT NULL,
        window_hash TEXT NOT NULL,
        sessions_scanned INTEGER NOT NULL,
        max_session_events INTEGER NOT NULL,
        max_session_chars INTEGER NOT NULL
    )
    """,
    # A CHECK constraint cannot see another table, so the candidate-only rule of
    # plan §九.4 is enforced by triggers on both sides of the association.
    """
    CREATE TRIGGER window_signal_requires_candidate_insert
    BEFORE INSERT ON window_signal
    FOR EACH ROW
    WHEN (SELECT window_kind FROM "window" WHERE window_id = NEW.window_id) IS NOT 'candidate'
    BEGIN
        SELECT RAISE(ABORT, 'window_signal is limited to candidate windows');
    END
    """,
    """
    CREATE TRIGGER window_signal_requires_candidate_update
    BEFORE UPDATE ON window_signal
    FOR EACH ROW
    WHEN (SELECT window_kind FROM "window" WHERE window_id = NEW.window_id) IS NOT 'candidate'
    BEGIN
        SELECT RAISE(ABORT, 'window_signal is limited to candidate windows');
    END
    """,
    """
    CREATE TRIGGER window_stays_candidate_while_signalled
    BEFORE UPDATE OF window_kind ON "window"
    FOR EACH ROW
    WHEN NEW.window_kind <> 'candidate'
        AND EXISTS (SELECT 1 FROM window_signal WHERE window_id = NEW.window_id)
    BEGIN
        SELECT RAISE(ABORT, 'window_signal is limited to candidate windows');
    END
    """,
    'CREATE INDEX event_session_turn ON event (session_id, turn_number)',
    'CREATE INDEX window_session ON "window" (session_id, window_kind)',
    "CREATE INDEX signal_hit_rule ON signal_hit (rule_id)",
    "CREATE INDEX source_record_session ON source_record (source_table, session_id)",
)


CONTENT_HASH_VERSION = "content-hash-v1"
BUNDLE_MANIFEST_VERSION = "swe-chat-bundle-manifest-v1"
# Plan §十 fixes both the table order and the field projection of each table.
# Anything outside this projection -- run_id, timestamps, absolute paths,
# performance metrics, SQLite layout, insertion order -- is deliberately not
# part of the identity of a bundle's content.
_CONTENT_HASH_PROJECTION = (
    (
        "rule_availability",
        ("rule_id", "rule_version", "enabled", "disabled_reason", "missing_fields"),
    ),
    (
        "signal_hit",
        (
            "session_id",
            "turn_id",
            "source_locator",
            "rule_id",
            "signal_origin",
            "source_field",
            "source_value",
            "matched_text",
        ),
    ),
    (
        "window",
        (
            "window_id",
            "window_kind",
            "session_id",
            "start_turn",
            "end_turn",
            "anchor_turn",
            "boundary_status",
            "event_count",
            "char_count",
            "content_complete",
        ),
    ),
    (
        "window_signal",
        ("window_id", "session_id", "turn_id", "source_locator", "rule_id", "signal_origin"),
    ),
    (
        "event",
        (
            "event_id",
            "session_id",
            "turn_id",
            "turn_number",
            "source_locator",
            "turn_type",
            "role",
            "content",
            "source_json",
            "transcript_locator",
            "transcript_line",
            "content_source",
        ),
    ),
    ("window_event", ("window_id", "event_id", "ordinal")),
    (
        "control_match",
        (
            "candidate_id",
            "control_id",
            "match_level",
            "agent_id",
            "repo_id",
            "candidate_event_count",
            "control_event_count",
            "candidate_char_count",
            "control_char_count",
            "size_distance",
            "retention_metric",
            "retention_value",
        ),
    ),
)


def _length_prefixed(value: bytes) -> bytes:
    return struct.pack(">Q", len(value)) + value


def content_hash(connection: sqlite3.Connection) -> str:
    """Hash a bundle's semantic content, per plan §十.

    Two bundles built from the same dataset, rules and policies hash the same
    however they were written, so a recipient can check that what arrived is
    what was produced without trusting file layout or insertion order.
    """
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
    """Combine the five stable research inputs, per plan §三."""
    return canonical_hash(
        "run-identity-v1",
        guards["dataset_hash"],
        guards["rules_hash"],
        guards["schema_hash"],
        guards["window_hash"],
        guards["matching_hash"],
    )


def connect_bundle(path: Path) -> sqlite3.Connection:
    """Open a bundle database with foreign keys and durable writes enabled."""
    connection = sqlite3.connect(path, isolation_level=None)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA synchronous = FULL")
    return connection


def create_bundle_schema(connection: sqlite3.Connection) -> None:
    """Create the plan's fifteen tables, the recovery pair and the triggers."""
    for statement in _BUNDLE_SCHEMA_STATEMENTS:
        connection.execute(statement)


def materialize_rules(
    connection: sqlite3.Connection,
    rules: Any,
    availability: dict[str, dict[str, str]] | None = None,
) -> None:
    """Record every rule and whether the actual data let it run.

    ``signal_hit.rule_id`` is a foreign key into ``rule_definition``, so this
    must run before any window is written.
    """
    reported = availability if availability is not None else signal_availability()
    for rule in rules:
        rule_id = rule["rule_id"]
        values = {
            field: rule[field] for field in ("literals", "patterns", "excluded_literals")
            if field in rule
        }
        connection.execute(
            "INSERT OR REPLACE INTO rule_definition (rule_id, rule_version,"
            " signal_origin, fields_json, match_kind, normalization, values_json)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                rule_id,
                RULES_SCHEMA_VERSION,
                rule["signal_origin"],
                _canonical_json(list(rule["fields"])).decode("utf-8"),
                rule["match"],
                NORMALIZATION_VERSION,
                _canonical_json(values).decode("utf-8"),
            ),
        )
        state = reported.get(rule_id)
        enabled = bool(rule["enabled_by_default"]) and state is None
        connection.execute(
            "INSERT OR REPLACE INTO rule_availability (rule_id, rule_version, enabled,"
            " disabled_reason, missing_fields) VALUES (?, ?, ?, ?, ?)",
            (
                rule_id,
                RULES_SCHEMA_VERSION,
                1 if enabled else 0,
                None if state is None else state.get("reason"),
                _canonical_json(
                    [] if state is None else sorted(state.get("missing_fields", []))
                ).decode("utf-8"),
            ),
        )


_SOURCE_RECORD_TABLES = (
    "sessions",
    "session_logs",
    "checkpoints",
    "commits",
    "repositories",
)


def _json_list(value: Any) -> list[str]:
    """Read one of the dataset's JSON-encoded VARCHAR id lists defensively."""
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return []
    return [item for item in parsed if _nonempty_string(item)] if isinstance(parsed, list) else []


def _write_source_records(
    bundle: sqlite3.Connection,
    cursor: Any,
    source_table: str,
    columns: tuple[str, ...],
    locator: Any,
    *,
    batch_size: int = 200,
    collect: bool = True,
) -> tuple[int, list[dict[str, Any]]]:
    """Stream one source table into ``source_record``, keeping every field.

    ``collect`` is off for tables whose rows are large and never needed again,
    so a commit's full patch text does not also sit in Python memory.
    """
    written = 0
    records: list[dict[str, Any]] = []
    while True:
        rows = cursor.fetchmany(batch_size)
        if not rows:
            break
        for row in rows:
            record = {
                column: _json_safe_conversation_value(value)
                for column, value in zip(columns, row, strict=True)
            }
            bundle.execute(
                "INSERT OR REPLACE INTO source_record (source_table, record_locator,"
                " session_id, repo_id, checkpoint_pk, commit_index, record_json,"
                " availability) VALUES (?, ?, ?, ?, ?, ?, ?, 'available')",
                (
                    source_table,
                    locator(record),
                    record.get("session_id"),
                    record.get("repo_id"),
                    record.get("checkpoint_pk"),
                    record.get("commit_index"),
                    _canonical_json(record).decode("utf-8"),
                ),
            )
            written += 1
            if collect:
                records.append(record)
    return written, records


def _temporary_id_table(
    connection: duckdb.DuckDBPyConnection, name: str, values: Any
) -> None:
    connection.execute(f"CREATE OR REPLACE TEMP TABLE {name} (id VARCHAR)")
    rows = [(value,) for value in sorted(set(values), key=lambda item: item.encode("utf-8"))]
    if rows:
        connection.executemany(f"INSERT INTO {name} VALUES (?)", rows)


# Measured, not chosen: the widest column chunk outside the three big commit
# columns is 1.0 MB, and the smallest of those three is 281.9 MB, so anything
# in between separates them without naming them.
_WIDE_COLUMN_BYTES = 64 * 1024 * 1024


def _parquet_wide_columns(
    connection: duckdb.DuckDBPyConnection, path: Path, limit: int
) -> tuple[str, ...]:
    """Columns whose largest chunk is too big to be read beside another one."""
    rows = connection.execute(
        "SELECT path_in_schema FROM parquet_metadata(?) GROUP BY path_in_schema"
        " HAVING max(total_uncompressed_size) > ? ORDER BY path_in_schema",
        [str(path), int(limit)],
    ).fetchall()
    return tuple(str(row[0]) for row in rows)


def _parquet_row_group_bounds(
    connection: duckdb.DuckDBPyConnection, path: Path
) -> list[tuple[int, int]]:
    """Half-open row-number ranges, one per row group, covering the whole file."""
    rows = connection.execute(
        "SELECT row_group_id, max(row_group_num_rows) FROM parquet_metadata(?)"
        " GROUP BY row_group_id ORDER BY row_group_id",
        [str(path)],
    ).fetchall()
    bounds = []
    start = 0
    for _, num_rows in rows:
        bounds.append((start, start + int(num_rows)))
        start += int(num_rows)
    return bounds


def _write_wide_source_records(
    bundle: sqlite3.Connection,
    active: duckdb.DuckDBPyConnection,
    path: Path,
    source_table: str,
    key_columns: tuple[str, ...],
    locator: Any,
    row_filter: str,
    wide_column_bytes: int,
) -> int:
    """Read a table too wide to fetch in one piece, a column group at a time.

    Three columns dwarf the rest of ``commits.parquet``: ``file_attribution``,
    ``patch`` and ``agent_changes`` decompress to 1.7, 1.0 and 0.6 GB, and one
    row can hold 90 MB of them. DuckDB materializes a row group's whole column
    chunk to return any row in it, so ``SELECT *`` cannot fit under the 2 GiB
    limit however narrow the filter is. Both escapes were measured and both
    still failed on the same row group: narrowing the checkpoint list down to a
    single id, and slicing by row number. So each wide column is read on a pass
    of its own -- the way the profile step already reads them -- and the passes
    are rejoined on the record key rather than on row order. Working one row
    group at a time bounds what the assembled rows cost outside DuckDB.
    """
    all_columns = tuple(
        str(column[0])
        for column in active.execute(f"SELECT * FROM {_relation(path)} LIMIT 0").description
    )
    wide = tuple(
        column
        for column in _parquet_wide_columns(active, path, wide_column_bytes)
        if column in all_columns and column not in key_columns
    )
    narrow = tuple(column for column in all_columns if column not in wide)
    groups = [narrow, *((*key_columns, column) for column in wide)]
    relation = f"read_parquet({_sql_path(path)}, file_row_number=true)"
    written = 0
    for begin, end in _parquet_row_group_bounds(active, path):
        records: dict[tuple[Any, ...], dict[str, Any]] = {}
        for group in groups:
            projection = ", ".join(_sql_identifier(column) for column in group)
            cursor = active.execute(
                f"SELECT {projection} FROM {relation} WHERE file_row_number >= ?"
                f" AND file_row_number < ? AND {row_filter}",
                [begin, end],
            )
            while rows := cursor.fetchmany(200):
                for row in rows:
                    values = {
                        column: _json_safe_conversation_value(value)
                        for column, value in zip(group, row, strict=True)
                    }
                    key = tuple(values[column] for column in key_columns)
                    records.setdefault(key, {}).update(values)
        for key in sorted(records, key=lambda item: _canonical_json(list(item))):
            record = records[key]
            bundle.execute(
                "INSERT OR REPLACE INTO source_record (source_table, record_locator,"
                " session_id, repo_id, checkpoint_pk, commit_index, record_json,"
                " availability) VALUES (?, ?, ?, ?, ?, ?, ?, 'available')",
                (
                    source_table,
                    locator(record),
                    record.get("session_id"),
                    record.get("repo_id"),
                    record.get("checkpoint_pk"),
                    record.get("commit_index"),
                    _canonical_json(record).decode("utf-8"),
                ),
            )
            written += 1
        records.clear()
    return written


def materialize_source_records(
    bundle: sqlite3.Connection,
    dataset_dir: Path,
    session_ids: Any,
    *,
    connection: duckdb.DuckDBPyConnection | None = None,
    temp_directory: Path | None = None,
    wide_column_bytes: int = _WIDE_COLUMN_BYTES,
) -> dict[str, int]:
    """Keep the complete actual rows of the five non-conversation tables.

    Only rows reachable from a recalled session are kept, so the bundle stays
    proportional to the candidate set. Commits are located by
    ``checkpoint_pk + commit_index`` because ``commit_sha`` is duplicated 1,807
    times and null 5,205 times in the real corpus, so it cannot address a row.
    Selected sessions with no ``sessions`` row keep an explicit
    ``session_metadata_unavailable`` marker rather than disappearing.
    """
    selected = _conversation_session_filter(session_ids) or ()
    dataset_dir = Path(dataset_dir)
    owned = connection is None
    active = connection if connection is not None else _connect(temp_directory)
    counts = dict.fromkeys(_SOURCE_RECORD_TABLES, 0)
    try:
        # commits.parquet exceeds the memory limit under default parallelism.
        active.execute("SET threads=1")
        _temporary_id_table(active, "selected_session", selected)

        cursor = active.execute(
            f"SELECT * FROM {_relation(dataset_dir / 'sessions.parquet')}"
            " WHERE session_id IN (SELECT id FROM selected_session)"
        )
        counts["sessions"], sessions = _write_source_records(
            bundle,
            cursor,
            "sessions",
            tuple(name for name, *_ in active.description),
            lambda record: str(record["session_id"]),
        )
        # B6: 40 real sessions have conversation rows but no sessions row. Recall
        # keeps them and says so, rather than dropping them silently.
        present = {record.get("session_id") for record in sessions}
        for session_id in selected:
            if session_id not in present:
                bundle.execute(
                    "INSERT OR REPLACE INTO source_record (source_table,"
                    " record_locator, session_id, repo_id, checkpoint_pk, commit_index,"
                    " record_json, availability) VALUES ('sessions', ?, ?, NULL, NULL,"
                    " NULL, '{}', 'session_metadata_unavailable')",
                    (session_id, session_id),
                )

        cursor = active.execute(
            f"SELECT * FROM {_relation(dataset_dir / 'session_logs.parquet')}"
            " WHERE session_id IN (SELECT id FROM selected_session)"
        )
        counts["session_logs"], _ = _write_source_records(
            bundle,
            cursor,
            "session_logs",
            tuple(name for name, *_ in active.description),
            lambda record: str(record["session_id"]),
            collect=False,
        )

        _temporary_id_table(
            active,
            "declared_checkpoint",
            {
                checkpoint_pk
                for record in sessions
                for checkpoint_pk in _json_list(record.get("checkpoint_ids"))
            },
        )
        # A session reaches checkpoints from either side: its own checkpoint_ids
        # and any checkpoint whose session_pks list names it.
        cursor = active.execute(
            f"SELECT * FROM {_relation(dataset_dir / 'checkpoints.parquet')}"
            " WHERE checkpoint_pk IN (SELECT id FROM declared_checkpoint)"
            " OR EXISTS (SELECT 1 FROM selected_session WHERE list_contains("
            "json_extract_string(session_pks, '$[*]'), selected_session.id))"
        )
        counts["checkpoints"], checkpoints = _write_source_records(
            bundle,
            cursor,
            "checkpoints",
            tuple(name for name, *_ in active.description),
            lambda record: str(record["checkpoint_pk"]),
        )

        _temporary_id_table(
            active, "reached_checkpoint", (str(record["checkpoint_pk"]) for record in checkpoints)
        )
        counts["commits"] = _write_wide_source_records(
            bundle,
            active,
            dataset_dir / "commits.parquet",
            "commits",
            ("checkpoint_pk", "commit_index"),
            lambda record: f"{record['checkpoint_pk']}#{record['commit_index']}",
            "checkpoint_pk IN (SELECT id FROM reached_checkpoint)",
            wide_column_bytes,
        )

        _temporary_id_table(
            active,
            "matched_repo",
            {
                str(record["repo_id"])
                for record in (*sessions, *checkpoints)
                if _nonempty_string(record.get("repo_id"))
            },
        )
        cursor = active.execute(
            f"SELECT * FROM {_relation(dataset_dir / 'repositories.parquet')}"
            " WHERE repo_id IN (SELECT id FROM matched_repo)"
        )
        counts["repositories"], _ = _write_source_records(
            bundle,
            cursor,
            "repositories",
            tuple(name for name, *_ in active.description),
            lambda record: str(record["repo_id"]),
            collect=False,
        )
    except duckdb.Error as error:
        raise ProfileError("source records failed while reading dataset") from error
    finally:
        if owned:
            active.close()
    return counts


def _event_id(event: dict[str, Any]) -> str:
    session_id, identity = _physical_key(event)
    return canonical_hash("event-id-v1", session_id, identity)


def _event_row(event: dict[str, Any]) -> tuple[Any, ...]:
    source_row = event.get("source_row")
    if not isinstance(source_row, dict):
        source_row = {
            key: value
            for key, value in event.items()
            if key not in {"source_row", "command_argv", "adapter_warnings"}
        }
    content = event.get("content")
    transcript_line = event.get("transcript_line")
    content_source = event.get("content_source") or (
        "transcript" if event.get("transcript_locator") else "parquet"
    )
    return (
        _event_id(event),
        event["session_id"],
        event.get("turn_id"),
        event.get("turn_number"),
        _source_locator(event),
        event.get("turn_type"),
        event.get("role"),
        content if isinstance(content, str) else None,
        _canonical_json(source_row).decode("utf-8"),
        event.get("transcript_locator"),
        transcript_line if isinstance(transcript_line, int) else None,
        content_source,
    )


def materialize_windows(
    connection: sqlite3.Connection, windows: Any, *, content_complete: bool = True
) -> dict[str, int]:
    """Persist windows, their complete events and their signal associations.

    Overlapping windows share one ``event`` row and refer to it by ordinal, so
    the canonical content of a long window is stored once and never truncated.
    """
    written = {"event": 0, "signal_hit": 0, "window": 0, "window_event": 0, "window_signal": 0}
    for window in windows:
        window_kind = window.get("window_kind")
        if window_kind not in {"candidate", "control"}:
            raise ProfileError("window_kind must be candidate or control")
        if window_kind == "control" and window.get("signal_hits"):
            raise ProfileError("only candidate windows may carry signal associations")
        events = _validated_events(window["events"])
        anchor = window.get("anchor") or {}
        anchor_event_id = next(
            (
                _event_id(event)
                for event in events
                if _source_locator(event) == anchor.get("source_locator")
            ),
            None,
        )
        for event in events:
            connection.execute(
                "INSERT OR IGNORE INTO event (event_id, session_id, turn_id, turn_number,"
                " source_locator, turn_type, role, content, source_json,"
                " transcript_locator, transcript_line, content_source)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                _event_row(event),
            )
        connection.execute(
            'INSERT OR REPLACE INTO "window" (window_id, window_kind, session_id,'
            " start_turn, end_turn, anchor_turn, anchor_event_id, boundary_status,"
            " event_count, char_count, content_complete) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                window["window_id"],
                window_kind,
                window["session_id"],
                window.get("start_turn"),
                window.get("end_turn"),
                anchor.get("turn_number"),
                anchor_event_id,
                window["boundary_status"],
                window["event_count"],
                window["char_count"],
                1 if content_complete else 0,
            ),
        )
        written["window"] += 1
        for ordinal, event in enumerate(events):
            connection.execute(
                "INSERT OR REPLACE INTO window_event (window_id, event_id, ordinal)"
                " VALUES (?, ?, ?)",
                (window["window_id"], _event_id(event), ordinal),
            )
            written["window_event"] += 1
        for hit in window.get("signal_hits", []):
            event_id = canonical_hash("event-id-v1", *_hit_physical_key(hit))
            connection.execute(
                "INSERT OR IGNORE INTO signal_hit (session_id, turn_id, source_locator,"
                " event_id, rule_id, signal_origin, source_field, source_value,"
                " matched_text) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    hit["session_id"],
                    hit.get("turn_id"),
                    hit.get("source_locator"),
                    event_id,
                    hit["rule_id"],
                    hit["signal_origin"],
                    hit["raw_field"],
                    _canonical_json(hit.get("raw_value")).decode("utf-8"),
                    hit["normalized_match"],
                ),
            )
            signal_hit_id = connection.execute(
                "SELECT signal_hit_id FROM signal_hit WHERE event_id = ? AND rule_id = ?",
                (event_id, hit["rule_id"]),
            ).fetchone()[0]
            connection.execute(
                "INSERT OR REPLACE INTO window_signal (window_id, signal_hit_id,"
                " session_id, turn_id, source_locator, rule_id, signal_origin)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    window["window_id"],
                    signal_hit_id,
                    hit["session_id"],
                    hit.get("turn_id"),
                    hit.get("source_locator"),
                    hit["rule_id"],
                    hit["signal_origin"],
                ),
            )
            written["window_signal"] += 1
    written["event"] = connection.execute("SELECT COUNT(*) FROM event").fetchone()[0]
    written["signal_hit"] = connection.execute("SELECT COUNT(*) FROM signal_hit").fetchone()[0]
    return written


def _sql_path(path: Path) -> str:
    return "'" + path.as_posix().replace("'", "''") + "'"


def _relation(path: Path) -> str:
    return f"read_parquet({_sql_path(path)})"


def duckdb_runtime_config(temp_directory: Path | None = None) -> dict[str, str]:
    """Report the DuckDB limits this run applies, for the run manifest."""
    config = {"memory_limit": DEFAULT_MEMORY_LIMIT}
    if temp_directory is not None:
        config["temp_directory"] = str(temp_directory)
    return config


def _connect(temp_directory: Path | None = None) -> duckdb.DuckDBPyConnection:
    """Open a connection bounded by the plan's memory limit and spill location."""
    connection = duckdb.connect()
    for setting, value in duckdb_runtime_config(temp_directory).items():
        connection.execute(f"SET {setting} = ?", [value])
    return connection


def _json_safe_conversation_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        if math.isnan(value):
            label = "NaN"
        elif value > 0:
            label = "Infinity"
        else:
            label = "-Infinity"
        return {"__swe_chat_type__": "nonfinite_float", "value": label}
    if isinstance(value, decimal.Decimal):
        if not value.is_finite():
            return {"__swe_chat_type__": "nonfinite_decimal", "value": str(value)}
        normalized = value.normalize()
        return "0" if normalized == 0 else format(normalized, "f")
    if isinstance(value, datetime.datetime):
        return value.isoformat()
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"__swe_chat_type__": "bytes", "hex": bytes(value).hex()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_conversation_value(item) for item in value]
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise ProfileError("conversations.parquet contains a non-string mapping key")
        return {
            key: _json_safe_conversation_value(value[key])
            for key in sorted(value, key=lambda item: item.encode("utf-8"))
        }
    raise ProfileError("conversations.parquet contains an unsupported value type")


def _conversation_session_filter(session_ids: Any) -> tuple[str, ...] | None:
    if session_ids is None:
        return None
    if isinstance(session_ids, str):
        values = (session_ids,)
    else:
        try:
            values = tuple(session_ids)
        except TypeError as error:
            raise ProfileError("session_ids must be iterable strings") from error
    if not all(_nonempty_string(value) for value in values):
        raise ProfileError("session_ids must be nonempty strings")
    return tuple(sorted(set(values), key=lambda value: value.encode("utf-8")))


def _validate_conversation_identity(source_row: dict[str, Any]) -> None:
    if not _nonempty_string(source_row["session_id"]):
        raise ProfileError("conversations.parquet session_id must be a nonempty string")
    turn_number = source_row["turn_number"]
    if type(turn_number) is not int or turn_number < 0:
        raise ProfileError("conversations.parquet turn_number must be a nonnegative integer")
    if not _nonempty_string(source_row["turn_id"]):
        raise ProfileError("conversations.parquet turn_id must be a nonempty string")


def _adapt_conversation_event(source_row: dict[str, Any]) -> dict[str, Any]:
    _validate_conversation_identity(source_row)
    safe_source_row = {
        column: _json_safe_conversation_value(value) for column, value in source_row.items()
    }
    source_locator = f"conversations.parquet#{safe_source_row['turn_id']}"
    event = {
        **safe_source_row,
        "source_locator": source_locator,
        "source_row": safe_source_row,
        "source_table": "conversations",
    }
    command = event.get("command")
    if isinstance(command, str) and command.strip():
        try:
            event["command_argv"] = shlex.split(command, posix=True)
        except ValueError:
            event["command_argv"] = None
            event["adapter_warnings"] = [
                {
                    "code": "malformed_command_argv",
                    "source_locator": source_locator,
                    "turn_id": event["turn_id"],
                }
            ]
    return event


_TURN_IDENTITY_FIELDS = (
    "session_id",
    "turn_number",
    "turn_id",
    "role",
    "turn_type",
    "content",
)


def _turn_identity(event: dict[str, Any]) -> tuple[Any, ...]:
    source_row = event["source_row"]
    return tuple(source_row.get(field) for field in _TURN_IDENTITY_FIELDS)


def _collapse_duplicate_turns(
    variants_by_turn: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Collapse checkpoint fan-out copies of a turn into one ordered event.

    The actual data repeats a turn once per checkpoint that captured it. Across
    all 2,302 duplicated turn_ids the copies agree on turn_number, role,
    turn_type and content, differing only in provenance columns, so they are one
    logical event. Their extra source rows are kept on the event rather than
    discarded, and the representative is chosen by canonical bytes so the result
    does not depend on the order equal sort keys happened to arrive in.

    Copies that disagree on what the turn actually was remain an error.
    """
    events: list[dict[str, Any]] = []
    for variants in variants_by_turn.values():
        if len(variants) == 1:
            events.append(variants[0])
            continue
        if len({_turn_identity(variant) for variant in variants}) > 1:
            raise ProfileError("conflicting conversations payload for physical identity")
        ordered = sorted(variants, key=lambda variant: _canonical_json(variant["source_row"]))
        event = dict(ordered[0])
        event["source_row_variants"] = [item["source_row"] for item in ordered[1:]]
        events.append(event)
    return events


def _session_row_counts(
    connection: duckdb.DuckDBPyConnection,
    path: Path,
    selected_session_ids: tuple[str, ...] | None,
) -> list[tuple[str, int]]:
    """Return actual per-session row counts in session order."""
    query = f"SELECT source.session_id, count(*) FROM {_relation(path)} AS source"
    parameters: list[Any] = []
    if selected_session_ids is not None:
        query += (
            " WHERE source.session_id IN"
            " (SELECT session_id FROM UNNEST(?) AS ids(session_id))"
        )
        parameters.append(list(selected_session_ids))
    query += " GROUP BY source.session_id ORDER BY source.session_id"
    cursor = connection.execute(query, parameters)
    counts: list[tuple[str, int]] = []
    while rows := cursor.fetchmany(10000):
        for session_id, count in rows:
            if not _nonempty_string(session_id):
                raise ProfileError(
                    "conversations.parquet session_id must be a nonempty string"
                )
            counts.append((str(session_id), int(count)))
    return counts


def _session_partitions(
    counts: list[tuple[str, int]], row_budget: int
) -> Iterator[list[str]]:
    """Group sessions into partitions whose combined row count stays bounded.

    Session sizes are extremely skewed in the actual data, so partitioning by
    rows rather than by session count is what keeps each sort bounded. A single
    session larger than the budget becomes its own partition and is still
    returned whole.
    """
    partition: list[str] = []
    pending = 0
    for session_id, count in counts:
        if partition and pending + count > row_budget:
            yield partition
            partition = []
            pending = 0
        partition.append(session_id)
        pending += count
    if partition:
        yield partition


def iter_conversation_sessions(
    dataset_dir: Path,
    *,
    session_ids: Any = None,
    batch_size: int = 10000,
    row_budget: int = 200000,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """Yield ordered conversation events while retaining one session at a time.

    Sorting the whole table at once exhausts the configured memory limit on the
    actual dataset, so sessions are sorted a bounded partition at a time.
    """
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if type(row_budget) is not int or row_budget <= 0:
        raise ValueError("row_budget must be a positive integer")
    selected_session_ids = _conversation_session_filter(session_ids)
    if selected_session_ids == ():
        return

    path = Path(dataset_dir) / "conversations.parquet"
    owns_connection = connection is None
    active_connection = _connect() if connection is None else connection
    try:
        schema_cursor = active_connection.execute(f"SELECT * FROM {_relation(path)} LIMIT 0")
        columns = [str(column[0]) for column in schema_cursor.description]
        missing = {"session_id", "turn_number", "turn_id"} - set(columns)
        if missing:
            raise ProfileError(
                f"conversations.parquet missing columns: {', '.join(sorted(missing))}"
            )

        counts = _session_row_counts(active_connection, path, selected_session_ids)
        query = (
            f"SELECT source.* FROM {_relation(path)} AS source"
            " WHERE source.session_id IN"
            " (SELECT session_id FROM UNNEST(?) AS ids(session_id))"
            " ORDER BY source.session_id, source.turn_number, source.turn_id"
        )
        for partition in _session_partitions(counts, row_budget):
            cursor = active_connection.execute(query, [partition])
            query_columns = [str(column[0]) for column in cursor.description]
            if query_columns != columns:
                raise ProfileError("conversations.parquet schema changed while streaming")

            current_session_id: str | None = None
            # Keyed by turn_id so a dense session costs one lookup per row
            # rather than a scan of everything already accepted; dict order is
            # the streamed order, so the yielded list stays sorted by the query.
            current_events: dict[str, list[dict[str, Any]]] = {}
            while rows := cursor.fetchmany(batch_size):
                for values in rows:
                    source_row = dict(zip(columns, values, strict=True))
                    event = _adapt_conversation_event(source_row)
                    session_id = event["session_id"]
                    if current_session_id is not None and session_id != current_session_id:
                        yield current_session_id, _collapse_duplicate_turns(current_events)
                        current_events = {}
                    current_session_id = session_id
                    variants = current_events.setdefault(event["turn_id"], [])
                    # Copies of one turn are few, so this scan stays bounded by
                    # the fan-out of a single turn, not by the session length.
                    if not any(
                        variant["source_row"] == event["source_row"] for variant in variants
                    ):
                        variants.append(event)
            if current_session_id is not None:
                yield current_session_id, _collapse_duplicate_turns(current_events)
    except duckdb.Error as error:
        raise ProfileError("cannot read conversations.parquet") from error
    finally:
        if owns_connection:
            active_connection.close()


def iter_conversation_candidate_results(
    dataset_dir: Path,
    rules: list[dict[str, Any]],
    *,
    dataset_hash: str,
    rules_hash: str,
    boundary_policy: dict[str, Any] | None = None,
    session_ids: Any = None,
    batch_size: int = 10000,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> Iterator[dict[str, Any]]:
    """Evaluate and recover each streamed conversation session independently."""
    sessions = iter_conversation_sessions(
        dataset_dir,
        session_ids=session_ids,
        batch_size=batch_size,
        connection=connection,
    )
    try:
        for session_id, events in sessions:
            hits = evaluate_signal_hits(events, rules)
            yield {
                "adapter_warnings": [
                    warning
                    for event in events
                    for warning in event.get("adapter_warnings", [])
                ],
                "events": events,
                "hits": list(hits),
                "rule_availability": hits.availability,
                "session_id": session_id,
                "windows": recover_candidate_windows(
                    events, hits, dataset_hash, rules_hash, boundary_policy
                ),
            }
    finally:
        sessions.close()


def _relative_path(path: Path, dataset_dir: Path) -> str:
    return path.relative_to(dataset_dir).as_posix()


def stream_sha256(path: Path) -> str:
    """Return a file SHA-256 without loading the complete file into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _file_info(path: Path, dataset_dir: Path, kind: str) -> dict[str, Any]:
    relative_path = _relative_path(path, dataset_dir)
    try:
        return {
            "path": relative_path,
            "kind": kind,
            "bytes": path.stat().st_size,
            "sha256": stream_sha256(path),
        }
    except OSError as error:
        detail = error.strerror or "I/O error"
        raise ProfileError(f"cannot read {relative_path}: {detail}") from error


def discover_sources(dataset_dir: Path) -> tuple[list[dict[str, Any]], list[Path], list[Path]]:
    """Discover only root Parquet files and nested transcript JSON files."""
    if not dataset_dir.is_dir():
        raise ProfileError("dataset directory does not exist")

    parquet_paths = sorted(
        (path for path in dataset_dir.glob("*.parquet") if path.is_file()),
        key=lambda path: _relative_path(path, dataset_dir).encode("utf-8"),
    )
    if not parquet_paths:
        raise ProfileError("dataset directory contains no root parquet files")

    transcript_dir = dataset_dir / "transcripts"
    transcript_paths: list[Path] = []
    if transcript_dir.is_dir():
        transcript_paths = sorted(
            (
                path
                for path in transcript_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in {".jsonl", ".json"}
            ),
            key=lambda path: _relative_path(path, dataset_dir).encode("utf-8"),
        )

    source_files = [
        *(_file_info(path, dataset_dir, "parquet") for path in parquet_paths),
        *(_file_info(path, dataset_dir, "transcript") for path in transcript_paths),
    ]
    source_files.sort(key=lambda item: item["path"].encode("utf-8"))
    return source_files, parquet_paths, transcript_paths


def _primary_key_profile(
    connection: duckdb.DuckDBPyConnection,
    path: Path,
    table: str,
    columns: set[str],
) -> dict[str, Any] | None:
    declared_key = DECLARED_PRIMARY_KEYS.get(table)
    if declared_key is None:
        return None
    if declared_key not in columns:
        return {
            "column": declared_key,
            "reason": f"missing column: {declared_key}",
            "status": "unavailable",
        }
    quoted_key = _sql_identifier(declared_key)
    try:
        total, non_null, distinct = connection.execute(
            f"SELECT count(*), count({quoted_key}), count(DISTINCT {quoted_key}) "
            f"FROM {_relation(path)}"
        ).fetchone()
    except duckdb.Error as error:
        raise ProfileError(f"cannot inspect parquet: {path.name}") from error
    return {
        "column": declared_key,
        "duplicate_count": int(non_null - distinct),
        "null_count": int(total - non_null),
        "status": "available",
    }


def _skip_parquet_schema_node(rows: list[tuple[Any, ...]], index: int) -> int:
    children = int(rows[index][2] or 0)
    next_index = index + 1
    for _ in range(children):
        next_index = _skip_parquet_schema_node(rows, next_index)
    return next_index


def _parquet_nullability(
    connection: duckdb.DuckDBPyConnection,
    path: Path,
    column_names: list[str],
) -> dict[str, dict[str, Any]]:
    unknown = {
        "nullable": None,
        "nullability": "unknown",
        "nullability_reason": "not mapped from parquet_schema",
    }
    try:
        rows = connection.execute(
            f"SELECT name, repetition_type, num_children FROM parquet_schema({_sql_path(path)})"
        ).fetchall()
    except duckdb.Error as error:
        raise ProfileError(f"cannot inspect parquet: {path.name}") from error
    if not rows:
        return {name: unknown.copy() for name in column_names}

    result = {name: unknown.copy() for name in column_names}
    top_level_count = int(rows[0][2] or 0)
    index = 1
    for _ in range(top_level_count):
        if index >= len(rows):
            break
        name, repetition_type, children = rows[index]
        if str(name) in result:
            if repetition_type == "REQUIRED":
                result[str(name)] = {"nullable": False, "nullability": "required"}
            elif repetition_type == "OPTIONAL":
                result[str(name)] = {"nullable": True, "nullability": "optional"}
            else:
                result[str(name)] = {
                    "nullable": None,
                    "nullability": "unknown",
                    "nullability_reason": "missing or unrecognized Parquet repetition",
                }
        index = _skip_parquet_schema_node(rows, index)
    return result


def _inspect_parquet(
    connection: duckdb.DuckDBPyConnection,
    path: Path,
) -> tuple[dict[str, Any], list[tuple[str, str, str, bool | None]]]:
    table = path.stem
    try:
        description = connection.execute(f"DESCRIBE SELECT * FROM {_relation(path)}").fetchall()
        source_columns = [(str(row[0]), str(row[1])) for row in description]
        nullability = _parquet_nullability(connection, path, [row[0] for row in source_columns])
        columns = [
            {"name": name, "type": source_type, **nullability[name]}
            for name, source_type in source_columns
        ]
        row_count = int(connection.execute(f"SELECT count(*) FROM {_relation(path)}").fetchone()[0])
        row_group_count = int(
            connection.execute(
                f"SELECT count(DISTINCT row_group_id) FROM parquet_metadata({_sql_path(path)})"
            ).fetchone()[0]
        )
    except duckdb.Error as error:
        raise ProfileError(f"cannot inspect parquet: {path.name}") from error

    column_names = {column["name"] for column in columns}
    table_profile: dict[str, Any] = {
        "columns": columns,
        "path": path.name,
        "row_count": row_count,
        "row_group_count": row_group_count,
        "table": table,
    }
    primary_key = _primary_key_profile(connection, path, table, column_names)
    if primary_key is not None:
        table_profile["primary_key"] = primary_key
    schema_records = [
        (table, column["name"], column["type"], column["nullable"])
        for column in columns
    ]
    return table_profile, schema_records


def _missing_columns(columns: set[str], required: tuple[str, ...]) -> list[str]:
    return sorted(column for column in required if column not in columns)


def _unavailable(columns: set[str], required: tuple[str, ...]) -> dict[str, str]:
    missing = _missing_columns(columns, required)
    return {"reason": f"missing columns: {', '.join(missing)}", "status": "unavailable"}


def _distribution(
    connection: duckdb.DuckDBPyConnection,
    path: Path,
    columns: tuple[str, ...],
) -> list[dict[str, Any]]:
    quoted_columns = ", ".join(_sql_identifier(column) for column in columns)
    try:
        rows = connection.execute(
            f"SELECT {quoted_columns}, count(*) FROM {_relation(path)} "
            f"GROUP BY {quoted_columns}"
        ).fetchall()
    except duckdb.Error as error:
        raise ProfileError(f"cannot aggregate parquet: {path.name}") from error
    records = [
        {**dict(zip(columns, row[:-1], strict=True)), "count": int(row[-1])}
        for row in rows
    ]
    records.sort(key=lambda record: tuple(_value_sort_key(record[column]) for column in columns))
    return records


def _conversation_profile(
    connection: duckdb.DuckDBPyConnection,
    conversations_path: Path | None,
    table_columns: dict[str, set[str]],
) -> tuple[dict[str, Any], list[str] | None]:
    if conversations_path is None:
        unavailable = {"reason": "missing table: conversations", "status": "unavailable"}
        return {
            "assistant_thinking": unavailable,
            "interrupts": [
                {"literal": literal, **unavailable} for literal in INTERRUPT_LITERALS
            ],
            "prompt_pushback": unavailable,
            "queue_op_subtype": unavailable,
            "turn_type_role": unavailable,
        }, None

    columns = table_columns["conversations"]
    profile: dict[str, Any] = {}
    aggregates: list[tuple[str, str]] = []

    turn_role_columns = ("turn_type", "role")
    if _missing_columns(columns, turn_role_columns):
        profile["turn_type_role"] = _unavailable(columns, turn_role_columns)
    else:
        profile["turn_type_role"] = []
        aggregates.append(
            (
                "turn_role",
                'histogram(to_json(struct_pack(turn_type := "turn_type", role := "role")))',
            )
        )

    for name, column in (
        ("prompt_pushback", "prompt_pushback"),
        ("queue_op_subtype", "queue_op_subtype"),
    ):
        required = (column,)
        if _missing_columns(columns, required):
            profile[name] = _unavailable(columns, required)
        else:
            profile[name] = {"status": "available", "values": []}
            aggregates.append(
                (
                    name,
                    f"histogram(to_json(struct_pack(value := {_sql_identifier(column)})))",
                )
            )

    delivered_columns = ("queue_op_subtype", "content", "session_id", "turn_type", "role")
    if _missing_columns(columns, delivered_columns):
        profile["delivered_boundary"] = _unavailable(columns, delivered_columns)
    else:
        profile["delivered_boundary"] = {"status": "available"}
        aggregates.extend(
            [
                (
                    "delivered_rows",
                    """count(*) FILTER (
                        WHERE "queue_op_subtype" = 'user_prompt_delivered'
                    )""",
                ),
                (
                    "delivered_nonempty_content_rows",
                    """count(*) FILTER (
                        WHERE "queue_op_subtype" = 'user_prompt_delivered'
                            AND TRIM(COALESCE("content", '')) <> ''
                    )""",
                ),
            ]
        )

    interrupt_columns = ("content", "turn_type", "role", "prompt_pushback")
    interrupt_by_literal: dict[str, dict[str, Any]] = {}
    if _missing_columns(columns, interrupt_columns):
        unavailable = _unavailable(columns, interrupt_columns)
        profile["interrupts"] = [
            {"literal": literal, **unavailable} for literal in INTERRUPT_LITERALS
        ]
    else:
        profile["interrupts"] = []
        for literal in INTERRUPT_LITERALS:
            item = {
                "cross_tab": [],
                "count": 0,
                "literal": literal,
                "status": "available",
            }
            interrupt_by_literal[literal] = item
            profile["interrupts"].append(item)
        literal_sql = ", ".join(
            "'" + literal.replace("'", "''") + "'" for literal in INTERRUPT_LITERALS
        )
        aggregates.append(
            (
                "interrupt",
                """
                histogram(to_json(struct_pack(
                    literal := "content",
                    turn_type := "turn_type",
                    role := "role",
                    prompt_pushback := "prompt_pushback"
                ))) FILTER (WHERE "content" IN ("""
                + literal_sql
                + "))",
            )
        )

    thinking_columns = ("turn_type", "session_id")
    thinking_session_ids: list[str] | None
    if _missing_columns(columns, thinking_columns):
        profile["assistant_thinking"] = _unavailable(columns, thinking_columns)
        thinking_session_ids = None
    else:
        profile["assistant_thinking"] = {
            "row_count": 0,
            "session_count": 0,
            "status": "available",
        }
        thinking_session_ids = []
        aggregates.extend(
            [
                (
                    "thinking_row_count",
                    """count(*) FILTER (WHERE "turn_type" = 'assistant_thinking')""",
                ),
                (
                    "thinking_session_count",
                    """
                    count(DISTINCT "session_id")
                    FILTER (WHERE "turn_type" = 'assistant_thinking')
                    """,
                ),
                (
                    "thinking_session_ids",
                    """
                    list(DISTINCT CAST("session_id" AS VARCHAR)
                        ORDER BY CAST("session_id" AS VARCHAR))
                    FILTER (
                        WHERE "turn_type" = 'assistant_thinking'
                            AND "session_id" IS NOT NULL
                    )
                    """,
                ),
            ]
        )

    if aggregates:
        query = "SELECT " + ", ".join(
            f"{expression} AS {_sql_identifier(name)}" for name, expression in aggregates
        )
        query += f" FROM {_relation(conversations_path)}"
        try:
            row = connection.execute(query).fetchone()
        except duckdb.Error as error:
            raise ProfileError("cannot aggregate conversations parquet") from error
        values = dict(zip((name for name, _ in aggregates), row, strict=True))
    else:
        values = {}

    for encoded, count in (values.get("turn_role") or {}).items():
        item = json.loads(encoded)
        profile["turn_type_role"].append(
            {
                "count": int(count),
                "role": item["role"],
                "turn_type": item["turn_type"],
            }
        )
    for name in ("prompt_pushback", "queue_op_subtype"):
        for encoded, count in (values.get(name) or {}).items():
            item = json.loads(encoded)
            profile[name]["values"].append({"count": int(count), "value": item["value"]})
    for encoded, count in (values.get("interrupt") or {}).items():
        item = json.loads(encoded)
        interrupt = interrupt_by_literal[item["literal"]]
        interrupt["count"] += int(count)
        interrupt["cross_tab"].append(
            {
                "count": int(count),
                "prompt_pushback": item["prompt_pushback"],
                "role": item["role"],
                "turn_type": item["turn_type"],
            }
        )
    if profile["delivered_boundary"].get("status") == "available":
        delivered_rows = int(values["delivered_rows"])
        nonempty_rows = int(values["delivered_nonempty_content_rows"])
        # The duplicate check is a self join, so only pay for it when the rows
        # actually carry text; empty content already settles the question.
        duplicate_rows = 0
        if delivered_rows and delivered_rows == nonempty_rows:
            try:
                duplicate_rows = int(
                    connection.execute(
                        "SELECT count(*) FROM"
                        f" {_relation(conversations_path)} AS delivered WHERE"
                        " delivered.queue_op_subtype = 'user_prompt_delivered'"
                        " AND EXISTS (SELECT 1 FROM"
                        f" {_relation(conversations_path)} AS prompt WHERE"
                        " prompt.session_id = delivered.session_id"
                        " AND prompt.turn_type = 'user_prompt'"
                        " AND prompt.role = 'user'"
                        " AND prompt.content = delivered.content)"
                    ).fetchone()[0]
                )
            except duckdb.Error as error:
                raise ProfileError("cannot aggregate conversations parquet") from error
        profile["delivered_boundary"].update(
            {
                "delivered_duplicate_of_user_prompt_rows": duplicate_rows,
                "delivered_nonempty_content_rows": nonempty_rows,
                "delivered_rows": delivered_rows,
            }
        )

    if thinking_session_ids is not None:
        profile["assistant_thinking"]["row_count"] = int(values["thinking_row_count"])
        profile["assistant_thinking"]["session_count"] = int(values["thinking_session_count"])
        thinking_session_ids.extend(values["thinking_session_ids"] or [])

    if isinstance(profile["turn_type_role"], list):
        profile["turn_type_role"].sort(
            key=lambda item: (
                _value_sort_key(item["turn_type"]),
                _value_sort_key(item["role"]),
            )
        )
    for name in ("prompt_pushback", "queue_op_subtype"):
        if profile[name].get("status") == "available":
            profile[name]["values"].sort(key=lambda item: _value_sort_key(item["value"]))
    for interrupt in profile["interrupts"]:
        if interrupt.get("status") == "available":
            interrupt["cross_tab"].sort(
                key=lambda item: tuple(
                    _value_sort_key(item[column])
                    for column in ("turn_type", "role", "prompt_pushback")
                )
            )
    if thinking_session_ids is not None:
        thinking_session_ids.sort(key=lambda value: value.encode("utf-8"))
    return profile, thinking_session_ids


def _thinking_presence(value: Any) -> tuple[bool, bool]:
    if isinstance(value, list):
        child_results = [_thinking_presence(item) for item in value]
        return any(item[0] for item in child_results), any(item[1] for item in child_results)
    if not isinstance(value, dict):
        return False, False

    direct_thinking = value.get("type") == "thinking"
    direct_nonempty = direct_thinking and any(
        isinstance(value.get(name), str) and bool(value[name].strip())
        for name in ("text", "content", "thinking")
    )
    child_results = [_thinking_presence(item) for item in value.values()]
    return (
        direct_thinking or any(item[0] for item in child_results),
        direct_nonempty or any(item[1] for item in child_results),
    )


def _line_delimited_transcript(path: Path) -> bool:
    """Report whether a transcript is line delimited, judged by its content.

    The actual dataset names pretty-printed JSON documents ``.jsonl`` as well,
    so the extension cannot decide which parser applies.
    """
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                json.loads(stripped)
            except json.JSONDecodeError:
                return False
            return True
    return True


class TranscriptJsonError(ValueError):
    """A malformed JSON transcript with a line number relative to its file."""

    def __init__(self, line: int) -> None:
        super().__init__(f"malformed JSON at line {line}")
        self.line = line


def _iter_json_values(handle: Any, *, chunk_size: int = 64 * 1024) -> Iterator[Any]:
    """Incrementally yield a top-level JSON array or adjacent JSON values."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    decoder = json.JSONDecoder()
    buffer = ""
    end_of_file = False
    line_offset = 0

    def discard(count: int) -> None:
        nonlocal buffer, line_offset
        line_offset += buffer[:count].count("\n")
        buffer = buffer[count:]

    def skip_whitespace() -> None:
        index = 0
        while index < len(buffer) and buffer[index].isspace():
            index += 1
        if index:
            discard(index)

    def fill() -> None:
        nonlocal buffer, end_of_file
        chunk = handle.read(chunk_size)
        if chunk:
            buffer += chunk
        else:
            end_of_file = True

    def await_data() -> None:
        while True:
            skip_whitespace()
            if buffer or end_of_file:
                return
            fill()

    def malformed(line: int | None = None) -> TranscriptJsonError:
        return TranscriptJsonError(line_offset + (line or 1))

    def decode_value() -> Any:
        while True:
            await_data()
            if not buffer:
                raise malformed()
            try:
                value, consumed = decoder.raw_decode(buffer)
            except json.JSONDecodeError as error:
                if end_of_file:
                    raise malformed(error.lineno) from error
                fill()
                continue
            if consumed == len(buffer) and not end_of_file:
                fill()
                continue
            discard(consumed)
            return value

    await_data()
    if not buffer:
        return
    if buffer[0] != "[":
        while True:
            yield decode_value()
            await_data()
            if not buffer:
                return

    discard(1)
    need_value = True
    allow_end = True
    while True:
        await_data()
        if not buffer:
            if end_of_file:
                raise malformed()
            continue
        if need_value:
            if buffer[0] == "]":
                if not allow_end:
                    raise malformed()
                discard(1)
                break
            yield decode_value()
            need_value = False
            continue
        if buffer[0] == ",":
            discard(1)
            need_value = True
            allow_end = False
            continue
        if buffer[0] == "]":
            discard(1)
            break
        raise malformed()

    await_data()
    if buffer:
        raise malformed()


def _transcript_profile(
    transcript_paths: list[Path],
    source_files: list[dict[str, Any]],
    dataset_dir: Path,
    session_ids: list[str] | None,
    parquet_thinking_session_ids: list[str] | None,
) -> dict[str, Any]:
    source_by_path = {item["path"]: item for item in source_files}
    extension_counts: dict[str, int] = defaultdict(int)
    format_counts: dict[str, int] = defaultdict(int)
    transcript_ids: set[str] = set()
    thinking_sessions: set[str] = set()
    nonempty_thinking_sessions: set[str] = set()
    bad_locations: list[dict[str, Any]] = []

    for path in transcript_paths:
        relative_path = _relative_path(path, dataset_dir)
        source_by_path[relative_path]
        extension_counts[path.suffix.lower()] += 1
        transcript_id = path.stem
        transcript_ids.add(transcript_id)
        has_thinking = False
        has_nonempty_thinking = False
        try:
            line_delimited = _line_delimited_transcript(path)
        except OSError as error:
            raise ProfileError(
                f"cannot read {relative_path}: {error.strerror or 'I/O error'}"
            ) from error
        format_counts["line_delimited" if line_delimited else "json_document"] += 1
        if line_delimited:
            try:
                with path.open(encoding="utf-8") as handle:
                    for line_number, line in enumerate(handle, start=1):
                        if not line.strip():
                            continue
                        try:
                            record = json.loads(line)
                            thinking, nonempty = _thinking_presence(record)
                        except json.JSONDecodeError:
                            bad_locations.append({"line": line_number, "path": relative_path})
                            continue
                        except RecursionError:
                            bad_locations.append(
                                {
                                    "error": "maximum nesting depth",
                                    "line": line_number,
                                    "path": relative_path,
                                }
                            )
                            continue
                        has_thinking = has_thinking or thinking
                        has_nonempty_thinking = has_nonempty_thinking or nonempty
            except OSError as error:
                raise ProfileError(
                    f"cannot read {relative_path}: {error.strerror or 'I/O error'}"
                ) from error
        else:
            try:
                with path.open(encoding="utf-8") as handle:
                    for record in _iter_json_values(handle):
                        try:
                            thinking, nonempty = _thinking_presence(record)
                        except RecursionError:
                            bad_locations.append(
                                {
                                    "error": "maximum nesting depth",
                                    "line": 1,
                                    "path": relative_path,
                                }
                            )
                            continue
                        has_thinking = has_thinking or thinking
                        has_nonempty_thinking = has_nonempty_thinking or nonempty
            except TranscriptJsonError as error:
                bad_locations.append({"line": error.line, "path": relative_path})
            except RecursionError:
                bad_locations.append(
                    {
                        "error": "maximum nesting depth",
                        "line": 1,
                        "path": relative_path,
                    }
                )
            except OSError as error:
                raise ProfileError(
                    f"cannot read {relative_path}: {error.strerror or 'I/O error'}"
                ) from error
        if has_thinking:
            thinking_sessions.add(transcript_id)
        if has_nonempty_thinking:
            nonempty_thinking_sessions.add(transcript_id)

    def sort_ids(values: set[str]) -> list[str]:
        return sorted(values, key=lambda value: value.encode("utf-8"))

    profile: dict[str, Any] = {
        "bad_json": {"count": len(bad_locations), "locations": bad_locations},
        "extension_counts": dict(sorted(extension_counts.items())),
        "format_counts": dict(sorted(format_counts.items())),
        "ids": sort_ids(transcript_ids),
        "transcript_count": len(transcript_paths),
    }
    if session_ids is None:
        profile["session_comparison"] = {
            "reason": "missing sessions.session_id",
            "status": "unavailable",
        }
    else:
        session_id_set = set(session_ids)
        profile["extra_session_ids"] = sort_ids(transcript_ids - session_id_set)
        profile["missing_session_ids"] = sort_ids(session_id_set - transcript_ids)

    if parquet_thinking_session_ids is None:
        profile["thinking"] = {
            "reason": "missing conversations.session_id or conversations.turn_type",
            "status": "unavailable",
        }
    else:
        parquet_ids = set(parquet_thinking_session_ids)
        profile["thinking"] = {
            "parquet_session_ids": sort_ids(parquet_ids),
            "parquet_session_count": len(parquet_ids),
            "sessions_with_nonempty_thinking": sort_ids(nonempty_thinking_sessions),
            "sessions_with_nonempty_thinking_count": len(nonempty_thinking_sessions),
            "sessions_with_thinking": sort_ids(thinking_sessions),
            "sessions_with_thinking_count": len(thinking_sessions),
            "transcript_nonempty_missing_from_parquet": sort_ids(
                nonempty_thinking_sessions - parquet_ids
            ),
            "transcript_thinking_missing_from_parquet": sort_ids(thinking_sessions - parquet_ids),
        }
    return profile


def _retention_profile(
    connection: duckdb.DuckDBPyConnection,
    sessions_path: Path | None,
    table_columns: dict[str, set[str]],
) -> dict[str, Any]:
    if sessions_path is None:
        return {"reason": "missing table: sessions", "status": "unavailable"}
    required = ("agent", "agent_lines", "human_modified", "human_removed")
    columns = table_columns["sessions"]
    if _missing_columns(columns, required):
        return _unavailable(columns, required)

    agent = _sql_identifier("agent")
    agent_lines = _sql_identifier("agent_lines")
    human_modified = _sql_identifier("human_modified")
    human_removed = _sql_identifier("human_removed")
    query = f"""
        WITH typed AS MATERIALIZED (
            SELECT
                CAST({agent} AS VARCHAR) AS agent,
                {agent} IS NULL OR {agent_lines} IS NULL
                    OR {human_modified} IS NULL OR {human_removed} IS NULL AS is_missing,
                TRY_CAST({agent_lines} AS DOUBLE) AS agent_value,
                TRY_CAST({human_modified} AS DOUBLE) AS modified_value,
                TRY_CAST({human_removed} AS DOUBLE) AS removed_value
            FROM {_relation(sessions_path)}
        ),
        classified AS (
            SELECT *,
                CASE
                    WHEN is_missing THEN 'missing'
                    WHEN agent_value IS NULL OR modified_value IS NULL OR removed_value IS NULL
                        OR NOT isfinite(agent_value)
                        OR NOT isfinite(modified_value)
                        OR NOT isfinite(removed_value)
                        OR agent_value < 0 OR modified_value < 0 OR removed_value < 0
                        OR greatest(agent_value, modified_value, removed_value) <= 0
                    THEN 'invalid'
                    ELSE 'valid'
                END AS validity
            FROM typed
        ),
        valid AS (
            SELECT agent,
                (agent_value / scale)
                / ((agent_value / scale) + (modified_value / scale)
                    + (removed_value / scale)) AS rate
            FROM (
                SELECT *, greatest(agent_value, modified_value, removed_value) AS scale
                FROM classified
                WHERE validity = 'valid'
            )
        ),
        global_ranked AS (
            SELECT rate,
                row_number() OVER (ORDER BY rate) AS rank_number,
                count(*) OVER () AS sample_count
            FROM valid
        ),
        agent_ranked AS (
            SELECT agent, rate,
                row_number() OVER (PARTITION BY agent ORDER BY rate) AS rank_number,
                count(*) OVER (PARTITION BY agent) AS sample_count
            FROM valid
        ),
        counts AS (
            SELECT
                count(*) FILTER (WHERE validity = 'valid') AS valid_count,
                count(*) FILTER (WHERE validity = 'invalid') AS invalid_count,
                count(*) FILTER (WHERE validity = 'missing') AS missing_count
            FROM classified
        ),
        global_q75 AS (
            SELECT max(rate) FILTER (
                WHERE rank_number = CAST(ceil(0.75 * sample_count) AS BIGINT)
            ) AS q75
            FROM global_ranked
        ),
        agent_q75 AS (
            SELECT agent, max(sample_count) AS sample_count,
                max(rate) FILTER (
                    WHERE rank_number = CAST(ceil(0.75 * sample_count) AS BIGINT)
                ) AS q75
            FROM agent_ranked
            GROUP BY agent
        )
        SELECT 0 AS sort_key, 'summary' AS row_kind, NULL AS agent,
            counts.valid_count, counts.invalid_count, counts.missing_count,
            NULL AS sample_count, global_q75.q75
        FROM counts CROSS JOIN global_q75
        UNION ALL
        SELECT 1, 'agent', agent, NULL, NULL, NULL, sample_count, q75
        FROM agent_q75
        ORDER BY sort_key, agent
    """
    try:
        rows = connection.execute(query).fetchall()
    except duckdb.Error as error:
        raise ProfileError("cannot inspect sessions parquet") from error

    summary = rows[0]
    per_agent = [
        {"agent": str(row[2]), "q75": float(row[7]), "sample_count": int(row[6])}
        for row in rows[1:]
    ]
    return {
        "global_q75": None if summary[7] is None else float(summary[7]),
        "invalid_count": int(summary[4]),
        "missing_count": int(summary[5]),
        "per_agent": per_agent,
        "status": "available",
        "valid_count": int(summary[3]),
    }


def _join_coverage(
    connection: duckdb.DuckDBPyConnection,
    name: str,
    source_table: str,
    source_column: str,
    target_table: str,
    target_column: str,
    table_paths: dict[str, Path],
    table_columns: dict[str, set[str]],
) -> dict[str, Any]:
    if source_table not in table_paths or target_table not in table_paths:
        missing = source_table if source_table not in table_paths else target_table
        return {"name": name, "reason": f"missing table: {missing}", "status": "unavailable"}
    missing_columns = [
        field
        for field, table, column in (
            (f"{source_table}.{source_column}", source_table, source_column),
            (f"{target_table}.{target_column}", target_table, target_column),
        )
        if column not in table_columns[table]
    ]
    if missing_columns:
        return {
            "name": name,
            "reason": f"missing columns: {', '.join(missing_columns)}",
            "status": "unavailable",
        }
    source_key = _sql_identifier(source_column)
    target_key = _sql_identifier(target_column)
    source_query = (
        f"SELECT DISTINCT {source_key} AS join_key FROM {_relation(table_paths[source_table])} "
        f"WHERE {source_key} IS NOT NULL"
    )
    target_query = (
        f"SELECT DISTINCT {target_key} AS join_key FROM {_relation(table_paths[target_table])} "
        f"WHERE {target_key} IS NOT NULL"
    )
    try:
        source_count = int(
            connection.execute(f"SELECT count(*) FROM ({source_query})").fetchone()[0]
        )
        unmatched_count = int(
            connection.execute(
                f"SELECT count(*) FROM ({source_query}) source "
                f"LEFT JOIN ({target_query}) target USING (join_key) "
                "WHERE target.join_key IS NULL"
            ).fetchone()[0]
        )
    except duckdb.Error as error:
        raise ProfileError(f"cannot calculate join coverage: {name}") from error
    return {
        "name": name,
        "source_non_null_keys": source_count,
        "status": "available",
        "unmatched_non_null_keys": unmatched_count,
    }


def _join_profiles(
    connection: duckdb.DuckDBPyConnection,
    table_paths: dict[str, Path],
    table_columns: dict[str, set[str]],
) -> list[dict[str, Any]]:
    specifications = (
        (
            "conversations.session_id->sessions.session_id",
            "conversations",
            "session_id",
            "sessions",
            "session_id",
        ),
        (
            "session_logs.session_id->sessions.session_id",
            "session_logs",
            "session_id",
            "sessions",
            "session_id",
        ),
        (
            "sessions.repo_id->repositories.repo_id",
            "sessions",
            "repo_id",
            "repositories",
            "repo_id",
        ),
        (
            "commits.checkpoint_pk->checkpoints.checkpoint_pk",
            "commits",
            "checkpoint_pk",
            "checkpoints",
            "checkpoint_pk",
        ),
        ("commits.repo_id->repositories.repo_id", "commits", "repo_id", "repositories", "repo_id"),
    )
    return [
        _join_coverage(connection, *specification, table_paths, table_columns)
        for specification in specifications
    ]


def _artifact_column_coverage(
    connection: duckdb.DuckDBPyConnection,
    commits_path: Path | None,
    table_columns: dict[str, set[str]],
) -> dict[str, Any]:
    """Report how much of R6's evidence is actually present and parseable.

    Plan §五.8 asks for this because R6 depends on it, and B7 turns on the
    answer: file_attribution covers 9,254 of 14,459 commits. Each column is
    read on its own -- commits.parquet keeps 1.07 GB of patch text in
    2,000-row groups, so touching several wide columns at once exceeds the
    memory limit even for a plain count.
    """
    required = ("agent_changes", "file_attribution", "patch")
    columns = table_columns.get("commits", set())
    if commits_path is None or _missing_columns(columns, required):
        return _unavailable(columns, required)

    coverage: dict[str, Any] = {"status": "available"}
    relation = _relation(commits_path)
    for column in required:
        identifier = _sql_identifier(column)
        try:
            total, present = connection.execute(
                f"SELECT count(*), count(*) FILTER (WHERE TRIM(COALESCE({identifier},"
                f" '')) <> '') FROM {relation}"
            ).fetchone()
        except duckdb.Error as error:
            raise ProfileError("cannot inspect commits parquet") from error
        coverage[column] = {"present_rows": int(present), "total_rows": int(total)}

    # Parseability is only meaningful for the two JSON columns; patch is a diff.
    for column in ("agent_changes", "file_attribution"):
        identifier = _sql_identifier(column)
        parsed = 0
        unparsable = 0
        empty = 0
        try:
            cursor = connection.execute(
                f"SELECT {identifier} FROM {relation}"
                f" WHERE TRIM(COALESCE({identifier}, '')) <> ''"
            )
            while rows := cursor.fetchmany(20):
                for (value,) in rows:
                    try:
                        document = json.loads(value)
                    except json.JSONDecodeError:
                        unparsable += 1
                        continue
                    if not isinstance(document, (dict, list)):
                        unparsable += 1
                    elif not document:
                        empty += 1
                    else:
                        parsed += 1
        except duckdb.Error as error:
            raise ProfileError("cannot inspect commits parquet") from error
        coverage[column].update(
            {"empty_rows": empty, "parsed_rows": parsed, "unparsable_rows": unparsable}
        )
    return coverage


def _session_ids(
    connection: duckdb.DuckDBPyConnection,
    sessions_path: Path | None,
    table_columns: dict[str, set[str]],
) -> list[str] | None:
    if sessions_path is None or "session_id" not in table_columns["sessions"]:
        return None
    try:
        rows = connection.execute(
            f"SELECT DISTINCT {_sql_identifier('session_id')} FROM {_relation(sessions_path)} "
            f"WHERE {_sql_identifier('session_id')} IS NOT NULL"
        ).fetchall()
    except duckdb.Error as error:
        raise ProfileError("cannot inspect sessions parquet") from error
    return sorted((str(row[0]) for row in rows), key=lambda value: value.encode("utf-8"))


def _dataset_hash(source_files: list[dict[str, Any]]) -> str:
    fields: list[Any] = ["dataset-hash-v1"]
    for source_file in source_files:
        fields.extend((source_file["path"], source_file["bytes"], source_file["sha256"]))
    return canonical_hash(*fields)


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


def stage_manifest_path(output_dir: Path, stage: str) -> Path:
    """Name the manifest of one stage, so stages can chain in one out dir."""
    if stage not in STAGES:
        raise ProfileError(f"unknown stage: {stage}")
    return Path(output_dir) / f"{stage}-stage-manifest.json"


def read_stage_manifest(output_dir: Path, stage: str) -> dict[str, Any] | None:
    """Read a stage manifest, or report None when the stage never ran."""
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


def implementation_hash() -> str:
    """Hash the implementation and its output formats, per plan §三."""
    return canonical_hash(
        "implementation-hash-v1",
        stream_sha256(Path(__file__)),
        CHECKPOINT_FORMAT_VERSION,
        BUNDLE_SCHEMA_VERSION,
    )


def require_complete_stage(
    output_dir: Path, stage: str, guards: dict[str, Any]
) -> dict[str, Any]:
    """Accept an upstream stage only if it completed with identical guards."""
    manifest = read_stage_manifest(output_dir, stage)
    if manifest is None or manifest.get("status") != "complete":
        raise ProfileError(f"stage {stage} has not completed in this output directory")
    recorded = manifest.get("guards")
    if not isinstance(recorded, dict):
        raise ProfileError(f"stage {stage} recorded no resume guard")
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
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Record a completed stage together with the guards it ran under."""
    manifest = {
        **(extra or {}),
        "guards": {
            field: guards[field] for field in RESUME_GUARD_FIELDS if field in guards
        },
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
    transcripts = os.path.normcase(str((dataset_dir / "transcripts").resolve(strict=False)))
    output = os.path.normcase(str(output_dir.resolve(strict=False)))
    try:
        inside_transcripts = os.path.commonpath((transcripts, output)) == transcripts
    except ValueError:
        inside_transcripts = False
    if inside_transcripts:
        raise ProfileError("out must not equal or be inside dataset transcripts")


def profile_dataset(dataset_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Create deterministic profile and stage-manifest JSON documents."""
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    _validate_output_location(dataset_dir, output_dir)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise ProfileError("cannot create output directory") from error

    progress = ProgressReporter()
    try:
        progress.report("discovering sources", boundary=True)
        source_files, parquet_paths, transcript_paths = discover_sources(dataset_dir)
        table_paths = {path.stem: path for path in parquet_paths}
        source_files_by_path = {source_file["path"]: source_file for source_file in source_files}
        connection = duckdb.connect()
        try:
            parquet_tables: list[dict[str, Any]] = []
            schema_records: list[tuple[str, str, str, bool]] = []
            for path in parquet_paths:
                table_profile, records = _inspect_parquet(connection, path)
                source_file = source_files_by_path[_relative_path(path, dataset_dir)]
                table_profile["bytes"] = source_file["bytes"]
                table_profile["sha256"] = source_file["sha256"]
                parquet_tables.append(table_profile)
                schema_records.extend(records)
            parquet_tables.sort(key=lambda item: item["table"].encode("utf-8"))
            schema_records.sort(
                key=lambda record: (record[0].encode("utf-8"), record[1].encode("utf-8"))
            )
            table_columns = {
                table["table"]: {column["name"] for column in table["columns"]}
                for table in parquet_tables
            }
            schema_fields: list[Any] = ["schema-hash-v1", SCHEMA_CONTRACT_VERSION]
            for table, column, source_type, nullable in schema_records:
                schema_fields.extend((table, column, source_type, nullable))
            schema_hash = canonical_hash(*schema_fields)
            conversations, parquet_thinking_ids = _conversation_profile(
                connection,
                table_paths.get("conversations"),
                table_columns,
            )
            session_ids = _session_ids(connection, table_paths.get("sessions"), table_columns)
            transcripts = _transcript_profile(
                transcript_paths,
                source_files,
                dataset_dir,
                session_ids,
                parquet_thinking_ids,
            )
            retention = _retention_profile(connection, table_paths.get("sessions"), table_columns)
            joins = _join_profiles(connection, table_paths, table_columns)
        finally:
            connection.close()

        # A separate bounded connection: reading commits.parquet needs the 2 GiB
        # limit and single-threaded execution, which the rest of the profile does
        # not, and mixing the two settings on one connection is a hazard.
        progress.report("measuring artifact coverage", boundary=True)
        artifact_connection = _connect()
        try:
            artifact_connection.execute("SET threads=1")
            artifacts = _artifact_column_coverage(
                artifact_connection, table_paths.get("commits"), table_columns
            )
        finally:
            artifact_connection.close()

        profile = {
            "artifact_columns": artifacts,
            "conversations": conversations,
            "dataset_hash": _dataset_hash(source_files),
            "joins": joins,
            "parquet_tables": parquet_tables,
            "profile_version": PROFILE_VERSION,
            "retention": retention,
            "schema_contract_version": SCHEMA_CONTRACT_VERSION,
            "schema_hash": schema_hash,
            "source_files": source_files,
            "transcripts": transcripts,
        }
        progress.report("writing profile", boundary=True)
        profile_path = output_dir / "profile.json"
        _atomic_write_json(profile_path, profile)
        write_stage_manifest(
            output_dir,
            "profile",
            {
                "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
                "dataset_hash": profile["dataset_hash"],
                "implementation_hash": implementation_hash(),
                "schema_hash": schema_hash,
            },
            outputs={
                "profile.json": {
                    "bytes": profile_path.stat().st_size,
                    "sha256": stream_sha256(profile_path),
                }
            },
            extra={
                "schema_contract_version": SCHEMA_CONTRACT_VERSION,
                "source_files": source_files,
            },
        )
        return profile
    except ProfileError as error:
        _write_failure_manifest(output_dir, "profile", error)
        raise
    except (OSError, duckdb.Error, ValueError) as error:
        failure = ProfileError("profile failed while reading dataset")
        _write_failure_manifest(output_dir, "profile", failure)
        raise failure from error


# file_attribution carries one summary entry per commit; it is not a file.
_ATTRIBUTION_AGGREGATE_KEY = "__aggregate__"


def _attribution_of(agent_path: str, attribution: dict[str, Any]) -> tuple[bool, Any]:
    """Match an absolute agent path to a repo-relative attribution key.

    425,530 of the 430,996 real agent_changes entries are absolute local paths
    while every attribution key is repo-relative, so they meet on a path
    boundary suffix. The longest match wins, so ``src/a.py`` never shadows
    ``lib/src/a.py``.
    """
    posix = agent_path.replace("\\", "/")
    best_key: str | None = None
    for key, entry in attribution.items():
        if key == _ATTRIBUTION_AGGREGATE_KEY or not isinstance(entry, dict):
            continue
        relative = key.replace("\\", "/")
        if posix == relative or posix.endswith("/" + relative):
            if best_key is None or len(relative) > len(best_key):
                best_key = relative
    if best_key is None:
        return False, None
    for key, entry in attribution.items():
        if key.replace("\\", "/") == best_key and isinstance(entry, dict):
            return True, entry.get("attribution")
    return False, None


def artifact_signals(
    dataset_dir: Path,
    session_ids: Any,
    *,
    connection: duckdb.DuckDBPyConnection | None = None,
    temp_directory: Path | None = None,
) -> dict[str, Any]:
    """Index the artifact evidence of plan §七 R6, per session.

    Two observable facts, neither of which is a redundancy verdict: a file the
    agent wrote whose committed version is attributed to a human alone, and a
    file the agent wrote that the commit's attribution never mentions. Only
    ``agent_changes`` and ``file_attribution`` that actually resolve are used;
    ``file_attribution`` is present for 9,254 of 14,459 commits, so the
    coverage travels with the index.
    """
    dataset_dir = Path(dataset_dir)
    selected = _conversation_session_filter(session_ids)
    owned = connection is None
    active = connection if connection is not None else _connect(temp_directory)
    signals: dict[str, dict[str, Any]] = {session_id: {} for session_id in selected or ()}
    observed: dict[str, dict[str, dict[str, Any]]] = {}
    coverage = {
        "commits_read": 0,
        "commits_with_attribution": 0,
        "unparsable_agent_changes": 0,
        "unparsable_file_attribution": 0,
    }
    try:
        active.execute("SET threads=1")
        # R6 is a first-class channel but stays bound by what the data actually
        # connects: a corpus without these columns disables it rather than
        # failing the run.
        required = {"agent_changes", "checkpoint_pk", "commit_index", "file_attribution"}
        for path, columns in (
            (dataset_dir / "commits.parquet", required),
            (dataset_dir / "checkpoints.parquet", {"checkpoint_pk", "session_pks"}),
        ):
            if not path.is_file():
                return {"coverage": coverage, "missing": sorted(columns), "signals": {}}
            present = {
                str(column[0])
                for column in active.execute(
                    f"SELECT * FROM {_relation(path)} LIMIT 0"
                ).description
            }
            missing = columns - present
            if missing:
                return {"coverage": coverage, "missing": sorted(missing), "signals": {}}
        checkpoints_relation = _relation(dataset_dir / "checkpoints.parquet")
        if selected is None:
            cursor = active.execute(
                f"SELECT checkpoint_pk, session_pks FROM {checkpoints_relation}"
            )
        else:
            _temporary_id_table(active, "selected_session", selected)
            cursor = active.execute(
                f"SELECT checkpoint_pk, session_pks FROM {checkpoints_relation}"
                " WHERE EXISTS (SELECT 1 FROM selected_session WHERE list_contains("
                "json_extract_string(session_pks, '$[*]'), selected_session.id))"
            )
        sessions_by_checkpoint: dict[str, list[str]] = {}
        while rows := cursor.fetchmany(200):
            for checkpoint_pk, session_pks in rows:
                members = _json_list(session_pks)
                if selected is not None:
                    members = [session_id for session_id in members if session_id in signals]
                else:
                    for session_id in members:
                        signals.setdefault(session_id, {})
                sessions_by_checkpoint[str(checkpoint_pk)] = members

        # Only the four columns R6 needs, so the 1 GB patch column is never read.
        # One pass, not one per checkpoint group: DuckDB reads a row group's
        # whole column chunk either way, so splitting the checkpoints saved no
        # memory and cost 671 scans of the file.
        _temporary_id_table(active, "commit_checkpoint", sessions_by_checkpoint)
        cursor = active.execute(
            "SELECT checkpoint_pk, commit_index, agent_changes, file_attribution"
            f" FROM {_relation(dataset_dir / 'commits.parquet')}"
            " WHERE checkpoint_pk IN (SELECT id FROM commit_checkpoint)"
        )
        while rows := cursor.fetchmany(20):
            for checkpoint_pk, commit_index, changes, attribution in rows:
                coverage["commits_read"] += 1
                locator = f"{checkpoint_pk}#{commit_index}"
                try:
                    entries = json.loads(changes) if changes else []
                except json.JSONDecodeError:
                    coverage["unparsable_agent_changes"] += 1
                    continue
                if not isinstance(entries, list) or not entries:
                    continue
                if not attribution:
                    continue
                try:
                    attributed = json.loads(attribution)
                except json.JSONDecodeError:
                    coverage["unparsable_file_attribution"] += 1
                    continue
                if not isinstance(attributed, dict):
                    coverage["unparsable_file_attribution"] += 1
                    continue
                coverage["commits_with_attribution"] += 1
                members = sessions_by_checkpoint[str(checkpoint_pk)]
                for entry in entries:
                    path = entry.get("file_path") if isinstance(entry, dict) else None
                    if not _nonempty_string(path):
                        continue
                    found, verdict = _attribution_of(path, attributed)
                    for session_id in members:
                        seen = observed.setdefault(session_id, {}).setdefault(
                            path, {"locator": locator, "verdicts": set()}
                        )
                        if found:
                            seen["verdicts"].add(verdict)
        # A verdict is only meaningful across the whole session. One commit
        # attributes only the files it touched, so "absent here" is not evidence
        # of anything until every commit the session reaches has been asked.
        for session_id, paths in observed.items():
            for path, seen in paths.items():
                verdicts = seen["verdicts"]
                if "human_only" in verdicts:
                    signals[session_id][path] = {
                        "attribution": "human_only",
                        "commit_locator": seen["locator"],
                        "rule_id": "R6.agent_change_overwritten",
                    }
                elif not verdicts:
                    signals[session_id][path] = {
                        "attribution": None,
                        "commit_locator": seen["locator"],
                        "rule_id": "R6.agent_change_uncommitted",
                    }
    except duckdb.Error as error:
        raise ProfileError("artifact signals failed while reading dataset") from error
    finally:
        if owned:
            active.close()
    return {"coverage": coverage, "signals": signals}


def session_retention_index(
    dataset_dir: Path,
    *,
    connection: duckdb.DuckDBPyConnection | None = None,
    temp_directory: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Read each session's agent, repo and code-survival rate, per plan §六.

    ``agent_percentage`` is deliberately not used: it reports the agent's share
    of the final commit, not whether the agent's own lines survived.
    """
    dataset_dir = Path(dataset_dir)
    owned = connection is None
    active = connection if connection is not None else _connect(temp_directory)
    index: dict[str, dict[str, Any]] = {}
    try:
        path = dataset_dir / "sessions.parquet"
        if not path.is_file():
            return index
        present = {
            str(column[0])
            for column in active.execute(f"SELECT * FROM {_relation(path)} LIMIT 0").description
        }
        required = {"session_id", "agent", "repo_id", "agent_lines", "human_modified",
                    "human_removed"}
        if required - present:
            return index
        cursor = active.execute(
            "SELECT session_id, agent, repo_id, TRY_CAST(agent_lines AS DOUBLE),"
            " TRY_CAST(human_modified AS DOUBLE), TRY_CAST(human_removed AS DOUBLE)"
            f" FROM {_relation(path)}"
        )
        while rows := cursor.fetchmany(1000):
            for session_id, agent, repo_id, agent_lines, modified, removed in rows:
                survival = None
                values = (agent_lines, modified, removed)
                if all(
                    value is not None and math.isfinite(value) and value >= 0
                    for value in values
                ) and sum(values) > 0:
                    survival = agent_lines / sum(values)
                index[str(session_id)] = {
                    "agent": agent,
                    "repo_id": repo_id,
                    "survival": survival,
                }
    except duckdb.Error as error:
        raise ProfileError("cannot read session retention") from error
    finally:
        if owned:
            active.close()
    return index


def _instant(value: Any) -> datetime.datetime | None:
    """Read one of the two timestamp spellings the corpus uses, as UTC."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=datetime.UTC)
    return parsed.astimezone(datetime.UTC)


def _thinking_texts(value: Any) -> Iterator[str]:
    if isinstance(value, list):
        for item in value:
            yield from _thinking_texts(item)
        return
    if not isinstance(value, dict):
        return
    if value.get("type") == "thinking":
        for name in ("thinking", "text", "content"):
            text = value.get(name)
            if isinstance(text, str) and text.strip():
                yield text
                return
        return
    for name in ("message", "content"):
        if name in value:
            yield from _thinking_texts(value[name])


def transcript_thinking_events(
    transcript_path: Path, session_id: str, parquet_events: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Recover reasoning that only the transcript holds, per plan §七 R4.

    Parquet stores ``assistant_thinking`` for 670 sessions while 3,144 more
    carry non-empty reasoning only in their JSONL. The two sides share no
    identifiers -- ``turn_id`` is the synthetic ``session_id#turn_number`` and
    the transcript has entries Parquet never stored -- so a recovered block is
    placed by its timestamp, after the last Parquet turn that precedes it.
    """
    transcript_path = Path(transcript_path)
    ordered: list[tuple[datetime.datetime, int]] = sorted(
        (
            (instant, event["turn_number"])
            for event in parquet_events
            if (instant := _instant(event.get("timestamp"))) is not None
        ),
        key=lambda item: (item[0], item[1]),
    )
    fallback_turn = min(
        (event["turn_number"] for event in parquet_events),
        default=0,
    )

    events: list[dict[str, Any]] = []
    try:
        lines = transcript_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return events
    for number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            entry = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        texts = list(_thinking_texts(entry))
        if not texts:
            continue
        instant = _instant(entry.get("timestamp"))
        turn_number = fallback_turn
        if instant is not None:
            preceding = [turn for moment, turn in ordered if moment <= instant]
            if preceding:
                turn_number = preceding[-1]
        locator = f"{transcript_path.name}#{number}"
        for index, text in enumerate(texts):
            events.append(
                {
                    "content": text,
                    "content_source": "transcript",
                    "role": "assistant",
                    "session_id": session_id,
                    "source_locator": f"{locator}#{index}",
                    "source_row": {
                        "block_index": index,
                        "session_id": session_id,
                        "thinking": text,
                        "timestamp": entry.get("timestamp"),
                        "transcript_line": number,
                        "uuid": entry.get("uuid"),
                    },
                    "source_table": "transcripts",
                    "transcript_line": number,
                    "transcript_locator": locator,
                    "turn_number": turn_number,
                    "turn_type": "assistant_thinking",
                }
            )
    return events


def _materialize_profile(bundle: sqlite3.Connection, profile: dict[str, Any]) -> None:
    """Copy the profile's facts into the bundle so it stands on its own."""
    for source_file in profile["source_files"]:
        bundle.execute(
            "INSERT OR REPLACE INTO source_file (relative_path, byte_size, sha256,"
            " file_kind, row_count, readable, error) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                source_file["path"],
                source_file["bytes"],
                source_file["sha256"],
                source_file["kind"],
                source_file.get("row_count"),
                1 if source_file.get("error") is None else 0,
                source_file.get("error"),
            ),
        )
    for table in profile["parquet_tables"]:
        for column in table["columns"]:
            bundle.execute(
                "INSERT OR REPLACE INTO source_schema (table_name, column_name,"
                " source_type, nullable, null_count, duplicate_count, sqlite_type)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    table["table"],
                    column["name"],
                    column["type"],
                    None if column.get("nullable") is None else int(column["nullable"]),
                    (table.get("primary_key") or {}).get("null_count"),
                    (table.get("primary_key") or {}).get("duplicate_count"),
                    "TEXT",
                ),
            )
        bundle.execute(
            "INSERT OR REPLACE INTO source_stat (stat_scope, stat_key, stat_value)"
            " VALUES ('row_count', ?, ?)",
            (table["table"], _canonical_json(table.get("row_count")).decode("utf-8")),
        )
    # Everything else the profile measured is kept verbatim, so a later reader
    # never has to go back to a 2.4 GB corpus to answer a question about it.
    for scope in ("conversations", "joins", "retention", "transcripts"):
        section = profile.get(scope)
        if section is None:
            continue
        entries = section.items() if isinstance(section, dict) else enumerate(section)
        for key, value in entries:
            bundle.execute(
                "INSERT OR REPLACE INTO source_stat (stat_scope, stat_key, stat_value)"
                " VALUES (?, ?, ?)",
                (scope, str(key), _canonical_json(value).decode("utf-8")),
            )


def pilot_sessions(
    dataset_dir: Path,
    dataset_hash: str,
    *,
    sample_size: int = 200,
    connection: duckdb.DuckDBPyConnection | None = None,
) -> list[str]:
    """Choose the deterministic pilot sample of plan §三.

    Stratified by agent so a rare agent is not lost, then ordered inside each
    stratum by ``SHA256(dataset_hash + session_id)``. No random seed and no
    hand-picking, so the same dataset always yields the same 200 sessions.
    """
    if type(sample_size) is not int or sample_size <= 0:
        raise ValueError("sample_size must be a positive integer")
    index = session_retention_index(dataset_dir, connection=connection)
    by_agent: defaultdict[str, list[tuple[str, str]]] = defaultdict(list)
    for session_id, metadata in index.items():
        agent = metadata.get("agent")
        by_agent[str(agent)].append(
            (canonical_hash("pilot-sample-v1", dataset_hash, session_id), session_id)
        )
    for ordered in by_agent.values():
        ordered.sort()
    selected: list[str] = []
    depth = 0
    agents = sorted(by_agent)
    while len(selected) < sample_size and any(
        depth < len(by_agent[agent]) for agent in agents
    ):
        for agent in agents:
            if depth < len(by_agent[agent]) and len(selected) < sample_size:
                selected.append(by_agent[agent][depth][1])
        depth += 1
    return sorted(selected, key=lambda value: value.encode("utf-8"))


def _control_windows(
    events: list[dict[str, Any]],
    session_id: str,
    dataset_hash: str,
    rules_hash: str,
    policy: dict[str, Any],
    metadata: dict[str, Any],
    thresholds: dict[str | None, float],
) -> list[dict[str, Any]]:
    """Build every control window of a session, or none if it does not qualify.

    Reuses the candidate boundary recovery unchanged, per plan §九.2: there is
    no second windowing path, only a different anchor.
    """
    survival = metadata.get("survival")
    threshold = thresholds.get(metadata.get("agent"), thresholds.get(None))
    if threshold is None or not isinstance(survival, float) or survival < threshold:
        return []
    ordered = sorted(events, key=_event_sort_key)
    pseudo_hits = [
        {
            "event_identity": _event_identity(anchor),
            "rule_id": "control-anchor-v1",
            "session_id": session_id,
            "signal_origin": "control",
            "source_locator": _source_locator(anchor),
            "turn_id": anchor.get("turn_id"),
            "turn_number": anchor.get("turn_number"),
        }
        for anchor in control_anchors(ordered, policy)
    ]
    if not pseudo_hits:
        return []
    windows = recover_candidate_windows(
        events, pseudo_hits, dataset_hash, rules_hash, policy
    )
    for window in windows:
        # A control never carries signals, and its identity says "control".
        window["signal_hits"] = []
        window["window_kind"] = "control"
        window["window_id"] = canonical_hash(
            dataset_hash, session_id, window["start_turn"], window["end_turn"], "control"
        )
    return windows


def _materialize_control_matches(
    bundle: sqlite3.Connection, matches: list[dict[str, Any]], control_pool: list[dict[str, Any]]
) -> None:
    """Record the pairs, and keep every control window the run extracted.

    The pairing is a view over the pool, not a filter on it. An unmatched
    control already cost a full corpus scan, so deleting it would mean
    re-scanning the moment anyone wants to pair on different terms.
    """
    survival_by_window = {
        control["window_id"]: control.get("survival") for control in control_pool
    }
    for match in matches:
        bundle.execute(
            "INSERT OR REPLACE INTO control_match (candidate_id, control_id,"
            " match_level, agent_id, repo_id, candidate_event_count,"
            " control_event_count, candidate_char_count, control_char_count,"
            " size_distance, retention_metric, retention_value)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'code_survival_rate', ?)",
            (
                match["candidate_id"],
                match["control_id"],
                match["match_level"],
                match["agent_id"],
                match["repo_id"],
                match["candidate_event_count"],
                match["control_event_count"],
                match["candidate_char_count"],
                match["control_char_count"],
                match["size_distance"],
                survival_by_window.get(match["control_id"]),
            ),
        )


def _write_resume_state(bundle: sqlite3.Connection, guards: dict[str, Any]) -> None:
    bundle.execute(
        "INSERT OR REPLACE INTO resume_state (resume_state_id,"
        " checkpoint_format_version, dataset_hash, implementation_hash,"
        " matching_hash, rules_hash, schema_hash, window_hash,"
        " sessions_scanned, max_session_events, max_session_chars)"
        " VALUES (1, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0)",
        tuple(guards[field] for field in RESUME_GUARD_FIELDS),
    )


def _require_resume_state(bundle: sqlite3.Connection, guards: dict[str, Any]) -> dict[str, Any]:
    """Accept a partial bundle only when every guard still describes this run.

    Plan §十一.18 and §十一.23: each of the five research hashes and both
    runtime guards must match. Resuming across a changed rule set or a changed
    script would silently mix two implementations inside one bundle, which no
    later check could take apart.
    """
    try:
        row = bundle.execute(
            "SELECT %s, sessions_scanned, max_session_events, max_session_chars"
            " FROM resume_state WHERE resume_state_id = 1" % ", ".join(RESUME_GUARD_FIELDS)
        ).fetchone()
    except sqlite3.Error as error:
        raise ProfileError("bundle carries no resume state") from error
    if row is None:
        raise ProfileError("bundle carries no resume state")
    for field, recorded in zip(RESUME_GUARD_FIELDS, row, strict=False):
        if recorded != guards[field]:
            raise ProfileError(f"resume guard {field} does not match this run")
    return {
        "max_session_chars": row[len(RESUME_GUARD_FIELDS) + 2],
        "max_session_events": row[len(RESUME_GUARD_FIELDS) + 1],
    }


def _discard_incomplete_sessions(bundle: sqlite3.Connection) -> None:
    """Drop whatever a killed run left behind for a session it never finished.

    A session is checkpointed only after all of its windows are written, so
    anything belonging to a session outside the checkpoint is a partial write
    and has to go before the scan reaches that session again.
    """
    unfinished = "session_id NOT IN (SELECT session_id FROM recall_checkpoint)"
    orphan_windows = f'SELECT window_id FROM "window" WHERE {unfinished}'
    bundle.execute("DELETE FROM control_match")
    bundle.execute(f"DELETE FROM window_signal WHERE window_id IN ({orphan_windows})")
    bundle.execute(f"DELETE FROM window_event WHERE window_id IN ({orphan_windows})")
    bundle.execute(f'DELETE FROM "window" WHERE {unfinished}')
    bundle.execute(f"DELETE FROM signal_hit WHERE {unfinished}")
    bundle.execute(f"DELETE FROM event WHERE {unfinished}")
    bundle.execute(f"DELETE FROM source_record WHERE session_id IS NOT NULL AND {unfinished}")


def _window_pools(
    bundle: sqlite3.Connection, retention: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read both pools back out of the bundle rather than off the scan.

    A resumed run holds only the sessions it scanned this time, so matching
    from memory would pair over a fraction of the pool. Reading the pools from
    the bundle gives the resumed run and the clean run one code path, which is
    what lets their content hashes agree.
    """
    pools: dict[str, list[dict[str, Any]]] = {"candidate": [], "control": []}
    for window_id, kind, session_id, event_count, char_count in bundle.execute(
        'SELECT window_id, window_kind, session_id, event_count, char_count'
        ' FROM "window" ORDER BY window_id'
    ):
        metadata = retention.get(session_id) or {}
        pools[kind].append(
            {
                "agent": metadata.get("agent"),
                "char_count": char_count,
                "event_count": event_count,
                "repo_id": metadata.get("repo_id"),
                "session_id": session_id,
                "survival": metadata.get("survival"),
                "window_id": window_id,
            }
        )
    return pools["candidate"], pools["control"]


def _bundle_signal_hits(bundle: sqlite3.Connection) -> list[dict[str, Any]]:
    """Rebuild the provenance audit input from the rows actually stored."""
    return [
        {
            "rule_id": rule_id,
            "raw_value": json.loads(source_value) if source_value is not None else None,
            "session_id": session_id,
            "signal_origin": signal_origin,
            "source_locator": source_locator,
            "turn_id": turn_id,
        }
        for rule_id, source_value, session_id, signal_origin, source_locator, turn_id in (
            bundle.execute(
                "SELECT rule_id, source_value, session_id, signal_origin,"
                " source_locator, turn_id FROM signal_hit ORDER BY signal_hit_id"
            )
        )
    ]


def recall_dataset(
    dataset_dir: Path,
    output_dir: Path,
    *,
    rules_path: Path | None = None,
    session_ids: Any = None,
    bundle_name: str = "candidates.sqlite",
    max_session_events: int = 500_000,
    max_session_chars: int = 200_000_000,
    resume: bool = False,
) -> dict[str, Any]:
    """Recall candidate windows into a self-contained SQLite bundle.

    Refuses to start unless ``profile`` completed in the same output directory
    under the same guards, so recall can never describe a dataset or an
    implementation other than the one that was actually profiled.

    ``resume`` continues a bundle a killed run left behind, session by session.
    It refuses outright when any guard has moved, and starts clean when there
    is nothing to continue.
    """
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    started_at = datetime.datetime.now(datetime.UTC).isoformat()
    try:
        profile_manifest = read_stage_manifest(output_dir, "profile")
        if profile_manifest is None or profile_manifest.get("status") != "complete":
            raise ProfileError("stage profile has not completed in this output directory")
        try:
            profile = json.loads((output_dir / "profile.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ProfileError("cannot read profile.json") from error
        guards = {
            "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
            "dataset_hash": profile["dataset_hash"],
            "implementation_hash": implementation_hash(),
            "schema_hash": profile["schema_hash"],
        }
        require_complete_stage(output_dir, "profile", guards)

        rules, rules_hash = load_rules(RULES_PATH if rules_path is None else Path(rules_path))
        policy = window_policy(profile)
        guards["rules_hash"] = rules_hash
        guards["window_hash"] = window_hash(policy)
        matching = control_matching_policy()
        guards["matching_hash"] = matching_hash(matching)

        bundle_path = output_dir / bundle_name
        resumed = resume and bundle_path.is_file()
        if not resumed:
            for suffix in ("", "-wal", "-shm"):
                bundle_path.with_name(bundle_path.name + suffix).unlink(missing_ok=True)
        bundle = connect_bundle(bundle_path)
        try:
            if resumed:
                carried = _require_resume_state(bundle, guards)
                _discard_incomplete_sessions(bundle)
                completed = {
                    row[0]
                    for row in bundle.execute("SELECT session_id FROM recall_checkpoint")
                }
            else:
                carried = {"max_session_chars": 0, "max_session_events": 0}
                completed = set()
                create_bundle_schema(bundle)
                _write_resume_state(bundle, guards)
                _materialize_profile(bundle, profile)
                bundle.execute(
                    "INSERT INTO run_manifest (run_id, dataset_hash, rules_hash,"
                    " schema_hash, window_hash, implementation_hash,"
                    " checkpoint_format_version, output_schema_implementation_version,"
                    " bundle_schema_version, code_version, parameters_json,"
                    " source_license, started_at, status) VALUES (?, ?, ?, ?, ?, ?, ?,"
                    " ?, ?, ?, ?, ?, ?, 'running')",
                    (
                        canonical_hash("run-id-v1", guards["dataset_hash"], started_at),
                        guards["dataset_hash"],
                        rules_hash,
                        guards["schema_hash"],
                        guards["window_hash"],
                        guards["implementation_hash"],
                        CHECKPOINT_FORMAT_VERSION,
                        BUNDLE_SCHEMA_VERSION,
                        BUNDLE_SCHEMA_VERSION,
                        PROFILE_VERSION,
                        _canonical_json(
                            {
                                "duckdb": duckdb_runtime_config(),
                                "rules_path": (
                                    Path(rules_path).name if rules_path else "rules.v1.json"
                                ),
                                "session_ids": _conversation_session_filter(session_ids),
                                "window_policy": policy,
                            }
                        ).decode("utf-8"),
                        SOURCE_LICENSE,
                        started_at,
                    ),
                )

            progress = ProgressReporter()
            progress.report("indexing artifact evidence", boundary=True)
            artifacts = artifact_signals(dataset_dir, session_ids)
            materialize_rules(
                bundle,
                rules,
                signal_availability(True if artifacts["signals"] else None),
            )
            for metric, value in artifacts["coverage"].items():
                bundle.execute(
                    "INSERT OR REPLACE INTO source_stat (stat_scope, stat_key,"
                    " stat_value) VALUES ('artifact_coverage', ?, ?)",
                    (metric, _canonical_json(value).decode("utf-8")),
                )
            retention_index = session_retention_index(dataset_dir)
            thresholds = control_thresholds(profile.get("retention") or {})

            counts = {
                "max_session_chars": carried["max_session_chars"],
                "max_session_events": carried["max_session_events"],
            }
            for session_id, events in iter_conversation_sessions(
                dataset_dir, session_ids=session_ids
            ):
                if session_id in completed:
                    continue
                progress.report(f"recalling {session_id}")
                # DuckDB's limit does not bound what Python then holds. The
                # largest real session is 137,991 events and 50.9 MB of content,
                # so the ceiling sits above that and fails loudly rather than
                # letting a future, larger corpus thrash unnoticed.
                session_chars = sum(
                    len(event["content"])
                    for event in events
                    if isinstance(event.get("content"), str)
                )
                counts["max_session_events"] = max(
                    counts["max_session_events"], len(events)
                )
                counts["max_session_chars"] = max(counts["max_session_chars"], session_chars)
                if len(events) > max_session_events or session_chars > max_session_chars:
                    raise ProfileError(
                        f"session {session_id} exceeds the configured per-session limit"
                    )
                if not any(
                    event.get("turn_type") == "assistant_thinking" for event in events
                ):
                    events = events + transcript_thinking_events(
                        dataset_dir / "transcripts" / f"{session_id}.jsonl",
                        session_id,
                        events,
                    )
                hits = evaluate_signal_hits(
                    events, rules, artifact_signals=artifacts["signals"]
                )
                metadata = retention_index.get(session_id) or {}
                if hits:
                    materialize_windows(
                        bundle,
                        recover_candidate_windows(
                            events, hits, guards["dataset_hash"], rules_hash, policy
                        ),
                    )
                else:
                    # Plan §九.1: a session with no enabled hit at all. R3 covers
                    # both interrupt literals and discarded queue prompts, so
                    # "no hit" already excludes the sessions that bullet names.
                    materialize_windows(
                        bundle,
                        _control_windows(
                            events,
                            session_id,
                            guards["dataset_hash"],
                            rules_hash,
                            policy,
                            metadata,
                            thresholds,
                        ),
                    )
                # Only now is the session whole in the bundle, so only now may a
                # later run skip it.
                bundle.execute(
                    "INSERT OR REPLACE INTO recall_checkpoint (session_id,"
                    " completed_at) VALUES (?, ?)",
                    (session_id, datetime.datetime.now(datetime.UTC).isoformat()),
                )
                bundle.execute(
                    "UPDATE resume_state SET sessions_scanned ="
                    " (SELECT COUNT(*) FROM recall_checkpoint), max_session_events = ?,"
                    " max_session_chars = ? WHERE resume_state_id = 1",
                    (counts["max_session_events"], counts["max_session_chars"]),
                )

            # Both pools come back out of the bundle rather than off this scan:
            # a resumed run only scanned part of the corpus, and matching over
            # part of the pool would not be the run the manifest describes.
            candidate_pool, control_pool = _window_pools(bundle, retention_index)
            all_hits = _bundle_signal_hits(bundle)
            matches, unmatched = match_control_windows(candidate_pool, control_pool)
            bundle.execute("DELETE FROM control_match")
            _materialize_control_matches(bundle, matches, control_pool)
            recalled_sessions = sorted({window["session_id"] for window in candidate_pool})
            # Every control session, not only the paired ones: a window that
            # keeps its events but loses its session row is not restorable.
            control_sessions = sorted({control["session_id"] for control in control_pool})
            sessions_scanned = int(
                bundle.execute("SELECT COUNT(*) FROM recall_checkpoint").fetchone()[0]
            )
            source_counts = materialize_source_records(
                bundle, dataset_dir, [*recalled_sessions, *control_sessions]
            )
            audit = audit_signal_sources(all_hits)
            for metric, value in (
                ("control_matched", len(matches)),
                ("control_sessions", len(control_sessions)),
                ("control_windows", len(control_pool)),
                ("max_session_chars", counts["max_session_chars"]),
                ("max_session_events", counts["max_session_events"]),
                ("sessions_scanned", sessions_scanned),
                ("sessions_with_candidates", len(recalled_sessions)),
                ("signal_hits", len(all_hits)),
                ("windows", len(candidate_pool)),
                *((f"source_records.{table}", value) for table, value in source_counts.items()),
            ):
                bundle.execute(
                    "INSERT OR REPLACE INTO stage_metric (stage, metric_name,"
                    " metric_value) VALUES ('recall', ?, ?)",
                    (metric, _canonical_json(value).decode("utf-8")),
                )
            for key, value in (
                ("pipeline_provenance", audit["pipeline_provenance"]),
                ("out_of_schema_signals", summarize_out_of_schema_signals(all_hits)),
            ):
                bundle.execute(
                    "INSERT OR REPLACE INTO source_stat (stat_scope, stat_key,"
                    " stat_value) VALUES ('recall', ?, ?)",
                    (key, _canonical_json(value).decode("utf-8")),
                )
        finally:
            bundle.close()

        bundle_manifest = write_bundle_manifest(
            output_dir,
            bundle_name,
            guards,
            session_map={
                "candidate_sessions": recalled_sessions,
                "control_sessions": control_sessions,
            },
        )
        summary = {
            "bundle_manifest_path": "bundle-manifest.json",
            "bundle_path": bundle_name,
            "content_hash": bundle_manifest["content_hash"],
            "run_identity_hash": bundle_manifest["run_identity_hash"],
            "counts": {
                "control_matched": len(matches),
                "control_pool": len(control_pool),
                "control_unmatched_candidates": len(unmatched),
                "sessions_scanned": sessions_scanned,
                "sessions_with_candidates": len(recalled_sessions),
                "signal_hit": len(all_hits),
                "source_record": sum(source_counts.values()),
                "window": len(candidate_pool),
            },
            "out_of_schema_signals": summarize_out_of_schema_signals(all_hits),
            "pipeline_provenance": audit["pipeline_provenance"],
            "stage_manifest_path": stage_manifest_path(output_dir, "recall").name,
            "status": "complete",
        }
        write_stage_manifest(
            output_dir,
            "recall",
            guards,
            outputs={
                bundle_name: {
                    "bytes": bundle_path.stat().st_size,
                    "sha256": stream_sha256(bundle_path),
                }
            },
            extra={"counts": summary["counts"]},
        )
        return summary
    except ProfileError as error:
        _write_failure_manifest(output_dir, "recall", error)
        raise
    except (OSError, duckdb.Error, sqlite3.Error, ValueError) as error:
        failure = ProfileError("recall failed while reading dataset")
        _write_failure_manifest(output_dir, "recall", failure)
        raise failure from error


def _bundle_counts(connection: sqlite3.Connection) -> dict[str, int]:
    counts: dict[str, int] = {}
    for table, _ in _CONTENT_HASH_PROJECTION:
        counts[table] = int(
            connection.execute(
                f"SELECT COUNT(*) FROM {_sql_identifier(table)}"
            ).fetchone()[0]
        )
    for kind in ("candidate", "control"):
        counts[f"window.{kind}"] = int(
            connection.execute(
                'SELECT COUNT(*) FROM "window" WHERE window_kind = ?', (kind,)
            ).fetchone()[0]
        )
    counts["source_record"] = int(
        connection.execute("SELECT COUNT(*) FROM source_record").fetchone()[0]
    )
    return counts


def write_bundle_manifest(
    output_dir: Path,
    bundle_name: str,
    guards: dict[str, Any],
    *,
    session_map: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Register the bundle so ``verify`` can find and check it unaided."""
    output_dir = Path(output_dir)
    bundle_path = output_dir / bundle_name
    connection = connect_bundle(bundle_path)
    try:
        counts = _bundle_counts(connection)
        digest = content_hash(connection)
    finally:
        connection.close()
    manifest = {
        "bundle_schema_version": BUNDLE_SCHEMA_VERSION,
        "checkpoint_format_version": guards["checkpoint_format_version"],
        "content_hash": digest,
        "content_hash_version": CONTENT_HASH_VERSION,
        "counts": counts,
        "databases": [
            {
                "bytes": bundle_path.stat().st_size,
                "path": bundle_name,
                "role": "core",
                "sha256": stream_sha256(bundle_path),
            }
        ],
        "guards": {field: guards[field] for field in RESUME_GUARD_FIELDS if field in guards},
        "implementation_hash": guards["implementation_hash"],
        "manifest_version": BUNDLE_MANIFEST_VERSION,
        "run_identity_hash": run_identity_hash(guards),
        "session_map": session_map or {},
        "source_license": SOURCE_LICENSE,
    }
    _atomic_write_json(output_dir / "bundle-manifest.json", manifest)
    return manifest


def show_window(
    bundle_dir: Path,
    window_id: str,
    *,
    max_turns: int | None = None,
    max_chars: int | None = None,
) -> dict[str, Any]:
    """Restore one window from the bundle alone, per plan §八.5.

    Truncation here is a terminal preview only: the database keeps the
    canonical window whole, and the reported boundary is always the real one.
    """
    bundle_dir = Path(bundle_dir)
    try:
        manifest = json.loads(
            (bundle_dir / "bundle-manifest.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as error:
        raise ProfileError("cannot read bundle-manifest.json") from error
    core = next(
        (item for item in manifest.get("databases", []) if item.get("role") == "core"),
        None,
    )
    if core is None:
        raise ProfileError("bundle manifest registers no core database")

    connection = connect_bundle(bundle_dir / core["path"])
    try:
        window = connection.execute(
            'SELECT window_kind, session_id, start_turn, end_turn, anchor_turn,'
            ' boundary_status, event_count, char_count FROM "window" WHERE window_id = ?',
            (window_id,),
        ).fetchone()
        if window is None:
            raise ProfileError(f"no such window: {window_id}")
        rows = connection.execute(
            "SELECT window_event.ordinal, event.turn_number, event.turn_type,"
            " event.role, event.content, event.content_source, event.source_locator"
            " FROM window_event JOIN event USING (event_id)"
            " WHERE window_event.window_id = ? ORDER BY window_event.ordinal",
            (window_id,),
        ).fetchall()
    finally:
        connection.close()

    turns: list[dict[str, Any]] = []
    truncated = False
    spent = 0
    for ordinal, turn_number, turn_type, role, content, source, locator in rows:
        if max_turns is not None and len(turns) >= max_turns:
            truncated = True
            break
        text = content or ""
        if max_chars is not None:
            remaining = max_chars - spent
            if remaining <= 0:
                truncated = True
                break
            if len(text) > remaining:
                text = text[:remaining]
                truncated = True
        spent += len(text)
        turns.append(
            {
                "content": text,
                "content_source": source,
                "ordinal": ordinal,
                "role": role,
                "source_locator": locator,
                "turn_number": turn_number,
                "turn_type": turn_type,
            }
        )
    return {
        "anchor_turn": window[4],
        "boundary_status": window[5],
        "char_count": window[7],
        "command": "show",
        "end_turn": window[3],
        "event_count": window[6],
        "preview_truncated": truncated,
        "session_id": window[1],
        "start_turn": window[2],
        "turns": turns,
        "window_id": window_id,
        "window_kind": window[0],
    }


def verify_bundle(bundle_dir: Path) -> dict[str, Any]:
    """Check a delivered bundle against its own manifest, per plan §阶段5.

    Everything is discovered from ``bundle-manifest.json``: the caller never
    has to know which file to open or attach.
    """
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
            violations = connection.execute("PRAGMA foreign_key_check").fetchall()
            if violations:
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
        "implementation_hash": manifest.get("implementation_hash"),
        "problems": sorted(problems),
        "run_identity_hash": manifest.get("run_identity_hash"),
        "status": "ok" if not problems else "failed",
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name in ("profile", "recall", "run"):
        stage_parser = subcommands.add_parser(name)
        stage_parser.add_argument("--dataset-dir", required=True, type=Path)
        stage_parser.add_argument("--out", required=True, type=Path)
        if name != "profile":
            stage_parser.add_argument("--resume", action="store_true")
    pilot_parser = subcommands.add_parser("pilot")
    pilot_parser.add_argument("--dataset-dir", required=True, type=Path)
    pilot_parser.add_argument("--out", required=True, type=Path)
    pilot_parser.add_argument("--sessions", default=200, type=int)
    verify_parser = subcommands.add_parser("verify")
    verify_parser.add_argument("--bundle-dir", required=True, type=Path)
    show_parser = subcommands.add_parser("show")
    show_parser.add_argument("--bundle-dir", required=True, type=Path)
    show_parser.add_argument("--window-id", required=True)
    show_parser.add_argument("--max-turns", default=None, type=int)
    show_parser.add_argument("--max-chars", default=None, type=int)
    return parser


def _run_profile(arguments: argparse.Namespace) -> dict[str, Any]:
    profile = profile_dataset(arguments.dataset_dir, arguments.out)
    return {
        "command": "profile",
        "counts": {
            "parquet_files": len(profile["parquet_tables"]),
            "transcripts": profile["transcripts"]["transcript_count"],
        },
        "dataset_hash": profile["dataset_hash"],
        "profile_path": "profile.json",
        "schema_hash": profile["schema_hash"],
        "stage_manifest_path": stage_manifest_path(arguments.out, "profile").name,
        "status": "complete",
    }


def _run_recall(arguments: argparse.Namespace) -> dict[str, Any]:
    return {
        "command": "recall",
        **recall_dataset(arguments.dataset_dir, arguments.out, resume=arguments.resume),
    }


def run_pipeline(
    dataset_dir: Path, output_dir: Path, *, resume: bool = False
) -> dict[str, Any]:
    """Run profile, recall and verify as one entry point, per plan §三.

    ``--out`` is the final bundle directory: no identity subdirectory is
    created under it. A directory that already holds a bundle for a different
    run identity is refused rather than overwritten.

    ``resume`` hands the flag to recall so a killed scan picks up where it
    stopped. Profiling still runs: it is what recomputes ``dataset_hash``, and
    skipping it to save a few minutes would let a corpus that changed under a
    half-finished bundle go unnoticed by the very guard meant to catch it.
    """
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    profile = profile_dataset(dataset_dir, output_dir)

    existing = output_dir / "bundle-manifest.json"
    if existing.is_file():
        try:
            previous = json.loads(existing.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ProfileError("cannot read bundle-manifest.json") from error
        if previous.get("guards", {}).get("dataset_hash") != profile["dataset_hash"]:
            raise ProfileError(
                "output directory holds a bundle for a different run identity"
            )

    recall = recall_dataset(dataset_dir, output_dir, resume=resume)
    verification = verify_bundle(output_dir)
    if verification["status"] != "ok":
        raise ProfileError(f"verify failed: {'; '.join(verification['problems'])}")

    connection = connect_bundle(output_dir / recall["bundle_path"])
    try:
        audit = dict(
            connection.execute(
                "SELECT stat_key, stat_value FROM source_stat WHERE stat_scope = 'recall'"
            )
        )
        connection.execute(
            "UPDATE run_manifest SET status = 'complete', finished_at = ?,"
            " matching_hash = ?, run_identity_hash = ?",
            (
                datetime.datetime.now(datetime.UTC).isoformat(),
                verification["guards"].get("matching_hash"),
                verification["run_identity_hash"],
            ),
        )
    finally:
        connection.close()

    # run_manifest is outside content-hash-v1, so completing it cannot move the
    # content hash; the manifest is rewritten only for the file digest.
    manifest = write_bundle_manifest(
        output_dir,
        recall["bundle_path"],
        {**verification["guards"], "implementation_hash": implementation_hash()},
    )
    summary = {
        "bundle_manifest_path": "bundle-manifest.json",
        "bundle_path": recall["bundle_path"],
        "command": "run",
        "content_hash": manifest["content_hash"],
        "counts": recall["counts"],
        "dataset_hash": profile["dataset_hash"],
        "out_of_schema_signals": recall["out_of_schema_signals"],
        "pipeline_provenance": json.loads(audit.get("pipeline_provenance", "{}")),
        "run_identity_hash": manifest["run_identity_hash"],
        "stages": ["profile", "recall", "verify"],
        "status": "complete",
    }
    _atomic_write_json(output_dir / "run-summary.json", summary)
    return summary


def _run_run(arguments: argparse.Namespace) -> dict[str, Any]:
    return run_pipeline(arguments.dataset_dir, arguments.out, resume=arguments.resume)


def _run_show(arguments: argparse.Namespace) -> dict[str, Any]:
    return show_window(
        arguments.bundle_dir,
        arguments.window_id,
        max_turns=arguments.max_turns,
        max_chars=arguments.max_chars,
    )


def _run_pilot(arguments: argparse.Namespace) -> dict[str, Any]:
    profile_path = Path(arguments.out) / "profile.json"
    try:
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ProfileError("cannot read profile.json") from error
    sessions = pilot_sessions(
        arguments.dataset_dir, profile["dataset_hash"], sample_size=arguments.sessions
    )
    summary = recall_dataset(
        arguments.dataset_dir,
        arguments.out,
        session_ids=sessions,
        bundle_name="pilot.sqlite",
    )
    bundle_bytes = (Path(arguments.out) / "pilot.sqlite").stat().st_size
    sampled = max(len(sessions), 1)
    return {
        "command": "pilot",
        **summary,
        "projected_full_bundle_bytes": round(
            bundle_bytes / sampled * len(session_retention_index(arguments.dataset_dir))
        ),
        "sample_size": len(sessions),
    }


def _run_verify(arguments: argparse.Namespace) -> dict[str, Any]:
    return verify_bundle(arguments.bundle_dir)


_COMMANDS = {
    "pilot": _run_pilot,
    "profile": _run_profile,
    "recall": _run_recall,
    "run": _run_run,
    "show": _run_show,
    "verify": _run_verify,
}


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    command = _COMMANDS.get(arguments.command)
    if command is None:
        print(f"swe-chat-miner: unknown command {arguments.command}", file=sys.stderr)
        return 2
    try:
        summary = command(arguments)
    except ProfileError as error:
        print(f"{arguments.command}: {error}", file=sys.stderr)
        return 1
    sys.stdout.buffer.write(_canonical_json(summary) + b"\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
