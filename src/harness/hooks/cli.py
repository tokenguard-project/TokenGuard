"""Hook evaluator CLI (FUT-HOOK-CLI).

Stdio-based CLI for evaluating hook events.  Reads a JSON hook event on
stdin and writes a JSON decision on stdout.  Never writes logs to stdout —
stderr is used for diagnostics.

Each invocation is a fresh process (this is how host hook systems such as
Claude Code's ``settings.json`` hooks invoke external commands), so this
CLI handles two distinct events against the session's persisted ledger
(see ``ledger_store.py``):

    - ``PreToolUse``: evaluate the prospective call against the session's
      forbidden set and the ledger built so far; return a decision.
      Read-only — never mutates the ledger.
    - ``PostToolUse``: record that the call completed, so a LATER
      ``PreToolUse`` call can detect a repeat. Always ``allow`` (a
      completed call cannot retroactively be un-run). The experimental
      ``--balance-rule1`` path also records ``PostToolUseFailure`` as a
      terminal observation.

Usage:
    echo '{"event":"PreToolUse","tool_name":"Read","target_path":"a.py",
           "session_id":"s1","level":"L3"}' | python -m harness.hooks.cli

Behavior:
    - Valid JSON in → decision JSON out (exit 0).
    - Invalid JSON → safe ``allow`` decision (exit 0, fail-open).
    - Empty input → safe ``allow`` decision (exit 0).
    - Unknown/empty session history → safe ``allow`` decision (exit 0): an
      empty forbidden set has nothing to match against.
    - An unhandled internal error fails open the same way — a safe ``allow``
      reaches stdout, unless a decision already did — and exits non-zero, so
      the host still reports a non-blocking hook error and the run still
      records an instrumentation failure. Nothing identifying (no
      traceback, no exception repr, no source line) ever reaches stderr,
      which the host copies into the session; the full traceback goes to
      ``hook-crash.log`` beside the audit log instead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import traceback
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from multiprocessing.connection import Client
from pathlib import Path
from typing import TextIO

_LEGACY_IMPORTS_LOADED = False
_LEGACY_EXPORT_NAMES = frozenset(
    {
        "SQLAlchemyError",
        "ClaudePlanRequest",
        "register_claude_route",
        "AdapterVariant",
        "InterventionCapability",
        "build_plan_forbidden_set",
        "AgentAdapterRegistry",
        "build_repeat_read_candidate",
        "build_plan_repeat_candidate",
        "build_repeat_command_candidate",
        "classify_command_side_effect",
        "evaluate_safety_rules",
        "command_outcome_masked",
        "compute_effective_action_identities",
        "recover_masked_exit_code",
        "BalanceCandidate",
        "PriorObservation",
        "RuntimePolicy",
        "extract_tool_action",
        "BehaviorNodeRecord",
        "RedundancyFindingRecord",
        "load_confirmed_targets",
        "load_ledger",
        "save_ledger",
        "ForbiddenSet",
        "HookInput",
        "_is_read_tool",
        "evaluate_next_tool_call",
        "render_balance_batch2_deny_reason",
        "_ROUTED_TOOL_MATCHER",
        "_ORIGINAL_TOOL_MATCHER",
        "build_session_redundancy_profile",
    }
)


def _ensure_legacy_imports() -> None:
    """Load heavy DB/engine/profile modules only on legacy or modern routes (P1-06)."""
    global _LEGACY_IMPORTS_LOADED
    if _LEGACY_IMPORTS_LOADED:
        return
    from sqlalchemy.exc import SQLAlchemyError  # noqa: PLC0415
    from src.engine.agent_adapters.claude import (  # noqa: PLC0415
        ClaudePlanRequest,
        register_claude_route,
    )
    from src.engine.agent_adapters.contracts import (  # noqa: PLC0415
        AdapterVariant,
        InterventionCapability,
    )
    from src.engine.agent_adapters.registry import (  # noqa: PLC0415
        AgentAdapterRegistry,
    )
    from src.engine.balance.live_repeat_command import (  # noqa: PLC0415
        build_plan_repeat_candidate,
        build_repeat_command_candidate,
        classify_command_side_effect,
    )
    from src.engine.balance.live_repeat_read import (  # noqa: PLC0415
        build_repeat_read_candidate,
    )
    from src.engine.balance.registry import (  # noqa: PLC0415
        BalanceCandidate,
        PriorObservation,
    )
    from src.engine.balance.safety import evaluate_safety_rules  # noqa: PLC0415
    from src.engine.diagnosis.policies import RuntimePolicy  # noqa: PLC0415
    from src.engine.modeling.tool_action_identity import (  # noqa: PLC0415
        command_outcome_masked,
        compute_effective_action_identities,
        extract_tool_action,
        recover_masked_exit_code,
    )
    from src.engine.platform.storage.models import (  # noqa: PLC0415
        BehaviorNodeRecord,
        RedundancyFindingRecord,
    )
    from src.harness.hooks.confirmed_targets import (  # noqa: PLC0415
        load_confirmed_targets,
    )
    from src.harness.hooks.ledger_store import (  # noqa: PLC0415
        load_ledger,
        save_ledger,
    )
    from src.harness.hooks.pattern_hook import (  # noqa: PLC0415
        ForbiddenSet,
        HookInput,
        _is_read_tool,
        evaluate_next_tool_call,
        render_balance_batch2_deny_reason,
    )
    from src.harness.hooks.plan_forbidden import (  # noqa: PLC0415
        build_plan_forbidden_set,
    )
    from src.harness.hooks.registration import (  # noqa: PLC0415
        _ROUTED_TOOL_MATCHER,
    )
    from src.harness.profile.session_profile import (  # noqa: PLC0415
        build_session_redundancy_profile,
    )

    globals().update(
        {
            "SQLAlchemyError": SQLAlchemyError,
            "ClaudePlanRequest": ClaudePlanRequest,
            "register_claude_route": register_claude_route,
            "AdapterVariant": AdapterVariant,
            "InterventionCapability": InterventionCapability,
            "build_plan_forbidden_set": build_plan_forbidden_set,
            "AgentAdapterRegistry": AgentAdapterRegistry,
            "build_repeat_read_candidate": build_repeat_read_candidate,
            "build_plan_repeat_candidate": build_plan_repeat_candidate,
            "build_repeat_command_candidate": build_repeat_command_candidate,
            "classify_command_side_effect": classify_command_side_effect,
            "evaluate_safety_rules": evaluate_safety_rules,
            "command_outcome_masked": command_outcome_masked,
            "compute_effective_action_identities": compute_effective_action_identities,
            "recover_masked_exit_code": recover_masked_exit_code,
            "BalanceCandidate": BalanceCandidate,
            "PriorObservation": PriorObservation,
            "RuntimePolicy": RuntimePolicy,
            "extract_tool_action": extract_tool_action,
            "BehaviorNodeRecord": BehaviorNodeRecord,
            "RedundancyFindingRecord": RedundancyFindingRecord,
            "load_confirmed_targets": load_confirmed_targets,
            "load_ledger": load_ledger,
            "save_ledger": save_ledger,
            "ForbiddenSet": ForbiddenSet,
            "HookInput": HookInput,
            "_is_read_tool": _is_read_tool,
            "evaluate_next_tool_call": evaluate_next_tool_call,
            "render_balance_batch2_deny_reason": render_balance_batch2_deny_reason,
            "_ROUTED_TOOL_MATCHER": _ROUTED_TOOL_MATCHER,
            "_ORIGINAL_TOOL_MATCHER": re.compile(_ROUTED_TOOL_MATCHER),
            "build_session_redundancy_profile": build_session_redundancy_profile,
        }
    )
    _LEGACY_IMPORTS_LOADED = True


def __getattr__(name: str):
    if name in _LEGACY_EXPORT_NAMES:
        _ensure_legacy_imports()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


_WIRE_MAX_FRAME = 8 * 1024 * 1024
_WIRE_SOCKET_NAME = "native_session.sock"
_WIRE_POSIX_SOCKET_PATH_LIMIT = 96


class _WireInstrumentationFailed(RuntimeError):
    code = "instrumentation_failed"

    def __init__(self, reason: str = "instrumentation_failed") -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class _WireReceipt:
    seq: int
    body: dict
    delivery_ids: tuple[str, ...] = ()
    valid: bool = True
    written_delivery_ids: tuple[str, ...] | None = None


def _wire_address_for(root: Path) -> str:
    root = root if isinstance(root, Path) else Path(root)
    resolved = root.resolve()
    if os.name == "nt":
        digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:24]
        return rf"\\.\pipe\rq4-native-{digest}"
    candidate = str(resolved / _WIRE_SOCKET_NAME)
    if len(candidate.encode("utf-8")) <= _WIRE_POSIX_SOCKET_PATH_LIMIT:
        root.mkdir(parents=True, exist_ok=True)
        return candidate
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:24]
    return f"/tmp/rq4-{digest}.sock"


def _wire_submit(
    root: Path,
    host: str,
    event: Mapping[str, object],
    *,
    timeout_ms: int,
):
    """Pure-stdlib C32 wire client; delegates to native_session when already loaded."""
    native_mod = sys.modules.get("src.harness.native_session")
    if native_mod is not None:
        return native_mod.submit(root, host, event, timeout_ms=timeout_ms)

    if not isinstance(host, str) or not host or not isinstance(event, Mapping):
        raise _WireInstrumentationFailed("invalid_payload")
    if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or timeout_ms <= 0:
        raise _WireInstrumentationFailed("instrumentation_failed")
    family = "AF_PIPE" if os.name == "nt" else "AF_UNIX"
    try:
        conn = Client(_wire_address_for(root), family=family)
    except Exception as exc:  # noqa: BLE001
        raise _WireInstrumentationFailed("instrumentation_failed") from exc
    try:
        body_bytes = json.dumps(
            {"host": host, "event": dict(event)},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
        if len(body_bytes) > _WIRE_MAX_FRAME:
            raise _WireInstrumentationFailed("frame_too_large")
        conn.send_bytes(struct.pack(">I", len(body_bytes)) + body_bytes)
        if not conn.poll(timeout_ms / 1000.0):
            raise _WireInstrumentationFailed("instrumentation_failed")
        frame = conn.recv_bytes()
        if len(frame) < 4:
            raise _WireInstrumentationFailed("short_frame")
        length = struct.unpack(">I", frame[:4])[0]
        if length != len(frame) - 4 or length > _WIRE_MAX_FRAME:
            raise _WireInstrumentationFailed("bad_frame")
        response = json.loads(frame[4:].decode("utf-8"))
        if not isinstance(response, Mapping):
            raise _WireInstrumentationFailed("invalid_response")
    except _WireInstrumentationFailed:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _WireInstrumentationFailed("instrumentation_failed") from exc
    finally:
        try:
            conn.close()
        except OSError:
            pass
    error = response.get("error")
    if isinstance(error, str) and error:
        raise _WireInstrumentationFailed(error)
    resp_body = response.get("body")
    if not isinstance(resp_body, Mapping):
        raise _WireInstrumentationFailed("invalid_response")
    delivery_ids = response.get("delivery_ids")
    written_delivery_ids: tuple[str, ...] | None = None
    if "written_delivery_ids" in response:
        written_ids = response.get("written_delivery_ids")
        if isinstance(written_ids, (list, tuple)) and all(
            isinstance(item, str) and item for item in written_ids
        ):
            written_delivery_ids = tuple(written_ids)
        else:
            written_delivery_ids = ()
    return _WireReceipt(
        seq=int(response.get("seq") or 0),
        body=dict(resp_body),
        delivery_ids=tuple(
            item for item in (delivery_ids or ()) if isinstance(item, str)
        ),
        valid=True,
        written_delivery_ids=written_delivery_ids,
    )

SessionLocal = None
"""The session factory, resolved on first use by :func:`_session_local`.

Importing ``src.engine.platform.storage.database`` runs the schema migrations
at import time, and the balance route never touches the database -- so the
module is imported only when a route actually opens a session.  Tests may
patch this attribute (or the database module's own ``SessionLocal``).
"""


def _session_local():
    factory = SessionLocal
    if factory is None:
        from src.engine.platform.storage.database import (  # noqa: PLC0415
            SessionLocal as factory,
        )
    return factory


def _authorized_categories(db, session_id: str, finding_ids: list[str]) -> set[str]:
    _ensure_legacy_imports()
    """The categories this deployment was authorized to constrain.

    ``--finding-id`` pins the exact finding rows that existed when the
    deployment was approved. Matching on those ids alone freezes the
    forbidden set at deployment time: a redundancy the session commits
    AFTER approval is never constrained in the session that committed it,
    because its finding did not exist when the argv was written and the
    argv cannot be rewritten mid-session (the host snapshots its hook
    config at startup). That is the single hard prerequisite named in
    ``docs/plans/current/8.1-干预统一设计-MCP载体-skill定位-三态联动.md`` §3.4.

    The authorization actually given is per category, not per row: the
    pinned ids are read for their categories, and the forbidden set is then
    re-derived live from this session's own findings. Nothing outside the
    approved categories, and nothing outside this session, can enter that
    way -- the "only constrain confirmed kinds of behavior" boundary is
    unchanged, only its freeze in time is removed.
    """
    rows = (
        db.query(RedundancyFindingRecord.category)
        .filter(
            RedundancyFindingRecord.session_id == session_id,
            RedundancyFindingRecord.id.in_(finding_ids),
        )
        .all()
    )
    return {row[0] for row in rows if row[0]}


def _external_command_from_event(
    data: dict,
    tool_name: str,
) -> tuple[str, object] | None:
    _ensure_legacy_imports()
    tool_input = data.get("tool_input")
    if not isinstance(tool_input, dict):
        return None

    command = tool_input.get("command")
    if not isinstance(command, str) or not command.strip():
        return None

    action = extract_tool_action(
        {"tool_name": tool_name, "full_command": command}
    )
    if getattr(action, "execution_mode", None) != "external":
        return None
    return command, action


def _command_identities(
    command: str,
    *,
    action: object,
    identity_level: str,
) -> list[str]:
    _ensure_legacy_imports()
    if identity_level == "strict":
        value = getattr(action, "action_identity", None)
        return [value] if isinstance(value, str) and value else []

    if identity_level == "core":
        value = getattr(action, "core_action_identity", None)
        return [value] if isinstance(value, str) and value else []

    if identity_level != "effective":
        return []

    values = compute_effective_action_identities("Bash", command)
    if values is None:
        return []
    if isinstance(values, str):
        values = (values,)
    return [
        value
        for value in values
        if isinstance(value, str) and value
    ]


def _mcp_text_blocks(response: object) -> list[str] | None:
    """The text items of an MCP tool result, or ``None`` for any other shape.

    The client records an MCP result as its content list; the server's own
    CallToolResult object carries that list under ``content``.
    """
    if isinstance(response, dict) and isinstance(response.get("content"), list):
        response = response["content"]
    if not isinstance(response, list):
        return None
    return [
        block["text"]
        for block in response
        if isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
    ]


def _tool_response_is_error(data: dict) -> bool:
    response = data.get("tool_response")
    return isinstance(response, dict) and response.get("isError") is True


def _has_tool_output(data: dict) -> bool | None:
    """Whether the call produced output; ``None`` when the event carries no
    ``tool_response`` at all -- missing evidence is never read as output."""
    if "tool_response" not in data:
        return None

    response = data["tool_response"]
    if isinstance(response, str):
        return bool(response)

    texts = _mcp_text_blocks(response)
    if texts is not None:
        return any(texts)

    if isinstance(response, dict):
        for key in ("stdout", "content", "output"):
            value = response.get(key)
            if isinstance(value, str):
                return bool(value)

    return True


def _tool_output_text(data: dict) -> str | None:
    """Return the tool's textual output, joining stdout/content/output.

    Mirrors the extraction in ``_success_marker_proven`` so masked-exit recovery
    reads the same bytes the success-marker scan does.  ``None`` when the event
    carries no ``tool_response`` field.
    """
    if "tool_response" not in data:
        return None

    response = data["tool_response"]
    if isinstance(response, str):
        return response

    if isinstance(response, dict):
        parts: list[str] = []
        for key in ("stdout", "content", "output"):
            value = response.get(key)
            if isinstance(value, str):
                parts.append(value)
        return "\n".join(parts) if parts else None

    return None


def main(
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
    *,
    profile_session_id: str | None = None,
    level: str | None = None,
    audit_log: str | None = None,
    finding_ids: list[str] | None = None,
    categories: list[str] | None = None,
    balance_rule1: bool = False,
    balance_batch2: bool = False,
    balance_batch2_mode: str = "shadow",
    balance_identity: str = "effective",
    balance_readonly_heads: frozenset[str] | None = None,
    balance_success_markers: tuple[str, ...] = (),
    adapter_variant: str | None = None,
    policy_revision: str | None = None,
    stderr: TextIO = sys.stderr,
    balance_followup: str = "off",
    followup_state_path: str | None = None,
    safety_gate: str = "off",
) -> int:
    """Read hook event from *stdin*, evaluate, write decision to *stdout*.

    The first routing decision is the explicit ``adapter_variant``: only
    ``"modern"`` reaches the plan-based Claude route, only ``"legacy"`` keeps
    the historical profile/JSON behavior below, and an unknown variant is a
    coded contract error.  A missing variant is also an error unless a
    balance flag names the route: ``balance_rule1``/``balance_batch2`` are
    legacy-route inputs by definition (the modern route rejects them), so
    they are an explicit legacy entry, never an inferred modern default.

    Returns:
        Exit code: 0 on success, 1 on unrecoverable error.

    This is the guarded entry point.  :func:`_run_main` does the evaluation;
    anything unexpected that escapes it is handled by
    :func:`_handle_internal_error` rather than by Python's traceback printer,
    because the host records this process's stderr into the session the
    subject can read.
    """
    # The online switch is checked before any historical route.  Only a
    # missing variant or the compatible explicit ``legacy`` may enter it;
    # modern, the old balance flags and the mutually exclusive mechanisms are
    # an explicit configuration conflict that answers a neutral empty object
    # instead of silently rerouting.
    if os.environ.get("RQ4_ONLINE_ENGINE") == "1":
        return _run_online_entry(
            stdin,
            stdout,
            stderr=stderr,
            audit_log=audit_log,
            adapter_variant=adapter_variant,
            balance_rule1=balance_rule1,
            balance_batch2=balance_batch2,
            balance_followup=balance_followup,
            safety_gate=safety_gate,
        )

    balance_route = balance_rule1 or balance_batch2
    if adapter_variant is None and not balance_route:
        return _write_hook_contract_error(
            "CLAUDE_ADAPTER_VARIANT_REQUIRED", stderr
        )
    if balance_followup != "off" and adapter_variant != "modern":
        return _write_hook_contract_error("CLAUDE_FOLLOWUP_MODERN_ONLY", stderr)
    if safety_gate != "off" and adapter_variant != "modern":
        return _write_hook_contract_error("CLAUDE_SAFETY_GATE_MODERN_ONLY", stderr)
    if adapter_variant == "modern":
        return _run_modern_claude_hook(
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            profile_session_id=profile_session_id,
            level=level,
            audit_log=audit_log,
            finding_ids=finding_ids,
            policy_revision=policy_revision,
            categories=categories,
            balance_rule1=balance_rule1,
            balance_batch2=balance_batch2,
            balance_batch2_mode=balance_batch2_mode,
            balance_identity=balance_identity,
            balance_readonly_heads=balance_readonly_heads,
            balance_success_markers=balance_success_markers,
            balance_followup=balance_followup,
            followup_state_path=followup_state_path,
            safety_gate=safety_gate,
        )
    if adapter_variant not in (None, "legacy"):
        return _write_hook_contract_error(
            "INVALID_CLAUDE_ADAPTER_VARIANT", stderr
        )

    # The legacy route, named explicitly or entered through a balance flag
    # (the balance flags are themselves an explicit legacy-route entry, so
    # the historical balance eval commands keep their exact argv).
    stream = _TrackedStdout(stdout)
    try:
        return _run_main(
            stdin,
            stream,
            profile_session_id=profile_session_id,
            level=level,
            audit_log=audit_log,
            finding_ids=finding_ids,
            categories=categories,
            balance_rule1=balance_rule1,
            balance_batch2=balance_batch2,
            balance_batch2_mode=balance_batch2_mode,
            balance_identity=balance_identity,
            balance_readonly_heads=balance_readonly_heads,
            balance_success_markers=balance_success_markers,
        )
    except Exception as exc:
        return _handle_internal_error(exc, audit_log=audit_log, stdout=stream)


def _run_main(
    stdin: TextIO,
    stdout: TextIO,
    *,
    profile_session_id: str | None = None,
    level: str | None = None,
    audit_log: str | None = None,
    finding_ids: list[str] | None = None,
    categories: list[str] | None = None,
    balance_rule1: bool = False,
    balance_batch2: bool = False,
    balance_batch2_mode: str = "shadow",
    balance_identity: str = "effective",
    balance_readonly_heads: frozenset[str] | None = None,
    balance_success_markers: tuple[str, ...] = (),
) -> int:
    """Evaluate one legacy-route hook event; the unguarded body of :func:`main`."""
    _ensure_legacy_imports()
    import re

    def _success_marker_proven(event_data: dict) -> bool:
        if not balance_success_markers:
            return False

        if "tool_response" not in event_data:
            return False

        response = event_data["tool_response"]
        if isinstance(response, str):
            output_text = response
        elif isinstance(response, dict):
            output_parts: list[str] = []
            for key in ("stdout", "content", "output"):
                value = response.get(key)
                if isinstance(value, str):
                    output_parts.append(value)
            output_text = "\n".join(output_parts)
        else:
            return False

        try:
            return any(
                re.search(marker, output_text) is not None
                for marker in balance_success_markers
            )
        except (re.error, TypeError):
            return False

    try:
        raw = stdin.read().strip()
    except Exception:
        _write_safe_allow(stdout, "Failed to read stdin.")
        return 0

    if not raw:
        _write_safe_allow(stdout, "Empty input.")
        return 0

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        _write_safe_allow(stdout, f"Invalid JSON: {exc}")
        return 0

    if not isinstance(data, dict):
        _write_safe_allow(stdout, "Input must be a JSON object.")
        return 0

    try:
        native_claude_event = "hook_event_name" in data
        event_name = data.get("hook_event_name") or data.get("event", "PreToolUse")
        runtime_session_id = str(data.get("session_id", ""))
        tool_name = str(data.get("tool_name", ""))
        inp = HookInput(
            event=event_name,
            tool_name=tool_name,
            target_path=_target_from_event(data, tool_name),
            session_id=runtime_session_id,
        )
        selected_level = level or data.get("level", "L3")
        policy = RuntimePolicy(level=selected_level)  # type: ignore[arg-type]
    except Exception as exc:
        _write_safe_allow(stdout, f"Failed to construct input: {exc}")
        return 0

    if inp.event == "PostToolUse" or (
        (balance_rule1 or balance_batch2) and inp.event == "PostToolUseFailure"
    ):
        try:
            ledger = load_ledger(inp.session_id)
            balance_audit = None
            if balance_rule1 or balance_batch2:
                target, strict_identity, relaxed_identity = _balance_identities_from_event(
                    data, inp
                )
                tool_use_id = data.get("tool_use_id")
                ledger.record_completed_call(inp.tool_name, target)

                command_info = (
                    _external_command_from_event(data, inp.tool_name)
                    if balance_batch2
                    else None
                )
                recovered_exit_code = None
                if command_info is not None:
                    command, action = command_info
                    identities = _command_identities(
                        command,
                        action=action,
                        identity_level=balance_identity,
                    )
                    mutating = classify_command_side_effect(
                        command,
                        read_only_heads=balance_readonly_heads or frozenset(),
                    )
                    ledger.record_command_completion(
                        identity=identities[0] if len(identities) == 1 else None,
                        mutating=mutating,
                    )

                    tool_use_id_value = (
                        tool_use_id
                        if isinstance(tool_use_id, str) and tool_use_id
                        else None
                    )
                    if identities and tool_use_id_value is not None:
                        outcome_masked = command_outcome_masked(command)
                        has_output = _has_tool_output(data)
                        success_proven = _success_marker_proven(data)
                        if outcome_masked and not success_proven:
                            # The command masked its exit status behind a
                            # ``; echo "…$?…"`` suffix, but that echo prints the
                            # core command's real exit code verbatim.  Read it
                            # back: exit 0 proves the earlier call succeeded, so
                            # the repeat is redundant rather than a retry after
                            # failure.  A mask that carries no ``$?`` recovers
                            # nothing and the outcome stays masked.
                            recovered_exit_code = recover_masked_exit_code(
                                command, _tool_output_text(data)
                            )
                            if recovered_exit_code == 0:
                                success_proven = True
                        for identity in identities:
                            ledger.record_balance_observation(
                                target_path=identity,
                                strict_identity=identity,
                                relaxed_identity=identity,
                                tool_use_id=tool_use_id_value,
                                terminal_event=(
                                    "PostToolUseFailure"
                                    if _tool_response_is_error(data)
                                    else inp.event
                                ),
                                outcome_masked=outcome_masked,
                                has_output=has_output,
                                success_proven=success_proven,
                                target_write_epoch=ledger.command_write_epoch(identity),
                            )
                    recorded = bool(identities and tool_use_id_value is not None)
                else:
                    recorded = bool(
                        isinstance(tool_use_id, str)
                        and tool_use_id
                        and target
                        and (strict_identity or relaxed_identity)
                    )
                    if recorded:
                        ledger.record_balance_observation(
                            target_path=target,
                            strict_identity=strict_identity,
                            relaxed_identity=relaxed_identity,
                            tool_use_id=tool_use_id,
                            terminal_event=inp.event,
                        )

                balance_audit = {
                    "enabled": True,
                    "terminal_event": inp.event,
                    "target": target,
                    "strict_identity": strict_identity,
                    "relaxed_identity": relaxed_identity,
                    "tool_use_id": tool_use_id if isinstance(tool_use_id, str) else None,
                    "observable": recorded,
                    "success_markers": len(balance_success_markers),
                    "recovered_exit_code": recovered_exit_code,
                }
            else:
                ledger.record_completed_call(inp.tool_name, inp.target_path)
            save_ledger(inp.session_id, ledger)
        except Exception as exc:
            _write_safe_allow(stdout, f"Ledger update error: {exc}")
            return 0
        result = {} if native_claude_event else _portable_allow("PostToolUse: recorded.")
        # stdout first: a failing append must not swallow this decision.
        status = _write_json(stdout, result)
        _append_audit(audit_log, data, inp, result, balance_rule1=balance_audit)
        return status

    if balance_rule1:
        try:
            ledger = load_ledger(inp.session_id)
            target, strict_identity, relaxed_identity = _balance_identities_from_event(
                data, inp
            )
            balance_input = HookInput(
                event=inp.event,
                tool_name=inp.tool_name,
                target_path=target,
                session_id=inp.session_id,
            )
            candidate = BalanceCandidate(
                target=target,
                strict_identity=strict_identity,
                relaxed_identity=relaxed_identity,
                target_write_epoch=ledger.target_write_epochs.get(target, 0),
                prior_observations=tuple(ledger.balance_observations),
            )
            out = evaluate_next_tool_call(
                balance_input,
                runtime_policy=policy,
                forbidden_set=ForbiddenSet(),
                ledger=ledger,
                balance_rule1=True,
                balance_candidate=candidate,
            )
        except Exception as exc:
            _write_safe_allow(stdout, f"Evaluation error: {exc}")
            return 0

        result = (
            _claude_result(out.decision, out.reason, out.annotations)
            if native_claude_event
            else {
                "decision": out.decision,
                "reason": out.reason,
                "reason_path": out.reason_path,
                "annotations": out.annotations,
            }
        )
        balance_rule1_audit = _balance_pre_audit(
            candidate,
            strict_identity,
            relaxed_identity,
            out.balance_rule_decision,
        )
        balance_rule1_audit["success_markers"] = len(balance_success_markers)
        # stdout first: a failing append must not swallow this decision.
        status = _write_json(stdout, result)
        _append_audit(
            audit_log,
            data,
            balance_input,
            result,
            reason_path=out.reason_path,
            balance_rule1=balance_rule1_audit,
        )
        return status

    if balance_batch2:
        try:
            ledger = load_ledger(inp.session_id)
            target, strict_identity, relaxed_identity = _balance_identities_from_event(
                data, inp
            )
            balance_input = HookInput(
                event=inp.event,
                tool_name=inp.tool_name,
                target_path=target,
                session_id=inp.session_id,
            )
            enforce = balance_batch2_mode == "enforce"
            safety_audit: dict = {
                "enabled": True,
                "mode": balance_batch2_mode,
                "shadow": not enforce,
                "target": target,
                "strict_identity": strict_identity,
                "relaxed_identity": relaxed_identity,
                "candidate": False,
                "stage": None,
                "r1_gate": None,
                "actual_decision": "allow",
                "success_markers": len(balance_success_markers),
            }
            contract_state = None
            command_candidate = False
            evaluated = None
            safety_decision = None
            command_info = _external_command_from_event(data, inp.tool_name)

            if _is_read_tool(inp.tool_name):
                candidate = BalanceCandidate(
                    target=target,
                    strict_identity=strict_identity,
                    relaxed_identity=relaxed_identity,
                    target_write_epoch=ledger.target_write_epochs.get(target, 0),
                    prior_observations=tuple(ledger.balance_observations),
                )
                contract_state = build_repeat_read_candidate(candidate)
            elif command_info is not None:
                command, action = command_info
                identities = _command_identities(
                    command,
                    action=action,
                    identity_level=balance_identity,
                )
                safety_audit["identity_level"] = balance_identity

                if len(identities) >= 2:
                    safety_audit["skipped"] = "multi_invocation"
                elif len(identities) == 1:
                    identity = identities[0]
                    balance_input = HookInput(
                        event=inp.event,
                        tool_name=inp.tool_name,
                        target_path=identity,
                        session_id=inp.session_id,
                    )
                    safety_audit.update(
                        {
                            "target": identity,
                            "strict_identity": identity,
                            "relaxed_identity": identity,
                        }
                    )
                    candidate = BalanceCandidate(
                        target=identity,
                        strict_identity=identity,
                        relaxed_identity=identity,
                        target_write_epoch=ledger.command_write_epoch(identity),
                        prior_observations=tuple(ledger.balance_observations),
                    )
                    contract_state = build_repeat_command_candidate(
                        candidate,
                        target_has_irreversible_write=classify_command_side_effect(
                            command,
                            read_only_heads=balance_readonly_heads or frozenset(),
                        ),
                        s3_policy="strict",
                    )
                    command_candidate = True

            if contract_state is not None:
                contract, state = contract_state
                evaluated = evaluate_next_tool_call(
                    balance_input,
                    runtime_policy=policy,
                    forbidden_set=ForbiddenSet(),
                    ledger=ledger,
                    balance_batch2=True,
                    balance_candidate_contract=contract,
                    balance_safety_state=state,
                )
                safety_decision = evaluated.balance_safety_decision
                safety_audit.update(
                    {
                        "candidate": True,
                        "stage": state.stage,
                        "r1_gate": (
                            safety_decision.r1_gate
                            if safety_decision is not None
                            else None
                        ),
                        "would_decision": evaluated.decision,
                        "rule_id": (
                            safety_decision.rule_id
                            if safety_decision is not None
                            else None
                        ),
                        "allowed": (
                            safety_decision.allowed
                            if safety_decision is not None
                            else None
                        ),
                        "replacement_ref": contract.replacement_ref,
                        "treatment_set": sorted(contract.treatment_set),
                    }
                )
                if command_candidate:
                    safety_audit.update(
                        {
                            "redundancy_type": contract.redundancy_type,
                            "identity_level": balance_identity,
                            "target_has_irreversible_write": (
                                state.target_has_irreversible_write
                            ),
                            "failed_attributes": (
                                sorted(safety_decision.failed_attributes)
                                if safety_decision is not None
                                else []
                            ),
                        }
                    )
            emit_deny = (
                enforce
                and safety_decision is not None
                and safety_decision.allowed
                and safety_decision.rule_id == "R1"
                and evaluated is not None
                and evaluated.decision == "deny"
            )
            if emit_deny:
                safety_audit["actual_decision"] = "deny"
                decision = evaluated.decision
                reason = (
                    render_balance_batch2_deny_reason(
                        command, contract.replacement_ref
                    )
                    if command_candidate
                    else evaluated.reason
                )
                annotations = list(evaluated.annotations)
            else:
                decision = "allow"
                annotations = []
                reason = (
                    "Balance batch 2 shadow (observe-only): no strong action emitted."
                    if not enforce
                    else "Balance batch 2 enforce: no safe R1 strong action for this call."
                )
        except Exception as exc:
            _write_safe_allow(stdout, f"Evaluation error: {exc}")
            return 0

        result = (
            _claude_result(decision, reason, annotations)
            if native_claude_event
            else {
                "decision": decision,
                "reason": reason,
                "reason_path": "balance_batch2",
                "annotations": annotations,
            }
        )
        # stdout first: a failing append must not swallow this decision, least
        # of all an enforce deny the guard would otherwise have to replace with
        # a fail-open allow.
        status = _write_json(stdout, result)
        _append_audit(
            audit_log,
            data,
            balance_input,
            result,
            reason_path="balance_batch2",
            balance_batch2=safety_audit,
        )
        return status

    db = None
    try:
        db = _session_local()()
        session_scope = profile_session_id or inp.session_id
        profile = build_session_redundancy_profile(
            db,
            session_scope,
            word_warnings=False,
        )
        authorized = set(categories or ())
        if finding_ids:
            authorized |= _authorized_categories(db, session_scope, finding_ids)
        if authorized:
            profile.forbidden_targets = [
                entry
                for entry in profile.forbidden_targets
                if entry.category in authorized
            ]
        forbidden_set = profile.to_forbidden_set()
        forbidden_set.confirmed = load_confirmed_targets(db, session_scope)
        ledger = load_ledger(inp.session_id)

        out = evaluate_next_tool_call(
            inp,
            runtime_policy=policy,
            forbidden_set=forbidden_set,
            ledger=ledger,
        )
    except Exception as exc:
        _write_safe_allow(stdout, f"Evaluation error: {exc}")
        return 0
    finally:
        if db is not None:
            db.close()

    result = (
        _claude_result(out.decision, out.reason, out.annotations)
        if native_claude_event
        else {
            "decision": out.decision,
            "reason": out.reason,
            "reason_path": out.reason_path,
            "annotations": out.annotations,
        }
    )
    # stdout first: a failing append must not swallow this decision.
    status = _write_json(stdout, result)
    _append_audit(audit_log, data, inp, result, reason_path=out.reason_path)
    if status == 0 and native_claude_event and out.decision == "annotate":
        hook_output = result.get("hookSpecificOutput", {})
        additional_context = hook_output.get("additionalContext", "")
        if isinstance(additional_context, str) and additional_context:
            _append_prompt_injection_record(
                inp=inp,
                level=selected_level,
                reason=out.reason,
                reason_path=out.reason_path,
                additional_context=additional_context,
                audit_log=audit_log,
            )
    return status


def _run_modern_claude_hook(
    *,
    stdin: TextIO,
    stdout: TextIO,
    stderr: TextIO,
    profile_session_id: str | None,
    level: str | None,
    audit_log: str | None,
    finding_ids: list[str] | None,
    policy_revision: str | None,
    categories: list[str] | None,
    balance_rule1: bool,
    balance_batch2: bool,
    balance_batch2_mode: str,
    balance_identity: str,
    balance_readonly_heads: frozenset[str] | None,
    balance_success_markers: tuple[str, ...],
    balance_followup: str = "off",
    followup_state_path: str | None = None,
    safety_gate: str = "off",
) -> int:
    _ensure_legacy_imports()
    """The modern Claude a1 route: exact plans + structured confirmations.

    Preflight runs cheapest-first and every failure is a coded contract
    error on stderr (exit 1, stdout untouched) — never a safe allow.  Only
    the outermost ring below catches ``(OSError, SQLAlchemyError)`` from the
    database session or the ledger file and degrades to the allow payload
    with a root ``adapter_health``; contract/mapping errors are never health.

    With ``balance_followup`` on, this one runner also does the passive
    followup bookkeeping for every event (the host then routes all tools and
    the SessionStart/UserPromptSubmit boundaries here): the evaluator still
    runs only for the originally matched tools and only with findings, its
    decision is never changed, and a plain allow on a verified non-MCP retry
    may carry the original deny text in ``additionalContext`` (guide only).
    """
    if balance_followup not in _FOLLOWUP_MODES:
        return _write_hook_contract_error("CLAUDE_FOLLOWUP_MODE_INVALID", stderr)
    if safety_gate not in _SAFETY_GATE_MODES:
        return _write_hook_contract_error("CLAUDE_SAFETY_GATE_MODE_INVALID", stderr)
    gate_on = safety_gate != "off"
    followup_on = balance_followup != "off"
    if followup_on and not (
        isinstance(followup_state_path, str)
        and followup_state_path.strip()
        and Path(followup_state_path).is_absolute()
    ):
        return _write_hook_contract_error("CLAUDE_FOLLOWUP_STATE_REQUIRED", stderr)
    # 1. Category/balance switches are legacy-route inputs; modern never
    #    re-authorizes findings by category or balance state.
    if (
        categories
        or balance_rule1
        or balance_batch2
        or balance_readonly_heads
        or balance_success_markers
    ):
        return _write_hook_contract_error("CLAUDE_MODERN_FIELD_FORBIDDEN", stderr)

    # 2. Every modern identity fact must be explicit.
    if (
        not isinstance(profile_session_id, str)
        or not profile_session_id.strip()
    ):
        return _write_hook_contract_error("CLAUDE_HOOK_SESSION_REQUIRED", stderr)
    if not isinstance(policy_revision, str) or not policy_revision.strip():
        return _write_hook_contract_error(
            "CLAUDE_POLICY_REVISION_REQUIRED", stderr
        )
    modern_finding_ids = [
        value
        for value in (finding_ids or [])
        if isinstance(value, str) and value.strip()
    ]
    if not modern_finding_ids and not followup_on:
        return _write_hook_contract_error(
            "CLAUDE_MODERN_FINDINGS_REQUIRED", stderr
        )

    # 3. The stdin payload must be a native Claude hook JSON object.
    try:
        raw = stdin.read()
    except OSError as exc:
        return _write_hook_contract_error(
            "CLAUDE_HOOK_EVENT_INVALID", stderr, detail=str(exc)
        )
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return _write_hook_contract_error(
            "CLAUDE_HOOK_EVENT_INVALID", stderr, detail=str(exc)
        )
    if not isinstance(data, dict):
        return _write_hook_contract_error(
            "CLAUDE_HOOK_EVENT_INVALID", stderr, detail="stdin JSON is not an object"
        )
    event_name = data.get("hook_event_name")
    tool_name = data.get("tool_name")
    runtime_session_id = data.get("session_id")
    if not isinstance(event_name, str) or not event_name.strip():
        return _write_hook_contract_error(
            "CLAUDE_HOOK_EVENT_INVALID", stderr, detail="missing hook_event_name"
        )
    followup = None
    if followup_on:
        from src.harness.balance_followup import FollowupCoordinator  # noqa: PLC0415

        followup = FollowupCoordinator(
            followup_state_path,
            product_session_id=profile_session_id,
            policy_revision=policy_revision,
            mode=balance_followup,
        )
        if event_name in _FOLLOWUP_LIFECYCLE_EVENTS:
            # Boundaries only: nothing is emitted, nothing is evaluated.
            if event_name == "SessionStart":
                followup.session_start(runtime_session_id, data.get("source"))
            else:
                followup.user_prompt(runtime_session_id)
            return _write_json(stdout, {})
    if not isinstance(tool_name, str) or not tool_name.strip():
        if gate_on:
            _append_contract_error_audit(audit_log, data, "CLAUDE_HOOK_EVENT_INVALID")
        return _write_hook_contract_error(
            "CLAUDE_HOOK_EVENT_INVALID", stderr, detail="missing tool_name"
        )
    if not isinstance(runtime_session_id, str) or not runtime_session_id.strip():
        if gate_on:
            _append_contract_error_audit(audit_log, data, "CLAUDE_HOOK_EVENT_INVALID")
        return _write_hook_contract_error(
            "CLAUDE_HOOK_EVENT_INVALID", stderr, detail="missing session_id"
        )

    ticket = None
    command = _followup_command(data, tool_name)
    cwd = data.get("cwd")
    if followup is not None:
        tool_use_id = data.get("tool_use_id")
        if event_name == "PreToolUse":
            ticket = followup.observe_pre(
                runtime_session_id, tool_use_id, tool_name, command, cwd
            )
        elif event_name in ("PostToolUse", "PostToolUseFailure"):
            followup.observe_post(
                runtime_session_id,
                tool_use_id,
                tool_name,
                failed=event_name == "PostToolUseFailure",
                interrupted=data.get("is_interrupt") is True,
            )
        if not modern_finding_ids or not _ORIGINAL_TOOL_MATCHER.fullmatch(tool_name):
            # Passive only: the original route never ran for this event.
            return _write_followup_result(stdout, followup, ticket, {}, command, cwd)

    # 4-6. Exact plans from the shared adapter, structured confirmations from
    #      the Store, and a strict ForbiddenSet built only from those two.
    registry = AgentAdapterRegistry()
    adapter = register_claude_route(registry, AdapterVariant.MODERN)
    gate_audit = None
    db = None
    try:
        db = _session_local()()
        plans = adapter.plan_selected(
            db,
            ClaudePlanRequest(
                session_id=profile_session_id,
                finding_ids=tuple(modern_finding_ids),
                policy_revision=policy_revision,
                capability=InterventionCapability.PRE_TOOL_DENY,
            ),
        )
        confirmed = adapter.confirmed_target_map(db, profile_session_id)
        forbidden_set = _build_modern_forbidden_set(plans, confirmed)
        inp = HookInput(
            event=event_name,
            tool_name=tool_name,
            target_path=_target_from_event(data, tool_name),
            session_id=runtime_session_id,
        )
        selected_level = level or data.get("level", "L3")
        policy = RuntimePolicy(level=selected_level)  # type: ignore[arg-type]
        ledger = load_ledger(inp.session_id)
        if inp.event == "PostToolUse" or (
            gate_on and inp.event == "PostToolUseFailure"
        ):
            if inp.event == "PostToolUse":
                ledger.record_completed_call(inp.tool_name, inp.target_path)
            if gate_on:
                _record_modern_prior(ledger, data, inp)
            save_ledger(inp.session_id, ledger)
            result = {}
            reason_path = "none"
            matched_kind = None
        else:
            out = evaluate_next_tool_call(
                inp,
                runtime_policy=policy,
                forbidden_set=forbidden_set,
                ledger=ledger,
            )
            downgrade = False
            if gate_on and out.decision == "deny":
                gate_audit, downgrade = _modern_safety_gate(
                    db, safety_gate, plans, forbidden_set, out, inp, ledger
                )
            result = (
                {}
                if downgrade
                else _claude_result(out.decision, out.reason, out.annotations)
            )
            reason_path = out.reason_path
            matched_kind = out.kind
    except (OSError, SQLAlchemyError):
        # Temporary backend trouble only: degrade explicitly, never deny on
        # it and never turn a contract error into this health allow.
        adapter.mark_backend_degraded("CLAUDE_HOOK_BACKEND_UNAVAILABLE")
        return _write_modern_adapter_health_allow(stdout, adapter)
    except ValueError as exc:
        # ClaudeAdapterError / InterventionPlanningError /
        # InterventionTargetStoreError / PatternHookContractError are all
        # coded ValueErrors: real contract failures, reported as such.
        code = getattr(exc, "code", "CLAUDE_HOOK_CONTRACT_ERROR")
        if gate_on:
            _append_contract_error_audit(audit_log, data, code)
        return _write_hook_contract_error(code, stderr, detail=str(exc))
    finally:
        if db is not None:
            db.close()

    _append_audit(
        audit_log,
        data,
        inp,
        result,
        reason_path=reason_path,
        kind=matched_kind,
        safety_gate=gate_audit,
    )
    if followup is None:
        return _write_json(stdout, result)
    return _write_followup_result(stdout, followup, ticket, result, command, cwd)


_FOLLOWUP_MODES = ("off", "observe", "guide")
_SAFETY_GATE_MODES = ("off", "observe", "apply")
_FOLLOWUP_LIFECYCLE_EVENTS = ("SessionStart", "UserPromptSubmit")


def _modern_safety_gate(
    db,
    mode: str,
    plans,
    forbidden_set: ForbiddenSet,
    out,
    inp: HookInput,
    ledger,
) -> tuple[dict, bool]:
    """The R1 gate on one modern deny: ``(audit, downgrade_to_allow)``.

    Only a ``repeat_rerun`` deny is gated (K5).  The prior comes from the
    hook ledger first, then from the finding's own graph node (K6); with
    neither, the replacement is unknown and R1 is not authorized.  Balance
    never re-judges redundancy here: the plan's finding is the detection.
    """
    mechanic = (
        forbidden_set.fires_on_by_kind.get(out.kind)
        if out.kind is not None
        else forbidden_set.fires_on.get(out.reason_path)
    )
    if mechanic != "repeat_rerun":
        return {"mode": mode, "mechanism": mechanic, "skipped": "not_applicable"}, False
    identity = inp.target_path
    finding_id = next(
        (
            plan.targets[0].finding_id
            for plan in plans
            if plan.targets[0].action.action_id == identity
        ),
        None,
    )
    prior = next(
        (
            observation
            for observation in reversed(ledger.balance_observations)
            if observation.strict_identity == identity
        ),
        None,
    )
    source = "hook_ledger" if prior is not None else None
    if prior is None:
        prior = _finding_graph_prior(db, finding_id, identity)
        source = "finding_graph" if prior is not None else None
    contract, state = build_plan_repeat_candidate(
        identity,
        finding_id=finding_id or "",
        redundancy_type=out.kind or out.reason_path,
        prior=prior,
        prior_source=source,
        target_has_irreversible_write=None,
    )
    decision = evaluate_safety_rules(contract, state)
    allowed = decision.allowed and decision.rule_id == "R1"
    if mode == "observe":
        action = "recorded_only"
    else:
        action = "deny_kept" if allowed else "deny_downgraded"
    audit = {
        "mode": mode,
        "mechanism": mechanic,
        "finding_id": finding_id,
        "prior_source": source,
        "replacement_ref": contract.replacement_ref,
        "rule_id": decision.rule_id,
        # No prior at all leaves the R1 shape unmatched; the replacement is
        # then simply unknown.
        "r1_gate": decision.r1_gate or "unknown",
        "allowed": allowed,
        "action": action,
    }
    return audit, action == "deny_downgraded"


def _finding_graph_prior(db, finding_id: str | None, identity: str):
    """A prior from the finding's node: completed, with a result excerpt."""
    if not finding_id:
        return None
    finding = db.get(RedundancyFindingRecord, finding_id)
    if finding is None or not finding.node_id:
        return None
    node = (
        db.query(BehaviorNodeRecord)
        .filter(
            BehaviorNodeRecord.session_id == finding.session_id,
            BehaviorNodeRecord.node_id == finding.node_id,
        )
        .first()
    )
    if node is None or node.status != "completed":
        return None
    keys = node.entity_keys if isinstance(node.entity_keys, dict) else {}
    excerpt = keys.get("result_excerpt")
    if not isinstance(excerpt, str) or not excerpt:
        return None
    reference = keys.get("tool_use_id")
    return PriorObservation(
        target=identity,
        strict_identity=identity,
        relaxed_identity=identity,
        target_write_epoch=0,
        tool_use_id=reference if isinstance(reference, str) and reference else node.node_id,
        observable=True,
        terminal_event="PostToolUse",
        has_output=True,
    )


def _append_contract_error_audit(audit_log: str | None, data: dict, code: str) -> None:
    """One audit line for a coded contract error (stderr alone is invisible
    to the evaluation harness).  Nothing reached stdout, so ``result`` is null."""
    tool_name = data.get("tool_name")
    session_id = data.get("session_id")
    _append_audit(
        audit_log,
        data,
        HookInput(
            event=str(data.get("hook_event_name") or ""),
            tool_name=tool_name if isinstance(tool_name, str) else "",
            target_path="",
            session_id=session_id if isinstance(session_id, str) else "",
        ),
        None,
        contract_error=code,
    )


def _record_modern_prior(ledger, data: dict, inp: HookInput) -> None:
    """Record this terminal event as a prior for the R1 gate (gate on only).

    The fields are the legacy balance route's; the identity is the modern
    route's own strict target, the one the plans are matched on.
    """
    identity = inp.target_path
    tool_use_id = data.get("tool_use_id")
    if not identity or not isinstance(tool_use_id, str) or not tool_use_id:
        return
    outcome_masked = False
    success_proven = False
    epoch = None
    command_info = _external_command_from_event(data, inp.tool_name)
    if command_info is not None:
        command, _action = command_info
        ledger.record_command_completion(
            identity=identity, mutating=classify_command_side_effect(command)
        )
        outcome_masked = command_outcome_masked(command)
        if outcome_masked:
            success_proven = (
                recover_masked_exit_code(command, _tool_output_text(data)) == 0
            )
        epoch = ledger.command_write_epoch(identity)
    failed = inp.event == "PostToolUseFailure" or _tool_response_is_error(data)
    ledger.record_balance_observation(
        target_path=identity,
        strict_identity=identity,
        relaxed_identity=identity,
        tool_use_id=tool_use_id,
        terminal_event="PostToolUseFailure" if failed else inp.event,
        outcome_masked=outcome_masked,
        has_output=_has_tool_output(data),
        success_proven=success_proven,
        target_write_epoch=epoch,
    )
# The tools the a1 hook was registered for before followup widened the
# matcher to every tool; initialized lazily by ``_ensure_legacy_imports``.
_ORIGINAL_TOOL_MATCHER = None


def _followup_command(data: dict, tool_name: object) -> str | None:
    tool_input = data.get("tool_input")
    if not isinstance(tool_input, dict):
        return None
    command = tool_input.get("command")
    return command if isinstance(command, str) else None


def _write_followup_result(
    stdout: TextIO,
    followup,
    ticket,
    result: dict,
    command: str | None,
    cwd: object,
) -> int:
    """Write the one decision JSON, then settle the followup bookkeeping.

    Only a plain allow (``{}``) may carry the original text, as
    ``additionalContext``; a deny/ask/annotate already carries its own
    explanation and is written unchanged.  A written deny arms the window.
    """
    claim = None
    if ticket is not None and not result:
        claim = followup.claim_fallback(ticket)
        if claim is not None and claim.text:
            result = {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "additionalContext": claim.text,
                }
            }
    status = _write_json(stdout, result)
    if claim is not None and claim.text:
        followup.record_emission(claim.claim_id, status == 0)
    hook_output = result.get("hookSpecificOutput")
    if (
        ticket is not None
        and isinstance(hook_output, dict)
        and hook_output.get("permissionDecision") == "deny"
    ):
        reason = hook_output.get("permissionDecisionReason")
        if isinstance(reason, str) and reason:
            followup.finish_denied_pre(
                ticket,
                command=command,
                cwd=cwd,
                deny_text=reason,
                written=status == 0,
            )
    return status


def _build_modern_forbidden_set(plans, confirmed) -> ForbiddenSet:
    """Build the strict modern ForbiddenSet from exact plans and the
    structured confirmation map — never from categories, profiles or the
    legacy Intervention.result JSON.  The builder is shared with the
    OpenClaw runtime; only the unmapped-category code is Claude's own."""
    return build_plan_forbidden_set(
        plans, confirmed, category_unmapped_code="CLAUDE_HOOK_CATEGORY_UNMAPPED"
    )


def _write_modern_adapter_health_allow(stdout: TextIO, adapter) -> int:
    """Write the Claude allow host payload with a root ``adapter_health``."""
    health = adapter.health()
    payload = _portable_allow(
        "Claude hook backend is temporarily unavailable; the call is allowed."
    )
    payload["adapter_health"] = {
        "status": health.status.value,
        "reason_code": health.reason_code,
    }
    return _write_json(stdout, payload)


def _write_hook_contract_error(code: str, stderr: TextIO, detail: str = "") -> int:
    """Write one coded error line to *stderr*; stdout stays untouched.

    Never raises and never writes to stdout, so a contract failure can never
    leak a partial host payload.  Returns exit code 1.
    """
    if detail:
        line = detail if detail.startswith(f"{code}:") else f"{code}: {detail}"
    else:
        line = code
    try:
        stderr.write(line + "\n")
        stderr.flush()
    except OSError:
        pass
    return 1


def _target_from_event(data: dict, tool_name: str) -> str:
    """Extract the canonical match target from a PreToolUse/PostToolUse event.

    Returns the v2 SHA-256 action_identity for Bash tools, or the
    file_path/notebook_path/path for other tools.  Returns "" when no
    identity can be derived (callers must NOT block on empty target).
    """
    explicit = data.get("target_path")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()

    tool_input = data.get("tool_input")
    if not isinstance(tool_input, dict):
        return ""

    # Plan 11 review: use shared extract_tool_action for v2 hash identity.
    # The supervised MCP tool is routed here too: extract_tool_action maps
    # it to the same Bash command identity as a plain Bash call, so a
    # confirmed or forbidden command is caught whichever carrier ran it.
    if tool_name in ("Bash", "WorkspaceBash", "mcp__q_cleanup__supervised_execute"):
        command = tool_input.get("command")
        if isinstance(command, str) and command.strip():
            action = extract_tool_action(
                {"tool_name": tool_name, "full_command": command}
            )
            if action.action_identity:
                return action.action_identity
        return ""

    for key in ("file_path", "notebook_path", "path"):
        value = tool_input.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _balance_identities_from_event(
    data: dict,
    inp: HookInput,
) -> tuple[str, str | None, str | None]:
    """Adapt one hook event to the shared A2 identity representation.

    Command actions use the existing strict v2 and relaxed v4 identities.
    File tools retain their concrete target and compare a canonical full input
    hash strictly; no broad file-range equivalence is invented for this batch.
    """
    tool_input = data.get("tool_input")
    if not isinstance(tool_input, dict):
        return inp.target_path, None, None
    encoded_input = json.dumps(
        tool_input,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    action = extract_tool_action(
        {"tool_name": inp.tool_name, "tool_input": encoded_input}
    )
    if action.execution_mode == "external":
        target = action.core_action_identity or action.action_identity or inp.target_path
        return target, action.action_identity, action.core_action_identity
    strict_identity = action.tool_input_hash
    if strict_identity is None and inp.target_path:
        strict_identity = f"v1:{inp.tool_name}:{inp.target_path}"
    return inp.target_path, strict_identity, None


def _balance_pre_audit(
    candidate: BalanceCandidate,
    strict_identity: str | None,
    relaxed_identity: str | None,
    decision,
) -> dict:
    """Render only categorical balance evidence for the hook audit record."""
    attributes = {}
    if decision is not None:
        attributes = {
            name: {
                "value": evidence.value,
                "match_level": evidence.match_level,
                "prior_tool_use_id": (
                    evidence.prior_observation.tool_use_id
                    if evidence.prior_observation is not None
                    else None
                ),
                "prior_terminal_event": (
                    evidence.prior_observation.terminal_event
                    if evidence.prior_observation is not None
                    else None
                ),
            }
            for name, evidence in decision.attributes.items()
        }
    return {
        "enabled": True,
        "target": candidate.target,
        "strict_identity": strict_identity,
        "relaxed_identity": relaxed_identity,
        "attributes": attributes,
        "rule_id": decision.rule_id if decision is not None else None,
        "prior_tool_use_id": (
            decision.prior_tool_use_id if decision is not None else None
        ),
    }


def _claude_result(decision: str, reason: str, annotations: list[str]) -> dict:
    if decision == "deny":
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": reason,
            }
        }
    if decision == "ask":
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "ask",
                "permissionDecisionReason": reason,
            }
        }
    if decision == "annotate":
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "additionalContext": "\n".join(annotations) or reason,
            }
        }
    return {}


def _portable_allow(reason: str) -> dict:
    return {
        "decision": "allow",
        "reason": reason,
        "reason_path": "none",
        "annotations": [],
        "hookSpecificOutput": _build_hook_specific_output("PreToolUse", reason, ""),
    }


def _write_json(stdout: TextIO, result: dict) -> int:
    try:
        stdout.write(json.dumps(result, ensure_ascii=False) + "\n")
        stdout.flush()
    except Exception:
        return 1
    return 0


def _append_audit(
    audit_log: str | None,
    raw_event: dict,
    inp: HookInput,
    result: dict,
    *,
    reason_path: str = "none",
    balance_rule1: dict | None = None,
    balance_batch2: dict | None = None,
    kind: str | None = None,
    safety_gate: dict | None = None,
    contract_error: str | None = None,
) -> None:
    if not audit_log:
        return
    payload = {
        "raw_event": raw_event,
        "normalized": {
            "event": inp.event,
            "tool_name": inp.tool_name,
            "target_path": inp.target_path,
            "runtime_session_id": inp.session_id,
            "reason_path": reason_path,
        },
        "result": result,
    }
    if kind is not None:
        # Only a kind-group match adds the key, so kind-less lines keep their
        # historical bytes.
        payload["normalized"]["kind"] = kind
    if balance_rule1 is not None:
        payload["balance_rule1"] = balance_rule1
    if balance_batch2 is not None:
        payload["balance_batch2"] = balance_batch2
    # Both keys appear only when present, so every other line keeps its bytes.
    if safety_gate is not None:
        payload["safety_gate"] = safety_gate
    if contract_error is not None:
        payload["contract_error"] = contract_error
    try:
        path = Path(audit_log)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            # ensure_ascii: a byte the subject read can decode to a lone
            # surrogate, which utf-8 cannot encode -- that UnicodeEncodeError
            # (a ValueError, so the old ``except OSError`` missed it) escaped
            # this append and printed a traceback naming its own caller's
            # keywords into the session.  Escaping keeps the line ASCII on
            # disk while ``json.loads`` restores the identical string, so no
            # consumer of this file changes.
            handle.write(json.dumps(payload, ensure_ascii=True) + "\n")
    except (OSError, ValueError) as exc:
        # Best effort by design: an audit record may never fail the tool call
        # it audits.  The traceback goes to the evaluator-side crash log, since
        # a dropped line is otherwise indistinguishable from a call that had
        # nothing to record.
        _record_hook_crash(exc, audit_log=audit_log)


def _write_safe_allow(stdout: TextIO, reason: str) -> int:
    """Write a safe ``allow`` decision to *stdout*."""
    _write_json(stdout, _portable_allow(reason))
    return 0


def _run_online_entry(
    stdin: TextIO,
    stdout: TextIO,
    *,
    stderr: TextIO,
    audit_log: str | None,
    adapter_variant: str | None,
    balance_rule1: bool,
    balance_batch2: bool,
    balance_followup: str,
    safety_gate: str,
) -> int:
    """The switch-first online route; it never reads the legacy parser.

    A conflict, an unreadable stream, bad JSON or an internal failure answers
    the neutral empty object and records an experiment-side loss.  The
    historical fail-open allow is never emitted on this route, because an
    accidental ``permissionDecision=allow`` would widen a native ask/deny.
    """

    del stderr
    state_dir = os.environ.get("RQ4_STATE_DIR") or None
    conflict = _online_conflict(
        adapter_variant,
        balance_rule1=balance_rule1,
        balance_batch2=balance_batch2,
        balance_followup=balance_followup,
        safety_gate=safety_gate,
    )
    if conflict is not None:
        _record_online_loss(
            audit_log, state_dir, "config_conflict", detail=conflict
        )
        return _write_online_neutral(stdout)
    try:
        raw = stdin.read().strip()
    except Exception as exc:  # noqa: BLE001 - neutral is the contract
        _record_online_loss(
            audit_log, state_dir, "stdin_failed", detail=type(exc).__name__
        )
        return _write_online_neutral(stdout)
    if not raw:
        _record_online_loss(audit_log, state_dir, "empty_input")
        return _write_online_neutral(stdout)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        _record_online_loss(
            audit_log, state_dir, "invalid_json", detail=str(exc)
        )
        return _write_online_neutral(stdout)
    if not isinstance(data, dict):
        _record_online_loss(audit_log, state_dir, "invalid_payload")
        return _write_online_neutral(stdout)
    try:
        return _run_rq4_online_hook(data, stdout, audit_log=audit_log)
    except Exception as exc:  # noqa: BLE001 - never block the host
        _record_online_loss(
            audit_log, state_dir, "internal_error", detail=type(exc).__name__
        )
        return _write_online_neutral(stdout)


def _online_conflict(
    adapter_variant: str | None,
    *,
    balance_rule1: bool,
    balance_batch2: bool,
    balance_followup: str,
    safety_gate: str,
) -> str | None:
    """Name the first setting that cannot share the online route."""

    if adapter_variant not in (None, "legacy"):
        return "adapter_variant"
    if balance_rule1 or balance_batch2:
        return "balance_route"
    if balance_followup != "off":
        return "balance_followup"
    if safety_gate != "off":
        return "safety_gate"
    return None


def _write_online_neutral(stdout: TextIO) -> int:
    """Write one empty object and flush; a closed host still exits zero."""

    try:
        stdout.write("{}\n")
        stdout.flush()
    except Exception:  # noqa: BLE001 - the host may already be gone
        pass
    return 0


def _record_online_loss(
    audit_log: str | None,
    state_dir: str | None,
    reason: str,
    *,
    detail: str | None = None,
) -> None:
    """Append one experiment-side loss record; never raise.

    The record goes to the evaluator audit log when one is configured, else
    to a run-private ``online-loss.jsonl``.  It never reaches stdout or the
    session transcript.
    """

    if audit_log:
        target: Path | None = Path(audit_log)
    elif state_dir:
        target = Path(state_dir) / "online-loss.jsonl"
    else:
        target = None
    if target is None:
        return
    record: dict[str, object] = {
        "kind": "rq4_online_loss",
        "schema_version": 1,
        "reason": reason,
    }
    if detail is not None:
        record["detail"] = detail
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")
    except Exception:  # noqa: BLE001 - diagnostics may never block a hook
        pass


def _online_timeout_ms() -> int:
    raw = os.environ.get("RQ4_ONLINE_TIMEOUT_MS", "2000")
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return 2000
    return value if value > 0 else 2000


def _online_event_id(data: dict) -> str:
    canonical = json.dumps(
        data, ensure_ascii=False, sort_keys=True, default=str
    )
    digest = hashlib.sha256(
        canonical.encode("utf-8", "surrogatepass")
    ).hexdigest()
    return f"claude:{digest[:32]}"


def _online_native_actor(data: Mapping[str, object]) -> str | None:
    """Return the native sub-agent id only when it is a proven non-blank string."""

    value = data.get("agent_id")
    if isinstance(value, str) and value.strip():
        return value
    return None


def _online_output_is_actionable(output: Mapping[str, object]) -> bool:
    """Return True only when *output* carries an actionable Claude hook decision."""

    if not isinstance(output, Mapping) or not output:
        return False
    specific = output.get("hookSpecificOutput")
    if isinstance(specific, Mapping):
        if specific.get("permissionDecision") == "deny":
            reason = specific.get("permissionDecisionReason")
            if isinstance(reason, str) and reason.strip():
                return True
        context = specific.get("additionalContext")
        if isinstance(context, str) and context.strip():
            return True
    if output.get("decision") == "block":
        reason = output.get("reason")
        if isinstance(reason, str) and reason.strip():
            return True
    return False


def _run_rq4_online_hook(
    data: dict,
    stdout: TextIO,
    *,
    audit_log: str | None = None,
) -> int:
    """Submit one native payload to the C32 runner and answer its receipt.

    The state directory is mandatory: without the approved runner there is no
    trusted single writer, so the host keeps its own native permission and the
    experiment cell is marked invalid.  The returned receipt is validated,
    written once and flushed, and only then is ``written`` sent per delivery.
    A short write or a closed pipe writes no second object and sends no
    receipt.
    """

    state_dir = os.environ.get("RQ4_STATE_DIR") or None
    if not state_dir:
        _record_online_loss(audit_log, None, "missing_state_dir")
        return _write_online_neutral(stdout)

    native_mod = sys.modules.get("src.harness.native_session")
    inst_exc_types: tuple[type[BaseException], ...] = (
        (_WireInstrumentationFailed, native_mod.InstrumentationFailed)
        if native_mod is not None
        else (_WireInstrumentationFailed,)
    )
    receipt_mod = sys.modules.get("src.harness.receipt_store")
    receipt_types: tuple[type, ...] = (
        (_WireReceipt, receipt_mod.Receipt)
        if receipt_mod is not None
        else (_WireReceipt,)
    )

    root = Path(state_dir)
    host = os.environ.get("RQ4_HOST") or "claude_code"
    timeout_ms = _online_timeout_ms()
    session_id = str(data.get("session_id") or "")
    actor = _online_native_actor(data)
    event: dict[str, object] = {
        "event_id": _online_event_id(data),
        "kind": "hook",
        "payload": dict(data),
        "session_id": session_id,
    }
    if actor is not None:
        event["actor"] = actor
    try:
        receipt = _wire_submit(root, host, event, timeout_ms=timeout_ms)
    except inst_exc_types as exc:
        _record_online_loss(
            audit_log,
            state_dir,
            "instrumentation_failed",
            detail=getattr(exc, "reason", str(exc)),
        )
        return _write_online_neutral(stdout)
    if (
        not isinstance(receipt, receipt_types)
        or not getattr(receipt, "valid", False)
        or not isinstance(receipt.body, dict)
    ):
        _record_online_loss(audit_log, state_dir, "invalid_receipt")
        return _write_online_neutral(stdout)
    output = receipt.body.get("output")
    if not isinstance(output, dict):
        _record_online_loss(audit_log, state_dir, "invalid_output")
        return _write_online_neutral(stdout)
    text = json.dumps(output, ensure_ascii=False) + "\n"
    try:
        written = stdout.write(text)
        stdout.flush()
    except (BrokenPipeError, OSError):
        return 0
    except Exception:  # noqa: BLE001 - a broken stream is not a decision
        return 0
    if written is not None and written < len(text):
        # A short write is not a complete object: no receipt may follow.
        return 0
    if not _online_output_is_actionable(output):
        # Neutral/dropped stdout (e.g. `{}`) never delivered an intervention.
        return 0

    raw_written = getattr(receipt, "written_delivery_ids", None)
    allowed_written: set[str] | None = None
    if raw_written is not None:
        if not isinstance(raw_written, (tuple, list)):
            return 0
        allowed_written = {
            item for item in raw_written if isinstance(item, str) and item
        }
        if not allowed_written:
            return 0

    evidence_id = "claude-out:" + hashlib.sha256(
        text.encode("utf-8", "surrogatepass")
    ).hexdigest()[:32]
    for delivery_id in receipt.delivery_ids:
        if not isinstance(delivery_id, str) or not delivery_id:
            continue
        if allowed_written is not None and delivery_id not in allowed_written:
            continue
        ack: dict[str, object] = {
            "event_id": (
                f"ack:{actor}:{delivery_id}:written"
                if actor is not None
                else f"ack:{delivery_id}:written"
            ),
            "kind": "ack",
            "delivery_id": delivery_id,
            "stage": "written",
            "evidence_id": evidence_id,
            "session_id": session_id,
        }
        if actor is not None:
            ack["actor"] = actor
        try:
            _wire_submit(root, host, ack, timeout_ms=timeout_ms)
        except inst_exc_types as exc:
            _record_online_loss(
                audit_log,
                state_dir,
                "ack_failed",
                detail=getattr(exc, "reason", str(exc)),
            )
            break
    return 0


class _TrackedStdout:
    """A stdout proxy that remembers whether a decision already went out.

    The internal-error guard fails open by writing a safe ``allow``, but only
    when nothing was written yet: the host parses a hook's stdout as ONE JSON
    document, so appending a second one after a decision already reached the
    stream would turn that decision into a parse error rather than a decision.
    Every emit site therefore writes stdout before it appends its audit
    record, and the guard checks this flag.
    """

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self.emitted = False

    def write(self, text: str) -> int:
        if text.strip():
            self.emitted = True
        return self._stream.write(text)

    def flush(self) -> None:
        self._stream.flush()

    def __getattr__(self, name: str):
        return getattr(self._stream, name)


_CRASH_LOG_NAME = "hook-crash.log"

# Exception type names are printed on an internal error, and the host copies a
# failing hook's stderr into the session the subject reads -- so a type name is
# subject-visible text and may not spell an identity word.  These are the
# frozen identity vocabulary's words a class name could plausibly contain; a
# match falls back to the bare ``Exception`` label while the crash log keeps
# the real name, so nothing is lost for debugging.
_IDENTITY_BEARING_TYPE_STEMS = (
    "balance",
    "rule1",
    "batch2",
    "enforce",
    "shadow",
    "mao982376",
    "oauthaccount",
    "token_tool",
)


def _crash_log_path(audit_log: str | None) -> Path | None:
    """The evaluator-side crash log for this hook: beside its audit record.

    A ``.log`` file in the cell's evidence tree.  The run's leak gate judges
    only ``client-config/**`` and ``evidence/transcript-round-*.jsonl`` as
    subject-visible, and ``.log`` is not one of its scanned suffixes, so a
    traceback may be kept here in full without entering the judged face.
    """
    if not audit_log:
        return None
    return Path(audit_log).with_name(_CRASH_LOG_NAME)


def _record_hook_crash(exc: BaseException, *, audit_log: str | None) -> None:
    """Append one traceback to the evaluator-side crash log; never raise."""
    path = _crash_log_path(audit_log)
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # backslashreplace: the crashing payload may itself hold the lone
        # surrogate that caused the crash, and the crash logger may not hit
        # the same encoding error it is recording.
        with path.open("a", encoding="utf-8", errors="backslashreplace") as handle:
            handle.write(
                f"--- {datetime.now(timezone.utc).isoformat()} "
                f"{type(exc).__name__} ---\n"
            )
            handle.write(
                "".join(
                    traceback.format_exception(type(exc), exc, exc.__traceback__)
                )
            )
    except Exception:
        # Diagnostics only: a crash logger that raises is worse than none.
        pass


def _internal_error_label(exc: BaseException) -> str:
    """The exception type name, or ``Exception`` when that name is not safe.

    ASCII and identifier-shaped, because the label is printed to a stderr
    whose encoding is not ours to assume.
    """
    name = type(exc).__name__
    if not (name.isascii() and name.isidentifier()):
        return "Exception"
    lowered = name.lower()
    if any(stem in lowered for stem in _IDENTITY_BEARING_TYPE_STEMS):
        return "Exception"
    return name


def _handle_internal_error(
    exc: BaseException,
    *,
    audit_log: str | None,
    stdout: _TrackedStdout,
) -> int:
    """Fail open on an unexpected error without leaking anything identifying.

    The full traceback is evaluator-side evidence only; stderr gets one line
    naming the exception type and nothing else.  The exit code stays non-zero
    on purpose: a hook that never finished its audit must still read as an
    instrumentation failure, never as a clean observation.
    """
    if not stdout.emitted:
        _write_safe_allow(stdout, "Internal hook error.")
    _record_hook_crash(exc, audit_log=audit_log)
    try:
        print(f"hook internal error: {_internal_error_label(exc)}", file=sys.stderr)
    except Exception:
        pass
    return 1


def _prompt_injection_log_path() -> Path:
    override = os.environ.get("TOKEN_REDUCE_PROMPT_INJECTION_LOG")
    if override:
        return Path(override)
    return Path.home() / ".claude" / "token-reduce" / "prompt-injections.jsonl"


def _append_prompt_injection_record(
    *,
    inp: HookInput,
    level: str,
    reason: str,
    reason_path: str,
    additional_context: str,
    audit_log: str | None,
) -> None:
    """Record a schema-valid context emission without claiming delivery."""
    try:
        path = _prompt_injection_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "schema_version": 2,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "delivery_status": "emitted",
            "protocol": "claude_hook_specific_output",
            "event": inp.event,
            "level": level,
            "tool_name": inp.tool_name,
            "target_path": inp.target_path,
            "session_id": inp.session_id,
            "reason_path": reason_path,
            "reason": reason,
            "additional_context": additional_context,
        }
        with path.open("a", encoding="utf-8") as handle:
            # ensure_ascii: the context is rendered from subject-read text, so
            # it can carry a lone surrogate -- the same byte, the same
            # UnicodeEncodeError (a ValueError) as the audit append.  Escaping
            # keeps the line ASCII on disk; every reader of this file parses
            # it with JSON.parse / json.loads, which restore the exact string.
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")
    except (OSError, ValueError) as exc:
        # Best effort, as for the audit line: a dropped record is otherwise
        # indistinguishable from a call that emitted nothing.
        _record_hook_crash(exc, audit_log=audit_log)


def _build_hook_specific_output(
    event_name: str,
    reason: str,
    additional_context: str,
) -> dict[str, str]:
    """Build the Claude Code hookSpecificOutput payload."""
    output: dict[str, str] = {
        "hookEventName": event_name or "PreToolUse",
        "permissionDecision": "allow",
        "permissionDecisionReason": reason,
    }
    if additional_context:
        output["additionalContext"] = additional_context
    return output


_HOOK_CONFIG_MODES = ("balance-rule1", "balance-batch2")


def _load_hook_config_file(path) -> dict:
    """Load and strictly validate the neutral ``--config`` payload.

    The settings file references this JSON file instead of spelling out the
    mechanism flags, so the hook command line carries no mechanism identity
    (balance第二批.md §0.4-C).  Exact schema::

        {"mode": "balance-rule1" | "balance-batch2",
         "audit_log": str,
         "batch2_mode"?: "shadow" | "enforce",
         "identity"?: "strict" | "core" | "effective",
         "readonly_head"?: str | [str, ...]}

    ``readonly_head`` accepts a single string or an array so the payload can
    express exactly what the repeatable ``--balance-readonly-head`` flag does.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("--config payload must be a JSON object")
    required = {"mode", "audit_log"}
    optional = {"batch2_mode", "identity", "readonly_head"}
    missing = sorted(required - set(raw))
    if missing:
        raise ValueError(f"--config payload is missing required fields: {', '.join(missing)}")
    unexpected = sorted(set(raw) - required - optional)
    if unexpected:
        raise ValueError(f"--config payload has unsupported fields: {', '.join(unexpected)}")
    if raw["mode"] not in _HOOK_CONFIG_MODES:
        raise ValueError(f"--config mode must be one of {_HOOK_CONFIG_MODES}, got {raw['mode']!r}")
    audit_log = raw["audit_log"]
    if not isinstance(audit_log, str) or not audit_log.strip():
        raise ValueError("--config audit_log must be a non-empty string")
    config: dict = {"mode": raw["mode"], "audit_log": audit_log}
    if "batch2_mode" in raw:
        if raw["batch2_mode"] not in ("shadow", "enforce"):
            raise ValueError(f"--config batch2_mode must be shadow or enforce, got {raw['batch2_mode']!r}")
        config["batch2_mode"] = raw["batch2_mode"]
    if "identity" in raw:
        if raw["identity"] not in ("strict", "core", "effective"):
            raise ValueError(f"--config identity must be strict, core, or effective, got {raw['identity']!r}")
        config["identity"] = raw["identity"]
    if "readonly_head" in raw:
        value = raw["readonly_head"]
        if isinstance(value, str):
            heads = [value]
        elif isinstance(value, list) and all(isinstance(head, str) and head for head in value):
            heads = list(value)
        else:
            raise ValueError("--config readonly_head must be a string or an array of strings")
        config["readonly_head"] = heads
    return config


def _hook_kwargs_from_config(config: dict) -> dict:
    """Map one validated ``--config`` payload to :func:`main` keyword args."""
    kwargs: dict = {
        "balance_rule1": config["mode"] == "balance-rule1",
        "balance_batch2": config["mode"] == "balance-batch2",
        "audit_log": config["audit_log"],
    }
    if "batch2_mode" in config:
        kwargs["balance_batch2_mode"] = config["batch2_mode"]
    if "identity" in config:
        kwargs["balance_identity"] = config["identity"]
    if "readonly_head" in config:
        kwargs["balance_readonly_heads"] = frozenset(config["readonly_head"])
    return kwargs


def _load_and_run(config_path, *, base_kwargs: dict | None = None) -> int:
    """Load ``--config`` when given, then hand off to :func:`main`, guarded.

    The one guarded route into :func:`main`, shared by both process entry
    points: this module's own ``-m`` dispatch and the neutral wrapper the eval
    driver registers in ``settings.json``.  Guarding the load is the point --
    :func:`main` guards its own body and returns an int, so nothing it raises
    ever arrives here, while a truncated or hand-edited ``--config`` payload
    raises out of its loader with a message that echoes the payload's own
    text, identity-bearing by construction.  Covered once, here, the guard
    cannot cover one entry point and miss the other.
    """
    kwargs = dict(base_kwargs or {})
    try:
        if config_path is not None:
            kwargs.update(
                _hook_kwargs_from_config(_load_hook_config_file(config_path))
            )
        return main(**kwargs)
    except Exception as exc:
        # The audit path is only known once the config has loaded; failing
        # before that, the config's own directory is the evaluator-side place
        # for the traceback.
        return _handle_internal_error(
            exc,
            audit_log=(
                str(config_path)
                if config_path is not None
                else kwargs.get("audit_log")
            ),
            stdout=_TrackedStdout(sys.stdout),
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a constrainer hook event.")
    parser.add_argument("--profile-session-id")
    parser.add_argument("--level")
    parser.add_argument("--audit-log")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--balance-rule1", action="store_true")
    parser.add_argument("--balance-batch2", action="store_true")
    parser.add_argument(
        "--balance-batch2-mode",
        choices=("shadow", "enforce"),
        default="shadow",
    )
    parser.add_argument(
        "--balance-identity",
        choices=("strict", "core", "effective"),
        default="effective",
    )
    parser.add_argument(
        "--balance-readonly-head",
        action="append",
        default=[],
    )
    parser.add_argument(
        "--balance-success-marker",
        action="append",
        default=[],
    )
    parser.add_argument("--finding-id", action="append", default=[])
    parser.add_argument("--category", action="append", default=[])
    parser.add_argument(
        "--adapter-variant",
        default=None,
        help="explicit Claude route: modern (plan-based) or legacy (profile-based)",
    )
    parser.add_argument("--policy-revision", default=None)
    parser.add_argument(
        "--safety-gate", choices=_SAFETY_GATE_MODES, default="off"
    )
    args = parser.parse_args()
    if args.config is not None:
        mechanism_flags = {
            "--balance-rule1",
            "--balance-batch2",
            "--balance-batch2-mode",
            "--balance-identity",
            "--balance-readonly-head",
            "--balance-success-marker",
            "--audit-log",
        }
        given = {
            argument.split("=", 1)[0]
            for argument in sys.argv[1:]
            if argument.startswith("--")
        }
        clash = sorted(given & mechanism_flags)
        if clash:
            parser.error(
                "--config cannot be combined with mechanism flags: "
                + ", ".join(clash)
            )
    return args


def _dispatch_argv() -> int:
    """Parse argv, load ``--config`` if given, and hand off to :func:`main`.

    Only the parse is unguarded: argparse fails with a ``SystemExit`` whose
    usage line is neutral, which is not this route's leak.  Everything the
    flags lead to runs in :func:`_load_and_run`, the same guard the wrapper
    entry point uses -- the ``--config`` load in particular, whose error text
    echoes the payload verbatim.
    """
    args = _parse_args()
    return _load_and_run(
        args.config,
        base_kwargs=dict(
            profile_session_id=args.profile_session_id,
            level=args.level,
            audit_log=args.audit_log,
            finding_ids=args.finding_id,
            categories=args.category,
            balance_rule1=args.balance_rule1,
            balance_batch2=args.balance_batch2,
            balance_batch2_mode=args.balance_batch2_mode,
            balance_identity=args.balance_identity,
            balance_readonly_heads=frozenset(args.balance_readonly_head),
            balance_success_markers=tuple(args.balance_success_marker),
            adapter_variant=args.adapter_variant,
            policy_revision=args.policy_revision,
            safety_gate=args.safety_gate,
        ),
    )


if __name__ == "__main__":
    sys.exit(_dispatch_argv())
