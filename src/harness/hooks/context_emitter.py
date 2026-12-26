"""Claude Code context hook emitter (``--hook-emit-context`` runner).

The public :func:`run` dispatches on an EXPLICIT ``--adapter-variant``;
there is no inferred route and no no-variant compatibility mode.

- ``modern`` plans the requested findings through the strict Claude MODERN
  adapter (``plan_selected`` with ``PROMPT_CONTEXT``) against the backend
  database and joins the single-target plans' ``deny_text`` in finding-id
  order.  Emission itself is the shared :func:`emit_context`: the throttle
  is per text sha256 stored in a state file — the same text is injected at
  most once per profiled session, and a changed text re-arms the injection.
- ``legacy`` is the Line-A carriers' ``--context-file`` mode
  (:func:`_run_from_legacy_text_file`).  It is reachable ONLY through an
  explicit ``--adapter-variant legacy`` on the command line, and keeps the
  Line-A emission bytes and file-identity throttle; the unversioned
  no-variant DB route this emitter once also served is retired, and a
  missing variant is a contract error, never an inferred route.

Contract/configuration errors exit 1 with one coded line on stderr and
stdout untouched.  Only a temporary backend failure (``OSError`` /
``SQLAlchemyError``) degrades: the adapter is marked degraded and stdout
carries exactly one adapter-health JSON payload.  The legacy branch keeps
its historical fail-open contract, scoped to that branch alone.  stdout
carries at most one JSON line and nothing else.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

from sqlalchemy.exc import SQLAlchemyError

from src.engine.agent_adapters.claude import (
    ClaudeCodeAdapter,
    ClaudePlanRequest,
    register_claude_route,
)
from src.engine.agent_adapters.contracts import (
    AdapterVariant,
    InterventionCapability,
)
from src.engine.agent_adapters.registry import AgentAdapterRegistry

_DEFAULT_MAX_CHARS = 10000

# The only two routes; a missing value and an unknown value are both
# configuration errors, never inferred from the other flags.
_VALID_ADAPTER_VARIANTS = frozenset({"modern", "legacy"})

# The legacy text-file branch takes content only from its file: modern DB
# planning parameters are refused (fail-open, like every legacy failure).
# The scan compares ``token.split("=", 1)[0]`` so an ``--db-url=...`` form
# cannot bypass the refusal either.
_LEGACY_FORBIDDEN_FLAGS = frozenset(
    {
        "--db-url",
        "--profile-session-id",
        "--policy-revision",
        "--finding-id",
    }
)


def emit_context(
    event_json: str,
    text: str | None,
    *,
    state_path: Path,
    max_chars: int,
    audit_log: str | None,
) -> dict:
    """Render one hook trigger against pre-rendered *text*.

    Pure with respect to the database: the caller has already decided WHAT
    to say. Keeps the parsing/truncation/audit discipline of the original
    emitter; the throttle is per text sha256 stored in ``state_path`` as
    ``{"emitted_sha256": [...]}`` -- the same text is emitted once per
    session, a different text is emitted and appended.
    """
    event, parsed, parse_error = _parse_event(event_json)
    digest = (
        hashlib.sha256(text.encode("utf-8")).hexdigest()
        if isinstance(text, str)
        else None
    )

    source = _string_field(parsed, "source")
    session_id = _string_field(parsed, "session_id")
    cwd = _string_field(parsed, "cwd")
    context_chars = len(text) if isinstance(text, str) else 0

    output: dict = {}
    emitted_chars = 0
    truncated = False
    throttled = False

    if parse_error is None:
        if isinstance(text, str) and text.strip():
            if _sha_already_emitted(state_path, digest):
                throttled = True
            else:
                if len(text) > max_chars:
                    text, truncated = _truncate(text, max_chars)
                output = {
                    "hookSpecificOutput": {
                        "hookEventName": event,
                        "additionalContext": text,
                    }
                }
                emitted_chars = len(text)

    if emitted_chars:
        _record_emitted(state_path, digest)
    _append_audit(
        audit_log,
        ts=_utc_now_iso(),
        event=event,
        source=source,
        session_id=session_id,
        cwd=cwd,
        context_sha256=digest,
        context_chars=context_chars,
        emitted_chars=emitted_chars,
        truncated=truncated,
        throttled=throttled,
        error=parse_error,
    )
    return output


def run(
    argv: list[str] | None = None,
    stdin_text: str | None = None,
    stderr: TextIO = sys.stderr,
) -> int:
    """Emit ``additionalContext`` on the explicitly selected route.

    Parameters:
        argv: Command-line arguments; ``None`` means ``sys.argv[1:]``.
        stdin_text: Hook-event JSON; ``None`` means read from ``sys.stdin``.
        stderr: Where coded contract errors go; ``sys.stderr`` by default.

    Returns:
        Exit code: 0 for an emitted/throttled trigger (and for a degraded
        backend on the modern route, which emits the adapter-health payload),
        1 for a missing/unknown variant or a modern contract error.
    """
    variant = _extract_adapter_variant(argv)
    if variant is None:
        _write_contract_error("CLAUDE_ADAPTER_VARIANT_REQUIRED", stderr)
        return 1
    if variant not in _VALID_ADAPTER_VARIANTS:
        _write_contract_error("INVALID_CLAUDE_ADAPTER_VARIANT", stderr)
        return 1
    if variant == "modern":
        return _run_modern_context(argv, stdin_text, stderr)
    return _run_legacy_text_file_context(argv, stdin_text)


def _extract_adapter_variant(argv: list[str] | None) -> str | None:
    """The explicit ``--adapter-variant`` value, or ``None`` when absent.

    Scanned from the raw argv BEFORE argparse, in both the space form
    (``--adapter-variant modern``) and the ``=`` form
    (``--adapter-variant=modern``): a missing or unknown variant is a
    contract error, never an inferred route and never an argparse exit.
    """
    tokens = _raw_tokens(argv)
    for index, token in enumerate(tokens):
        if token == "--adapter-variant":
            if index + 1 < len(tokens):
                return tokens[index + 1]
            return None
        if token.startswith("--adapter-variant="):
            # An ``=`` form with an empty value is a missing value too.
            return token.split("=", 1)[1] or None
    return None


def _raw_tokens(argv: list[str] | None) -> list[str]:
    """The raw argv tokens (``sys.argv[1:]`` when *argv* is ``None``)."""
    return sys.argv[1:] if argv is None else list(argv)


def _run_modern_context(
    argv: list[str] | None,
    stdin_text: str | None,
    stderr: TextIO,
) -> int:
    """The modern route: plan the findings, join the deny texts, emit.

    Only the outermost ``try`` catches ``OSError``/``SQLAlchemyError`` (and
    only those) into the adapter-health payload; every contract/mapping
    error is a coded exit 1 with stdout untouched.
    """
    try:
        args = _parse_args(argv)
    except SystemExit:
        # argparse would exit(2) with its usage line on stderr; the modern
        # hook caller gets the coded contract failure instead (exit 1,
        # stdout untouched).
        _write_contract_error("CLAUDE_CONTEXT_ARGS_INVALID", stderr)
        return 1
    raw = sys.stdin.read() if stdin_text is None else stdin_text

    if (
        args.category is not None
        or args.level is not None
        or args.legacy_text_file is not None
    ):
        _write_contract_error("CLAUDE_MODERN_FIELD_FORBIDDEN", stderr)
        return 1
    if _is_blank(args.db_url):
        _write_contract_error("CLAUDE_CONTEXT_DB_URL_REQUIRED", stderr)
        return 1
    if _is_blank(args.profile_session_id):
        _write_contract_error("CLAUDE_CONTEXT_SESSION_REQUIRED", stderr)
        return 1
    if _is_blank(args.policy_revision):
        _write_contract_error("CLAUDE_POLICY_REVISION_REQUIRED", stderr)
        return 1
    if not args.finding_id:
        _write_contract_error("CLAUDE_MODERN_FINDINGS_REQUIRED", stderr)
        return 1

    # The historical empty-output logic of emit_context is NOT an error
    # channel: an unparsable hook event must exit 1 here, before emission.
    _event, _parsed, parse_error = _parse_event(raw)
    if parse_error is not None:
        _write_contract_error("CLAUDE_CONTEXT_EVENT_INVALID", stderr)
        return 1

    # The env MUST be set before the database module is imported: the module
    # snapshots TOKEN_TOOL_DATABASE_URL into its engine at import time, so a
    # late assignment would leave the planning session on the ambient
    # default database instead of --db-url.
    os.environ["TOKEN_TOOL_DATABASE_URL"] = args.db_url
    from src.engine.platform.storage.database import SessionLocal

    registry = AgentAdapterRegistry()
    adapter = register_claude_route(registry, AdapterVariant.MODERN)
    db = None
    try:
        db = SessionLocal()
        plans = adapter.plan_selected(
            db,
            ClaudePlanRequest(
                session_id=args.profile_session_id,
                finding_ids=tuple(args.finding_id),
                policy_revision=args.policy_revision,
                capability=InterventionCapability.PROMPT_CONTEXT,
            ),
        )
        text = "\n".join(plan.targets[0].deny_text for plan in plans)
        output = emit_context(
            raw,
            text,
            state_path=_state_path(args.profile_session_id),
            max_chars=args.max_chars,
            audit_log=args.audit_log,
        )
    except (OSError, SQLAlchemyError):
        adapter.mark_backend_degraded("CLAUDE_CONTEXT_BACKEND_UNAVAILABLE")
        _write_adapter_health(adapter)
        return 0
    except ValueError as exc:
        # ClaudeAdapterError / InterventionPlanningError /
        # InterventionTargetStoreError all carry a code and never degrade.
        # Coded errors already render as "CODE: detail"; a bare ValueError
        # keeps its own text as the detail under the fallback code.
        code = getattr(exc, "code", "CLAUDE_CONTEXT_CONTRACT_ERROR")
        detail = str(exc)
        if detail.startswith(f"{code}:") or detail == code:
            line = detail
        elif detail:
            line = f"{code}: {detail}"
        else:
            line = code
        _write_contract_error(line, stderr)
        return 1
    finally:
        if db is not None:
            db.close()
    _safe_write(output)
    return 0


def _run_legacy_text_file_context(
    argv: list[str] | None,
    stdin_text: str | None,
) -> int:
    """The legacy Line-A branch; keeps its historical fail-open contract.

    Modern DB planning parameters are refused the same way every other
    legacy failure is: fail-open ``{}``, exit 0, scoped to this branch.
    """
    try:
        for token in _raw_tokens(argv):
            flag = token.split("=", 1)[0]
            if flag in _LEGACY_FORBIDDEN_FLAGS:
                raise ValueError(f"legacy context-file mode does not take {flag}")
        args = _parse_args(argv)
        raw = sys.stdin.read() if stdin_text is None else stdin_text
        output = _run_from_legacy_text_file(args, raw)
        _safe_write(output)
        return 0
    except SystemExit:
        # argparse (missing/invalid arguments) must also fail open.
        _safe_write({})
        return 0
    except Exception:
        # Legacy Line-A fail-open: no exception may escape this branch.
        _safe_write({})
        return 0


def _write_adapter_health(adapter: ClaudeCodeAdapter) -> None:
    """The only stdout payload for a degraded backend: the health JSON.

    Serialized from ``adapter.health()`` so the state the runtime just
    marked is the single source of the emitted bytes.
    """
    health = adapter.health()
    _safe_write(
        {
            "adapter_health": {
                "status": health.status.value,
                "reason_code": health.reason_code,
            }
        }
    )


def _write_contract_error(code: str, stderr: TextIO) -> None:
    """One coded line on stderr; stdout is never touched.

    Never raises: a broken or closed stderr must not turn a coded contract
    failure into a traceback or a stray stdout write.
    """
    try:
        stderr.write(code + "\n")
        stderr.flush()
    except Exception:
        pass


def _is_blank(value: object) -> bool:
    return not isinstance(value, str) or not value.strip()


def _run_from_legacy_text_file(args: argparse.Namespace, raw: str) -> dict:
    """Legacy Line-A mode; selected ONLY by ``--adapter-variant legacy``.

    The command line is new (the variant flag is mandatory), but the
    emission bytes and the throttle are the baseline's file-identity test
    (sha + size + mtime_ns + ino): whoever rewrites the content file decides
    it is worth saying again, even when the bytes are identical — that
    re-arm on rewrite is behavior the Line-A carriers rely on, so this mode
    must NOT share the DB mode's per-sha throttle.
    """
    text, digest, identity, read_error = _read_legacy_text_file(args.legacy_text_file)
    event, parsed, parse_error = _parse_event(raw)
    source = _string_field(parsed, "source")
    session_id = _string_field(parsed, "session_id")
    cwd = _string_field(parsed, "cwd")
    context_chars = len(text) if isinstance(text, str) else 0

    output: dict = {}
    emitted_chars = 0
    truncated = False
    throttled = False

    state_path = Path(args.legacy_text_file + ".emitted.json")
    if parse_error is None:
        if isinstance(text, str) and text.strip():
            if _identity_already_emitted(state_path, identity):
                throttled = True
            else:
                if len(text) > args.max_chars:
                    text, truncated = _truncate_with_pointer(
                        text, args.max_chars, args.legacy_text_file
                    )
                output = {
                    "hookSpecificOutput": {
                        "hookEventName": event,
                        "additionalContext": text,
                    }
                }
                emitted_chars = len(text)

    if emitted_chars:
        _record_identity_emitted(state_path, identity)
    _append_audit(
        args.audit_log,
        ts=_utc_now_iso(),
        event=event,
        source=source,
        session_id=session_id,
        cwd=cwd,
        context_sha256=digest,
        context_chars=context_chars,
        emitted_chars=emitted_chars,
        truncated=truncated,
        throttled=throttled,
        error=parse_error or read_error,
    )
    return output


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Emit the session constraint text as Claude Code hook additionalContext."
    )
    parser.add_argument(
        "--adapter-variant",
        default=None,
        help="explicit route: modern (plan-based DB) or legacy (Line-A text file)",
    )
    parser.add_argument(
        "--db-url",
        default=None,
        help="backend database URL whose rendered constraint text is injected",
    )
    parser.add_argument(
        "--profile-session-id",
        default=None,
        help="session whose redundancy profile the text is rendered from",
    )
    parser.add_argument(
        "--policy-revision",
        default=None,
        help="policy revision stamped into every modern plan request",
    )
    parser.add_argument(
        "--finding-id",
        action="append",
        default=[],
        help="finding to plan and emit (repeatable; modern route only)",
    )
    parser.add_argument(
        "--category",
        action="append",
        default=None,
        help="FORBIDDEN on the modern route (retired profile/category field)",
    )
    parser.add_argument(
        "--level",
        default=None,
        help="FORBIDDEN on the modern route (retired profile/category field)",
    )
    parser.add_argument(
        "--context-file",
        dest="legacy_text_file",
        default=None,
        help="LEGACY (Line-A carriers only): content file to inject",
    )
    parser.add_argument(
        "--audit-log",
        default=None,
        help="absolute path of the audit JSONL to append to (optional)",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=_DEFAULT_MAX_CHARS,
        help=f"per-injection char cap (default {_DEFAULT_MAX_CHARS})",
    )
    return parser.parse_args(argv)


def _state_path(profile_session_id: str) -> Path:
    """Where this session's emitted-sha256 state lives."""
    data_dir = os.environ.get("TOKEN_TOOL_DATA_DIR")
    base = Path(data_dir) if data_dir else Path.home() / ".tokreduce"
    return base / "context-hook-state" / f"{profile_session_id}.json"


def _parse_event(raw: str) -> tuple[str | None, dict | None, str | None]:
    """Parse the hook-event JSON; returns ``(event, parsed, error)``."""
    if not raw.strip():
        return None, None, "empty stdin"
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, None, f"invalid JSON: {exc}"
    if not isinstance(data, dict):
        return None, None, "stdin JSON is not an object"
    event = data.get("hook_event_name")
    if not isinstance(event, str) or not event:
        return None, None, "missing hook_event_name"
    return event, data, None


def _read_legacy_text_file(
    legacy_text_file: str,
) -> tuple[str | None, str | None, dict | None, str | None]:
    """Read the legacy content file; returns ``(text, sha256, identity, error)``.

    The identity comes from the SAME open handle as the digest so a
    concurrent atomic replace cannot leave the two describing different
    files (baseline behavior, kept for the Line-A carriers).
    """
    try:
        with open(legacy_text_file, "rb") as handle:
            raw = handle.read()
            info = os.fstat(handle.fileno())
        digest = hashlib.sha256(raw).hexdigest()
        text = raw.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        identity = {
            "sha256": digest,
            "size": info.st_size,
            "mtime_ns": info.st_mtime_ns,
            "ino": info.st_ino,
        }
        return text, digest, identity, None
    except Exception as exc:
        return None, None, None, str(exc)


def _identity_already_emitted(state_path: Path, identity: dict | None) -> bool:
    """Baseline legacy throttle: every identity field must match.

    A rewrite (new ino or mtime) re-arms the emission even for identical
    bytes; what stays suppressed is a tool-scoped event re-reading a file
    nobody touched.
    """
    if identity is None:
        return False
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(state, dict):
        return False
    return all(state.get(key) == value for key, value in identity.items())


def _record_identity_emitted(state_path: Path, identity: dict | None) -> None:
    """Record the just-emitted identity; never raises, never tears the file."""
    if identity is None:
        return
    try:
        payload = dict(identity)
        payload["emitted_at"] = _utc_now_iso()
        temp_path = state_path.with_name(f"{state_path.name}.tmp-{os.getpid()}")
        temp_path.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(temp_path, state_path)
    except Exception:
        pass


def _load_emitted(state_path: Path) -> list[str]:
    """The sha256 values already emitted for this session; any problem is empty."""
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(data, dict):
        values = data.get("emitted_sha256")
        if isinstance(values, list):
            return [value for value in values if isinstance(value, str)]
    return []


def _sha_already_emitted(state_path: Path, digest: str | None) -> bool:
    if not digest:
        return False
    return digest in _load_emitted(state_path)


def _record_emitted(state_path: Path, digest: str | None) -> None:
    """Append the just-emitted sha256; never raises, never tears the file.

    Written via a temp sibling + ``os.replace`` because tool calls can run
    in parallel. A lost write only costs one duplicate injection next time.
    """
    if not digest:
        return
    try:
        emitted = _load_emitted(state_path)
        if digest not in emitted:
            emitted.append(digest)
        payload = {"emitted_sha256": emitted, "emitted_at": _utc_now_iso()}
        state_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = state_path.with_name(f"{state_path.name}.tmp-{os.getpid()}")
        temp_path.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(temp_path, state_path)
    except Exception:
        pass


def _truncate(text: str, max_chars: int) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    pointer = "\n[truncated]"
    if max_chars <= len(pointer):
        return text[:max_chars], True
    return text[: max_chars - len(pointer)] + pointer, True


def _truncate_with_pointer(
    text: str, max_chars: int, legacy_text_file: str
) -> tuple[str, bool]:
    """Baseline legacy truncation: point the reader at the full file."""
    if len(text) <= max_chars:
        return text, False
    pointer = "\n[truncated -- full text at " + legacy_text_file + "]"
    if max_chars <= len(pointer):
        return text[:max_chars], True
    return text[: max_chars - len(pointer)] + pointer, True


def _safe_write(payload: dict) -> None:
    try:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    except Exception:
        pass


def _string_field(data: dict | None, key: str) -> str | None:
    if not isinstance(data, dict):
        return None
    value = data.get(key)
    if value is None:
        return None
    return str(value)


def _utc_now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="milliseconds")
        .replace("+00:00", "Z")
    )


def _append_audit(
    audit_log: str | None,
    *,
    ts: str,
    event: str | None,
    source: str | None,
    session_id: str | None,
    cwd: str | None,
    context_sha256: str | None,
    context_chars: int,
    emitted_chars: int,
    truncated: bool,
    throttled: bool,
    error: str | None,
) -> None:
    """Append one audit line; never raises and never touches stdout.

    ``throttled`` is what lets a reader tell "the instrument never delivered"
    apart from "the instrument deliberately did not repeat itself" — without
    it, both look like a trigger that emitted zero characters.
    """
    if not audit_log:
        return
    record = {
        "ts": ts,
        "event": event,
        "source": source,
        "session_id": session_id,
        "cwd": cwd,
        "context_sha256": context_sha256,
        "context_chars": context_chars,
        "emitted_chars": emitted_chars,
        "truncated": truncated,
        "throttled": throttled,
        "error": error,
    }
    try:
        path = Path(audit_log)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


if __name__ == "__main__":
    sys.exit(run())
