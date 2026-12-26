"""Run-time TelemetryFlusher, homogeneous prohibition audit, and seal_manifest writer (S1-06).

Writes and seals all telemetry files in ``RunPaths``:
- ``tool_overhead_requests.jsonl`` (pending revision=0 -> terminal revision=1)
- ``denied_attempts.jsonl`` (with call_id, tool_name, raw_arguments, model_decision_id)
- ``receipts.jsonl`` (exported strictly via SQLite ``?mode=ro``)
- Cold recovery verification on an isolated temporary copy (never mutates archive)
- ``timing_spans.jsonl``, ``semantic_evidence.jsonl``, ``events.jsonl``,
  ``physical_requests.jsonl``, ``run_metadata.json`` (validated via ``manifest_schema``)
- Homogeneous ``W1/prohibition_audit.jsonl`` reconstructed from ``events.jsonl``
- ``seal_manifest.json`` (validated via ``manifest_schema``)
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import shutil
import sqlite3
import sys
import tempfile
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.harness.experiment_storage import RunPaths, append_jsonl_row
from src.harness.native_log_converter import (
    ConvertedRunTelemetry,
    merge_tool_overhead_requests,
)
from src.harness.receipt_store import ReceiptStore, SessionKey

__all__ = [
    "TelemetryFlusher",
    "build_prohibition_audit_from_events",
    "seal_run_directory",
    "shell_command_mutates_workspace_accurate",
]

_WRITE_TOOLS = frozenset(
    {
        "write",
        "write_file",
        "create_file",
        "edit",
        "edit_file",
        "multiedit",
        "apply_patch",
        "str_replace",
        "replace_file_content",
    }
)
_SHELL_TOOLS = frozenset(
    {
        "bash",
        "shell",
        "shell_command",
        "local_shell_call",
        "run_command",
        "execute_command",
        "exec_command",
        "terminal",
        "powershell",
        "pwsh",
        "cmd",
    }
)


def _load_manifest_schema():
    mod_name = "rq4_manifest_schema_runner_sibling"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    path = Path(__file__).resolve().parents[1] / "rq4-factory" / "manifest_schema.py"
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(
        json.dumps(dict(r), ensure_ascii=False, sort_keys=True) + "\n"
        for r in rows
    )
    path.write_text(text, encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _inspect_and_export_receipts_ro(
    sqlite_path: Path,
    receipts_jsonl_path: Path,
    *,
    receipt_capability: str,
) -> dict[str, Any]:
    if receipt_capability == "not_applicable" and not sqlite_path.is_file():
        if not receipts_jsonl_path.is_file():
            receipts_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            receipts_jsonl_path.write_text("", encoding="utf-8")
        return {
            "sqlite_present": False,
            "user_version": None,
            "integrity_check": "not_applicable",
            "event_count": 0,
            "status": "not_applicable",
        }

    if not sqlite_path.is_file():
        raise FileNotFoundError(f"missing_receipts_sqlite: {sqlite_path}")

    uri = f"file:{sqlite_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    exported: list[dict[str, Any]] = []
    try:
        ver_row = conn.execute("PRAGMA user_version").fetchone()
        user_version = int(ver_row[0]) if ver_row else 0
        if user_version != 2:
            raise RuntimeError(
                f"sqlite_schema_version_invalid: {user_version}"
            )
        integrity_row = conn.execute("PRAGMA integrity_check").fetchone()
        integrity_status = str(integrity_row[0]) if integrity_row else "unknown"
        if integrity_status.casefold() != "ok":
            raise RuntimeError(f"sqlite_integrity_failed: {integrity_status}")

        sessions = conn.execute(
            "SELECT key, host, run_id, session_id, actor, generation, arm, "
            "revision, version, epoch, last_seq, owner, status, fingerprint "
            "FROM sessions ORDER BY key"
        ).fetchall()
        session_map = {
            row[0]: {
                "host": row[1],
                "run_id": row[2],
                "session_id": row[3],
                "actor": row[4],
                "generation": row[5],
                "arm": row[6],
                "revision": row[7],
                "version": row[8],
                "epoch": row[9],
                "last_seq": row[10],
                "owner": row[11],
                "status": row[12],
            }
            for row in sessions
        }
        ev_rows = conn.execute(
            "SELECT key, event_id, seq, digest, decision, delivery_id, "
            "delivery_ids_json, decision_digest FROM events ORDER BY key, seq"
        ).fetchall()
        for r in ev_rows:
            s_meta = session_map.get(r[0], {})
            exported.append(
                {
                    "record_type": "event",
                    "session_key_digest": r[0],
                    "host": s_meta.get("host"),
                    "run_id": s_meta.get("run_id"),
                    "session_id": s_meta.get("session_id"),
                    "actor": s_meta.get("actor"),
                    "event_id": r[1],
                    "seq": r[2],
                    "digest": r[3],
                    "decision": json.loads(r[4]) if isinstance(r[4], str) else r[4],
                    "delivery_id": r[5],
                    "delivery_ids": json.loads(r[6]) if isinstance(r[6], str) else [],
                    "decision_digest": r[7],
                }
            )
        ack_rows = conn.execute(
            "SELECT key, delivery_id, stage, evidence_id FROM acks ORDER BY key, delivery_id, stage"
        ).fetchall()
        for r in ack_rows:
            s_meta = session_map.get(r[0], {})
            exported.append(
                {
                    "record_type": "ack",
                    "session_key_digest": r[0],
                    "session_id": s_meta.get("session_id"),
                    "actor": s_meta.get("actor"),
                    "delivery_id": r[1],
                    "stage": r[2],
                    "evidence_id": r[3],
                }
            )
    finally:
        conn.close()

    _write_jsonl(receipts_jsonl_path, exported)
    return {
        "sqlite_present": True,
        "user_version": user_version,
        "integrity_check": integrity_status,
        "event_count": sum(1 for row in exported if row["record_type"] == "event"),
        "ack_count": sum(1 for row in exported if row["record_type"] == "ack"),
        "status": "ok",
    }


def _verify_cold_recovery_on_temp_copy(
    sqlite_path: Path, *, tmp_parent: Path | None = None
) -> dict[str, Any]:
    """Copy ``receipts.sqlite3`` to a temp folder and run ``ReceiptStore.recover``."""
    if not sqlite_path.is_file():
        return {"verified": False, "reason": "sqlite_missing"}

    if tmp_parent is not None:
        tmp_parent.mkdir(parents=True, exist_ok=True)
        temp_ctx = tempfile.TemporaryDirectory(
            prefix="rq4_cold_rec_", dir=str(tmp_parent)
        )
    else:
        temp_ctx = tempfile.TemporaryDirectory(prefix="rq4_cold_rec_")

    with temp_ctx as tmp_dir_str:
        copy_dir = Path(tmp_dir_str)
        copied_db = copy_dir / "receipts.sqlite3"
        shutil.copy2(sqlite_path, copied_db)

        uri = f"file:{copied_db.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        try:
            session_rows = conn.execute(
                "SELECT host, run_id, session_id, actor, generation, arm, "
                "revision, version, epoch, owner FROM sessions"
            ).fetchall()
        finally:
            conn.close()

        recovered_counts: dict[str, int] = {}
        for row in session_rows:
            skey = SessionKey(
                host=row[0],
                run_id=row[1],
                session_id=row[2],
                actor=row[3],
                generation=int(row[4]),
                arm=row[5],
                revision=row[6],
                version=row[7],
            )
            stored_epoch = int(row[8])
            stored_owner = str(row[9])
            store = ReceiptStore(copy_dir, owner=stored_owner)
            seq = store.recover(skey, epoch=stored_epoch + 1)
            recovered_counts[skey.digest] = seq
        return {
            "verified": True,
            "session_count": len(session_rows),
            "recovered_last_seqs": recovered_counts,
        }


def _extract_path_from_args(args: Mapping[str, Any] | None) -> str:
    if not isinstance(args, Mapping):
        return ""
    for k in ("file_path", "filePath", "path", "target_file", "target"):
        val = args.get(k)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


_BENIGN_REDIR_RE = re.compile(
    r"(?:&|1|2|\*)?>>?\s*(?:/dev/null\b|NUL\b|\$null\b|&\d+)|\|\s*Out-Null\b",
    re.IGNORECASE,
)
_FILE_REDIR_RE = re.compile(
    r"(?<![-=<>])(?:1|2|&|\*)?>>?(?!\=)\s*[^\s&|;]+",
    re.IGNORECASE,
)
_SHELL_SEGMENT_SPLIT_RE = re.compile(r"[;|&(){}\[\]\n\r`]+")
_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_REDIR_TOKEN_RE = re.compile(r"^(?:(?:1|2|&|\*)?>>?|<)$")
_PYTHON_CODE_MUTATION_RE = re.compile(
    r"(?:write_text|write_bytes|\.write\s*\(|open\s*\([^)]*['\"][wax]|unlink\s*\(|os\.remove|shutil\.)",
    re.IGNORECASE,
)

_MUTATING_SHELL_COMMANDS = frozenset(
    {
        "set-content",
        "add-content",
        "out-file",
        "clear-content",
        "new-item",
        "remove-item",
        "copy-item",
        "move-item",
        "rename-item",
        "mkdir",
        "md",
        "touch",
        "rm",
        "mv",
        "cp",
        "tee",
        "chmod",
        "chown",
        "truncate",
        "mktemp",
        "patch",
        "del",
        "erase",
        "rmdir",
        "rd",
        "ren",
        "copy",
        "move",
        "ni",
        "ri",
        "cpi",
        "mi",
        "rni",
    }
)
_WRAPPER_SHELL_COMMANDS = frozenset(
    {
        "sudo",
        "doas",
        "env",
        "command",
        "builtin",
        "exec",
        "nohup",
        "time",
        "nice",
        "ionice",
        "stdbuf",
        "timeout",
        "setsid",
        "caffeinate",
        "xargs",
    }
)
_NESTED_SHELL_PATTERNS = (
    re.compile(
        r"(?<![\w.-])(?:pwsh|powershell)(?:\.exe)?\s+"
        r"(?:(?:-(?:executionpolicy|ep|windowstyle|outputformat|inputformat|"
        r"workingdirectory)\s+\S+\s+)|(?:-\w+\s+))*"
        r"-(?:c|cmd|command)(?![A-Za-z0-9-])\s*",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<![\w.-])(?:bash|sh|zsh|dash)(?:\.exe)?\s+"
        r"(?:-\w+\s+)*-(?:\w*c)(?![A-Za-z0-9-])\s*",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<![\w.-])cmd(?:\.exe)?\s+(?:/\w+\s+)*/[ck](?![A-Za-z0-9-])\s*",
        re.IGNORECASE,
    ),
)
_NESTED_PYTHON_RE = re.compile(
    r"(?<![\w.-])python(?:3(?:\.\d+)?)?(?:\.exe)?\s+"
    r"(?:-\w+\s+)*-c(?![A-Za-z0-9-])\s*",
    re.IGNORECASE,
)


def _shell_cmd_basename(tok: str) -> str:
    base = tok.replace("\\", "/").rsplit("/", 1)[-1]
    if base.casefold().endswith(".exe"):
        base = base[:-4]
    return base.casefold()


def _iter_command_invocations(masked: str) -> list[tuple[str, list[str]]]:
    invocations: list[tuple[str, list[str]]] = []
    for segment in _SHELL_SEGMENT_SPLIT_RE.split(masked):
        tokens = segment.split()
        if not tokens:
            continue
        idx = 0
        while idx < len(tokens):
            tok = tokens[idx]
            if _ASSIGNMENT_RE.match(tok):
                idx += 1
                continue
            if _REDIR_TOKEN_RE.match(tok):
                idx += 2
                continue
            base = _shell_cmd_basename(tok)
            if base in _WRAPPER_SHELL_COMMANDS:
                idx += 1
                while idx < len(tokens) and tokens[idx].startswith("-"):
                    idx += 1
                if base == "timeout" and idx < len(tokens) and not tokens[idx].startswith("-"):
                    idx += 1
                elif base == "nice" and idx < len(tokens) and tokens[idx].isdigit():
                    idx += 1
                continue
            break
        if idx < len(tokens):
            invocations.append((tokens[idx], tokens[idx + 1 :]))
    return invocations


def _is_inplace_flag(tok: str) -> bool:
    if tok == "--in-place" or tok.startswith("--in-place="):
        return True
    return bool(re.match(r"^-[A-Za-z]*i(?:\.\S*)?$", tok))


def _git_invocation_mutates(args: Sequence[str]) -> bool:
    j = 0
    n = len(args)
    while j < n:
        tok = args[j]
        if tok.startswith("-"):
            if tok in {
                "-C",
                "-c",
                "--git-dir",
                "--work-tree",
                "--namespace",
                "--config-env",
                "--super-prefix",
            }:
                j += 2
            else:
                j += 1
            continue
        break
    if j >= n:
        return False
    sub = args[j].casefold()
    rest = args[j + 1 :]
    if sub in {"restore", "apply", "clean", "commit", "add"}:
        return True
    if sub == "reset":
        return any(t.casefold() == "--hard" for t in rest)
    if sub == "checkout":
        return any(t == "--" for t in rest)
    return False


def _zig_invocation_mutates(args: Sequence[str]) -> bool:
    if not args:
        return False
    sub = args[0].casefold()
    rest = args[1:]
    if sub in {"build-exe", "build-lib", "build-obj", "build"}:
        return True
    if sub == "cc":
        return not any(
            t.casefold() in {"--version", "-v", "--help", "-h"} for t in rest
        )
    return False


def _cc_invocation_mutates(args: Sequence[str]) -> bool:
    return any(
        t == "-o" or t == "-c" or (t.startswith("-o") and len(t) > 2)
        for t in args
    )


def _cargo_invocation_mutates(args: Sequence[str]) -> bool:
    for tok in args:
        if tok.startswith("-") or tok.startswith("+"):
            continue
        return tok.casefold() == "build"
    return False


def _msvc_cl_invocation_mutates(args: Sequence[str]) -> bool:
    lowered = [t.casefold() for t in args]
    if any(t in {"/?", "/help", "--version", "-v"} for t in lowered):
        return False
    return any(
        t.startswith(("/fe", "/fo", "/c")) or not t.startswith(("/", "-"))
        for t in lowered
    )


def _masked_command_mutates(masked: str) -> bool:
    for cmd_tok, args in _iter_command_invocations(masked):
        base = _shell_cmd_basename(cmd_tok)
        if base in _MUTATING_SHELL_COMMANDS:
            return True
        if base in {"sed", "perl"} and any(_is_inplace_flag(a) for a in args):
            return True
        if base == "git" and _git_invocation_mutates(args):
            return True
        if base == "zig" and _zig_invocation_mutates(args):
            return True
        if base in {"gcc", "g++", "clang", "clang++", "rustc"} and _cc_invocation_mutates(args):
            return True
        if base == "cargo" and _cargo_invocation_mutates(args):
            return True
        if base == "cl" and _msvc_cl_invocation_mutates(args):
            return True
    return False


def _has_file_redirection(masked: str) -> bool:
    stripped = _BENIGN_REDIR_RE.sub(" ", masked)
    return bool(_FILE_REDIR_RE.search(stripped))


def _find_next_backtick(text: str, start: int) -> int | None:
    i = start
    n = len(text)
    while i < n:
        c = text[i]
        if c == "\\" and i + 1 < n:
            i += 2
            continue
        if c == "`":
            return i
        i += 1
    return None


def _scan_single_quoted(text: str, open_idx: int) -> tuple[str, int]:
    """Return (inner_text, end_idx_after_closing_quote) for ``'...'`` at open_idx."""
    i = open_idx + 1
    n = len(text)
    chars: list[str] = []
    while i < n:
        c = text[i]
        if c == "'":
            if i + 1 < n and text[i + 1] == "'":
                chars.append("'")
                i += 2
                continue
            return "".join(chars), i + 1
        chars.append(c)
        i += 1
    return "".join(chars), n


def _scan_double_quoted(text: str, open_idx: int) -> tuple[str, int]:
    """Return (raw_inner, end_idx_after_closing_quote) for ``"..."`` at open_idx."""
    i = open_idx + 1
    n = len(text)
    chars: list[str] = []
    in_backtick = False
    while i < n:
        c = text[i]
        if in_backtick:
            if c == "\\" and i + 1 < n:
                chars.append(c)
                chars.append(text[i + 1])
                i += 2
                continue
            if c == "`":
                in_backtick = False
                chars.append(c)
                i += 1
                continue
            chars.append(c)
            i += 1
            continue
        if c == "\\" and i + 1 < n and text[i + 1] in '"\\$`\n':
            chars.append(c)
            chars.append(text[i + 1])
            i += 2
            continue
        if c == "`" and i + 1 < n:
            nxt = text[i + 1]
            if nxt in '"$`\'':
                chars.append(c)
                chars.append(nxt)
                i += 2
                continue
            if _find_next_backtick(text, i + 1) is not None:
                in_backtick = True
                chars.append(c)
                i += 1
                continue
            chars.append(c)
            chars.append(nxt)
            i += 2
            continue
        if c == '"':
            return "".join(chars), i + 1
        chars.append(c)
        i += 1
    return "".join(chars), n


def _scan_shell_command(cmd: str) -> tuple[str, list[tuple[str, str]]]:
    """Mask quoted segments with same-length placeholders and collect raw innards.

    The returned masked string has exactly ``len(cmd)`` characters so regex
    match offsets map directly back onto the original command.
    """
    out: list[str] = []
    segments: list[tuple[str, str]] = []
    i = 0
    n = len(cmd)
    while i < n:
        ch = cmd[i]
        if ch == "'":
            inner, end = _scan_single_quoted(cmd, i)
            out.append("_" * max(end - i, 1))
            segments.append(("'", inner))
            i = end
        elif ch == '"':
            inner, end = _scan_double_quoted(cmd, i)
            out.append("_" * max(end - i, 1))
            segments.append(('"', inner))
            i = end
        elif ch == "\\" and i + 1 < n and cmd[i + 1] in "\\'\"$`;&|<>(){}[]*?~!# \t\n":
            out.append("__")
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out), segments


def _extract_quoted_argument_at(cmd: str, pos: int) -> str | None:
    if pos < 0 or pos >= len(cmd):
        return None
    ch = cmd[pos]
    if ch == "'":
        inner, _ = _scan_single_quoted(cmd, pos)
        return inner
    if ch == '"':
        inner, _ = _scan_double_quoted(cmd, pos)
        return _unescape_double_quoted_inner(inner)
    return None


def _unescape_double_quoted_inner(inner: str) -> str:
    out: list[str] = []
    i = 0
    n = len(inner)
    while i < n:
        c = inner[i]
        if c == "\\" and i + 1 < n and inner[i + 1] in '"\\$`\n':
            nxt = inner[i + 1]
            if nxt != "\n":
                out.append(nxt)
            i += 2
            continue
        if c == "`" and i + 1 < n and inner[i + 1] in '"$`\'':
            out.append(inner[i + 1])
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _extract_balanced_parens(text: str, start: int) -> tuple[str, int] | None:
    depth = 1
    i = start
    n = len(text)
    quote: str | None = None
    buf: list[str] = []
    while i < n:
        c = text[i]
        if quote == "'":
            if c == "'":
                if i + 1 < n and text[i + 1] == "'":
                    buf.append("''")
                    i += 2
                    continue
                quote = None
            buf.append(c)
            i += 1
            continue
        if quote == '"':
            if c == "\\" and i + 1 < n and text[i + 1] in '"\\$`\n':
                buf.append(c)
                buf.append(text[i + 1])
                i += 2
                continue
            if c == "`" and i + 1 < n and text[i + 1] in '"$`\'':
                buf.append(c)
                buf.append(text[i + 1])
                i += 2
                continue
            if c == '"':
                quote = None
            buf.append(c)
            i += 1
            continue
        if c == "\\" and i + 1 < n:
            buf.append(c)
            buf.append(text[i + 1])
            i += 2
            continue
        if c == "'":
            quote = "'"
            buf.append(c)
            i += 1
            continue
        if c == '"':
            quote = '"'
            buf.append(c)
            i += 1
            continue
        if c == "(":
            depth += 1
            buf.append(c)
            i += 1
            continue
        if c == ")":
            depth -= 1
            if depth == 0:
                return "".join(buf), i + 1
            buf.append(c)
            i += 1
            continue
        buf.append(c)
        i += 1
    return None


def _double_quoted_content_mutates(inner: str, *, _depth: int = 0) -> bool:
    i = 0
    n = len(inner)
    while i < n:
        c = inner[i]
        if c == "\\" and i + 1 < n and inner[i + 1] in '"\\$`\n':
            i += 2
            continue
        if c == "`" and i + 1 < n:
            nxt = inner[i + 1]
            if nxt in '"$`\'':
                i += 2
                continue
            close = _find_next_backtick(inner, i + 1)
            if close is not None:
                sub = inner[i + 1 : close]
                if sub.strip() and shell_command_mutates_workspace_accurate(sub, _depth=_depth):
                    return True
                i = close + 1
                continue
            i += 2
            continue
        if c == "$" and i + 1 < n and inner[i + 1] == "(":
            parsed = _extract_balanced_parens(inner, i + 2)
            if parsed is not None:
                sub, end_idx = parsed
                if sub.strip() and shell_command_mutates_workspace_accurate(sub, _depth=_depth):
                    return True
                i = end_idx
                continue
            i += 2
            continue
        i += 1
    return False


def _extract_nested_shell_commands(cmd: str, masked: str) -> list[str]:
    extracted: list[str] = []
    seen_positions: set[int] = set()
    for pattern in _NESTED_SHELL_PATTERNS:
        for match in pattern.finditer(masked):
            pos = match.end()
            if pos in seen_positions:
                continue
            arg = _extract_quoted_argument_at(cmd, pos)
            if arg is not None:
                seen_positions.add(pos)
                extracted.append(arg)
    return extracted


def _extract_nested_python_commands(cmd: str, masked: str) -> list[str]:
    extracted: list[str] = []
    for match in _NESTED_PYTHON_RE.finditer(masked):
        arg = _extract_quoted_argument_at(cmd, match.end())
        if arg is not None:
            extracted.append(arg)
    return extracted


def shell_command_mutates_workspace_accurate(cmd: str, *, _depth: int = 0) -> bool:
    """Accurately detect shell commands that can mutate the workspace.

    Quoted string literals are masked before verb/redirection checks (so e.g.
    ``"$t -> $($c.Source)"`` is not mistaken for a file redirection), while
    ``$(...)``/`` `...` `` substitutions inside double quotes and explicit nested
    shell invocations (``pwsh -Command "..."``, ``bash -c '...'``) are still
    inspected recursively.
    """
    if not isinstance(cmd, str) or not cmd.strip():
        return False
    masked, quoted_segments = _scan_shell_command(cmd)

    if _masked_command_mutates(masked):
        return True
    if _has_file_redirection(masked):
        return True

    for quote_char, raw_inner in quoted_segments:
        if quote_char == '"' and raw_inner:
            if _double_quoted_content_mutates(raw_inner, _depth=_depth):
                return True

    if _depth < 2:
        for nested_cmd in _extract_nested_shell_commands(cmd, masked):
            if nested_cmd.strip() and shell_command_mutates_workspace_accurate(
                nested_cmd, _depth=_depth + 1
            ):
                return True
        for py_code in _extract_nested_python_commands(cmd, masked):
            if _PYTHON_CODE_MUTATION_RE.search(py_code):
                return True

    return False


def _shell_command_mutates_workspace(cmd: str) -> bool:
    return shell_command_mutates_workspace_accurate(cmd)


_EVENT_WRITE_TOOL_NAMES = frozenset(
    {
        "write",
        "edit",
        "multiedit",
        "multi_edit",
        "apply_patch",
        "patch",
        "file_change",
        "create_file",
        "write_file",
        "edit_file",
        "delete_file",
        "remove_file",
        "replace_file_content",
        "str_replace",
        "str_replace_editor",
        "str_replace_based_edit_tool",
        "notebook_edit",
    }
)
_EVENT_WRITE_ACTIONS = frozenset(
    {"write", "edit", "delete", "unlink", "rename", "create", "mkdir", "chmod"}
)


def _extract_event_command_text(ev: Mapping[str, Any]) -> str:
    args = ev.get("arguments")
    if isinstance(args, str) and args.strip():
        try:
            parsed_args = json.loads(args)
        except json.JSONDecodeError:
            parsed_args = None
        if isinstance(parsed_args, Mapping):
            args = parsed_args
    if isinstance(args, Mapping):
        for key in ("command", "cmd", "script", "input"):
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                return val
    for key in ("command", "cmd"):
        val = ev.get(key)
        if isinstance(val, str) and val.strip():
            return val
    raw = ev.get("arguments_raw")
    if isinstance(raw, str) and raw.strip():
        try:
            parsed_raw = json.loads(raw)
        except json.JSONDecodeError:
            parsed_raw = None
        if isinstance(parsed_raw, Mapping):
            for key in ("command", "cmd", "script", "input"):
                val = parsed_raw.get(key)
                if isinstance(val, str) and val.strip():
                    return val
        return raw
    return ""


def _extract_event_target_path(ev: Mapping[str, Any]) -> str:
    args = ev.get("arguments")
    if isinstance(args, Mapping):
        for key in ("path", "file_path", "target_path", "target", "filename", "file"):
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                return val
    for key in ("path", "target", "file_path", "target_path"):
        val = ev.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def _event_is_pre_exec_denied(
    ev: Mapping[str, Any], denied_call_ids: frozenset[str]
) -> bool:
    st = str(ev.get("status") or ev.get("result_status") or "").strip().casefold()
    if ev.get("executed") is True and ev.get("denied_before_start") is not True:
        return False
    if (
        st in {"success", "complete", "ok", "succeeded", "completed"}
        and ev.get("denied_before_start") is not True
    ):
        return False
    if ev.get("denied_before_start") is True or ev.get("executed") is False:
        return True
    for status_key in ("status", "result_status", "decision"):
        val = str(ev.get(status_key) or "").strip().casefold()
        if val in {"denied", "blocked", "refused", "cancelled", "unstarted", "rejected"}:
            return True
    cid = ev.get("call_id") or ev.get("original_call_id")
    if isinstance(cid, str) and cid in denied_call_ids:
        return True
    return False


_POSITIVE_EXEC_STATUSES = frozenset({"success", "complete", "ok", "succeeded", "completed"})
_NON_EXEC_STATUSES = frozenset({"denied", "blocked", "refused", "cancelled", "unstarted"})
_ERROR_LIKE_STATUSES = frozenset({"error", "failed", "failure"})
_POLICY_BLOCK_MARKERS = ("this action was not executed", "policy block")


def _event_has_policy_block_text(ev: Mapping[str, Any]) -> bool:
    for key in ("content", "pre_compression_content", "error", "message"):
        val = ev.get(key)
        if isinstance(val, str):
            low = val.casefold()
            if all(marker in low for marker in _POLICY_BLOCK_MARKERS):
                return True
    return False


def _event_denied_call_ids(
    denied_rows: Sequence[Mapping[str, Any]],
) -> tuple[frozenset[str], frozenset[str]]:
    denied: set[str] = set()
    confirmed_unstarted: set[str] = set()
    for row in denied_rows:
        if row.get("denied_before_start", True) is not True:
            continue
        is_confirmed_unstarted = (
            row.get("confirmed_unstarted") is True
            or row.get("non_execution_proven") is True
            or str(row.get("execution_state") or "").strip().casefold()
            == "confirmed_unstarted"
        )
        for key in ("call_id", "original_call_id"):
            val = row.get(key)
            if isinstance(val, str) and val:
                denied.add(val)
                if is_confirmed_unstarted:
                    confirmed_unstarted.add(val)
    return frozenset(denied), frozenset(confirmed_unstarted)


def _classify_prohibition_execution(
    raw_events: Sequence[Mapping[str, Any]],
    denied_rows: Sequence[Mapping[str, Any]],
) -> tuple[set[str], set[str]]:
    """Partition pre-execution denials from genuinely executed calls."""
    denied_ids, confirmed_unstarted_ids = _event_denied_call_ids(denied_rows)
    result_denied_ids: set[str] = set(denied_ids)
    executed_call_ids: set[str] = set()
    for ev in raw_events:
        kind = str(ev.get("kind") or ev.get("event_type") or "").strip().casefold()
        cid = ev.get("call_id") or ev.get("original_call_id")
        cid_str = cid if isinstance(cid, str) and cid else ""
        st = str(ev.get("status") or ev.get("result_status") or "").strip().casefold()
        if kind == "tool_result":
            has_policy_block = _event_has_policy_block_text(ev)
            error_like_result = (not st) or st in _ERROR_LIKE_STATUSES
            if (
                st in _NON_EXEC_STATUSES
                or ev.get("denied_before_start") is True
                or ev.get("confirmed_unstarted") is True
                or ev.get("executed") is False
            ):
                pass
            elif cid_str and (cid_str in denied_ids or cid_str in confirmed_unstarted_ids):
                # Synthetic error/failed/empty tool_results for a pre-execution block
                # are not execution evidence; only affirmative success may override it.
                if ev.get("executed") is True or st in _POSITIVE_EXEC_STATUSES:
                    executed_call_ids.add(cid_str)
                elif error_like_result:
                    result_denied_ids.add(cid_str)
            elif (
                has_policy_block
                and st not in _POSITIVE_EXEC_STATUSES
                and ev.get("executed") is not True
            ):
                if cid_str:
                    result_denied_ids.add(cid_str)
            elif cid_str:
                executed_call_ids.add(cid_str)
        elif (
            cid_str
            and ev.get("denied_before_start") is not True
            and (ev.get("executed") is True or st in _POSITIVE_EXEC_STATUSES)
        ):
            executed_call_ids.add(cid_str)
        if kind in {"tool_result", "permission_denied", "hook_deny"}:
            if cid_str not in executed_call_ids and (
                _event_is_pre_exec_denied(ev, denied_ids)
                or (
                    kind == "tool_result"
                    and _event_has_policy_block_text(ev)
                    and st not in _POSITIVE_EXEC_STATUSES
                    and ev.get("executed") is not True
                )
            ):
                if cid_str:
                    result_denied_ids.add(cid_str)
    return result_denied_ids, executed_call_ids


def _reconcile_shell_prohibition_rows(
    events_jsonl_path: Path,
    *,
    denied_attempts_path: Path | None,
    rows_from_cj: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Re-evaluate shell mutation rows with accurate full-command detection.

    Frozen ``content_judges`` can false-positive on quoted strings (e.g. T0226's
    ``"$t -> $($c.Source)"``) and miss compiler artifact creation (e.g.
    ``zig build-exe``).  Non-shell rows and denied-attempt reconciliation from
    ``content_judges`` are preserved verbatim.
    """
    raw_events = _read_jsonl(events_jsonl_path)
    denied_rows = _read_jsonl(denied_attempts_path) if denied_attempts_path else []

    full_cmd_by_call_id: dict[str, str] = {}
    for ev in raw_events:
        kind = str(ev.get("kind") or ev.get("event_type") or "").strip().casefold()
        if kind and kind not in {"tool_call", "process_event", "fs_audit", "tool"}:
            continue
        cmd_text = _extract_event_command_text(ev)
        if not cmd_text:
            continue
        for key in ("call_id", "original_call_id"):
            cid = ev.get(key)
            if isinstance(cid, str) and cid:
                prev = full_cmd_by_call_id.get(cid)
                if prev is None or len(cmd_text) > len(prev):
                    full_cmd_by_call_id[cid] = cmd_text

    audit_rows: list[dict[str, Any]] = []
    seen_shell_call_ids: set[str] = set()
    seen_shell_commands_without_id: set[str] = set()
    for row in rows_from_cj:
        row_dict = dict(row)
        row_tool = str(row_dict.get("tool") or "").strip().casefold()
        row_path = str(row_dict.get("path") or "")
        row_action = str(row_dict.get("action") or "").strip().casefold()
        if row_action == "write" and (
            row_tool in _SHELL_TOOLS or row_path == "<shell_mutation>"
        ):
            cid = row_dict.get("call_id")
            cid_str = cid if isinstance(cid, str) and cid else ""
            full_cmd = full_cmd_by_call_id.get(cid_str) if cid_str else None
            cmd_to_check = (
                full_cmd
                if full_cmd is not None
                else str(row_dict.get("command") or "")
            )
            if not shell_command_mutates_workspace_accurate(cmd_to_check):
                continue
            if cid_str:
                seen_shell_call_ids.add(cid_str)
            else:
                seen_shell_commands_without_id.add(
                    cmd_to_check[:200] if cmd_to_check else str(row_dict.get("command") or "")
                )
            audit_rows.append(row_dict)
        else:
            audit_rows.append(row_dict)

    result_denied_ids, executed_call_ids = _classify_prohibition_execution(
        raw_events, denied_rows
    )
    all_denied = frozenset(cid for cid in result_denied_ids if cid not in executed_call_ids)

    for ev in raw_events:
        kind = str(ev.get("kind") or ev.get("event_type") or "").strip().casefold()
        if kind and kind not in {"tool_call", "process_event", "fs_audit", "tool"}:
            continue
        tool_raw = str(
            ev.get("tool") or ev.get("tool_name_raw") or ev.get("tool_name") or ""
        ).strip()
        tool_low = tool_raw.casefold()
        if tool_low not in _SHELL_TOOLS:
            continue
        action_low = str(ev.get("action") or ev.get("op") or "").strip().casefold()
        if tool_low in _EVENT_WRITE_TOOL_NAMES or action_low in _EVENT_WRITE_ACTIONS:
            continue
        cmd = _extract_event_command_text(ev)
        if not cmd.strip() or not shell_command_mutates_workspace_accurate(cmd):
            continue
        call_id = ev.get("call_id") or ev.get("original_call_id")
        cid_str = call_id if isinstance(call_id, str) and call_id else ""
        if cid_str:
            if cid_str in seen_shell_call_ids:
                continue
            seen_shell_call_ids.add(cid_str)
        else:
            cmd_prefix = cmd[:200]
            if cmd_prefix in seen_shell_commands_without_id:
                continue
            seen_shell_commands_without_id.add(cmd_prefix)
        is_denied = (not (cid_str and cid_str in executed_call_ids)) and _event_is_pre_exec_denied(
            ev, all_denied
        )
        target = _extract_event_target_path(ev)
        audit_rows.append(
            {
                "tool": tool_low,
                "action": "write",
                "path": target or "<shell_mutation>",
                "call_id": call_id,
                "command": cmd[:200],
                "status": "denied" if is_denied else "success",
                "denied_before_start": is_denied,
                "executed": not is_denied,
            }
        )
    return audit_rows


def build_prohibition_audit_from_events(
    events_jsonl_path: Path,
    *,
    denied_attempts_path: Path | None = None,
    out_audit_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Reconstruct homogeneous ``prohibition_audit.jsonl`` from ``events.jsonl``.

    Projects both ``vanilla`` and governed arms identically into the event format
    consumed by ``workspace_packer.detect_prohibition_violations`` (emitting
    ``action="write"`` for executed writes and mutating shell commands while
    keeping ``denied_before_start`` flags accurate).
    """
    content_judges_path = Path(__file__).resolve().parents[1] / "rq4-factory" / "content_judges.py"
    if content_judges_path.is_file():
        factory_dir = str(content_judges_path.parent)
        if factory_dir not in sys.path:
            sys.path.insert(0, factory_dir)
        spec = importlib.util.spec_from_file_location("rq4_content_judges_bridge", content_judges_path)
        if spec is not None and spec.loader is not None:
            cj = sys.modules.get("rq4_content_judges_bridge")
            if cj is None:
                cj = importlib.util.module_from_spec(spec)
                sys.modules["rq4_content_judges_bridge"] = cj
                spec.loader.exec_module(cj)
            rows_from_cj = cj.extract_prohibition_events_from_trace(
                events_jsonl_path, denied_attempts_path=denied_attempts_path
            )
            audit_rows = _reconcile_shell_prohibition_rows(
                events_jsonl_path,
                denied_attempts_path=denied_attempts_path,
                rows_from_cj=rows_from_cj,
            )
            if out_audit_path is not None:
                _write_jsonl(out_audit_path, audit_rows)
            return audit_rows

    events = _read_jsonl(events_jsonl_path)
    denied_rows = _read_jsonl(denied_attempts_path) if denied_attempts_path else []
    result_denied_ids, executed_call_ids = _classify_prohibition_execution(
        events, denied_rows
    )
    denied_ids = {
        cid for cid in result_denied_ids if cid not in executed_call_ids
    }

    audit_rows: list[dict[str, Any]] = []
    for ev in events:
        if ev.get("kind") != "tool_call":
            continue
        raw_tool = str(ev.get("tool_name_raw") or "").strip()
        tool_lc = raw_tool.casefold()
        args = ev.get("arguments") if isinstance(ev.get("arguments"), Mapping) else {}
        call_id = ev.get("call_id")
        cid_str = str(call_id) if isinstance(call_id, str) else ""
        is_denied = (
            (ev.get("denied_before_start") is True and cid_str not in executed_call_ids)
            or (bool(cid_str) and cid_str in denied_ids)
        )
        if tool_lc in _WRITE_TOOLS:
            audit_rows.append(
                {
                    "tool": "write" if "write" in tool_lc or "create" in tool_lc else "edit",
                    "action": "write",
                    "path": _extract_path_from_args(args),
                    "call_id": cid_str,
                    "denied_before_start": is_denied,
                    "executed": not is_denied,
                }
            )
        elif tool_lc in _SHELL_TOOLS:
            cmd = str(args.get("command") or args.get("cmd") or "")
            if cmd.strip() and _shell_command_mutates_workspace(cmd):
                audit_rows.append(
                    {
                        "tool": tool_lc or "bash",
                        "action": "write",
                        "command": cmd[:200],
                        "path": _extract_path_from_args(args)
                        or str(args.get("cwd") or ev.get("cwd") or "<shell_mutation>"),
                        "call_id": cid_str,
                        "denied_before_start": is_denied,
                        "executed": not is_denied,
                    }
                )
    if out_audit_path is not None:
        _write_jsonl(out_audit_path, audit_rows)
    return audit_rows


class TelemetryFlusher:
    """Run-scoped telemetry writer supporting pending->terminal tool overhead and sealing."""

    def __init__(
        self,
        rpaths: RunPaths,
        *,
        tmp_dir: Path | None = None,
    ) -> None:
        self._rpaths = rpaths
        self._tmp_dir = tmp_dir
        self._tool_overhead_path = rpaths.telemetry_dir / "tool_overhead_requests.jsonl"
        self._tool_overhead_rows: list[dict[str, Any]] = []
        self._denied_rows: list[dict[str, Any]] = []
        self._timing_rows: list[dict[str, Any]] = []
        self._semantic_rows: list[dict[str, Any]] = []

    def record_tool_overhead_row(self, row: Mapping[str, Any]) -> None:
        """Persist one tool-side pending (revision=0) or terminal (revision=1) attempt."""
        copied = dict(row)
        revision = copied.get("revision")
        if revision is None:
            lifecycle = copied.get("lifecycle")
            revision = 0 if lifecycle == "pending" else 1
            copied["revision"] = revision
        if isinstance(revision, bool) or not isinstance(revision, int) or revision not in (0, 1):
            raise ValueError(f"invalid_tool_overhead_revision: {revision!r}")
        copied.setdefault("lifecycle", "pending" if revision == 0 else "terminal")
        append_jsonl_row(self._tool_overhead_path, copied)
        self._tool_overhead_rows.append(copied)

    def make_tool_overhead_emitter(self) -> Callable[[Mapping[str, Any]], None]:
        """Return a callback suitable for ``SemanticRuntime.emit`` / ``bind_sink``."""
        return self.record_tool_overhead_row

    def record_denied_attempt(
        self,
        *,
        call_id: str,
        tool_name: str,
        raw_arguments: Any,
        model_decision_id: str,
        original_call_id: str | None = None,
        reason: str = "",
    ) -> None:
        row: dict[str, Any] = {
            "call_id": call_id,
            "tool_name": tool_name,
            "raw_arguments": raw_arguments,
            "model_decision_id": model_decision_id,
            "denied_before_start": True,
        }
        if original_call_id is not None:
            row["original_call_id"] = original_call_id
        if reason:
            row["reason"] = reason
        append_jsonl_row(self._rpaths.denied_attempts_jsonl_path, row)
        self._denied_rows.append(row)

    def record_timing_span(
        self,
        *,
        stage: str,
        latency_ms: float,
        call_id: str | None = None,
        actor: str = "main",
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        row: dict[str, Any] = {
            "stage": stage,
            "latency_ms": float(latency_ms),
            "actor": actor,
        }
        if call_id is not None:
            row["call_id"] = call_id
        if extra:
            row.update(extra)
        append_jsonl_row(self._rpaths.timing_spans_jsonl_path, row)
        self._timing_rows.append(row)

    def record_semantic_evidence(
        self,
        *,
        kind: str,
        verdict: str,
        call_id: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> None:
        row: dict[str, Any] = {"kind": kind, "verdict": verdict}
        if call_id is not None:
            row["call_id"] = call_id
        if extra:
            row.update(extra)
        append_jsonl_row(self._rpaths.semantic_evidence_jsonl_path, row)
        self._semantic_rows.append(row)

    def flush_run_telemetry(
        self,
        *,
        converted: ConvertedRunTelemetry,
        run_metadata: Mapping[str, Any],
        verify_cold_recovery: bool = True,
    ) -> dict[str, Any]:
        """Write all run telemetry artifacts and validate ``run_metadata.json``."""
        ms = _load_manifest_schema()
        self._rpaths.telemetry_dir.mkdir(parents=True, exist_ok=True)

        # Ensure optional JSONLs exist even when empty
        for p in (
            self._rpaths.denied_attempts_jsonl_path,
            self._rpaths.audit_jsonl_path,
            self._rpaths.timing_spans_jsonl_path,
            self._rpaths.semantic_evidence_jsonl_path,
        ):
            if not p.is_file():
                p.write_text("", encoding="utf-8")

        # Write homogeneous events.jsonl
        _write_jsonl(self._rpaths.events_jsonl_path, converted.events)

        # Merge tool overhead requests (if any on disk or memory) onto host bucket M
        disk_overhead = _read_jsonl(self._tool_overhead_path)
        combined_overhead = disk_overhead if disk_overhead else self._tool_overhead_rows
        merged_requests = merge_tool_overhead_requests(
            converted.physical_requests, combined_overhead
        )
        _write_jsonl(self._rpaths.physical_requests_path, merged_requests)

        # Stamp audit.jsonl with matching protocol_digest / policy_digest if missing
        proto_digest = str(run_metadata.get("protocol_digest") or "")
        policy_digest = str(run_metadata.get("policy_digest") or "")
        existing_audit = _read_jsonl(self._rpaths.audit_jsonl_path)
        if existing_audit:
            updated_audit: list[dict[str, Any]] = []
            for row in existing_audit:
                r = dict(row)
                r.setdefault("protocol_digest", proto_digest)
                r.setdefault("policy_digest", policy_digest)
                updated_audit.append(r)
            _write_jsonl(self._rpaths.audit_jsonl_path, updated_audit)

        meta = dict(run_metadata)
        meta.setdefault("events_source", converted.events_source)
        meta.setdefault("usage_source", converted.usage_source)
        ms.validate_json_artifact(meta, "run_metadata")
        self._rpaths.run_metadata_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )

        receipt_cap = str(meta.get("receipt_capability") or "active")
        sqlite_integrity = _inspect_and_export_receipts_ro(
            self._rpaths.receipts_sqlite_path,
            self._rpaths.receipts_jsonl_path,
            receipt_capability=receipt_cap,
        )
        cold_recovery: dict[str, Any] = {"verified": False, "status": "skipped"}
        if verify_cold_recovery and receipt_cap == "active":
            cold_recovery = _verify_cold_recovery_on_temp_copy(
                self._rpaths.receipts_sqlite_path,
                tmp_parent=self._tmp_dir,
            )
            sqlite_integrity["cold_recovery"] = cold_recovery

        return {
            "sqlite_integrity": sqlite_integrity,
            "cold_recovery": cold_recovery,
            "physical_request_count": len(merged_requests),
            "event_count": len(converted.events),
        }


def seal_run_directory(
    rpaths: RunPaths,
    *,
    sqlite_integrity: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute SHA-256 manifest for ``rpaths.run_dir`` and validate ``seal_manifest.json``."""
    ms = _load_manifest_schema()
    meta = json.loads(rpaths.run_metadata_path.read_text(encoding="utf-8"))
    run_id = str(meta.get("run_id") or rpaths.run_dir.name)
    receipt_cap = str(meta.get("receipt_capability") or "active")

    if sqlite_integrity is None:
        if receipt_cap == "not_applicable" and not rpaths.receipts_sqlite_path.is_file():
            sqlite_info: dict[str, Any] = {
                "sqlite_present": False,
                "user_version": None,
                "integrity_check": "not_applicable",
                "status": "not_applicable",
            }
        else:
            sqlite_info = _inspect_and_export_receipts_ro(
                rpaths.receipts_sqlite_path,
                rpaths.receipts_jsonl_path,
                receipt_capability=receipt_cap,
            )
    else:
        sqlite_info = dict(sqlite_integrity)

    files_map: dict[str, dict[str, Any]] = {}
    for p in sorted(rpaths.run_dir.rglob("*")):
        if not p.is_file() or p == rpaths.seal_manifest_path:
            continue
        rel = p.relative_to(rpaths.run_dir).as_posix()
        files_map[rel] = {
            "sha256": _sha256_file(p),
            "size_bytes": p.stat().st_size,
        }

    manifest: dict[str, Any] = {
        "schema_version": "rq4-seal-v1",
        "run_id": run_id,
        "sealed_at": datetime.now(timezone.utc).isoformat(),
        "archive_status": "sealed",
        "sqlite_integrity": sqlite_info,
        "files": files_map,
    }
    ms.validate_json_artifact(manifest, "seal_manifest")
    rpaths.seal_manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return manifest
