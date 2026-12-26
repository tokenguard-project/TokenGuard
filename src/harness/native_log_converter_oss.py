"""OpenCode V2.1.2 & DSH 0.2.3-alpha.3 native log converters (S1-03).

OpenCode conversion strictly rejects any global ``opencode.db`` / SQLite file
and consumes only run-isolated stdout NDJSON plus session export JSONs.
DSH conversion uses persisted ``<DSH_HOME>/sessions/<project>/<session>/*.jsonl(.zstd)``
logs as the authoritative primary source and cross-checks ``--profile headless
--json`` stdout.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.engine.modeling.metrics.rq4_accounting import UsageRole
from src.harness.native_log_converter import (
    ConvertedRunTelemetry,
    apply_denied_attempts,
    build_event_row,
    build_physical_request_row,
    non_neg_int,
    parse_json_arguments,
    read_ndjson_records,
)

__all__ = [
    "convert_dsh_native_logs",
    "convert_opencode_native_logs",
]

_WINDOWS_FALLBACK_NODE = Path(r"D:\node.exe")


def _resolve_node_exe() -> str:
    """Resolve the Node.js executable dynamically across platforms."""
    env_node = os.environ.get("NODE_EXE", "").strip()
    if env_node:
        env_path = Path(env_node)
        if env_path.is_file():
            return str(env_path)
        resolved_env = shutil.which(env_node)
        if resolved_env:
            return resolved_env
    which_node = shutil.which("node")
    if which_node:
        return which_node
    if os.name == "nt" and _WINDOWS_FALLBACK_NODE.is_file():
        return str(_WINDOWS_FALLBACK_NODE)
    return ""


def _non_blank(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _reject_opencode_db(path: Path) -> None:
    name = path.name.casefold()
    if name == "opencode.db" or name.endswith((".db", ".sqlite", ".sqlite3")):
        raise ValueError(f"opencode_db_forbidden: {path}")


def _opencode_role(
    *,
    session_id: str,
    parent_id: str | None,
    root_session_id: str,
    title_flag: bool = False,
    compaction_flag: bool = False,
) -> tuple[str, UsageRole]:
    if compaction_flag:
        return "compaction", UsageRole.COMPACTION
    if title_flag:
        return "title", UsageRole.TITLE
    if parent_id is not None or (root_session_id and session_id != root_session_id):
        return session_id, UsageRole.SUBAGENT
    return "main", UsageRole.MAIN_AGENT


def _opencode_usage_from_tokens(
    tokens: Mapping[str, Any],
) -> tuple[int | None, int | None, int | None, int | None, bool]:
    in_tok = non_neg_int(tokens.get("input"))
    out_raw = non_neg_int(tokens.get("output"))
    reason_raw = non_neg_int(tokens.get("reasoning"))
    if out_raw is not None and reason_raw is not None:
        out_tok: int | None = out_raw + reason_raw
    else:
        out_tok = out_raw
    cache = tokens.get("cache") if isinstance(tokens.get("cache"), Mapping) else {}
    read_tok = non_neg_int(cache.get("read"))
    write_tok = non_neg_int(cache.get("write"))
    write_applicable = write_tok is not None
    return in_tok, read_tok, write_tok, out_tok, write_applicable


def convert_opencode_native_logs(
    *,
    run_id: str,
    model_revision: str,
    price_version: str,
    stdout_json_path: Path | None = None,
    session_export_paths: Sequence[Path] = (),
    denied_attempts: Sequence[Mapping[str, Any]] = (),
    initial_prompt: str | None = None,
    default_cwd: str | None = None,
    timed_out: bool = False,
) -> ConvertedRunTelemetry:
    """Convert OpenCode stdout JSON + session exports without touching ``opencode.db``."""
    warnings: list[str] = []
    if stdout_json_path is not None:
        _reject_opencode_db(stdout_json_path)
    for p in session_export_paths:
        _reject_opencode_db(p)

    eff_default_cwd = _non_blank(default_cwd)
    root_session_id = ""
    parent_by_session: dict[str, str | None] = {}
    events: list[dict[str, Any]] = []
    # Deduplicate tool part.id transitions while preserving encounter timeline
    tool_parts: dict[str, dict[str, Any]] = {}
    stdout_timeline: list[tuple[str, Any]] = []
    seen_stdout_turns: dict[tuple[str, str], int] = {}
    seen_call_ids: set[str] = set()
    # Deduplicate physical attempts by (sessionID, messageID)
    attempts: dict[tuple[str, str], dict[str, Any]] = {}
    attempt_order: list[tuple[str, str]] = []
    final_response_text = ""
    order_seq = 0

    def _next_seq() -> int:
        nonlocal order_seq
        order_seq += 1
        return order_seq

    def _append_opencode_tool_events(
        *,
        eff_sid: str,
        actor: str,
        call_id: str,
        tool_name: str,
        tool_input: Any,
        status: str,
        output: Any,
        error: Any,
        lineno: int,
        truncated: bool = False,
        cwd: str | None = None,
    ) -> None:
        if call_id in seen_call_ids:
            return
        seen_call_ids.add(call_id)
        args_d, args_raw, arg_status = parse_json_arguments(tool_input)
        use_cwd = cwd or eff_default_cwd
        events.append(
            build_event_row(
                event_id=f"oc-tc-{call_id}",
                trace_id=eff_sid,
                seq_major=_next_seq(),
                kind="tool_call",
                host="opencode",
                actor=actor,
                native_line=lineno,
                role="assistant",
                origin="assistant",
                call_id=call_id,
                tool_name_raw=tool_name,
                arguments=args_d,
                arguments_raw=args_raw,
                argument_status=arg_status,
                cwd=use_cwd,
            )
        )
        if status in {"completed", "error"}:
            is_err = status == "error"
            out_txt = str(error if is_err and error is not None else (output or ""))
            events.append(
                build_event_row(
                    event_id=f"oc-tr-{call_id}",
                    trace_id=eff_sid,
                    seq_major=_next_seq(),
                    kind="tool_result",
                    host="opencode",
                    actor=actor,
                    native_line=lineno,
                    role="tool",
                    origin="tool",
                    content=out_txt,
                    pre_compression_content=out_txt,
                    call_id=call_id,
                    status="error" if is_err else "success",
                    result_status=(
                        "error"
                        if is_err
                        else ("truncated" if truncated else "complete")
                    ),
                    cwd=use_cwd,
                )
            )

    # 0. Preload isolated session export JSONs so parent links & chronological user prompts are known
    export_docs: list[dict[str, Any]] = []
    export_msg_index_by_sid: dict[str, dict[str, int]] = {}
    for epath in session_export_paths:
        if not epath.is_file():
            warnings.append(f"opencode_missing_export_file:{epath.name}")
            continue
        try:
            doc = json.loads(epath.read_text(encoding="utf-8", errors="replace"))
        except json.JSONDecodeError:
            warnings.append(f"json_decode:{epath.name}")
            continue
        if not isinstance(doc, Mapping):
            continue
        info = doc.get("info") if isinstance(doc.get("info"), Mapping) else {}
        exp_sid = _non_blank(info.get("id")) or ""
        parent_id = _non_blank(info.get("parentID"))
        if exp_sid:
            parent_by_session[exp_sid] = parent_id
            if not root_session_id and parent_id is None:
                root_session_id = exp_sid
        messages = doc.get("messages")
        msg_idx_map: dict[str, int] = {}
        if isinstance(messages, list):
            for msg_idx, entry in enumerate(messages, start=1):
                if not isinstance(entry, Mapping):
                    continue
                minfo = entry.get("info") if isinstance(entry.get("info"), Mapping) else entry
                mid = _non_blank(minfo.get("id")) or f"exp-{msg_idx}"
                msg_idx_map[mid] = msg_idx
        if exp_sid:
            export_msg_index_by_sid[exp_sid] = msg_idx_map
        export_docs.append(
            {
                "exp_sid": exp_sid,
                "parent_id": parent_id,
                "messages": messages if isinstance(messages, list) else [],
            }
        )

    # 1. Read stdout JSON events
    if stdout_json_path is not None:
        for lineno, row in read_ndjson_records(stdout_json_path, warnings):
            etype = _non_blank(row.get("type"))
            sid = _non_blank(row.get("sessionID")) or _non_blank(row.get("session_id"))
            if sid and not root_session_id:
                root_session_id = sid
            part = row.get("part") if isinstance(row.get("part"), Mapping) else {}
            mid = (
                _non_blank(row.get("messageID"))
                or _non_blank(row.get("message_id"))
                or _non_blank(part.get("messageID"))
                or _non_blank(part.get("message_id"))
                or ""
            )

            eff_sid_row = sid or root_session_id or run_id
            if etype in {"step_start", "step-start", "tool_use", "text"} and mid:
                seen_stdout_turns.setdefault((eff_sid_row, mid), lineno)

            if etype == "tool_use" and isinstance(part, Mapping):
                pid = _non_blank(part.get("id")) or _non_blank(part.get("callID")) or f"part-{lineno}"
                cid = _non_blank(part.get("callID")) or pid
                state = part.get("state") if isinstance(part.get("state"), Mapping) else {}
                status = _non_blank(state.get("status")) or "pending"
                tname = _non_blank(part.get("tool")) or "unknown"
                if pid not in tool_parts:
                    stdout_timeline.append(("tool_part", pid))
                tool_parts[pid] = {
                    "session_id": eff_sid_row,
                    "message_id": mid,
                    "call_id": cid,
                    "tool": tname,
                    "status": status,
                    "input": state.get("input"),
                    "output": state.get("output"),
                    "error": state.get("error"),
                    "truncated": bool(state.get("truncated") is True),
                    "lineno": lineno,
                }
            elif etype == "text" and isinstance(part, Mapping):
                txt = part.get("text")
                if isinstance(txt, str) and txt.strip():
                    stdout_timeline.append(
                        (
                            "text",
                            {
                                "eff_sid": eff_sid_row,
                                "mid": mid,
                                "lineno": lineno,
                                "txt": txt,
                            },
                        )
                    )
            elif etype in {"step_finish", "step-finish"} and isinstance(part, Mapping):
                tokens = part.get("tokens") if isinstance(part.get("tokens"), Mapping) else {}
                key = (eff_sid_row, mid or f"step-{lineno}")
                if key not in attempts:
                    attempt_order.append(key)
                attempts[key] = {
                    "session_id": eff_sid_row,
                    "message_id": key[1],
                    "tokens": dict(tokens),
                    "model": _non_blank(part.get("modelID")) or model_revision,
                    "parent_id": parent_by_session.get(eff_sid_row),
                    "compaction": bool(part.get("compaction") is True),
                    "title": bool(part.get("title") is True),
                }

    # Pre-build user messages from exports grouped by session so root prompts precede root tools chronologically
    export_user_entries: list[tuple[int, int, str, str, str, dict[str, Any]]] = []
    export_other_rows: list[tuple[str, str | None, int, dict[str, Any]]] = []
    for doc_entry in export_docs:
        exp_sid = doc_entry["exp_sid"] or root_session_id or run_id
        parent_id = doc_entry["parent_id"]
        for msg_idx, entry in enumerate(doc_entry["messages"], start=1):
            if not isinstance(entry, Mapping):
                continue
            minfo = entry.get("info") if isinstance(entry.get("info"), Mapping) else entry
            mrole = _non_blank(minfo.get("role")) or _non_blank(entry.get("type"))
            if mrole not in {"user", "assistant"}:
                continue
            mid = _non_blank(minfo.get("id")) or f"exp-{msg_idx}"
            msid = _non_blank(minfo.get("sessionID")) or exp_sid
            parts = (
                entry.get("parts")
                if isinstance(entry.get("parts"), list)
                else (entry.get("content") if isinstance(entry.get("content"), list) else None)
            )
            if mrole == "user":
                text_bits: list[str] = []
                if isinstance(parts, list):
                    text_bits = [
                        p.get("text")
                        for p in parts
                        if isinstance(p, Mapping)
                        and p.get("type") == "text"
                        and isinstance(p.get("text"), str)
                    ]
                elif isinstance(entry.get("text"), str):
                    text_bits = [entry["text"]]
                joined = "\n".join(t for t in text_bits if t).strip()
                if joined:
                    actor, _u_role = _opencode_role(
                        session_id=msid,
                        parent_id=parent_id,
                        root_session_id=root_session_id,
                    )
                    ev_row = build_event_row(
                        event_id=f"oc-usr-{msid}-{mid}",
                        trace_id=msid,
                        seq_major=msg_idx,
                        kind="message",
                        host="opencode",
                        actor=actor,
                        native_line=msg_idx,
                        role="user",
                        origin="human",
                        content=joined,
                        pre_compression_content=joined,
                        cwd=eff_default_cwd,
                    )
                    is_root_sess = parent_id is None and (not root_session_id or msid == root_session_id)
                    export_user_entries.append(
                        (0 if is_root_sess else 1, msg_idx, msid, mid, joined, ev_row)
                    )
            elif mrole == "assistant":
                export_other_rows.append((exp_sid, parent_id, msg_idx, dict(entry)))

    # Emit root session user messages chronologically before root stdout items, falling back to initial_prompt
    emitted_user_ids: set[str] = set()
    root_users = [u for u in export_user_entries if u[0] == 0]
    root_msg_map = export_msg_index_by_sid.get(root_session_id, {})
    if root_users and not stdout_timeline:
        for _r, _midx, _msid, _mid, _txt, ev_row in root_users:
            if ev_row["event_id"] not in emitted_user_ids:
                emitted_user_ids.add(ev_row["event_id"])
                ev_row["order_key"] = [_next_seq(), 0]
                events.append(ev_row)
    elif stdout_timeline:
        pending_root_users = list(root_users)
        if not pending_root_users and isinstance(initial_prompt, str) and initial_prompt.strip():
            eff_root = root_session_id or run_id
            events.append(
                build_event_row(
                    event_id=f"oc-usr-{eff_root}-initial",
                    trace_id=eff_root,
                    seq_major=_next_seq(),
                    kind="message",
                    host="opencode",
                    actor="main",
                    native_line=0,
                    role="user",
                    origin="human",
                    content=initial_prompt,
                    pre_compression_content=initial_prompt,
                    cwd=eff_default_cwd,
                )
            )
            emitted_user_ids.add(f"oc-usr-{eff_root}-initial")

        for item_kind, item_payload in stdout_timeline:
            cur_mid = (
                tool_parts[item_payload]["message_id"]
                if item_kind == "tool_part"
                else item_payload["mid"]
            )
            cur_sid = (
                tool_parts[item_payload]["session_id"]
                if item_kind == "tool_part"
                else item_payload["eff_sid"]
            )
            anchor_idx = export_msg_index_by_sid.get(cur_sid, root_msg_map).get(cur_mid)
            while pending_root_users:
                _r, u_midx, _u_sid, _u_mid, _u_txt, ev_row = pending_root_users[0]
                if anchor_idx is None or u_midx < anchor_idx:
                    pending_root_users.pop(0)
                    if ev_row["event_id"] not in emitted_user_ids:
                        emitted_user_ids.add(ev_row["event_id"])
                        ev_row["order_key"] = [_next_seq(), 0]
                        events.append(ev_row)
                else:
                    break

            if item_kind == "tool_part":
                tp = tool_parts[item_payload]
                eff_sid = tp["session_id"]
                actor, _role = _opencode_role(
                    session_id=eff_sid,
                    parent_id=parent_by_session.get(eff_sid),
                    root_session_id=root_session_id,
                )
                _append_opencode_tool_events(
                    eff_sid=eff_sid,
                    actor=actor,
                    call_id=tp["call_id"],
                    tool_name=tp["tool"],
                    tool_input=tp["input"],
                    status=tp["status"],
                    output=tp["output"],
                    error=tp["error"],
                    lineno=tp["lineno"],
                    truncated=bool(tp.get("truncated")),
                    cwd=eff_default_cwd,
                )
            else:
                eff_sid = item_payload["eff_sid"]
                txt = item_payload["txt"]
                mid = item_payload["mid"]
                lineno = item_payload["lineno"]
                actor, role = _opencode_role(
                    session_id=eff_sid,
                    parent_id=parent_by_session.get(eff_sid),
                    root_session_id=root_session_id,
                )
                events.append(
                    build_event_row(
                        event_id=f"oc-txt-{eff_sid}-{mid or _next_seq()}",
                        trace_id=eff_sid,
                        seq_major=_next_seq(),
                        kind="message",
                        host="opencode",
                        actor=actor,
                        native_line=lineno,
                        role="assistant",
                        origin="assistant" if role == UsageRole.MAIN_AGENT else "subagent",
                        content=txt,
                        pre_compression_content=txt,
                        visible_text=txt,
                        cwd=eff_default_cwd,
                    )
                )
                if role == UsageRole.MAIN_AGENT:
                    final_response_text = txt.strip()
        for _r, _midx, _msid, _mid, _txt, ev_row in pending_root_users:
            if ev_row["event_id"] not in emitted_user_ids:
                emitted_user_ids.add(ev_row["event_id"])
                ev_row["order_key"] = [_next_seq(), 0]
                events.append(ev_row)

    for _r, _midx, _msid, _mid, _txt, ev_row in export_user_entries:
        if ev_row["event_id"] not in emitted_user_ids:
            emitted_user_ids.add(ev_row["event_id"])
            ev_row["order_key"] = [_next_seq(), 0]
            events.append(ev_row)

    for exp_sid, parent_id, msg_idx, entry in export_other_rows:
        minfo = entry.get("info") if isinstance(entry.get("info"), Mapping) else entry
        mid = _non_blank(minfo.get("id")) or f"exp-{msg_idx}"
        msid = _non_blank(minfo.get("sessionID")) or exp_sid
        parts = (
            entry.get("parts")
            if isinstance(entry.get("parts"), list)
            else (entry.get("content") if isinstance(entry.get("content"), list) else None)
        )
        tokens = minfo.get("tokens") if isinstance(minfo.get("tokens"), Mapping) else {}
        raw_model_obj = minfo.get("model")
        exp_model = _non_blank(minfo.get("modelID"))
        if exp_model is None and isinstance(raw_model_obj, Mapping):
            prov = _non_blank(raw_model_obj.get("providerID"))
            mod_id = _non_blank(raw_model_obj.get("id"))
            if prov and mod_id:
                exp_model = f"{prov}/{mod_id}"
            elif mod_id:
                exp_model = mod_id
        key = (msid, mid)
        if tokens and key not in attempts:
            attempt_order.append(key)
            attempts[key] = {
                "session_id": msid,
                "message_id": mid,
                "tokens": dict(tokens),
                "model": exp_model or model_revision,
                "parent_id": parent_id,
                "compaction": bool(minfo.get("summary") is True),
                "title": False,
            }
        if isinstance(parts, list):
            actor, role = _opencode_role(
                session_id=msid,
                parent_id=parent_id,
                root_session_id=root_session_id,
            )
            for part in parts:
                if not isinstance(part, Mapping):
                    continue
                if part.get("type") in {"tool", "tool_use"}:
                    cid = (
                        _non_blank(part.get("callID"))
                        or _non_blank(part.get("id"))
                        or f"exp-{msid}-{mid}"
                    )
                    state = (
                        part.get("state")
                        if isinstance(part.get("state"), Mapping)
                        else {}
                    )
                    _append_opencode_tool_events(
                        eff_sid=msid,
                        actor=actor,
                        call_id=cid,
                        tool_name=(
                            _non_blank(part.get("tool"))
                            or _non_blank(part.get("name"))
                            or "unknown"
                        ),
                        tool_input=state.get("input"),
                        status=_non_blank(state.get("status")) or "pending",
                        output=(
                            state.get("output")
                            if state.get("output") is not None
                            else state.get("content")
                        ),
                        error=state.get("error"),
                        lineno=msg_idx,
                        truncated=bool(state.get("truncated") is True),
                        cwd=eff_default_cwd,
                    )
            if not any(
                ev.get("event_id") == f"oc-txt-{msid}-{mid}" for ev in events
            ):
                text_bits = [
                    p.get("text")
                    for p in parts
                    if isinstance(p, Mapping)
                    and p.get("type") == "text"
                    and isinstance(p.get("text"), str)
                ]
                joined = "\n".join(t for t in text_bits if t).strip()
                if joined:
                    events.append(
                        build_event_row(
                            event_id=f"oc-txt-{msid}-{mid}",
                            trace_id=msid,
                            seq_major=_next_seq(),
                            kind="message",
                            host="opencode",
                            actor=actor,
                            native_line=msg_idx,
                            role="assistant",
                            origin="assistant" if role == UsageRole.MAIN_AGENT else "subagent",
                            content=joined,
                            pre_compression_content=joined,
                            visible_text=joined,
                            cwd=eff_default_cwd,
                        )
                    )
                    if role == UsageRole.MAIN_AGENT and not final_response_text:
                        final_response_text = joined

    if (
        not any(ev.get("kind") == "message" and ev.get("role") == "user" and ev.get("actor") == "main" for ev in events)
        and isinstance(initial_prompt, str)
        and initial_prompt.strip()
    ):
        eff_root = root_session_id or run_id
        events.insert(
            0,
            build_event_row(
                event_id=f"oc-usr-{eff_root}-initial",
                trace_id=eff_root,
                seq_major=1,
                kind="message",
                host="opencode",
                actor="main",
                native_line=0,
                role="user",
                origin="human",
                content=initial_prompt,
                pre_compression_content=initial_prompt,
                cwd=eff_default_cwd,
            ),
        )
    for idx, ev in enumerate(events, start=1):
        ev["order_key"] = [idx, 0]

    session_id = root_session_id or run_id
    physical_requests: list[dict[str, Any]] = []
    for key in attempt_order:
        att = attempts[key]
        in_tok, read_tok, write_tok, out_tok, write_app = _opencode_usage_from_tokens(
            att["tokens"]
        )
        actor, role = _opencode_role(
            session_id=att["session_id"],
            parent_id=att.get("parent_id"),
            root_session_id=session_id,
            title_flag=att.get("title", False),
            compaction_flag=att.get("compaction", False),
        )
        physical_requests.append(
            build_physical_request_row(
                run_id=run_id,
                actor_id=actor,
                request_id=att["message_id"],
                attempt_no=1,
                role=role,
                model_id=att["model"],
                price_version=price_version,
                status="ok",
                input_tokens=in_tok,
                output_tokens=out_tok,
                cache_read_tokens=read_tok,
                cache_write_tokens=write_tok,
                input_includes_cache=False,
                read_applicable=True,
                write_applicable=write_app,
            )
        )

    max_completed_stdout_line = max(
        (seen_stdout_turns.get(k, 0) for k in attempts), default=0
    )
    for (u_sid, u_mid), _u_line in seen_stdout_turns.items():
        if (u_sid, u_mid) in attempts:
            continue
        if timed_out and attempts and _u_line > max_completed_stdout_line:
            warnings.append(
                f"opencode_timeout_aborted_trailing_turn:{u_sid}:{u_mid}"
            )
            continue
        warnings.append(f"opencode_missing_usage_unclosed_turn:{u_sid}:{u_mid}")
        actor, role = _opencode_role(
            session_id=u_sid,
            parent_id=parent_by_session.get(u_sid),
            root_session_id=session_id,
        )
        physical_requests.append(
            build_physical_request_row(
                run_id=run_id,
                actor_id=actor,
                request_id=u_mid,
                attempt_no=1,
                role=role,
                model_id=model_revision,
                price_version=price_version,
                status="unknown",
                input_tokens=None,
                output_tokens=None,
                cache_read_tokens=None,
                cache_write_tokens=None,
                input_includes_cache=False,
                read_applicable=True,
                write_applicable=False,
            )
        )

    reconciled_events = apply_denied_attempts(events, denied_attempts)
    return ConvertedRunTelemetry(
        host="opencode",
        run_id=run_id,
        session_id=session_id,
        events=reconciled_events,
        physical_requests=tuple(physical_requests),
        final_response_text=final_response_text,
        conversion_warnings=tuple(warnings),
    )


# ---------------------------------------------------------------------------
# DSH (0.2.3-alpha.3)
# ---------------------------------------------------------------------------


def _decompress_zstd(path: Path) -> str:
    raw = path.read_bytes()
    for mod_name in ("zstandard", "pyzstd"):
        try:
            mod = __import__(mod_name)
            if mod_name == "zstandard":
                reader = mod.ZstdDecompressor().stream_reader(
                    io.BytesIO(raw), read_across_frames=True
                )
                return reader.read().decode("utf-8", errors="replace")
            return mod.decompress(raw).decode("utf-8", errors="replace")
        except ImportError:
            continue
    node_exe = _resolve_node_exe()
    if not node_exe:
        raise RuntimeError(f"zstd_decompressor_unavailable: {path}")
    script = (
        "const fs=require('fs'),z=require('zlib');"
        "const b=fs.readFileSync(process.argv[1]);"
        "const o=[];for(let i=0;i<=b.length-4;i++){if(b[i]===0x28&&b[i+1]===0xb5&&b[i+2]===0x2f&&b[i+3]===0xfd)o.push(i);}"
        "if(o.length<=1){process.stdout.write(z.zstdDecompressSync(b));process.exit(0);}"
        "let p=0;const out=[];"
        "while(p<b.length){"
        "let ok=false;"
        "for(const n of o.filter(x=>x>p).concat([b.length])){"
        "try{out.push(z.zstdDecompressSync(b.subarray(p,n)));p=n;ok=true;break;}catch{}"
        "}"
        "if(!ok){out.push(z.zstdDecompressSync(b.subarray(p)));break;}"
        "}"
        "process.stdout.write(Buffer.concat(out));"
    )
    completed = subprocess.run(
        [node_exe, "-e", script, str(path)],
        capture_output=True,
        check=True,
        timeout=30,
    )
    return completed.stdout.decode("utf-8", errors="replace")


def _read_dsh_session_records(
    path: Path, warnings: list[str]
) -> list[tuple[int, dict[str, Any]]]:
    if not path.is_file():
        return []
    if path.suffix.casefold() == ".zstd" or path.name.casefold().endswith(".jsonl.zstd"):
        text = _decompress_zstd(path)
        rows: list[tuple[int, dict[str, Any]]] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                warnings.append(f"json_decode:{path.name}:{lineno}")
                continue
            if isinstance(obj, dict):
                rows.append((lineno, obj))
        return rows
    return read_ndjson_records(path, warnings)


def _dsh_stream_usage(stream: object) -> Mapping[str, Any] | None:
    if isinstance(stream, list):
        for chunk in reversed(stream):
            if not isinstance(chunk, Mapping):
                continue
            if isinstance(chunk.get("usage"), Mapping):
                return chunk["usage"]
            inner = chunk.get("chunk")
            if isinstance(inner, Mapping) and isinstance(inner.get("usage"), Mapping):
                return inner["usage"]
    elif isinstance(stream, Mapping) and isinstance(stream.get("usage"), Mapping):
        return stream["usage"]
    return None


def _dsh_content_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            blk.get("text", "")
            for blk in content
            if isinstance(blk, Mapping)
            and blk.get("type") == "text"
            and isinstance(blk.get("text"), str)
        )
    return ""


def convert_dsh_native_logs(
    *,
    run_id: str,
    model_revision: str,
    price_version: str,
    headless_json_path: Path | None = None,
    session_jsonl_paths: Sequence[Path] = (),
    denied_attempts: Sequence[Mapping[str, Any]] = (),
    initial_prompt: str | None = None,
    default_cwd: str | None = None,
) -> ConvertedRunTelemetry:
    """Convert DSH persisted session logs (primary) + headless stdout (cross-check)."""
    del initial_prompt
    warnings: list[str] = []
    root_session_id = ""
    eff_default_cwd = _non_blank(default_cwd)
    events: list[dict[str, Any]] = []
    physical_requests: list[dict[str, Any]] = []
    final_response_text = ""
    order_seq = 0
    seen_calls: set[str] = set()
    seen_results: set[str] = set()

    def _next_seq() -> int:
        nonlocal order_seq
        order_seq += 1
        return order_seq

    main_step_usage_totals: dict[tuple[int, int], tuple[int, int]] = {}

    for spath in session_jsonl_paths:
        rows = _read_dsh_session_records(spath, warnings)
        if not rows:
            continue
        sess_id = spath.parent.name
        parent_sid: str | None = None
        origin: str | None = None
        cwd: str | None = eff_default_cwd
        attempt_idx = 0

        for lineno, row in rows:
            rtype = _non_blank(row.get("type"))
            if (
                rtype == "header"
                or (
                    (rtype is None or rtype == "session")
                    and _non_blank(row.get("id")) is not None
                    and "seq" not in row
                    and (
                        "parentSession" in row
                        or "createdAt" in row
                        or "version" in row
                        or "cwd" in row
                    )
                )
            ):
                sess_id = _non_blank(row.get("id")) or sess_id
                parent_sid = _non_blank(row.get("parentSession"))
                origin = _non_blank(row.get("origin"))
                cwd = _non_blank(row.get("cwd")) or cwd
                if parent_sid is None and origin != "subagent" and not root_session_id:
                    root_session_id = sess_id
                continue

            if not root_session_id and parent_sid is None and origin != "subagent":
                root_session_id = sess_id

            is_subagent = parent_sid is not None or origin == "subagent"
            actor = sess_id if is_subagent else "main"
            role = UsageRole.SUBAGENT if is_subagent else UsageRole.MAIN_AGENT
            data = row.get("data") if isinstance(row.get("data"), Mapping) else {}

            if rtype == "session/title-llm-request":
                warnings.append(f"dsh_legacy_title_llm_request:{sess_id}:{lineno}")
                continue
            if rtype == "user/message":
                msg_obj = data.get("message") if isinstance(data.get("message"), Mapping) else {}
                txt = _dsh_content_text(
                    data.get("content") or msg_obj.get("content")
                )
                msg_source = data.get("source") if "source" in data else msg_obj.get("source")
                is_human_msg = (
                    msg_source is None
                    or (isinstance(msg_source, Mapping) and msg_source.get("kind") == "user")
                )
                if txt:
                    events.append(
                        build_event_row(
                            event_id=f"dsh-usr-{sess_id}-{lineno}",
                            trace_id=sess_id,
                            seq_major=_next_seq(),
                            kind="message",
                            host="dsh",
                            actor=actor,
                            native_line=lineno,
                            role="user",
                            origin="human" if is_human_msg else "system",
                            content=txt,
                            pre_compression_content=txt,
                            cwd=cwd,
                        )
                    )
            elif rtype == "tool/call":
                cid = _non_blank(data.get("callId")) or f"dsh-c-{lineno}"
                if cid not in seen_calls:
                    seen_calls.add(cid)
                    args_d, args_raw, arg_status = parse_json_arguments(data.get("arguments"))
                    events.append(
                        build_event_row(
                            event_id=f"dsh-tc-{cid}",
                            trace_id=sess_id,
                            seq_major=_next_seq(),
                            kind="tool_call",
                            host="dsh",
                            actor=actor,
                            native_line=lineno,
                            role="assistant",
                            origin="assistant",
                            call_id=cid,
                            tool_name_raw=_non_blank(data.get("name")) or "unknown",
                            arguments=args_d,
                            arguments_raw=args_raw,
                            argument_status=arg_status,
                            cwd=cwd,
                        )
                    )
            elif rtype == "tool/result":
                msg = data.get("message") if isinstance(data.get("message"), Mapping) else {}
                cid = _non_blank(msg.get("toolCallId")) or _non_blank(data.get("callId"))
                if cid and cid not in seen_results:
                    seen_results.add(cid)
                    is_err = msg.get("isError") is True
                    is_trunc = msg.get("isTruncated") is True or data.get("truncated") is True
                    txt = _dsh_content_text(msg.get("content"))
                    events.append(
                        build_event_row(
                            event_id=f"dsh-tr-{cid}",
                            trace_id=sess_id,
                            seq_major=_next_seq(),
                            kind="tool_result",
                            host="dsh",
                            actor=actor,
                            native_line=lineno,
                            role="tool",
                            origin="tool",
                            content=txt,
                            pre_compression_content=txt,
                            call_id=cid,
                            status="error" if is_err else "success",
                            result_status=(
                                "error"
                                if is_err
                                else ("truncated" if is_trunc else "complete")
                            ),
                            cwd=cwd,
                        )
                    )
            elif rtype == "assistant/attempt":
                u = (
                    data.get("usage")
                    if isinstance(data.get("usage"), Mapping)
                    else _dsh_stream_usage(data.get("stream"))
                )
                if isinstance(u, Mapping):
                    attempt_idx += 1
                    in_tok = non_neg_int(u.get("inputTokens"))
                    out_tok = non_neg_int(u.get("outputTokens"))
                    read_tok = non_neg_int(u.get("cacheReadTokens"))
                    write_tok = non_neg_int(u.get("cacheWriteTokens"))
                    physical_requests.append(
                        build_physical_request_row(
                            run_id=run_id,
                            actor_id=actor,
                            request_id=f"dsh-{sess_id}-att-{attempt_idx}",
                            attempt_no=1,
                            role=role,
                            model_id=model_revision,
                            price_version=price_version,
                            status="error",
                            input_tokens=in_tok,
                            output_tokens=out_tok,
                            cache_read_tokens=read_tok,
                            cache_write_tokens=write_tok,
                            input_includes_cache=False,
                            read_applicable=True,
                            write_applicable=False,
                        )
                    )
                    if not is_subagent and isinstance(data.get("turn"), int) and isinstance(data.get("step"), int):
                        prev_in, prev_out = main_step_usage_totals.get((data["turn"], data["step"]), (0, 0))
                        main_step_usage_totals[(data["turn"], data["step"])] = (
                            prev_in + (in_tok or 0),
                            prev_out + (out_tok or 0),
                        )
            elif rtype == "compaction/summary":
                summary_txt = (
                    _non_blank(data.get("summary"))
                    or _non_blank(data.get("summaryText"))
                    or _dsh_content_text(data.get("content"))
                    or ""
                )
                pre_txt = _non_blank(data.get("pre_compression_content")) or summary_txt
                events.append(
                    build_event_row(
                        event_id=f"dsh-comp-{sess_id}-{lineno}",
                        trace_id=sess_id,
                        seq_major=_next_seq(),
                        kind="compaction",
                        host="dsh",
                        actor="compaction",
                        native_line=lineno,
                        role="system",
                        origin="compaction",
                        content=str(summary_txt),
                        pre_compression_content=str(pre_txt),
                        cwd=cwd,
                    )
                )
                u = (
                    data.get("usage")
                    if isinstance(data.get("usage"), Mapping)
                    else _dsh_stream_usage(data.get("stream"))
                )
                if isinstance(u, Mapping):
                    attempt_idx += 1
                    in_tok = non_neg_int(u.get("inputTokens"))
                    out_tok = non_neg_int(u.get("outputTokens"))
                    read_tok = non_neg_int(u.get("cacheReadTokens"))
                    write_tok = non_neg_int(u.get("cacheWriteTokens"))
                    physical_requests.append(
                        build_physical_request_row(
                            run_id=run_id,
                            actor_id="compaction",
                            request_id=f"dsh-{sess_id}-comp-{attempt_idx}",
                            attempt_no=1,
                            role=UsageRole.COMPACTION,
                            model_id=model_revision,
                            price_version=price_version,
                            status="ok",
                            input_tokens=in_tok,
                            output_tokens=out_tok,
                            cache_read_tokens=read_tok,
                            cache_write_tokens=write_tok,
                            input_includes_cache=False,
                            read_applicable=True,
                            write_applicable=False,
                        )
                    )
            elif rtype == "assistant/message":
                msg = data.get("message") if isinstance(data.get("message"), Mapping) else {}
                txt = _dsh_content_text(msg.get("content")).strip()
                if txt:
                    events.append(
                        build_event_row(
                            event_id=f"dsh-msg-{sess_id}-{lineno}",
                            trace_id=sess_id,
                            seq_major=_next_seq(),
                            kind="message",
                            host="dsh",
                            actor=actor,
                            native_line=lineno,
                            role="assistant",
                            origin="assistant" if not is_subagent else "subagent",
                            content=txt,
                            pre_compression_content=txt,
                            visible_text=txt,
                            cwd=cwd,
                        )
                    )
                    if not is_subagent:
                        final_response_text = txt
                u = (
                    data.get("usage")
                    if isinstance(data.get("usage"), Mapping)
                    else _dsh_stream_usage(data.get("stream"))
                )
                if isinstance(u, Mapping):
                    attempt_idx += 1
                    in_tok = non_neg_int(u.get("inputTokens"))
                    out_tok = non_neg_int(u.get("outputTokens"))
                    read_tok = non_neg_int(u.get("cacheReadTokens"))
                    write_tok = non_neg_int(u.get("cacheWriteTokens"))
                    physical_requests.append(
                        build_physical_request_row(
                            run_id=run_id,
                            actor_id=actor,
                            request_id=f"dsh-{sess_id}-att-{attempt_idx}",
                            attempt_no=1,
                            role=role,
                            model_id=model_revision,
                            price_version=price_version,
                            status="ok",
                            input_tokens=in_tok,
                            output_tokens=out_tok,
                            cache_read_tokens=read_tok,
                            cache_write_tokens=write_tok,
                            input_includes_cache=False,
                            read_applicable=True,
                            write_applicable=False,
                        )
                    )
                    if not is_subagent and isinstance(data.get("turn"), int) and isinstance(data.get("step"), int):
                        prev_in, prev_out = main_step_usage_totals.get((data["turn"], data["step"]), (0, 0))
                        main_step_usage_totals[(data["turn"], data["step"])] = (
                            prev_in + (in_tok or 0),
                            prev_out + (out_tok or 0),
                        )

    # 2. Cross-check with headless stdout (or fallback if no persisted logs given)
    if headless_json_path is not None:
        headless_rows = read_ndjson_records(headless_json_path, warnings)
        has_primary = bool(session_jsonl_paths)
        if not has_primary:
            warnings.append("dsh_headless_only_fallback")
        step_idx = 0
        for lineno, row in headless_rows:
            htype = _non_blank(row.get("type"))
            if htype == "session":
                sid = _non_blank(row.get("sessionId"))
                if sid and not root_session_id:
                    root_session_id = sid
            elif htype == "status" and row.get("phase") == "step_end":
                u = row.get("usage") if isinstance(row.get("usage"), Mapping) else None
                if u is not None:
                    t_num = row.get("turn")
                    s_num = row.get("step")
                    if has_primary and isinstance(t_num, int) and isinstance(s_num, int):
                        expected = main_step_usage_totals.get((t_num, s_num))
                        if expected is not None and (
                            expected[0] != (non_neg_int(u.get("inputTokens")) or 0)
                            or expected[1] != (non_neg_int(u.get("outputTokens")) or 0)
                        ):
                            warnings.append(f"dsh_headless_step_mismatch:{t_num}:{s_num}")
                    elif not has_primary:
                        step_idx += 1
                        write_tok = non_neg_int(u.get("cacheWriteTokens"))
                        physical_requests.append(
                            build_physical_request_row(
                                run_id=run_id,
                                actor_id="main",
                                request_id=f"dsh-headless-step-{step_idx}",
                                attempt_no=1,
                                role=UsageRole.MAIN_AGENT,
                                model_id=model_revision,
                                price_version=price_version,
                                status="ok",
                                input_tokens=non_neg_int(u.get("inputTokens")),
                                output_tokens=non_neg_int(u.get("outputTokens")),
                                cache_read_tokens=non_neg_int(u.get("cacheReadTokens")),
                                cache_write_tokens=write_tok,
                                input_includes_cache=False,
                                read_applicable=True,
                                write_applicable=False,
                            )
                        )
            elif htype == "tool_call" and not has_primary:
                cid = _non_blank(row.get("callId")) or f"dsh-hc-{lineno}"
                args_d, args_raw, arg_status = parse_json_arguments(row.get("input"))
                events.append(
                    build_event_row(
                        event_id=f"dsh-tc-{cid}",
                        trace_id=root_session_id or run_id,
                        seq_major=_next_seq(),
                        kind="tool_call",
                        host="dsh",
                        actor="main",
                        native_line=lineno,
                        role="assistant",
                        origin="assistant",
                        call_id=cid,
                        tool_name_raw=_non_blank(row.get("tool")) or "unknown",
                        arguments=args_d,
                        arguments_raw=args_raw,
                        argument_status=arg_status,
                    )
                )
            elif htype == "tool_result" and not has_primary:
                cid = _non_blank(row.get("callId"))
                is_err = row.get("status") == "error"
                is_trunc = row.get("truncated") is True or row.get("isTruncated") is True
                txt = str(row.get("result") or "")
                if cid:
                    events.append(
                        build_event_row(
                            event_id=f"dsh-tr-{cid}",
                            trace_id=root_session_id or run_id,
                            seq_major=_next_seq(),
                            kind="tool_result",
                            host="dsh",
                            actor="main",
                            native_line=lineno,
                            role="tool",
                            origin="tool",
                            content=txt,
                            pre_compression_content=txt,
                            call_id=cid,
                            status="error" if is_err else "success",
                            result_status=(
                                "error"
                                if is_err
                                else ("truncated" if is_trunc else "complete")
                            ),
                            cwd=eff_default_cwd,
                        )
                    )
            elif htype == "final":
                txt = row.get("text")
                if isinstance(txt, str) and txt.strip() and not final_response_text:
                    final_response_text = txt.strip()

    session_id = root_session_id or run_id
    reconciled_events = apply_denied_attempts(events, denied_attempts)
    return ConvertedRunTelemetry(
        host="dsh",
        run_id=run_id,
        session_id=session_id,
        events=reconciled_events,
        physical_requests=tuple(physical_requests),
        final_response_text=final_response_text,
        conversion_warnings=tuple(warnings),
    )
