"""Real-time honest token-savings log writer and summary formatter.

Every intervention recorded here appends to two files inside ``state_dir`` with
restrictive POSIX permissions (``0600``):

- ``savings.jsonl``: structured, redacted, machine-readable accounting records
  including both estimated gross savings and auxiliary LLM overhead so net
  savings are always honest (positive, zero, or negative).
- ``savings.log``: crisp single-line human-readable audit log suitable for
  ``tail -f ~/.tokenguard/savings.log``.
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.harness.user_plugin.config import (
    apply_restrictive_permissions,
    atomic_write_json,
    rotate_file_if_oversized,
)
from src.harness.user_plugin.telemetry import (
    read_fail_open_summary,
    scrub_text,
)
from src.harness.user_plugin.usage import estimate_cost_usd

SAVINGS_JSONL_FILENAME: str = "savings.jsonl"
SAVINGS_LOG_FILENAME: str = "savings.log"
STATUS_SNAPSHOT_FILENAME: str = "status.json"
SAVINGS_JSONL_MAX_BYTES: int = 10 * 1024 * 1024
SAVINGS_JSONL_BACKUPS: int = 3
SAVINGS_LOG_MAX_BYTES: int = 5 * 1024 * 1024
SAVINGS_LOG_BACKUPS: int = 3
DEFAULT_SAVINGS_PRICE_MODEL: str = "deepseek-v4-flash"

_MAX_FIELD_LEN: int = 128
_WHITESPACE_RE = re.compile(r"[\x00-\x1f\x7f\s]+")

_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[Path, threading.Lock] = {}


def savings_jsonl_path(state_dir: Path | str) -> Path:
    return Path(state_dir) / SAVINGS_JSONL_FILENAME


def savings_log_path(state_dir: Path | str) -> Path:
    return Path(state_dir) / SAVINGS_LOG_FILENAME


def status_snapshot_path(state_dir: Path | str) -> Path:
    return Path(state_dir) / STATUS_SNAPSHOT_FILENAME


def _lock_for(state_dir: Path) -> threading.Lock:
    key = state_dir.resolve(strict=False)
    with _LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PATH_LOCKS[key] = lock
        return lock


def _utc_now_iso() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _ensure_dir_with_permissions(target: Path) -> None:
    missing: list[Path] = []
    current = target
    while not current.exists():
        missing.append(current)
        parent = current.parent
        if parent == current:
            break
        current = parent
    target.mkdir(parents=True, exist_ok=True)
    for directory in reversed(missing):
        apply_restrictive_permissions(directory)


def _clean_single_line(
    value: Any,
    *,
    default: str = "-",
    max_len: int = _MAX_FIELD_LEN,
) -> str:
    if value is None:
        return default
    scrubbed = scrub_text(str(value), redact=True, max_len=max_len)
    collapsed = _WHITESPACE_RE.sub(" ", scrubbed).strip()
    if len(collapsed) > max_len:
        collapsed = collapsed[:max_len]
    return collapsed or default


def _clean_optional_str(
    value: Any, *, max_len: int = _MAX_FIELD_LEN
) -> str | None:
    if value is None:
        return None
    cleaned = _clean_single_line(value, default="", max_len=max_len)
    return cleaned or None


def _non_neg_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, float) and math.isfinite(value):
        return max(0, int(value))
    return 0


def _non_neg_float(value: Any) -> float:
    if isinstance(value, bool) or value is None:
        return 0.0
    if isinstance(value, (int, float)) and math.isfinite(value):
        return round(max(0.0, float(value)), 8)
    return 0.0


def _finite_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return int(value)
    return 0


def _finite_float(value: Any) -> float:
    if isinstance(value, bool) or value is None:
        return 0.0
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return 0.0


def _is_block_decision(decision: Any) -> bool:
    if not isinstance(decision, str):
        return False
    upper = decision.strip().upper()
    return "BLOCK" in upper or upper == "DENY"


def _estimate_saved_usd(
    main_model: str | None, input_tokens: int, output_tokens: int
) -> tuple[float, bool]:
    if main_model:
        cost, _version = estimate_cost_usd(
            main_model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        if cost is not None:
            return round(max(0.0, float(cost)), 8), True
    return 0.0, False


def _estimate_aux_usd(
    aux_model: str | None,
    input_tokens: int,
    output_tokens: int,
    explicit_aux_cost_usd: float | None,
) -> float:
    if explicit_aux_cost_usd is not None:
        return _non_neg_float(explicit_aux_cost_usd)
    if aux_model and (input_tokens > 0 or output_tokens > 0):
        cost, _version = estimate_cost_usd(
            aux_model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        if cost is not None:
            return round(max(0.0, float(cost)), 8)
    return 0.0


def _format_usd(amount: float) -> str:
    if amount < 0:
        return f"-${abs(amount):.4f}"
    return f"${amount:.4f}"


def _format_log_line(record: Mapping[str, Any]) -> str:
    ts = _clean_single_line(record.get("ts"), default="unknown", max_len=64)
    host = _clean_single_line(record.get("host"), default="unknown", max_len=32)
    session_id = _clean_single_line(
        record.get("session_id"), default="unknown", max_len=64
    )
    decision = _clean_single_line(
        record.get("decision"), default="UNKNOWN", max_len=64
    )
    raw_levers = record.get("lever_ids")
    levers: list[str] = []
    if isinstance(raw_levers, Sequence) and not isinstance(
        raw_levers, (str, bytes)
    ):
        for item in raw_levers:
            cleaned = _clean_single_line(item, default="", max_len=32)
            if cleaned:
                levers.append(cleaned)
    lever_str = ",".join(levers) if levers else "-"
    tool_name = _clean_single_line(
        record.get("tool_name"), default="unknown", max_len=64
    )
    subtype = _clean_optional_str(record.get("subtype"), max_len=48)
    subtype_part = f" ({subtype})" if subtype else ""
    est_saved = _non_neg_int(record.get("est_saved_total_tokens"))
    aux_total = _non_neg_int(record.get("aux_total_tokens"))
    net_tok = _finite_int(record.get("net_saved_tokens"))
    net_usd = _finite_float(record.get("net_saved_usd"))
    return (
        f"[{ts}] [{host}] session={session_id} {decision} {lever_str}"
        f"{subtype_part} tool={tool_name} | est_saved={est_saved} tok"
        f" | aux={aux_total} tok | net_saved={net_tok:+d} tok"
        f" ({_format_usd(net_usd)})"
    )


def record_savings_event(
    state_dir: Path | str,
    *,
    host: str,
    session_id: str,
    tool_name: str,
    decision: str,
    lever_ids: Sequence[str] = (),
    subtype: str | None = None,
    est_saved_input_tokens: int = 0,
    est_saved_output_tokens: int = 0,
    aux_input_tokens: int = 0,
    aux_output_tokens: int = 0,
    aux_cost_usd: float | None = None,
    model: str | None = None,
    main_model: str | None = None,
    aux_model: str | None = None,
    reason_code: str | None = None,
) -> dict[str, Any]:
    """Append one honest savings record to ``savings.jsonl`` and ``savings.log``."""
    state = Path(state_dir)
    clean_host = _clean_single_line(host, default="unknown", max_len=32).lower()
    clean_session = _clean_single_line(
        session_id, default="unknown", max_len=_MAX_FIELD_LEN
    )
    clean_tool = _clean_single_line(
        tool_name, default="unknown", max_len=_MAX_FIELD_LEN
    )
    clean_decision = _clean_single_line(
        decision, default="UNKNOWN", max_len=64
    )
    clean_levers: list[str] = []
    if isinstance(lever_ids, Sequence) and not isinstance(
        lever_ids, (str, bytes)
    ):
        for item in lever_ids:
            cleaned = _clean_single_line(item, default="", max_len=32)
            if cleaned:
                clean_levers.append(cleaned)
    clean_subtype = _clean_optional_str(subtype, max_len=64)
    clean_main_model = _clean_optional_str(main_model, max_len=64)
    clean_aux_model = _clean_optional_str(aux_model, max_len=64)
    clean_legacy_model = _clean_optional_str(model, max_len=64)
    effective_main_model = (
        clean_main_model
        if clean_main_model is not None
        else clean_legacy_model
    )
    clean_reason = _clean_optional_str(reason_code, max_len=_MAX_FIELD_LEN)

    est_in = _non_neg_int(est_saved_input_tokens)
    est_out = _non_neg_int(est_saved_output_tokens)
    est_total = est_in + est_out
    aux_in = _non_neg_int(aux_input_tokens)
    aux_out = _non_neg_int(aux_output_tokens)
    aux_total = aux_in + aux_out

    est_usd, est_usd_known = _estimate_saved_usd(
        effective_main_model, est_in, est_out
    )
    aux_usd = _estimate_aux_usd(clean_aux_model, aux_in, aux_out, aux_cost_usd)
    net_tokens = est_total - aux_total
    net_usd = round(est_usd - aux_usd, 8)

    record: dict[str, Any] = {
        "ts": _utc_now_iso(),
        "accounting_kind": "heuristic_estimate",
        "host": clean_host,
        "session_id": clean_session,
        "tool_name": clean_tool,
        "decision": clean_decision,
        "lever_ids": clean_levers,
        "subtype": clean_subtype,
        "est_saved_input_tokens": est_in,
        "est_saved_output_tokens": est_out,
        "est_saved_total_tokens": est_total,
        "est_saved_usd": est_usd,
        "est_saved_usd_known": est_usd_known,
        "aux_input_tokens": aux_in,
        "aux_output_tokens": aux_out,
        "aux_total_tokens": aux_total,
        "aux_cost_usd": aux_usd,
        "net_saved_tokens": net_tokens,
        "net_saved_usd": net_usd,
        "main_model": effective_main_model,
        "aux_model": clean_aux_model,
        "model": effective_main_model,
        "reason_code": clean_reason,
    }

    jsonl_file = savings_jsonl_path(state)
    log_file = savings_log_path(state)
    jsonl_line = json.dumps(record, ensure_ascii=False) + "\n"
    human_line = _format_log_line(record) + "\n"

    lock = _lock_for(state)
    with lock:
        _ensure_dir_with_permissions(state)
        rotate_file_if_oversized(
            jsonl_file, SAVINGS_JSONL_MAX_BYTES, backups=SAVINGS_JSONL_BACKUPS
        )
        with jsonl_file.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(jsonl_line)
            handle.flush()
        apply_restrictive_permissions(jsonl_file)

        rotate_file_if_oversized(
            log_file, SAVINGS_LOG_MAX_BYTES, backups=SAVINGS_LOG_BACKUPS
        )
        with log_file.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(human_line)
            handle.flush()
        apply_restrictive_permissions(log_file)

    return record


def record_session_summary(
    state_dir: Path | str,
    *,
    host: str,
    session_id: str,
    reason: str = "session_end",
    interventions: int | None = None,
    blocks: int | None = None,
    est_saved_tokens: int | None = None,
    aux_tokens: int | None = None,
    net_saved_tokens: int | None = None,
    net_saved_usd: float | None = None,
) -> str:
    """Append a single-line ``[SESSION-SUMMARY]`` entry to ``savings.log``."""
    state = Path(state_dir)
    clean_host = _clean_single_line(host, default="unknown", max_len=32).lower()
    clean_session = _clean_single_line(
        session_id, default="unknown", max_len=_MAX_FIELD_LEN
    )
    clean_reason = _clean_single_line(reason, default="session_end", max_len=48)

    if any(
        val is None
        for val in (
            interventions,
            blocks,
            est_saved_tokens,
            aux_tokens,
            net_saved_tokens,
            net_saved_usd,
        )
    ):
        summary = summarize_savings(
            state,
            session_id=session_id,
            host=clean_host if clean_host != "unknown" else None,
            tail=0,
        )
    else:
        summary = {}

    n_int = _non_neg_int(
        summary.get("interventions") if interventions is None else interventions
    )
    n_blk = _non_neg_int(summary.get("blocks") if blocks is None else blocks)
    n_est = _non_neg_int(
        summary.get("est_saved_tokens")
        if est_saved_tokens is None
        else est_saved_tokens
    )
    n_aux = _non_neg_int(
        summary.get("aux_tokens") if aux_tokens is None else aux_tokens
    )
    n_net = _finite_int(
        summary.get("net_saved_tokens")
        if net_saved_tokens is None
        else net_saved_tokens
    )
    n_usd = _finite_float(
        summary.get("net_saved_usd") if net_saved_usd is None else net_saved_usd
    )

    line = (
        f"[{_utc_now_iso()}] [SESSION-SUMMARY] [{clean_host}]"
        f" session={clean_session} reason={clean_reason}"
        f" | interventions={n_int} (blocks={n_blk})"
        f" | est_saved={n_est} tok | aux={n_aux} tok"
        f" | net_saved={n_net:+d} tok ({_format_usd(n_usd)})"
    )
    log_file = savings_log_path(state)
    lock = _lock_for(state)
    with lock:
        _ensure_dir_with_permissions(state)
        rotate_file_if_oversized(
            log_file, SAVINGS_LOG_MAX_BYTES, backups=SAVINGS_LOG_BACKUPS
        )
        with log_file.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
            handle.flush()
        apply_restrictive_permissions(log_file)
    return line


def write_status_snapshot(
    state_dir: Path | str,
    *,
    running: bool | None = None,
    pid: int | None = None,
    mode: str = "active",
    semantic_mode: str = "local_only",
    interventions: int | None = None,
    blocks: int | None = None,
    est_saved_tokens: int | None = None,
    aux_tokens: int | None = None,
    net_saved_tokens: int | None = None,
    net_saved_usd: float | None = None,
    fail_open_total: int | None = None,
) -> dict[str, Any]:
    """Atomically write compact ``status.json`` (<300B, ``0600``) for passive pills."""
    state = Path(state_dir)
    snap_path = status_snapshot_path(state)

    existing: dict[str, Any] = {}
    if running is None or (pid is None and running is True):
        if snap_path.is_file():
            try:
                raw = json.loads(snap_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    existing = raw
            except (OSError, json.JSONDecodeError, UnicodeDecodeError):
                existing = {}

    eff_running = (
        bool(existing.get("running", False))
        if running is None
        else bool(running)
    )
    if eff_running:
        raw_pid = existing.get("pid") if pid is None else pid
        eff_pid = (
            raw_pid
            if isinstance(raw_pid, int)
            and not isinstance(raw_pid, bool)
            and raw_pid > 0
            else None
        )
    else:
        eff_pid = None

    if any(
        val is None
        for val in (
            interventions,
            blocks,
            est_saved_tokens,
            aux_tokens,
            net_saved_tokens,
            net_saved_usd,
        )
    ):
        summary = summarize_savings(state, tail=0)
    else:
        summary = {}

    if fail_open_total is None:
        fail_open_val = _non_neg_int(
            read_fail_open_summary(state).get("total_count")
        )
    else:
        fail_open_val = _non_neg_int(fail_open_total)

    payload: dict[str, Any] = {
        "running": eff_running,
        "pid": eff_pid,
        "mode": _clean_single_line(mode, default="active", max_len=24),
        "semantic_mode": _clean_single_line(
            semantic_mode, default="local_only", max_len=24
        ),
        "interventions": _non_neg_int(
            summary.get("interventions")
            if interventions is None
            else interventions
        ),
        "blocks": _non_neg_int(
            summary.get("blocks") if blocks is None else blocks
        ),
        "est_saved_tokens": _non_neg_int(
            summary.get("est_saved_tokens")
            if est_saved_tokens is None
            else est_saved_tokens
        ),
        "aux_tokens": _non_neg_int(
            summary.get("aux_tokens") if aux_tokens is None else aux_tokens
        ),
        "net_saved_tokens": _finite_int(
            summary.get("net_saved_tokens")
            if net_saved_tokens is None
            else net_saved_tokens
        ),
        "net_saved_usd": round(
            _finite_float(
                summary.get("net_saved_usd")
                if net_saved_usd is None
                else net_saved_usd
            ),
            6,
        ),
        "fail_open_total": fail_open_val,
        "updated_at": _utc_now_iso(),
    }
    atomic_write_json(snap_path, payload, compact=True)
    return payload


def _empty_bucket() -> dict[str, Any]:
    return {
        "interventions": 0,
        "blocks": 0,
        "est_saved_tokens": 0,
        "aux_tokens": 0,
        "net_saved_tokens": 0,
        "net_saved_usd": 0.0,
    }


def _accumulate_bucket(
    bucket: dict[str, Any],
    *,
    is_block: bool,
    est_tokens: int,
    aux_tokens: int,
    net_tokens: int,
    net_usd: float,
) -> None:
    bucket["interventions"] += 1
    if is_block:
        bucket["blocks"] += 1
    bucket["est_saved_tokens"] += est_tokens
    bucket["aux_tokens"] += aux_tokens
    bucket["net_saved_tokens"] += net_tokens
    bucket["net_saved_usd"] = round(bucket["net_saved_usd"] + net_usd, 8)


def summarize_savings(
    state_dir: Path,
    *,
    session_id: str | None = None,
    host: str | None = None,
    tail: int = 20,
) -> dict[str, Any]:
    """Summarize recorded savings events from ``<state_dir>/savings.jsonl``."""
    state = Path(state_dir)
    jsonl_file = savings_jsonl_path(state)
    log_file = savings_log_path(state)

    host_filter = host.strip().lower() if isinstance(host, str) and host.strip() else None
    session_filter = (
        session_id.strip()
        if isinstance(session_id, str) and session_id.strip()
        else None
    )
    tail_n = max(0, int(tail)) if not isinstance(tail, bool) else 0

    matched: list[dict[str, Any]] = []
    if jsonl_file.is_file():
        lock = _lock_for(state)
        with lock:
            try:
                text = jsonl_file.read_text(encoding="utf-8", errors="replace")
            except OSError:
                text = ""
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            ev_host = str(obj.get("host") or "").strip().lower()
            ev_session = str(obj.get("session_id") or "").strip()
            if host_filter is not None and ev_host != host_filter:
                continue
            if session_filter is not None and ev_session != session_filter:
                continue
            matched.append(obj)

    totals = _empty_bucket()
    est_saved_input_total = 0
    est_saved_output_total = 0
    est_saved_usd_total = 0.0
    aux_input_total = 0
    aux_output_total = 0
    aux_cost_usd_total = 0.0

    by_host: dict[str, dict[str, Any]] = {}
    by_session: dict[str, dict[str, Any]] = {}

    for ev in matched:
        ev_host = str(ev.get("host") or "unknown").strip().lower() or "unknown"
        ev_session = str(ev.get("session_id") or "unknown").strip() or "unknown"
        is_block = _is_block_decision(ev.get("decision"))

        est_in = _non_neg_int(ev.get("est_saved_input_tokens"))
        est_out = _non_neg_int(ev.get("est_saved_output_tokens"))
        est_total = (
            _non_neg_int(ev.get("est_saved_total_tokens"))
            if "est_saved_total_tokens" in ev
            else est_in + est_out
        )
        aux_in = _non_neg_int(ev.get("aux_input_tokens"))
        aux_out = _non_neg_int(ev.get("aux_output_tokens"))
        aux_total = (
            _non_neg_int(ev.get("aux_total_tokens"))
            if "aux_total_tokens" in ev
            else aux_in + aux_out
        )
        net_tok = (
            _finite_int(ev.get("net_saved_tokens"))
            if "net_saved_tokens" in ev
            else est_total - aux_total
        )
        est_usd = _non_neg_float(ev.get("est_saved_usd"))
        aux_usd = _non_neg_float(ev.get("aux_cost_usd"))
        net_usd = (
            _finite_float(ev.get("net_saved_usd"))
            if "net_saved_usd" in ev
            else round(est_usd - aux_usd, 8)
        )

        est_saved_input_total += est_in
        est_saved_output_total += est_out
        est_saved_usd_total = round(est_saved_usd_total + est_usd, 8)
        aux_input_total += aux_in
        aux_output_total += aux_out
        aux_cost_usd_total = round(aux_cost_usd_total + aux_usd, 8)

        _accumulate_bucket(
            totals,
            is_block=is_block,
            est_tokens=est_total,
            aux_tokens=aux_total,
            net_tokens=net_tok,
            net_usd=net_usd,
        )

        host_bucket = by_host.setdefault(ev_host, _empty_bucket())
        _accumulate_bucket(
            host_bucket,
            is_block=is_block,
            est_tokens=est_total,
            aux_tokens=aux_total,
            net_tokens=net_tok,
            net_usd=net_usd,
        )

        sess_bucket = by_session.setdefault(
            ev_session, {"host": ev_host, **_empty_bucket()}
        )
        _accumulate_bucket(
            sess_bucket,
            is_block=is_block,
            est_tokens=est_total,
            aux_tokens=aux_total,
            net_tokens=net_tok,
            net_usd=net_usd,
        )

    recent_events = matched[-tail_n:] if tail_n > 0 else []

    return {
        "interventions": totals["interventions"],
        "blocks": totals["blocks"],
        "est_saved_input_tokens": est_saved_input_total,
        "est_saved_output_tokens": est_saved_output_total,
        "est_saved_tokens": totals["est_saved_tokens"],
        "est_saved_usd": est_saved_usd_total,
        "aux_input_tokens": aux_input_total,
        "aux_output_tokens": aux_output_total,
        "aux_tokens": totals["aux_tokens"],
        "aux_cost_usd": aux_cost_usd_total,
        "net_saved_tokens": totals["net_saved_tokens"],
        "net_saved_usd": totals["net_saved_usd"],
        "by_host": dict(sorted(by_host.items())),
        "by_session": by_session,
        "recent_events": recent_events,
        "log_path": str(log_file),
        "jsonl_path": str(jsonl_file),
    }


def format_savings_report(summary: Mapping[str, Any]) -> str:
    """Format a ``summarize_savings()`` dictionary for clean terminal display."""
    interventions = _non_neg_int(summary.get("interventions"))
    blocks = _non_neg_int(summary.get("blocks"))
    est_tokens = _non_neg_int(summary.get("est_saved_tokens"))
    aux_tokens = _non_neg_int(summary.get("aux_tokens"))
    net_tokens = _finite_int(summary.get("net_saved_tokens"))
    net_usd = _finite_float(summary.get("net_saved_usd"))
    log_path = summary.get("log_path")

    lines = [
        "TokenGuard Savings Summary",
        "==========================",
        (
            f"Interventions : {interventions} (blocks: {blocks})"
        ),
        (
            f"Tokens        : est_saved={est_tokens:,} | aux={aux_tokens:,}"
            f" | net_saved={net_tokens:+,} ({_format_usd(net_usd)})"
        ),
    ]

    by_host = summary.get("by_host")
    if isinstance(by_host, Mapping) and by_host:
        lines.append("")
        lines.append("By Host:")
        for host_name, stats in sorted(by_host.items()):
            if not isinstance(stats, Mapping):
                continue
            lines.append(
                f"  - {host_name}: interventions={_non_neg_int(stats.get('interventions'))}"
                f" blocks={_non_neg_int(stats.get('blocks'))}"
                f" est_saved={_non_neg_int(stats.get('est_saved_tokens')):,}"
                f" aux={_non_neg_int(stats.get('aux_tokens')):,}"
                f" net={_finite_int(stats.get('net_saved_tokens')):+,}"
                f" ({_format_usd(_finite_float(stats.get('net_saved_usd')))})"
            )

    by_session = summary.get("by_session")
    if isinstance(by_session, Mapping) and by_session:
        lines.append("")
        lines.append("By Session:")
        for sid, stats in by_session.items():
            if not isinstance(stats, Mapping):
                continue
            s_host = str(stats.get("host") or "unknown")
            lines.append(
                f"  - {sid} [{s_host}]: interventions={_non_neg_int(stats.get('interventions'))}"
                f" blocks={_non_neg_int(stats.get('blocks'))}"
                f" net={_finite_int(stats.get('net_saved_tokens')):+,} tok"
                f" ({_format_usd(_finite_float(stats.get('net_saved_usd')))})"
            )

    recent = summary.get("recent_events")
    lines.append("")
    if isinstance(recent, Sequence) and not isinstance(recent, (str, bytes)) and recent:
        lines.append(f"Recent Events ({len(recent)}):")
        for ev in recent:
            if isinstance(ev, Mapping):
                lines.append(f"  {_format_log_line(ev)}")
    else:
        lines.append("Recent Events: (none recorded yet)")

    if log_path:
        lines.append("")
        lines.append(f"Log file: {log_path}")

    return "\n".join(lines)


__all__ = [
    "DEFAULT_SAVINGS_PRICE_MODEL",
    "SAVINGS_JSONL_BACKUPS",
    "SAVINGS_JSONL_FILENAME",
    "SAVINGS_JSONL_MAX_BYTES",
    "SAVINGS_LOG_BACKUPS",
    "SAVINGS_LOG_FILENAME",
    "SAVINGS_LOG_MAX_BYTES",
    "STATUS_SNAPSHOT_FILENAME",
    "format_savings_report",
    "record_savings_event",
    "record_session_summary",
    "savings_jsonl_path",
    "savings_log_path",
    "status_snapshot_path",
    "summarize_savings",
    "write_status_snapshot",
]
