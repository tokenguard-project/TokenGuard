"""Real-time user-readable savings log writer and dual-currency (USD/CNY) formatter.

Every intervention recorded here appends to two files inside ``state_dir`` with
restrictive POSIX permissions (``0600``):

- ``savings.jsonl``: structured, redacted, machine-readable accounting records
  including conservative token estimates, USD/CNY cost estimates, model pricing
  provenance, and internal net accounting fields.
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
from src.harness.user_plugin.host_contracts import MeasurementKind
from src.harness.user_plugin.telemetry import (
    SessionLedgerStore,
    read_fail_open_summary,
    scrub_text,
)
from src.harness.user_plugin.usage import (
    DEFAULT_USD_TO_CNY,
    CostEstimate,
    estimate_cost_dual,
    get_usd_to_cny_rate,
)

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


def _optional_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)) and math.isfinite(value):
        return round(float(value), 8)
    return None


def _is_block_decision(decision: Any) -> bool:
    if not isinstance(decision, str):
        return False
    upper = decision.strip().upper()
    return "BLOCK" in upper or upper == "DENY"


def _estimate_aux_usd(
    aux_model: str | None,
    input_tokens: int,
    output_tokens: int,
    explicit_aux_cost_usd: float | None,
    cost_known: bool | None,
) -> float | None:
    if cost_known is False:
        return None
    if explicit_aux_cost_usd is not None:
        return _non_neg_float(explicit_aux_cost_usd)
    if not (input_tokens or output_tokens) or aux_model == "ollama":
        return 0.0
    return estimate_cost_dual(
        aux_model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        allow_cache=False,
        allow_family_fallback=False,
    ).usd


def _action_label(decision: Any) -> str:
    return "prevented" if _is_block_decision(decision) else "nudge"


def _classify_scenario(
    lever_ids: Sequence[str],
    subtype: str | None,
    reason_code: str | None,
) -> str:
    codes = {item.strip().upper() for item in lever_ids if item and item.strip()}
    text = " ".join(
        part.lower()
        for part in (subtype or "", reason_code or "", *lever_ids)
        if part
    )
    if "B.1" in codes or "noop" in text or "no_op" in text or "no-op" in text:
        return "no-op-edit"
    if (
        codes & {"D.1", "F.3"}
        or "subagent" in text
        or "dispatch" in text
        or "teammate" in text
    ):
        return "subagent-overhead"
    if (
        codes & {"E.1", "E.2", "E.3"}
        or "constraint" in text
        or "drift" in text
        or "finish" in text
        or "explore" in text
        or "stall" in text
        or "check_streak" in text
    ):
        return "instruction-drift"
    if (
        codes & {"A.1", "C.1", "C.2"}
        or "retry" in text
        or "infeasible" in text
        or "repeat" in text
        or "duplicate" in text
    ):
        return "redundant-retry"
    return "execution-guard"


def _format_usd(amount: float) -> str:
    if amount < 0:
        return f"-${abs(amount):.4f}"
    return f"${amount:.4f}"


def _format_cny(amount: float) -> str:
    if amount < 0:
        return f"-¥{abs(amount):.4f}"
    return f"¥{amount:.4f}"


def _format_dual_cost(
    usd: float | None,
    cny: float | None,
    *,
    cost_known: bool = True,
    price_source: str | None = None,
    fx_rate: float = DEFAULT_USD_TO_CNY,
) -> str:
    if not cost_known or usd is None:
        return "N/A"
    resolved_cny = cny if cny is not None else round(usd * fx_rate, 8)
    suffix = " [family rate]" if price_source == "family_fallback" else ""
    return f"~{_format_usd(usd)} / {_format_cny(resolved_cny)}{suffix}"


def _format_log_line(record: Mapping[str, Any]) -> str:
    ts = _clean_single_line(record.get("ts"), default="unknown", max_len=64)
    host = _clean_single_line(record.get("host"), default="unknown", max_len=32)
    action = _clean_single_line(
        record.get("action_label") or _action_label(record.get("decision")),
        default="nudge",
        max_len=24,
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
    scenario = _clean_single_line(
        record.get("scenario")
        or _classify_scenario(
            levers,
            _clean_optional_str(record.get("subtype"), max_len=48),
            _clean_optional_str(record.get("reason_code"), max_len=64),
        ),
        default="execution-guard",
        max_len=32,
    )
    tool_name = _clean_single_line(
        record.get("tool_name"), default="unknown", max_len=48
    )
    est_in = _non_neg_int(record.get("est_saved_input_tokens"))
    est_out = _non_neg_int(record.get("est_saved_output_tokens"))
    est_total = (
        _non_neg_int(record.get("est_saved_total_tokens"))
        if "est_saved_total_tokens" in record
        else est_in + est_out
    )
    session_id = _clean_optional_str(
        record.get("session_id"), max_len=_MAX_FIELD_LEN
    )
    session_suffix = f" | session={session_id}" if session_id else ""
    reason_code = _clean_optional_str(record.get("reason_code"), max_len=64)
    aux_total = _non_neg_int(record.get("aux_total_tokens"))
    if reason_code == "aux_usage_flush" or (
        est_total == 0
        and aux_total > 0
        and _clean_single_line(record.get("decision"), default="").lower()
        in {"neutral", "allow", "unknown", ""}
    ):
        aux_usd = _optional_float(record.get("aux_cost_usd", 0.0))
        fx_rate = _optional_float(record.get("usd_to_cny_rate")) or get_usd_to_cny_rate()
        aux_cost = (
            f"{_format_usd(aux_usd)} / {_format_cny(aux_usd * fx_rate)}"
            if aux_usd is not None and record.get("aux_cost_known") is not False else "N/A"
        )
        aux_model = (
            _clean_optional_str(record.get("aux_model"), max_len=64)
            or "unknown"
        )
        return (
            f"[{ts}] [{host}] aux_usage (tool={tool_name})"
            f" | aux={aux_total} tok ({aux_cost})"
            f" | aux_model={aux_model}{session_suffix}"
        )

    model = _clean_optional_str(
        record.get("main_model") or record.get("model"), max_len=64
    )
    cost_known = bool(
        record.get(
            "cost_known",
            record.get("est_saved_usd_known", "est_saved_usd" in record),
        )
    )
    est_usd = _optional_float(record.get("est_saved_usd"))
    est_cny = _optional_float(record.get("est_saved_cny"))
    price_source = _clean_optional_str(record.get("price_source"), max_len=32)
    fx_rate = _optional_float(record.get("usd_to_cny_rate")) or get_usd_to_cny_rate()

    if cost_known and est_usd is not None:
        cost_str = _format_dual_cost(
            est_usd,
            est_cny,
            cost_known=True,
            price_source=price_source,
            fx_rate=fx_rate,
        )
    else:
        cost_str = (
            "N/A (unknown model)" if model else "N/A (model not detected)"
        )
    model_str = model or "unknown"
    usage_label = " | usage estimated" if record.get("measurement_kind") == "estimated" else ""
    return (
        f"[{ts}] [{host}] {action} {scenario} (tool={tool_name})"
        f" | saved ~{est_total:,} tok (in={est_in:,} out={est_out:,})"
        f" | cost {cost_str} | model={model_str}{session_suffix}{usage_label}"
    )


def record_savings_event(
    state_dir: Path | str,
    *,
    host: str,
    session_id: str,
    tool_name: str,
    decision: str,
    root_session_id: str | None = None,
    lever_ids: Sequence[str] = (),
    subtype: str | None = None,
    est_saved_input_tokens: int = 0,
    est_saved_output_tokens: int = 0,
    aux_input_tokens: int = 0,
    aux_output_tokens: int = 0,
    aux_cost_usd: float | None = None,
    aux_cost_known: bool | None = None,
    model: str | None = None,
    main_model: str | None = None,
    aux_model: str | None = None,
    reason_code: str | None = None,
    usd_to_cny_rate: float | None = None,
    measurement_kind: MeasurementKind | None = None,
) -> dict[str, Any]:
    """Append one redacted savings record to ``savings.jsonl`` and ``savings.log``."""
    state = Path(state_dir)
    clean_host = _clean_single_line(host, default="unknown", max_len=32).lower()
    clean_session = _clean_single_line(
        session_id, default="unknown", max_len=_MAX_FIELD_LEN
    )
    clean_root = _clean_single_line(
        root_session_id or session_id, default=clean_session, max_len=_MAX_FIELD_LEN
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
    scenario = _classify_scenario(clean_levers, clean_subtype, clean_reason)
    action_label = _action_label(clean_decision)

    est_in = _non_neg_int(est_saved_input_tokens)
    est_out = _non_neg_int(est_saved_output_tokens)
    est_total = est_in + est_out
    aux_in = _non_neg_int(aux_input_tokens)
    aux_out = _non_neg_int(aux_output_tokens)
    aux_total = aux_in + aux_out

    cost_est: CostEstimate = estimate_cost_dual(
        effective_main_model,
        input_tokens=est_in,
        output_tokens=est_out,
        state_dir=state,
        usd_to_cny_rate=usd_to_cny_rate,
    )
    cost_known = cost_est.usd is not None
    est_usd = cost_est.usd if cost_est.usd is not None else 0.0
    est_cny = cost_est.cny
    fx_rate = cost_est.usd_to_cny_rate

    aux_usd = _estimate_aux_usd(clean_aux_model, aux_in, aux_out, aux_cost_usd, aux_cost_known)
    net_tokens = est_total - aux_total
    net_usd = round(est_usd - aux_usd, 8) if aux_usd is not None else None
    net_cny = round(net_usd * fx_rate, 8) if cost_known and net_usd is not None else None

    record: dict[str, Any] = {
        "ts": _utc_now_iso(),
        "accounting_kind": "heuristic_estimate",
        "host": clean_host,
        "session_id": clean_session,
        "root_session_id": clean_root,
        "tool_name": clean_tool,
        "decision": clean_decision,
        "action_label": action_label,
        "scenario": scenario,
        "lever_ids": clean_levers,
        "subtype": clean_subtype,
        "est_saved_input_tokens": est_in,
        "est_saved_output_tokens": est_out,
        "est_saved_total_tokens": est_total,
        "est_saved_usd": est_usd,
        "est_saved_usd_known": cost_known,
        "est_saved_cny": est_cny,
        "cost_known": cost_known,
        "price_source": cost_est.price_source,
        "matched_model": cost_est.matched_model,
        "usd_to_cny_rate": fx_rate,
        "aux_input_tokens": aux_in,
        "aux_output_tokens": aux_out,
        "aux_total_tokens": aux_total,
        "aux_cost_usd": aux_usd,
        "aux_cost_known": aux_usd is not None,
        "net_saved_tokens": net_tokens,
        "net_saved_usd": net_usd,
        "net_saved_cny": net_cny,
        "main_model": effective_main_model,
        "aux_model": clean_aux_model,
        "model": effective_main_model,
        "reason_code": clean_reason,
    }
    if measurement_kind in ("measured", "estimated", "unavailable"):
        record["measurement_kind"] = measurement_kind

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
    est_saved_usd: float | None = None,
    est_saved_cny: float | None = None,
    net_saved_cny: float | None = None,
    usd_to_cny_rate: float | None = None,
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
            net_saved_cny,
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

    del est_saved_usd, est_saved_cny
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
    n_usd = _optional_float(
        summary.get("net_saved_usd", 0.0) if net_saved_usd is None else net_saved_usd
    )
    fx_rate = (
        _optional_float(usd_to_cny_rate)
        or _optional_float(summary.get("usd_to_cny_rate"))
        or get_usd_to_cny_rate()
    )
    if n_usd is None:
        currency = "N/A"
    elif net_saved_cny is not None:
        n_cny = _finite_float(net_saved_cny)
    elif net_saved_usd is None and "net_saved_cny" in summary:
        raw_sum_cny = _finite_float(summary.get("net_saved_cny"))
        n_cny = (
            raw_sum_cny
            if (raw_sum_cny != 0.0 or n_usd == 0.0)
            else round(n_usd * fx_rate, 8)
        )
    else:
        n_cny = round(n_usd * fx_rate, 8)
    if n_usd is not None:
        currency = f"{_format_usd(n_usd)} / {_format_cny(n_cny)}"

    usage_label = " | usage estimated" if summary.get("measurement_kind") == "estimated" else ""

    line = (
        f"[{_utc_now_iso()}] [SESSION-SUMMARY] [{clean_host}]"
        f" session={clean_session} reason={clean_reason}"
        f" | interventions={n_int} (blocks={n_blk})"
        f" | est_saved={n_est} tok | aux={n_aux} tok"
        f" | net_saved={n_net:+d} tok ({currency}){usage_label}"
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
    est_saved_usd: float | None = None,
    est_saved_cny: float | None = None,
    aux_tokens: int | None = None,
    net_saved_tokens: int | None = None,
    net_saved_usd: float | None = None,
    net_saved_cny: float | None = None,
    fail_open_total: int | None = None,
    usd_to_cny_rate: float | None = None,
) -> dict[str, Any]:
    """Atomically write compact ``status.json`` (<350B, ``0600``) for passive pills."""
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
            est_saved_usd,
            est_saved_cny,
            aux_tokens,
            net_saved_tokens,
            net_saved_usd,
            net_saved_cny,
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

    fx_rate = (
        _optional_float(usd_to_cny_rate)
        or _optional_float(summary.get("usd_to_cny_rate"))
        or get_usd_to_cny_rate()
    )
    has_summary_events = _non_neg_int(summary.get("interventions")) > 0
    eff_est_usd = round(
        _non_neg_float(
            summary.get("est_saved_usd")
            if est_saved_usd is None
            else est_saved_usd
        ),
        6,
    )
    if est_saved_cny is not None:
        eff_est_cny = round(_non_neg_float(est_saved_cny), 6)
    elif est_saved_usd is None and has_summary_events:
        eff_est_cny = round(_non_neg_float(summary.get("est_saved_cny")), 6)
    else:
        eff_est_cny = round(eff_est_usd * fx_rate, 6)

    raw_net_usd = _optional_float(
        summary.get("net_saved_usd", 0.0) if net_saved_usd is None else net_saved_usd
    )
    eff_net_usd = round(raw_net_usd, 6) if raw_net_usd is not None else None
    if eff_net_usd is None:
        eff_net_cny = None
    elif net_saved_cny is not None:
        eff_net_cny = round(_finite_float(net_saved_cny), 6)
    elif net_saved_usd is None and summary.get("net_saved_cny") is not None:
        eff_net_cny = round(summary["net_saved_cny"], 6)
    else:
        eff_net_cny = round(eff_net_usd * fx_rate, 6)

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
        "est_saved_usd": eff_est_usd,
        "est_saved_cny": eff_est_cny,
        "aux_tokens": _non_neg_int(
            summary.get("aux_tokens") if aux_tokens is None else aux_tokens
        ),
        "net_saved_tokens": _finite_int(
            summary.get("net_saved_tokens")
            if net_saved_tokens is None
            else net_saved_tokens
        ),
        "net_saved_usd": eff_net_usd,
        "net_saved_cny": eff_net_cny,
        "fail_open_total": fail_open_val,
        "updated_at": _utc_now_iso(),
    }
    atomic_write_json(snap_path, payload, compact=True)
    return payload


def _empty_bucket() -> dict[str, Any]:
    return {
        "interventions": 0,
        "blocks": 0,
        "nudges": 0,
        "est_saved_tokens": 0,
        "est_saved_usd": 0.0,
        "est_saved_cny": 0.0,
        "unknown_cost_events": 0,
        "aux_tokens": 0,
        "aux_cost_known": True,
        "net_saved_tokens": 0,
        "net_saved_usd": 0.0,
        "net_saved_cny": 0.0,
    }


def _add_net_cost(bucket: dict[str, Any], usd: float | None, cny: float | None) -> None:
    if usd is None or cny is None:
        bucket["aux_cost_known"] = False
        bucket["net_saved_usd"] = bucket["net_saved_cny"] = None
    elif bucket["aux_cost_known"]:
        bucket["net_saved_usd"] = round(bucket["net_saved_usd"] + usd, 8)
        bucket["net_saved_cny"] = round(bucket["net_saved_cny"] + cny, 8)


def _record_measurement_kind(bucket: dict[str, Any], kind: Any) -> None:
    # An estimate anywhere in the summary makes the combined usage estimated.
    if kind == "estimated" or (
        kind == "measured" and bucket.get("measurement_kind") != "estimated"
    ) or (kind == "unavailable" and "measurement_kind" not in bucket):
        bucket["measurement_kind"] = kind


def _accumulate_bucket(
    bucket: dict[str, Any],
    *,
    is_block: bool,
    est_tokens: int,
    est_usd: float,
    est_cny: float,
    cost_known: bool,
    aux_tokens: int,
    net_tokens: int,
    net_usd: float | None,
    net_cny: float | None,
    measurement_kind: str | None,
) -> None:
    bucket["interventions"] += 1
    if is_block:
        bucket["blocks"] += 1
    else:
        bucket["nudges"] += 1
    bucket["est_saved_tokens"] += est_tokens
    if cost_known:
        bucket["est_saved_usd"] = round(bucket["est_saved_usd"] + est_usd, 8)
        bucket["est_saved_cny"] = round(bucket["est_saved_cny"] + est_cny, 8)
    else:
        bucket["unknown_cost_events"] += 1
    bucket["aux_tokens"] += aux_tokens
    bucket["net_saved_tokens"] += net_tokens
    _add_net_cost(bucket, net_usd, net_cny)
    _record_measurement_kind(bucket, measurement_kind)


def summarize_savings(
    state_dir: Path,
    *,
    session_id: str | None = None,
    host: str | None = None,
    tail: int = 20,
) -> dict[str, Any]:
    """Summarize savings events and reconcile auxiliary usage with the session ledger."""
    state = Path(state_dir)
    jsonl_file = savings_jsonl_path(state)
    log_file = savings_log_path(state)
    default_fx = get_usd_to_cny_rate()

    host_filter = (
        host.strip().lower() if isinstance(host, str) and host.strip() else None
    )
    session_filter = (
        _clean_single_line(session_id, default="unknown", max_len=_MAX_FIELD_LEN)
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
    aux_input_total = 0
    aux_output_total = 0
    aux_cost_usd_total = 0.0
    effective_fx = default_fx

    by_scenario: dict[str, dict[str, Any]] = {}
    by_host: dict[str, dict[str, Any]] = {}
    by_host_model: dict[str, dict[str, Any]] = {}
    by_session: dict[str, dict[str, Any]] = {}
    event_aux_by_root: dict[str, tuple[int, int, int, float, float]] = {}

    for ev in matched:
        ev_host = str(ev.get("host") or "unknown").strip().lower() or "unknown"
        ev_session = str(ev.get("session_id") or "unknown").strip() or "unknown"
        ev_root = str(ev.get("root_session_id") or "").strip() or ev_session
        ev_model = _clean_optional_str(ev.get("model"), max_len=64) or "unknown"
        is_block = _is_block_decision(ev.get("decision"))

        raw_levers = ev.get("lever_ids")
        levers = (
            [str(x) for x in raw_levers if x]
            if isinstance(raw_levers, Sequence)
            and not isinstance(raw_levers, (str, bytes))
            else []
        )
        ev_scenario = _clean_single_line(
            ev.get("scenario")
            or _classify_scenario(
                levers,
                _clean_optional_str(ev.get("subtype"), max_len=48),
                _clean_optional_str(ev.get("reason_code"), max_len=64),
            ),
            default="execution-guard",
            max_len=32,
        )

        ev_fx = _optional_float(ev.get("usd_to_cny_rate")) or default_fx
        effective_fx = ev_fx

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
        cost_known = bool(ev.get(
            "cost_known", ev.get("est_saved_usd_known", ev.get("est_saved_usd") is not None)
        ))
        est_usd = _non_neg_float(ev.get("est_saved_usd")) if cost_known else 0.0
        raw_est_cny = _optional_float(ev.get("est_saved_cny"))
        est_cny = (
            raw_est_cny
            if (cost_known and raw_est_cny is not None)
            else (round(est_usd * ev_fx, 8) if cost_known else 0.0)
        )
        aux_usd = _optional_float(ev.get("aux_cost_usd", 0.0))
        if ev.get("aux_cost_known") is False:
            aux_usd = None
        aux_cny = round(aux_usd * ev_fx, 8) if aux_usd is not None else None

        est_saved_input_total += est_in
        est_saved_output_total += est_out
        aux_input_total += aux_in
        aux_output_total += aux_out
        aux_cost_usd_total = round(aux_cost_usd_total + (aux_usd or 0.0), 8)

        acc_kwargs = {
            "is_block": is_block,
            "est_tokens": est_total,
            "est_usd": est_usd,
            "est_cny": est_cny,
            "cost_known": cost_known,
            "aux_tokens": aux_total,
            "net_tokens": est_total - aux_total,
            "net_usd": round(est_usd - aux_usd, 8) if aux_usd is not None else None,
            "net_cny": round(est_cny - aux_cny, 8) if aux_cny is not None else None,
            "measurement_kind": ev.get("measurement_kind"),
        }
        _accumulate_bucket(totals, **acc_kwargs)

        scen_bucket = by_scenario.setdefault(ev_scenario, _empty_bucket())
        _accumulate_bucket(scen_bucket, **acc_kwargs)

        host_bucket = by_host.setdefault(ev_host, _empty_bucket())
        _accumulate_bucket(host_bucket, **acc_kwargs)

        hm_key = f"{ev_host} ({ev_model})"
        hm_bucket = by_host_model.setdefault(
            hm_key, {"host": ev_host, "model": ev_model, **_empty_bucket()}
        )
        _accumulate_bucket(hm_bucket, **acc_kwargs)

        sess_bucket = by_session.setdefault(
            ev_session,
            {"host": ev_host, "model": ev_model, **_empty_bucket()},
        )
        _accumulate_bucket(sess_bucket, **acc_kwargs)
        logged_in, logged_out, logged_tokens, logged_usd, _ = event_aux_by_root.get(
            ev_root, (0, 0, 0, 0.0, default_fx)
        )
        event_aux_by_root[ev_root] = (
            logged_in + aux_in,
            logged_out + aux_out,
            logged_tokens + aux_total,
            round(logged_usd + (aux_usd or 0.0), 8),
            ev_fx,
        )

    try:
        ledger_sessions = SessionLedgerStore(state).list_sessions()
    except (OSError, ValueError):
        ledger_sessions = []
    for entry in ledger_sessions:
        ledger_sid = entry.get("root_session_id")
        usage = entry.get("aux_usage")
        if not isinstance(ledger_sid, str):
            continue
        sid = _clean_single_line(ledger_sid, default="unknown", max_len=_MAX_FIELD_LEN)
        if session_filter is not None and sid != session_filter:
            continue
        sess_bucket = by_session.get(sid)
        ledger_host = str(
            entry.get("host") or (sess_bucket or {}).get("host") or "unknown"
        )
        ledger_host = ledger_host.strip().lower() or "unknown"
        if host_filter is not None and ledger_host != host_filter:
            continue

        baseline = entry.get("baseline_usage")
        if isinstance(baseline, Mapping) and baseline.get("measurement_kind") in (
            "measured", "estimated", "unavailable"
        ):
            sess_bucket = by_session.setdefault(
                sid, {"host": ledger_host, "model": "unknown", **_empty_bucket()},
            )
            host_bucket = by_host.setdefault(ledger_host, _empty_bucket())
            for bucket in (totals, sess_bucket, host_bucket):
                _record_measurement_kind(bucket, baseline["measurement_kind"])
        if not isinstance(usage, Mapping):
            continue

        ledger_in = _non_neg_int(
            usage.get("input_tokens", usage.get("aux_input_tokens"))
        )
        ledger_out = _non_neg_int(
            usage.get("output_tokens", usage.get("aux_output_tokens"))
        )
        ledger_tokens = _non_neg_int(
            usage.get("total_tokens", usage.get("aux_total_tokens", ledger_in + ledger_out))
        )
        calls = usage.get("calls_total", usage.get("calls"))
        ledger_usd = _optional_float(usage.get("cost_usd", usage.get("aux_cost_usd")))
        if not ledger_tokens and (calls == 0 or not usage):
            ledger_usd = 0.0
        elif usage.get("cost_known") is False:
            ledger_usd = None
        logged_in, logged_out, logged_tokens, logged_usd, root_fx = event_aux_by_root.get(
            sid, (0, 0, 0, 0.0, default_fx)
        )
        # Ledger totals include overhead already attached to intervention rows.
        # Apply only the difference for each root, including its child rows.
        extra_tokens = max(0, ledger_tokens - logged_tokens)
        extra_usd = (
            round(max(0.0, ledger_usd - logged_usd), 8) if ledger_usd is not None else None
        )
        aux_input_total += max(0, ledger_in - logged_in)
        aux_output_total += max(0, ledger_out - logged_out)
        aux_cost_usd_total = round(aux_cost_usd_total + (extra_usd or 0.0), 8)
        if extra_tokens or extra_usd != 0.0:
            sess_bucket = by_session.setdefault(
                sid, {"host": ledger_host, "model": "unknown", **_empty_bucket()},
            )
            host_bucket = by_host.setdefault(ledger_host, _empty_bucket())
            for bucket in (totals, sess_bucket, host_bucket):
                bucket["aux_tokens"] += extra_tokens
                bucket["net_saved_tokens"] -= extra_tokens
                _add_net_cost(
                    bucket,
                    -extra_usd if extra_usd is not None else None,
                    -extra_usd * root_fx if extra_usd is not None else None,
                )

    recent_events = matched[-tail_n:] if tail_n > 0 else []

    aux_cost_known = totals["aux_cost_known"]
    aux_cost_cny = (
        round(totals["est_saved_cny"] - totals["net_saved_cny"], 8) if aux_cost_known else None
    )
    # Keep mixed-price lower bounds and empty totals. A wholly unpriced bucket
    # has no monetary savings estimate, even when its judge cost is known.
    for group in ((totals,), by_scenario.values(), by_host.values(), by_host_model.values(), by_session.values()):
        for bucket in group:
            if 0 < bucket["unknown_cost_events"] == bucket["interventions"]:
                bucket["net_saved_usd"] = bucket["net_saved_cny"] = None
    return {
        "interventions": totals["interventions"],
        "blocks": totals["blocks"],
        "nudges": totals["nudges"],
        "est_saved_input_tokens": est_saved_input_total,
        "est_saved_output_tokens": est_saved_output_total,
        "est_saved_tokens": totals["est_saved_tokens"],
        "est_saved_usd": totals["est_saved_usd"],
        "est_saved_cny": totals["est_saved_cny"],
        "unknown_cost_events": totals["unknown_cost_events"],
        "usd_to_cny_rate": effective_fx,
        "aux_input_tokens": aux_input_total,
        "aux_output_tokens": aux_output_total,
        "aux_tokens": totals["aux_tokens"],
        "aux_cost_known": aux_cost_known,
        "aux_cost_usd": aux_cost_usd_total if aux_cost_known else None,
        "aux_cost_cny": aux_cost_cny,
        "net_saved_tokens": totals["net_saved_tokens"],
        "net_saved_usd": totals["net_saved_usd"],
        "net_saved_cny": totals["net_saved_cny"],
        "measurement_kind": totals.get("measurement_kind"),
        "by_scenario": dict(
            sorted(
                by_scenario.items(),
                key=lambda kv: (
                    -int(kv[1].get("est_saved_tokens", 0)),
                    kv[0],
                ),
            )
        ),
        "by_host": dict(sorted(by_host.items())),
        "by_host_model": dict(sorted(by_host_model.items())),
        "by_session": by_session,
        "recent_events": recent_events,
        "log_path": str(log_file),
        "jsonl_path": str(jsonl_file),
    }


def _bucket_cost_text(
    stats: Mapping[str, Any], fx_rate: float
) -> str:
    interventions = _non_neg_int(stats.get("interventions"))
    unknown = _non_neg_int(stats.get("unknown_cost_events"))
    if interventions > 0 and unknown >= interventions:
        return "cost N/A"
    usd = _non_neg_float(stats.get("est_saved_usd"))
    cny = _optional_float(stats.get("est_saved_cny"))
    base = _format_dual_cost(usd, cny, cost_known=True, fx_rate=fx_rate)
    if unknown > 0:
        return f"{base} (+{unknown} unpriced)"
    return base


def format_savings_report(summary: Mapping[str, Any]) -> str:
    """Format a ``summarize_savings()`` dictionary for crisp terminal display."""
    interventions = _non_neg_int(summary.get("interventions"))
    blocks = _non_neg_int(summary.get("blocks"))
    nudges = (
        _non_neg_int(summary.get("nudges"))
        if "nudges" in summary
        else max(0, interventions - blocks)
    )
    est_in = _non_neg_int(summary.get("est_saved_input_tokens"))
    est_out = _non_neg_int(summary.get("est_saved_output_tokens"))
    est_tokens = _non_neg_int(summary.get("est_saved_tokens"))
    fx_rate = _optional_float(summary.get("usd_to_cny_rate")) or get_usd_to_cny_rate()
    log_path = summary.get("log_path")

    cost_line = _bucket_cost_text(summary, fx_rate)

    lines = [
        "TokenGuard Savings Summary",
        "==========================",
        f"Interventions : {interventions} (prevented: {blocks}, nudges: {nudges})",
        f"Est. Saved    : ~{est_tokens:,} tok (in={est_in:,}, out={est_out:,})",
        f"Est. Cost     : {cost_line} (conservative lower bound; 1 USD = {fx_rate:.2f} CNY)",
    ]
    if summary.get("aux_cost_known") is False:
        lines.append(f"Net Saved     : {_finite_int(summary.get('net_saved_tokens')):+,} tok (N/A, unknown judge cost)")
    elif summary.get("net_saved_usd", 0.0) is None:
        lines.append(f"Net Saved     : {_finite_int(summary.get('net_saved_tokens')):+,} tok (N/A)")

    by_scenario = summary.get("by_scenario")
    if isinstance(by_scenario, Mapping) and by_scenario:
        lines.append("")
        lines.append("By Scenario:")
        for scen_name, stats in by_scenario.items():
            if not isinstance(stats, Mapping):
                continue
            lines.append(
                f"  - {scen_name:<18}: {_non_neg_int(stats.get('interventions'))} interventions"
                f" | ~{_non_neg_int(stats.get('est_saved_tokens')):,} tok"
                f" | {_bucket_cost_text(stats, fx_rate)}"
            )

    by_host_model = summary.get("by_host_model")
    if isinstance(by_host_model, Mapping) and by_host_model:
        lines.append("")
        lines.append("By Host & Model:")
        for hm_name, stats in sorted(by_host_model.items()):
            if not isinstance(stats, Mapping):
                continue
            lines.append(
                f"  - {hm_name}: {_non_neg_int(stats.get('interventions'))} interventions"
                f" (prevented: {_non_neg_int(stats.get('blocks'))})"
                f" | ~{_non_neg_int(stats.get('est_saved_tokens')):,} tok"
                f" | {_bucket_cost_text(stats, fx_rate)}"
            )
    else:
        by_host = summary.get("by_host")
        if isinstance(by_host, Mapping) and by_host:
            lines.append("")
            lines.append("By Host:")
            for host_name, stats in sorted(by_host.items()):
                if not isinstance(stats, Mapping):
                    continue
                lines.append(
                    f"  - {host_name}: {_non_neg_int(stats.get('interventions'))} interventions"
                    f" (prevented: {_non_neg_int(stats.get('blocks'))})"
                    f" | ~{_non_neg_int(stats.get('est_saved_tokens')):,} tok"
                    f" | {_bucket_cost_text(stats, fx_rate)}"
                )

    by_session = summary.get("by_session")
    if isinstance(by_session, Mapping) and by_session:
        lines.append("")
        lines.append("By Session:")
        for sid, stats in by_session.items():
            if not isinstance(stats, Mapping):
                continue
            s_host = str(stats.get("host") or "unknown")
            usage_label = " | usage estimated" if stats.get("measurement_kind") == "estimated" else ""
            lines.append(
                f"  - {sid} [{s_host}]: {_non_neg_int(stats.get('interventions'))} interventions"
                f" | ~{_non_neg_int(stats.get('est_saved_tokens')):,} tok"
                f" | {_bucket_cost_text(stats, fx_rate)}{usage_label}"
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

    lines.append("")
    lines.append(
        "Note: Conservative lower-bound estimate from avoided immediate steps;"
        " downstream loop/rollback savings are not overstated."
    )
    if log_path:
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
