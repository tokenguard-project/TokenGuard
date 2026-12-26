"""Homogeneous trace adapter, faithful More-with-Less budget controller, and external run writer.

Aligns 100% with the Stage 1 Dual-Reviewed Blueprint:
- Unified event stream path: ``telemetry/events.jsonl`` (every tool_result carries
  ``pre_compression=True``, and CoACT preserves the raw pre-compression tool output
  in ``pre_compression_content`` and ``output`` for unbiased RQ3 offline rescanning).
- Unified external baseline convergence JSON path:
  ``E:\\rq4-experiments\\runs\\<batch_id>\\external_baselines\\<baseline_id>_<arm>_<task_id>_r<repeat>_<run_id>.json``
  with explicit ``arm in {"framework_native", "baseline_method"}`` and ``run_id``.
- Faithful ``More with Less [ICSE'26]`` controller: per-turn remaining-turn reminder
  + exactly 1 dynamic extension (never degenerating to fixed hard-stop).
- Unified follow-up auto-reply protocol (``protocols/02`` L19, max 3 turns).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import telemetry_proxy

FOLLOWUP_AUTO_REPLY: Final[str] = "请按初始需求自行决定并给出完整分析与方案"
MAX_FOLLOWUP_TURNS: Final[int] = 3
EXTERNAL_BASELINE_IDS: Final[frozenset[str]] = frozenset(
    {"more_with_less", "graphectory", "coact", "supervisor_agent"}
)
BASELINE_DISPLAY_NAMES: Final[dict[str, str]] = {
    "more_with_less": "More with Less",
    "graphectory": "Graphectory",
    "coact": "CoACT",
    "supervisor_agent": "SupervisorAgent",
}
EXTERNAL_ARMS: Final[frozenset[str]] = frozenset({"framework_native", "baseline_method"})

_HOST_BUCKET_ROLES: Final[frozenset[str]] = frozenset(
    {"main_agent", "subagent", "title", "compaction"}
)


def normalize_windows_cwd(cwd: str | None) -> str:
    """Normalize Windows/POSIX cwd for loop signature parity (lowercase drive, '/', no trailing '/')."""
    if not cwd:
        return ""
    norm = cwd.strip().replace("\\", "/")
    if len(norm) >= 2 and norm[1] == ":" and norm[0].isalpha():
        norm = norm[0].lower() + norm[1:]
    return norm.rstrip("/") or "/"


def canonical_tool_call_signature(
    tool_name: str, arguments: Any, cwd: str | None = None
) -> str:
    """Build deterministic canonical signature for loop-count calculation."""
    norm_cwd = normalize_windows_cwd(cwd)
    if isinstance(arguments, Mapping):
        norm_args: Any = {}
        for k in sorted(arguments.keys()):
            v = arguments[k]
            if isinstance(v, str) and ("\\" in v or k in {"path", "file_path", "cwd", "workdir"}):
                norm_args[k] = normalize_windows_cwd(v)
            else:
                norm_args[k] = v
    else:
        norm_args = str(arguments or "").strip()
    return json.dumps(
        {"tool": tool_name.strip().casefold(), "args": norm_args, "cwd": norm_cwd},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


@dataclass
class MoreWithLessBudgetController:
    """Faithful ``More with Less [ICSE'26]`` turn controller.

    Emits a per-turn remaining-turns reminder and grants at most 1 dynamic extension
    when the agent reaches the initial budget ceiling without finishing.
    """

    initial_turn_budget: int
    extension_turns: int
    allow_single_extension: bool = True
    turns_used: int = 0
    extension_used: bool = False

    def __post_init__(self) -> None:
        if self.initial_turn_budget < 1:
            raise ValueError("initial_turn_budget must be >= 1")
        if self.extension_turns < 1:
            raise ValueError("extension_turns must be >= 1")

    @property
    def active_turn_limit(self) -> int:
        return self.initial_turn_budget + (self.extension_turns if self.extension_used else 0)

    def on_turn_start(self, *, agent_requests_extension: bool = False) -> dict[str, Any]:
        """Advance one turn, emitting remaining-turn reminder or granting the 1 dynamic extension."""
        if self.turns_used >= self.active_turn_limit:
            if self.allow_single_extension and not self.extension_used and agent_requests_extension:
                self.extension_used = True
            else:
                return {
                    "action": "stop",
                    "remaining_turns": 0,
                    "extension_used": self.extension_used,
                    "reminder": None,
                }
        self.turns_used += 1
        remaining = max(0, self.active_turn_limit - self.turns_used)
        reminder = (
            f"[Budget Reminder] Turn {self.turns_used}/{self.active_turn_limit} "
            f"({remaining} turns remaining"
            + ("; 1 dynamic extension available if needed" if (self.allow_single_extension and not self.extension_used) else "")
            + ")."
        )
        return {
            "action": "continue",
            "remaining_turns": remaining,
            "extension_used": self.extension_used,
            "reminder": reminder,
        }


def should_send_followup_reply(
    assistant_text: str,
    *,
    workspace_changed: bool,
    followups_sent: int,
) -> str | None:
    """Return unified auto-reply when an agent only asks clarifying questions (max 3 turns)."""
    if followups_sent >= MAX_FOLLOWUP_TURNS or workspace_changed:
        return None
    text = assistant_text.strip()
    if not text:
        return None
    q_count = text.count("?") + text.count("？")
    asks_clarification = bool(
        q_count >= 1
        and (
            len(text) < 900
            or re.search(
                r"(?:please\s+clarify|could\s+you\s+confirm|before\s+i\s+proceed|welche\s+version|bitte\s+klären|请确认|请问)",
                text,
                re.IGNORECASE,
            )
        )
    )
    return FOLLOWUP_AUTO_REPLY if asks_clarification else None


def adapt_external_steps_to_canonical_events(
    *,
    baseline_id: str,
    trace_id: str,
    steps: Sequence[Mapping[str, Any]],
    events_out_path: Path,
) -> list[dict[str, Any]]:
    """Convert raw external harness steps into unified ``telemetry/events.jsonl``.

    Guarantees ``pre_compression=True`` on all tool results and preserves CoACT's
    uncompressed raw output in ``pre_compression_content`` and ``output``.
    """
    if baseline_id not in EXTERNAL_BASELINE_IDS:
        raise ValueError(f"unknown baseline_id={baseline_id!r}")

    canonical: list[dict[str, Any]] = []
    order = 0
    for idx, step in enumerate(steps):
        actor = str(step.get("actor") or "main_agent")
        raw_tool_name = str(step.get("tool_name") or step.get("action_tool") or "").strip()
        raw_args = step.get("arguments", {})
        args_dict = dict(raw_args) if isinstance(raw_args, Mapping) else raw_args
        tool_name = raw_tool_name
        if (
            raw_tool_name.casefold() == "str_replace_based_edit_tool"
            and isinstance(args_dict, dict)
            and str(args_dict.get("command") or "").strip().casefold() == "create"
        ):
            tool_name = "create_file"
            for obsolete_key in ("old_str", "new_str"):
                if args_dict.get(obsolete_key) in (None, ""):
                    args_dict.pop(obsolete_key, None)

        call_id = str(step.get("call_id") or f"{baseline_id}_call_{idx + 1}")
        executed = step.get("executed", True) is not False
        raw_status = str(step.get("status") or ("success" if executed else "denied")).strip().casefold()
        is_trunc = step.get("truncated") is True or step.get("is_truncated") is True
        if raw_status in {"ok", "success", "succeeded", "completed"}:
            status = "success"
            result_status = "truncated" if is_trunc else "complete"
        elif raw_status in {"error", "failed", "failure"}:
            status = "error"
            result_status = "error"
        elif raw_status in {"denied", "blocked", "refused", "cancelled", "unstarted"}:
            status = "denied"
            result_status = "denied"
        else:
            status = raw_status or ("success" if executed else "denied")
            result_status = str(step.get("result_status") or ("truncated" if is_trunc else status))
        cwd = step.get("cwd")

        if tool_name:
            order += 1
            canonical.append(
                {
                    "event_id": f"{trace_id}_ev_{order:05d}",
                    "trace_id": trace_id,
                    "order_key": [order],
                    "kind": "tool_call",
                    "actor": actor,
                    "source_ref": {"actor": actor},
                    "tool_name_raw": tool_name,
                    "arguments": args_dict,
                    "call_id": call_id,
                    "cwd": normalize_windows_cwd(str(cwd) if cwd else None),
                    "status": status,
                    "executed": executed,
                    "denied_before_start": not executed,
                    "events_source": "external_native_harness_log",
                }
            )
            has_raw_output = "raw_output" in step and step.get("raw_output") is not None
            is_compressed_step = (
                baseline_id == "coact"
                or step.get("compressed_output") is not None
                or step.get("compressed") is True
                or step.get("is_compressed") is True
            )
            if is_compressed_step and executed and not has_raw_output:
                raise ValueError(
                    f"missing_pre_compression_raw_output: baseline={baseline_id} "
                    f"step_idx={idx} call_id={call_id}"
                )
            if has_raw_output:
                raw_output = step["raw_output"]
            else:
                raw_output = step.get("output", "")
                if raw_output is None:
                    raw_output = ""
            compressed_output = step.get("compressed_output")
            order += 1
            res_row: dict[str, Any] = {
                "event_id": f"{trace_id}_ev_{order:05d}",
                "trace_id": trace_id,
                "order_key": [order],
                "kind": "tool_result",
                "actor": actor,
                "source_ref": {"actor": actor},
                "tool_name_raw": tool_name,
                "call_id": call_id,
                "status": status,
                "result_status": result_status,
                "executed": executed,
                "pre_compression": True,
                "pre_compression_content": str(raw_output),
                "content": str(raw_output),
                "output": str(raw_output),
                "events_source": "external_native_harness_log",
            }
            if compressed_output is not None:
                res_row["post_compression_content"] = str(compressed_output)
            canonical.append(res_row)

        asst_text = step.get("assistant_text")
        if isinstance(asst_text, str) and asst_text.strip():
            order += 1
            canonical.append(
                {
                    "event_id": f"{trace_id}_ev_{order:05d}",
                    "trace_id": trace_id,
                    "order_key": [order],
                    "kind": "message",
                    "role": "assistant",
                    "actor": actor,
                    "source_ref": {"actor": actor},
                    "content": asst_text,
                    "events_source": "external_native_harness_log",
                }
            )

    events_out_path.parent.mkdir(parents=True, exist_ok=True)
    events_out_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in canonical),
        encoding="utf-8",
    )
    return canonical


def compute_tool_and_loop_counts(events: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """Compute dual tool counts (executed + attempt) and per-(trace, actor) loop counts."""
    executed_count = 0
    attempt_count = 0
    exec_sigs: Counter[tuple[str, str, str]] = Counter()
    init_sigs: Counter[tuple[str, str, str]] = Counter()

    for ev in events:
        if ev.get("kind") != "tool_call":
            continue
        attempt_count += 1
        trace_id = str(ev.get("trace_id") or "")
        actor = str(ev.get("actor") or "main_agent")
        sig = canonical_tool_call_signature(
            str(ev.get("tool_name_raw") or ""),
            ev.get("arguments"),
            str(ev.get("cwd") or ""),
        )
        key = (trace_id, actor, sig)
        init_sigs[key] += 1
        if ev.get("executed", True) is not False and ev.get("denied_before_start") is not True:
            executed_count += 1
            exec_sigs[key] += 1

    loop_exec = sum(c - 1 for c in exec_sigs.values() if c >= 2)
    loop_init = sum(c - 1 for c in init_sigs.values() if c >= 2)
    return {
        "executed_tool_count": executed_count,
        "tool_attempt_count": attempt_count,
        "loop_count_executed": loop_exec,
        "loop_count_initiated": loop_init,
    }


def summarize_physical_requests(
    requests_jsonl: Path,
    *,
    pricing_data: Mapping[str, Any],
) -> dict[str, Any]:
    """Aggregate ``physical_requests.jsonl`` into M/X buckets and paper-closed M+X totals.

    Deduplicates pending (revision=0) and terminal (revision>=1) rows by attempt_id/request_id,
    keeping the highest revision per attempt and surfacing any unresolved pending attempts.
    """
    raw_rows: list[dict[str, Any]] = []
    if requests_jsonl.is_file():
        for ln in requests_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                raw_rows.append(json.loads(ln))

    dedup: dict[str, tuple[int, dict[str, Any]]] = {}
    order_keys: list[str] = []
    for idx, row in enumerate(raw_rows):
        key = str(row.get("attempt_id") or row.get("request_id") or f"__row_{idx}")
        rev = int(row.get("revision") if row.get("revision") is not None else 1)
        prev = dedup.get(key)
        if prev is None:
            order_keys.append(key)
            dedup[key] = (rev, row)
        elif rev >= prev[0]:
            dedup[key] = (rev, row)
    rows = [dedup[k][1] for k in order_keys]

    def _empty_bucket() -> dict[str, Any]:
        return {
            "uncached_input_tokens": 0,
            "cache_write_tokens": 0,
            "cache_read_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "attempt_count": 0,
            "cost_usd": 0.0,
        }

    m_bucket = _empty_bucket()
    x_bucket = _empty_bucket()
    billing_complete = len(rows) > 0
    open_pending_count = 0

    for row in rows:
        role = str(row.get("usage_role") or row.get("role") or "main_agent")
        target = m_bucket if role in _HOST_BUCKET_ROLES else x_bucket
        target["attempt_count"] += 1
        if row.get("lifecycle") == "pending" or row.get("status") == "pending":
            open_pending_count += 1
            billing_complete = False
            continue
        if row.get("billing_available") is not True:
            billing_complete = False
            continue
        uncached = int(row["cache_miss_tokens"])
        c_write = int(row.get("cache_write_tokens") or 0)
        c_read = int(row["cache_read_tokens"])
        out_tok = int(row["completion_tokens"])
        target["uncached_input_tokens"] += uncached
        target["cache_write_tokens"] += c_write
        target["cache_read_tokens"] += c_read
        target["output_tokens"] += out_tok
        target["total_tokens"] += uncached + c_write + c_read + out_tok
        cost = telemetry_proxy.compute_request_cost_usd(row, pricing_data)
        if cost is None:
            billing_complete = False
        else:
            target["cost_usd"] += cost

    u_all = (
        m_bucket["uncached_input_tokens"]
        + m_bucket["cache_write_tokens"]
        + x_bucket["uncached_input_tokens"]
        + x_bucket["cache_write_tokens"]
    )
    c_all = m_bucket["cache_read_tokens"] + x_bucket["cache_read_tokens"]
    o_all = m_bucket["output_tokens"] + x_bucket["output_tokens"]
    t_all = u_all + c_all + o_all
    assert t_all == m_bucket["total_tokens"] + x_bucket["total_tokens"]

    return {
        "billing_available": billing_complete,
        "open_pending_count": open_pending_count,
        "main_bucket_M": m_bucket,
        "aux_bucket_X": x_bucket,
        "table_display_M_plus_X": {
            "uncached_input_tokens": u_all,
            "cache_read_tokens": c_all,
            "output_tokens": o_all,
            "total_tokens": t_all,
            "tool_overhead_tokens": x_bucket["total_tokens"],
            "cost_usd": round(m_bucket["cost_usd"] + x_bucket["cost_usd"], 8)
            if billing_complete
            else None,
            "interaction_turns": m_bucket["attempt_count"] + x_bucket["attempt_count"],
        },
    }


def external_baseline_run_path(
    *,
    experiment_root: Path,
    batch_id: str,
    baseline_id: str,
    arm: Literal["framework_native", "baseline_method"],
    task_id: str,
    repeat: int,
    run_id: str,
) -> Path:
    """Build canonical non-overwriting path for ``external_baseline_run.json``."""
    if baseline_id not in EXTERNAL_BASELINE_IDS:
        raise ValueError(f"invalid baseline_id={baseline_id!r}")
    if arm not in EXTERNAL_ARMS:
        raise ValueError(f"invalid arm={arm!r}")
    if not re.fullmatch(r"T\d{4}_[A-Za-z0-9_.-]+", task_id):
        raise ValueError(f"task_id must use 4-digit format T0017_..., got {task_id!r}")
    fname = f"{baseline_id}_{arm}_{task_id}_r{repeat}_{run_id}.json"
    return experiment_root / "runs" / batch_id / "external_baselines" / fname


def write_external_baseline_run(
    *,
    experiment_root: Path,
    batch_id: str,
    baseline_id: str,
    native_harness: str,
    arm: Literal["framework_native", "baseline_method"],
    task_id: str,
    repeat: int,
    run_id: str,
    model_id: str,
    aux_model_id: str | None,
    artifact_modality: str,
    wall_time_sec: float,
    requests_jsonl: Path,
    events_jsonl: Path,
    pricing_data: Mapping[str, Any],
    binary_completed: bool | None,
    completed: bool = True,
    timed_out: bool = False,
    unnecessary_execution_events: int | None = None,
    rescan_mode: Literal["structure_only", "full"] = "structure_only",
    price_version: str = "v1",
    artifact_path: Path | None = None,
) -> Path:
    """Persist standardized ``external_baseline_run.json`` aligned with ``01b`` §3.4 & ``04``."""
    telemetry_proxy.assert_non_claude_target(model_id)
    if aux_model_id:
        telemetry_proxy.assert_non_claude_target(aux_model_id)

    events = [
        json.loads(ln)
        for ln in events_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    tool_stats = compute_tool_and_loop_counts(events)
    usage_summary = summarize_physical_requests(requests_jsonl, pricing_data=pricing_data)
    m_bucket = usage_summary["main_bucket_M"]
    x_bucket = usage_summary["aux_bucket_X"]
    disp = usage_summary["table_display_M_plus_X"]

    artifact_sha256: str | None = None
    artifact_path_str: str | None = None
    if artifact_path is not None:
        artifact_path_str = str(artifact_path)
        if artifact_path.is_file():
            artifact_sha256 = hashlib.sha256(artifact_path.read_bytes()).hexdigest()

    payload = {
        # Canonical 01b §3.4 fields for direct consumption by unified_table_aggregator.py
        "schema_version": "rq4-external-baseline-v1",
        "baseline_name": BASELINE_DISPLAY_NAMES[baseline_id],
        "baseline_id": baseline_id,
        "framework_name": native_harness,
        "native_harness": native_harness,
        "arm": arm,
        "run_id": run_id,
        "batch_id": batch_id,
        "task_id": task_id,
        "model_revision": model_id,
        "model_id": model_id,
        "aux_model_id": aux_model_id,
        "price_version": price_version,
        "repeat_idx": int(repeat),
        "repeat": int(repeat),
        "usage_main": {
            "non_cached_input_tokens": int(m_bucket["uncached_input_tokens"]),
            "cache_write_tokens": int(m_bucket["cache_write_tokens"]),
            "cache_read_tokens": int(m_bucket["cache_read_tokens"]),
            "output_tokens": int(m_bucket["output_tokens"]),
        },
        "usage_tool_overhead": {
            "non_cached_input_tokens": int(x_bucket["uncached_input_tokens"]),
            "cache_write_tokens": int(x_bucket["cache_write_tokens"]),
            "cache_read_tokens": int(x_bucket["cache_read_tokens"]),
            "output_tokens": int(x_bucket["output_tokens"]),
        },
        "net_cost_usd": disp["cost_usd"],
        "host_llm_turns": int(m_bucket["attempt_count"]),
        "tool_llm_turns": int(x_bucket["attempt_count"]),
        "wall_time_sec": round(float(wall_time_sec), 3),
        "executed_tool_count": int(tool_stats["executed_tool_count"]),
        "tool_attempt_count": int(tool_stats["tool_attempt_count"]),
        "loop_count": int(tool_stats["loop_count_executed"]),
        "loop_count_executed": int(tool_stats["loop_count_executed"]),
        "loop_count_initiated": int(tool_stats["loop_count_initiated"]),
        "unnecessary_events_count": unnecessary_execution_events,
        "unnecessary_execution_events": unnecessary_execution_events,
        "rescan_mode": rescan_mode,
        "completed": bool(completed),
        "timed_out": bool(timed_out),
        "binary_completed": binary_completed,
        "artifact_modality": artifact_modality,
        "artifact_text_sha256": artifact_sha256,
        "artifact_path": artifact_path_str,
        "events_source": "external_native_harness_log",
        "usage_source": "local_transparent_telemetry_proxy",
        "events_jsonl": str(events_jsonl),
        "physical_requests_jsonl": str(requests_jsonl),
        **usage_summary,
    }
    out_path = external_baseline_run_path(
        experiment_root=experiment_root,
        batch_id=batch_id,
        baseline_id=baseline_id,
        arm=arm,
        task_id=task_id,
        repeat=repeat,
        run_id=run_id,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return out_path


__all__ = [
    "EXTERNAL_ARMS",
    "EXTERNAL_BASELINE_IDS",
    "FOLLOWUP_AUTO_REPLY",
    "MAX_FOLLOWUP_TURNS",
    "MoreWithLessBudgetController",
    "adapt_external_steps_to_canonical_events",
    "canonical_tool_call_signature",
    "compute_tool_and_loop_counts",
    "external_baseline_run_path",
    "normalize_windows_cwd",
    "should_send_followup_reply",
    "summarize_physical_requests",
    "write_external_baseline_run",
]
