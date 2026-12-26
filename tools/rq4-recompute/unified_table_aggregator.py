"""Unified 24x14 RQ4 results table aggregator and Markdown/CSV/JSON exporter (S1-05).

Implements the Stage 1 dual-reviewed 24-row x 14-column specification:
- Top 4 rows: external baselines on their original open-source frameworks
  (paired against each framework's own ``framework_native`` runs).
- Bottom 20 rows: 4 pinned hosts x 5 formal arms (``vanilla``, ``no_block``,
  ``no_remind``, ``no_balance``, ``full``). ``empty_plugin`` is strictly
  excluded from the 24-row formal table.
- Full-scope ``M + X`` closure on columns 1-4 so ``col1 + col2 + col3 == col4_outer``.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import re
import statistics
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, Final, Literal

from src.engine.agent_adapters.harness_identity import canonical_harness_name
from src.engine.modeling.metrics.rq4_accounting import ModelPrice, PricingTable
from src.engine.modeling.metrics.rq4_venue_metrics import (
    Run12Metrics,
    compute_run_12_metrics,
    normalized_levenshtein_similarity,
    serialize_run_artifact,
)

__all__ = [
    "BANNED_FORMAL_TERMS",
    "EXTERNAL_BASELINE_ROWS",
    "FORMAL_24X14_SCHEMA_VERSION",
    "FORMAL_ARM_ROWS",
    "FORMAL_HOST_ROWS",
    "TABLE_HEADERS",
    "aggregate_dev_strategy_comparison",
    "aggregate_unified_24x14_table",
    "compute_internal_diagnostics",
    "default_ds_peak_pricing_table",
    "render_unified_24x14_markdown",
    "summarize_similarity_by_task_and_host",
    "write_unified_24x14_csv",
]

_DS_PEAK_NON_CACHED_INPUT_PER_1M: Final[float] = 0.30
_DS_PEAK_CACHE_READ_PER_1M: Final[float] = 0.006
_DS_PEAK_CACHE_WRITE_PER_1M: Final[float] = 0.30
_DS_PEAK_OUTPUT_PER_1M: Final[float] = 1.20
_DS_PEAK_MODEL_ALIASES: Final[tuple[str, ...]] = (
    "deepseek-chat",
    "deepseek-flash",
    "deepseek-v4-flash",
    "deepseek-reasoner",
    "deepseek/deepseek-flash",
    "deepseek-official/deepseek-flash",
)
_SCALE_TIER_KEYS: Final[tuple[str, ...]] = (
    "tier0_short",
    "tier1_routine",
    "tier2_complex",
    "tier3_heavy",
)
FORMAL_24X14_SCHEMA_VERSION: Final[str] = "rq4-unified-24x14-v1"

def default_ds_peak_pricing_table() -> PricingTable:
    """Return the unified DeepSeek public ``ds_peak`` pricing table."""
    prices = [
        ModelPrice(
            model_id=model_id,
            input_per_1m=_DS_PEAK_NON_CACHED_INPUT_PER_1M,
            cache_read_per_1m=_DS_PEAK_CACHE_READ_PER_1M,
            cache_write_per_1m=_DS_PEAK_CACHE_WRITE_PER_1M,
            output_per_1m=_DS_PEAK_OUTPUT_PER_1M,
            price_version="v1",
        )
        for model_id in _DS_PEAK_MODEL_ALIASES
    ]
    return PricingTable(prices)

BANNED_FORMAL_TERMS: Final[tuple[str, ...]] = (
    "行为治理",
    "运行效率",
    "运营效率",
    "成败转移",
    "违反用户明确要求次数",
    "含事件轨迹占比",
    "Trace 占比",
    "采纳率",
    "送达率",
    "空插件组",
    "非劣效",
    "提示词约束",
    "瀑布图",
    "局部命中率",
    "命中率",
)

TABLE_HEADERS: Final[tuple[str, ...]] = (
    "框架 / 宿主",
    "方法 / 组别",
    "未命中输入 Token",
    "缓存读取 Token",
    "输出 Token",
    "总 Token（工具开销）",
    "费用 $（节省率）",
    "交互轮次",
    "运行时间 (s)",
    "工具调用次数",
    "循环数",
    "非必要执行事件数",
    "任务完成率 (%)",
    "输出相似度 (%)",
)

EXTERNAL_BASELINE_ROWS: Final[tuple[tuple[str, str, str, str], ...]] = (
    ("TRAE Agent", "More with Less", "trae_agent", "more_with_less"),
    ("SWE-agent", "Graphectory", "swe_agent", "graphectory"),
    ("mini-swe-agent", "CoACT (+4B 压缩器)", "mini_swe_agent", "coact"),
    ("Smolagents", "SupervisorAgent", "smolagents", "supervisor_agent"),
)

FORMAL_HOST_ROWS: Final[tuple[tuple[str, str], ...]] = (
    ("Claude Code 2.1.335.0", "claude"),
    ("Codex 0.160.0", "codex"),
    ("OpenCode V2.1.2", "opencode"),
    ("DSH 0.2.3-alpha.3", "dsh"),
)
_HOST_DISPLAY_BY_KEY: Final[dict[str, str]] = {
    host_key: host_disp for host_disp, host_key in FORMAL_HOST_ROWS
}

_CODEMOD_SUBSET_TASK_COUNT: Final[int] = 10
_CODEMOD_TASK_ID_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"T[0-9]{4}_[A-Za-z0-9_.-]+"
)
_CODEMOD_EXTERNAL_BASELINES: Final[tuple[tuple[str, str], ...]] = (
    ("trae_agent", "more_with_less"),
    ("swe_agent", "graphectory"),
    ("mini_swe_agent", "coact"),
)
_SUPERVISOR_AGENT_BASELINE: Final[tuple[str, str]] = (
    "smolagents",
    "supervisor_agent",
)

FORMAL_ARM_ROWS: Final[tuple[tuple[str, str], ...]] = (
    ("原生组", "vanilla"),
    ("Method 1", "no_block"),
    ("Method 2", "no_remind"),
    ("Method 3", "no_balance"),
    ("本方法", "full"),
)

_FORMAL_CANONICAL_VARIANTS: Final[frozenset[str]] = frozenset(
    {
        "native",
        "vanilla",
        "full",
        "ours_full",
        "tokenguard",
        "no_block",
        "no_remind",
        "no_balance",
    }
)


def _is_dev_strategy_variant(variant: str, arm: str) -> bool:
    variant_clean = str(variant or "").strip()
    if not variant_clean:
        return False
    arm_clean = str(arm or "").strip()
    allowed = set(_FORMAL_CANONICAL_VARIANTS)
    if arm_clean:
        allowed.add(arm_clean)
    if arm_clean == "vanilla":
        allowed.add("V0")
    return variant_clean not in allowed

_EXT_ALIAS_MAP: dict[str, str] = {
    "trae agent": "trae_agent",
    "trae_agent": "trae_agent",
    "trae-agent": "trae_agent",
    "more with less": "more_with_less",
    "more_with_less": "more_with_less",
    "more-with-less": "more_with_less",
    "mwl": "more_with_less",
    "swe-agent": "swe_agent",
    "swe_agent": "swe_agent",
    "graphectory": "graphectory",
    "mini-swe-agent": "mini_swe_agent",
    "mini_swe_agent": "mini_swe_agent",
    "coact": "coact",
    "coact (+4b 压缩器)": "coact",
    "smolagents": "smolagents",
    "supervisoragent": "supervisor_agent",
    "supervisor_agent": "supervisor_agent",
    "supervisor-agent": "supervisor_agent",
}


def _load_sibling(filename: str, mod_name: str):
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    path = Path(__file__).with_name(filename)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _assert_no_banned_terms(text: str) -> None:
    for term in BANNED_FORMAL_TERMS:
        if term in text:
            raise ValueError(f"banned_formal_term_detected: {term!r}")


def _is_local_mock_model(model_id: object) -> bool:
    if not isinstance(model_id, str):
        return False
    low = model_id.strip().casefold()
    return bool(low) and ("mock" in low or "local" in low)


def _describe_rescan_mode_zh(raw_modes: Sequence[str] | set[str] | str) -> str:
    if isinstance(raw_modes, str):
        parts = [p.strip() for p in raw_modes.split(",") if p.strip()]
    else:
        parts = [str(p).strip() for p in raw_modes if str(p).strip()]
    mapped: list[str] = []
    for part in parts:
        norm = "structure_only" if part == "structure-only" else part
        if norm == "structure_only":
            label = "仅结构静态重扫（未启用语义重扫）"
        elif norm == "full":
            label = "结构 + 语义全量重扫"
        else:
            label = f"自定义重扫（{norm}）"
        if label not in mapped:
            mapped.append(label)
    return "、".join(mapped) if mapped else "仅结构静态重扫（未启用语义重扫）"


def _section_row_prefix(row: Mapping[str, Any]) -> str:
    return "[外部基线] " if row.get("section") == "external_baseline" else "[主实验] "


_RESCAN_CURRENT_ROUND_KEY = "_rescan_current_round"


def _recompute_external_unnecessary_events(
    rec: Mapping[str, Any], *, strict: bool = False
) -> int | None:
    """Recompute external baseline unnecessary execution events via unified shadow_rescan."""
    if (
        rec.get(_RESCAN_CURRENT_ROUND_KEY) is True
        and rec.get("rescan_total_hits") is not None
    ):
        return int(rec["rescan_total_hits"])
    ev_raw = (
        rec.get("events_jsonl")
        or rec.get("events_jsonl_path")
        or rec.get("telemetry_events_path")
        or rec.get("events_path")
    )
    if isinstance(ev_raw, str) and ev_raw.strip():
        ev_path = Path(ev_raw.strip())
        if ev_path.is_file():
            drill = _load_sibling(
                "offline_recompute_drill.py",
                "rq4_offline_recompute_drill_sibling",
            )
            res = drill.rescan_external_events_once(
                ev_path,
                trace_id=str(rec.get("run_id") or ev_path.parent.parent.name or "ext"),
                task_id=str(rec.get("task_id") or ""),
                metadata=rec,
                strict=strict,
            )
            return int(res["total_hits"])
    for key in ("unnecessary_events_count", "unnecessary_execution_events"):
        if rec.get(key) is not None:
            return int(rec[key])
    return None


def _format_unequal_host_counts_note(host_rows: Sequence[Mapping[str, Any]]) -> str | None:
    """Format per-host sample count details when scheduled arm counts differ within a host."""
    by_host: dict[str, list[Mapping[str, Any]]] = {}
    host_order: list[str] = []
    for row in host_rows:
        hk = str(row.get("framework_key") or "")
        if hk not in by_host:
            by_host[hk] = []
            host_order.append(hk)
        by_host[hk].append(row)

    has_unequal = False
    parts: list[str] = []
    for hk in host_order:
        rows_for_host = by_host[hk]
        ok_rows = [r for r in rows_for_host if r.get("status") == "ok"]
        if not ok_rows:
            continue
        disp = str(ok_rows[0]["framework_display"])
        counts = [int(r.get("sample_count") or 0) for r in ok_rows]
        if len(set(counts)) > 1 or len(ok_rows) < len(rows_for_host):
            has_unequal = True
            arm_str = ", ".join(
                f"{r['method_display']}={int(r.get('sample_count') or 0)}"
                for r in ok_rows
            )
            parts.append(f"{disp} ({arm_str})")
        else:
            parts.append(f"{disp} 各组 n={counts[0]}")
    if not has_unequal or not parts:
        return None
    return "各行样本数：" + "；".join(parts) + "；节省率均按同任务同重复序号配对计算。"


def _mean_or_none(values: Sequence[float | int | None]) -> float | None:
    if not values or any(v is None for v in values):
        return None
    return sum(float(v) for v in values if v is not None) / len(values)


def _mean_available(values: Sequence[float | None]) -> float | None:
    valid = [float(v) for v in values if v is not None]
    if not valid:
        return None
    return sum(valid) / len(valid)


def _normalize_zero(value: float, *, eps: float = 1e-12) -> float:
    return 0.0 if abs(float(value)) < eps else float(value)


def _paired_cost_savings_pct(
    pairs: Sequence[tuple[object, object]],
) -> float | None:
    if not pairs:
        return None
    nat_total = 0.0
    arm_total = 0.0
    for nat_raw, arm_raw in pairs:
        nat_cost = _valid_cost_usd(nat_raw)
        arm_cost = _valid_cost_usd(arm_raw)
        if nat_cost is None or arm_cost is None:
            return None
        nat_total += nat_cost
        arm_total += arm_cost
    if nat_total <= 0:
        return None
    return (nat_total - arm_total) / nat_total * 100.0


def _format_signed_pct(value: float) -> str:
    rounded = round(float(value), 2)
    if rounded == 0.0:
        return "0.00%"
    return f"{rounded:+.2f}%"


def _task_equal_weighted_mean(
    values_by_task: Mapping[str, Sequence[float]],
) -> float | None:
    task_means = [
        sum(float(v) for v in values) / len(values)
        for values in values_by_task.values()
        if values
    ]
    if not task_means:
        return None
    return _normalize_zero(sum(task_means) / len(task_means))


def _resolve_effective_judge_spec(
    rdir: Path,
    raw_spec: Mapping[str, Any],
    meta: Mapping[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Resolve effective judge_spec for artifact serialization when tasks/<tid> is absent."""
    effective: dict[str, Any] = dict(raw_spec)
    if effective.get("artifact_modality") or effective.get("similarity_artifact_paths"):
        return effective, True
    meta_modality = meta.get("artifact_modality")
    if isinstance(meta_modality, str) and meta_modality.strip() in {
        "code_diff",
        "final_response",
        "response_plus_diff",
        "specified_files",
    }:
        effective["artifact_modality"] = meta_modality.strip()
        return effective, True
    w1_dir = rdir / "W1"
    patch_file = w1_dir / "delta.patch"
    resp_file = w1_dir / "final_response.md"
    if patch_file.is_file():
        try:
            if patch_file.read_text(encoding="utf-8", errors="replace").strip():
                effective["artifact_modality"] = "code_diff"
                return effective, False
        except OSError:
            pass
    if resp_file.is_file():
        effective["artifact_modality"] = "final_response"
        return effective, False
    if patch_file.is_file():
        effective["artifact_modality"] = "code_diff"
        return effective, False
    return effective, False


def _load_judge_spec(root: Path, task_id: str) -> dict[str, Any]:
    spec_path = root / "tasks" / task_id / "judge_pkg" / "judge_spec.json"
    if not spec_path.is_file():
        return {}
    try:
        loaded = json.loads(spec_path.read_text(encoding="utf-8"))
        return loaded if isinstance(loaded, dict) else {}
    except json.JSONDecodeError:
        return {}


def _format_row_cells(
    *,
    is_native: bool,
    status: str,
    uncached: int | None,
    cache_read: int | None,
    output: int | None,
    total_tokens: int | None,
    overhead_tokens: int | None,
    cost_usd: float | None,
    savings_pct: float | None,
    turns: float | None,
    wall_time_sec: float | None,
    tool_calls: float | None,
    loop_count: float | None,
    unnecessary_events: float | None,
    completion_rate_pct: float | None,
    similarity_pct: float | None,
) -> list[str]:
    if status == "not_scheduled":
        return ["N/A"] * 12

    c1 = "N/A" if uncached is None else str(uncached)
    c2 = "N/A" if cache_read is None else str(cache_read)
    c3 = "N/A" if output is None else str(output)
    if total_tokens is None:
        c4 = "N/A"
    elif is_native:
        c4 = str(total_tokens)
    else:
        ov = "N/A" if overhead_tokens is None else str(overhead_tokens)
        c4 = f"{total_tokens} ({ov})"

    if cost_usd is None:
        c5 = "N/A"
    elif is_native:
        c5 = f"${_normalize_zero(cost_usd):.4f}"
    else:
        delta_pct = None if savings_pct is None else _normalize_zero(-savings_pct)
        delta_cell = "N/A" if delta_pct is None else _format_signed_pct(delta_pct)
        c5 = f"${_normalize_zero(cost_usd):.4f} ({delta_cell})"

    def _num(val: float | None, fmt: str = ".2f") -> str:
        if val is None:
            return "N/A"
        val = _normalize_zero(val)
        if float(val).is_integer() and fmt in (".1f", ".2f"):
            return str(int(val))
        return format(val, fmt)

    c6 = _num(turns)
    c7 = "N/A" if wall_time_sec is None else f"{_normalize_zero(wall_time_sec):.2f}"
    c8 = _num(tool_calls)
    c9 = _num(loop_count)
    c10 = _num(unnecessary_events)
    c11 = (
        "N/A"
        if completion_rate_pct is None
        else f"{_normalize_zero(completion_rate_pct):.2f}%"
    )
    c12 = (
        "N/A"
        if similarity_pct is None
        else f"{_normalize_zero(similarity_pct):.2f}%"
    )
    return [c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12]


def _normalize_ext_id(raw: object) -> str:
    if not isinstance(raw, str):
        return ""
    key = raw.strip().casefold()
    return _EXT_ALIAS_MAP.get(key, key.replace(" ", "_").replace("-", "_"))


def _external_pair_key(rec: Mapping[str, Any]) -> tuple[str, int]:
    """Return the ``(task_id, repeat_idx)`` pairing key for external records."""
    return (
        str(rec.get("task_id") or ""),
        int(rec.get("repeat_idx", rec.get("repeat", 0)) or 0),
    )


def _pair_key_label(key: tuple[str, int]) -> str:
    return f"(task={key[0]!r},repeat={key[1]})"


def _validate_paired_key_sets(
    *,
    strict: bool,
    context: str,
    method_name: str,
    method_keys: set[tuple[str, int]],
    native_name: str,
    native_keys: set[tuple[str, int]],
    warnings: list[str] | None,
) -> bool:
    """Bidirectionally compare method/native ``(task_id, repeat_idx)`` key sets.

    Returns True only when the sets are identical. Strict mode raises
    ``ValueError`` with per-key orphan details in either direction; non-strict
    mode records explicit warnings and returns False so callers can null out
    whole-group paired metrics instead of treating missing pairs as 0/ignored.
    """
    method_only = sorted(method_keys - native_keys)
    native_only = sorted(native_keys - method_keys)
    if not method_only and not native_only:
        return True
    if strict:
        raise ValueError(
            f"pair_key_set_mismatch {context} "
            f"{method_name}_only={[_pair_key_label(k) for k in method_only]} "
            f"{native_name}_only={[_pair_key_label(k) for k in native_only]}"
        )
    if warnings is not None:
        for task_id, repeat in method_only:
            warnings.append(
                f"配对缺失: {context} task={task_id} repeat={repeat} "
                f"{method_name} 缺少同 repeat {native_name}"
            )
        for task_id, repeat in native_only:
            warnings.append(
                f"配对缺失: {context} task={task_id} repeat={repeat} "
                f"{native_name} 缺少同 repeat {method_name}"
            )
    return False


def _read_external_artifact(record: Mapping[str, Any]) -> str:
    art_path = record.get("artifact_path")
    if isinstance(art_path, str) and art_path.strip():
        p = Path(art_path)
        if p.is_file():
            return p.read_text(encoding="utf-8", errors="replace")
    txt = record.get("artifact_text")
    if isinstance(txt, str):
        return txt
    return ""


def _parse_external_records(
    external_baseline_dir: Path | None,
    *,
    pricing: PricingTable,
    strict: bool,
    precomputed_records: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    if precomputed_records is not None:
        normalized_records: list[dict[str, Any]] = []
        for raw in precomputed_records:
            rec = dict(raw)
            recomputed_cost = _recompute_precomputed_external_cost(
                rec, pricing=pricing
            )
            # Never fall back to unverified stale net_cost_usd when recomputation fails.
            rec["_recomputed_cost_usd"] = recomputed_cost
            rec["net_cost_usd"] = recomputed_cost
            normalized_records.append(rec)
        return normalized_records
    if external_baseline_dir is None or not external_baseline_dir.is_dir():
        return []
    drill = _load_sibling("offline_recompute_drill.py", "rq4_offline_recompute_drill_sibling")
    records: list[dict[str, Any]] = []
    for path in sorted(external_baseline_dir.glob("*.json")):
        obj = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(obj, dict):
            continue
        arm = str(obj.get("arm") or "").strip()
        if strict and arm not in {"framework_native", "baseline_method"}:
            raise ValueError(f"invalid_external_arm: {path.name} arm={arm!r}")
        rescan_info: dict[str, Any] = {}
        recomputed = drill.import_external_baseline_run(
            path,
            pricing=pricing,
            strict=strict,
            rescan_out=rescan_info,
        )
        obj = {
            k: v
            for k, v in obj.items()
            if k
            not in {
                "rescan_total_hits",
                "rescan_subtype_counts",
                _RESCAN_CURRENT_ROUND_KEY,
            }
        }
        obj["_recomputed_passed"] = recomputed.passed
        obj["_recomputed_completed"] = recomputed.completed
        recomputed_cost = _valid_cost_usd(recomputed.net_total_cost_usd)
        obj["_recomputed_cost_usd"] = recomputed_cost
        obj["net_cost_usd"] = recomputed_cost
        if (
            rescan_info.get(_RESCAN_CURRENT_ROUND_KEY) is True
            and rescan_info.get("rescan_total_hits") is not None
        ):
            obj["rescan_total_hits"] = rescan_info["rescan_total_hits"]
            obj["rescan_subtype_counts"] = dict(
                rescan_info.get("rescan_subtype_counts") or {}
            )
            obj[_RESCAN_CURRENT_ROUND_KEY] = True
        records.append(obj)
    return records


def _effective_external_passed(rec: Mapping[str, Any]) -> bool | None:
    if "_recomputed_passed" in rec:
        return rec["_recomputed_passed"]
    if bool(rec.get("timed_out", False)):
        return False
    return rec.get("binary_completed")


def _nonneg_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _usage_known_ok(container: Mapping[str, Any]) -> bool:
    raw = container.get("usage_known")
    if raw is None:
        return True
    return raw is True


def _valid_cost_usd(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    cost = float(value)
    if not math.isfinite(cost) or cost < 0:
        return None
    return cost


def _ext_bucket_tokens(bucket: Mapping[str, Any] | None) -> tuple[int, int, int, int] | None:
    if not isinstance(bucket, Mapping):
        return None
    if not _usage_known_ok(bucket):
        return None
    nc_raw = bucket.get("non_cached_input_tokens", bucket.get("uncached_input_tokens"))
    cw_raw = bucket.get("cache_write_tokens", 0)
    cr_raw = bucket.get("cache_read_tokens", 0)
    out_raw = bucket.get("output_tokens")
    if nc_raw is None or out_raw is None or cr_raw is None:
        return None
    nc = _nonneg_int(nc_raw)
    cw = _nonneg_int(0 if cw_raw is None else cw_raw)
    cr = _nonneg_int(cr_raw)
    out = _nonneg_int(out_raw)
    if nc is None or cw is None or cr is None or out is None:
        return None
    return nc, cw, cr, out


def _ext_bucket_tokens_lenient(
    bucket: Mapping[str, Any] | None,
) -> tuple[int, int, int, int] | None:
    if not isinstance(bucket, Mapping):
        return None
    if not _usage_known_ok(bucket):
        return None
    nc_raw = bucket.get(
        "non_cached_input_tokens",
        bucket.get("uncached_input_tokens", bucket.get("uncached_input")),
    )
    out_raw = bucket.get("output_tokens", bucket.get("output"))
    if nc_raw is None or out_raw is None:
        return None
    cw_raw = bucket.get("cache_write_tokens", bucket.get("cache_write", 0))
    cr_raw = bucket.get("cache_read_tokens", bucket.get("cache_read", 0))
    nc = _nonneg_int(nc_raw)
    cw = _nonneg_int(0 if cw_raw is None else cw_raw)
    cr = _nonneg_int(0 if cr_raw is None else cr_raw)
    out = _nonneg_int(out_raw)
    if nc is None or cw is None or cr is None or out is None:
        return None
    return nc, cw, cr, out


def _flat_external_token_columns(
    record: Mapping[str, Any],
) -> tuple[int, int, int, int] | None:
    if not _usage_known_ok(record):
        return None

    def _pick(*keys: str) -> Any:
        for key in keys:
            val = record.get(key)
            if val is not None:
                return val
        return None

    nc_raw = _pick(
        "uncached_input",
        "uncached_input_tokens",
        "non_cached_input_tokens",
    )
    out_raw = _pick("output", "output_tokens")
    if nc_raw is None or out_raw is None:
        return None
    cr_raw = _pick("cache_read", "cache_read_tokens")
    cw_raw = _pick("cache_write", "cache_write_tokens")
    nc = _nonneg_int(nc_raw)
    cw = _nonneg_int(0 if cw_raw is None else cw_raw)
    cr = _nonneg_int(0 if cr_raw is None else cr_raw)
    out = _nonneg_int(out_raw)
    if nc is None or cw is None or cr is None or out is None:
        return None
    return nc, cw, cr, out


def _price_token_columns_usd(
    tokens: tuple[int, int, int, int],
    *,
    model_id: str,
    price_version: str,
    pricing: PricingTable,
) -> float | None:
    if any(
        isinstance(token, bool) or not isinstance(token, int) or token < 0
        for token in tokens
    ):
        return None
    if tokens == (0, 0, 0, 0):
        return 0.0
    price = pricing.get(model_id, price_version) if model_id else None
    if price is None:
        return None
    nc, cw, cr, out = tokens
    cost = (
        nc * price.input_per_1m
        + cw * price.cache_write_per_1m
        + cr * price.cache_read_per_1m
        + out * price.output_per_1m
    ) / 1_000_000.0
    return _valid_cost_usd(cost)


def _price_usage_snapshot_usd(
    snapshot: Mapping[str, Any] | None,
    *,
    model_id: str,
    price_version: str,
    pricing: PricingTable,
) -> float | None:
    if not isinstance(snapshot, Mapping):
        return None
    if not _usage_known_ok(snapshot):
        return None
    tokens = _ext_bucket_tokens_lenient(snapshot)
    if tokens is None:
        return None
    return _price_token_columns_usd(
        tokens,
        model_id=model_id,
        price_version=price_version,
        pricing=pricing,
    )


def _price_external_tokens_with_fallback(
    tokens: tuple[int, int, int, int],
    *,
    model_id: str,
    price_version: str,
    pricing: PricingTable,
) -> float | None:
    cost = _price_token_columns_usd(
        tokens,
        model_id=model_id,
        price_version=price_version,
        pricing=pricing,
    )
    if cost is not None:
        return cost
    if pricing.get("deepseek-chat", "v1") is not None:
        return _price_token_columns_usd(
            tokens,
            model_id="deepseek-chat",
            price_version="v1",
            pricing=pricing,
        )
    return None


def _recompute_precomputed_external_cost(
    record: Mapping[str, Any], *, pricing: PricingTable
) -> float | None:
    if not _usage_known_ok(record):
        return None
    model_id = str(
        record.get("model_revision") or record.get("model_id") or "deepseek-chat"
    ).strip()
    aux_model_id = str(
        record.get("aux_model_id")
        or record.get("compressor_model_id")
        or model_id
    ).strip()
    price_version = str(record.get("price_version") or "v1")
    main_bucket = record.get("usage_main")
    if main_bucket is None:
        main_bucket = record.get("main_bucket_M")
    aux_bucket = record.get("usage_tool_overhead")
    if aux_bucket is None:
        aux_bucket = record.get("aux_bucket_X")
    aux_tokens: tuple[int, int, int, int] | None = None
    if aux_bucket is not None:
        aux_tokens = _ext_bucket_tokens_lenient(aux_bucket)
        if aux_tokens is None:
            return None
    if main_bucket is None:
        # Missing main agent usage makes any total run cost invalid, even when
        # the aux bucket is zero; only flat token columns can still price it.
        flat = _flat_external_token_columns(record)
        if flat is None:
            return None
        return _price_external_tokens_with_fallback(
            flat,
            model_id=model_id,
            price_version=price_version,
            pricing=pricing,
        )
    main_tokens = _ext_bucket_tokens_lenient(main_bucket)
    if main_tokens is None:
        return None
    main_cost = _price_external_tokens_with_fallback(
        main_tokens,
        model_id=model_id,
        price_version=price_version,
        pricing=pricing,
    )
    if main_cost is None:
        return None
    total = main_cost
    if aux_tokens is not None and any(aux_tokens):
        aux_cost = _price_external_tokens_with_fallback(
            aux_tokens,
            model_id=aux_model_id,
            price_version=price_version,
            pricing=pricing,
        )
        if aux_cost is None:
            aux_cost = _price_external_tokens_with_fallback(
                aux_tokens,
                model_id=model_id,
                price_version=price_version,
                pricing=pricing,
            )
        if aux_cost is None:
            return None
        total += aux_cost
    return _valid_cost_usd(total)


def _external_diagnostic_tokens(
    record: Mapping[str, Any],
) -> tuple[int, int, int] | None:
    """Return ``(uncached_with_write, cache_read, output)`` for one external record."""
    if not _usage_known_ok(record):
        return None
    main_bucket = record.get("usage_main")
    if main_bucket is None:
        main_bucket = record.get("main_bucket_M")
    aux_bucket = record.get("usage_tool_overhead")
    if aux_bucket is None:
        aux_bucket = record.get("aux_bucket_X")
    main_tokens = None
    if main_bucket is not None:
        main_tokens = _ext_bucket_tokens_lenient(main_bucket)
        if main_tokens is None:
            return None
    aux_tokens = None
    if aux_bucket is not None:
        aux_tokens = _ext_bucket_tokens_lenient(aux_bucket)
        if aux_tokens is None:
            return None
    if main_tokens is not None or aux_tokens is not None:
        m = main_tokens or (0, 0, 0, 0)
        x = aux_tokens or (0, 0, 0, 0)
        uncached = (m[0] + m[1]) + (x[0] + x[1])
        return uncached, m[2] + x[2], m[3] + x[3]
    flat = _flat_external_token_columns(record)
    if flat is not None:
        nc, cw, cr, out = flat
        return nc + cw, cr, out
    return None


def _external_record_cost_usd(record: Mapping[str, Any]) -> float | None:
    if not _usage_known_ok(record):
        return None
    if "_recomputed_cost_usd" in record:
        return _valid_cost_usd(record.get("_recomputed_cost_usd"))
    main_bucket = record.get("usage_main")
    if main_bucket is None:
        main_bucket = record.get("main_bucket_M")
    aux_bucket = record.get("usage_tool_overhead")
    if aux_bucket is None:
        aux_bucket = record.get("aux_bucket_X")
    if main_bucket is None:
        if _flat_external_token_columns(record) is None:
            return None
    elif _ext_bucket_tokens_lenient(main_bucket) is None:
        return None
    if aux_bucket is not None and _ext_bucket_tokens_lenient(aux_bucket) is None:
        return None
    return _valid_cost_usd(record.get("net_cost_usd"))


def _build_external_row(
    framework_display: str,
    baseline_display: str,
    fw_key: str,
    bl_key: str,
    all_records: Sequence[Mapping[str, Any]],
    *,
    tool_call_display_mode: Literal["executed", "attempt"],
    strict: bool = False,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    if warnings is None:
        warnings = []
    matching = [
        r
        for r in all_records
        if _normalize_ext_id(r.get("baseline_name") or r.get("baseline_id")) == bl_key
        or _normalize_ext_id(r.get("framework_name") or r.get("native_harness")) == fw_key
    ]
    method_recs = [r for r in matching if r.get("arm") == "baseline_method"]
    native_recs = [r for r in matching if r.get("arm") == "framework_native"]

    _method_keys: set[tuple[str, int]] = set()
    for rec in method_recs:
        key = _external_pair_key(rec)
        if key in _method_keys:
            raise ValueError(
                f"duplicate_external_method_pair baseline={bl_key!r} "
                f"task={key[0]!r} repeat={key[1]}"
            )
        _method_keys.add(key)
    _native_keys: set[tuple[str, int]] = set()
    for rec in native_recs:
        key = _external_pair_key(rec)
        if key in _native_keys:
            raise ValueError(
                f"duplicate_external_native_pair framework={fw_key!r} "
                f"task={key[0]!r} repeat={key[1]}"
            )
        _native_keys.add(key)

    pairs_complete = _validate_paired_key_sets(
        strict=strict,
        context=f"baseline={bl_key} arm=baseline_method",
        method_name="baseline_method",
        method_keys=_method_keys,
        native_name="framework_native",
        native_keys=_native_keys,
        warnings=warnings,
    )

    if not method_recs:
        cells = _format_row_cells(
            is_native=False,
            status="not_scheduled",
            uncached=None,
            cache_read=None,
            output=None,
            total_tokens=None,
            overhead_tokens=None,
            cost_usd=None,
            savings_pct=None,
            turns=None,
            wall_time_sec=None,
            tool_calls=None,
            loop_count=None,
            unnecessary_events=None,
            completion_rate_pct=None,
            similarity_pct=None,
        )
        return {
            "section": "external_baseline",
            "section_display": "外部开源框架基线（4 行）",
            "framework_key": fw_key,
            "framework_display": framework_display,
            "method_display": baseline_display,
            "arm": bl_key,
            "status": "not_scheduled",
            "sample_count": 0,
            "frozen_models": [],
            "has_local_mock": False,
            "display_cells": cells,
            "uncached_input_display": None,
            "cache_read_tokens": None,
            "output_tokens": None,
            "net_total_tokens": None,
            "tool_overhead_tokens": None,
            "net_cost_usd": None,
            "cost_savings_pct": None,
            "cost_delta_pct": None,
            "executed_tool_count": None,
            "tool_attempt_count": None,
            "loop_count": None,
            "loop_count_executed": None,
            "loop_count_initiated": None,
            "output_similarity_pct": None,
            "native_completion_rate_pct": None,
            "rescan_mode": "structure_only",
        }

    frozen_models = sorted(
        {
            str(m).strip()
            for rec in method_recs
            for m in (
                rec.get("model_revision"),
                rec.get("model_id"),
                rec.get("aux_model_id"),
            )
            if isinstance(m, str) and m.strip()
        }
    )
    has_local_mock = any(_is_local_mock_model(m) for m in frozen_models)
    effective_fw_disp = (
        f"{framework_display} [本地模拟]" if has_local_mock else framework_display
    )

    u_list: list[int | None] = []
    cr_list: list[int | None] = []
    out_list: list[int | None] = []
    ov_list: list[int | None] = []
    cost_list: list[float | None] = []
    turns_list: list[int] = []
    wall_list: list[float | None] = []
    executed_tool_list: list[int] = []
    attempt_tool_list: list[int] = []
    loop_exec_list: list[int] = []
    loop_init_list: list[int] = []
    unnec_list: list[int | None] = []
    rescan_modes: set[str] = set()
    infra_errors = 0
    completed_denom = 0
    completed_pass = 0

    for rec in method_recs:
        if _usage_known_ok(rec):
            m_b = _ext_bucket_tokens(
                rec.get("usage_main") or rec.get("main_bucket_M")
            )
            x_b = _ext_bucket_tokens(
                rec.get("usage_tool_overhead") or rec.get("aux_bucket_X")
            )
        else:
            m_b = None
            x_b = None
        if m_b is not None and x_b is not None:
            u_list.append((m_b[0] + m_b[1]) + (x_b[0] + x_b[1]))
            cr_list.append(m_b[2] + x_b[2])
            out_list.append(m_b[3] + x_b[3])
            ov_list.append(sum(x_b))
        else:
            u_list.append(None)
            cr_list.append(None)
            out_list.append(None)
            ov_list.append(None)
        c_val = _external_record_cost_usd(rec)
        cost_list.append(c_val)
        turns_list.append(
            int(rec.get("host_llm_turns") or 0) + int(rec.get("tool_llm_turns") or 0)
        )
        w_val = rec.get("wall_time_sec")
        wall_list.append(float(w_val) if w_val is not None else None)
        exec_tc = int(rec.get("executed_tool_count") or 0)
        att_tc = int(rec.get("tool_attempt_count", exec_tc) or 0)
        executed_tool_list.append(exec_tc)
        attempt_tool_list.append(att_tc)
        lp_exec = int(rec.get("loop_count_executed", rec.get("loop_count", 0)) or 0)
        lp_init = int(rec.get("loop_count_initiated", lp_exec) or 0)
        loop_exec_list.append(lp_exec)
        loop_init_list.append(lp_init)
        unnec_list.append(_recompute_external_unnecessary_events(rec, strict=strict))
        rescan_modes.add(str(rec.get("rescan_mode") or "structure_only"))
        eff_completed = bool(rec.get("_recomputed_completed", rec.get("completed", True)))
        if not eff_completed:
            infra_errors += 1

    # Paired cost savings and paired completion rate vs own framework_native
    native_by_pair: dict[tuple[str, int], Mapping[str, Any]] = {}
    native_by_task: dict[str, list[Mapping[str, Any]]] = {}
    nat_denom = 0
    nat_pass = 0
    for nrec in native_recs:
        tid = str(nrec.get("task_id") or "")
        rep = int(nrec.get("repeat_idx", nrec.get("repeat", 0)) or 0)
        native_by_pair[(tid, rep)] = nrec
        native_by_task.setdefault(tid, []).append(nrec)
        n_completed = bool(nrec.get("_recomputed_completed", nrec.get("completed", True)))
        n_passed = _effective_external_passed(nrec)
        if n_completed and n_passed is not None:
            nat_denom += 1
            if n_passed is True:
                nat_pass += 1
    nat_comp_pct = (nat_pass / nat_denom * 100.0) if nat_denom > 0 else None

    if strict:
        for rec in method_recs:
            key = _external_pair_key(rec)
            nrec = native_by_pair.get(key)
            if nrec is None:
                continue
            m_model = str(
                rec.get("model_revision") or rec.get("model_id") or ""
            ).strip()
            n_model = str(
                nrec.get("model_revision") or nrec.get("model_id") or ""
            ).strip()
            if not m_model or not n_model:
                raise ValueError(
                    f"external_model_id_missing baseline={bl_key!r} "
                    f"task={key[0]!r} repeat={key[1]} "
                    f"method_model={m_model!r} native_model={n_model!r}"
                )
            if m_model != n_model:
                raise ValueError(
                    f"external_model_id_mismatch baseline={bl_key!r} "
                    f"task={key[0]!r} repeat={key[1]} "
                    f"method_model={m_model!r} native_model={n_model!r}"
                )

    # Completion and cost savings must be computed on the exact same paired
    # ``(task_id, repeat_idx)`` key set; key-set mismatches were already
    # rejected (strict) or warned (non-strict) by the shared validator.
    for rec in method_recs:
        key = _external_pair_key(rec)
        if key not in native_by_pair:
            continue
        eff_completed = bool(
            rec.get("_recomputed_completed", rec.get("completed", True))
        )
        eff_passed = _effective_external_passed(rec)
        if not eff_completed:
            continue
        if eff_passed is not None:
            completed_denom += 1
            if eff_passed is True:
                completed_pass += 1

    paired_nat_costs: list[float] = []
    paired_meth_costs: list[float] = []
    paired_costs_complete = pairs_complete
    sim_scores_by_task: dict[str, list[float]] = {}
    for mrec in method_recs:
        tid = str(mrec.get("task_id") or "")
        rep = int(mrec.get("repeat_idx", mrec.get("repeat", 0)) or 0)
        nrec = native_by_pair.get((tid, rep))
        m_cost = _external_record_cost_usd(mrec)
        n_cost = _external_record_cost_usd(nrec) if nrec is not None else None
        if nrec is not None and m_cost is not None and n_cost is not None:
            paired_nat_costs.append(float(n_cost))
            paired_meth_costs.append(float(m_cost))
        else:
            paired_costs_complete = False
        m_art = _read_external_artifact(mrec)
        for peer in native_by_task.get(tid, ()):
            n_art = _read_external_artifact(peer)
            m_sha = str(mrec.get("artifact_text_sha256") or "").strip().lower()
            p_sha = str(peer.get("artifact_text_sha256") or "").strip().lower()
            empty_sha = hashlib.sha256(b"").hexdigest()
            if m_art or n_art:
                s, _g = normalized_levenshtein_similarity(m_art, n_art)
                if s is not None:
                    sim_scores_by_task.setdefault(tid, []).append(float(s))
            elif m_sha and m_sha != empty_sha and m_sha == p_sha:
                sim_scores_by_task.setdefault(tid, []).append(100.0)

    sav_pct: float | None = None
    if (
        paired_costs_complete
        and paired_nat_costs
        and sum(paired_nat_costs) > 0
    ):
        sav_pct = (
            (sum(paired_nat_costs) - sum(paired_meth_costs))
            / sum(paired_nat_costs)
            * 100.0
        )

    u_mean = _mean_or_none(u_list)
    c_mean = _mean_or_none(cr_list)
    o_mean = _mean_or_none(out_list)
    ov_mean = _mean_or_none(ov_list)
    u_disp = round(u_mean) if u_mean is not None else None
    c_disp = round(c_mean) if c_mean is not None else None
    o_disp = round(o_mean) if o_mean is not None else None
    t_disp = (
        (u_disp + c_disp + o_disp)
        if (u_disp is not None and c_disp is not None and o_disp is not None)
        else None
    )
    ov_disp = round(ov_mean) if ov_mean is not None else None
    cost_mean = _mean_or_none(cost_list)
    turns_mean = _mean_or_none(turns_list)
    wall_mean = _mean_available(wall_list)
    executed_tools_mean = _mean_or_none(executed_tool_list)
    attempt_tools_mean = _mean_or_none(attempt_tool_list)
    tools_disp = (
        executed_tools_mean
        if tool_call_display_mode == "executed"
        else attempt_tools_mean
    )
    loops_executed_mean = _mean_or_none(loop_exec_list)
    loops_initiated_mean = _mean_or_none(loop_init_list)
    unnec_mean = _mean_or_none(unnec_list)
    comp_pct = (completed_pass / completed_denom * 100.0) if completed_denom > 0 else None
    sim_pct = _task_equal_weighted_mean(sim_scores_by_task)
    if not pairs_complete:
        sav_pct = None
        comp_pct = None

    cells = _format_row_cells(
        is_native=False,
        status="ok",
        uncached=u_disp,
        cache_read=c_disp,
        output=o_disp,
        total_tokens=t_disp,
        overhead_tokens=ov_disp,
        cost_usd=cost_mean,
        savings_pct=sav_pct,
        turns=turns_mean,
        wall_time_sec=wall_mean,
        tool_calls=tools_disp,
        loop_count=loops_executed_mean,
        unnecessary_events=unnec_mean,
        completion_rate_pct=comp_pct,
        similarity_pct=sim_pct,
    )
    return {
        "section": "external_baseline",
        "section_display": "外部开源框架基线（4 行）",
        "framework_key": fw_key,
        "framework_display": effective_fw_disp,
        "method_display": baseline_display,
        "arm": bl_key,
        "status": "ok",
        "sample_count": len(method_recs),
        "frozen_models": frozen_models,
        "has_local_mock": has_local_mock,
        "infra_error_count": infra_errors,
        "display_cells": cells,
        "uncached_input_display": u_disp,
        "cache_read_tokens": c_disp,
        "output_tokens": o_disp,
        "net_total_tokens": t_disp,
        "tool_overhead_tokens": ov_disp,
        "net_cost_usd": cost_mean,
        "cost_savings_pct": sav_pct,
        "cost_delta_pct": (
            None if sav_pct is None else _normalize_zero(-sav_pct)
        ),
        "interaction_turns": turns_mean,
        "wall_time_sec": wall_mean,
        "executed_tool_count": executed_tools_mean,
        "tool_attempt_count": attempt_tools_mean,
        "loop_count": loops_executed_mean,
        "loop_count_executed": loops_executed_mean,
        "loop_count_initiated": loops_initiated_mean,
        "unnecessary_events_count": unnec_mean,
        "task_completion_rate_pct": comp_pct,
        "native_completion_rate_pct": nat_comp_pct,
        "output_similarity_pct": sim_pct,
        "rescan_mode": ",".join(sorted(rescan_modes)) or "structure_only",
    }


def _normalize_codemod_task_ids(
    raw: Sequence[str], *, strict: bool
) -> list[str]:
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError(
            "invalid_dev_codemod_task_ids: expected a sequence of 10 complete IDs"
        )
    items = list(raw)
    if strict:
        if len(items) != _CODEMOD_SUBSET_TASK_COUNT:
            raise ValueError(
                f"invalid_dev_codemod_task_ids: expected "
                f"{_CODEMOD_SUBSET_TASK_COUNT} unique complete IDs, got {len(items)}"
            )
        cleaned: list[str] = []
        for item in items:
            if (
                not isinstance(item, str)
                or not item
                or item != item.strip()
                or _CODEMOD_TASK_ID_PATTERN.fullmatch(item) is None
            ):
                raise ValueError(
                    f"invalid_dev_codemod_task_ids: invalid complete task_id {item!r}"
                )
            cleaned.append(item)
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("invalid_dev_codemod_task_ids: duplicate task IDs")
        return cleaned
    return [item.strip() for item in items if isinstance(item, str) and item.strip()]


def _matching_external_records(
    all_records: Sequence[Mapping[str, Any]],
    fw_key: str,
    bl_key: str,
) -> list[Mapping[str, Any]]:
    return [
        r
        for r in all_records
        if _normalize_ext_id(r.get("baseline_name") or r.get("baseline_id")) == bl_key
        or _normalize_ext_id(r.get("framework_name") or r.get("native_harness")) == fw_key
    ]


def _validate_subset_keys_exact(
    *,
    context: str,
    arm_name: str,
    keys: Sequence[tuple[str, int]],
    expected: set[tuple[str, int]],
) -> None:
    seen: set[tuple[str, int]] = set()
    for key in keys:
        if key in seen:
            raise ValueError(
                f"duplicate_codemod_subset_key {context} arm={arm_name} "
                f"task={key[0]!r} repeat={key[1]}"
            )
        seen.add(key)
    _validate_paired_key_sets(
        strict=True,
        context=context,
        method_name=arm_name,
        method_keys=seen,
        native_name="expected_subset",
        native_keys=expected,
        warnings=None,
    )


def _validate_codemod_subset_keys(
    *,
    dev_codemod_task_ids: Sequence[str],
    loaded_runs: Sequence[Mapping[str, Any]],
    ext_records: Sequence[Mapping[str, Any]],
) -> None:
    expected = {(tid, 0) for tid in dev_codemod_task_ids}
    for fw_key, bl_key in _CODEMOD_EXTERNAL_BASELINES:
        matching = _matching_external_records(ext_records, fw_key, bl_key)
        for arm in ("baseline_method", "framework_native"):
            keys = {_external_pair_key(r) for r in matching if r.get("arm") == arm}
            if keys != expected:
                missing = sorted(expected - keys)
                extra = sorted(keys - expected)
                raise ValueError(
                    f"codemod_subset_external_key_mismatch baseline={bl_key} arm={arm} "
                    f"missing={[_pair_key_label(k) for k in missing]} "
                    f"extra={[_pair_key_label(k) for k in extra]}"
                )

    subset_set = set(dev_codemod_task_ids)
    fw_key, bl_key = _SUPERVISOR_AGENT_BASELINE
    sup_matching = _matching_external_records(ext_records, fw_key, bl_key)
    for arm in ("baseline_method", "framework_native"):
        arm_keys = [
            _external_pair_key(r)
            for r in sup_matching
            if r.get("arm") == arm and _external_pair_key(r)[0] in subset_set
        ]
        _validate_subset_keys_exact(
            context=f"codemod_subset baseline={bl_key}",
            arm_name=arm,
            keys=arm_keys,
            expected=expected,
        )

    host_entries: dict[str, list[Mapping[str, Any]]] = {}
    for _, host_key in FORMAL_HOST_ROWS:
        subset_entries = [
            e
            for e in loaded_runs
            if e["host"] == host_key and e["task_id"] in subset_set
        ]
        if not subset_entries:
            raise ValueError(f"codemod_subset_missing_host host={host_key!r}")
        host_entries[host_key] = subset_entries

    for _, host_key in FORMAL_HOST_ROWS:
        subset_entries = host_entries[host_key]
        full_keys = [
            (e["task_id"], int(e["repeat_idx"]))
            for e in subset_entries
            if e["arm"] == "full"
        ]
        vanilla_keys = [
            (e["task_id"], int(e["repeat_idx"]))
            for e in subset_entries
            if e["arm"] == "vanilla"
        ]
        _validate_paired_key_sets(
            strict=True,
            context=f"codemod_subset host={host_key}",
            method_name="full",
            method_keys=set(full_keys),
            native_name="vanilla",
            native_keys=set(vanilla_keys),
            warnings=None,
        )

    for _, host_key in FORMAL_HOST_ROWS:
        subset_entries = host_entries[host_key]
        for arm_name in ("full", "vanilla"):
            arm_keys = [
                (e["task_id"], int(e["repeat_idx"]))
                for e in subset_entries
                if e["arm"] == arm_name
            ]
            _validate_subset_keys_exact(
                context=f"codemod_subset host={host_key}",
                arm_name=arm_name,
                keys=arm_keys,
                expected=expected,
            )


_VARIANT_ALIAS_KEYS: Final[tuple[str, ...]] = (
    "variant",
    "strategy_variant",
    "config_name",
)
_IDENTITY_NESTED_CONTAINER_KEYS: Final[tuple[str, ...]] = (
    "stage25",
    "policy",
    "config",
    "governance",
)


def _meta_identity_containers(meta: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    containers: list[Mapping[str, Any]] = []
    seen: set[int] = set()

    def _walk(obj: Mapping[str, Any]) -> None:
        obj_id = id(obj)
        if obj_id in seen:
            return
        seen.add(obj_id)
        containers.append(obj)
        for key in _IDENTITY_NESTED_CONTAINER_KEYS:
            nested = obj.get(key)
            if isinstance(nested, Mapping):
                _walk(nested)

    _walk(meta)
    return containers


def _variant_candidates(container: Mapping[str, Any]) -> list[str]:
    values: list[str] = []
    for key in _VARIANT_ALIAS_KEYS:
        raw = container.get(key)
        if raw is None:
            continue
        text = str(raw).strip()
        if text:
            values.append(text)
    return values


def _extract_run_variant(meta: Mapping[str, Any], arm: str) -> str:
    canonical_arm = str(arm).strip()
    arm_cf = canonical_arm.casefold()
    specific: dict[str, str] = {}
    generic: list[str] = []
    for container in _meta_identity_containers(meta):
        for val in _variant_candidates(container):
            if val.casefold() == arm_cf:
                generic.append(val)
            else:
                specific.setdefault(val.casefold(), val)
    if len(specific) > 1:
        raise ValueError(
            f"conflicting_strategy_variant arm={canonical_arm!r} "
            f"variants={sorted(specific.values(), key=str.casefold)!r}"
        )
    if specific:
        return next(iter(specific.values()))
    if generic:
        return generic[0]
    return canonical_arm


def _iter_nested_mappings(
    value: object, seen: set[int] | None = None
) -> Iterator[Mapping[str, Any]]:
    if seen is None:
        seen = set()
    if isinstance(value, Mapping):
        value_id = id(value)
        if value_id in seen:
            return
        seen.add(value_id)
        yield value
        for child in value.values():
            yield from _iter_nested_mappings(child, seen)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _iter_nested_mappings(child, seen)


def _extract_run_policy_version(meta: Mapping[str, Any]) -> str:
    for container in _meta_identity_containers(meta):
        for key in ("policy_digest", "policy_revision", "policy_version"):
            raw = container.get(key)
            if raw is not None and str(raw).strip():
                return str(raw).strip()
    return ""


def _meta_infra_error(meta: Mapping[str, Any]) -> bool:
    return bool(meta.get("infra_error", False)) or meta.get("infra_invalid") is True


def _extract_run_model_id(meta: Mapping[str, Any], summary: Any) -> str:
    return str(
        getattr(summary, "model_id", "")
        or meta.get("model_revision")
        or meta.get("model_id")
        or ""
    ).strip()


def _coerce_nonneg_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _read_jsonl_rows_quiet(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _extract_run_reasoning_tokens(
    run_dir: Path, meta: Mapping[str, Any]
) -> int | None:
    """Read reasoning tokens from metadata or gateway/physical request logs.

    Returns ``None`` when no source records reasoning tokens, never fabricates 0.
    """
    for key in (
        "reasoning_tokens",
        "total_reasoning_tokens",
        "reasoning_tokens_total",
    ):
        val = _coerce_nonneg_int(meta.get(key))
        if val is not None:
            return val
    host_roles = {"main_agent", "subagent", "title", "compaction"}
    telemetry_dir = run_dir / "telemetry"
    proxy_rows = _read_jsonl_rows_quiet(
        telemetry_dir / "proxy_physical_requests.jsonl"
    )
    if proxy_rows:
        values: list[int] = []
        for row in proxy_rows:
            lifecycle = str(row.get("lifecycle") or "terminal").strip()
            if lifecycle and lifecycle != "terminal":
                continue
            role = str(row.get("usage_role") or "main_agent").strip()
            if role and role not in host_roles:
                continue
            val = _coerce_nonneg_int(row.get("reasoning_tokens"))
            if val is not None:
                values.append(val)
        if values:
            return sum(values)
    req_rows = _read_jsonl_rows_quiet(
        telemetry_dir / "physical_requests.jsonl"
    )
    if req_rows:
        values = []
        for row in req_rows:
            role = str(row.get("role") or row.get("usage_role") or "main_agent").strip()
            if role and role not in host_roles:
                continue
            usage_block = row.get("usage") if isinstance(row.get("usage"), Mapping) else {}
            val = _coerce_nonneg_int(row.get("reasoning_tokens"))
            if val is None and isinstance(usage_block, Mapping):
                val = _coerce_nonneg_int(usage_block.get("reasoning_tokens"))
            if val is not None:
                values.append(val)
        if values:
            return sum(values)
    return None


def _usage_object_tokens_valid(usage: object) -> bool:
    if usage is None:
        return False
    if getattr(usage, "usage_known", None) is not True:
        return False
    for attr in (
        "non_cached_input_tokens",
        "cache_write_tokens",
        "cache_read_tokens",
        "output_tokens",
    ):
        if _nonneg_int(getattr(usage, attr, None)) is None:
            return False
    return True


def _sanitize_summary_costs(summary: Any, *, check_usage: bool = True) -> Any:
    if not (
        hasattr(summary, "main_cost_usd")
        and hasattr(summary, "overhead_cost_usd")
        and hasattr(summary, "net_total_cost_usd")
    ):
        return summary
    costs = (
        summary.main_cost_usd,
        summary.overhead_cost_usd,
        summary.net_total_cost_usd,
    )
    costs_valid = all(_valid_cost_usd(cost) is not None for cost in costs)
    usages_valid = True
    if check_usage:
        usages_valid = _usage_object_tokens_valid(
            getattr(summary, "main_usage", None)
        ) and _usage_object_tokens_valid(
            getattr(summary, "total_overhead_usage", None)
        )
    if costs_valid and usages_valid:
        return summary
    return replace(
        summary,
        main_cost_usd=None,
        overhead_cost_usd=None,
        net_total_cost_usd=None,
    )


def _load_batch_runs(
    root: Path,
    batch_id: str,
    *,
    pricing: PricingTable,
    rescan_mode: Literal["structure-only", "full"],
    strict: bool,
    precomputed_run_reports: Sequence[Mapping[str, Any]] | None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    drill = _load_sibling(
        "offline_recompute_drill.py", "rq4_offline_recompute_drill_sibling"
    )
    batch_runs_dir = root / "runs" / batch_id
    run_dirs = (
        sorted(
            path
            for task_dir in batch_runs_dir.iterdir()
            if task_dir.is_dir()
            and task_dir.name != "external_baselines"
            and not task_dir.name.startswith("_")
            for path in task_dir.iterdir()
            if path.is_dir() and (path / "telemetry").is_dir()
        )
        if batch_runs_dir.is_dir()
        else []
    )

    precomputed_by_run_dir: dict[str, Mapping[str, Any]] = {}
    if precomputed_run_reports is not None:
        for rep in precomputed_run_reports:
            if not isinstance(rep, Mapping):
                continue
            raw_run_dir = rep.get("run_dir")
            if isinstance(raw_run_dir, str) and raw_run_dir.strip():
                precomputed_by_run_dir[str(Path(raw_run_dir).resolve())] = rep

    loaded_runs: list[dict[str, Any]] = []
    judge_specs: dict[str, dict[str, Any]] = {}
    for rdir in run_dirs:
        meta_path = rdir / "telemetry" / "run_metadata.json"
        meta = (
            json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.is_file()
            else {}
        )
        arm = str(meta.get("arm") or "")
        if arm == "empty_plugin":
            # Isolated solely for D-01 mount overhead check, never in 24-row formal table.
            continue
        pre_rep = precomputed_by_run_dir.get(str(rdir.resolve()))
        used_precomputed_summary = False
        if pre_rep is not None and isinstance(pre_rep.get("shadow_rescan"), Mapping):
            try:
                summary = drill.summary_from_precomputed_report(pre_rep)
            except (KeyError, TypeError, ValueError):
                summary, report = drill.recompute_run(
                    rdir,
                    root=None,
                    batch_id=None,
                    pricing=pricing,
                    rescan_mode=rescan_mode,
                    strict=strict,
                )
            else:
                used_precomputed_summary = True
                report = dict(pre_rep)
                report_model_id = str(
                    pre_rep.get("model_id")
                    or pre_rep.get("model_revision")
                    or meta.get("model_revision")
                    or summary.model_id
                    or ""
                ).strip()
                report_aux_model_id = str(
                    meta.get("aux_model_id") or report_model_id
                ).strip()
                report_price_version = str(meta.get("price_version") or "v1")
                main_cost = _price_usage_snapshot_usd(
                    pre_rep.get("main_usage"),
                    model_id=report_model_id,
                    price_version=report_price_version,
                    pricing=pricing,
                )
                overhead_cost = _price_usage_snapshot_usd(
                    pre_rep.get("total_overhead_usage"),
                    model_id=report_aux_model_id,
                    price_version=report_price_version,
                    pricing=pricing,
                )
                if overhead_cost is None:
                    overhead_cost = _price_usage_snapshot_usd(
                        pre_rep.get("total_overhead_usage"),
                        model_id=report_model_id,
                        price_version=report_price_version,
                        pricing=pricing,
                    )
                if main_cost is not None and overhead_cost is not None:
                    summary = replace(
                        summary,
                        main_cost_usd=main_cost,
                        overhead_cost_usd=overhead_cost,
                        net_total_cost_usd=main_cost + overhead_cost,
                    )
                else:
                    summary = replace(
                        summary,
                        main_cost_usd=None,
                        overhead_cost_usd=None,
                        net_total_cost_usd=None,
                    )
        else:
            summary, report = drill.recompute_run(
                rdir,
                root=None,
                batch_id=None,
                pricing=pricing,
                rescan_mode=rescan_mode,
                strict=strict,
            )
        summary = _sanitize_summary_costs(
            summary, check_usage=not used_precomputed_summary
        )
        tid = summary.task_id
        if tid not in judge_specs:
            judge_specs[tid] = _load_judge_spec(root, tid)
        effective_judge_spec, has_frozen_modality = _resolve_effective_judge_spec(
            rdir, judge_specs[tid], meta
        )
        has_artifact_spec = bool(
            effective_judge_spec.get("artifact_modality")
            or effective_judge_spec.get("similarity_artifact_paths")
        )
        canonical_host = canonical_harness_name(summary.harness) or summary.harness
        loaded_runs.append(
            {
                "run_dir": rdir,
                "meta": meta,
                "summary": summary,
                "report": report,
                "host": canonical_host,
                "arm": arm,
                "task_id": tid,
                "repeat_idx": summary.repeat_idx,
                "model_id": _extract_run_model_id(meta, summary),
                "aux_model_id": str(meta.get("aux_model_id") or "").strip(),
                "variant": _extract_run_variant(meta, arm),
                "policy_version": _extract_run_policy_version(meta),
                "reasoning_tokens": _extract_run_reasoning_tokens(rdir, meta),
                "effective_judge_spec": effective_judge_spec,
                "has_artifact_spec": has_artifact_spec,
                "artifact_text": serialize_run_artifact(
                    rdir,
                    judge_spec=effective_judge_spec,
                    strict=strict if has_frozen_modality else False,
                ),
            }
        )
    return loaded_runs, judge_specs


def _entry_identity_fields(entry: Mapping[str, Any]) -> dict[str, Any]:
    meta_raw = entry.get("meta")
    meta: Mapping[str, Any] = meta_raw if isinstance(meta_raw, Mapping) else {}
    summary = entry.get("summary")
    arm = str(entry.get("arm") or meta.get("arm") or "").strip()
    variant = str(
        entry.get("variant")
        or _extract_run_variant(meta, arm)
    ).strip()
    policy_version = str(
        entry.get("policy_version") or _extract_run_policy_version(meta)
    ).strip()
    model_id = str(
        entry.get("model_id")
        or meta.get("model_revision")
        or getattr(summary, "model_id", "")
        or ""
    ).strip()
    host = str(
        entry.get("host")
        or getattr(summary, "harness", "")
        or ""
    ).strip()
    task_id = str(
        entry.get("task_id")
        or getattr(summary, "task_id", "")
        or ""
    ).strip()
    raw_repeat = entry.get("repeat_idx", getattr(summary, "repeat_idx", 0))
    try:
        repeat_idx = int(raw_repeat or 0)
    except (TypeError, ValueError):
        repeat_idx = 0
    artifact_raw = entry.get("artifact_text")
    artifact_text = artifact_raw if isinstance(artifact_raw, str) else ""
    return {
        "host": host,
        "model_id": model_id,
        "arm": arm,
        "variant": variant,
        "policy_version": policy_version,
        "task_id": task_id,
        "repeat_idx": repeat_idx,
        "artifact_text": artifact_text,
    }


def _strategy_id_string(
    model_id: str, arm: str, variant: str, policy_version: str
) -> str:
    return f"{model_id}|{arm}|{variant}|{policy_version}"


def _similarity_key(
    host: str, model_id: str, arm: str, variant: str, policy_version: str
) -> str:
    return f"{host}|{model_id}|{arm}|{variant}|{policy_version}"


def _granularity_label_from_counts(counts: Mapping[str, int]) -> str:
    if counts.get("chunk_approx"):
        return "chunk_approx"
    if counts.get("line_exact"):
        return "line_exact"
    if counts.get("char_exact"):
        return "char_exact"
    return "na"


def summarize_similarity_by_task_and_host(
    loaded_runs: Sequence[Mapping[str, Any]],
    *,
    allow_both_empty: bool = False,
) -> dict[str, Any]:
    """Aggregate similarity at task level, then average over independent tasks.

    Native strategies self-pair their repeats (``r*(r-1)/2`` raw pairs); each
    non-native strategy cross-pairs its repeats against the matched native
    repeats for the same ``(host, model_id, task_id)`` (``r*r`` raw pairs).
    Raw pairs are averaged into one task-level value before host aggregation.
    """
    normalized: list[dict[str, Any]] = []
    for entry in loaded_runs:
        normalized.append(_entry_identity_fields(entry))

    native_artifacts_by_task: dict[tuple[str, str, str], list[tuple[int, str]]] = {}
    for item in normalized:
        if item["arm"] == "vanilla":
            key = (item["host"], item["model_id"], item["task_id"])
            native_artifacts_by_task.setdefault(key, []).append(
                (item["repeat_idx"], item["artifact_text"])
            )

    task_groups: dict[
        tuple[str, str, str, str, str, str], list[tuple[int, str]]
    ] = {}
    for item in normalized:
        group_key = (
            item["host"],
            item["model_id"],
            item["arm"],
            item["variant"],
            item["policy_version"],
            item["task_id"],
        )
        task_groups.setdefault(group_key, []).append(
            (item["repeat_idx"], item["artifact_text"])
        )

    per_strategy: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    all_task_details: list[dict[str, Any]] = []
    for group_key in sorted(task_groups):
        (
            host,
            model_id,
            arm,
            variant,
            policy_version,
            task_id,
        ) = group_key
        repeats = sorted(task_groups[group_key], key=lambda pair: pair[0])
        scores: list[float] = []
        gran_counts: dict[str, int] = {}
        is_native = arm == "vanilla"
        if is_native:
            for i in range(len(repeats)):
                for j in range(i + 1, len(repeats)):
                    s, g = normalized_levenshtein_similarity(
                        repeats[i][1],
                        repeats[j][1],
                        allow_both_empty=allow_both_empty,
                        detailed=True,
                    )
                    if s is not None:
                        scores.append(float(s))
                        gran_counts[str(g)] = gran_counts.get(str(g), 0) + 1
        else:
            native_targets = sorted(
                native_artifacts_by_task.get((host, model_id, task_id), []),
                key=lambda pair: pair[0],
            )
            for _repeat, strategy_artifact in repeats:
                for _native_repeat, native_artifact in native_targets:
                    s, g = normalized_levenshtein_similarity(
                        strategy_artifact,
                        native_artifact,
                        allow_both_empty=allow_both_empty,
                        detailed=True,
                    )
                    if s is not None:
                        scores.append(float(s))
                        gran_counts[str(g)] = gran_counts.get(str(g), 0) + 1
        task_mean = (sum(scores) / len(scores)) if scores else None
        detail = {
            "host": host,
            "strategy_id": _strategy_id_string(
                model_id, arm, variant, policy_version
            ),
            "model_id": model_id,
            "arm": arm,
            "variant": variant,
            "policy_version": policy_version,
            "task_id": task_id,
            "task_mean_sim": task_mean,
            "raw_pair_count": len(scores),
            "granularity_detail": _granularity_label_from_counts(gran_counts),
            "granularity_counts": dict(sorted(gran_counts.items())),
        }
        all_task_details.append(detail)
        strategy_key = (host, model_id, arm, variant, policy_version)
        bucket = per_strategy.setdefault(
            strategy_key,
            {
                "host": host,
                "strategy_id": _strategy_id_string(
                    model_id, arm, variant, policy_version
                ),
                "key": _similarity_key(
                    host, model_id, arm, variant, policy_version
                ),
                "model_id": model_id,
                "arm": arm,
                "variant": variant,
                "policy_version": policy_version,
                "task_means": [],
                "tasks": [],
                "raw_pair_count": 0,
                "granularity_counts": {},
            },
        )
        bucket["tasks"].append(detail)
        bucket["raw_pair_count"] += len(scores)
        for g_key, g_val in gran_counts.items():
            bucket["granularity_counts"][g_key] = (
                bucket["granularity_counts"].get(g_key, 0) + g_val
            )
        if task_mean is not None:
            bucket["task_means"].append(task_mean)

    summaries: list[dict[str, Any]] = []
    by_host_strategy: dict[str, dict[str, Any]] = {}
    for key in sorted(per_strategy):
        bucket = per_strategy[key]
        means = bucket.pop("task_means")
        task_level = (sum(means) / len(means)) if means else None
        entry = {
            "host": bucket["host"],
            "strategy_id": bucket["strategy_id"],
            "key": bucket["key"],
            "model_id": bucket["model_id"],
            "arm": bucket["arm"],
            "variant": bucket["variant"],
            "policy_version": bucket["policy_version"],
            "task_level_similarity_pct": task_level,
            "independent_task_count": len(means),
            "raw_pair_count": bucket["raw_pair_count"],
            "granularity_counts": dict(sorted(bucket["granularity_counts"].items())),
            "tasks": sorted(bucket["tasks"], key=lambda t: t["task_id"]),
        }
        summaries.append(entry)
        by_host_strategy[entry["key"]] = entry
    return {
        "summaries": summaries,
        "by_host_strategy": by_host_strategy,
        "task_details": sorted(
            all_task_details, key=lambda t: (t["host"], t["strategy_id"], t["task_id"])
        ),
        "allow_both_empty": bool(allow_both_empty),
    }


def _pct_change(method_value: float | None, native_value: float | None) -> float | None:
    if method_value is None or native_value is None or native_value == 0:
        return None
    return _normalize_zero(
        (method_value - native_value) / native_value * 100.0
    )


def _ds_peak_cost_usd(
    uncached: int | None,
    cache_read: int | None,
    output: int | None,
    *,
    cached: bool,
) -> float | None:
    if any(
        isinstance(val, bool) or not isinstance(val, int) or val < 0
        for val in (uncached, cache_read, output)
    ):
        return None
    assert uncached is not None and cache_read is not None and output is not None
    billed_input = uncached if cached else (uncached + cache_read)
    cache_rate = _DS_PEAK_CACHE_READ_PER_1M if cached else 0.0
    cache_tokens = cache_read if cached else 0
    return (
        billed_input * _DS_PEAK_NON_CACHED_INPUT_PER_1M
        + cache_tokens * cache_rate
        + output * _DS_PEAK_OUTPUT_PER_1M
    ) / 1_000_000.0


def _metrics_usage_tuple(m: Run12Metrics) -> tuple[int | None, int | None, int | None]:
    return (
        _nonneg_int(m.uncached_input_display),
        _nonneg_int(m.cache_read_tokens),
        _nonneg_int(m.output_tokens),
    )


def _scale_tier_for_tokens(tokens: float) -> str:
    if tokens < 500_000:
        return "tier0_short"
    if tokens < 1_500_000:
        return "tier1_routine"
    if tokens <= 3_000_000:
        return "tier2_complex"
    return "tier3_heavy"


_EMPTY_FLIP_COUNTS: Final[dict[str, int]] = {
    "pass_to_pass": 0,
    "pass_to_fail": 0,
    "fail_to_pass": 0,
    "fail_to_fail": 0,
}


def _build_tier_stats(pairs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not pairs:
        return {
            "pair_count": 0,
            "task_count": 0,
            "complete_cost_pair_count": 0,
            "incomplete_cost_pair_count": 0,
            "native_ds_peak_cost_usd": None,
            "method_ds_peak_cost_usd": None,
            "net_cost_delta_pct": None,
            "median_pair_cost_delta_pct": None,
            "native_total_tokens": None,
            "method_total_tokens": None,
            "net_total_tokens_delta_pct": None,
            "native_output_tokens": None,
            "method_output_tokens": None,
            "output_tokens_delta_pct": None,
            "flip_counts": dict(_EMPTY_FLIP_COUNTS),
        }
    native_costs: list[float] = []
    method_costs: list[float] = []
    pair_cost_deltas: list[float] = []
    native_tokens: list[int] = []
    method_tokens: list[int] = []
    native_outputs: list[int] = []
    method_outputs: list[int] = []
    flips = dict(_EMPTY_FLIP_COUNTS)
    tasks: set[str] = set()
    complete_cost_pairs = 0
    for pair in pairs:
        tasks.add(pair["task_id"])
        n_m: Run12Metrics = pair["native_metrics"]
        m_m: Run12Metrics = pair["method_metrics"]
        n_u, n_h, n_o = _metrics_usage_tuple(n_m)
        m_u, m_h, m_o = _metrics_usage_tuple(m_m)
        n_cost = _ds_peak_cost_usd(n_u, n_h, n_o, cached=True)
        m_cost = _ds_peak_cost_usd(m_u, m_h, m_o, cached=True)
        if n_cost is not None and m_cost is not None:
            complete_cost_pairs += 1
            native_costs.append(n_cost)
            method_costs.append(m_cost)
            if n_cost > 0:
                pair_cost_deltas.append(
                    _normalize_zero((m_cost - n_cost) / n_cost * 100.0)
                )
        n_tok_total = _nonneg_int(n_m.net_total_tokens)
        m_tok_total = _nonneg_int(m_m.net_total_tokens)
        if n_tok_total is not None and m_tok_total is not None:
            native_tokens.append(n_tok_total)
            method_tokens.append(m_tok_total)
        if n_o is not None and m_o is not None:
            native_outputs.append(int(n_o))
            method_outputs.append(int(m_o))
        if n_m.binary_completed is not None and m_m.binary_completed is not None:
            n_pass = bool(n_m.binary_completed)
            m_pass = bool(m_m.binary_completed)
            if n_pass and m_pass:
                flips["pass_to_pass"] += 1
            elif n_pass and not m_pass:
                flips["pass_to_fail"] += 1
            elif not n_pass and m_pass:
                flips["fail_to_pass"] += 1
            else:
                flips["fail_to_fail"] += 1
    n_cost_sum = sum(native_costs) if native_costs else None
    m_cost_sum = sum(method_costs) if method_costs else None
    n_tok_sum = sum(native_tokens) if native_tokens else None
    m_tok_sum = sum(method_tokens) if method_tokens else None
    n_out_sum = sum(native_outputs) if native_outputs else None
    m_out_sum = sum(method_outputs) if method_outputs else None
    return {
        "pair_count": len(pairs),
        "task_count": len(tasks),
        "complete_cost_pair_count": complete_cost_pairs,
        "incomplete_cost_pair_count": len(pairs) - complete_cost_pairs,
        "native_ds_peak_cost_usd": n_cost_sum,
        "method_ds_peak_cost_usd": m_cost_sum,
        "net_cost_delta_pct": _pct_change(m_cost_sum, n_cost_sum),
        "median_pair_cost_delta_pct": (
            statistics.median(pair_cost_deltas) if pair_cost_deltas else None
        ),
        "native_total_tokens": n_tok_sum,
        "method_total_tokens": m_tok_sum,
        "net_total_tokens_delta_pct": _pct_change(m_tok_sum, n_tok_sum),
        "native_output_tokens": n_out_sum,
        "method_output_tokens": m_out_sum,
        "output_tokens_delta_pct": _pct_change(m_out_sum, n_out_sum),
        "flip_counts": flips,
    }


_TASK_TIER_OVERRIDE_FIELDS: Final[tuple[str, ...]] = (
    "scale_tier",
    "scale_tier_key",
    "task_scale_tier",
    "frozen_scale_tier",
    "frozen_tier",
    "scale_tier_override",
    "tier_override",
    "task_tier",
    "tier",
)


def _extract_frozen_scale_tier(pair: Mapping[str, Any]) -> str | None:
    for key in ("native_entry", "method_entry"):
        entry = pair.get(key)
        if not isinstance(entry, Mapping):
            continue
        for field in _TASK_TIER_OVERRIDE_FIELDS:
            val = entry.get(field)
            if isinstance(val, str) and val in _SCALE_TIER_KEYS:
                return val
        meta = entry.get("meta")
        if isinstance(meta, Mapping):
            for container in _meta_identity_containers(meta):
                for field in _TASK_TIER_OVERRIDE_FIELDS:
                    val = container.get(field)
                    if isinstance(val, str) and val in _SCALE_TIER_KEYS:
                        return val
    return None


_UNNECESSARY_TOOL_CALL_KEYS: Final[tuple[str, ...]] = (
    "unnecessary_tool_calls_count",
    "unnecessary_tool_calls",
    "unnecessary_tool_call_count",
    "tool_level_unnecessary_calls",
)


def _metric_unnecessary_tool_calls(
    entry: Mapping[str, Any] | None, metrics: Run12Metrics
) -> int | None:
    for attr in _UNNECESSARY_TOOL_CALL_KEYS:
        val = getattr(metrics, attr, None)
        if _coerce_nonneg_int(val) is not None:
            return int(val)
    if isinstance(entry, Mapping):
        for field in _UNNECESSARY_TOOL_CALL_KEYS:
            val = entry.get(field)
            if _coerce_nonneg_int(val) is not None:
                return int(val)
        meta = entry.get("meta")
        if isinstance(meta, Mapping):
            for container in _meta_identity_containers(meta):
                for field in _UNNECESSARY_TOOL_CALL_KEYS:
                    val = container.get(field)
                    if _coerce_nonneg_int(val) is not None:
                        return int(val)
    return None


def _entry_reasoning_tokens(entry: Mapping[str, Any]) -> int | None:
    val = _coerce_nonneg_int(entry.get("reasoning_tokens"))
    if val is not None:
        return val
    meta_raw = entry.get("meta")
    if isinstance(meta_raw, Mapping):
        for key in (
            "reasoning_tokens",
            "total_reasoning_tokens",
            "reasoning_tokens_total",
        ):
            val = _coerce_nonneg_int(meta_raw.get(key))
            if val is not None:
                return val
    return None


def _compute_billing_diagnostics(
    pairs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    sums = {
        "n_u": 0,
        "n_h": 0,
        "n_o": 0,
        "m_u": 0,
        "m_h": 0,
        "m_o": 0,
        "n_real": 0.0,
        "m_real": 0.0,
        "n_cf": 0.0,
        "m_cf": 0.0,
    }
    used = 0
    for pair in pairs:
        n_m: Run12Metrics = pair["native_metrics"]
        m_m: Run12Metrics = pair["method_metrics"]
        n_u, n_h, n_o = _metrics_usage_tuple(n_m)
        m_u, m_h, m_o = _metrics_usage_tuple(m_m)
        if None in (n_u, n_h, n_o, m_u, m_h, m_o):
            continue
        used += 1
        assert n_u is not None and n_h is not None and n_o is not None
        assert m_u is not None and m_h is not None and m_o is not None
        sums["n_u"] += n_u
        sums["n_h"] += n_h
        sums["n_o"] += n_o
        sums["m_u"] += m_u
        sums["m_h"] += m_h
        sums["m_o"] += m_o
        n_real = _ds_peak_cost_usd(n_u, n_h, n_o, cached=True) or 0.0
        m_real = _ds_peak_cost_usd(m_u, m_h, m_o, cached=True) or 0.0
        n_cf = _ds_peak_cost_usd(n_u, n_h, n_o, cached=False) or 0.0
        m_cf = _ds_peak_cost_usd(m_u, m_h, m_o, cached=False) or 0.0
        sums["n_real"] += n_real
        sums["m_real"] += m_real
        sums["n_cf"] += n_cf
        sums["m_cf"] += m_cf
    if used == 0:
        return {
            "real_ds_peak_cached_cost_usd": {
                "native": None,
                "method": None,
                "delta_pct": None,
            },
            "counterfactual_uncached_cost_usd": {
                "native": None,
                "method": None,
                "delta_pct": None,
            },
            "effective_usd_per_m_tokens": {
                "native": None,
                "method": None,
                "delta_pct": None,
            },
            "cache_hit_rate_pct": {
                "native": None,
                "method": None,
                "delta_pct": None,
            },
        }
    n_total = sums["n_u"] + sums["n_h"] + sums["n_o"]
    m_total = sums["m_u"] + sums["m_h"] + sums["m_o"]

    def _eff(cost: float, total: int) -> float | None:
        return cost / (total / 1_000_000.0) if total > 0 else None

    def _hit(read: int, uncached: int) -> float | None:
        denom = read + uncached
        return read / denom * 100.0 if denom > 0 else None

    n_eff = _eff(sums["n_real"], n_total)
    m_eff = _eff(sums["m_real"], m_total)
    n_hit = _hit(sums["n_h"], sums["n_u"])
    m_hit = _hit(sums["m_h"], sums["m_u"])
    return {
        "real_ds_peak_cached_cost_usd": {
            "native": sums["n_real"],
            "method": sums["m_real"],
            "delta_pct": _pct_change(sums["m_real"], sums["n_real"]),
        },
        "counterfactual_uncached_cost_usd": {
            "native": sums["n_cf"],
            "method": sums["m_cf"],
            "delta_pct": _pct_change(sums["m_cf"], sums["n_cf"]),
        },
        "effective_usd_per_m_tokens": {
            "native": n_eff,
            "method": m_eff,
            "delta_pct": _pct_change(m_eff, n_eff),
        },
        "cache_hit_rate_pct": {
            "native": n_hit,
            "method": m_hit,
            "delta_pct": _pct_change(m_hit, n_hit),
        },
    }


def _compute_external_baseline_diagnostics(
    external_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute paired ds_peak cached vs uncached counterfactual cost per external baseline."""
    results: dict[str, Any] = {}
    for _fw_disp, _bl_disp, fw_key, bl_key in EXTERNAL_BASELINE_ROWS:
        matching = _matching_external_records(external_records, fw_key, bl_key)
        method_recs = [r for r in matching if r.get("arm") == "baseline_method"]
        native_recs = [r for r in matching if r.get("arm") == "framework_native"]
        native_by_pair: dict[tuple[str, int], Mapping[str, Any]] = {}
        for rec in native_recs:
            native_by_pair[_external_pair_key(rec)] = rec
        n_u = n_h = n_o = 0
        m_u = m_h = m_o = 0
        used = 0
        for mrec in method_recs:
            nrec = native_by_pair.get(_external_pair_key(mrec))
            if nrec is None:
                continue
            mt = _external_diagnostic_tokens(mrec)
            nt = _external_diagnostic_tokens(nrec)
            if mt is None or nt is None:
                continue
            used += 1
            n_u += nt[0]
            n_h += nt[1]
            n_o += nt[2]
            m_u += mt[0]
            m_h += mt[1]
            m_o += mt[2]
        if used == 0:
            results[bl_key] = {
                "baseline_key": bl_key,
                "framework_key": fw_key,
                "pair_count": 0,
                "real_ds_peak_cached_cost_usd": {
                    "native": None,
                    "method": None,
                    "delta_pct": None,
                },
                "counterfactual_uncached_cost_usd": {
                    "native": None,
                    "method": None,
                    "delta_pct": None,
                },
                "effective_usd_per_m_tokens": {
                    "native": None,
                    "method": None,
                    "delta_pct": None,
                },
                "cache_hit_rate_pct": {
                    "native": None,
                    "method": None,
                    "delta_pct": None,
                },
            }
            continue
        n_real = _ds_peak_cost_usd(n_u, n_h, n_o, cached=True) or 0.0
        m_real = _ds_peak_cost_usd(m_u, m_h, m_o, cached=True) or 0.0
        n_cf = _ds_peak_cost_usd(n_u, n_h, n_o, cached=False) or 0.0
        m_cf = _ds_peak_cost_usd(m_u, m_h, m_o, cached=False) or 0.0
        n_total = n_u + n_h + n_o
        m_total = m_u + m_h + m_o
        n_eff = n_real / (n_total / 1_000_000.0) if n_total > 0 else None
        m_eff = m_real / (m_total / 1_000_000.0) if m_total > 0 else None
        n_hit_denom = n_h + n_u
        m_hit_denom = m_h + m_u
        n_hit = n_h / n_hit_denom * 100.0 if n_hit_denom > 0 else None
        m_hit = m_h / m_hit_denom * 100.0 if m_hit_denom > 0 else None
        results[bl_key] = {
            "baseline_key": bl_key,
            "framework_key": fw_key,
            "pair_count": used,
            "real_ds_peak_cached_cost_usd": {
                "native": n_real,
                "method": m_real,
                "delta_pct": _pct_change(m_real, n_real),
            },
            "counterfactual_uncached_cost_usd": {
                "native": n_cf,
                "method": m_cf,
                "delta_pct": _pct_change(m_cf, n_cf),
            },
            "effective_usd_per_m_tokens": {
                "native": n_eff,
                "method": m_eff,
                "delta_pct": _pct_change(m_eff, n_eff),
            },
            "cache_hit_rate_pct": {
                "native": n_hit,
                "method": m_hit,
                "delta_pct": _pct_change(m_hit, n_hit),
            },
        }
    return results


def compute_internal_diagnostics(
    loaded_runs: Sequence[Mapping[str, Any]],
    *,
    metrics_by_index: Mapping[int, Run12Metrics] | None = None,
    similarity_summary: Mapping[str, Any] | None = None,
    pricing_profile: str = "ds_peak",
    pricing: PricingTable | None = None,
    allow_both_empty: bool = False,
    external_records: Sequence[Mapping[str, Any]] | None = None,
    external_baseline_dir: Path | None = None,
    precomputed_external_records: Sequence[Mapping[str, Any]] | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """Build the internal four-tier staircase & baseline-strike diagnostics bundle.

    Uses the default ``ds_peak`` rates for the cached/uncached dual-billing
    diagnostics and a task-level similarity aggregation over independent tasks.
    """
    effective_pricing = (
        pricing if pricing is not None else default_ds_peak_pricing_table()
    )
    if external_records is not None:
        resolved_external_records: list[Mapping[str, Any]] = list(external_records)
    elif precomputed_external_records is not None or external_baseline_dir is not None:
        resolved_external_records = _parse_external_records(
            external_baseline_dir,
            pricing=effective_pricing,
            strict=strict,
            precomputed_records=precomputed_external_records,
        )
    else:
        resolved_external_records = []
    if similarity_summary is None:
        similarity_summary = summarize_similarity_by_task_and_host(
            loaded_runs, allow_both_empty=allow_both_empty
        )
    sim_by_key_raw = similarity_summary.get("by_host_strategy")
    sim_by_key: Mapping[str, Any] = (
        sim_by_key_raw if isinstance(sim_by_key_raw, Mapping) else {}
    )

    entries_info: list[dict[str, Any]] = []
    for idx, entry in enumerate(loaded_runs):
        identity = _entry_identity_fields(entry)
        metrics = entry.get("metrics") or entry.get("run_metrics")
        if not isinstance(metrics, Run12Metrics):
            metrics = None
        if metrics is None and metrics_by_index is not None:
            metrics = metrics_by_index.get(idx)
        if not isinstance(metrics, Run12Metrics):
            metrics = None
        entries_info.append(
            {
                "entry": entry,
                "identity": identity,
                "metrics": metrics,
            }
        )

    native_by_key: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    for info in entries_info:
        ident = info["identity"]
        if ident["arm"] != "vanilla":
            continue
        pair_key = (
            ident["host"],
            ident["model_id"],
            ident["task_id"],
            ident["repeat_idx"],
        )
        if pair_key in native_by_key:
            raise ValueError(
                f"duplicate_native_pair_key host={pair_key[0]!r} "
                f"model={pair_key[1]!r} task={pair_key[2]!r} "
                f"repeat={pair_key[3]}"
            )
        native_by_key[pair_key] = info

    # Global per-(host, task_id) scale tier computed from ALL native repeats so
    # every strategy places the same task in the exact same tier even when
    # strategies match asymmetric repeat subsets.
    global_task_tier: dict[tuple[str, str], str] = {}
    native_task_tokens: dict[tuple[str, str], list[int]] = {}
    native_task_override: dict[tuple[str, str], str] = {}
    for native_info in native_by_key.values():
        ident = native_info["identity"]
        host_task_key = (ident["host"], ident["task_id"])
        override = _extract_frozen_scale_tier(
            {"native_entry": native_info["entry"]}
        )
        if override is not None and host_task_key not in native_task_override:
            native_task_override[host_task_key] = override
        native_metrics = native_info["metrics"]
        if (
            native_metrics is not None
            and native_metrics.net_total_tokens is not None
        ):
            native_task_tokens.setdefault(host_task_key, []).append(
                int(native_metrics.net_total_tokens)
            )
    for host_task_key in set(native_task_tokens) | set(native_task_override):
        override = native_task_override.get(host_task_key)
        if override is not None:
            global_task_tier[host_task_key] = override
            continue
        token_values = native_task_tokens.get(host_task_key) or []
        if token_values:
            global_task_tier[host_task_key] = _scale_tier_for_tokens(
                sum(token_values) / len(token_values)
            )

    groups: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = {}
    for info in entries_info:
        ident = info["identity"]
        group_key = (
            ident["host"],
            ident["model_id"],
            ident["arm"],
            ident["variant"],
            ident["policy_version"],
        )
        groups.setdefault(group_key, []).append(info)

    strategy_entries: list[dict[str, Any]] = []
    by_strategy: dict[str, dict[str, Any]] = {}
    for group_key in sorted(groups):
        host, model_id, arm, variant, policy_version = group_key
        members = groups[group_key]
        pairs: list[dict[str, Any]] = []
        unmatched_runs = 0
        for method_info in members:
            m_ident = method_info["identity"]
            m_metrics = method_info["metrics"]
            if m_metrics is None:
                unmatched_runs += 1
                continue
            if arm == "vanilla":
                native_info = method_info
            else:
                native_info = native_by_key.get(
                    (
                        host,
                        model_id,
                        m_ident["task_id"],
                        m_ident["repeat_idx"],
                    )
                )
            if native_info is None or native_info["metrics"] is None:
                unmatched_runs += 1
                continue
            pairs.append(
                {
                    "task_id": m_ident["task_id"],
                    "repeat_idx": m_ident["repeat_idx"],
                    "native_entry": native_info["entry"],
                    "method_entry": method_info["entry"],
                    "native_metrics": native_info["metrics"],
                    "method_metrics": m_metrics,
                }
            )

        tier_pairs: dict[str, list[dict[str, Any]]] = {
            "all": list(pairs),
            "tier0_short": [],
            "tier1_routine": [],
            "tier2_complex": [],
            "tier3_heavy": [],
        }
        task_tokens: dict[str, list[int]] = {}
        task_tier_override: dict[str, str] = {}
        for pair in pairs:
            task_key = str(pair["task_id"])
            override = _extract_frozen_scale_tier(pair)
            if override is not None and task_key not in task_tier_override:
                task_tier_override[task_key] = override
            n_tokens = pair["native_metrics"].net_total_tokens
            if n_tokens is not None:
                task_tokens.setdefault(task_key, []).append(int(n_tokens))
        for pair in pairs:
            task_key = str(pair["task_id"])
            tier_key = global_task_tier.get((host, task_key))
            if tier_key is None:
                tier_key = task_tier_override.get(task_key)
            if tier_key is None:
                token_values = task_tokens.get(task_key) or []
                if not token_values:
                    continue
                mean_tokens = sum(token_values) / len(token_values)
                tier_key = _scale_tier_for_tokens(mean_tokens)
            tier_pairs[tier_key].append(pair)
        staircase = {
            key: _build_tier_stats(tier_pairs[key])
            for key in ("all", *_SCALE_TIER_KEYS)
        }

        billing = _compute_billing_diagnostics(pairs)

        # Per-turn output & reasoning compensation
        n_out_total = 0
        m_out_total = 0
        n_turns_total = 0
        m_turns_total = 0
        outputs_healthy = bool(pairs)
        for pair in pairs:
            n_m: Run12Metrics = pair["native_metrics"]
            m_m: Run12Metrics = pair["method_metrics"]
            n_o = n_m.output_tokens
            m_o = m_m.output_tokens
            if n_o is None or m_o is None:
                outputs_healthy = False
            else:
                n_out_total += int(n_o)
                m_out_total += int(m_o)
            n_turns_total += int(n_m.host_llm_turns)
            m_turns_total += int(m_m.host_llm_turns)
        n_mean_out = (
            n_out_total / n_turns_total
            if outputs_healthy and n_turns_total > 0
            else None
        )
        m_mean_out = (
            m_out_total / m_turns_total
            if outputs_healthy and m_turns_total > 0
            else None
        )

        n_reasoning_ok = bool(pairs)
        m_reasoning_ok = bool(pairs)
        n_reasoning_total = 0
        m_reasoning_total = 0
        for pair in pairs:
            n_r = _entry_reasoning_tokens(pair["native_entry"])
            m_r = _entry_reasoning_tokens(pair["method_entry"])
            if n_r is None:
                n_reasoning_ok = False
            else:
                n_reasoning_total += n_r
            if m_r is None:
                m_reasoning_ok = False
            else:
                m_reasoning_total += m_r
        n_mean_reasoning = (
            n_reasoning_total / n_turns_total
            if n_reasoning_ok and n_turns_total > 0
            else None
        )
        m_mean_reasoning = (
            m_reasoning_total / m_turns_total
            if m_reasoning_ok and m_turns_total > 0
            else None
        )
        per_turn = {
            "mean_output_tokens_per_turn": {
                "native": n_mean_out,
                "method": m_mean_out,
                "delta_pct": _pct_change(m_mean_out, n_mean_out),
            },
            "mean_reasoning_tokens_per_turn": {
                "native": n_mean_reasoning,
                "method": m_mean_reasoning,
                "delta_pct": _pct_change(m_mean_reasoning, n_mean_reasoning),
            },
        }

        # Reduction selectivity: keep event-level counts separate from tool-call
        # counts; only derive non-flagged tool calls when tool-level counts exist.
        unnec_native = 0
        unnec_method = 0
        executed_native = 0
        executed_method = 0
        tool_unnec_native = 0
        tool_unnec_method = 0
        tool_level_available = bool(pairs)
        for pair in pairs:
            n_m = pair["native_metrics"]
            m_m = pair["method_metrics"]
            unnec_native += int(n_m.unnecessary_events_count)
            unnec_method += int(m_m.unnecessary_events_count)
            executed_native += int(n_m.executed_tool_count)
            executed_method += int(m_m.executed_tool_count)
            n_tool = _metric_unnecessary_tool_calls(
                pair.get("native_entry"), n_m
            )
            m_tool = _metric_unnecessary_tool_calls(
                pair.get("method_entry"), m_m
            )
            if n_tool is None or m_tool is None:
                tool_level_available = False
            else:
                tool_unnec_native += int(n_tool)
                tool_unnec_method += int(m_tool)
        if tool_level_available:
            non_flagged_native: int | None = max(
                0, executed_native - tool_unnec_native
            )
            non_flagged_method: int | None = max(
                0, executed_method - tool_unnec_method
            )
            non_flagged_est: dict[str, Any] | None = {
                "native": non_flagged_native,
                "method": non_flagged_method,
                "delta": non_flagged_method - non_flagged_native,
                "status": "tool_level",
            }
            selectivity_basis = "tool_level"
        else:
            non_flagged_native = None
            non_flagged_method = None
            non_flagged_est = None
            selectivity_basis = "event_level_proxy"
        selectivity = {
            "basis": selectivity_basis,
            "selectivity_basis": selectivity_basis,
            "level": selectivity_basis,
            "event_level_proxy": selectivity_basis == "event_level_proxy",
            "unnecessary_events_native": unnec_native,
            "unnecessary_events_method": unnec_method,
            "unnecessary_events_delta": unnec_method - unnec_native,
            "delta_unnecessary_events": unnec_method - unnec_native,
            "executed_tool_calls_native": executed_native,
            "executed_tool_calls_method": executed_method,
            "executed_tool_calls_delta": executed_method - executed_native,
            "unnecessary_tool_calls_native": (
                tool_unnec_native if tool_level_available else None
            ),
            "unnecessary_tool_calls_method": (
                tool_unnec_method if tool_level_available else None
            ),
            "unnecessary_tool_calls_delta": (
                tool_unnec_method - tool_unnec_native
                if tool_level_available
                else None
            ),
            "non_flagged_tool_calls_est": non_flagged_est,
            "non_flagged_tool_calls_est_status": selectivity_basis,
            "non_flagged_tool_calls_est_native": non_flagged_native,
            "non_flagged_tool_calls_est_method": non_flagged_method,
            "non_flagged_tool_calls_est_delta": (
                None
                if non_flagged_native is None or non_flagged_method is None
                else non_flagged_method - non_flagged_native
            ),
            "u_steps": {
                "native": unnec_native,
                "method": unnec_method,
                "delta": unnec_method - unnec_native,
            },
        }

        # Fail<->Pass 4-cell flips
        flip_counts = dict(_EMPTY_FLIP_COUNTS)
        pass_to_fail_tasks: set[str] = set()
        fail_to_pass_tasks: set[str] = set()
        for pair in pairs:
            n_bin = pair["native_metrics"].binary_completed
            m_bin = pair["method_metrics"].binary_completed
            if n_bin is None or m_bin is None:
                continue
            n_pass = bool(n_bin)
            m_pass = bool(m_bin)
            if n_pass and m_pass:
                flip_counts["pass_to_pass"] += 1
            elif n_pass and not m_pass:
                flip_counts["pass_to_fail"] += 1
                pass_to_fail_tasks.add(str(pair["task_id"]))
            elif not n_pass and m_pass:
                flip_counts["fail_to_pass"] += 1
                fail_to_pass_tasks.add(str(pair["task_id"]))
            else:
                flip_counts["fail_to_fail"] += 1
        flips = {
            **flip_counts,
            "pass_to_fail_tasks": sorted(pass_to_fail_tasks),
            "fail_to_pass_tasks": sorted(fail_to_pass_tasks),
        }

        sim_key = _similarity_key(
            host, model_id, arm, variant, policy_version
        )
        sim_entry = sim_by_key.get(sim_key)
        if not isinstance(sim_entry, Mapping):
            sim_entry = {}
        strategy_sim = {
            "task_level_similarity_pct": sim_entry.get(
                "task_level_similarity_pct"
            ),
            "independent_task_count": int(
                sim_entry.get("independent_task_count", 0) or 0
            ),
            "raw_pair_count": int(sim_entry.get("raw_pair_count", 0) or 0),
            "granularity_counts": dict(
                sim_entry.get("granularity_counts") or {}
            ),
        }

        strategy_key_str = f"{host}|{_strategy_id_string(model_id, arm, variant, policy_version)}"
        strategy_entry = {
            "host": host,
            "model_id": model_id,
            "arm": arm,
            "variant": variant,
            "policy_version": policy_version,
            "strategy_id": _strategy_id_string(
                model_id, arm, variant, policy_version
            ),
            "strategy_key": strategy_key_str,
            "pair_count": len(pairs),
            "unmatched_run_count": unmatched_runs,
            "scale_staircase": staircase,
            "four_tier_staircase": staircase,
            "billing": billing,
            "per_turn": per_turn,
            "selectivity": selectivity,
            "unnecessary_events_native": unnec_native,
            "unnecessary_events_method": unnec_method,
            "delta_unnecessary_events": unnec_method - unnec_native,
            "unnecessary_events_delta": unnec_method - unnec_native,
            "executed_tool_calls_native": executed_native,
            "executed_tool_calls_method": executed_method,
            "executed_tool_calls_delta": executed_method - executed_native,
            "selectivity_basis": selectivity_basis,
            "non_flagged_tool_calls_est": non_flagged_est,
            "u_steps": selectivity["u_steps"],
            "flips": flips,
            "pass_to_pass": flip_counts["pass_to_pass"],
            "pass_to_fail": flip_counts["pass_to_fail"],
            "fail_to_pass": flip_counts["fail_to_pass"],
            "fail_to_fail": flip_counts["fail_to_fail"],
            "pass_to_fail_tasks": flips["pass_to_fail_tasks"],
            "fail_to_pass_tasks": flips["fail_to_pass_tasks"],
            "similarity": strategy_sim,
            "task_level_similarity_pct": strategy_sim[
                "task_level_similarity_pct"
            ],
            "independent_task_count": strategy_sim["independent_task_count"],
            "raw_pair_count": strategy_sim["raw_pair_count"],
            "granularity_counts": strategy_sim["granularity_counts"],
        }
        strategy_entries.append(strategy_entry)
        by_strategy[strategy_key_str] = strategy_entry

    return {
        "schema_version": "rq4-internal-diagnostics-v1",
        "pricing_profile": pricing_profile,
        "scale_tier_thresholds": {
            "tier0_short": {"min_inclusive": 0, "max_exclusive": 500_000},
            "tier1_routine": {
                "min_inclusive": 500_000,
                "max_exclusive": 1_500_000,
            },
            "tier2_complex": {
                "min_inclusive": 1_500_000,
                "max_inclusive": 3_000_000,
            },
            "tier3_heavy": {"min_exclusive": 3_000_000, "max_inclusive": None},
        },
        "similarity": similarity_summary,
        "external_baselines": _compute_external_baseline_diagnostics(
            resolved_external_records
        ),
        "strategies": strategy_entries,
        "by_strategy": by_strategy,
    }


def aggregate_unified_24x14_table(
    root: Path,
    batch_id: str,
    *,
    pricing: PricingTable | None = None,
    external_baseline_dir: Path | None = None,
    tool_call_display_mode: Literal["executed", "attempt"] = "executed",
    rescan_mode: Literal["structure-only", "full"] = "structure-only",
    strict: bool = True,
    precomputed_run_reports: Sequence[Mapping[str, Any]] | None = None,
    precomputed_external_records: Sequence[Mapping[str, Any]] | None = None,
    dev_codemod_task_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Aggregate a batch's runs and external baselines into the 24x14 table."""
    effective_pricing = (
        pricing if pricing is not None else default_ds_peak_pricing_table()
    )
    explicit_codemod_ids: list[str] | None = None
    if dev_codemod_task_ids is not None:
        explicit_codemod_ids = _normalize_codemod_task_ids(
            dev_codemod_task_ids, strict=strict
        )
    loaded_runs, judge_specs = _load_batch_runs(
        root,
        batch_id,
        pricing=effective_pricing,
        rescan_mode=rescan_mode,
        strict=strict,
        precomputed_run_reports=precomputed_run_reports,
    )

    # Strong pairing-key validation: reject duplicate (host, arm, model, task,
    # repeat) cells before any aggregation so a later row can never silently
    # overwrite or cross-repeat pair against the wrong native run.
    seen_cell_keys: set[tuple[str, str, str, str, int]] = set()
    for entry in loaded_runs:
        cell_key = (
            str(entry["host"]),
            str(entry["arm"]),
            str(entry.get("model_id") or ""),
            str(entry["task_id"]),
            int(entry["repeat_idx"]),
        )
        if cell_key in seen_cell_keys:
            raise ValueError(
                f"duplicate_run_cell_key host={cell_key[0]!r} arm={cell_key[1]!r} "
                f"task={cell_key[3]!r} repeat={cell_key[4]}"
            )
        seen_cell_keys.add(cell_key)

    # Never silently merge distinct strategy variants into one formal row.
    seen_variants_by_host_arm: dict[tuple[str, str], set[tuple[str, str, str]]] = {}
    for entry in loaded_runs:
        host_arm_key = (entry["host"], entry["arm"])
        variant_identity = (
            str(entry.get("model_id") or ""),
            str(entry.get("variant") or ""),
            str(entry.get("policy_version") or ""),
        )
        seen_variants_by_host_arm.setdefault(host_arm_key, set()).add(
            variant_identity
        )
    for (host_key, arm_key), identities in seen_variants_by_host_arm.items():
        if len(identities) > 1:
            raise ValueError(
                f"multiple_strategy_variants_in_formal_row host={host_key!r} "
                f"arm={arm_key!r} strategies={sorted(identities)!r}"
            )

    # Formal isolation: development strategy variants must never enter the
    # formal 24x14 table whenever strict=True (no bypass kwarg).
    if strict:
        for entry in loaded_runs:
            arm_key = str(entry.get("arm") or "")
            host_key = str(entry.get("host") or "")
            variant = str(entry.get("variant") or "")
            if _is_dev_strategy_variant(variant, arm_key):
                raise ValueError(
                    f"dev_strategy_variant_in_formal_table host={host_key!r} "
                    f"arm={arm_key!r} variant={variant!r}"
                )

    pairing_warnings: list[str] = []
    ext_records = _parse_external_records(
        external_baseline_dir,
        pricing=effective_pricing,
        strict=strict,
        precomputed_records=precomputed_external_records,
    )
    if strict and explicit_codemod_ids is not None:
        _validate_codemod_subset_keys(
            dev_codemod_task_ids=explicit_codemod_ids,
            loaded_runs=loaded_runs,
            ext_records=ext_records,
        )

    # Index native baseline runs per (host, task_id)
    native_by_host_task: dict[tuple[str, str], list[dict[str, Any]]] = {}
    native_by_key: dict[tuple[str, str, int], dict[str, Any]] = {}
    native_keys_by_host: dict[str, set[tuple[str, int]]] = {}
    for entry in loaded_runs:
        if entry["arm"] == "vanilla":
            native_by_host_task.setdefault(
                (entry["host"], entry["task_id"]), []
            ).append(entry)
            native_by_key[
                (entry["host"], entry["task_id"], entry["repeat_idx"])
            ] = entry
            native_keys_by_host.setdefault(entry["host"], set()).add(
                (entry["task_id"], int(entry["repeat_idx"]))
            )

    if strict:
        for entry in loaded_runs:
            if entry["arm"] == "vanilla":
                continue
            native_entry = native_by_key.get(
                (
                    entry["host"],
                    entry["task_id"],
                    int(entry["repeat_idx"]),
                )
            )
            if native_entry is None:
                continue
            method_model_id = str(entry.get("model_id") or "").strip()
            native_model_id = str(
                native_entry.get("model_id") or ""
            ).strip()
            if (
                method_model_id
                and native_model_id
                and method_model_id != native_model_id
            ):
                raise ValueError(
                    f"model_id_mismatch_in_formal_pair "
                    f"host={entry['host']!r} arm={entry['arm']!r} "
                    f"task={entry['task_id']!r} "
                    f"repeat={int(entry['repeat_idx'])} "
                    f"method_model={method_model_id!r} "
                    f"native_model={native_model_id!r}"
                )

    # Compute 12 metrics per run
    metrics_by_cell: dict[tuple[str, str], list[Run12Metrics]] = {}
    entries_by_cell: dict[tuple[str, str], list[dict[str, Any]]] = {}
    entry_metrics: dict[int, Run12Metrics] = {}
    for idx, entry in enumerate(loaded_runs):
        host = entry["host"]
        arm = entry["arm"]
        tid = entry["task_id"]
        rep = entry["repeat_idx"]
        meta = entry["meta"]
        peers = native_by_host_task.get((host, tid), [])
        peer_artifacts = [p["artifact_text"] for p in peers]
        paired_native = native_by_key.get((host, tid, rep))
        baseline_cost = (
            paired_native["summary"].net_total_cost_usd
            if paired_native is not None
            else None
        )
        has_artifact_spec = bool(entry.get("has_artifact_spec", True))
        m12 = compute_run_12_metrics(
            entry["run_dir"],
            summary=entry["summary"],
            shadow_rescan=entry["report"]["shadow_rescan"],
            wall_time_sec=meta.get("wall_time_sec"),
            baseline_artifacts=peer_artifacts if (arm != "vanilla" and has_artifact_spec) else (),
            peer_artifacts=peer_artifacts if (arm == "vanilla" and has_artifact_spec) else (),
            is_native_baseline=(arm == "vanilla"),
            baseline_cost_usd=baseline_cost,
            judge_spec=entry.get("effective_judge_spec") or judge_specs.get(tid),
            arm=arm,
            run_id=str(meta.get("run_id") or entry["run_dir"].name),
            timed_out=bool(meta.get("timed_out", False)),
            infra_error=_meta_infra_error(meta),
        )
        entry_metrics[idx] = m12
        entry["metrics"] = m12
        metrics_by_cell.setdefault((host, arm), []).append(m12)
        entries_by_cell.setdefault((host, arm), []).append(entry)

    rows: list[dict[str, Any]] = []
    for fw_disp, bl_disp, fw_key, bl_key in EXTERNAL_BASELINE_ROWS:
        rows.append(
            _build_external_row(
                fw_disp,
                bl_disp,
                fw_key,
                bl_key,
                ext_records,
                tool_call_display_mode=tool_call_display_mode,
                strict=strict,
                warnings=pairing_warnings,
            )
        )

    for host_disp, host_key in FORMAL_HOST_ROWS:
        for arm_disp, arm_key in FORMAL_ARM_ROWS:
            cell_metrics = metrics_by_cell.get((host_key, arm_key), [])
            cell_entries = entries_by_cell.get((host_key, arm_key), [])
            is_native = arm_key == "vanilla"
            frozen_models = sorted(
                {
                    m
                    for e in cell_entries
                    for m in (e.get("model_id", ""), e.get("aux_model_id", ""))
                    if isinstance(m, str) and m.strip()
                }
            )
            has_local_mock = any(_is_local_mock_model(m) for m in frozen_models)
            effective_host_disp = (
                f"{host_disp} [本地模拟]" if has_local_mock else host_disp
            )
            if not cell_metrics:
                rows.append(
                    {
                        "section": "host_arm",
                        "section_display": "主实验四宿主消融（20 行）",
                        "framework_key": host_key,
                        "framework_display": effective_host_disp,
                        "method_display": arm_disp,
                        "arm": arm_key,
                        "status": "not_scheduled",
                        "sample_count": 0,
                        "frozen_models": frozen_models,
                        "has_local_mock": has_local_mock,
                        "display_cells": ["N/A"] * 12,
                        "uncached_input_display": None,
                        "cache_read_tokens": None,
                        "output_tokens": None,
                        "net_total_tokens": None,
                        "tool_overhead_tokens": None,
                        "net_cost_usd": None,
                        "cost_savings_pct": None,
                        "cost_delta_pct": None,
                        "executed_tool_count": None,
                        "tool_attempt_count": None,
                        "loop_count": None,
                        "loop_count_executed": None,
                        "loop_count_initiated": None,
                        "output_similarity_pct": None,
                        "rescan_mode": "structure_only",
                    }
                )
                continue

            if is_native:
                pairs_complete = True
                paired_metrics = cell_metrics
            else:
                pairs_complete = _validate_paired_key_sets(
                    strict=strict,
                    context=f"host={host_key} arm={arm_key}",
                    method_name=arm_key,
                    method_keys={
                        (m.task_id, int(m.repeat_idx)) for m in cell_metrics
                    },
                    native_name="原生基线(vanilla)",
                    native_keys=native_keys_by_host.get(host_key, set()),
                    warnings=pairing_warnings,
                )
                paired_metrics = [
                    m
                    for m in cell_metrics
                    if native_by_key.get((host_key, m.task_id, m.repeat_idx)) is not None
                ]

            u_mean = _mean_or_none([m.uncached_input_display for m in cell_metrics])
            c_mean = _mean_or_none([m.cache_read_tokens for m in cell_metrics])
            o_mean = _mean_or_none([m.output_tokens for m in cell_metrics])
            ov_mean = _mean_or_none([m.tool_overhead_tokens for m in cell_metrics])
            u_disp = round(u_mean) if u_mean is not None else None
            c_disp = round(c_mean) if c_mean is not None else None
            o_disp = round(o_mean) if o_mean is not None else None
            t_disp = (
                (u_disp + c_disp + o_disp)
                if (u_disp is not None and c_disp is not None and o_disp is not None)
                else None
            )
            ov_disp = round(ov_mean) if ov_mean is not None else None

            cost_mean = _mean_or_none(
                [_valid_cost_usd(m.net_cost_usd) for m in cell_metrics]
            )
            sav_pct: float | None = None
            if not is_native and pairs_complete:
                paired_costs: list[tuple[object, object]] = []
                for m in paired_metrics:
                    nat = native_by_key.get((host_key, m.task_id, m.repeat_idx))
                    paired_costs.append(
                        (
                            None
                            if nat is None
                            else nat["summary"].net_total_cost_usd,
                            m.net_cost_usd,
                        )
                    )
                sav_pct = _paired_cost_savings_pct(paired_costs)

            turns_mean = _mean_or_none([m.interaction_turns for m in cell_metrics])
            wall_mean = _mean_available([m.wall_time_sec for m in cell_metrics])
            executed_tools_mean = _mean_or_none(
                [m.executed_tool_count for m in cell_metrics]
            )
            attempt_tools_mean = _mean_or_none(
                [m.tool_attempt_count for m in cell_metrics]
            )
            tools_mean = (
                executed_tools_mean
                if tool_call_display_mode == "executed"
                else attempt_tools_mean
            )
            loops_executed_mean = _mean_or_none([m.loop_count for m in cell_metrics])
            loops_initiated_mean = _mean_or_none(
                [m.loop_count_initiated for m in cell_metrics]
            )
            unnec_mean = _mean_or_none(
                [m.unnecessary_events_count for m in cell_metrics]
            )

            infra_errors = sum(1 for m in cell_metrics if not m.completed or m.infra_error)
            valid_comp = [
                m for m in paired_metrics
                if m.completed and not m.infra_error and m.binary_completed is not None
            ]
            comp_pct = (
                sum(1 for m in valid_comp if m.binary_completed is True)
                / len(valid_comp)
                * 100.0
                if valid_comp
                else None
            )
            if not pairs_complete:
                comp_pct = None
            sim_by_task: dict[str, list[float]] = {}
            for m in cell_metrics:
                if m.output_similarity_pct is not None:
                    sim_by_task.setdefault(str(m.task_id), []).append(
                        float(m.output_similarity_pct)
                    )
            sim_pct = _task_equal_weighted_mean(sim_by_task)
            rescan_modes = sorted({m.rescan_mode for m in cell_metrics})

            cells = _format_row_cells(
                is_native=is_native,
                status="ok",
                uncached=u_disp,
                cache_read=c_disp,
                output=o_disp,
                total_tokens=t_disp,
                overhead_tokens=ov_disp,
                cost_usd=cost_mean,
                savings_pct=sav_pct,
                turns=turns_mean,
                wall_time_sec=wall_mean,
                tool_calls=tools_mean,
                loop_count=loops_executed_mean,
                unnecessary_events=unnec_mean,
                completion_rate_pct=comp_pct,
                similarity_pct=sim_pct,
            )
            rows.append(
                {
                    "section": "host_arm",
                    "section_display": "主实验四宿主消融（20 行）",
                    "framework_key": host_key,
                    "framework_display": effective_host_disp,
                    "method_display": arm_disp,
                    "arm": arm_key,
                    "status": "ok",
                    "sample_count": len(cell_metrics),
                    "frozen_models": frozen_models,
                    "has_local_mock": has_local_mock,
                    "infra_error_count": infra_errors,
                    "display_cells": cells,
                    "uncached_input_display": u_disp,
                    "cache_read_tokens": c_disp,
                    "output_tokens": o_disp,
                    "net_total_tokens": t_disp,
                    "tool_overhead_tokens": ov_disp,
                    "net_cost_usd": cost_mean,
                    "cost_savings_pct": sav_pct,
                    "cost_delta_pct": (
                        None
                        if sav_pct is None
                        else _normalize_zero(-sav_pct)
                    ),
                    "interaction_turns": turns_mean,
                    "wall_time_sec": wall_mean,
                    "executed_tool_count": executed_tools_mean,
                    "tool_attempt_count": attempt_tools_mean,
                    "loop_count": loops_executed_mean,
                    "loop_count_executed": loops_executed_mean,
                    "loop_count_initiated": loops_initiated_mean,
                    "unnecessary_events_count": unnec_mean,
                    "task_completion_rate_pct": comp_pct,
                    "output_similarity_pct": sim_pct,
                    "rescan_mode": ",".join(rescan_modes),
                }
            )

    assert len(rows) == 24
    ext_rows = rows[:4]
    host_rows = rows[4:]

    def _summarize_section(
        sec_key: str, sec_title: str, row_range: str, sec_rows: list[dict[str, Any]]
    ) -> dict[str, Any]:
        sec_models = sorted(
            {
                m
                for r in sec_rows
                for m in (r.get("frozen_models") or [])
                if isinstance(m, str) and m.strip()
            }
        )
        sec_rescan_modes = {
            part.strip()
            for r in sec_rows
            if r.get("status") == "ok"
            for part in str(r.get("rescan_mode") or "structure_only").split(",")
            if part.strip()
        }
        return {
            "key": sec_key,
            "title": sec_title,
            "row_range": row_range,
            "row_count": len(sec_rows),
            "scheduled_rows": sum(1 for r in sec_rows if r.get("status") == "ok"),
            "total_samples": sum(int(r.get("sample_count") or 0) for r in sec_rows),
            "frozen_models": sec_models,
            "has_local_mock": any(bool(r.get("has_local_mock")) for r in sec_rows),
            "local_mock_hosts": sorted(
                {
                    str(r["framework_display"])
                    for r in sec_rows
                    if r.get("has_local_mock")
                }
            ),
            "rescan_modes_display": _describe_rescan_mode_zh(sec_rescan_modes),
        }

    sections = [
        _summarize_section(
            "external_baseline", "外部开源框架基线（4 行）", "1-4", ext_rows
        ),
        _summarize_section(
            "host_arm", "主实验四宿主消融（20 行）", "5-24", host_rows
        ),
    ]
    all_models = sorted(
        {m for sec in sections for m in sec["frozen_models"]}
    )
    all_local_hosts = sorted(
        {h for sec in sections for h in sec["local_mock_hosts"]}
    )
    all_rescan_modes = {
        part.strip()
        for r in rows
        if r.get("status") == "ok"
        for part in str(r.get("rescan_mode") or "structure_only").split(",")
        if part.strip()
    }
    # Compute paired host means on the exact same Dev_CodeMod task subset covered
    # by code-modification external baselines (S2-1 / P0-30). An explicit locked
    # list always takes precedence and is never inferred from actual results.
    codemod_baseline_keys = {"more_with_less", "graphectory", "coact"}
    if explicit_codemod_ids is not None:
        codemod_task_ids = list(explicit_codemod_ids)
    else:
        codemod_task_ids = sorted(
            {
                str(r.get("task_id") or "").strip()
                for r in ext_records
                if _normalize_ext_id(r.get("baseline_name") or r.get("baseline_id"))
                in codemod_baseline_keys
                and str(r.get("task_id") or "").strip()
            }
        )
    paired_host_codemod_subset: dict[str, Any] | None = None
    if codemod_task_ids:
        cm_set = set(codemod_task_ids)
        cm_rows: list[dict[str, Any]] = []
        for host_disp, host_key in FORMAL_HOST_ROWS:
            for arm_disp, arm_key in FORMAL_ARM_ROWS:
                sub_metrics = [
                    m
                    for m in metrics_by_cell.get((host_key, arm_key), [])
                    if m.task_id in cm_set
                ]
                if not sub_metrics:
                    continue
                is_nat = arm_key == "vanilla"
                sub_pairs_complete = True
                if not is_nat:
                    sub_pairs_complete = _validate_paired_key_sets(
                        strict=False,
                        context=f"host={host_key} arm={arm_key} subset=Dev_CodeMod",
                        method_name=arm_key,
                        method_keys={
                            (m.task_id, int(m.repeat_idx)) for m in sub_metrics
                        },
                        native_name="原生基线(vanilla)",
                        native_keys={
                            (t, r)
                            for (t, r) in native_keys_by_host.get(host_key, set())
                            if t in cm_set
                        },
                        warnings=None,
                    )
                paired_sub_metrics = (
                    sub_metrics
                    if is_nat
                    else [
                        m
                        for m in sub_metrics
                        if native_by_key.get((host_key, m.task_id, m.repeat_idx)) is not None
                    ]
                )
                sub_u = _mean_or_none([m.uncached_input_display for m in sub_metrics])
                sub_c = _mean_or_none([m.cache_read_tokens for m in sub_metrics])
                sub_o = _mean_or_none([m.output_tokens for m in sub_metrics])
                sub_tot = (
                    round(sub_u) + round(sub_c) + round(sub_o)
                    if (sub_u is not None and sub_c is not None and sub_o is not None)
                    else None
                )
                sub_cost = _mean_or_none(
                    [_valid_cost_usd(m.net_cost_usd) for m in sub_metrics]
                )
                sub_sav: float | None = None
                if not is_nat and sub_pairs_complete:
                    sub_paired_costs: list[tuple[object, object]] = []
                    for m in paired_sub_metrics:
                        nat = native_by_key.get((host_key, m.task_id, m.repeat_idx))
                        sub_paired_costs.append(
                            (
                                None
                                if nat is None
                                else nat["summary"].net_total_cost_usd,
                                m.net_cost_usd,
                            )
                        )
                    sub_sav = _paired_cost_savings_pct(sub_paired_costs)
                sub_valid = [
                    m
                    for m in paired_sub_metrics
                    if m.completed and not m.infra_error and m.binary_completed is not None
                ]
                sub_comp = (
                    sum(1 for m in sub_valid if m.binary_completed is True)
                    / len(sub_valid)
                    * 100.0
                    if sub_valid
                    else None
                )
                if not sub_pairs_complete:
                    sub_tot = None
                    sub_cost = None
                    sub_comp = None
                cm_rows.append(
                    {
                        "framework_key": host_key,
                        "framework_display": host_disp,
                        "arm": arm_key,
                        "method_display": arm_disp,
                        "sample_count": len(sub_metrics),
                        "net_total_tokens": sub_tot,
                        "net_cost_usd": sub_cost,
                        "cost_savings_pct": sub_sav,
                        "cost_delta_pct": (
                            None
                            if sub_sav is None
                            else _normalize_zero(-sub_sav)
                        ),
                        "task_completion_rate_pct": sub_comp,
                    }
                )
        paired_host_codemod_subset = {
            "subset_name": "Dev_CodeMod",
            "task_ids": codemod_task_ids,
            "task_count": len(codemod_task_ids),
            "rows": cm_rows,
        }

    diagnostics = compute_internal_diagnostics(
        loaded_runs,
        metrics_by_index=entry_metrics,
        pricing_profile="ds_peak" if pricing is None else "custom",
        pricing=effective_pricing,
        external_records=ext_records,
        strict=strict,
    )

    return {
        "schema_version": FORMAL_24X14_SCHEMA_VERSION,
        "batch_id": batch_id,
        "headers": list(TABLE_HEADERS),
        "tool_call_display_mode": tool_call_display_mode,
        "pairing_warnings": pairing_warnings,
        "sections": sections,
        "disclosure": {
            "external_samples": sections[0]["total_samples"],
            "host_samples": sections[1]["total_samples"],
            "frozen_models": all_models,
            "local_mock_hosts": all_local_hosts,
            "rescan_modes_display": _describe_rescan_mode_zh(all_rescan_modes),
        },
        "paired_host_codemod_subset": paired_host_codemod_subset,
        "diagnostics": diagnostics,
        "rows": rows,
    }


def aggregate_dev_strategy_comparison(
    root: Path,
    batch_id: str,
    *,
    pricing: PricingTable | None = None,
    rescan_mode: Literal["structure-only", "full"] = "structure-only",
    strict: bool = False,
    precomputed_run_reports: Sequence[Mapping[str, Any]] | None = None,
    external_baseline_dir: Path | None = None,
    precomputed_external_records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aggregate the dev strategy comparison view with explicit strategy identity.

    Unlike the formal 24x14 table, distinct ``full`` variants (for example
    ``W1-OPT`` and ``W1-UESC``) remain separate rows paired against the same
    native ``vanilla`` runs.
    """
    effective_pricing = (
        pricing if pricing is not None else default_ds_peak_pricing_table()
    )
    pricing_profile = "ds_peak" if pricing is None else "custom"
    loaded_runs, judge_specs = _load_batch_runs(
        root,
        batch_id,
        pricing=effective_pricing,
        rescan_mode=rescan_mode,
        strict=strict,
        precomputed_run_reports=precomputed_run_reports,
    )

    seen_cell_keys: set[tuple[str, str, str, int, str, str, str]] = set()
    for entry in loaded_runs:
        ident = _entry_identity_fields(entry)
        cell_key = (
            str(batch_id),
            ident["host"],
            ident["model_id"],
            ident["task_id"],
            int(ident["repeat_idx"]),
            ident["arm"],
            ident["variant"],
            ident["policy_version"],
        )
        if cell_key in seen_cell_keys:
            raise ValueError(
                f"duplicate_dev_strategy_cell batch={cell_key[0]!r} "
                f"host={cell_key[1]!r} model={cell_key[2]!r} "
                f"task={cell_key[3]!r} repeat={cell_key[4]} "
                f"arm={cell_key[5]!r} variant={cell_key[6]!r} "
                f"policy_version={cell_key[7]!r}"
            )
        seen_cell_keys.add(cell_key)

    native_by_key: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    native_keys_by_host_model: dict[tuple[str, str], set[tuple[str, int]]] = {}
    for idx, entry in enumerate(loaded_runs):
        ident = _entry_identity_fields(entry)
        if ident["arm"] != "vanilla":
            continue
        pair_key = (
            ident["host"],
            ident["model_id"],
            ident["task_id"],
            int(ident["repeat_idx"]),
        )
        if pair_key in native_by_key:
            raise ValueError(
                f"duplicate_native_pair_key host={pair_key[0]!r} "
                f"model={pair_key[1]!r} task={pair_key[2]!r} "
                f"repeat={pair_key[3]}"
            )
        native_by_key[pair_key] = {"entry": entry, "index": idx}
        native_keys_by_host_model.setdefault(
            (ident["host"], ident["model_id"]), set()
        ).add((ident["task_id"], int(ident["repeat_idx"])))

    entry_metrics: dict[int, Run12Metrics] = {}
    for idx, entry in enumerate(loaded_runs):
        ident = _entry_identity_fields(entry)
        host = ident["host"]
        arm = ident["arm"]
        tid = ident["task_id"]
        rep = int(ident["repeat_idx"])
        meta = entry["meta"]
        paired_native_info = native_by_key.get(
            (host, ident["model_id"], tid, rep)
        )
        paired_native_entry = (
            paired_native_info["entry"]
            if paired_native_info is not None
            else None
        )
        baseline_cost = (
            paired_native_entry["summary"].net_total_cost_usd
            if paired_native_entry is not None
            else None
        )
        m12 = compute_run_12_metrics(
            entry["run_dir"],
            summary=entry["summary"],
            shadow_rescan=entry["report"]["shadow_rescan"],
            wall_time_sec=meta.get("wall_time_sec"),
            baseline_artifacts=(),
            peer_artifacts=(),
            is_native_baseline=(arm == "vanilla"),
            baseline_cost_usd=baseline_cost,
            judge_spec=entry.get("effective_judge_spec") or judge_specs.get(tid),
            arm=arm,
            run_id=str(meta.get("run_id") or entry["run_dir"].name),
            timed_out=bool(meta.get("timed_out", False)),
            infra_error=_meta_infra_error(meta),
        )
        entry_metrics[idx] = m12
        entry["metrics"] = m12

    similarity_summary = summarize_similarity_by_task_and_host(loaded_runs)
    diagnostics = compute_internal_diagnostics(
        loaded_runs,
        metrics_by_index=entry_metrics,
        similarity_summary=similarity_summary,
        pricing_profile=pricing_profile,
        pricing=effective_pricing,
        external_baseline_dir=external_baseline_dir,
        precomputed_external_records=precomputed_external_records,
        strict=strict,
    )
    sim_by_key = similarity_summary.get("by_host_strategy") or {}
    diag_by_key = diagnostics.get("by_strategy") or {}

    pairing_warnings: list[str] = []
    groups: dict[tuple[str, str, str, str, str], list[tuple[int, dict[str, Any]]]] = {}
    for idx, entry in enumerate(loaded_runs):
        ident = _entry_identity_fields(entry)
        group_key = (
            ident["host"],
            ident["model_id"],
            ident["arm"],
            ident["variant"],
            ident["policy_version"],
        )
        groups.setdefault(group_key, []).append((idx, entry))

    rows: list[dict[str, Any]] = []
    for group_key in sorted(groups):
        host, model_id, arm, variant, policy_version = group_key
        group_members = groups[group_key]
        cell_metrics = [entry_metrics[idx] for idx, _e in group_members]
        cell_entries = [e for _idx, e in group_members]
        is_native = arm == "vanilla"
        frozen_models = sorted(
            {
                m
                for e in cell_entries
                for m in (e.get("model_id", ""), e.get("aux_model_id", ""))
                if isinstance(m, str) and m.strip()
            }
        )
        has_local_mock = any(_is_local_mock_model(m) for m in frozen_models)
        base_host_disp = _HOST_DISPLAY_BY_KEY.get(host, host or "N/A")
        effective_host_disp = (
            f"{base_host_disp} [本地模拟]" if has_local_mock else base_host_disp
        )

        if is_native:
            pairs_complete = True
            paired_metrics = cell_metrics
        else:
            pairs_complete = _validate_paired_key_sets(
                strict=strict,
                context=f"host={host} model={model_id} arm={arm} variant={variant}",
                method_name=variant or arm,
                method_keys={
                    (m.task_id, int(m.repeat_idx)) for m in cell_metrics
                },
                native_name="原生基线(vanilla)",
                native_keys=native_keys_by_host_model.get(
                    (host, model_id), set()
                ),
                warnings=pairing_warnings,
            )
            paired_metrics = []
            for m in cell_metrics:
                ident_task = m.task_id
                rep = int(m.repeat_idx)
                if (
                    native_by_key.get((host, model_id, ident_task, rep))
                    is not None
                ):
                    paired_metrics.append(m)

        u_mean = _mean_or_none([m.uncached_input_display for m in cell_metrics])
        c_mean = _mean_or_none([m.cache_read_tokens for m in cell_metrics])
        o_mean = _mean_or_none([m.output_tokens for m in cell_metrics])
        ov_mean = _mean_or_none([m.tool_overhead_tokens for m in cell_metrics])
        u_disp = round(u_mean) if u_mean is not None else None
        c_disp = round(c_mean) if c_mean is not None else None
        o_disp = round(o_mean) if o_mean is not None else None
        t_disp = (
            (u_disp + c_disp + o_disp)
            if (u_disp is not None and c_disp is not None and o_disp is not None)
            else None
        )
        ov_disp = round(ov_mean) if ov_mean is not None else None

        cost_mean = _mean_or_none(
            [_valid_cost_usd(m.net_cost_usd) for m in cell_metrics]
        )
        sav_pct: float | None = None
        if not is_native and pairs_complete:
            paired_costs: list[tuple[object, object]] = []
            for m in paired_metrics:
                nat_info = native_by_key.get(
                    (host, model_id, m.task_id, int(m.repeat_idx))
                )
                nat_cost = (
                    nat_info["entry"]["summary"].net_total_cost_usd
                    if nat_info is not None
                    else None
                )
                paired_costs.append((nat_cost, m.net_cost_usd))
            sav_pct = _paired_cost_savings_pct(paired_costs)

        turns_mean = _mean_or_none([m.interaction_turns for m in cell_metrics])
        wall_mean = _mean_available([m.wall_time_sec for m in cell_metrics])
        executed_tools_mean = _mean_or_none(
            [m.executed_tool_count for m in cell_metrics]
        )
        attempt_tools_mean = _mean_or_none(
            [m.tool_attempt_count for m in cell_metrics]
        )
        loops_executed_mean = _mean_or_none(
            [m.loop_count for m in cell_metrics]
        )
        loops_initiated_mean = _mean_or_none(
            [m.loop_count_initiated for m in cell_metrics]
        )
        unnec_mean = _mean_or_none(
            [m.unnecessary_events_count for m in cell_metrics]
        )
        infra_errors = sum(
            1 for m in cell_metrics if not m.completed or m.infra_error
        )
        valid_comp = [
            m
            for m in paired_metrics
            if m.completed and not m.infra_error and m.binary_completed is not None
        ]
        comp_pct = (
            sum(1 for m in valid_comp if m.binary_completed is True)
            / len(valid_comp)
            * 100.0
            if valid_comp
            else None
        )
        if not pairs_complete:
            comp_pct = None

        sim_key = _similarity_key(
            host, model_id, arm, variant, policy_version
        )
        sim_entry = sim_by_key.get(sim_key)
        if not isinstance(sim_entry, Mapping):
            sim_entry = {}
        task_sim_pct = sim_entry.get("task_level_similarity_pct")
        independent_task_count = int(
            sim_entry.get("independent_task_count", 0) or 0
        )
        raw_pair_count = int(sim_entry.get("raw_pair_count", 0) or 0)
        granularity_counts = dict(sim_entry.get("granularity_counts") or {})

        cells = _format_row_cells(
            is_native=is_native,
            status="ok",
            uncached=u_disp,
            cache_read=c_disp,
            output=o_disp,
            total_tokens=t_disp,
            overhead_tokens=ov_disp,
            cost_usd=cost_mean,
            savings_pct=sav_pct,
            turns=turns_mean,
            wall_time_sec=wall_mean,
            tool_calls=executed_tools_mean,
            loop_count=loops_executed_mean,
            unnecessary_events=unnec_mean,
            completion_rate_pct=comp_pct,
            similarity_pct=task_sim_pct,
        )
        rescan_modes = sorted({m.rescan_mode for m in cell_metrics})
        strategy_key_str = (
            f"{host}|{_strategy_id_string(model_id, arm, variant, policy_version)}"
        )
        strategy_diag = diag_by_key.get(strategy_key_str)
        if not isinstance(strategy_diag, Mapping):
            strategy_diag = {}
        rows.append(
            {
                "section": "dev_strategy_comparison",
                "view": "dev_strategy_comparison",
                "batch_id": batch_id,
                "framework_key": host,
                "framework_display": effective_host_disp,
                "host": host,
                "method_display": variant or arm,
                "arm": arm,
                "variant": variant,
                "policy_version": policy_version,
                "model_id": model_id,
                "strategy_id": _strategy_id_string(
                    model_id, arm, variant, policy_version
                ),
                "strategy_key": strategy_key_str,
                "pairing_key": [
                    batch_id,
                    host,
                    model_id,
                    arm,
                    variant,
                    policy_version,
                ],
                "status": "ok",
                "sample_count": len(cell_metrics),
                "frozen_models": frozen_models,
                "has_local_mock": has_local_mock,
                "infra_error_count": infra_errors,
                "display_cells": cells,
                "uncached_input_display": u_disp,
                "cache_read_tokens": c_disp,
                "output_tokens": o_disp,
                "net_total_tokens": t_disp,
                "tool_overhead_tokens": ov_disp,
                "net_cost_usd": cost_mean,
                "cost_savings_pct": sav_pct,
                "cost_delta_pct": (
                    None if sav_pct is None else _normalize_zero(-sav_pct)
                ),
                "interaction_turns": turns_mean,
                "wall_time_sec": wall_mean,
                "executed_tool_count": executed_tools_mean,
                "tool_attempt_count": attempt_tools_mean,
                "loop_count": loops_executed_mean,
                "loop_count_executed": loops_executed_mean,
                "loop_count_initiated": loops_initiated_mean,
                "unnecessary_events_count": unnec_mean,
                "task_completion_rate_pct": comp_pct,
                "output_similarity_pct": task_sim_pct,
                "task_level_similarity_pct": task_sim_pct,
                "independent_task_count": independent_task_count,
                "raw_pair_count": raw_pair_count,
                "granularity_counts": granularity_counts,
                "rescan_mode": ",".join(rescan_modes),
                "diagnostics": strategy_diag,
            }
        )

    return {
        "view": "dev_strategy_comparison",
        "schema_version": "rq4-dev-strategy-comparison-v1",
        "batch_id": batch_id,
        "pricing_profile": pricing_profile,
        "headers": list(TABLE_HEADERS),
        "pairing_warnings": pairing_warnings,
        "rows": rows,
        "diagnostics": diagnostics,
    }


def _validate_formal_24x14_payload(table_payload: Mapping[str, Any]) -> None:
    if table_payload.get("schema_version") != FORMAL_24X14_SCHEMA_VERSION:
        raise ValueError(
            "invalid_formal_24x14_table_schema: invalid schema_version"
        )
    if table_payload.get("view") == "dev_strategy_comparison":
        raise ValueError(
            "invalid_formal_24x14_table_schema: "
            "dev_strategy_comparison view cannot be rendered as formal 24x14"
        )
    headers = list(table_payload.get("headers") or TABLE_HEADERS)
    if len(headers) != 14:
        raise ValueError(
            f"invalid_formal_24x14_table_schema: expected 14 headers, "
            f"got {len(headers)}"
        )
    rows = table_payload.get("rows")
    if (
        rows is None
        or isinstance(rows, (str, bytes))
        or not isinstance(rows, Sequence)
    ):
        raise ValueError("invalid_formal_24x14_table_schema: rows missing")
    if len(rows) != 24:
        raise ValueError(
            f"invalid_formal_24x14_table_schema: expected 24 rows, "
            f"got {len(rows)}"
        )
    expected_rows: list[tuple[str, str, str]] = [
        ("external_baseline", fw_key, bl_key)
        for _fw_disp, _bl_disp, fw_key, bl_key in EXTERNAL_BASELINE_ROWS
    ]
    expected_rows.extend(
        ("host_arm", host_key, arm_key)
        for _host_disp, host_key in FORMAL_HOST_ROWS
        for _arm_disp, arm_key in FORMAL_ARM_ROWS
    )
    for idx, (row, expected) in enumerate(zip(rows, expected_rows)):
        if not isinstance(row, Mapping):
            raise ValueError(
                f"invalid_formal_24x14_table_schema: row {idx} is not a mapping"
            )
        if (
            row.get("view") == "dev_strategy_comparison"
            or row.get("section") == "dev_strategy_comparison"
        ):
            raise ValueError(
                f"invalid_formal_24x14_table_schema: row {idx} is a dev view row"
            )
        exp_section, exp_fw, exp_arm = expected
        got_section = str(row.get("section") or "")
        got_fw = str(row.get("framework_key") or "")
        got_arm = str(row.get("arm") or "")
        if (got_section, got_fw, got_arm) != (
            exp_section,
            exp_fw,
            exp_arm,
        ):
            raise ValueError(
                f"invalid_formal_24x14_table_schema: row {idx} expected "
                f"section={exp_section!r} framework_key={exp_fw!r} "
                f"arm={exp_arm!r}, got section={got_section!r} "
                f"framework_key={got_fw!r} arm={got_arm!r}"
            )
        for container in _iter_nested_mappings(row):
            for variant_key in _VARIANT_ALIAS_KEYS:
                row_variant = str(container.get(variant_key) or "").strip()
                if row_variant and _is_dev_strategy_variant(row_variant, got_arm):
                    raise ValueError(
                        f"invalid_formal_24x14_table_schema: row {idx} "
                        f"carries dev variant {row_variant!r}"
                    )
        cells = row.get("display_cells")
        if (
            cells is None
            or isinstance(cells, (str, bytes))
            or not isinstance(cells, Sequence)
            or len(cells) != 12
        ):
            raise ValueError(
                f"invalid_formal_24x14_table_schema: row {idx} must have "
                f"12 display_cells"
            )


def render_unified_24x14_markdown(table_payload: Mapping[str, Any]) -> str:
    """Render the 24x14 unified table as Markdown and verify zero banned terms."""
    _validate_formal_24x14_payload(table_payload)
    headers = list(table_payload.get("headers") or TABLE_HEADERS)
    rows = table_payload.get("rows") or []
    lines = [
        "### 统一 24×14 结果汇总表",
        "",
        "- **上区（第 1–4 行）**：外部开源框架基线（`[外部基线]`，各自与其同框架原生基线配对比较）",
        "- **下区（第 5–24 行）**：主实验四宿主消融（`[主实验]`，Claude Code / Codex / OpenCode / DSH × 5 组）",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    ext_notes: list[str] = []
    for row in rows:
        fw = _section_row_prefix(row) + str(row["framework_display"])
        method = str(row["method_display"])
        cells = [str(c) for c in row["display_cells"]]
        lines.append("| " + " | ".join([fw, method, *cells]) + " |")
        if row.get("section") == "external_baseline" and row.get("status") == "ok":
            nat_comp = row.get("native_completion_rate_pct")
            nat_str = "N/A" if nat_comp is None else f"{nat_comp:.2f}%"
            ext_notes.append(
                f"{row['framework_display']} / {method}: n={row.get('sample_count', 0)}, "
                f"同框架原生组完成率={nat_str}"
            )

    ext_rows = [r for r in rows if r.get("section") == "external_baseline"]
    host_rows = [r for r in rows if r.get("section") != "external_baseline"]
    ext_n = sum(int(r.get("sample_count") or 0) for r in ext_rows)
    host_n = sum(int(r.get("sample_count") or 0) for r in host_rows)
    ext_models = sorted(
        {
            str(m)
            for r in ext_rows
            for m in (r.get("frozen_models") or [])
            if isinstance(m, str) and m.strip()
        }
    )
    host_models = sorted(
        {
            str(m)
            for r in host_rows
            for m in (r.get("frozen_models") or [])
            if isinstance(m, str) and m.strip()
        }
    )
    active_modes = {
        part.strip()
        for r in rows
        if r.get("status") == "ok"
        for part in str(r.get("rescan_mode") or "structure_only").split(",")
        if part.strip()
    }
    rescan_zh = _describe_rescan_mode_zh(active_modes)
    local_hosts = sorted(
        {str(r["framework_display"]) for r in rows if r.get("has_local_mock")}
    )

    lines.append("")
    lines.append(
        "注：所有 Token 与费用均包含工具辅助/压缩器模型开销（`列1 + 列2 + 列3 == 列4 外值`）；"
        f"非必要执行事件数当前重扫范围为：{rescan_zh}。"
    )
    lines.append(
        f"分域样本与冻结模型披露：外部开源框架基线域 n={ext_n}"
        f"（冻结模型：{', '.join(ext_models) if ext_models else '未调度'}）；"
        f"主实验四宿主消融域 n={host_n}"
        f"（冻结模型：{', '.join(host_models) if host_models else '未调度'}）。"
    )
    unequal_note = _format_unequal_host_counts_note(host_rows)
    if unequal_note:
        lines.append(unequal_note)
    pairing_warnings = table_payload.get("pairing_warnings") or []
    if pairing_warnings:
        lines.append("配对缺失告警：" + "；".join(str(w) for w in pairing_warnings) + "。")
    if local_hosts:
        lines.append(
            f"本地模拟标识说明：标注“[本地模拟]”的行（{', '.join(local_hosts)}）"
            "使用本地或模拟模型输出，仅用于链路与复算闭环验证。"
        )
    if ext_notes:
        lines.append("外部基线适用域与原生对照：" + "；".join(ext_notes) + "。")
    codemod = table_payload.get("paired_host_codemod_subset")
    if isinstance(codemod, Mapping) and codemod.get("rows"):
        cm_tasks = codemod.get("task_ids") or []
        cm_parts: list[str] = []
        for crow in codemod["rows"]:
            c_cost = (
                "N/A"
                if crow.get("net_cost_usd") is None
                else f"${float(crow['net_cost_usd']):.4f}"
            )
            c_sav = (
                ""
                if crow.get("cost_savings_pct") is None
                else f" ({_format_signed_pct(-float(crow['cost_savings_pct']))})"
            )
            c_comp = (
                "N/A"
                if crow.get("task_completion_rate_pct") is None
                else f"{float(crow['task_completion_rate_pct']):.2f}%"
            )
            cm_parts.append(
                f"{crow['framework_display']} / {crow['method_display']} "
                f"(n={crow['sample_count']}, 费用={c_cost}{c_sav}, 完成率={c_comp})"
            )
        lines.append(
            f"同 `Dev_CodeMod` 代码子集（{len(cm_tasks)} 题：{', '.join(cm_tasks)}）"
            f"四宿主配对均值：" + "；".join(cm_parts) + "。"
        )
    text = "\n".join(lines) + "\n"
    _assert_no_banned_terms(text)
    return text


def write_unified_24x14_csv(
    table_payload: Mapping[str, Any], out_path: Path
) -> None:
    """Write the 24x14 unified table as UTF-8 BOM CSV and verify zero banned terms."""
    _validate_formal_24x14_payload(table_payload)
    headers = list(table_payload.get("headers") or TABLE_HEADERS)
    rows = table_payload.get("rows") or []
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for row in rows:
            line = [
                _section_row_prefix(row) + str(row["framework_display"]),
                str(row["method_display"]),
                *[str(c) for c in row["display_cells"]],
            ]
            _assert_no_banned_terms(" ".join(line))
            writer.writerow(line)
    _assert_no_banned_terms(" ".join(headers))
