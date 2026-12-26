"""Single-run & batch offline recompute drill using M-17 & RQ4 accounting (WS2-11).

Strictly reads immutable run telemetry/verdicts, checks read-only SQLite
receipts, re-evaluates usage/pending attempts and homogeneous pre-compression
shadow rescan, and writes reports strictly into ``offline-recompute/``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from src.engine.agent_adapters.claude_online import CLAUDE_NATIVE_CAPABILITIES
from src.engine.agent_adapters.codex import CODEX_NATIVE_CAPABILITIES
from src.engine.agent_adapters.dsh import DSH_NATIVE_CAPABILITIES
from src.engine.agent_adapters.harness_identity import (
    EXPERIMENT_LOCKED_BINARY_SHA256,
    canonical_harness_name,
)
from src.engine.agent_adapters.opencode import OPENCODE_NATIVE_CAPABILITIES
from src.engine.detection.redundancy.online_runtime import protocol_digest
from src.engine.modeling.metrics.provider_usage import open_pending_attempts
from src.engine.modeling.metrics.rq4_accounting import (
    ModelPrice,
    NormalizedUsage,
    PairKey,
    PricingTable,
    RawUsageRecord,
    TrajectoryLedger,
    TrajectorySummary,
    UsageRole,
    compare_paired_runs,
    make_attempt_id,
)
from src.harness.experiment_storage import (
    ensure_experiment_tree,
    offline_recompute_paths,
    resolve_experiment_root,
    run_artifact_paths,
)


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


def _load_shadow_rescan():
    return _load_sibling("shadow_rescan.py", "rq4_shadow_rescan_sibling")


# In-process cache validated on every access by (resolved path, size, mtime_ns,
# sha256, strict, trace_id, task_id, sha256(canonical metadata)). Only a real
# rescan of the exact current bytes for the exact same trace/task/metadata is
# ever stored; metadata is hashed into the key, never echoed into results.
_EXTERNAL_RESCAN_CACHE: dict[
    tuple[str, int, int, str, bool, str, str, str], dict[str, Any]
] = {}

_RESCAN_CURRENT_ROUND_KEY = "_rescan_current_round"


def _metadata_digest(metadata: Mapping[str, Any] | None) -> str:
    canonical = json.dumps(
        dict(metadata or {}),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _external_events_fingerprint(
    ev_path: Path,
    strict: bool,
    *,
    trace_id: str,
    task_id: str,
    metadata: Mapping[str, Any] | None,
) -> tuple[str, int, int, str, bool, str, str, str]:
    st = ev_path.stat()
    digest = hashlib.sha256()
    with ev_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return (
        str(ev_path.resolve()),
        int(st.st_size),
        int(st.st_mtime_ns),
        digest.hexdigest(),
        bool(strict),
        str(trace_id),
        str(task_id),
        _metadata_digest(metadata),
    )


def rescan_external_events_once(
    ev_path: Path,
    *,
    trace_id: str,
    task_id: str,
    metadata: Mapping[str, Any] | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Run ``shadow_rescan_external_events`` at most once per validated scan scope."""
    path = Path(ev_path)
    key = _external_events_fingerprint(
        path,
        strict,
        trace_id=trace_id,
        task_id=task_id,
        metadata=metadata,
    )
    cached = _EXTERNAL_RESCAN_CACHE.get(key)
    if cached is not None:
        result = dict(cached)
        result["subtype_counts"] = dict(cached.get("subtype_counts") or {})
        return result
    sr = _load_shadow_rescan()
    res = sr.shadow_rescan_external_events(
        path,
        trace_id=trace_id,
        task_id=task_id,
        metadata=metadata,
        strict=strict,
    )
    subtype_counts = {
        str(k): int(v)
        for k, v in (res.get("subtype_counts") or {}).items()
    }
    payload = dict(res)
    payload["subtype_counts"] = subtype_counts
    _EXTERNAL_RESCAN_CACHE[key] = payload
    return dict(payload, subtype_counts=dict(subtype_counts))


def _usage_snapshot(usage: NormalizedUsage) -> dict[str, Any]:
    return {
        "non_cached_input_tokens": int(usage.non_cached_input_tokens),
        "output_tokens": int(usage.output_tokens),
        "cache_read_tokens": int(usage.cache_read_tokens),
        "cache_write_tokens": int(usage.cache_write_tokens),
        "usage_known": bool(usage.usage_known),
        "has_cache_write": bool(usage.has_cache_write),
        "read_known": bool(usage.read_known),
        "write_known": bool(usage.write_known),
        "cache_observed_input": int(usage.cache_observed_input),
        "cache_observed_read": int(usage.cache_observed_read),
        "cache_observed_count": int(usage.cache_observed_count),
        "attempt_count": int(usage.attempt_count),
    }


def _usage_from_snapshot(snap: Mapping[str, Any]) -> NormalizedUsage:
    return NormalizedUsage(
        non_cached_input_tokens=int(snap.get("non_cached_input_tokens", 0) or 0),
        output_tokens=int(snap.get("output_tokens", 0) or 0),
        cache_read_tokens=int(snap.get("cache_read_tokens", 0) or 0),
        cache_write_tokens=int(snap.get("cache_write_tokens", 0) or 0),
        usage_known=bool(snap.get("usage_known", False)),
        has_cache_write=bool(snap.get("has_cache_write", False)),
        read_known=bool(snap.get("read_known", False)),
        write_known=bool(snap.get("write_known", False)),
        cache_observed_input=int(snap.get("cache_observed_input", 0) or 0),
        cache_observed_read=int(snap.get("cache_observed_read", 0) or 0),
        cache_observed_count=int(snap.get("cache_observed_count", 0) or 0),
        attempt_count=int(snap.get("attempt_count", 0) or 0),
    )


def summary_from_precomputed_report(report: Mapping[str, Any]) -> TrajectorySummary:
    """Rebuild the accounting summary from the same-round recompute report."""
    main_snap = report.get("main_usage")
    overhead_snap = report.get("total_overhead_usage")
    if not isinstance(main_snap, Mapping) or not isinstance(overhead_snap, Mapping):
        raise ValueError("missing_usage_snapshot_in_precomputed_report")
    passed = report.get("passed")
    return TrajectorySummary(
        task_id=str(report.get("task_id") or ""),
        harness=str(report.get("harness") or report.get("host") or ""),
        model_id=str(report.get("model_id") or report.get("model_revision") or ""),
        repeat_idx=int(report.get("repeat_idx") or 0),
        completed=bool(report.get("completed", True)),
        passed=passed if passed is None else bool(passed),
        main_usage=_usage_from_snapshot(main_snap),
        total_overhead_usage=_usage_from_snapshot(overhead_snap),
        net_total_cost_usd=report.get("net_total_cost_usd"),
        main_cost_usd=report.get("main_cost_usd"),
        main_attempt_count=int(report.get("main_attempt_count", 0) or 0),
        has_primary_attempt=bool(report.get("has_primary_attempt", False)),
    )


def _load_manifest_schema():
    mod_name = "rq4_manifest_schema_sibling"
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


def _serialize_attempt_id(raw_attempt_id: object) -> str:
    if isinstance(raw_attempt_id, (list, tuple)):
        return json.dumps(list(raw_attempt_id), ensure_ascii=False, separators=(",", ":"))
    return str(raw_attempt_id or "")


def _allowed_protocol_digests(meta: Mapping[str, Any]) -> set[str]:
    allowed: set[str] = set()
    expected_proto = meta.get("protocol_digest")
    if isinstance(expected_proto, str) and expected_proto:
        allowed.add(expected_proto)
    caps_by_host: dict[str, frozenset[str]] = {
        "claude": CLAUDE_NATIVE_CAPABILITIES,
        "codex": CODEX_NATIVE_CAPABILITIES,
        "opencode": OPENCODE_NATIVE_CAPABILITIES,
        "dsh": DSH_NATIVE_CAPABILITIES - {"in_flight_cancel"},
    }
    raw_inputs = meta.get("protocol_digest_inputs")
    inputs = {
        key: raw_inputs[key]
        for key in ("governance_prompt_version", "governance_template_digest")
        if isinstance(raw_inputs, Mapping) and isinstance(raw_inputs.get(key), str)
    }
    scope_map = meta.get("config_digest_by_scope")
    if isinstance(scope_map, Mapping):
        for raw_scope in scope_map:
            parts = str(raw_scope).split("/")
            if len(parts) != 5 or not parts[4].isdigit():
                continue
            canonical = canonical_harness_name(parts[0])
            caps = caps_by_host.get(canonical or "")
            if caps is None:
                continue
            scope = (parts[0], parts[1], parts[2], parts[3], int(parts[4]))
            allowed.add(protocol_digest(scope, capabilities=caps, **inputs))
    return allowed


def _verify_denied_and_audit_integrity(
    *,
    meta: Mapping[str, Any],
    denied_rows: Sequence[Mapping[str, Any]],
    audit_rows: Sequence[Mapping[str, Any]],
) -> None:
    for idx, row in enumerate(denied_rows):
        call_id = row.get("call_id")
        tool_name = row.get("tool_name")
        model_decision_id = row.get("model_decision_id")
        if (
            not isinstance(call_id, str)
            or not call_id.strip()
            or not isinstance(tool_name, str)
            or not tool_name.strip()
            or "raw_arguments" not in row
            or row.get("raw_arguments") is None
            or not isinstance(model_decision_id, str)
            or not model_decision_id.strip()
        ):
            raise ValueError(
                f"incomplete_denied_attempt_evidence: index={idx}"
            )
    allowed_protos = _allowed_protocol_digests(meta)
    expected_policy = meta.get("policy_digest")
    for idx, row in enumerate(audit_rows):
        row_proto = row.get("protocol_digest")
        if isinstance(row_proto, str) and row_proto not in allowed_protos:
            raise ValueError(
                f"audit_digest_mismatch: protocol_digest at row {idx}"
            )
        row_policy = row.get("policy_digest")
        if isinstance(row_policy, str) and row_policy != expected_policy:
            raise ValueError(
                f"audit_digest_mismatch: policy_digest at row {idx}"
            )


def _build_ledger_from_run(
    run_dir: Path, *, strict: bool = False
) -> tuple[TrajectoryLedger, dict[str, Any]]:
    sr = _load_shadow_rescan()
    ms = _load_manifest_schema()
    telemetry_dir = run_dir / "telemetry"
    meta_path = telemetry_dir / "run_metadata.json"
    verdict_path = run_dir / "J" / "verdict.json"
    if strict and not meta_path.is_file():
        raise FileNotFoundError(f"missing_run_metadata: {meta_path}")
    if strict and not verdict_path.is_file():
        raise FileNotFoundError(f"missing_verdict: {verdict_path}")
    meta = (
        json.loads(meta_path.read_text(encoding="utf-8"))
        if meta_path.is_file()
        else {}
    )
    verdict = (
        json.loads(verdict_path.read_text(encoding="utf-8"))
        if verdict_path.is_file()
        else {}
    )
    if strict:
        ms.validate_json_artifact(meta, "run_metadata")
        ms.validate_json_artifact(verdict, "verdict")

    raw_host = meta.get("host")
    if raw_host is None and not strict:
        raw_host = meta.get("harness")
    canonical_host = canonical_harness_name(raw_host)
    if strict and canonical_host is None:
        raise ValueError(f"unsupported_or_missing_host: {raw_host!r}")
    host_str = canonical_host or str(raw_host or "")

    model_revision = str(
        meta.get("model_revision") or meta.get("model_id") or ""
    )
    raw_passed = (
        verdict["binary_completed"]
        if "binary_completed" in verdict
        else verdict.get("passed")
    )
    if strict and raw_passed is not None and not isinstance(raw_passed, bool):
        raise ValueError(f"invalid_verdict_passed: {raw_passed!r}")
    timed_out = bool(
        meta.get("timed_out", False)
        or verdict.get("failure_category") == "timeout_or_budget"
    )
    passed = False if timed_out else raw_passed
    ledger = TrajectoryLedger(
        task_id=str(meta.get("task_id") or ""),
        harness=host_str,
        model_id=model_revision,
        repeat_idx=int(meta.get("repeat_idx") or 0),
        completed=bool(verdict.get("completed", True)),
        passed=passed,
    )

    rows, req_issues = sr.read_jsonl_records(
        telemetry_dir / "physical_requests.jsonl", strict=strict
    )
    denied_rows, denied_issues = sr.read_jsonl_records(
        telemetry_dir / "denied_attempts.jsonl", strict=strict
    )
    audit_rows, audit_issues = sr.read_jsonl_records(
        telemetry_dir / "audit.jsonl", strict=strict
    )
    parse_issues = [*req_issues, *denied_issues, *audit_issues]
    if strict:
        _verify_denied_and_audit_integrity(
            meta=meta,
            denied_rows=denied_rows,
            audit_rows=audit_rows,
        )

    for row in rows:
        attempt_id = _serialize_attempt_id(row.get("attempt_id"))
        role = UsageRole(str(row.get("role") or "main_agent"))
        revision = int(
            row.get("revision") if row.get("revision") is not None else 1
        )
        usage_block = (
            row["usage"]
            if isinstance(row.get("usage"), Mapping)
            else row
        )
        record = RawUsageRecord(
            role=role,
            model_id=str(
                row.get("model_revision")
                or row.get("model_id")
                or ledger.model_id
            ),
            attempt_id=attempt_id,
            status=str(row.get("status") or "unknown"),
            input_tokens=usage_block.get("input_tokens"),
            output_tokens=usage_block.get("output_tokens"),
            cache_read_tokens=usage_block.get("cache_read_tokens"),
            cache_write_tokens=usage_block.get("cache_write_tokens"),
            input_includes_cache=bool(
                usage_block.get(
                    "input_includes_cache",
                    row.get("input_includes_cache", False),
                )
            ),
            price_version=str(
                row.get("price_version") or meta.get("price_version") or "v1"
            ),
            read_applicable=bool(
                usage_block.get(
                    "read_applicable", row.get("read_applicable", True)
                )
            ),
            write_applicable=bool(
                usage_block.get(
                    "write_applicable", row.get("write_applicable", True)
                )
            ),
        )
        outcome = ledger.record_usage(record, revision=revision)
        if outcome in ("inserted", "updated"):
            existing_details = ledger.attempt_details.get(attempt_id)
            merged = (
                dict(existing_details)
                if isinstance(existing_details, Mapping)
                else {}
            )
            new_details: dict[str, Any] = {
                "lifecycle": str(row.get("lifecycle") or "terminal"),
                "status": record.status,
                "revision": revision,
            }
            for key in (
                "ttl_bucket",
                "prefix_hash",
                "provider_request_id",
                "retry_of",
                "model_revision",
                "route",
                "started_at",
                "ended_at",
            ):
                val = row.get(key)
                if val is not None:
                    new_details[key] = val
            merged.update(new_details)
            ledger.attempt_details[attempt_id] = merged
    return ledger, {
        "meta": meta,
        "verdict": verdict,
        "parse_issues": parse_issues,
        "raw_verdict_passed": raw_passed,
        "timed_out": timed_out,
    }


def recompute_run(
    run_dir: Path,
    *,
    root: Path | None = None,
    batch_id: str | None = None,
    pricing: PricingTable | None = None,
    rescan_mode: str = "structure-only",
    strict: bool = False,
) -> tuple[TrajectorySummary, dict[str, Any]]:
    """Recompute usage, pending status, and shadow rescan for one run directory."""
    if rescan_mode not in {"structure-only", "full"}:
        raise ValueError(f"unsupported_rescan_mode: {rescan_mode!r}")
    if rescan_mode == "full":
        raise ValueError(
            "unsupported_rescan_mode: rescan_mode='full' requires an explicit semantic verifier"
        )
    sr = _load_shadow_rescan()
    ledger, info = _build_ledger_from_run(run_dir, strict=strict)
    summary = ledger.summarize(pricing)
    open_pending = open_pending_attempts(ledger)
    rescan = sr.shadow_rescan_run(run_dir, strict=strict)
    if strict:
        if open_pending:
            raise RuntimeError(f"open_pending_attempts: {list(open_pending)}")
        if summary.completed and not summary.has_primary_attempt:
            raise RuntimeError("missing_primary_model_request")
        if summary.unknown_usage_attempts > 0:
            raise RuntimeError(
                f"unknown_usage_attempts: {summary.unknown_usage_attempts}"
            )
        if summary.usage_issues_count > 0:
            raise RuntimeError(f"usage_issues: {ledger.usage_issues}")
        if info["parse_issues"] or rescan["parse_issues"]:
            raise RuntimeError(
                f"parse_issues: {info['parse_issues'] + rescan['parse_issues']}"
            )
    run_id = str(info["meta"].get("run_id") or run_dir.name)
    report: dict[str, Any] = {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "task_id": summary.task_id,
        "host": summary.harness,
        "harness": summary.harness,
        "model_revision": summary.model_id,
        "model_id": summary.model_id,
        "repeat_idx": summary.repeat_idx,
        "arm": str(info["meta"].get("arm") or ""),
        "events_source": rescan.get("events_source"),
        "usage_source": rescan.get("usage_source"),
        "homogeneous_inputs": bool(rescan.get("homogeneous_inputs")),
        "completed": summary.completed,
        "passed": summary.passed,
        "raw_verdict_passed": info["raw_verdict_passed"],
        "timed_out": info["timed_out"],
        "has_primary_attempt": summary.has_primary_attempt,
        "main_attempt_count": summary.main_attempt_count,
        "main_tokens": summary.main_usage.total_tokens,
        "overhead_tokens": summary.total_overhead_usage.total_tokens,
        "unknown_usage_attempts": summary.unknown_usage_attempts,
        "open_pending_attempts": list(open_pending),
        "main_cost_usd": summary.main_cost_usd,
        "net_total_cost_usd": summary.net_total_cost_usd,
        "shadow_rescan": rescan,
        "main_usage": _usage_snapshot(summary.main_usage),
        "total_overhead_usage": _usage_snapshot(summary.total_overhead_usage),
        "parse_issues": info["parse_issues"],
    }

    if root is not None and batch_id is not None:
        opaths = offline_recompute_paths(root, batch_id, run_id)
        opaths.recompute_dir.mkdir(parents=True, exist_ok=True)
        opaths.shadow_rescan_path.write_text(
            json.dumps(rescan, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        opaths.recompute_report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    return summary, report


def _parallel_worker_module():
    """Load this module under a spawn-safe, importable canonical name."""
    canonical = Path(__file__).resolve()
    for extra in (str(canonical.parent), str(canonical.parents[2])):
        if extra not in sys.path:
            sys.path.insert(0, extra)
    existing = sys.modules.get("offline_recompute_drill")
    if existing is not None:
        try:
            if Path(getattr(existing, "__file__", "")).resolve() == canonical:
                return existing
        except OSError:
            pass
    spec = importlib.util.spec_from_file_location(
        "offline_recompute_drill", canonical
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["offline_recompute_drill"] = mod
    spec.loader.exec_module(mod)
    return mod


def _worker_recompute_run(
    payload: Mapping[str, Any],
) -> tuple[TrajectorySummary, dict[str, Any]]:
    raw_root = payload.get("root")
    return recompute_run(
        Path(payload["run_dir"]),
        root=Path(raw_root) if raw_root is not None else None,
        batch_id=payload.get("batch_id"),
        pricing=payload.get("pricing"),
        rescan_mode=str(payload.get("rescan_mode") or "structure-only"),
        strict=bool(payload.get("strict", False)),
    )


def _worker_import_external_baseline_run(
    payload: Mapping[str, Any],
) -> tuple[TrajectorySummary, dict[str, Any]]:
    rescan_info: dict[str, Any] = {}
    summary = import_external_baseline_run(
        Path(payload["json_path"]),
        pricing=payload["pricing"],
        strict=bool(payload.get("strict", False)),
        rescan_out=rescan_info,
    )
    return summary, rescan_info


def _parallel_map_ordered(
    func_name: str,
    payloads: Sequence[Mapping[str, Any]],
    *,
    workers: int,
) -> list[Any]:
    """Run top-level worker functions in parallel, preserving input order."""
    if not payloads:
        return []
    worker_mod = _parallel_worker_module()
    func = getattr(worker_mod, func_name)
    ctx = mp.get_context("spawn")
    results: list[Any] = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        futures = [pool.submit(func, dict(payload)) for payload in payloads]
        try:
            for future in futures:
                results.append(future.result())
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return results


def _build_external_baseline_entries(
    ext_path: Path,
    ext_doc: Mapping[str, Any],
    ext_summary: TrajectorySummary,
    rescan_info: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    ext_timed_out = bool(ext_doc.get("timed_out", False))
    ext_raw_passed = ext_doc.get("binary_completed")
    run_entry = {
        "run_id": str(ext_doc.get("run_id") or ext_path.stem),
        "baseline_id": str(ext_doc.get("baseline_id") or ""),
        "arm": str(ext_doc.get("arm") or ""),
        "task_id": ext_summary.task_id,
        "model_id": ext_summary.model_id,
        "aux_model_id": ext_doc.get("aux_model_id"),
        "completed": ext_summary.completed,
        "timed_out": ext_timed_out,
        "raw_verdict_passed": ext_raw_passed,
        "passed": ext_summary.passed,
        "main_attempt_count": ext_summary.main_attempt_count,
        "overhead_attempt_count": ext_summary.total_overhead_usage.attempt_count,
        "main_tokens": ext_summary.main_usage.total_tokens,
        "overhead_tokens": ext_summary.total_overhead_usage.total_tokens,
        "net_total_cost_usd": ext_summary.net_total_cost_usd,
        "rescan_total_hits": rescan_info.get("rescan_total_hits"),
        "rescan_subtype_counts": dict(
            rescan_info.get("rescan_subtype_counts") or {}
        ),
    }
    normalized_record = {
        k: v
        for k, v in ext_doc.items()
        if k
        not in {
            "rescan_total_hits",
            "rescan_subtype_counts",
            _RESCAN_CURRENT_ROUND_KEY,
        }
    }
    normalized_record["_recomputed_passed"] = ext_summary.passed
    normalized_record["_recomputed_completed"] = ext_summary.completed
    if ext_summary.net_total_cost_usd is not None:
        normalized_record["_recomputed_cost_usd"] = (
            ext_summary.net_total_cost_usd
        )
    if (
        rescan_info.get(_RESCAN_CURRENT_ROUND_KEY) is True
        and rescan_info.get("rescan_total_hits") is not None
    ):
        normalized_record["rescan_total_hits"] = rescan_info[
            "rescan_total_hits"
        ]
        normalized_record["rescan_subtype_counts"] = dict(
            rescan_info.get("rescan_subtype_counts") or {}
        )
        normalized_record[_RESCAN_CURRENT_ROUND_KEY] = True
    return run_entry, normalized_record


def recompute_batch(
    root: Path,
    batch_id: str,
    *,
    baseline_arm: str = "vanilla",
    treatment_arm: str = "full",
    allocations: Sequence[PairKey] | None = None,
    pricing: PricingTable | None = None,
    rescan_mode: str = "structure-only",
    strict: bool = False,
    workers: int = 1,
) -> dict[str, Any]:
    """Recompute all runs in ``runs/<batch_id>`` and emit paired savings report."""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"invalid_workers: {workers!r}")
    if strict and pricing is None:
        raise ValueError("missing_pricing_in_strict_mode")
    if rescan_mode not in {"structure-only", "full"}:
        raise ValueError(f"unsupported_rescan_mode: {rescan_mode!r}")
    if rescan_mode == "full":
        raise ValueError(
            "unsupported_rescan_mode: rescan_mode='full' requires an explicit semantic verifier"
        )

    batch_runs_dir = root / "runs" / batch_id
    if not batch_runs_dir.is_dir():
        raise FileNotFoundError(f"missing_batch_dir: {batch_runs_dir}")

    run_dirs = sorted(
        path
        for task_dir in batch_runs_dir.iterdir()
        if task_dir.is_dir() and task_dir.name != "external_baselines" and not task_dir.name.startswith("_")
        for path in task_dir.iterdir()
        if path.is_dir() and (path / "telemetry").is_dir()
    )
    if strict and run_dirs and not allocations:
        raise ValueError("missing_allocations_in_strict_mode")

    baseline_summaries: list[TrajectorySummary] = []
    empty_plugin_summaries: list[TrajectorySummary] = []
    treatment_summaries: list[TrajectorySummary] = []
    run_reports: list[dict[str, Any]] = []
    sources_by_task: dict[str, set[tuple[str | None, str | None]]] = {}
    open_pending_runs = 0
    if workers == 1:
        run_results = [
            recompute_run(
                rdir,
                root=root,
                batch_id=batch_id,
                pricing=pricing,
                rescan_mode=rescan_mode,
                strict=strict,
            )
            for rdir in run_dirs
        ]
    else:
        run_results = _parallel_map_ordered(
            "_worker_recompute_run",
            [
                {
                    "run_dir": str(rdir),
                    "root": str(root),
                    "batch_id": batch_id,
                    "pricing": pricing,
                    "rescan_mode": rescan_mode,
                    "strict": strict,
                }
                for rdir in run_dirs
            ],
            workers=workers,
        )
    for summary, report in run_results:
        run_reports.append(report)
        if report["open_pending_attempts"]:
            open_pending_runs += 1
        sources_by_task.setdefault(report["task_id"], set()).add(
            (report.get("events_source"), report.get("usage_source"))
        )
        arm = report["arm"]
        if arm == baseline_arm:
            baseline_summaries.append(summary)
        if arm == "empty_plugin":
            empty_plugin_summaries.append(summary)
        if arm == treatment_arm:
            treatment_summaries.append(summary)

    if strict and not run_reports and not (batch_runs_dir / "external_baselines").is_dir():
        raise RuntimeError(f"empty_batch: {batch_id}")

    cross_arm_homogeneous = all(
        report.get("homogeneous_inputs", False) for report in run_reports
    ) and all(len(srcs) <= 1 for srcs in sources_by_task.values())
    if strict and not cross_arm_homogeneous:
        raise ValueError("inhomogeneous_batch_inputs")

    paired = compare_paired_runs(
        baseline_summaries, treatment_summaries, allocations=allocations
    )
    mount_overhead: dict[str, Any] | None = None
    if baseline_summaries and empty_plugin_summaries:
        mount_paired = compare_paired_runs(
            baseline_summaries, empty_plugin_summaries, allocations=allocations
        )
        mount_overhead = {
            "baseline_arm": baseline_arm,
            "mount_arm": "empty_plugin",
            "valid_pair_count": mount_paired.valid_pair_count,
            "gross_token_delta": (
                None
                if mount_paired.gross_token_savings is None
                else -mount_paired.gross_token_savings
            ),
            "net_token_delta": (
                None
                if mount_paired.net_token_savings is None
                else -mount_paired.net_token_savings
            ),
        }

    external_baseline_runs: list[dict[str, Any]] = []
    external_baseline_records: list[dict[str, Any]] = []
    ext_dir = batch_runs_dir / "external_baselines"
    if ext_dir.is_dir():
        eff_pricing = pricing if pricing is not None else PricingTable([])
        ext_items: list[tuple[Path, Mapping[str, Any]]] = []
        for ext_path in sorted(ext_dir.glob("*.json")):
            ext_doc = json.loads(ext_path.read_text(encoding="utf-8"))
            if not isinstance(ext_doc, Mapping):
                continue
            ext_items.append((ext_path, ext_doc))
        if workers == 1:
            ext_results: list[tuple[TrajectorySummary, dict[str, Any]]] = []
            for ext_path, _ext_doc in ext_items:
                rescan_info: dict[str, Any] = {}
                ext_summary = import_external_baseline_run(
                    ext_path,
                    pricing=eff_pricing,
                    strict=strict,
                    rescan_out=rescan_info,
                )
                ext_results.append((ext_summary, rescan_info))
        else:
            ext_results = _parallel_map_ordered(
                "_worker_import_external_baseline_run",
                [
                    {
                        "json_path": str(ext_path),
                        "pricing": eff_pricing,
                        "strict": strict,
                    }
                    for ext_path, _ext_doc in ext_items
                ],
                workers=workers,
            )
        for (ext_path, ext_doc), (ext_summary, rescan_info) in zip(
            ext_items, ext_results
        ):
            run_entry, normalized_record = _build_external_baseline_entries(
                ext_path, ext_doc, ext_summary, rescan_info
            )
            external_baseline_runs.append(run_entry)
            external_baseline_records.append(normalized_record)

    if strict and not run_reports and not external_baseline_runs:
        raise RuntimeError(f"empty_batch: {batch_id}")

    batch_report: dict[str, Any] = {
        "status": "ok",
        "batch_id": batch_id,
        "baseline_arm": baseline_arm,
        "treatment_arm": treatment_arm,
        "homogeneous_inputs": cross_arm_homogeneous,
        "run_count": len(run_reports),
        "open_pending_run_count": open_pending_runs,
        "outcome_counts": {k.value: v for k, v in paired.outcome_counts.items()},
        "valid_pair_count": paired.valid_pair_count,
        "allocated_pair_count": paired.allocated_pair_count,
        "missing_pair_count": paired.missing_pair_count,
        "incomplete_pair_count": paired.incomplete_pair_count,
        "quality_unscored_pair_count": paired.quality_unscored_pair_count,
        "gross_token_savings": paired.gross_token_savings,
        "net_token_savings": paired.net_token_savings,
        "gross_cost_usd_savings": paired.gross_cost_usd_savings,
        "net_cost_usd_savings": paired.net_cost_usd_savings,
        "mount_overhead": mount_overhead,
        "known_pair_counts": dict(paired.known_pair_counts),
        "known_subset_savings": dict(paired.known_subset_savings),
        "runs": run_reports,
        "external_baseline_runs": external_baseline_runs,
        "external_baseline_records": external_baseline_records,
    }
    summary_path = (
        root / "offline-recompute" / batch_id / "batch_recompute_report.json"
    )
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(batch_report, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return batch_report


def _run_strict_self_drill(root: Path, *, workers: int = 1) -> dict[str, Any]:
    """Run a deterministic local M-17 offline recompute drill."""
    ensure_experiment_tree(root)
    batch_id = "strict-drill"
    events = [
        {
            "event_id": "p0",
            "trace_id": "drill-t1",
            "order_key": [0],
            "kind": "message",
            "role": "user",
            "origin": "human",
            "content": "Read /repo/a.py",
            "pre_compression": True,
        },
        {
            "event_id": "c1",
            "trace_id": "drill-t1",
            "order_key": [1],
            "kind": "tool_call",
            "call_id": "c1",
            "tool_name_raw": "Read",
            "arguments": {"file_path": "/repo/a.py"},
            "arguments_raw": '{"file_path":"/repo/a.py"}',
            "argument_status": "valid",
            "pre_compression": True,
        },
        {
            "event_id": "r1",
            "trace_id": "drill-t1",
            "order_key": [2],
            "kind": "tool_result",
            "call_id": "c1",
            "content": "ok\n",
            "status": "success",
            "result_status": "complete",
        },
    ]
    for arm, run_id, inp, receipt_cap in (
        ("vanilla", "drill-vanilla", 200, "not_applicable"),
        ("empty_plugin", "drill-empty", 210, "active"),
        ("full", "drill-treat", 120, "active"),
    ):
        rpaths = run_artifact_paths(
            root, batch_id, "T000_drill", "codex", arm, 0, run_id
        )
        rpaths.telemetry_dir.mkdir(parents=True, exist_ok=True)
        rpaths.judge_dir.mkdir(parents=True, exist_ok=True)
        rpaths.events_jsonl_path.write_text(
            "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8"
        )
        req = {
            "attempt_id": [run_id, "main", "req-1", 1],
            "role": "main_agent",
            "model_revision": "model-a",
            "price_version": "v1",
            "status": "ok",
            "lifecycle": "terminal",
            "revision": 1,
            "usage": {
                "input_tokens": inp,
                "output_tokens": 20,
                "cache_read_tokens": 0,
                "cache_write_tokens": None,
                "input_includes_cache": True,
                "read_applicable": True,
                "write_applicable": False,
            },
        }
        rpaths.physical_requests_path.write_text(
            json.dumps(req) + "\n", encoding="utf-8"
        )
        rpaths.denied_attempts_jsonl_path.write_text("", encoding="utf-8")
        rpaths.audit_jsonl_path.write_text("", encoding="utf-8")
        rpaths.run_metadata_path.write_text(
            json.dumps(
                {
                    "schema_version": "rq4-stage0-v1",
                    "run_id": run_id,
                    "experiment_batch_id": batch_id,
                    "task_id": "T000_drill",
                    "task_bundle_version": "rq4-stage0-v1",
                    "host": "codex",
                    "build_id": "0.160.0",
                    "binary_sha256": EXPERIMENT_LOCKED_BINARY_SHA256["codex"],
                    "model_revision": "model-a",
                    "arm": arm,
                    "repeat_idx": 0,
                    "policy_revision": "rq4-v1.1-provisional",
                    "protocol_digest": "a" * 64,
                    "policy_digest": "b" * 64,
                    "receipt_capability": receipt_cap,
                    "price_version": "v1",
                    "config_digest_by_scope": {
                        f"codex/{run_id}/drill-t1/main/0": "c" * 64
                    },
                    "events_source": "host_native_telemetry",
                    "usage_source": "provider_usage",
                }
            ),
            encoding="utf-8",
        )
        rpaths.verdict_path.write_text(
            json.dumps(
                {
                    "billing_available": True,
                    "objective_status": "pass",
                    "rubric_passed": None,
                    "similarity_score": None,
                    "prohibition_violated": False,
                    "prohibition_violation_count": 0,
                    "binary_completed": True,
                    "judge_digest": "d" * 64,
                    "completed": True,
                    "failure_category": "none",
                }
            ),
            encoding="utf-8",
        )
        if receipt_cap == "active":
            from src.harness.receipt_store import Receipt, ReceiptStore, SessionKey

            store = ReceiptStore(rpaths.telemetry_dir)
            key = SessionKey(
                host="codex",
                run_id=run_id,
                session_id="drill-t1",
                actor="main",
                generation=0,
                arm=arm,
                revision="rq4-v1.1-provisional",
                version="0.160.0",
            )
            store.transact(
                key,
                epoch=0,
                event_id="ev-drill",
                digest="digest-drill",
                apply=lambda seq: Receipt(seq=seq, body={}, delivery_ids=()),
            )
    pricing = PricingTable(
        [
            ModelPrice(
                model_id="model-a",
                input_per_1m=2.0,
                output_per_1m=8.0,
                cache_read_per_1m=0.5,
                cache_write_per_1m=0.0,
                price_version="v1",
            )
        ]
    )
    report = recompute_batch(
        root,
        batch_id,
        baseline_arm="vanilla",
        treatment_arm="full",
        allocations=[("T000_drill", "codex", "model-a", 0)],
        pricing=pricing,
        strict=True,
        workers=workers,
    )
    if (
        report["gross_token_savings"] != 80
        or report["valid_pair_count"] != 1
        or report["gross_cost_usd_savings"] is None
        or report["net_cost_usd_savings"] is None
        or (report.get("mount_overhead") or {}).get("gross_token_delta") != 10
    ):
        raise RuntimeError(f"strict_drill_mismatch: {report}")
    return report


def load_pricing_table(pricing_path: Path) -> PricingTable:
    """Load a ``PricingTable`` from ``pricing_v1.json`` dict or list format."""
    data = json.loads(Path(pricing_path).read_text(encoding="utf-8"))
    prices: list[ModelPrice] = []
    if isinstance(data, Mapping) and isinstance(data.get("models"), Mapping):
        default_ver = str(data.get("price_version") or "v1")
        for model_id, entry in data["models"].items():
            if not isinstance(entry, Mapping):
                continue
            prices.append(
                ModelPrice(
                    model_id=str(model_id),
                    input_per_1m=float(entry["input_per_1m"]),
                    output_per_1m=float(entry["output_per_1m"]),
                    cache_read_per_1m=float(entry.get("cache_read_per_1m", 0.0)),
                    cache_write_per_1m=float(entry.get("cache_write_per_1m", 0.0)),
                    price_version=str(entry.get("price_version") or default_ver),
                )
            )
    elif isinstance(data, Mapping) and isinstance(data.get("prices"), Sequence):
        for entry in data["prices"]:
            if not isinstance(entry, Mapping):
                continue
            prices.append(
                ModelPrice(
                    model_id=str(entry["model_id"]),
                    input_per_1m=float(entry["input_per_1m"]),
                    output_per_1m=float(entry["output_per_1m"]),
                    cache_read_per_1m=float(entry.get("cache_read_per_1m", 0.0)),
                    cache_write_per_1m=float(entry.get("cache_write_per_1m", 0.0)),
                    price_version=str(entry.get("price_version") or "v1"),
                )
            )
    elif isinstance(data, list):
        for entry in data:
            if not isinstance(entry, Mapping):
                continue
            prices.append(
                ModelPrice(
                    model_id=str(entry["model_id"]),
                    input_per_1m=float(entry["input_per_1m"]),
                    output_per_1m=float(entry["output_per_1m"]),
                    cache_read_per_1m=float(entry.get("cache_read_per_1m", 0.0)),
                    cache_write_per_1m=float(entry.get("cache_write_per_1m", 0.0)),
                    price_version=str(entry.get("price_version") or "v1"),
                )
            )
    else:
        raise ValueError(f"unsupported_pricing_format: {pricing_path}")
    return PricingTable(prices)


def load_allocations(allocations_path: Path) -> list[PairKey]:
    """Load paired ``(task_id, harness, model_id, repeat_idx)`` allocations."""
    data = json.loads(Path(allocations_path).read_text(encoding="utf-8"))
    raw_items = (
        data.get("allocations")
        if isinstance(data, Mapping)
        else data
    )
    if not isinstance(raw_items, list):
        raise ValueError(f"unsupported_allocations_format: {allocations_path}")
    out: list[PairKey] = []
    for item in raw_items:
        if isinstance(item, Mapping):
            raw_host = item.get("host") if "host" in item else item.get("harness")
            if raw_host is None:
                raise KeyError("host")
            out.append(
                (
                    str(item["task_id"]),
                    str(raw_host),
                    str(item["model_id"]),
                    int(item.get("repeat_idx", 0)),
                )
            )
        elif isinstance(item, (list, tuple)) and len(item) == 4:
            out.append((str(item[0]), str(item[1]), str(item[2]), int(item[3])))
        else:
            raise ValueError(f"invalid_allocation_entry: {item!r}")
    return out


def _external_overhead_role(baseline_name: str) -> UsageRole:
    key = baseline_name.strip().casefold()
    if "coact" in key:
        return UsageRole.BASELINE_COACT
    if "graphectory" in key:
        return UsageRole.BASELINE_GRAPHECTORY
    if "more with less" in key or "mwl" in key:
        return UsageRole.BASELINE_MWL
    return UsageRole.BASELINE_SUPERVISOR


def import_external_baseline_run(
    json_path: Path,
    *,
    pricing: PricingTable,
    strict: bool = True,
    rescan_out: dict[str, Any] | None = None,
) -> TrajectorySummary:
    """Strictly validate and summarize one external baseline run JSON."""
    doc = json.loads(Path(json_path).read_text(encoding="utf-8"))
    if not isinstance(doc, Mapping):
        raise ValueError(f"invalid_external_baseline_json: {json_path}")
    arm = str(doc.get("arm") or "").strip()
    if strict and arm not in {"framework_native", "baseline_method"}:
        raise ValueError(f"invalid_external_arm: {arm!r}")
    run_id = str(doc.get("run_id") or "").strip()
    if strict and not run_id:
        raise ValueError("missing_external_run_id")
    baseline_name = str(doc.get("baseline_name") or doc.get("baseline_id") or "")
    framework_name = str(doc.get("framework_name") or doc.get("native_harness") or "")
    task_id = str(doc.get("task_id") or "")
    model_id = str(doc.get("model_revision") or doc.get("model_id") or "")
    price_ver = str(doc.get("price_version") or "v1")
    repeat_idx = int(doc.get("repeat_idx", doc.get("repeat", 0)) or 0)

    timed_out = bool(doc.get("timed_out", False))
    raw_passed = doc.get("binary_completed")
    effective_passed = False if timed_out else raw_passed
    ledger = TrajectoryLedger(
        task_id=task_id,
        harness=framework_name,
        model_id=model_id,
        repeat_idx=repeat_idx,
        completed=bool(doc.get("completed", True)),
        passed=effective_passed,
    )

    ov_role = _external_overhead_role(baseline_name)
    ov_model = str(
        doc.get("aux_model_id") or doc.get("compressor_model_id") or model_id
    )
    sr = _load_shadow_rescan()
    ev_raw = doc.get("events_jsonl")
    if isinstance(ev_raw, str) and ev_raw.strip():
        ev_path = Path(ev_raw)
        if not ev_path.is_file():
            ev_path = Path(json_path).parent / ev_path.name
        if ev_path.is_file():
            rescan = rescan_external_events_once(
                ev_path,
                trace_id=run_id or json_path.stem,
                task_id=task_id,
                metadata=doc,
                strict=strict,
            )
            if rescan_out is not None:
                rescan_out["rescan_total_hits"] = int(rescan["total_hits"])
                rescan_out["rescan_subtype_counts"] = dict(
                    rescan.get("subtype_counts") or {}
                )
                rescan_out[_RESCAN_CURRENT_ROUND_KEY] = True
        elif strict:
            raise FileNotFoundError(f"missing_external_events_jsonl: {ev_raw}")

    req_rows: list[dict[str, Any]] = []
    req_raw = doc.get("physical_requests_jsonl")
    if isinstance(req_raw, str) and req_raw.strip():
        req_path = Path(req_raw)
        if not req_path.is_file():
            req_path = Path(json_path).parent / req_path.name
        if req_path.is_file():
            req_rows, req_issues = sr.read_jsonl_records(req_path, strict=strict)
            if strict and req_issues:
                raise RuntimeError(f"external_requests_parse_issues: {req_issues}")
        elif strict:
            raise ValueError(f"missing_external_physical_requests: {req_raw}")

    if strict and not req_rows:
        raise ValueError(f"missing_external_physical_requests: {json_path}")

    if req_rows:
        host_roles = {"main_agent", "subagent", "title", "compaction"}
        for r_idx, rrow in enumerate(req_rows, start=1):
            raw_role = str(rrow.get("usage_role") or rrow.get("role") or "main_agent")
            if raw_role in host_roles:
                rec_role = UsageRole(raw_role)
                rec_actor = "main"
                rec_model = str(rrow.get("model_id") or rrow.get("model") or model_id)
            else:
                try:
                    rec_role = UsageRole(raw_role)
                except ValueError:
                    rec_role = ov_role
                rec_actor = "overhead"
                rec_model = str(rrow.get("model_id") or rrow.get("model") or ov_model)
            if rec_role == UsageRole.BASELINE_COACT:
                ov_price = pricing.get(rec_model, price_ver)
                if ov_price is None or (
                    ov_price.input_per_1m == 0.0 and ov_price.output_per_1m == 0.0
                ):
                    raise ValueError(f"coact_zero_price_forbidden: {rec_model}")

            usage_obj = rrow.get("usage") if isinstance(rrow.get("usage"), Mapping) else None
            if usage_obj is not None:
                in_tok = usage_obj.get("input_tokens")
                out_tok = usage_obj.get("output_tokens")
                cr_tok = usage_obj.get("cache_read_tokens", 0)
                cw_tok = usage_obj.get("cache_write_tokens", 0)
                inc_cache = bool(usage_obj.get("input_includes_cache", False))
                read_app = bool(usage_obj.get("read_applicable", True))
                write_app = bool(usage_obj.get("write_applicable", cw_tok is not None and int(cw_tok) > 0))
            else:
                nc = rrow.get("cache_miss_tokens", rrow.get("non_cached_input_tokens", rrow.get("uncached_input_tokens")))
                in_tok = int(nc) if nc is not None else None
                out_tok = rrow.get("completion_tokens", rrow.get("output_tokens"))
                cr_tok = rrow.get("cache_read_tokens", 0)
                cw_tok = rrow.get("cache_write_tokens", 0)
                inc_cache = False
                read_app = True
                write_app = bool(cw_tok is not None and int(cw_tok) > 0)

            req_id = str(rrow.get("request_id") or f"ext_{r_idx}")
            raw_att = rrow.get("attempt_id")
            if isinstance(raw_att, (list, tuple)) and len(raw_att) == 4:
                attempt_id = _serialize_attempt_id(raw_att)
            elif isinstance(raw_att, str) and raw_att.startswith("["):
                attempt_id = raw_att
            else:
                attempt_id = make_attempt_id(
                    run_id or json_path.stem,
                    rec_actor,
                    str(raw_att or req_id),
                    1,
                )

            raw_status = str(rrow.get("status") or ("ok" if rrow.get("billing_available", True) else "unknown")).strip().lower()
            raw_lifecycle = str(
                rrow.get("lifecycle")
                or ("pending" if raw_status == "pending" else "terminal")
            ).strip().lower()
            if raw_status in {"ok", "completed"}:
                rec_status = "ok"
            elif raw_status in {"error", "timeout", "unknown"}:
                rec_status = raw_status
            else:
                rec_status = "unknown"
            rev = int(rrow.get("revision") if rrow.get("revision") is not None else 1)

            outcome = ledger.record_usage(
                RawUsageRecord(
                    role=rec_role,
                    model_id=rec_model,
                    attempt_id=attempt_id,
                    status=rec_status,
                    input_tokens=int(in_tok) if in_tok is not None else None,
                    output_tokens=int(out_tok) if out_tok is not None else None,
                    cache_read_tokens=int(cr_tok) if cr_tok is not None else None,
                    cache_write_tokens=int(cw_tok) if cw_tok is not None else None,
                    input_includes_cache=inc_cache,
                    price_version=str(rrow.get("price_version") or price_ver),
                    read_applicable=read_app,
                    write_applicable=write_app,
                ),
                revision=rev,
            )
            if outcome in ("inserted", "updated"):
                ledger.attempt_details[attempt_id] = {
                    "lifecycle": raw_lifecycle,
                    "status": raw_status,
                    "revision": rev,
                }
        if strict:
            ext_open_pending = open_pending_attempts(ledger)
            if ext_open_pending:
                raise RuntimeError(f"open_pending_attempts: {list(ext_open_pending)}")
    else:
        m_bucket = doc.get("usage_main") or doc.get("main_bucket_M")
        if isinstance(m_bucket, Mapping):
            nc = m_bucket.get("non_cached_input_tokens", m_bucket.get("uncached_input_tokens"))
            cr = m_bucket.get("cache_read_tokens", 0)
            cw = m_bucket.get("cache_write_tokens", 0)
            out = m_bucket.get("output_tokens")
            ledger.record_usage(
                RawUsageRecord(
                    role=UsageRole.MAIN_AGENT,
                    model_id=model_id,
                    attempt_id=make_attempt_id(run_id, "main", "main", 1),
                    status="ok",
                    input_tokens=int(nc) if nc is not None else None,
                    output_tokens=int(out) if out is not None else None,
                    cache_read_tokens=int(cr) if cr is not None else None,
                    cache_write_tokens=int(cw) if cw is not None else None,
                    input_includes_cache=False,
                    price_version=price_ver,
                    read_applicable=True,
                    write_applicable=bool(cw is not None and int(cw) > 0),
                ),
                revision=1,
            )

        x_bucket = doc.get("usage_tool_overhead") or doc.get("aux_bucket_X")
        if isinstance(x_bucket, Mapping):
            x_nc = int(x_bucket.get("non_cached_input_tokens", x_bucket.get("uncached_input_tokens", 0)) or 0)
            x_cr = int(x_bucket.get("cache_read_tokens", 0) or 0)
            x_cw = int(x_bucket.get("cache_write_tokens", 0) or 0)
            x_out = int(x_bucket.get("output_tokens", 0) or 0)
            if x_nc + x_cr + x_cw + x_out > 0:
                if ov_role == UsageRole.BASELINE_COACT:
                    ov_price = pricing.get(ov_model, price_ver)
                    if ov_price is None or (
                        ov_price.input_per_1m == 0.0 and ov_price.output_per_1m == 0.0
                    ):
                        raise ValueError(f"coact_zero_price_forbidden: {ov_model}")
                ledger.record_usage(
                    RawUsageRecord(
                        role=ov_role,
                        model_id=ov_model,
                        attempt_id=make_attempt_id(run_id, "overhead", "overhead", 1),
                        status="ok",
                        input_tokens=x_nc,
                        output_tokens=x_out,
                        cache_read_tokens=x_cr,
                        cache_write_tokens=x_cw,
                        input_includes_cache=False,
                        price_version=price_ver,
                        read_applicable=True,
                        write_applicable=bool(x_cw > 0),
                    ),
                    revision=1,
                )

    summary = ledger.summarize(pricing)
    if strict and summary.net_total_cost_usd is None:
        raise ValueError(f"external_baseline_unpriced: {json_path}")
    return summary


def _load_dev_codemod_task_ids(subset_json_path: str | Path) -> list[str]:
    """Read only the locked ``dev_codemod_task_ids`` key from the subset JSON."""
    payload = json.loads(Path(subset_json_path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or "dev_codemod_task_ids" not in payload:
        raise ValueError("missing_dev_codemod_task_ids_in_codemod_subset_json")
    ids = payload["dev_codemod_task_ids"]
    if not isinstance(ids, list):
        raise ValueError("invalid_dev_codemod_task_ids: expected a JSON list")
    return list(ids)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RQ4 offline recompute drill")
    parser.add_argument("--root", type=str, default=None)
    parser.add_argument("--batch-id", type=str, default=None)
    parser.add_argument("--allocations", type=str, default=None)
    parser.add_argument("--pricing", type=str, default=None)
    parser.add_argument(
        "--rescan-mode",
        type=str,
        choices=["structure-only", "full"],
        default="structure-only",
    )
    parser.add_argument("--unified-table", action="store_true")
    parser.add_argument("--external-baseline-dir", type=str, default=None)
    parser.add_argument("--codemod-subset-json", type=str, default=None)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--allow-test-tmp", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(list(argv) if argv is not None else None)

    codemod_task_ids = (
        _load_dev_codemod_task_ids(args.codemod_subset_json)
        if args.codemod_subset_json
        else None
    )

    if args.unified_table and not args.batch_id:
        raise ValueError("missing_batch_id_for_unified_table")

    if args.strict and args.batch_id is None and args.root is None:
        import tempfile

        with tempfile.TemporaryDirectory(prefix="rq4_drill_") as tmp:
            root = resolve_experiment_root(Path(tmp) / "exp", allow_test_tmp=True)
            report = _run_strict_self_drill(root, workers=args.workers)
    else:
        root = resolve_experiment_root(
            args.root, allow_test_tmp=args.allow_test_tmp
        )
        if args.batch_id:
            allocations = (
                load_allocations(Path(args.allocations))
                if args.allocations
                else None
            )
            pricing = (
                load_pricing_table(Path(args.pricing))
                if args.pricing
                else None
            )
            report = recompute_batch(
                root,
                args.batch_id,
                allocations=allocations,
                pricing=pricing,
                rescan_mode=args.rescan_mode,
                strict=args.strict,
                workers=args.workers,
            )
            if args.unified_table:
                if pricing is None:
                    raise ValueError("missing_pricing_for_unified_table")
                agg = _load_sibling(
                    "unified_table_aggregator.py",
                    "rq4_unified_table_aggregator_sibling",
                )
                default_ext_dir = root / "runs" / args.batch_id / "external_baselines"
                ext_dir = (
                    Path(args.external_baseline_dir)
                    if args.external_baseline_dir
                    else default_ext_dir
                )
                precomputed_ext: Sequence[dict[str, Any]] | None = report.get(
                    "external_baseline_records"
                )
                if (
                    args.external_baseline_dir
                    and ext_dir.resolve() != default_ext_dir.resolve()
                ):
                    precomputed_ext = None
                table = agg.aggregate_unified_24x14_table(
                    root,
                    args.batch_id,
                    pricing=pricing,
                    external_baseline_dir=ext_dir if ext_dir.is_dir() else None,
                    rescan_mode=args.rescan_mode,
                    strict=args.strict,
                    precomputed_run_reports=report.get("runs"),
                    precomputed_external_records=precomputed_ext,
                    dev_codemod_task_ids=codemod_task_ids,
                )
                out_dir = root / "offline-recompute" / args.batch_id
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "unified_24x14.json").write_text(
                    json.dumps(table, ensure_ascii=False, indent=2, sort_keys=True),
                    encoding="utf-8",
                )
                (out_dir / "unified_24x14.md").write_text(
                    agg.render_unified_24x14_markdown(table),
                    encoding="utf-8",
                )
                agg.write_unified_24x14_csv(table, out_dir / "unified_24x14.csv")
        else:
            report = _run_strict_self_drill(root, workers=args.workers)

    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
