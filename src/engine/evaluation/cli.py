"""Command-line entry points for frozen RQ1 normalization, replay, and scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from src.engine import settings
from src.engine.detection.redundancy.e_scope import e_scope_class
from src.engine.detection.redundancy.intent import (
    CHECKLIST_FORMAT_FAILURES,
    INTENT_CHECKLIST_PROMPT_VERSION,
    INTENT_RECORDS_PROMPT_VERSION,
    IntentChecklist,
    record_from_payload,
    record_payload,
)
from src.engine.detection.redundancy.batching import load_intent_batch_config
from src.engine.detection.redundancy.judge import _llm_judge_enabled
from src.engine.detection.redundancy.structural_facts import (
    _EVIDENCE_PROTOCOL,
    DETECTOR_ORDER,
)
from src.engine.evaluation.dedupe import find_duplicates
from src.engine.evaluation.detector import (
    RQ1_POST_DETECTORS,
    RQ1_PRE_DETECTORS,
    ProviderUnavailableError,
    RequestCounter,
    RQ1Detector,
)
from src.engine.evaluation.event_facts import split_at_clear, with_event_facts, with_silent_replies
from src.engine.evaluation.github import BlockedTraceError, load_github_trace
from src.engine.evaluation.background import complete_background_results, complete_missing_results
from src.engine.evaluation.label_chunks import chunk_normalized
from src.engine.evaluation.post_detection import (
    POST_DETECTION_VERSION,
    locate_after_completion,
)
from src.engine.evaluation.prepare import prepare_current_profile
from src.engine.evaluation.replay import adapt_call, replay_trace
from src.engine.evaluation.response_cache import ResponseCache
from src.engine.evaluation.score import score_predictions
from src.engine.evaluation.subagents import load_subagent_traces
from src.engine.evaluation.units import (
    UNIT_SCHEMA_VERSION,
    build_unit_rows,
    filter_bfcl_text_call_models,
    merge_unit_predictions,
    rule_records,
    unit_by_node,
)
from src.engine.evaluation.trace import (
    PendingCall,
    ReplayEvent,
    TraceBundle,
    iter_apb_traces,
    load_profile,
)
from src.engine.mining.causal.analysis_provider import DeepSeekProvider

_SCHEMA_VERSION = 2
_CHECKPOINT_CALLS = 200
_CHECKPOINT_SECONDS = 600
_NORMALIZED_ARTIFACTS = (
    "trace_index.jsonl",
    "events.jsonl",
    "call_map.jsonl",
    "unit_map.jsonl",
    "coverage.json",
    "gaps.jsonl",
)
_REPLAY_ARTIFACTS = (
    "intent_checklists.jsonl",
    "pre_predictions.jsonl",
    "post_predictions.jsonl",
    "predictions.jsonl",
    "rule_records.jsonl",
    "run_stats.json",
    "coverage.json",
    "gaps.jsonl",
)
_CODE_FILES = (
    "src/engine/evaluation/trace.py",
    "src/engine/evaluation/github.py",
    "src/engine/evaluation/visibility.py",
    "src/engine/evaluation/replay.py",
    "src/engine/evaluation/response_cache.py",
    "src/engine/evaluation/detector.py",
    "src/engine/evaluation/units.py",
    "src/engine/evaluation/post_detection.py",
    "src/engine/evaluation/score.py",
    "src/engine/evaluation/cli.py",
    "src/engine/evaluation/prepare.py",
    "src/engine/mining/causal/analysis_provider.py",
    "src/engine/detection/redundancy/judge.py",
    "src/engine/detection/redundancy/e_scope.py",
    "src/engine/detection/redundancy/pipeline.py",
    "src/engine/detection/redundancy/intent.py",
    "src/engine/detection/redundancy/chain.py",
    "src/engine/detection/redundancy/structural_facts.py",
    "src/engine/detection/redundancy/batching.py",
    "src/engine/detection/redundancy/kinds.py",
    "src/engine/detection/redundancy/contracts.py",
    "src/engine/detection/redundancy/premise_rework.py",
    "src/engine/detection/redundancy/result_comparison.py",
    "src/engine/evaluation/evidence.py",
    "src/engine/evaluation/shell_forms.py",
    "src/engine/balance/shell_forms.py",
    "src/engine/evaluation/specstory.py",
    "src/engine/evaluation/background.py",
    "src/engine/balance/registry.py",
    "src/engine/balance/graph_replay.py",
    "src/engine/balance/replay.py",
    "src/engine/balance/live_repeat_command.py",
    "src/harness/hooks/pattern_hook.py",
    "src/engine/modeling/tool_action_identity.py",
    "src/engine/modeling/graph/builder.py",
    # U1: the shared observation layer and detection modules the code above now imports.
    "src/engine/modeling/observation/records.py",
    "src/engine/modeling/observation/request_format.py",
    "src/engine/modeling/observation/formats.py",
    "src/engine/modeling/observation/background.py",
    "src/engine/modeling/observation/visibility.py",
    "src/engine/modeling/observation/evidence.py",
    "src/engine/modeling/observation/actions.py",
    "src/engine/modeling/observation/call_state.py",
    "src/engine/modeling/observation/builder.py",
    "src/engine/detection/redundancy/provider_runtime.py",
    "src/engine/detection/redundancy/request_detection.py",
    "src/engine/detection/redundancy/completion_detection.py",
    "src/engine/settings.py",
    "src/engine/semantics/__init__.py",
    "src/engine/semantics/tools.py",
    "src/engine/semantics/shell.py",
    "src/engine/semantics/shell_words.py",
    "src/engine/semantics/shell_scope.py",
    "src/engine/semantics/shell_effects.py",
    "src/engine/semantics/results.py",
    "src/engine/semantics/message_origin.py",
)
# RQ1 compares file facts inside one user interaction only (plan v4 A9).
_FILE_SCOPE_FLAG = "REDUNDANCY_FILE_SCOPE_SESSION_WIDE"

# One version for the whole RQ1 judgment (rules, post detection, prompts).  rq1-algo-1 is the
# barrier-only baseline bar-full; rq1-algo-2 turns on the barrier and the three C2 rule switches
# by default (adopted on L10, 10-31); rq1-algo-3 turns on the eighteen RQ1_A3 switches by
# default (adopted on L11, 11-01); rq1-algo-4 turns on the ten M1/M2/P switches by default
# (adopted on L11-L13, 11-02); rq1-algo-5 turns on the five M1/P switches (refusal lift,
# intent source gate, G3, G5c, G8) by default (golden v3, 11-09); rq1-algo-6 is golden v5 (11-10):
# judge quotes without escaped newlines, Claude isMeta text as client text, change limits on
# deletes, the four rq1/v0-fix reader and rule fixes, and RQ1_P_A1_SPECSTORY_STATUS on by default.
RQ1_ALGORITHM_VERSION = "rq1-algo-6"

# Switches that change judgments or provider requests.  They are recorded with
# the run so a replay with a different setting is never treated as the same run.
_EXPERIMENT_SWITCHES = settings.RECORDED_SWITCHES


def _detection_settings() -> dict[str, Any]:
    return {
        "algorithm_version": RQ1_ALGORITHM_VERSION,
        "file_scope_session_wide": False,
        "pre_detectors": list(RQ1_PRE_DETECTORS),
        "post_detectors": list(RQ1_POST_DETECTORS),
        "detector_order": list(DETECTOR_ORDER),
        "evidence_protocol": _EVIDENCE_PROTOCOL,
        "experiment_switches": {
            name: settings.text(name) for name in _EXPERIMENT_SWITCHES
        },
    }


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, set):
        return sorted(_jsonable(item) for item in value)
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "__dict__"):
        return _jsonable(vars(value))
    return str(value)


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(
        _jsonable(value), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _file_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=False)
    if not resolved.is_file():
        return {
            "path": str(resolved),
            "exists": False,
            "size_bytes": None,
            "sha256": None,
        }
    content = resolved.read_bytes()
    return {
        "path": str(resolved),
        "exists": True,
        "size_bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def _snapshot(paths: Sequence[Path]) -> list[dict[str, Any]]:
    unique = {str(path.resolve(strict=False)).casefold(): path for path in paths}
    return sorted(
        (_file_record(path) for path in unique.values()), key=lambda row: row["path"]
    )


def _input_fingerprint(files: Sequence[Mapping[str, Any]]) -> str:
    return _canonical_hash(list(files))


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_json(path: Path, value: Any) -> None:
    _atomic_write_text(
        path,
        json.dumps(_jsonable(value), ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
    )


def _write_jsonl(path: Path, rows: Sequence[Any]) -> None:
    content = "".join(
        json.dumps(_jsonable(row), ensure_ascii=False, separators=(",", ":")) + "\n"
        for row in rows
    )
    _atomic_write_text(path, content)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"required JSONL file is missing: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path.name} line {line_number} is invalid JSON"
                ) from exc
            if not isinstance(row, dict):
                raise TypeError(f"{path.name} line {line_number} must be an object")
            rows.append(row)
    return rows


def _manifest(path: Path, *, kind: str | None = None) -> dict[str, Any]:
    manifest_path = path / "run_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"{path} is not a frozen RQ1 input or run directory")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read run manifest: {manifest_path}") from exc
    if not isinstance(manifest, dict):
        raise TypeError(f"run manifest must contain an object: {manifest_path}")
    if kind is not None and manifest.get("kind") != kind:
        raise ValueError(
            f"expected {kind!r} run manifest in {path}, got {manifest.get('kind')!r}"
        )
    return manifest


def _verify_artifacts(root: Path, manifest: Mapping[str, Any]) -> None:
    files = manifest.get("files")
    if not isinstance(files, Mapping):
        raise TypeError(f"run manifest in {root} has no artifact hashes")
    for name, expected in files.items():
        path = root / str(name)
        actual = _file_record(path)
        if not isinstance(expected, Mapping) or (
            actual.get("sha256") != expected.get("sha256")
            or actual.get("size_bytes") != expected.get("size_bytes")
        ):
            raise ValueError(f"frozen artifact changed: {path}")


def _artifact_records(root: Path, names: Sequence[str]) -> dict[str, dict[str, Any]]:
    return {
        name: {
            key: value
            for key, value in _file_record(root / name).items()
            if key != "path"
        }
        for name in names
    }


def _raw_path(profile_dir: Path, raw_ref: str) -> Path | None:
    if not raw_ref or " total_index=" in raw_ref:
        return None
    path = Path(raw_ref)
    return path if path.is_absolute() else profile_dir / path


def _apb_subset(channel: str) -> str | None:
    value = channel.strip().casefold().replace("-", "_")
    if value in {"hotpotqa", "apb_hotpotqa"}:
        return "hotpotqa"
    if value in {"gaia", "gaia_dev", "apb_gaia", "apb_gaia_dev"}:
        return "gaia_dev"
    if value in {"bfcl", "apb_bfcl"}:
        return "bfcl"
    if value in {"tau2", "apb_tau2"}:
        return "tau2"
    return None


def _initial_profile_paths(
    profile_dir: Path, profile: Sequence[TraceBundle]
) -> list[Path]:
    paths = [profile_dir / "traces.csv", profile_dir / "calls.jsonl"]
    for optional in (
        profile_dir / "input_manifest.json",
        profile_dir / "input" / "evaluation_zh_v2.md",
    ):
        if optional.is_file():
            paths.append(optional)
    selected_apb: set[str] = set()
    for trace in profile:
        if not trace.selected:
            continue
        if trace.source.strip().casefold() == "github":
            raw = _raw_path(profile_dir, trace.raw_ref)
            if raw is not None:
                paths.append(raw)
                paths.extend(_linked_sidecar_paths(profile_dir, raw))
        elif trace.source.strip().casefold() == "apb":
            subset = _apb_subset(trace.channel)
            if subset:
                selected_apb.add(subset)
    for subset in selected_apb:
        paths.append(profile_dir / "input" / "apb" / f"{subset}.jsonl")
    return paths


def _linked_sidecar_paths(profile_dir: Path, raw_path: Path) -> list[Path]:
    try:
        document = json.loads(raw_path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return []
    if not isinstance(document, Mapping):
        return []
    references: list[str] = []
    ui_ref = document.get("ui_raw_ref")
    if isinstance(ui_ref, str) and ui_ref and ui_ref not in {"inline", "missing"}:
        references.append(ui_ref)
    for call in document.get("calls") or ():
        if not isinstance(call, Mapping):
            continue
        for field in ("arguments_ref", "result_ref"):
            reference = call.get(field)
            if isinstance(reference, str) and reference not in {
                "",
                "inline",
                "missing",
            }:
                references.append(reference)
    return [
        Path(reference) if Path(reference).is_absolute() else profile_dir / reference
        for reference in references
    ]


def _trace_metadata(trace: TraceBundle) -> dict[str, Any]:
    return {
        "trace_id": trace.trace_id,
        "task_id": trace.task_id,
        "source": trace.source,
        "channel": trace.channel,
        "dialect": trace.dialect,
        "raw_ref": trace.raw_ref,
        "source_raw_ref": trace.source_raw_ref,
        "source_raw_sha256": trace.source_raw_sha256,
        "raw_sha256": trace.raw_sha256,
        "raw_status": trace.raw_status,
        "selected": trace.selected,
        "tau_status": trace.tau_status,
        "cwd": trace.cwd,
        "path_platform": trace.path_platform,
        "tool_schema": _jsonable(trace.tool_schema),
        "input_gaps": _jsonable(trace.input_gaps),
        **({"segment_of": trace.segment_of, "segment_index": trace.segment_index}
           if trace.segment_of is not None else {}),
        **({"parent_trace_id": trace.parent_trace_id,
            "parent_call_ids": list(trace.parent_call_ids), "agent_id": trace.agent_id,
            "subagent_source": trace.subagent_source, "parent_binding": trace.parent_binding}
           if trace.parent_trace_id is not None else {}),
    }


def _call_map_row(
    call: PendingCall, trace: TraceBundle, *, replayable: bool, status: str
) -> dict[str, Any]:
    row = {
        **_jsonable(asdict(call)),
        "source": trace.source,
        "subset": _apb_subset(trace.channel)
        if trace.source.casefold() == "apb"
        else None,
        "channel": trace.channel,
        "dialect": trace.dialect,
        "client": _client_name(trace),
        "cwd": trace.cwd,
        "path_platform": trace.path_platform,
        "selected": trace.selected,
        "replayable": replayable,
        "trace_status": status,
        "graph_call_node_id": f"tool-execution:{trace.trace_id}:{call.call_id}",
        "mapping_status": "pending",
        "operation": None,
        "tool_family": "unclassified",
    }
    if replayable:
        try:
            adapted = adapt_call(call, trace)
            row["operation"] = adapted.operation
            row["tool_family"] = adapted.operation or "unclassified"
            row["mapping_status"] = (
                "unknown" if adapted.operation == "unknown" else "mapped"
            )
        except (TypeError, ValueError, KeyError) as exc:
            row["mapping_status"] = "mapping_error"
            row["mapping_error"] = str(exc)
    else:
        row["mapping_status"] = status
    return row


def _client_name(trace: TraceBundle) -> str:
    dialect = trace.dialect.strip().casefold()
    if "claude" in dialect:
        return "claude"
    if "codex" in dialect:
        return "codex"
    if dialect == "pi" or dialect.startswith(("pi-", "openclaw-pi")):
        return "pi"
    if "cline" in dialect:
        return "cline"
    if "specstory" in dialect:
        return "specstory"
    return "apb" if trace.source.strip().casefold() == "apb" else "unknown"


def _coverage(
    profile: Sequence[TraceBundle],
    trace_rows: Sequence[Mapping[str, Any]],
    call_rows: Sequence[Mapping[str, Any]],
    events: Sequence[ReplayEvent],
) -> dict[str, Any]:
    statuses = Counter(str(row.get("status") or "unknown") for row in trace_rows)
    dialects: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "selected_traces": 0,
            "partial_traces": 0,
            "blocked_traces": 0,
            "calls": 0,
        }
    )
    sources: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "selected_traces": 0,
            "complete_traces": 0,
            "partial_traces": 0,
            "blocked_traces": 0,
            "calls": 0,
        }
    )
    for trace_row in trace_rows:
        source = str(trace_row.get("source") or "unknown")
        dialect = str(trace_row.get("dialect") or "unknown")
        status = str(trace_row.get("status") or "unknown")
        if trace_row.get("selected"):
            sources[source]["selected_traces"] += 1
            dialects[dialect]["selected_traces"] += 1
        if status in {"complete", "partial"}:
            sources[source][f"{status}_traces"] += 1
        if status == "partial":
            dialects[dialect]["partial_traces"] += 1
        if status == "blocked":
            sources[source]["blocked_traces"] += 1
            dialects[dialect]["blocked_traces"] += 1
    for call in call_rows:
        if call.get("selected"):
            source = str(call.get("source") or "unknown")
            sources[source]["calls"] += 1
            dialects[str(call.get("dialect") or "unknown")]["calls"] += 1
    result_events: dict[str, list[ReplayEvent]] = defaultdict(list)
    for event in events:
        if event.kind == "tool_result" and event.call_id:
            result_events[event.call_id].append(event)
    selected_calls = [row for row in call_rows if row.get("selected")]
    return {
        "selected_trace_count": sum(1 for trace in profile if trace.selected),
        "excluded_trace_count": sum(1 for trace in profile if not trace.selected),
        "replayable_trace_count": statuses["complete"] + statuses["partial"],
        "complete_trace_count": statuses["complete"],
        "partial_trace_count": statuses["partial"],
        "blocked_trace_count": statuses["blocked"],
        "selected_call_count": len(selected_calls),
        "replayable_call_count": sum(
            1 for row in selected_calls if row.get("replayable")
        ),
        "missing_argument_count": sum(
            1 for row in selected_calls if row.get("argument_status") != "valid"
        ),
        "missing_or_truncated_result_count": sum(
            1
            for row in selected_calls
            if not any(
                event.result_status in {"complete", "truncated"}
                for event in result_events.get(str(row["call_id"]), ())
            )
        ),
        "unknown_tool_count": sum(
            1 for row in selected_calls if row.get("mapping_status") == "unknown"
        ),
        "mapping_error_count": sum(
            1 for row in selected_calls if row.get("mapping_status") == "mapping_error"
        ),
        "by_source": {key: sources[key] for key in sorted(sources)},
        "by_dialect": {key: dialects[key] for key in sorted(dialects)},
    }


def _normalize(profile_dir: Path, out_dir: Path) -> int:
    profile_dir = profile_dir.resolve()
    out_dir = out_dir.resolve(strict=False)
    try:
        out_dir.relative_to(profile_dir)
    except ValueError:
        pass
    else:
        raise ValueError(
            "normalized outputs must be outside the read-only profile directory"
        )

    core_before = _snapshot([profile_dir / "traces.csv", profile_dir / "calls.jsonl"])
    profile = load_profile(profile_dir)
    initial_paths = _initial_profile_paths(profile_dir, profile)
    before = _snapshot(initial_paths)
    selected = [trace for trace in profile if trace.selected]
    loaded: dict[str, TraceBundle] = {}
    subagents: dict[str, tuple[TraceBundle, ...]] = {}
    trace_errors: dict[str, str] = {}
    gaps: list[dict[str, Any]] = []
    apb_traces = [
        trace for trace in selected if trace.source.strip().casefold() == "apb"
    ]

    for trace in selected:
        if trace.source.strip().casefold() != "github":
            continue
        try:
            loaded[trace.trace_id] = load_github_trace(trace, trace.calls, profile_dir)
        except (
            BlockedTraceError,
            OSError,
            ValueError,
            TypeError,
            json.JSONDecodeError,
        ) as exc:
            reason = getattr(exc, "reason", str(exc))
            trace_errors[trace.trace_id] = str(reason)
            gaps.append(
                {
                    "trace_id": trace.trace_id,
                    "status": "blocked",
                    "reason": str(reason),
                    "source_ref": {"path": trace.raw_ref} if trace.raw_ref else None,
                }
            )

        else:
            try:
                subagents[trace.trace_id] = load_subagent_traces(loaded[trace.trace_id], profile_dir)
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                gaps.append({"trace_id": trace.trace_id, "status": "partial",
                             "reason": f"subagent_records_unreadable: {exc}"})

    for subset in ("hotpotqa", "gaia_dev", "bfcl", "tau2"):
        expected = [
            trace for trace in apb_traces if _apb_subset(trace.channel) == subset
        ]
        if not expected:
            continue
        raw_path = profile_dir / "input" / "apb" / f"{subset}.jsonl"
        try:
            for trace in iter_apb_traces(raw_path, subset, profile):
                loaded[trace.trace_id] = trace
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            reason = str(exc)
            for trace in expected:
                if trace.trace_id not in loaded:
                    trace_errors[trace.trace_id] = reason
                    gaps.append(
                        {
                            "trace_id": trace.trace_id,
                            "status": "blocked",
                            "reason": reason,
                            "source_ref": {"path": str(raw_path)},
                        }
                    )

    for trace in apb_traces:
        if _apb_subset(trace.channel) is None:
            reason = f"unsupported APB subset channel {trace.channel!r}"
            trace_errors[trace.trace_id] = reason
            gaps.append(
                {
                    "trace_id": trace.trace_id,
                    "status": "blocked",
                    "reason": reason,
                    "source_ref": {"path": "traces.csv"},
                }
            )

    for trace in selected:
        if trace.source.strip().casefold() not in {"github", "apb"}:
            trace_errors[trace.trace_id] = (
                f"unsupported selected source {trace.source!r}"
            )
            gaps.append(
                {
                    "trace_id": trace.trace_id,
                    "status": "blocked",
                    "reason": trace_errors[trace.trace_id],
                    "source_ref": {"path": "traces.csv"},
                }
            )

    loaded = {
        trace_id: with_event_facts(with_silent_replies(trace)) for trace_id, trace in loaded.items()
    }
    subagents = {
        trace_id: tuple(with_event_facts(with_silent_replies(trace)) for trace in children)
        for trace_id, children in subagents.items()
    }

    trace_rows: list[dict[str, Any]] = []
    call_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    unit_rows: list[dict[str, Any]] = []
    ignored_events: Counter[str] = Counter()
    for profile_trace in profile:
        trace = loaded.get(profile_trace.trace_id)
        segments = split_at_clear(trace) if trace is not None else (None,)
        for trace in (*segments, *subagents.get(profile_trace.trace_id, ())):
            if not profile_trace.selected:
                status = "excluded"
            elif trace is None:
                status = "blocked"
            elif (
                trace.source.casefold() == "apb"
                or trace.tau_status.strip().casefold() == "complete"
            ):
                status = "complete"
            else:
                status = "partial"
            metadata = _trace_metadata(trace or profile_trace)
            trace_rows.append(
                {
                    **metadata,
                    "status": status,
                    "error": trace_errors.get(profile_trace.trace_id),
                    "profile_call_count": len(profile_trace.calls)
                    if trace is None or (trace.segment_index == 0 and trace.parent_trace_id is None) else 0,
                    "call_count": len(trace.calls) if trace is not None else 0,
                }
            )
            if not profile_trace.selected:
                continue
            active_trace = trace or profile_trace
            replayable = trace is not None
            # The profile index is identity metadata only. Adapters enrich calls
            # from the source trace with arguments, ordering, batch semantics, and
            # precise source references; writing the profile rows here would erase
            # that work (the profile index commonly contains only sidecar refs).
            active_calls = trace.calls if trace is not None else profile_trace.calls
            call_start = len(call_rows)
            call_rows.extend(
                _call_map_row(call, active_trace, replayable=replayable, status=status)
                for call in active_calls
            )
            if trace is not None:
                event_rows.extend(
                    {key: value for key, value in _jsonable(asdict(event)).items()
                     if key not in {"agent_run", "reply", "request_result_ids"} or value is not None}
                    for event in trace.events
                )
                for row in call_rows[call_start:]:
                    row["result_node_ids"] = [
                        f"tool-result:{trace.trace_id}:{event.event_id}"
                        for event in trace.events
                        if event.kind == "tool_result" and event.call_id == row["call_id"]
                    ]
                trace_units, ignored = build_unit_rows(trace, call_rows[call_start:])
                unit_rows.extend(trace_units)
                for reason, count in ignored.items():
                    ignored_events[reason] += count

    discovered_paths = list(initial_paths)
    for event in event_rows:
        source_ref = event.get("source_ref")
        for item in source_ref if isinstance(source_ref, list) else [source_ref]:
            if isinstance(item, Mapping) and item.get("path"):
                discovered_paths.append(Path(str(item["path"])))
    after = _snapshot(discovered_paths)
    before_by_path = {row["path"].casefold(): row for row in before}
    after_by_path = {row["path"].casefold(): row for row in after}
    changed_paths = [
        path for path, old in before_by_path.items() if after_by_path.get(path) != old
    ]
    core_before_by_path = {row["path"].casefold(): row for row in core_before}
    for path, old in core_before_by_path.items():
        if after_by_path.get(path) != old and path not in changed_paths:
            changed_paths.append(path)
    if changed_paths:
        gaps.append(
            {
                "status": "incomplete",
                "reason": "input files changed during normalization",
                "paths": sorted(changed_paths),
            }
        )

    for traces in (tuple(loaded.values()), *subagents.values()):
        for trace in traces:
            for gap in trace.input_gaps:
                gaps.append({"trace_id": trace.trace_id, **_jsonable(gap)})

    events_by_call: dict[str, list[ReplayEvent]] = defaultdict(list)
    for event in event_rows:
        if event.get("kind") == "tool_result" and event.get("call_id"):
            events_by_call[str(event["call_id"])].append(
                ReplayEvent(
                    **{**event, "order_key": tuple(event["order_key"])}
                )
            )
    for row in call_rows:
        if not row.get("replayable"):
            continue
        argument_status = row.get("argument_status")
        if argument_status != "valid":
            gaps.append(
                {
                    "trace_id": row["trace_id"],
                    "call_id": row["call_id"],
                    "status": "partial",
                    "reason": f"call_arguments_{argument_status or 'missing'}",
                    "source_ref": row.get("source_ref"),
                }
            )
        results = events_by_call.get(str(row["call_id"]), ())
        result_statuses = {event.result_status for event in results}
        if not results or not result_statuses.intersection({"complete", "truncated"}):
            gaps.append(
                {
                    "trace_id": row["trace_id"],
                    "call_id": row["call_id"],
                    "status": "partial",
                    "reason": "call_return_not_recorded",
                    "source_ref": row.get("source_ref"),
                }
            )
        elif "truncated" in result_statuses:
            gaps.append(
                {
                    "trace_id": row["trace_id"],
                    "call_id": row["call_id"],
                    "status": "partial",
                    "reason": "call_return_truncated",
                    "source_ref": row.get("source_ref"),
                }
            )

    # Per-call missing arguments/returns and known adapter omissions remain
    # visible in gaps.jsonl and can produce an abstention. Only a trace that
    # cannot be loaded or replayed blocks the selected call set.
    status_incomplete = bool(changed_paths) or any(
        row["status"] == "blocked" for row in trace_rows
    )
    coverage = _coverage(
        profile,
        trace_rows,
        call_rows,
        [
            ReplayEvent(**{**row, "order_key": tuple(row["order_key"])})
            for row in event_rows
        ],
    )
    unit_kinds = Counter(row["unit_kind"] for row in unit_rows)
    coverage["units"] = {
        "unit_schema_version": UNIT_SCHEMA_VERSION,
        "tool_unit_count": unit_kinds["tool"],
        "model_unit_count": unit_kinds["model"],
        "unit_count": len(unit_rows),
        "model_units_without_text_node": sum(
            1 for row in unit_rows if row.get("unit_note")
        ),
        "ignored_events": dict(sorted(ignored_events.items())),
    }
    fingerprint = _input_fingerprint(after)
    manifest = {
        "schema_version": _SCHEMA_VERSION,
        "kind": "rq1_normalized_inputs",
        "agent_text_visibility": "rq1-v1",
        "adapter_version": "rq1-offline-3",
        "unit_schema_version": UNIT_SCHEMA_VERSION,
        "status": "incomplete" if status_incomplete else "complete",
        "input_fingerprint": fingerprint,
        "inputs": after,
        "evaluation_doc_sha256": next(
            (
                row["sha256"]
                for row in after
                if row["path"].replace("\\", "/").endswith("input/evaluation_zh_v2.md")
            ),
            None,
        ),
        "evaluation_trace_ids": [
            row["trace_id"] for row in trace_rows if row["selected"]
        ],
        "files": {},
        "selected_trace_count": coverage["selected_trace_count"],
        "replayable_trace_count": coverage["replayable_trace_count"],
        "blocked_trace_count": coverage["blocked_trace_count"],
        "partial_trace_count": coverage["partial_trace_count"],
        "selected_call_count": coverage["selected_call_count"],
        "replayable_call_count": coverage["replayable_call_count"],
    }
    if out_dir.exists():
        existing = _manifest(out_dir, kind="rq1_normalized_inputs")
        if existing.get("schema_version") != _SCHEMA_VERSION:
            raise ValueError(
                "refusing to reuse normalized inputs of schema "
                f"{existing.get('schema_version')!r}; use a new output directory"
            )
        if existing.get("input_fingerprint") != fingerprint:
            raise ValueError(
                "refusing to overwrite frozen inputs with a different fingerprint"
            )
        if existing.get("status") != "running":
            _verify_artifacts(out_dir, existing)
            return 2 if existing.get("status") != "complete" else 0
        _verify_artifacts(out_dir, existing)
    else:
        out_dir.mkdir(parents=True)
    _write_json(out_dir / "run_manifest.json", {**manifest, "status": "running"})

    _write_jsonl(out_dir / "trace_index.jsonl", trace_rows)
    _write_jsonl(out_dir / "events.jsonl", event_rows)
    _write_jsonl(out_dir / "call_map.jsonl", call_rows)
    _write_jsonl(out_dir / "unit_map.jsonl", unit_rows)
    _write_json(out_dir / "coverage.json", coverage)
    _write_jsonl(out_dir / "gaps.jsonl", gaps)
    manifest["files"] = _artifact_records(out_dir, _NORMALIZED_ARTIFACTS)
    _write_json(out_dir / "run_manifest.json", manifest)
    if status_incomplete:
        print(
            f"normalized input is incomplete; inspect {out_dir / 'coverage.json'} and {out_dir / 'gaps.jsonl'}",
            file=sys.stderr,
        )
    return 2 if status_incomplete else 0


def _read_normalized(
    input_dir: Path,
) -> tuple[dict[str, Any], list[TraceBundle], list[dict[str, Any]]]:
    manifest = _manifest(input_dir, kind="rq1_normalized_inputs")
    if manifest.get("schema_version") != _SCHEMA_VERSION:
        raise ValueError(
            "normalized input uses schema "
            f"{manifest.get('schema_version')!r}; re-run normalize into a new "
            f"directory for schema {_SCHEMA_VERSION} (tool + model units)"
        )
    _verify_artifacts(input_dir, manifest)
    trace_rows = _read_jsonl(input_dir / "trace_index.jsonl")
    calls = _read_jsonl(input_dir / "call_map.jsonl")
    events = _read_jsonl(input_dir / "events.jsonl")
    calls_by_trace: dict[str, list[PendingCall]] = defaultdict(list)
    events_by_trace: dict[str, list[ReplayEvent]] = defaultdict(list)
    calls_by_id: dict[str, dict[str, Any]] = {}
    for row in calls:
        if not row.get("replayable"):
            continue
        call = PendingCall(
            trace_id=str(row["trace_id"]),
            call_id=str(row["call_id"]),
            original_call_id=row.get("original_call_id"),
            message_index=int(row["message_index"]),
            call_index=int(row["call_index"]),
            tool_name_raw=row.get("tool_name_raw"),
            arguments_raw=row.get("arguments_raw"),
            arguments=row.get("arguments"),
            argument_status=row["argument_status"],
            source_ref=row.get("source_ref") or {},
            batch_id=row.get("batch_id"),
            request_complete=row.get("request_complete"),
        )
        calls_by_trace[call.trace_id].append(call)
        calls_by_id[call.call_id] = row
    for row in events:
        event = ReplayEvent(
            **{
                **row,
                "order_key": tuple(row["order_key"]),
                "source_ref": row.get("source_ref") or {},
                **({"request_result_ids": tuple(row["request_result_ids"])}
                   if row.get("request_result_ids") is not None else {}),
            }
        )
        events_by_trace[event.trace_id].append(event)

    traces: list[TraceBundle] = []
    for row in trace_rows:
        if row.get("status") not in {"complete", "partial"}:
            continue
        trace = TraceBundle(
            trace_id=str(row["trace_id"]),
            task_id=str(row.get("task_id") or ""),
            source=str(row.get("source") or ""),
            channel=str(row.get("channel") or ""),
            dialect=str(row.get("dialect") or ""),
            raw_ref=str(row.get("raw_ref") or ""),
            raw_sha256=str(row.get("raw_sha256") or ""),
            source_raw_ref=str(row.get("source_raw_ref") or ""),
            source_raw_sha256=str(row.get("source_raw_sha256") or ""),
            raw_status=row.get("raw_status", "unavailable"),
            selected=bool(row.get("selected")),
            tau_status=str(row.get("tau_status") or "unknown"),
            cwd=row.get("cwd"),
            path_platform=row.get("path_platform"),
            tool_schema=row.get("tool_schema"),
            calls=tuple(calls_by_trace.get(str(row["trace_id"]), ())),
            events=tuple(complete_missing_results(complete_background_results(
                events_by_trace.get(str(row["trace_id"]), ())))),
            input_gaps=tuple(row.get("input_gaps") or ()),
            segment_of=row.get("segment_of"),
            segment_index=int(row.get("segment_index", 0)),
            parent_trace_id=row.get("parent_trace_id"),
            parent_call_ids=tuple(row.get("parent_call_ids") or ()),
            agent_id=row.get("agent_id"),
            subagent_source=row.get("subagent_source"),
            parent_binding=row.get("parent_binding"),
        )
        traces.append(trace)
    return manifest, traces, calls


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _code_metadata() -> dict[str, Any]:
    root = _repo_root()
    file_records = [
        {
            "path": name,
            "sha256": _file_record(root / name)["sha256"],
        }
        for name in _CODE_FILES
    ]
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    try:
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        dirty = None
    return {
        "commit": commit,
        "working_tree_dirty": dirty,
        "source_fingerprint": _canonical_hash(file_records),
        "prompt_logic_sha256": _canonical_hash(
            [
                row
                for row in file_records
                if row["path"].endswith(("analysis_provider.py", "judge.py"))
            ]
        ),
    }


def _provider_metadata(provider: Any) -> dict[str, Any]:
    model = str(getattr(provider, "_model", "unknown"))
    return {
        "available": bool(getattr(provider, "is_available", False)),
        "model": model,
        "model_label": str(getattr(provider, "model_label", model)),
        "base_url": str(getattr(provider, "_api_base", "unknown")),
        "timeout_ms": getattr(provider, "_timeout_ms", None),
        "thinking": getattr(provider, "_thinking", None) or "not sent",
        "judge_thinking": getattr(provider, "_judge_thinking", None) or "same as thinking",
        "output_tokens": getattr(provider, "_output_tokens", None)
        or "per call site",
        "intent_batching": asdict(load_intent_batch_config()),
        "transient_retries": int(os.environ.get("ANALYSIS_TRANSIENT_RETRIES", "0") or 0),
        "temperature": 0.0,
        "llm_judge_enabled": _llm_judge_enabled(),
        "escalation": "not configured",
    }


def _run_fingerprint(
    input_manifest: Mapping[str, Any],
    mode: str,
    provider_config: Mapping[str, Any] | None,
    traces: Mapping[str, Any] | None = None,
) -> str:
    return _canonical_hash(
        {
            **({"traces": traces} if traces is not None else {}),
            "input_fingerprint": input_manifest["input_fingerprint"],
            "input_files": input_manifest["files"],
            "mode": mode,
            "provider": provider_config,
            "code": _code_metadata(),
            "detection": _detection_settings(),
        }
    )


def _prediction_row(
    replay_prediction: Any,
    call: Mapping[str, Any],
    mode: str,
    *,
    method: str = "rq1_detector",
    model: str | None = None,
    actual_model: str | None = None,
    prompt_version: str | None = None,
) -> dict[str, Any]:
    prediction = _jsonable(replay_prediction.prediction)
    operation = replay_prediction.call_identity[0]
    return {
        **prediction,
        "trace_id": replay_prediction.trace_id,
        "call_id": replay_prediction.call_id,
        "prefix_hash": replay_prediction.prefix_hash,
        "call_identity": list(replay_prediction.call_identity),
        "run_mode": mode,
        "method": method,
        "model": model,
        "actual_model": actual_model,
        "prompt_version": prompt_version,
        "source": call.get("source"),
        "subset": call.get("subset"),
        "channel": call.get("channel"),
        "client": call.get("client"),
        "dialect": call.get("dialect"),
        "tool_name_raw": call.get("tool_name_raw"),
        "tool_family": operation or "unclassified",
        "operation": operation,
    }


def _namespace(value: Any) -> Any:
    if isinstance(value, dict):
        return SimpleNamespace(**{key: _namespace(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_namespace(item) for item in value]
    return value


class _ResumeDetector:
    """Reuse complete pre-execution rows; time and count requests for new ones."""

    def __init__(
        self,
        detector: RQ1Detector,
        existing: Mapping[str, Mapping[str, Any]],
        counter: RequestCounter | None,
        response_cache: ResponseCache | None = None,
    ):
        self.detector = detector
        self.existing = existing
        self.counter = counter
        self.response_cache = response_cache
        self.call_stats: dict[str, dict[str, Any]] = {}

    def predict(self, graph, pending_call, rule1_state):
        call_id = str(pending_call.call.call_id)
        previous = self.existing.get(call_id)
        if previous is not None and not previous.get("incomplete", False):
            return _namespace(
                {
                    key: previous[key]
                    for key in (
                        "call_id",
                        "verdict",
                        "decided_by",
                        "predicted",
                        "category",
                        "detector_type",
                        "rationale",
                        "evidence_refs",
                        "error_reason",
                        "provider_errors",
                        "incomplete",
                    )
                } | {"kind": previous.get("kind")}
            )
        requests, request_seconds = self.counter.snapshot() if self.counter else (0, 0.0)
        cache_hits = self.response_cache.snapshot()[0] if self.response_cache else 0
        cache_misses = self.response_cache.misses if self.response_cache else 0
        started = time.monotonic()
        prediction = self.detector.predict(graph, pending_call, rule1_state)
        after_requests, after_seconds = (
            self.counter.snapshot() if self.counter else (0, 0.0)
        )
        self.call_stats[call_id] = {
            **self.detector.last_stats,
            "e_scope": e_scope_class(graph.nodes[
                f"tool-execution:{pending_call.call.trace_id}:{call_id}"
            ]),
            "request_count": after_requests - requests,
            "response_cache_hits": (self.response_cache.snapshot()[0] if self.response_cache else 0) - cache_hits,
            "response_cache_misses": (
                self.response_cache.misses if self.response_cache else 0
            ) - cache_misses,
            "request_seconds": round(after_seconds - request_seconds, 3),
            "seconds": round(time.monotonic() - started, 3),
        }
        return prediction


def _write_run_manifest(out_dir: Path, manifest: dict[str, Any]) -> None:
    _write_json(out_dir / "run_manifest.json", manifest)


def _close_provider(provider: Any) -> None:
    close = getattr(provider, "close", None)
    if callable(close):
        close()


def _read_units(input_dir: Path) -> list[dict[str, Any]]:
    return _read_jsonl(input_dir / "unit_map.jsonl")


def _run_dedupe(input_dirs: Sequence[Path], out_path: Path) -> int:
    out_path = out_path.resolve(strict=False)
    for directory in input_dirs:
        try:
            out_path.relative_to(directory.resolve())
        except ValueError:
            pass
        else:
            raise ValueError(
                "dedupe output must be outside the normalized input directories"
            )
    _write_jsonl(out_path, find_duplicates(input_dirs))
    return 0


def _run_label_chunks(
    input_dir: Path, out_path: Path, *, limit: int | None, parts: int | None
) -> int:
    _write_jsonl(
        out_path, chunk_normalized(input_dir, limit=limit, parts=parts)
    )
    return 0


def _post_row(trace_id: str, post: Any, request_count: int, request_seconds: float, response_cache_hits: int = 0, response_cache_misses: int = 0) -> dict[str, Any]:
    return {
        "trace_id": trace_id,
        "post_detection_version": POST_DETECTION_VERSION,
        "incomplete": post.incomplete,
        "candidates": post.candidates,
        "hits": post.hits,
        "node_times": post.node_times,
        "provider_errors": post.provider_errors,
        "stats": {
            **post.stats,
            "request_count": request_count,
            "response_cache_hits": response_cache_hits,
            "response_cache_misses": response_cache_misses,
            "request_seconds": round(request_seconds, 3),
        },
    }


def _run_replay(
    input_dir: Path, mode: str, out_dir: Path, *, traces_path: Path | None = None,
    provider_factory=None, estimate: bool = False,
    response_cache: Path | None = None,
) -> int:
    if response_cache is not None and mode != "full":
        raise ValueError("--response-cache needs --mode full")
    if mode not in {"full", "structure-only"}:
        raise ValueError(
            "RQ1 replays only the full tool (full) or the development check "
            "(structure-only); there is no separate monitor group"
        )
    os.environ[_FILE_SCOPE_FLAG] = "0"
    input_manifest, traces, call_rows = _read_normalized(input_dir)
    if mode == "full" and input_manifest.get("agent_text_visibility") != "rq1-v1":
        raise ValueError(
            "full mode requires agent_text_visibility rq1-v1; re-normalize inputs "
            "to prove which Agent text was visible to the user"
        )
    units = filter_bfcl_text_call_models(_read_units(input_dir), traces)
    trace_selection = None
    if traces_path is not None:
        ids = sorted({line.strip() for line in traces_path.read_text(encoding="utf-8-sig").splitlines() if line.strip()})
        unknown = set(ids) - {trace.trace_id for trace in traces}
        if unknown or not ids:
            raise ValueError(f"invalid --traces selection; unknown trace_id values: {sorted(unknown)}")
        trace_selection = {"ids": ids, "sha256": hashlib.sha256(
            ("\n".join(ids) + "\n").encode("utf-8")).hexdigest()}
        traces = [trace for trace in traces if trace.trace_id in ids or trace.segment_of in ids]
        selected_trace_ids = {trace.trace_id for trace in traces}
        call_rows = [row for row in call_rows if row["trace_id"] in selected_trace_ids]
        units = [row for row in units if row["trace_id"] in selected_trace_ids]
    run_kind = "rq1_request_estimate" if estimate else "rq1_replay"
    if out_dir.exists():
        _manifest(out_dir, kind=run_kind)
    provider = None
    provider_config: dict[str, Any] | None = None
    if mode == "full":
        if not _llm_judge_enabled():
            raise ProviderUnavailableError(
                "full mode requires REDUNDANCY_LLM_JUDGE_ENABLED to be enabled"
            )
        provider = (provider_factory or DeepSeekProvider)()
        provider_config = _provider_metadata(provider)
        if not provider_config["available"]:
            _close_provider(provider)
            raise ProviderUnavailableError(
                "full mode requires a configured analysis provider"
            )
    counter = RequestCounter(provider) if provider is not None else None
    answer_cache = None
    if provider_config is not None:
        provider_config["response_cache"] = str(response_cache.resolve()) if response_cache is not None else None
    if response_cache is not None:
        answer_cache = ResponseCache(response_cache.resolve())
        answer_cache.install(provider)
    run_fp = _run_fingerprint(input_manifest, mode, provider_config, trace_selection)
    if estimate:
        run_fp = _canonical_hash({"replay": run_fp, "kind": run_kind})
    out_dir = out_dir.resolve(strict=False)
    checklist_path = out_dir / "intent_checklists.jsonl"
    checklist_rows = _read_jsonl(checklist_path) if checklist_path.exists() else []
    for row in checklist_rows:
        expected_version = (
            INTENT_RECORDS_PROMPT_VERSION
            if "records" in row else INTENT_CHECKLIST_PROMPT_VERSION
        )
        for field, expected in (("prompt_version", expected_version),
                                ("model", (provider_config or {}).get("model"))):
            if row.get(field) != expected:
                raise ValueError(f"intent checklist {field} differs from the current run")
        if row.get("status") == "failed" and (
            not isinstance(row.get("error_kind"), str) or row["error_kind"] not in CHECKLIST_FORMAT_FAILURES
        ):
            raise ValueError("invalid failed intent checklist row")
    if out_dir.exists():
        manifest = _manifest(out_dir, kind=run_kind)
        if manifest.get("run_fingerprint") != run_fp:
            raise ValueError(
                "refusing to reuse an RQ1 run with a different fingerprint"
            )
        if manifest.get("files"):
            _verify_artifacts(out_dir, manifest)
        if manifest.get("status") == "complete":
            if provider is not None:
                _close_provider(provider)
            return 0
    else:
        out_dir.mkdir(parents=True)
        manifest = {
            "schema_version": _SCHEMA_VERSION,
            "kind": run_kind,
            **({"traces": trace_selection} if trace_selection is not None else {}),
            "status": "running",
            "run_fingerprint": run_fp,
            "input_fingerprint": input_manifest["input_fingerprint"],
            "mode": mode,
            "main_table_eligible": False,
            "input_status": input_manifest.get("status"),
            "adapter_version": input_manifest.get("adapter_version"),
            "unit_schema_version": UNIT_SCHEMA_VERSION,
            "post_detection_version": POST_DETECTION_VERSION,
            "timings": "pre-execution prediction per tool call, plus one "
            "after-completion locator pass per trace; detections are unioned per unit",
            "candidate_enumeration": "pre: every selected tool call; post: every "
            "tool_execution and llm_decision node, including zero-resource nodes",
            "provider": provider_config,
            "method": "rq1_detector",
            "model": (provider_config or {}).get("model"),
            "code": _code_metadata(),
            "detection": _detection_settings(),
            "files": {},
        }
        _write_run_manifest(out_dir, manifest)

    pre_path = out_dir / "pre_predictions.jsonl"
    post_path = out_dir / "post_predictions.jsonl"
    pre_existing_rows = _read_jsonl(pre_path) if pre_path.exists() else []
    pre_existing = {str(row["call_id"]): row for row in pre_existing_rows}
    if len(pre_existing) != len(pre_existing_rows):
        raise ValueError("pre_predictions.jsonl contains duplicate call_id values")
    post_existing_rows = _read_jsonl(post_path) if post_path.exists() else []
    post_existing = {str(row["trace_id"]): row for row in post_existing_rows}
    if len(post_existing) != len(post_existing_rows):
        raise ValueError("post_predictions.jsonl contains duplicate trace_id values")
    detector = RQ1Detector(provider, mode=mode)
    def _loaded_checklist(row):
        records = tuple(
            record for record in (
                record_from_payload(item) for item in row.get("records", [])
            ) if record is not None
        )
        return IntentChecklist(
            tuple(row.get("checklist", [])), row.get("open_authorization", False),
            tuple(row.get("constraints", [])),
            tuple(row.get("cancelled_refusal_labels", [])),
            tuple(row.get("item_entry_numbers", ()) or ()),
            tuple(row.get("constraint_entry_numbers", ()) or ()),
            records,
            int(row.get("request_count", 0) or 0),
            int(row.get("limit_count", 0) or 0),
            bool(records) or bool(row.get("records_protocol", False)),
        )

    detector.intent_checklists.update({
        str(row["intent_prefix_id"]): _loaded_checklist(row)
        for row in checklist_rows
        if row.get("status") != "failed"
        and isinstance(row.get("open_authorization", False), bool)
        and isinstance(row.get("checklist", []), list)
        and all(isinstance(item, str) and item.strip() for item in row.get("checklist", []))
        and isinstance(row.get("constraints", []), list)
        and all(isinstance(constraint, str) and constraint.strip()
                for constraint in row.get("constraints", []))
        and isinstance(row.get("cancelled_refusal_labels", []), list)
        and all(isinstance(label, str) and label.strip()
                for label in row.get("cancelled_refusal_labels", []))
    })
    detector.failed_checklists.update({str(row["intent_prefix_id"]): row["error_kind"]
                                       for row in checklist_rows if row.get("status") == "failed"})
    resume_detector = _ResumeDetector(detector, pre_existing, counter, answer_cache)
    call_by_id = {str(row["call_id"]): row for row in call_rows}
    call_order = [str(row["call_id"]) for row in call_rows if row.get("replayable")]
    units_by_trace: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for unit in units:
        units_by_trace[str(unit["trace_id"])].append(unit)
    trace_order = [trace.trace_id for trace in traces]
    gaps = _read_jsonl(input_dir / "gaps.jsonl")
    if trace_selection is not None:
        gaps = [row for row in gaps if row.get("trace_id") in selected_trace_ids]
    stats_path = out_dir / "run_stats.json"
    run_stats: dict[str, Any] = (
        json.loads(stats_path.read_text(encoding="utf-8"))
        if stats_path.exists()
        else {"traces": {}}
    )

    checkpoint_rows = 0
    checkpoint_time = time.monotonic()

    def save_progress() -> None:
        nonlocal checkpoint_rows, checkpoint_time
        persisted_ids = {row["intent_prefix_id"] for row in checklist_rows}
        for prefix_id, checklist in detector.intent_checklists.items():
            if prefix_id not in persisted_ids:
                checklist_rows.append({
                    "trace_id": trace.trace_id, "intent_prefix_id": prefix_id,
                    "checklist": list(checklist.checklist),
                    "constraints": list(checklist.constraints),
                    "cancelled_refusal_labels": list(
                        checklist.cancelled_refusal_labels
                    ),
                    "item_entry_numbers": list(checklist.item_entry_numbers),
                    "constraint_entry_numbers": list(
                        checklist.constraint_entry_numbers
                    ),
                    **({
                        "records": [
                            record_payload(record) for record in checklist.records
                        ],
                        "request_count": checklist.request_count,
                        "limit_count": checklist.limit_count,
                        "records_protocol": checklist.records_protocol,
                    } if checklist.records_protocol else {}),
                    "open_authorization": checklist.open_authorization,
                    "prompt_version": (
                        INTENT_RECORDS_PROMPT_VERSION
                        if checklist.records_protocol
                        else INTENT_CHECKLIST_PROMPT_VERSION
                    ),
                    "model": (provider_config or {}).get("model"),
                })
                persisted_ids.add(prefix_id)
        for prefix_id, error in detector.failed_checklists.items():
            if prefix_id not in persisted_ids:
                checklist_rows.append({
                    "trace_id": trace.trace_id, "intent_prefix_id": prefix_id,
                    "status": "failed", "error_kind": error,
                    "prompt_version": INTENT_CHECKLIST_PROMPT_VERSION,
                    "model": (provider_config or {}).get("model"),
                })
                persisted_ids.add(prefix_id)
        _write_jsonl(checklist_path, checklist_rows)
        if not estimate:
            _write_jsonl(
                pre_path, [pre_existing[cid] for cid in call_order if cid in pre_existing]
            )
            _write_jsonl(
                post_path,
                [post_existing[tid] for tid in trace_order if tid in post_existing],
            )
        _write_json(stats_path, run_stats)
        manifest["files"] = _artifact_records(
            out_dir,
            tuple(name for name in _REPLAY_ARTIFACTS + (("request_estimate.json",) if estimate else ()) if (out_dir / name).is_file()),
        )
        _write_run_manifest(out_dir, manifest)
        checkpoint_rows = 0
        checkpoint_time = time.monotonic()

    def store_prediction(replay_prediction) -> bool:
        call = call_by_id[replay_prediction.call_id]
        row = _prediction_row(
            replay_prediction, call, mode, method="rq1_detector",
            model=(provider_config or {}).get("model"),
            actual_model=(provider_config or {}).get("model"),
        )
        previous = pre_existing.get(row["call_id"])
        if previous is not None and not previous.get("incomplete", False):
            previous.update(tool_family=row["tool_family"], operation=row["operation"])
            return False
        row["stats"] = resume_detector.call_stats.get(row["call_id"])
        pre_existing[row["call_id"]] = row
        return True

    def on_prediction(prediction) -> None:
        nonlocal checkpoint_rows
        if store_prediction(prediction):
            checkpoint_rows += 1
        if checkpoint_rows >= _CHECKPOINT_CALLS or (
            checkpoint_rows and time.monotonic() - checkpoint_time >= _CHECKPOINT_SECONDS
        ):
            save_progress()

    for trace in traces:
        trace_calls = [call.call_id for call in trace.calls]
        pre_done = all(
            cid in pre_existing and not pre_existing[cid].get("incomplete", False)
            for cid in trace_calls
        )
        post_done = (
            trace.trace_id in post_existing
            and not post_existing[trace.trace_id].get("incomplete", False)
        )
        if pre_done and post_done:
            continue
        trace_started = time.monotonic()
        resume_detector.call_stats = {}
        try:
            result = replay_trace(trace, resume_detector, on_prediction=on_prediction)
            graph, rule1_state = result.state.full_graph()
        except (ValueError, TypeError, KeyError) as exc:
            gaps.append(
                {
                    "trace_id": trace.trace_id,
                    "status": "blocked",
                    "reason": f"replay failed: {exc}",
                }
            )
            manifest["status"] = "incomplete"
            manifest["main_table_eligible"] = False
            _write_jsonl(out_dir / "gaps.jsonl", gaps)
            save_progress()
            continue
        pre_seconds = time.monotonic() - trace_started
        for replay_prediction in result.predictions:
            store_prediction(replay_prediction)
        post_requests = 0
        post_request_seconds = 0.0
        if not post_done:
            before_cache_hits = answer_cache.snapshot()[0] if answer_cache else 0
            before_cache_misses = answer_cache.misses if answer_cache else 0
            before_requests, before_seconds = (
                counter.snapshot() if counter else (0, 0.0)
            )
            post = locate_after_completion(
                trace.trace_id,
                graph,
                rule1_state,
                unit_by_node(units_by_trace.get(trace.trace_id, ())),
                provider=provider,
                mode=mode,
                checklists=detector.intent_checklists,
                failed_checklists=detector.failed_checklists,
                pre_predictions={cid: pre_existing[cid] for cid in trace_calls if cid in pre_existing},
            )
            detector.intent_checklists.update(post.new_checklists)
            detector.failed_checklists.update(post.new_checklist_failures)
            after_requests, after_seconds = counter.snapshot() if counter else (0, 0.0)
            post_requests = after_requests - before_requests
            post_request_seconds = after_seconds - before_seconds
            post_existing[trace.trace_id] = _post_row(
                trace.trace_id, post, post_requests, post_request_seconds,
                (answer_cache.snapshot()[0] if answer_cache else 0) - before_cache_hits,
                (answer_cache.misses if answer_cache else 0) - before_cache_misses,
            )
        new_call_stats = list(resume_detector.call_stats.values())
        run_stats["traces"][trace.trace_id] = {
            "pre_new_call_count": len(new_call_stats),
            "pre_request_count": sum(row["request_count"] for row in new_call_stats),
            "pre_seconds": round(pre_seconds, 3),
            "post_stats": post_existing[trace.trace_id]["stats"],
            "seconds": round(time.monotonic() - trace_started, 3),
        }
        save_progress()

    pre_rows = [pre_existing[cid] for cid in call_order if cid in pre_existing]
    pre_incomplete = any(row.get("incomplete") is True for row in pre_rows)
    post_rows = [post_existing[tid] for tid in trace_order if tid in post_existing]
    post_incomplete = any(row.get("incomplete") is True for row in post_rows)
    replay_errors = any(row.get("status") == "blocked" for row in gaps)
    normalized_incomplete = input_manifest.get("status") != "complete"
    all_present = len(pre_rows) == len(call_order) and len(post_rows) == len(
        trace_order
    )
    merged: list[dict[str, Any]] = []
    if all_present and not replay_errors:
        merged = merge_unit_predictions(units, pre_existing, post_existing)
        if not estimate:
            _write_jsonl(out_dir / "predictions.jsonl", merged)
            _write_jsonl(out_dir / "rule_records.jsonl", rule_records(merged))
    unit_kinds = Counter(str(row["unit_kind"]) for row in merged)
    detected = Counter(str(row["unit_kind"]) for row in merged if row["predicted"])
    timing_stats = [(row.get("stats") or {}) for row in pre_rows + post_rows]
    legacy_stages = (
        "derive_intent_checklists", "map_actions_to_checklist",
        "confirm_intent_flag", "judge_premise_rework", "judge_repeat_error",
        "judge_low_yield",
    )
    stages = sorted({
        stage
        for stats in timing_stats
        for stage in (stats.get("requests_by_stage") or {})
    }) or list(legacy_stages)
    run_stats["summary"] = {
        "requests_by_stage": {
            stage: sum(stats.get("requests_by_stage", {}).get(stage, 0) for stats in timing_stats)
            for stage in stages
        },
        **{field: {
            stage: sum(stats.get(field, {}).get(stage, 0) for stats in timing_stats)
            for stage in stages
        } for field in ("format_retry_count_by_stage", "format_retry_recovered_by_stage")},
        "checklist_cache_hits": sum(stats.get("checklist_cache_hits", 0) for stats in timing_stats),
        "checklist_failure_cache_hits": sum(stats.get("checklist_failure_cache_hits", 0) for stats in timing_stats),
        "trigger_skipped_by_filter": sum(
            stats.get("trigger_skipped_by_filter", 0) for stats in timing_stats
        ),
        "intent_checklist_count": sum(row.get("status") != "failed" for row in checklist_rows),
        "intent_checklist_failed_count": sum(row.get("status") == "failed" for row in checklist_rows),
        "response_cache_hits": sum(stats.get("response_cache_hits", 0) for stats in timing_stats),
        "response_cache_misses": sum(stats.get("response_cache_misses", 0) for stats in timing_stats),
        "cannot_decide_by_reason": {
            kind: dict(sorted(Counter(
                str(row["error_reason"]) for row in merged
                if row["unit_kind"] == kind and row["verdict"] == "CANNOT_DECIDE"
            ).items()))
            for kind in sorted(unit_kinds)
        },
        "pre_e_scope_by_class": dict(sorted(Counter(
            (row.get("stats") or {}).get("e_scope", "unknown") for row in pre_rows
        ).items())),
        "trace_count": len(trace_order),
        "unit_count": len(units),
        "tool_unit_count": sum(1 for unit in units if unit["unit_kind"] == "tool"),
        "model_unit_count": sum(1 for unit in units if unit["unit_kind"] == "model"),
        "merged_prediction_count": len(merged),
        "detected_by_unit_kind": dict(sorted(detected.items())),
        "detected_by_timing": dict(
            sorted(
                Counter(
                    "+".join(row["hit_timings"]) for row in merged if row["predicted"]
                ).items()
            )
        ),
        "cannot_decide_by_unit_kind": dict(
            sorted(
                Counter(
                    str(row["unit_kind"])
                    for row in merged
                    if row["verdict"] == "CANNOT_DECIDE"
                ).items()
            )
        ),
        "pre_request_count": sum(
            int((row.get("stats") or {}).get("request_count") or 0) for row in pre_rows
        ),
        "post_request_count": sum(
            int(row["stats"].get("request_count") or 0) for row in post_rows
        ),
        "provider_request_errors": dict(sorted((counter.errors if counter else {}).items())),
    }
    call_coverage = json.loads(
        (input_dir / "coverage.json").read_text(encoding="utf-8")
    )
    call_coverage.update(
        {
            "prediction_count": len(merged),
            "pre_prediction_count": len(pre_rows),
            "post_trace_count": len(post_rows),
            "cannot_decide_count": sum(
                1 for row in merged if row.get("verdict") == "CANNOT_DECIDE"
            ),
            "provider_error_count": sum(
                len(row.get("provider_errors") or ()) for row in pre_rows
            )
            + sum(len(row.get("provider_errors") or ()) for row in post_rows),
            "units_scored": dict(sorted(unit_kinds.items())),
        }
    )
    _write_json(out_dir / "coverage.json", call_coverage)
    _write_jsonl(out_dir / "gaps.jsonl", gaps)
    complete = (
        not normalized_incomplete
        and not replay_errors
        and not pre_incomplete
        and not post_incomplete
        and all_present
        and len(merged) == len(units)
    )
    manifest["status"] = "complete" if complete else "incomplete"
    manifest["main_table_eligible"] = mode == "full" and complete and trace_selection is None and not estimate
    manifest["prediction_count"] = len(merged)
    manifest["unit_count"] = len(units)
    manifest["call_count"] = len(call_order)
    manifest["provider_error_count"] = call_coverage["provider_error_count"]
    if estimate:
        def counts(rows):
            seen = {
                stage
                for row in rows
                for stage in (((row.get("stats") or {}).get("requests_by_stage")) or {})
            } or set(legacy_stages)
            stages = {stage: sum((row.get("stats") or {}).get("requests_by_stage", {}).get(stage, 0) for row in rows)
                      for stage in sorted(seen)}
            return {"requests_by_stage": stages, "total": sum(stages.values())}
        def estimate_rows(pre, post):
            return {**counts(pre + post), "pre": counts(pre), "post": counts(post),
                    "call_count": len(pre), "trace_count": len(post)}
        estimate_report = estimate_rows(pre_rows, post_rows)
        estimate_report["traces"] = {
            tid: estimate_rows([row for row in pre_rows if row["trace_id"] == tid],
                               [row for row in post_rows if row["trace_id"] == tid])
            for tid in trace_order
        }
        _write_json(out_dir / "request_estimate.json", estimate_report)
    save_progress()
    if not complete:
        print(
            f"replay is incomplete; inspect {out_dir / 'run_manifest.json'} and {out_dir / 'gaps.jsonl'}",
            file=sys.stderr,
        )
    if provider is not None:
        _close_provider(provider)
    return 0 if complete else 2


def _report_markdown(report: Mapping[str, Any], manifest: Mapping[str, Any]) -> str:
    matrix = report["matrix"]
    metrics = report["metrics"]

    def format_metric(value: Any) -> str:
        return "null" if value is None else f"{value:.6f}"

    return "\n".join(
        [
            "# RQ1 replay score",
            "",
            f"- Run status: {manifest.get('status')}",
            f"- Detection mode: {manifest.get('mode')}",
            f"- Label status: {report.get('label_status', 'unspecified')}",
            f"- Main table eligible: {str(bool(report.get('main_table_eligible', manifest.get('main_table_eligible')))).lower()}",
            f"- Calls: {report['call_count']}",
            f"- TP / FP / FN / TN: {matrix['tp']} / {matrix['fp']} / {matrix['fn']} / {matrix['tn']}",
            f"- Precision / Recall / F1: {format_metric(metrics['precision'])} / {format_metric(metrics['recall'])} / {format_metric(metrics['f1'])}",
            f"- CANNOT_DECIDE: {report['cannot_decide_count']}",
            "",
            "FP and FN review rows preserve the supplied annotations; label status identifies author_Y, model_Y, or TEST_ONLY. Manual review fields remain empty.",
            "",
        ]
    )


def _run_score(
    input_dir: Path,
    predictions_path: Path,
    annotations_path: Path,
    out_dir: Path,
) -> int:
    input_manifest, _traces, _call_rows = _read_normalized(input_dir)
    units = filter_bfcl_text_call_models(_read_units(input_dir), _traces)
    run_manifest = _manifest(out_dir, kind="rq1_replay")
    if run_manifest.get("schema_version") != _SCHEMA_VERSION:
        raise ValueError("scoring requires a schema-2 replay with merged unit predictions")
    _verify_artifacts(out_dir, run_manifest)
    if run_manifest.get("input_fingerprint") != input_manifest.get("input_fingerprint"):
        raise ValueError("replay run and frozen input fingerprints differ")
    if (
        run_manifest.get("mode") not in {"full", "structure-only"}
        or run_manifest.get("status") != "complete"
        or input_manifest.get("status") != "complete"
    ):
        raise ValueError("scoring requires a complete replay on complete inputs")
    if (
        run_manifest.get("mode") == "full"
        and run_manifest.get("main_table_eligible") is not True
    ):
        raise ValueError("full-mode scoring requires a main-table-eligible replay")
    predictions_path = predictions_path.resolve()
    annotations_path = annotations_path.resolve()
    prediction_rows = _read_jsonl(predictions_path)
    annotations = _read_jsonl(annotations_path)
    if run_manifest.get("mode") == "structure-only" and any(
        row.get("label_status") != "TEST_ONLY" for row in annotations
    ):
        raise ValueError("structure-only scoring accepts TEST_ONLY labels only")
    if predictions_path != (out_dir / "predictions.jsonl").resolve():
        expected = run_manifest.get("files", {}).get("predictions.jsonl", {})
        if _file_record(predictions_path).get("sha256") != expected.get("sha256"):
            raise ValueError("predictions file does not match this replay run")
    annotation_file = _file_record(annotations_path)
    score_fp = _canonical_hash(
        {
            "run_fingerprint": run_manifest["run_fingerprint"],
            "prediction_sha256": _file_record(predictions_path)["sha256"],
            "annotation_sha256": annotation_file["sha256"],
        }
    )
    existing_score = run_manifest.get("score")
    if existing_score:
        if existing_score.get("score_fingerprint") != score_fp:
            raise ValueError(
                "refusing to overwrite score outputs with a different fingerprint"
            )
        _verify_artifacts(out_dir, run_manifest)
        return 0

    report = score_predictions(units, prediction_rows, annotations)
    report["mode"] = run_manifest["mode"]
    report["method"] = run_manifest.get("method")
    report["model"] = run_manifest.get("model")
    label_statuses = {
        str(row.get("label_status") or "unspecified") for row in annotations
    }
    report["label_status"] = (
        next(iter(label_statuses))
        if len(label_statuses) == 1
        else "unspecified"
        if not label_statuses
        else "mixed"
    )
    report["main_table_eligible"] = bool(
        run_manifest.get("mode") == "full"
        and run_manifest.get("main_table_eligible") is True
        and report["label_status"] in {"author_Y", "model_Y"}
    )
    report["run_fingerprint"] = run_manifest["run_fingerprint"]
    report["input_fingerprint"] = run_manifest["input_fingerprint"]
    report["annotation_sha256"] = annotation_file["sha256"]
    _write_json(out_dir / "metrics.json", report)
    _write_jsonl(out_dir / "fp_review.jsonl", report["fp_review"])
    _write_jsonl(out_dir / "fn_review.jsonl", report["fn_review"])
    _atomic_write_text(out_dir / "report.md", _report_markdown(report, run_manifest))
    run_manifest["score"] = {
        "score_fingerprint": score_fp,
        "annotation_file": annotation_file["path"],
        "annotation_sha256": annotation_file["sha256"],
        "label_status": report["label_status"],
        "main_table_eligible": report["main_table_eligible"],
        "status": "complete",
    }
    run_manifest["files"] = _artifact_records(
        out_dir,
        tuple(
            name
            for name in (
                *_REPLAY_ARTIFACTS,
                "metrics.json",
                "fp_review.jsonl",
                "fn_review.jsonl",
                "report.md",
            )
            if (out_dir / name).is_file()
        ),
    )
    _write_run_manifest(out_dir, run_manifest)
    return 0


class _EstimateProvider:
    """Offline answers keep every E.1 prefix eligible for mapping."""

    is_available = True
    _model = "offline-request-estimate"
    _api_base = "offline"

    def derive_intent_checklists(self, prefixes, **kwargs):
        from src.engine.mining.causal.analysis_provider import ProviderCallResult
        return ProviderCallResult(json.dumps({"results": [
            {"intent_prefix_id": prefix["intent_prefix_id"],
             "checklist": [next(
                 (text for text in prefix["user_messages"] if text),
                 "offline estimate",
             )],
             "open_authorization": False} for prefix in prefixes
        ]}))

    def map_actions_to_checklist(self, actions, checklist, **kwargs):
        from src.engine.mining.causal.analysis_provider import ProviderCallResult
        return ProviderCallResult(json.dumps({"results": [
            {"candidate_id": action["candidate_id"], "mapped": True,
             "item": checklist[0], "rationale": "offline estimate"} for action in actions
        ]}))

    def judge_premise_rework(self, cases, **kwargs):
        from src.engine.mining.causal.analysis_provider import (
            ProviderCallResult, premise_rework_questions,
        )
        questions = premise_rework_questions()
        return ProviderCallResult(json.dumps({"results": [
            {"candidate_id": case["candidate_id"], **{
                question: {"answer": "unknown", "evidence_node_ids": [], "quote": ""}
                for question in questions}} for case in cases
        ]}))

    def judge_repeat_error(self, case, **kwargs):
        from src.engine.mining.causal.analysis_provider import ProviderCallResult
        return ProviderCallResult(json.dumps({
            "candidate_id": case["candidate_id"],
            "cause_unchanged": {
                "answer": "unknown", "evidence_node_ids": [], "quote": "",
            },
        }))

    def judge_refusal_lift(self, case, **kwargs):
        from src.engine.mining.causal.analysis_provider import ProviderCallResult
        return ProviderCallResult(json.dumps({
            "lifted": "cannot_tell", "user_quote": "", "rationale": "offline estimate",
        }))

    def judge_low_yield(self, case, **kwargs):
        from src.engine.mining.causal.analysis_provider import ProviderCallResult
        return ProviderCallResult(json.dumps({
            "candidate_id": case["candidate_id"],
            "already_in_hand": {
                "answer": "unknown", "evidence_node_ids": [], "quote": "",
            },
        }))


def _run_estimate(input_dir: Path, out_dir: Path, traces_path: Path | None) -> int:
    previous = os.environ.get("REDUNDANCY_LLM_JUDGE_ENABLED")
    os.environ["REDUNDANCY_LLM_JUDGE_ENABLED"] = "1"
    try:
        return _run_replay(input_dir, "full", out_dir, traces_path=traces_path,
                           provider_factory=_EstimateProvider, estimate=True)
    finally:
        if previous is None:
            os.environ.pop("REDUNDANCY_LLM_JUDGE_ENABLED", None)
        else:
            os.environ["REDUNDANCY_LLM_JUDGE_ENABLED"] = previous


def _comparison_units(directory: Path) -> dict[str, dict[str, Any]]:
    units = {}
    def add(unit_id, row):
        if row.get("kind") == "E-r2:v1":
            return
        if row.get("decided_by") != "llm" and row.get("verdict") != "CANNOT_DECIDE":
            return
        if unit_id in units:
            raise ValueError(f"duplicate judgment unit: {unit_id}")
        units[unit_id] = {"verdict": row.get("verdict"),
                          "rationale": row.get("error_reason") or row.get("rationale") or ""}
        if row.get("node_kind") == "llm_decision":
            units[unit_id]["unit_call_id"] = row.get("unit_call_id")
    for row in _read_jsonl(directory / "pre_predictions.jsonl"):
        add(f"{row['trace_id']}:tool:{row['call_id']}", row)
    for trace in _read_jsonl(directory / "post_predictions.jsonl"):
        for row in trace.get("candidates", []):
            if row.get("node_kind") == "llm_decision":
                add(f"{trace['trace_id']}:model:{row['node_id']}", row)
    return units


def _compare_judgments(left_dir: Path, right_dir: Path, out_path: Path) -> int:
    manifests = [_manifest(directory, kind="rq1_replay") for directory in (left_dir, right_dir)]
    for directory, manifest in zip((left_dir, right_dir), manifests):
        if manifest.get("mode") != "full" or manifest.get("status") != "complete":
            raise ValueError("comparison requires complete full-mode replay runs")
        if manifest.get("files"):
            _verify_artifacts(directory, manifest)
    for field in ("input_fingerprint", "code", "provider", "traces", "detection"):
        if manifests[0].get(field) != manifests[1].get(field):
            raise ValueError(f"comparison runs differ in {field}")
    if left_dir.resolve() == right_dir.resolve():
        raise ValueError("comparison requires two independent run directories")
    left, right = _comparison_units(left_dir), _comparison_units(right_dir)
    binary = {"REDUNDANT", "NOT_REDUNDANT"}
    paired = [uid for uid in left.keys() & right.keys()
              if left[uid]["verdict"] in binary and right[uid]["verdict"] in binary]
    lp = sum(left[uid]["verdict"] == "REDUNDANT" for uid in paired)
    rp = sum(right[uid]["verdict"] == "REDUNDANT" for uid in paired)
    both = sum(left[uid]["verdict"] == right[uid]["verdict"] == "REDUNDANT" for uid in paired)
    one_sided = {"left": Counter(), "right": Counter()}
    differences = []
    for uid in sorted(left.keys() | right.keys()):
        lrow, rrow = left.get(uid), right.get(uid)
        lv, rv = (lrow or {}).get("verdict"), (rrow or {}).get("verdict")
        if lv == "CANNOT_DECIDE" and rv in binary:
            one_sided["left"][lrow["rationale"]] += 1
        if rv == "CANNOT_DECIDE" and lv in binary:
            one_sided["right"][rrow["rationale"]] += 1
        if lv != rv:
            differences.append({"unit_id": uid, "left": lrow, "right": rrow})
    _write_json(out_path, {
        "paired_count": len(paired), "left_positive_count": lp, "right_positive_count": rp,
        "both_positive_count": both,
        "positive_agreement": 2 * both / (lp + rp) if lp + rp else None,
        "overall_agreement": sum(left[uid]["verdict"] == right[uid]["verdict"] for uid in paired) / len(paired) if paired else None,
        "one_sided_cannot_decide": {side: dict(sorted(counts.items())) for side, counts in one_sided.items()},
        "disagreements": differences,
    })
    return 0


def _judge_cases(cases_path: Path, out_path: Path, repeat: int) -> int:
    from src.engine.mining.causal.analysis_provider import DeepSeekProvider as Validator
    if repeat < 1:
        raise ValueError("--repeat must be positive")
    cases = _read_jsonl(cases_path)
    ids = set()
    for case in cases:
        cid, expected = case.get("id"), case.get("expected")
        if case.get("type") == "confirm" and not isinstance(expected, dict):
            raise ValueError(f"invalid confirm case: {cid}")
        if not isinstance(cid, str) or not cid or cid in ids or not isinstance(expected, dict):
            raise ValueError("cases require unique string ids and expected objects")
        ids.add(cid)
        if case.get("type") == "checklist":
            messages = case.get("user_messages")
            if not isinstance(messages, list) or not messages or not all(isinstance(message, str) for message in messages):
                raise ValueError(f"invalid checklist case {cid}: user_messages must be a nonempty list[str]")
            if "agent_contexts" in case:
                contexts = case["agent_contexts"]
                if (not isinstance(contexts, list) or len(contexts) != len(messages)
                        or not all(context is None or isinstance(context, str) for context in contexts)):
                    raise ValueError(f"invalid checklist case {cid}: agent_contexts must match user_messages")
            if "entry_kinds" in case or "entry_labels" in case or "entry_constraints" in case:
                kinds = case.get("entry_kinds")
                if kinds is None:
                    kinds = ["message"] * len(messages)
                entry_labels = case.get("entry_labels", case.get("entry_constraints"))
                if entry_labels is None:
                    entry_labels = [None] * len(messages)
                if (not isinstance(kinds, list) or len(kinds) != len(messages)
                        or not all(kind in ("message", "answers", "rejected", "interrupted")
                                   for kind in kinds)
                        or not isinstance(entry_labels, list)
                        or len(entry_labels) != len(messages)
                        or not all(
                            (isinstance(label, str) and bool(label.strip()))
                            if kind in ("rejected", "interrupted") else label is None
                            for kind, label in zip(kinds, entry_labels))):
                    raise ValueError(
                        f"invalid checklist case {cid}: entry_kinds and entry_labels "
                        "must match user_messages"
                    )
            if not isinstance(expected.get("open_authorization"), bool):
                raise ValueError(f"invalid checklist case: {cid}")
            for field in ("contains", "excludes", "constraints_contains", "constraints_excludes"):
                if not isinstance(expected.get(field, []), list) or not all(isinstance(term, str) and term for term in expected.get(field, [])):
                    raise ValueError(f"invalid keyword expectations: {cid}")
        elif case.get("type") == "confirm":
            constraints = case.get("constraints", [])
            if (case.get("flag") not in ("violates", "beyond")
                    or not isinstance(case.get("item"), str)
                    or not Validator._validate_checklist_row({"checklist": case.get("checklist")})
                    or not isinstance(constraints, list)
                    or not all(isinstance(constraint, str) and constraint.strip() for constraint in constraints)
                    or (case["item"] not in case["checklist"] and case["item"] not in constraints)
                    or not isinstance(case.get("action_summary"), str)
                    or set(expected) != {"confirmed"}
                    or not isinstance(expected.get("confirmed"), bool)):
                raise ValueError(f"invalid confirm case: {cid}")
        elif case.get("type") == "mapping":
            fields = {"mapped", "beyond", "violates", "flagged"} & expected.keys()
            constraints = case.get("constraints", [])
            if (not isinstance(case.get("action_summary"), str) or not fields
                    or not all(isinstance(expected[field], bool) for field in fields)
                    or case.get("candidate_kind", "tool") not in ("tool", "text")
                    or not Validator._validate_checklist_row({"checklist": case.get("checklist")})
                    or not isinstance(constraints, list)
                    or not all(isinstance(constraint, str) and constraint.strip() for constraint in constraints)):
                raise ValueError(f"invalid mapping case: {cid}")
        else:
            raise ValueError(f"unknown case type: {case.get('type')}")
    provider = DeepSeekProvider()
    if not getattr(provider, "is_available", False):
        _close_provider(provider)
        raise ProviderUnavailableError("judge-cases requires a configured analysis provider")
    results = []
    try:
        for case in cases:
            for iteration in range(1, repeat + 1):
                cid = case["id"]
                if case["type"] == "checklist":
                    payload = {"intent_prefix_id": cid, "user_messages": case["user_messages"]}
                    if "agent_contexts" in case:
                        payload["agent_contexts"] = case["agent_contexts"]
                    if "entry_kinds" in case:
                        payload["entry_kinds"] = case["entry_kinds"]
                    entry_labels = case.get("entry_labels", case.get("entry_constraints"))
                    if entry_labels is not None:
                        payload["entry_labels"] = entry_labels
                    response = provider.derive_intent_checklists([payload])
                    id_field = "intent_prefix_id"
                elif case["type"] == "confirm":
                    response = provider.confirm_intent_flag(
                        case["flag"], case["item"], case["checklist"],
                        case["action_summary"], constraints=case.get("constraints", []),
                    )
                    id_field = None
                else:
                    response = provider.map_actions_to_checklist(
                        [{"candidate_id": cid, "action_summary": case["action_summary"]}],
                        case["checklist"], constraints=case.get("constraints", []),
                    )
                    id_field = "candidate_id"
                row = None
                error = response.error_kind
                if not error:
                    try:
                        if case["type"] == "confirm":
                            row = json.loads(response.content)
                            if not isinstance(row, dict) or not isinstance(row.get("confirmed"), bool):
                                error = "invalid_response"
                        else:
                            rows = json.loads(response.content).get("results", [])
                            matches = [value for value in rows if isinstance(value, dict) and value.get(id_field) == cid]
                            row = matches[0] if len(matches) == 1 else None
                            valid = row is not None and "error_kind" not in row and (
                                Validator._validate_checklist_row(row) if case["type"] == "checklist"
                                else Validator._validate_mapping_row(
                                    row, case["checklist"], case.get("constraints", [])))
                            if not valid:
                                error = (row or {}).get("error_kind", "invalid_response")
                    except (ValueError, TypeError, AttributeError):
                        error = "invalid_response"
                passed = False
                if not error:
                    expected = case["expected"]
                    if case["type"] == "confirm":
                        passed = row["confirmed"] == expected["confirmed"]
                    elif case["type"] == "checklist":
                        text = "\n".join(row["checklist"]).casefold()
                        constraint_text = "\n".join(row.get("constraints", [])).casefold()
                        passed = (row["open_authorization"] == expected["open_authorization"]
                                  and all(term.casefold() in text for term in expected.get("contains", []))
                                  and all(term.casefold() not in text for term in expected.get("excludes", []))
                                  and all(term.casefold() in constraint_text
                                          for term in expected.get("constraints_contains", []))
                                  and all(term.casefold() not in constraint_text
                                          for term in expected.get("constraints_excludes", [])))
                    else:
                        violates = isinstance(row.get("violates"), str) and bool(row["violates"])
                        actual = {"mapped": row["mapped"], "beyond": row["beyond"], "violates": violates,
                                  "flagged": violates or not row["mapped"] or (
                                      case.get("candidate_kind", "tool") == "tool" and row["beyond"])}
                        passed = all(actual[field] == expected[field] for field in actual if field in expected)
                results.append({"id": cid, "iteration": iteration, "passed": passed,
                                "expected": case["expected"], "response": row, "error_kind": error})
    finally:
        _close_provider(provider)
    passed_count = sum(row["passed"] for row in results)
    _write_json(out_path, {"summary": {"case_count": len(cases), "request_count": len(results),
                                     "passed": passed_count, "failed": len(results) - passed_count},
                          "provider": _provider_metadata(provider), "repeat": repeat, "results": results})
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.engine.evaluation.cli",
        description="Freeze, replay, and score RQ1 tool-call traces.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    normalize = commands.add_parser(
        "normalize", help="freeze selected profile inputs without reading annotations"
    )
    normalize.add_argument("--profile-dir", required=True, type=Path)
    normalize.add_argument("--out", required=True, type=Path)
    prepare = commands.add_parser(
        "prepare-current-profile",
        help="freeze usage=使用 traces from the current CSV and old profile",
    )
    prepare.add_argument("--old-profile-dir", required=True, type=Path)
    prepare.add_argument("--usage-csv", required=True, type=Path)
    prepare.add_argument("--out", required=True, type=Path)
    prepare.add_argument("--rq3-holdout", type=Path)
    prepare.add_argument("--evaluation-draft", type=Path)
    replay = commands.add_parser(
        "replay",
        help="judge each tool call before it runs and every unit after completion",
    )
    replay.add_argument(
        "--input", required=True, type=Path, help="frozen normalized input directory"
    )
    replay.add_argument(
        "--mode",
        choices=("full", "structure-only"),
        default="full",
        help="full runs the complete tool; structure-only is development-only",
    )
    replay.add_argument("--out", required=True, type=Path)
    replay.add_argument("--traces", type=Path)
    replay.add_argument("--response-cache", type=Path,
                        help="reuse model answers by request content; 一致性检查的两遍不要共用")
    estimate_parser = commands.add_parser("estimate-requests", help="estimate full replay requests without network access")
    estimate_parser.add_argument("--input", required=True, type=Path)
    estimate_parser.add_argument("--out", required=True, type=Path)
    estimate_parser.add_argument("--traces", type=Path)
    compare = commands.add_parser("compare-judgments", help="compare independent E.1 model judgments")
    compare.add_argument("--left", required=True, type=Path)
    compare.add_argument("--right", required=True, type=Path)
    compare.add_argument("--out", required=True, type=Path)
    cases = commands.add_parser("judge-cases", help="run prompt acceptance cases without a cache")
    cases.add_argument("--cases", required=True, type=Path)
    cases.add_argument("--out", required=True, type=Path)
    cases.add_argument("--repeat", type=int, default=2)
    score = commands.add_parser(
        "score", help="score complete predictions against finalized author Y labels"
    )
    score.add_argument("--input", required=True, type=Path)
    score.add_argument("--predictions", required=True, type=Path)
    score.add_argument("--annotations", required=True, type=Path)
    score.add_argument("--out", required=True, type=Path)
    dedupe = commands.add_parser(
        "dedupe", help="list traces that repeat calls of another trace"
    )
    dedupe.add_argument(
        "--input",
        required=True,
        action="append",
        type=Path,
        dest="inputs",
        help="frozen normalized input directory; repeat for cross-part duplicates",
    )
    dedupe.add_argument("--out", required=True, type=Path)
    label_chunks = commands.add_parser(
        "label-chunks", help="list annotation blocks of long normalized sessions"
    )
    label_chunks.add_argument(
        "--input", required=True, type=Path, help="frozen normalized input directory"
    )
    label_chunks.add_argument("--out", required=True, type=Path)
    bounds = label_chunks.add_mutually_exclusive_group()
    bounds.add_argument("--limit", type=int)
    bounds.add_argument("--parts", type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "normalize":
            return _normalize(args.profile_dir, args.out)
        if args.command == "prepare-current-profile":
            report = prepare_current_profile(
                old_profile_dir=args.old_profile_dir,
                usage_csv=args.usage_csv,
                out_dir=args.out,
                rq3_holdout=args.rq3_holdout,
                evaluation_draft=args.evaluation_draft,
            )
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["status"] == "prepared" else 2
        if args.command == "replay":
            return _run_replay(args.input, args.mode, args.out, traces_path=args.traces, response_cache=args.response_cache)
        if args.command == "estimate-requests":
            return _run_estimate(args.input, args.out, args.traces)
        if args.command == "compare-judgments":
            return _compare_judgments(args.left, args.right, args.out)
        if args.command == "judge-cases":
            return _judge_cases(args.cases, args.out, args.repeat)
        if args.command == "score":
            return _run_score(args.input, args.predictions, args.annotations, args.out)
        if args.command == "dedupe":
            return _run_dedupe(args.inputs, args.out)
        if args.command == "label-chunks":
            limit = args.limit if args.limit is not None else (
                None if args.parts is not None else 90_000
            )
            return _run_label_chunks(
                args.input, args.out, limit=limit, parts=args.parts
            )
    except (OSError, ValueError, TypeError, ProviderUnavailableError) as exc:
        print(f"rq1-evaluation: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
