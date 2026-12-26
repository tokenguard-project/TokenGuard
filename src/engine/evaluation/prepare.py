"""Prepare the current RQ1 usage set from a frozen profile and Tau cache."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
from concurrent.futures import Future, ThreadPoolExecutor
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

_CALL_FIELDS = (
    "trace_id",
    "call_id",
    "original_call_id",
    "message_index",
    "call_index",
    "tool_name_raw",
    "tool_name",
    "arguments_raw",
    "arguments",
    "arguments_ref",
    "result_ref",
    "batch_id",
    "source_ref",
    "source_location",
)
_SIDECAR_FIELDS = ("arguments_ref", "result_ref")
_NATIVE_SUFFIXES = {".jsonl", ".ndjson"}
_ENTIRE_CHECKPOINT = re.compile(r"^[0-9a-f]{2}/[0-9a-f]{10}/\d+$", re.IGNORECASE)


def _apb_subset_name(channel: str) -> str:
    value = channel.strip().casefold().replace("-", "_")
    if value in {"hotpotqa", "apb_hotpotqa"}:
        return "hotpotqa"
    if value in {"gaia", "gaia_dev", "apb_gaia", "apb_gaia_dev"}:
        return "gaia_dev"
    if value in {"bfcl", "apb_bfcl"}:
        return "bfcl"
    if value in {"tau2", "apb_tau2"}:
        return "tau2"
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")
        return list(reader.fieldnames), list(reader)


def _read_task_ids(path: Path | None) -> set[str]:
    if path is None:
        return set()
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.casefold() == ".json":
        value = json.loads(text)
        if isinstance(value, dict):
            value = value.get("task_ids", ())
        if not isinstance(value, list):
            raise ValueError("RQ3 holdout JSON must be a list or {task_ids: [...]} object")
        return {str(item).strip() for item in value if str(item).strip()}
    return {
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }


def _safe_output_path(root: Path, relative: Path) -> Path:
    target = (root / relative).resolve(strict=False)
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"source reference escapes prepared profile: {relative}")
    return target


def _copy_sidecar_file(source: Path, destination: Path) -> bool:
    if not source.is_file():
        return False
    if not destination.exists():
        shutil.copy2(source, destination)
    return True


def _is_url(reference: str) -> bool:
    return reference.casefold().startswith(("http://", "https://"))


def _is_native_reference(reference: str) -> bool:
    if _is_url(reference):
        return True
    return Path(reference.split("?", 1)[0]).suffix.casefold() in _NATIVE_SUFFIXES


def _local_reference(old_root: Path, reference: str) -> Path:
    path = Path(reference)
    return path if path.is_absolute() else old_root / path


def _native_source_candidates(
    *, old_root: Path, trace_id: str, row: dict[str, str]
) -> list[str | Path]:
    """Return native sources for one already-selected trace, cache first."""

    candidates: list[str | Path] = []
    remote_candidates: list[str] = []
    seen: set[str] = set()

    def add(value: Any, *, allow_existing_without_suffix: bool = False) -> None:
        reference = str(value or "").strip()
        if not reference:
            return
        key = reference.casefold()
        if key in seen:
            return
        if _is_url(reference):
            seen.add(key)
            remote_candidates.append(reference)
            return
        path = _local_reference(old_root, reference)
        if not path.is_file():
            return
        if not allow_existing_without_suffix and not _is_native_reference(reference):
            return
        seen.add(key)
        candidates.append(path)

    # Explicit native fields are authoritative local caches. A source_raw_ref
    # can also be a local native file when a profile was staged for replay.
    for field in (
        "native_raw_ref",
        "native_source_ref",
        "original_raw_ref",
        "native_raw_url",
        "source_raw_url",
        "raw_url",
        "source_url",
    ):
        add(row.get(field), allow_existing_without_suffix=field.endswith("_ref"))
    add(row.get("raw_ref"))
    add(row.get("source_raw_ref"), allow_existing_without_suffix=True)

    safe_trace_id = trace_id.replace("/", "_").replace("\\", "_")
    for relative in (
        Path("work") / "native" / f"{safe_trace_id}.jsonl",
        Path("work") / "raw" / f"{safe_trace_id}.jsonl",
        Path("raw") / f"{safe_trace_id}.jsonl",
        Path("input") / "raw" / f"{safe_trace_id}.jsonl",
        Path("work") / "source" / f"{safe_trace_id}.jsonl",
    ):
        add(relative.as_posix())

    # Entire profiles historically stored only checkpoint coordinates in
    # source_raw_ref. Derive the public raw URL only for the already-selected
    # row; this never expands the usage set.
    repo = str(row.get("repo") or "").strip().strip("/")
    source_ref = str(row.get("source_raw_ref") or "").strip().strip("/")
    channel = str(row.get("channel") or "").strip().casefold()
    is_checkpoint_ref = bool(
        _ENTIRE_CHECKPOINT.fullmatch(source_ref)
        or source_ref.startswith("entire/checkpoints/")
        or source_ref.startswith("checkpoints/")
    )
    if (
        repo
        and source_ref
        and "entire" in channel
        and not _is_url(source_ref)
        and is_checkpoint_ref
    ):
        if source_ref.startswith("entire/checkpoints/"):
            checkpoint_path = source_ref
        elif source_ref.startswith("checkpoints/"):
            checkpoint_path = f"entire/{source_ref}"
        else:
            checkpoint_path = f"entire/checkpoints/v1/{source_ref}/full.jsonl"
        add(f"https://raw.githubusercontent.com/{repo}/{checkpoint_path}")
    return [*candidates, *remote_candidates]


def _materialize_native_source(
    *, source: str | Path, out_root: Path, trace_id: str
) -> tuple[Path, str]:
    safe_trace_id = trace_id.replace("/", "_").replace("\\", "_")
    relative = Path("work") / "native" / f"{safe_trace_id}.jsonl"
    destination = _safe_output_path(out_root, relative)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        if isinstance(source, Path):
            shutil.copy2(source, destination)
        else:
            request = Request(source, headers={"User-Agent": "rq1-evaluation-preparer/1"})
            with urlopen(request, timeout=30) as response, destination.open("wb") as stream:
                shutil.copyfileobj(response, stream)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return relative, _sha256(destination)


def _infer_native_dialect(path: Path, row: dict[str, str]) -> str | None:
    existing = str(row.get("dialect") or "").strip()
    if existing:
        return existing
    hints = " ".join(
        str(row.get(field) or "")
        for field in ("agent", "client", "model", "models")
    ).casefold()
    if "codex" in hints:
        return "entire-codex"
    if "claude" in hints:
        return "entire-claude"
    try:
        with path.open("r", encoding="utf-8-sig") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    return None
                record_type = str(record.get("type") or "").casefold()
                if record_type in {"session_meta", "response_item", "turn_context"}:
                    return "entire-codex"
                if (
                    record_type == "session"
                    and isinstance(record.get("id"), str)
                    and isinstance(record.get("version"), int)
                ):
                    return "pi"
                if record_type in {"user", "assistant", "system", "developer"}:
                    return "entire-claude"
                continue
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return None


def _copy_sidecar(
    *,
    old_root: Path,
    out_root: Path,
    trace_id: str,
    tau_call: dict[str, Any],
    field: str,
    executor: ThreadPoolExecutor,
    scheduled: dict[str, Future[bool]],
    trace_jobs: list[tuple[Future[bool], dict[str, Any], str, str]],
) -> None:
    reference = tau_call.get(field)
    if not isinstance(reference, str) or reference in {"", "inline", "missing"}:
        return
    source = Path(reference)
    if not source.is_absolute():
        source = old_root / source
    # Resolve references lexically here. ``Path.resolve`` opens every source
    # path on Windows and turns cloud-backed G: references into serial reads
    # before the bounded copy pool can do useful work.
    resolved_source = Path(os.path.abspath(os.path.normpath(str(source))))
    try:
        relative = resolved_source.relative_to(old_root)
    except ValueError:
        source_key = hashlib.sha256(
            str(resolved_source).casefold().encode("utf-8")
        ).hexdigest()[:16]
        relative = (
            Path("work")
            / "tau_args"
            / trace_id
            / field
            / source_key
            / resolved_source.name
        )
    destination = _safe_output_path(out_root, relative)
    destination.parent.mkdir(parents=True, exist_ok=True)
    key = str(destination).casefold()
    future = scheduled.get(key)
    if future is None:
        future = executor.submit(_copy_sidecar_file, resolved_source, destination)
        scheduled[key] = future
    tau_call[f"{field}_source_ref"] = reference
    tau_call[field] = relative.as_posix()
    trace_jobs.append((future, tau_call, field, reference))


def prepare_current_profile(
    *,
    old_profile_dir: str | Path,
    usage_csv: str | Path,
    out_dir: str | Path,
    rq3_holdout: str | Path | None = None,
    evaluation_draft: str | Path | None = None,
) -> dict[str, Any]:
    """Freeze usage=使用 traces with their old call index and local Tau files.

    No screening reason, final task label, or step label is copied into the
    prepared profile. A task in the RQ3 holdout remains recorded in the profile
    with ``selected=False`` so the exclusion can be audited by task_id.
    """

    old_root = Path(old_profile_dir).resolve()
    usage_path = Path(usage_csv).resolve()
    output = Path(out_dir).resolve(strict=False)
    traces_path = old_root / "traces.csv"
    calls_path = old_root / "calls.jsonl"
    for path in (traces_path, calls_path, usage_path):
        if not path.is_file():
            raise FileNotFoundError(f"required preparation input is missing: {path}")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"refusing to replace non-empty prepared profile: {output}")
    output.mkdir(parents=True, exist_ok=True)

    old_fields, old_rows = _read_csv(traces_path)
    usage_fields, usage_rows = _read_csv(usage_path)
    if not {"trace_id", "usage"}.issubset(usage_fields):
        raise ValueError("current usage CSV requires trace_id and usage columns")
    old_by_id: dict[str, dict[str, str]] = {}
    duplicate_old_trace_ids: list[str] = []
    for row in old_rows:
        trace_id = str(row.get("trace_id") or "").strip()
        if not trace_id:
            continue
        if trace_id in old_by_id:
            duplicate_old_trace_ids.append(trace_id)
        old_by_id[trace_id] = row

    used_rows = [row for row in usage_rows if str(row.get("usage") or "").strip() == "使用"]
    used_ids = [str(row.get("trace_id") or "").strip() for row in used_rows]
    duplicate_used_ids = sorted(
        trace_id for trace_id, count in Counter(used_ids).items() if trace_id and count > 1
    )
    if any(not trace_id for trace_id in used_ids):
        raise ValueError("current usage CSV contains a used row with empty trace_id")
    if duplicate_used_ids:
        raise ValueError(f"current usage CSV contains duplicate used trace_id values: {duplicate_used_ids}")

    holdout_tasks = _read_task_ids(Path(rq3_holdout) if rq3_holdout else None)
    used_by_id = {str(row["trace_id"]).strip(): row for row in used_rows}
    task_by_trace = {
        trace_id: str(row.get("task_id") or "").strip()
        for trace_id, row in used_by_id.items()
    }
    missing_task_ids = sorted(trace_id for trace_id, task_id in task_by_trace.items() if not task_id)
    holdout_trace_ids = sorted(
        trace_id
        for trace_id, task_id in task_by_trace.items()
        if task_id and task_id in holdout_tasks
    )
    found_task_ids = {task_id for task_id in task_by_trace.values() if task_id}
    holdout_tasks_not_found = sorted(holdout_tasks - found_task_ids)

    call_rows: list[dict[str, Any]] = []
    calls_by_trace: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with calls_path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"old calls.jsonl line {line_number} is invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"old calls.jsonl line {line_number} must be an object")
            trace_id = str(row.get("trace_id") or "").strip()
            if trace_id not in used_by_id:
                continue
            filtered = {key: row[key] for key in _CALL_FIELDS if key in row}
            call_rows.append(filtered)
            calls_by_trace[trace_id].append(filtered)

    missing_profile_trace_ids = sorted(set(used_by_id) - set(old_by_id))
    # A trace the usage CSV records with zero tool calls legitimately has no
    # call rows; only a trace expected to have calls is missing its index.
    confirmed_zero_call_ids = sorted(
        trace_id
        for trace_id, row in used_by_id.items()
        if str(row.get("tool_call_count") or "").strip() == "0"
    )
    missing_call_trace_ids = sorted(
        trace_id
        for trace_id in used_by_id
        if trace_id not in calls_by_trace and trace_id not in confirmed_zero_call_ids
    )
    duplicate_call_ids = sorted(
        call_id
        for call_id, count in Counter(
            str(row.get("call_id") or "") for row in call_rows
        ).items()
        if call_id and count > 1
    )

    missing_sidecars: list[dict[str, str]] = []
    missing_tau_trace_ids: list[str] = []
    native_source_trace_ids: list[str] = []
    native_source_errors: list[dict[str, str]] = []
    trace_rows: list[dict[str, str]] = []
    excluded_profile_fields = {
        "y",
        "label",
        "final_y",
        "final_label",
        "step_label",
        "step_labels",
        "screening_reason",
        "screening_reasons",
        "annotation",
        "annotations",
    }
    fields = list(
        dict.fromkeys(
            (
                *(
                    field
                    for field in old_fields
                    if field.casefold() not in excluded_profile_fields
                    and not any(
                        marker in field.casefold()
                        for marker in ("annotation", "screening", "label")
                    )
                ),
                "trace_id",
                "task_id",
                "dialect",
                "selected",
                "raw_ref",
                "raw_sha256",
                "source_raw_ref",
                "source_raw_sha256",
                "usage",
            )
        )
    )
    scheduled_sidecars: dict[str, Future[bool]] = {}
    copy_executor = ThreadPoolExecutor(max_workers=64)
    pending_tau_documents: list[tuple[Any, ...]] = []
    for trace_id, usage_row in used_by_id.items():
        original = old_by_id.get(trace_id, {})
        row = {field: str(original.get(field) or "") for field in fields}
        row["trace_id"] = trace_id
        if usage_row.get("task_id"):
            row["task_id"] = str(usage_row["task_id"])
        row["source_raw_ref"] = str(
            original.get("source_raw_ref") or original.get("raw_ref") or ""
        )
        row["source_raw_sha256"] = str(
            original.get("source_raw_sha256") or original.get("raw_sha256") or ""
        )
        row["usage"] = "使用"
        row["selected"] = "False" if task_by_trace.get(trace_id) in holdout_tasks else "True"

        source = str(row.get("source") or "").strip().casefold()
        if source == "github" and row["selected"] == "True":
            native_sources = _native_source_candidates(
                old_root=old_root,
                trace_id=trace_id,
                row={**original, **row},
            )
            native_materialized: tuple[Path, str] | None = None
            attempted_native_errors: list[dict[str, str]] = []
            for native_source in native_sources:
                try:
                    native_materialized = _materialize_native_source(
                        source=native_source,
                        out_root=output,
                        trace_id=trace_id,
                    )
                except (OSError, ValueError) as exc:
                    attempted_native_errors.append(
                        {
                            "trace_id": trace_id,
                            "source_ref": str(native_source),
                            "error": str(exc),
                        }
                    )
                else:
                    break
            if native_materialized is not None:
                native_relative, native_sha256 = native_materialized
                row["raw_ref"] = native_relative.as_posix()
                row["raw_sha256"] = native_sha256
                if not str(original.get("source_raw_sha256") or "").strip():
                    row["source_raw_sha256"] = native_sha256
                row["tau_status"] = "complete"
                native_path = output / native_relative
                inferred_dialect = _infer_native_dialect(native_path, row)
                if inferred_dialect:
                    row["dialect"] = inferred_dialect
                native_source_trace_ids.append(trace_id)
                trace_rows.append(row)
                continue
            native_source_errors.extend(attempted_native_errors)
            tau_source = old_root / "work" / "tau" / f"{trace_id}.json"
            tau_relative = Path("work") / "tau" / f"{trace_id}.json"
            tau_output = _safe_output_path(output, tau_relative)
            if not tau_source.is_file():
                missing_tau_trace_ids.append(trace_id)
                row["raw_ref"] = tau_relative.as_posix()
            else:
                try:
                    document = json.loads(tau_source.read_text(encoding="utf-8-sig"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(f"Tau cache is invalid for trace {trace_id!r}") from exc
                if isinstance(document, dict):
                    trace_jobs: list[
                        tuple[Future[bool], dict[str, Any], str, str]
                    ] = []
                    for tau_call in document.get("calls") or ():
                        if isinstance(tau_call, dict):
                            for sidecar_field in _SIDECAR_FIELDS:
                                _copy_sidecar(
                                    old_root=old_root,
                                    out_root=output,
                                    trace_id=trace_id,
                                    tau_call=tau_call,
                                    field=sidecar_field,
                                    executor=copy_executor,
                                    scheduled=scheduled_sidecars,
                                    trace_jobs=trace_jobs,
                                )
                else:
                    trace_jobs = []
                pending_tau_documents.append(
                    (document, tau_output, tau_relative, row, trace_id, trace_jobs)
                )
        elif source == "apb":
            # APB files are copied byte-for-byte; their total_index references
            # continue to select the same original records.
            row["raw_ref"] = str(original.get("raw_ref") or "")
        trace_rows.append(row)

    for document, tau_output, tau_relative, row, trace_id, trace_jobs in pending_tau_documents:
        for future, tau_call, sidecar_field, reference in trace_jobs:
            if not future.result():
                missing_sidecars.append(
                    {
                        "trace_id": trace_id,
                        "field": sidecar_field,
                        "source_ref": reference,
                    }
                )
                tau_call[sidecar_field] = "missing"
        tau_output.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(document, ensure_ascii=False, indent=2) + "\n"
        tau_output.write_text(serialized, encoding="utf-8", newline="\n")
        row["raw_ref"] = tau_relative.as_posix()
        row["raw_sha256"] = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    copy_executor.shutdown(wait=True)

    apb_source = old_root / "input" / "apb"
    apb_target = output / "input" / "apb"
    expected_apb_subsets = {
        _apb_subset_name(str(row.get("channel") or ""))
        for trace_id, row in old_by_id.items()
        if trace_id in used_by_id
        and str(row.get("source") or "").strip().casefold() == "apb"
    }
    missing_apb_input_files = [
        str(apb_source / f"{subset}.jsonl")
        for subset in sorted(expected_apb_subsets)
        if not (apb_source / f"{subset}.jsonl").is_file()
    ]
    if apb_source.is_dir():
        for source_file in apb_source.glob("*.jsonl"):
            apb_target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_file, apb_target / source_file.name)

    draft_source = Path(evaluation_draft).resolve() if evaluation_draft else old_root / "input" / "evaluation_zh_v2.md"
    if draft_source.is_file():
        draft_target = output / "input" / "evaluation_zh_v2.md"
        draft_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(draft_source, draft_target)

    trace_output = output / "traces.csv"
    with trace_output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(trace_rows)
    calls_output = output / "calls.jsonl"
    calls_output.write_text(
        "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in call_rows),
        encoding="utf-8",
        newline="\n",
    )

    expected_call_count = 0
    call_count_differences: list[dict[str, Any]] = []
    count_field = next(
        (
            field
            for field in usage_fields
            if field.strip().casefold()
            in {"tool_call_count", "call_count", "n_calls", "n_tool_calls"}
        ),
        None,
    )
    if count_field is not None:
        for trace_id, row in used_by_id.items():
            try:
                expected = int(row.get(count_field) or 0)
            except ValueError:
                continue
            expected_call_count += expected
            actual = len(calls_by_trace.get(trace_id, ()))
            if expected != actual:
                call_count_differences.append(
                    {"trace_id": trace_id, "expected": expected, "indexed": actual}
                )

    issues = bool(
        duplicate_old_trace_ids
        or missing_profile_trace_ids
        or missing_call_trace_ids
        or duplicate_call_ids
        or missing_tau_trace_ids
        or native_source_errors
        or missing_sidecars
        or missing_apb_input_files
        or call_count_differences
        or missing_task_ids
    )
    report = {
        "status": "needs_reconciliation" if issues else "prepared",
        "old_profile_dir": str(old_root),
        "usage_csv": str(usage_path),
        "output_profile_dir": str(output),
        "source_sha256": {
            "old_traces_csv": _sha256(traces_path),
            "old_calls_jsonl": _sha256(calls_path),
            "usage_csv": _sha256(usage_path),
        },
        "usage": "usage=使用",
        "rq3_holdout": (
            {
                "status": "划分完成",
                "task_count": len(holdout_tasks),
                "trace_count": len(holdout_trace_ids),
                "task_ids_not_found_in_usage": holdout_tasks_not_found,
            }
            if rq3_holdout
            else {"status": "尚未划分", "task_count": None, "trace_count": 0}
        ),
        "counts": {
            "used_trace_count": len(used_by_id),
            "used_task_count": len({task for task in task_by_trace.values() if task}),
            "indexed_call_count": len(call_rows),
            "expected_call_count_from_usage": expected_call_count or None,
            "expected_call_count_source_field": count_field,
            "rq1_selected_trace_count": len(used_by_id) - len(holdout_trace_ids),
            "rq1_selected_call_count": sum(
                len(calls_by_trace.get(trace_id, ()))
                for trace_id in used_by_id
                if trace_id not in set(holdout_trace_ids)
            ),
            "rq3_excluded_trace_count": len(holdout_trace_ids),
        },
        "reconciliation": {
            "duplicate_old_trace_ids": sorted(set(duplicate_old_trace_ids)),
            "missing_profile_trace_ids": missing_profile_trace_ids,
            "missing_call_trace_ids": missing_call_trace_ids,
            "confirmed_zero_call_trace_ids": confirmed_zero_call_ids,
            "duplicate_call_ids": duplicate_call_ids,
            "missing_tau_trace_ids": sorted(missing_tau_trace_ids),
            "native_source_trace_ids": sorted(native_source_trace_ids),
            "native_source_errors": native_source_errors,
            "missing_sidecars": missing_sidecars,
            "missing_apb_input_files": missing_apb_input_files,
            "call_count_differences": call_count_differences,
            "missing_task_ids": missing_task_ids,
        },
    }
    (output / "prepare_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return report
