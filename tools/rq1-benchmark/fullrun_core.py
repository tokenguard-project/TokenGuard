"""Shared validation helpers for the RQ1 v2 whole-benchmark runner.

The module deliberately works only with paths, hashes, counts and status rows;
it never prints or rewrites benchmark text payloads.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def sha256_file(path: str | Path) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def index_entry_digest(entry: dict) -> str:
    """Stable digest of the replay-relevant bytes of one accepted index entry.

    Paths are deliberately excluded so copying the normalized group elsewhere
    does not invalidate an otherwise identical input; the raw capture digest and
    the exact event/call/metadata ranges still bind the entry to its bytes.
    """
    payload = {key: entry.get(key) for key in
               ("events", "call_map", "metadata", "raw_sha256", "segments", "harness", "part", "status")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def source_digest(root: str | Path) -> str:
    """Digest of every ``src/**/*.py`` file, matching final-1127 run_structure."""
    root = Path(root)
    rows = [(path.relative_to(root).as_posix(), sha256_file(path))
            for path in sorted((root / "src").rglob("*.py"))]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def runner_digest(*paths: str | Path) -> str:
    """Digest of the orchestrator/worker files that produced a shard."""
    rows = [(Path(path).name, sha256_file(path)) for path in paths if Path(path).exists()]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def read_tsv(path: str | Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def canonical_harness(name: str | None) -> str:
    value = (name or "").strip()
    low = value.casefold()
    if "copilot" in low:
        return "Copilot"
    if "cursor" in low:
        return "Cursor"
    return value


def part_group(part: str | None) -> str:
    value = (part or "").strip()
    if value in {"原有", "国产", "找补", "范围外", "无键"}:
        return value
    return "八批"


def inspect_release(release: str | Path) -> dict:
    release = Path(release)
    manifest_path = release / "manifest.tsv"
    labels_path = release / "labels.tsv"
    manifest = read_tsv(manifest_path)
    labels = read_tsv(labels_path)
    in_scope = [row for row in manifest if row.get("in_scope") == "1"]
    parts = Counter(part_group(row.get("part")) for row in in_scope)
    harness = Counter(canonical_harness(row.get("harness")) for row in in_scope)
    return {
        "manifest": str(manifest_path),
        "labels": str(labels_path),
        "manifest_sha256": sha256_file(manifest_path),
        "labels_sha256": sha256_file(labels_path),
        "manifest_rows": len(manifest),
        "label_rows": len(labels),
        "uid_duplicates": len(labels) - len({row.get("uid") for row in labels}),
        "in_scope_segments": len({(row.get("trace_id"), row.get("segment")) for row in in_scope}),
        "in_scope_trace_ids": len({row.get("trace_id") for row in in_scope}),
        "part_coverage": dict(parts),
        "harness_coverage": dict(harness),
        "families": dict(Counter(row.get("family") for row in labels)),
        "manifest_keys": {(row.get("trace_id"), row.get("segment")): row for row in manifest},
    }


def _segment_key(row: dict) -> tuple[str, str]:
    return (str(row.get("trace_id") or ""), str(row.get("segment") or ""))


def validate_inputs_accepted(path: str | Path, release: str | Path) -> dict:
    """Validate the coordinator-approved input index before any expensive run.

    Every in-scope manifest segment must be explicitly accounted for.  A row
    with status ``ready`` is runnable; every other status is a documented
    blocker and must carry a reason.  This function raises only for unsafe or
    incomplete accounting, not for legitimate missing source material.
    """
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != "inputs-accepted/v1":
        raise ValueError("inputs-accepted schema_version must be inputs-accepted/v1")
    release_info = inspect_release(release)
    release_spec = data.get("release") or {}
    for key, actual in (("manifest", release_info["manifest_sha256"]), ("labels", release_info["labels_sha256"])):
        spec_path = Path(release_spec.get(key) or "")
        if not spec_path.exists():
            raise ValueError(f"accepted {key} path does not exist")
        if sha256_file(spec_path) != actual:
            raise ValueError(f"accepted {key} hash differs from release")
    index_spec = data.get("input_index") or {}
    index_path = Path(index_spec.get("path") or "")
    if not index_path.exists():
        raise ValueError("accepted input_index path does not exist")
    if index_spec.get("format") != "json-index/v1":
        raise ValueError("accepted input_index format must be json-index/v1")
    if index_spec.get("sha256") and index_spec["sha256"] != sha256_file(index_path):
        raise ValueError("accepted input_index sha256 mismatch")

    rows = data.get("segments")
    if not isinstance(rows, list):
        raise ValueError("inputs-accepted segments must be a list")
    seen = Counter(_segment_key(row) for row in rows)
    duplicates = sorted(key for key, count in seen.items() if count > 1)
    if duplicates:
        raise ValueError(f"duplicate segment rows: {len(duplicates)}")
    by_key = {_segment_key(row): row for row in rows}
    required = {key for key, row in release_info["manifest_keys"].items() if row.get("in_scope") == "1"}
    missing = sorted(required - set(by_key))
    if missing:
        raise ValueError(f"undocumented in-scope segments: {len(missing)}")

    ready, blocked, outside = [], [], []
    problems = []
    for key in sorted(required):
        row = by_key[key]
        status = str(row.get("status") or "")
        if status == "ready":
            if not row.get("index_key") or not row.get("input_fingerprint"):
                problems.append({"trace_id": key[0], "segment": key[1], "reason": "ready row lacks index_key/input_fingerprint"})
            ready.append(key)
        else:
            if not row.get("reason"):
                problems.append({"trace_id": key[0], "segment": key[1], "reason": "blocked row lacks reason"})
            blocked.append(key)
    for key, row in by_key.items():
        if key not in required:
            outside.append(key)
    if problems:
        raise ValueError(f"invalid segment rows: {len(problems)}")
    coverage = {
        "in_scope_segments": len(required),
        "ready": len(ready),
        "blocked": len(blocked),
        "missing": 0,
        "out_of_scope_rows": len(outside),
        "blocked_reasons": dict(Counter(str(by_key[key].get("status") or "unknown") for key in blocked)),
    }
    return {
        "ok": True,
        "can_run": bool(ready),
        "path": str(path),
        "input_index": str(index_path),
        "input_index_sha256": sha256_file(index_path),
        "source_code": data.get("source_code") or {},
        "coverage": coverage,
        "ready_segments": [{"trace_id": key[0], "segment": key[1], "index_key": by_key[key].get("index_key", key[0])} for key in ready],
        "blocked_segments": [{"trace_id": key[0], "segment": key[1], "status": by_key[key].get("status", ""), "reason": by_key[key].get("reason", "")} for key in blocked],
    }


def summarize_completion(rows: list[dict[str, str]]) -> dict[str, int]:
    """Count completion rows without collapsing distinct failure causes."""
    summary = Counter()
    not_run = {"missing", "failed", "skipped", "未跑", "未完成", "not_run"}
    for row in rows:
        status = str(row.get("status") or "done")
        if row.get("uid"):
            summary["uid_reason_rows"] += 1
        if status == "done":
            try:
                hits = int(row.get("hits") or 0)
            except ValueError:
                hits = 0
            summary["completed-with-hit" if hits > 0 else "completed-zero-hit"] += 1
        elif status == "no_case":
            summary["no_case"] += 1
        elif status in {"parse_failed", "missing_answer"}:
            summary[status] += 1
        elif status in not_run:
            summary["not_run"] += 1
        else:
            summary[status] += 1
    return dict(summary)
