#!/usr/bin/env python3
"""Freeze the WildClawBench source revision and manage selected downloads.

Phase-1 pilot tooling: pins one dataset revision, records a full remote file
listing, downloads only directory material plus explicitly selected session
files, and verifies file identity by SHA-256. Downloads never exceed the
frozen byte budget and never leave the allowlisted repo-relative paths.

CLI:
    inventory.py freeze --out DIR [--repo REPO_ID] [--max-bytes N]
    inventory.py fetch --data DIR --group schema_probe|all_selected [--sample P]
    inventory.py verify --data DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ID = "internlm/WildClawBench-Trajectories"
DEFAULT_MAX_BYTES = 2 * 1024**3  # 2 GiB
SOURCE_SCHEMA_VERSION = 1
CATALOG_COLUMNS = ["task_id", "model_name", "task_category"]

_DOC_SUFFIXES = ("readme", "license", "copying")


class InventoryError(Exception):
    """Any source-freezing contract violation."""


class PathRejected(InventoryError):
    """A requested download path is outside the frozen allowlist."""


class CatalogError(InventoryError):
    """The parquet does not expose the directory columns the data card claims."""


class MappingRejected(InventoryError):
    """A claimed session-dir -> model mapping is not backed by a probe header."""


# --- Hub access (tests monkeypatch these three functions) -------------------


def resolve_revision(repo_id: str) -> str:
    from huggingface_hub import HfApi

    info = HfApi().repo_info(repo_id, revision="main", repo_type="dataset")
    sha = getattr(info, "sha", None)
    if not sha:
        raise InventoryError(f"hub did not return a commit sha for {repo_id}@main")
    return sha


def list_tree(repo_id: str, revision: str) -> list[dict]:
    from huggingface_hub import HfApi

    entries = []
    for item in HfApi().list_repo_tree(
        repo_id, revision=revision, repo_type="dataset", recursive=True, expand=True
    ):
        if getattr(item, "blob_id", None) is None:
            continue  # RepoFolder: directories carry no downloadable bytes
        lfs = getattr(item, "lfs", None)
        if lfs is not None and getattr(lfs, "sha256", None):
            object_id, kind = lfs.sha256, "lfs_sha256"
        else:
            object_id, kind = item.blob_id, "git_blob_sha1"
        entries.append(
            {
                "path": item.path,
                "size": getattr(item, "size", None),
                "object_id": object_id,
                "object_id_kind": kind,
            }
        )
    return entries


def download_file(repo_id: str, revision: str, path: str, dest: str) -> None:
    from huggingface_hub import hf_hub_download

    cached = hf_hub_download(
        repo_id=repo_id, repo_type="dataset", revision=revision, filename=path
    )
    shutil.copyfile(cached, dest)


# --- small helpers -----------------------------------------------------------


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _safe_rel_path(path: str) -> bool:
    if not path or "\\" in path:
        return False
    if path.startswith("/") or re.match(r"^[A-Za-z]:", path):
        return False
    parts = path.split("/")
    return all(part not in ("..", ".") for part in parts) and "" not in parts


def _environment() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    env = {"python": platform.python_version()}
    for dist in ("duckdb", "huggingface_hub", "pytest"):
        try:
            env[dist] = version(dist)
        except PackageNotFoundError:
            env[dist] = None
    return env


def _git_head() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _download_fn(hub):
    if hub is None:
        return download_file
    return hub.download_file


# --- core placement with resume/verify/budget --------------------------------


def _place_file(
    repo_id: str,
    revision: str,
    path: str,
    row: dict,
    raw_root: Path,
    download_fn,
    budget_remaining: int | None,
) -> tuple[str, int]:
    """Ensure raw/<path> holds a verified copy. Returns (status, new_bytes).

    Status is one of: reused, downloaded, redownloaded, unknown_size,
    budget_exceeded, failed.
    """
    dest = raw_root / path
    if dest.exists():
        actual = _sha256_file(dest)
        if row.get("sha256") == actual:
            row["status"] = "reused"
            return "reused", 0
        # Corrupted or unrecorded local copy: fall through to a fresh download.
    size = row.get("size")
    if size is None:
        row["status"] = "unknown_size"
        return "unknown_size", 0
    if budget_remaining is not None and size > budget_remaining:
        row["status"] = "budget_exceeded"
        return "budget_exceeded", 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    previous_sha = row.get("sha256")
    try:
        download_fn(repo_id, revision, path, str(tmp))
        sha = _sha256_file(tmp)
        actual_size = tmp.stat().st_size
        if previous_sha is not None and previous_sha != sha:
            # Remote content for the pinned revision differs from what we
            # recorded earlier: keep the fresh copy but flag the drift.
            row["hash_drift"] = True
        tmp.replace(dest)
    except Exception as exc:  # noqa: BLE001 - download failures stay explicit
        if tmp.exists():
            tmp.unlink()
        row["status"] = "failed"
        row["error"] = repr(exc)
        return "failed", 0
    row["sha256"] = sha
    row["bytes"] = actual_size
    row["downloaded_at"] = _utcnow()
    row["status"] = "redownloaded" if previous_sha is not None else "downloaded"
    return row["status"], actual_size


def _finalize_inventory(out_dir: Path, rows: dict[str, dict]) -> None:
    _write_jsonl(out_dir / "inventory.jsonl", [rows[p] for p in sorted(rows)])


# --- catalog projection -------------------------------------------------------


def _build_catalog(parquet_abs: Path, entries: list[dict], catalog_path: Path):
    import duckdb

    con = duckdb.connect()
    try:
        described = con.execute(
            "DESCRIBE SELECT * FROM read_parquet(?)", [str(parquet_abs)]
        ).fetchall()
        observed = [r[0] for r in described]
        missing = [c for c in CATALOG_COLUMNS if c not in observed]
        if missing:
            raise CatalogError(
                f"parquet lacks required directory columns {missing}; observed={observed}"
            )
        quoted = ", ".join(f'"{c}"' for c in CATALOG_COLUMNS)
        distinct = con.execute(
            f"SELECT DISTINCT {quoted} FROM read_parquet(?) ORDER BY {quoted}",
            [str(parquet_abs)],
        ).fetchall()
    finally:
        con.close()

    session_files = {
        e["path"]
        for e in entries
        if e["path"].startswith("sessions/") and e["path"].endswith(".jsonl")
    }
    session_dirs = sorted({p.split("/")[1] for p in session_files if p.count("/") >= 2})
    display_names = {r[1] for r in distinct}
    claimed_dirs = {d for d in session_dirs if d in display_names}

    rows = []
    referenced = set()
    for task_id, model, category in distinct:
        base = {
            "task_id": task_id,
            "model": model,
            "category": category,
            "source_path": None,
            "status": "unresolved",
            "reason": None,
            "candidates": [],
        }
        if task_id is None or model is None:
            base["reason"] = "null_task_or_model"
            rows.append(base)
            continue
        exact = f"sessions/{model}/{task_id}.jsonl"
        if exact in session_files:
            base["source_path"] = exact
            base["status"] = "resolved"
            referenced.add(exact)
        else:
            candidates = sorted(
                d
                for d in session_dirs
                if d not in claimed_dirs
                and f"sessions/{d}/{task_id}.jsonl" in session_files
            )
            base["reason"] = "no_session_dir_exact_match"
            base["candidates"] = candidates
            referenced.update(f"sessions/{d}/{task_id}.jsonl" for d in candidates)
        rows.append(base)
    _write_jsonl(catalog_path, rows)
    return rows, session_files - referenced


# --- public API ----------------------------------------------------------------


def freeze_source(repo_id: str, out_dir, max_bytes: int, hub=None) -> dict:
    """Pin the dataset revision, download directory material, build catalog."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolve = hub.resolve_revision if hub is not None else resolve_revision
    tree = hub.list_tree if hub is not None else list_tree

    revision = resolve(repo_id)
    source_path = out_dir / "source.json"
    if source_path.exists():
        existing = json.loads(source_path.read_text(encoding="utf-8"))
        if existing.get("revision") != revision:
            raise InventoryError(
                f"{out_dir} already froze revision {existing.get('revision')!r}; "
                f"refusing to re-pin to {revision!r} - use a new run directory"
            )

    entries = tree(repo_id, revision)
    rows = {e["path"]: {**e, "status": "remote"} for e in entries}
    by_path = rows

    doc_paths = sorted(
        p
        for p in by_path
        if "/" not in p
        and (p.lower().startswith(_DOC_SUFFIXES))
    )
    parquet_paths = sorted(
        p for p in by_path if "/" not in p and p.lower().endswith(".parquet")
    )
    freeze_files = doc_paths + parquet_paths

    download = _download_fn(hub)
    raw_root = out_dir / "raw"
    used_bytes = 0
    budget_exceeded = False
    failed = []
    for path in freeze_files:
        status, new_bytes = _place_file(
            repo_id, revision, path, by_path[path], raw_root, download,
            budget_remaining=max_bytes - used_bytes,
        )
        if status in ("downloaded", "redownloaded"):
            used_bytes += new_bytes
        elif status == "budget_exceeded":
            budget_exceeded = True
            break
        elif status == "failed":
            failed.append(path)

    catalog_rows = []
    unmatched_sessions = set()
    downloaded_parquets = [
        p for p in parquet_paths
        if by_path[p].get("status") in ("downloaded", "redownloaded", "reused")
    ]
    if downloaded_parquets:
        catalog_rows, unmatched_sessions = _build_catalog(
            raw_root / downloaded_parquets[0], entries, out_dir / "catalog.jsonl"
        )

    counts = {
        "remote_files": len(entries),
        "freeze_files": len(freeze_files),
        "catalog_rows": len(catalog_rows),
        "catalog_unresolved": sum(
            1 for r in catalog_rows if r["status"] == "unresolved"
        ),
        "session_files": sum(1 for e in entries if e["path"].startswith("sessions/")),
        "unmatched_session_files": len(unmatched_sessions),
    }
    source = {
        "schema_version": SOURCE_SCHEMA_VERSION,
        "repo_id": repo_id,
        "revision": revision,
        "frozen_at": _utcnow(),
        "max_bytes": max_bytes,
        "bytes_used": used_bytes,
        "budget_exceeded": budget_exceeded,
        "environment": _environment(),
        "code_baseline": _git_head(),
        "license_files": doc_paths,
        "license_present": bool(doc_paths),
        "counts": counts,
        "failed_files": failed,
    }
    source_path.write_text(
        json.dumps(source, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _finalize_inventory(out_dir, rows)
    return source


def fetch_selected(source_path, sample_path, group: str, hub=None) -> dict:
    """Download the session files selected by sample.json for one group."""
    source_path = Path(source_path)
    data_dir = source_path.parent
    sample_path = Path(sample_path)
    source = json.loads(source_path.read_text(encoding="utf-8"))
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    if group not in ("schema_probe", "all_selected"):
        raise InventoryError(f"unknown group {group!r}")

    repo_id = source["repo_id"]
    revision = source["revision"]
    max_bytes = source["max_bytes"]
    rows = {r["path"]: r for r in _load_jsonl(data_dir / "inventory.jsonl")}

    runs = sample.get("runs", [])
    if group == "schema_probe":
        selected = [r for r in runs if r.get("schema_probe")]
    else:
        selected = list(runs)

    used_bytes = sum(
        r.get("bytes") or 0
        for r in rows.values()
        if r.get("status") in ("downloaded", "redownloaded", "reused")
    )
    report = {
        "group": group,
        "requested": [],
        "downloaded": [],
        "redownloaded": [],
        "reused": [],
        "skipped_unresolved": [],
        "unknown_size": [],
        "budget_blocked": [],
        "failed": [],
        "budget_exceeded": False,
    }
    download = _download_fn(hub)
    raw_root = data_dir / "raw"
    for entry in selected:
        run_id = entry.get("run_id", "?")
        path = entry.get("source_path")
        if not path:
            report["skipped_unresolved"].append(run_id)
            continue
        report["requested"].append(path)
        if not _safe_rel_path(path) or path not in rows:
            raise PathRejected(
                f"download path {path!r} (run {run_id}) is not in the frozen listing"
            )
        status, new_bytes = _place_file(
            repo_id, revision, path, rows[path], raw_root, download,
            budget_remaining=max_bytes - used_bytes,
        )
        if status in ("downloaded", "redownloaded", "reused"):
            used_bytes += new_bytes
            report[status].append(path)
        elif status == "unknown_size":
            report["unknown_size"].append(path)
        elif status == "budget_exceeded":
            report["budget_blocked"].append(path)
            report["budget_exceeded"] = True
        else:
            report["failed"].append(path)

    _finalize_inventory(data_dir, rows)
    source["bytes_used"] = used_bytes
    source["last_fetch"] = {"group": group, "at": _utcnow(), "report": {
        k: v for k, v in report.items()
    }}
    source_path.write_text(
        json.dumps(source, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def verify_source(out_dir) -> dict:
    """Recompute SHA-256 for every placed raw file and compare to the manifest."""
    data_dir = Path(out_dir)
    rows = _load_jsonl(data_dir / "inventory.jsonl")
    verdict = {"ok": True, "checked": 0, "verified": 0, "missing": [], "mismatched": []}
    for row in rows:
        if row.get("status") not in ("downloaded", "redownloaded", "reused"):
            continue
        verdict["checked"] += 1
        path = data_dir / "raw" / row["path"]
        if not path.exists():
            verdict["missing"].append(row["path"])
            continue
        if _sha256_file(path) != row.get("sha256"):
            verdict["mismatched"].append(row["path"])
        else:
            verdict["verified"] += 1
    verdict["ok"] = not verdict["missing"] and not verdict["mismatched"]
    return verdict


def _read_session_header(path: Path) -> dict:
    with open(path, "rb") as handle:
        first = handle.readline()
    if first.startswith(b"\xef\xbb\xbf"):
        first = first[3:]
    try:
        header = json.loads(first.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MappingRejected(f"{path}: first line is not a JSON session header ({exc})")
    if not isinstance(header, dict) or header.get("type") != "session":
        raise MappingRejected(f"{path}: first record is not type=session")
    return header


def remap_catalog(data_dir, mapping_path) -> dict:
    """Apply a session-dir -> model mapping after re-verifying it on probe headers.

    Every claimed pair must be backed by a downloaded development probe whose
    header states the same model, task and source archive. Nothing is guessed
    from directory names.
    """
    data_dir = Path(data_dir)
    mapping_doc = json.loads(Path(mapping_path).read_text(encoding="utf-8"))
    evidence_task = mapping_doc["evidence_task"]
    pairs = mapping_doc["mapping"]
    unavailable = {u["model"]: u for u in mapping_doc.get("unavailable_models", [])}

    inventory_rows = _load_jsonl(data_dir / "inventory.jsonl")
    session_files = {
        r["path"] for r in inventory_rows
        if r["path"].startswith("sessions/") and r["path"].endswith(".jsonl")
    }
    catalog = _load_jsonl(data_dir / "catalog.jsonl")
    categories = {(r["task_id"], r["model"]): r["category"] for r in catalog}
    catalog_models = {r["model"] for r in catalog}

    seen_models = {}
    for directory, model in sorted(pairs.items()):
        probe_rel = f"sessions/{directory}/{evidence_task}.jsonl"
        probe = data_dir / "raw" / probe_rel
        if probe_rel not in session_files or not probe.exists():
            raise MappingRejected(
                f"no downloaded probe for {directory!r} ({probe_rel}); cannot verify mapping"
            )
        header = _read_session_header(probe)
        expected_archive = f"output_{directory}.tar.gz"
        problems = []
        if header.get("model") != model:
            problems.append(f"header.model={header.get('model')!r} != {model!r}")
        if header.get("task_id") != evidence_task:
            problems.append(f"header.task_id={header.get('task_id')!r} != {evidence_task!r}")
        if header.get("source_archive") != expected_archive:
            problems.append(
                f"header.source_archive={header.get('source_archive')!r} != {expected_archive!r}"
            )
        if model not in catalog_models:
            problems.append(f"{model!r} is not a catalog model")
        cat = categories.get((evidence_task, model))
        if cat is not None and header.get("task_category") != cat:
            problems.append(
                f"header.task_category={header.get('task_category')!r} != catalog {cat!r}"
            )
        if model in seen_models:
            problems.append(f"{model!r} already mapped to {seen_models[model]!r}")
        if problems:
            raise MappingRejected(f"mapping {directory!r} -> {model!r} rejected: " + "; ".join(problems))
        seen_models[model] = directory

    dir_by_model = seen_models
    resolved = 0
    for row in catalog:
        model, task_id = row["model"], row["task_id"]
        if model in dir_by_model:
            directory = dir_by_model[model]
            expected = f"sessions/{directory}/{task_id}.jsonl"
            if expected in session_files:
                row.update(source_path=expected, status="resolved", reason=None, candidates=[])
                resolved += 1
            else:
                row.update(source_path=None, status="unresolved",
                           reason="session_file_missing_for_mapped_model",
                           candidates=[directory])
        elif model in unavailable:
            row.update(source_path=None, status="unresolved",
                       reason=unavailable[model].get("reason", "unavailable"),
                       candidates=[])
        else:
            row.update(source_path=None, status="unresolved",
                       reason="mapping_not_verified")
    _write_jsonl(data_dir / "catalog.jsonl", catalog)

    source_path = data_dir / "source.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    report = {
        "version": mapping_doc.get("version"),
        "verified_by": mapping_doc.get("verified_by"),
        "evidence_task": evidence_task,
        "applied_at": _utcnow(),
        "verified_dirs": sorted(dir_by_model.values()),
        "mapping": {d: m for m, d in dir_by_model.items()},
        "unavailable_models": sorted(unavailable),
        "resolved_rows": resolved,
        "catalog_rows": len(catalog),
        "mapping_sha256": _sha256_file(Path(mapping_path)),
    }
    source["mapping"] = report
    source["counts"]["catalog_unresolved"] = len(catalog) - resolved
    source_path.write_text(
        json.dumps(source, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


# --- CLI -----------------------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_freeze = sub.add_parser("freeze", help="pin revision and download directory material")
    p_freeze.add_argument("--out", required=True)
    p_freeze.add_argument("--repo", default=REPO_ID)
    p_freeze.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_BYTES)

    p_fetch = sub.add_parser("fetch", help="download selected session files")
    p_fetch.add_argument("--data", required=True)
    p_fetch.add_argument("--group", required=True, choices=["schema_probe", "all_selected"])
    p_fetch.add_argument("--sample", default=None)

    p_verify = sub.add_parser("verify", help="recompute raw file hashes")
    p_verify.add_argument("--data", required=True)

    p_remap = sub.add_parser("remap", help="apply a probe-verified session-dir mapping")
    p_remap.add_argument("--data", required=True)
    p_remap.add_argument("--mapping", required=True)

    args = parser.parse_args(argv)
    if args.command == "freeze":
        source = freeze_source(args.repo, args.out, args.max_bytes)
        print(json.dumps(source, ensure_ascii=False, indent=2))
        return 3 if source["budget_exceeded"] or source["failed_files"] else 0
    if args.command == "fetch":
        data_dir = Path(args.data)
        sample = Path(args.sample) if args.sample else data_dir / "sample.json"
        report = fetch_selected(data_dir / "source.json", sample, args.group)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report["budget_exceeded"]:
            return 3
        return 4 if report["failed"] else 0
    if args.command == "verify":
        verdict = verify_source(args.data)
        print(json.dumps(verdict, ensure_ascii=False, indent=2))
        return 0 if verdict["ok"] else 4
    if args.command == "remap":
        report = remap_catalog(args.data, args.mapping)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
