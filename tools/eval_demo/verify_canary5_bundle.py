"""Export and verify the self-contained Canary-5 evaluation bundle.

The exporter stages the five canary tasks plus the registry pricing/split
metadata into a temporary directory, writes ``manifest.json`` and
``SHA256SUMS.txt``, and produces a deterministic zip archive. The verifier
checks hashes, task metadata cross-references, and scans metadata/text files
for machine-specific absolute paths.

Usage::

    python -B tools/eval_demo/verify_canary5_bundle.py --bundle-dir <dir>
    python -B tools/eval_demo/verify_canary5_bundle.py --zip <bundle.zip>
    python -B tools/eval_demo/verify_canary5_bundle.py --export \\
        --source-tasks-dir <tasks> --source-registry-dir <registry> \\
        --out-zip <bundle.zip>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

CANARY5_TASKS: tuple[str, ...] = (
    "T0001_autoapprover",
    "T0017_fight-ai",
    "T0226_rbtree-lab",
    "T0294_invertix-take-home",
    "T0421_klassekart",
)
REQUIRED_PRICING_FILES: tuple[tuple[str, str], ...] = (
    ("pricing/pricing_v2_ds_public_peak.json", "v2_ds_public_peak"),
    ("pricing/pricing_v2_ds_public_offpeak.json", "v2_ds_public_offpeak"),
)
REQUIRED_MOCK_CASES: tuple[str, ...] = ("empty", "golden", "prohibition", "wrong")
SHA256SUMS_NAME: str = "SHA256SUMS.txt"
MANIFEST_NAME: str = "manifest.json"
SPLIT_LOCK_NAME: str = "split_lock.json"
SCAN_TEXT_SUFFIXES: frozenset[str] = frozenset(
    {
        ".json",
        ".jsonl",
        ".md",
        ".txt",
        ".yaml",
        ".yml",
        ".py",
        ".sh",
        ".ps1",
        ".toml",
        ".cfg",
        ".ini",
    }
)

_CHUNK_SIZE = 1024 * 1024
_ZIP_TIMESTAMP = (2026, 12, 25, 0, 0, 0)
_SUMS_LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")

# Case-insensitive Windows absolute-path probes. Built as regexes so no real
# machine-specific path is embedded in this file.
_FORBIDDEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[A-Za-z0-9._-]+", re.IGNORECASE),
    re.compile(r"[A-Za-z]:[\\/]+work(?:[\\/]|$)", re.IGNORECASE),
    re.compile(r"[A-Za-z]:[\\/]+rq4-experiments(?:[\\/]|$)", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]+[^\s\"')\]}>,;]+", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z0-9_.-])/Users/[A-Za-z0-9._-]+/"),
    re.compile(r"(?<![A-Za-z0-9_.-])/home/[A-Za-z0-9._-]+/"),
)

# Portable fallbacks used when scrubbing metadata JSON.
_GENERIC_SCRUB_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[A-Za-z0-9._-]+", re.IGNORECASE),
        "<redacted>",
    ),
    (
        re.compile(r"[A-Za-z]:[\\/]+work(?=[\\/]|$)", re.IGNORECASE),
        "<redacted>",
    ),
    (
        re.compile(r"[A-Za-z]:[\\/]+rq4-experiments(?=[\\/]|$)", re.IGNORECASE),
        "<redacted>",
    ),
    (
        re.compile(r"(?<![A-Za-z0-9_.-])/(?:Users|home)/[A-Za-z0-9._-]+"),
        "<redacted>",
    ),
)


def sha256_file(path: Path) -> str:
    """Return the lowercase hex SHA256 digest of *path*."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def is_safe_relative_posix(rel: str) -> bool:
    """Return True when *rel* is a safe relative POSIX path."""
    if not isinstance(rel, str) or not rel:
        return False
    if rel.startswith("/") or rel.startswith("\\"):
        return False
    if "\\" in rel:
        return False
    if "\x00" in rel:
        return False
    if re.match(r"^[A-Za-z]:", rel):
        return False
    if rel.endswith("/"):
        return False
    parts = rel.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return False
    return True


def _find_forbidden_snippets(line: str) -> list[str]:
    matches: list[tuple[int, int, int, str]] = []
    for pattern_index, pattern in enumerate(_FORBIDDEN_PATTERNS):
        for match in pattern.finditer(line):
            if match.group(0):
                matches.append(
                    (match.start(), pattern_index, match.end(), match.group(0))
                )
    matches.sort(key=lambda item: (item[0], item[1]))
    snippets: list[str] = []
    last_end = -1
    for start, _pattern_index, end, text in matches:
        if start < last_end:
            continue
        snippets.append(text)
        last_end = end
    return snippets


def _contains_forbidden_path(text: str) -> bool:
    for line in text.splitlines():
        if _find_forbidden_snippets(line):
            return True
    return False


def _redact_forbidden_snippets(text: str) -> str:
    result = text
    for pattern in _FORBIDDEN_PATTERNS:
        result = pattern.sub("<redacted>", result)
    return result


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> list[str]:
    """Extract *zip_path* into *dest_dir* while rejecting unsafe entries."""
    dest_root = Path(dest_dir).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    seen: set[str] = set()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"symlink entry not allowed: {info.filename!r}")
            name = info.filename
            if "\\" in name:
                raise ValueError(f"backslash in zip entry: {name!r}")
            if info.is_dir() or name.endswith("/"):
                stripped = name.rstrip("/")
                if not stripped or not is_safe_relative_posix(stripped):
                    raise ValueError(f"unsafe directory entry: {name!r}")
                if stripped in seen:
                    raise ValueError(f"duplicate zip entry: {name!r}")
                seen.add(stripped)
                continue
            if not is_safe_relative_posix(name):
                raise ValueError(f"unsafe zip entry path: {name!r}")
            if name in seen:
                raise ValueError(f"duplicate zip entry: {name!r}")
            seen.add(name)
            target = (dest_root / name).resolve()
            if target == dest_root or not target.is_relative_to(dest_root):
                raise ValueError(f"zip entry escapes destination: {name!r}")
            if target.is_dir():
                raise ValueError(f"zip entry conflicts with directory: {name!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                while True:
                    chunk = src.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    dst.write(chunk)
            extracted.append(name)
    return sorted(extracted)


def scrub_json_obj(
    obj: Any,
    replacements: list[tuple[re.Pattern[str], str]],
    rel_path: str,
    scrubbed: list[dict[str, str]],
) -> Any:
    """Return a scrubbed copy of a JSON object, recording replacements."""
    if isinstance(obj, str):
        original = obj
        updated = original
        for pattern, replacement in replacements:
            updated = pattern.sub(replacement, updated)
        if updated != original:
            scrubbed.append(
                {"file": rel_path, "before": original, "after": updated}
            )
        return updated
    if isinstance(obj, list):
        return [
            scrub_json_obj(item, replacements, rel_path, scrubbed)
            for item in obj
        ]
    if isinstance(obj, dict):
        return {
            (
                scrub_json_obj(key, replacements, rel_path, scrubbed)
                if isinstance(key, str)
                else key
            ): scrub_json_obj(value, replacements, rel_path, scrubbed)
            for key, value in obj.items()
        }
    return obj


def _dir_path_pattern(path: Path) -> re.Pattern[str]:
    raw = str(Path(path).resolve())
    parts = [part for part in re.split(r"[\\/]+", raw) if part]
    body = r"[\\/]+".join(re.escape(part) for part in parts)
    return re.compile(r"(?<![A-Za-z0-9_.-])" + body, re.IGNORECASE)


def _build_scrub_replacements(
    source_tasks_dir: Path, source_registry_dir: Path
) -> list[tuple[re.Pattern[str], str]]:
    replacements: list[tuple[re.Pattern[str], str]] = [
        (_dir_path_pattern(source_tasks_dir), "tasks"),
        (_dir_path_pattern(source_registry_dir), "."),
    ]
    replacements.extend(_GENERIC_SCRUB_PATTERNS)
    return replacements


def _copy_tree(src_root: Path, dst_root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(src_root):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        rel_dir = Path(dirpath).relative_to(src_root)
        (dst_root / rel_dir).mkdir(parents=True, exist_ok=True)
        for fname in sorted(filenames):
            if fname.endswith(".pyc"):
                continue
            src = Path(dirpath) / fname
            if not src.is_file():
                continue
            dst = dst_root / rel_dir / fname
            shutil.copyfile(src, dst)
            os.chmod(dst, 0o644)


def _scrub_metadata_file(
    path: Path,
    rel_path: str,
    replacements: list[tuple[re.Pattern[str], str]],
    scrubbed: list[dict[str, str]],
) -> None:
    raw_text = path.read_text(encoding="utf-8")
    if not _contains_forbidden_path(raw_text):
        return
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{rel_path}: invalid JSON ({exc})") from exc
    scrubbed_obj = scrub_json_obj(data, replacements, rel_path, scrubbed)
    path.write_text(
        json.dumps(scrubbed_obj, indent=2, ensure_ascii=False, sort_keys=True)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _regular_files(root: Path) -> list[Path]:
    return sorted(
        (p for p in root.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(root).as_posix(),
    )


def _validate_export_inputs(source_tasks_dir: Path, source_registry_dir: Path) -> None:
    missing: list[str] = []
    if not source_tasks_dir.is_dir():
        raise ValueError(f"source_tasks_dir is not a directory: {source_tasks_dir}")
    for task_id in CANARY5_TASKS:
        base = source_tasks_dir / task_id
        for rel in (
            "W0/prompt_R.md",
            "W0/w0_manifest.json",
            "W0/tree_sha256.json",
            "judge_pkg/judge_spec.json",
            "judge_pkg/four_mock_receipt.json",
        ):
            if not (base / rel).is_file():
                missing.append(f"{task_id}/{rel}")
        for rel in ("W0/workspace", "judge_pkg/hidden_tests"):
            if not (base / rel).is_dir():
                missing.append(f"{task_id}/{rel}")
        for case in REQUIRED_MOCK_CASES:
            if not (base / "judge_pkg" / "mocks" / case).is_dir():
                missing.append(f"{task_id}/judge_pkg/mocks/{case}")
    if not source_registry_dir.is_dir():
        raise ValueError(
            f"source_registry_dir is not a directory: {source_registry_dir}"
        )
    if not (source_registry_dir / SPLIT_LOCK_NAME).is_file():
        missing.append(f"registry/{SPLIT_LOCK_NAME}")
    for rel, _expected_version in REQUIRED_PRICING_FILES:
        if not (source_registry_dir / rel).is_file():
            missing.append(f"registry/{rel}")
    if missing:
        raise ValueError(
            "missing required export inputs: " + ", ".join(missing)
        )


def export_canary5_bundle(
    source_tasks_dir: Path,
    source_registry_dir: Path,
    out_zip: Path,
) -> dict[str, Any]:
    """Stage, manifest, checksum, and zip the Canary-5 bundle."""
    source_tasks_dir = Path(source_tasks_dir)
    source_registry_dir = Path(source_registry_dir)
    out_zip = Path(out_zip)
    _validate_export_inputs(source_tasks_dir, source_registry_dir)

    with tempfile.TemporaryDirectory(prefix="canary5-stage-") as tmp:
        stage = Path(tmp)

        shutil.copyfile(
            source_registry_dir / SPLIT_LOCK_NAME, stage / SPLIT_LOCK_NAME
        )
        os.chmod(stage / SPLIT_LOCK_NAME, 0o644)
        for rel, _expected_version in REQUIRED_PRICING_FILES:
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_registry_dir / rel, dst)
            os.chmod(dst, 0o644)

        for task_id in CANARY5_TASKS:
            for sub in ("W0", "judge_pkg"):
                _copy_tree(
                    source_tasks_dir / task_id / sub,
                    stage / "tasks" / task_id / sub,
                )

        metadata_rel_paths: list[str] = [
            SPLIT_LOCK_NAME,
            *(rel for rel, _expected in REQUIRED_PRICING_FILES),
        ]
        for task_id in CANARY5_TASKS:
            base_rel = f"tasks/{task_id}"
            metadata_rel_paths.extend(
                [
                    f"{base_rel}/W0/w0_manifest.json",
                    f"{base_rel}/W0/tree_sha256.json",
                    f"{base_rel}/judge_pkg/judge_spec.json",
                    f"{base_rel}/judge_pkg/four_mock_receipt.json",
                ]
            )
            hidden_dir = stage / base_rel / "judge_pkg" / "hidden_tests"
            hidden_json = sorted(
                (p for p in hidden_dir.rglob("*.json") if p.is_file()),
                key=lambda p: p.relative_to(stage).as_posix(),
            )
            for hidden_path in hidden_json:
                metadata_rel_paths.append(
                    hidden_path.relative_to(stage).as_posix()
                )

        replacements = _build_scrub_replacements(
            source_tasks_dir, source_registry_dir
        )
        scrubbed: list[dict[str, str]] = []
        for rel in metadata_rel_paths:
            _scrub_metadata_file(stage / rel, rel, replacements, scrubbed)

        tasks_manifest: dict[str, dict[str, int]] = {}
        for task_id in sorted(CANARY5_TASKS):
            task_root = stage / "tasks" / task_id
            w0_files = [
                p for p in (task_root / "W0").rglob("*") if p.is_file()
            ]
            judge_files = [
                p for p in (task_root / "judge_pkg").rglob("*") if p.is_file()
            ]
            task_files = w0_files + judge_files
            tasks_manifest[task_id] = {
                "file_count": len(task_files),
                "total_bytes": sum(p.stat().st_size for p in task_files),
                "w0_files": len(w0_files),
                "judge_pkg_files": len(judge_files),
            }

        pre_manifest_files = [
            p
            for p in _regular_files(stage)
            if p.relative_to(stage).as_posix() != SHA256SUMS_NAME
        ]
        manifest_scrubbed = [
            {
                "file": entry["file"],
                "before": _redact_forbidden_snippets(entry["before"]),
                "after": _redact_forbidden_snippets(entry["after"]),
            }
            for entry in scrubbed
        ]
        manifest = {
            "bundle_name": "tokenguard-eval-canary5",
            "schema_version": "canary5-bundle-v1",
            "task_ids": sorted(CANARY5_TASKS),
            "pricing_files": [
                rel for rel, _expected in REQUIRED_PRICING_FILES
            ],
            "tasks": tasks_manifest,
            "scrubbed_entries": manifest_scrubbed,
            "total_files_excluding_sums": len(pre_manifest_files) + 1,
        }
        (stage / MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True)
            + "\n",
            encoding="utf-8",
            newline="\n",
        )

        files_for_sums = [
            p
            for p in _regular_files(stage)
            if p.relative_to(stage).as_posix() != SHA256SUMS_NAME
        ]
        sum_lines = []
        for fp in files_for_sums:
            rel = fp.relative_to(stage).as_posix()
            sum_lines.append(f"{sha256_file(fp)}  {rel}\n")
        (stage / SHA256SUMS_NAME).write_text(
            "".join(sum_lines), encoding="utf-8", newline="\n"
        )

        archive_files = _regular_files(stage)
        out_zip.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{out_zip.name}.", suffix=".tmp", dir=str(out_zip.parent)
        )
        os.close(fd)
        try:
            with zipfile.ZipFile(
                tmp_name,
                "w",
                compression=zipfile.ZIP_DEFLATED,
                compresslevel=6,
            ) as zf:
                for fp in archive_files:
                    rel = fp.relative_to(stage).as_posix()
                    info = zipfile.ZipInfo(rel, date_time=_ZIP_TIMESTAMP)
                    info.compress_type = zipfile.ZIP_DEFLATED
                    info.create_system = 3
                    info.external_attr = (stat.S_IFREG | 0o644) << 16
                    zf.writestr(
                        info,
                        fp.read_bytes(),
                        compress_type=zipfile.ZIP_DEFLATED,
                        compresslevel=6,
                    )
            os.replace(tmp_name, out_zip)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    return {
        "out_zip": str(out_zip),
        "zip_size_bytes": out_zip.stat().st_size,
        "zip_sha256": sha256_file(out_zip),
        "file_count": len(archive_files),
        "scrubbed_count": len(scrubbed),
        "tasks": tasks_manifest,
    }


def _should_scan(path: Path) -> bool:
    return path.suffix.lower() in SCAN_TEXT_SUFFIXES or path.name in {
        SHA256SUMS_NAME,
        MANIFEST_NAME,
        SPLIT_LOCK_NAME,
    }


def scan_forbidden_paths(bundle_dir: Path) -> list[str]:
    """Scan metadata/text files in the bundle for machine-specific paths."""
    bundle_dir = Path(bundle_dir)
    if not bundle_dir.is_dir():
        return []
    candidates: list[Path] = []
    for entry in sorted(bundle_dir.iterdir()):
        if entry.is_file() and _should_scan(entry):
            candidates.append(entry)
    pricing_dir = bundle_dir / "pricing"
    if pricing_dir.is_dir():
        for fp in sorted(pricing_dir.rglob("*")):
            if fp.is_file() and _should_scan(fp):
                candidates.append(fp)
    tasks_dir = bundle_dir / "tasks"
    if tasks_dir.is_dir():
        for task_dir in sorted(p for p in tasks_dir.iterdir() if p.is_dir()):
            w0_dir = task_dir / "W0"
            if w0_dir.is_dir():
                for fp in sorted(w0_dir.iterdir()):
                    if fp.is_file() and _should_scan(fp):
                        candidates.append(fp)
            judge_dir = task_dir / "judge_pkg"
            if judge_dir.is_dir():
                for fp in sorted(judge_dir.rglob("*")):
                    if not fp.is_file():
                        continue
                    rel_parts = fp.relative_to(judge_dir).parts
                    if (
                        len(rel_parts) >= 3
                        and rel_parts[0] == "mocks"
                        and rel_parts[2] == "workspace"
                    ):
                        continue
                    if _should_scan(fp):
                        candidates.append(fp)

    hits: list[str] = []
    scanned: set[str] = set()
    ordered = sorted(
        candidates,
        key=lambda p: p.relative_to(bundle_dir).as_posix(),
    )
    for fp in ordered:
        rel = fp.relative_to(bundle_dir).as_posix()
        if rel in scanned:
            continue
        scanned.add(rel)
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line_no, line in enumerate(text.splitlines(), 1):
            for snippet in _find_forbidden_snippets(line):
                hits.append(f"{rel}:{line_no}: {snippet[:120]}")
    return hits


def verify_sha256sums(bundle_dir: Path) -> tuple[int, list[str]]:
    """Verify the bundle against ``SHA256SUMS.txt``."""
    bundle_dir = Path(bundle_dir)
    errors: list[str] = []
    sums_path = bundle_dir / SHA256SUMS_NAME
    if not sums_path.is_file():
        return 0, [f"{SHA256SUMS_NAME}: missing file"]
    try:
        content = sums_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return 0, [f"{SHA256SUMS_NAME}: unreadable ({exc})"]
    if not content.strip():
        return 0, [f"{SHA256SUMS_NAME}: file is empty"]

    listed: dict[str, str] = {}
    for line_no, line in enumerate(content.splitlines(), 1):
        if line == "":
            continue
        match = _SUMS_LINE_RE.fullmatch(line)
        if match is None:
            errors.append(f"{SHA256SUMS_NAME}:{line_no}: malformed line")
            continue
        digest = match.group(1)
        rel = match.group(2)
        if rel in listed:
            errors.append(
                f"{SHA256SUMS_NAME}:{line_no}: duplicate path {rel}"
            )
            continue
        if not is_safe_relative_posix(rel):
            errors.append(
                f"{SHA256SUMS_NAME}:{line_no}: unsafe relative path {rel!r}"
            )
            continue
        listed[rel] = digest

    if not listed and not errors:
        errors.append(f"{SHA256SUMS_NAME}: no entries")

    verified = 0
    for rel in sorted(listed):
        fp = bundle_dir / rel
        if not fp.is_file():
            errors.append(
                f"{SHA256SUMS_NAME}: listed file missing or not regular: {rel}"
            )
            continue
        actual = sha256_file(fp)
        if actual != listed[rel]:
            errors.append(f"{SHA256SUMS_NAME}: sha256 mismatch for {rel}")
        else:
            verified += 1

    if bundle_dir.is_dir():
        for fp in _regular_files(bundle_dir):
            rel = fp.relative_to(bundle_dir).as_posix()
            if rel == SHA256SUMS_NAME:
                continue
            if rel not in listed:
                errors.append(
                    f"{SHA256SUMS_NAME}: unlisted file present: {rel}"
                )
    return verified, errors


def _is_python_cache_rel(rel: str) -> bool:
    return rel.endswith(".pyc") or "__pycache__" in rel.split("/")


def _load_json_dict(
    path: Path, label: str, errors: list[str]
) -> dict[str, Any] | None:
    if not path.is_file():
        errors.append(f"{label}: missing file")
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        errors.append(f"{label}: invalid JSON ({exc})")
        return None
    if not isinstance(data, dict):
        errors.append(f"{label}: expected JSON object")
        return None
    return data


def verify_bundle_dir(bundle_dir: Path) -> dict[str, Any]:
    """Verify an extracted Canary-5 bundle directory."""
    bundle_dir = Path(bundle_dir)
    report: dict[str, Any] = {
        "ok": False,
        "bundle_dir": str(bundle_dir),
        "tasks_verified": [],
        "pricing_files_verified": [],
        "sha256_files_verified": 0,
        "path_scan_hits": [],
        "errors": [],
    }
    errors: list[str] = report["errors"]

    if not bundle_dir.exists() or not bundle_dir.is_dir():
        errors.append(f"bundle_dir: not a directory: {bundle_dir}")
        return report

    split_lock = _load_json_dict(
        bundle_dir / SPLIT_LOCK_NAME, SPLIT_LOCK_NAME, errors
    )
    if split_lock is not None:
        mapping = split_lock.get("canary_task_dirs")
        if not isinstance(mapping, dict):
            errors.append(
                f"{SPLIT_LOCK_NAME}: canary_task_dirs must be a JSON object"
            )
        else:
            if not all(
                isinstance(key, str) and isinstance(value, str)
                for key, value in mapping.items()
            ):
                errors.append(
                    f"{SPLIT_LOCK_NAME}: canary_task_dirs keys/values "
                    "must be strings"
                )
            values = {
                value
                for value in mapping.values()
                if isinstance(value, str)
            }
            missing_tasks = [
                task for task in CANARY5_TASKS if task not in values
            ]
            if missing_tasks:
                errors.append(
                    f"{SPLIT_LOCK_NAME}: canary_task_dirs missing tasks: "
                    f"{', '.join(missing_tasks)}"
                )

    for rel, expected_version in REQUIRED_PRICING_FILES:
        data = _load_json_dict(bundle_dir / rel, rel, errors)
        if data is None:
            continue
        pricing_ok = True
        if data.get("price_version") != expected_version:
            errors.append(
                f"{rel}: price_version expected {expected_version!r}, "
                f"got {data.get('price_version')!r}"
            )
            pricing_ok = False
        models = data.get("models")
        if not isinstance(models, dict) or not models:
            errors.append(f"{rel}: models must be a non-empty JSON object")
            pricing_ok = False
        if pricing_ok:
            report["pricing_files_verified"].append(rel)

    manifest = _load_json_dict(
        bundle_dir / MANIFEST_NAME, MANIFEST_NAME, errors
    )
    if manifest is not None:
        expected_ids = sorted(CANARY5_TASKS)
        if manifest.get("task_ids") != expected_ids:
            errors.append(
                f"{MANIFEST_NAME}: task_ids must equal sorted "
                f"CANARY5_TASKS {expected_ids}"
            )

    for task_id in CANARY5_TASKS:
        before_errors = len(errors)
        task_prefix = f"tasks/{task_id}"
        task_dir = bundle_dir / "tasks" / task_id
        w0_dir = task_dir / "W0"
        judge_dir = task_dir / "judge_pkg"

        w0_label = f"{task_prefix}/W0"
        if not w0_dir.is_dir():
            errors.append(f"{w0_label}: missing directory")
        elif not any(w0_dir.iterdir()):
            errors.append(f"{w0_label}: directory is empty")

        prompt_path = w0_dir / "prompt_R.md"
        prompt_label = f"{w0_label}/prompt_R.md"
        if not prompt_path.is_file():
            errors.append(f"{prompt_label}: missing file")
        elif prompt_path.stat().st_size == 0:
            errors.append(f"{prompt_label}: file is empty")

        w0_manifest_label = f"{w0_label}/w0_manifest.json"
        w0_manifest = _load_json_dict(
            w0_dir / "w0_manifest.json", w0_manifest_label, errors
        )
        if w0_manifest is not None and w0_manifest.get("task_id") != task_id:
            errors.append(
                f"{w0_manifest_label}: task_id expected {task_id!r}, "
                f"got {w0_manifest.get('task_id')!r}"
            )

        tree_label = f"{w0_label}/tree_sha256.json"
        tree = _load_json_dict(
            w0_dir / "tree_sha256.json", tree_label, errors
        )
        if tree is not None:
            files_map = tree.get("files")
            if not isinstance(files_map, dict):
                errors.append(f"{tree_label}: files must be a JSON object")
            else:
                workspace_dir = w0_dir / "workspace"
                for rel in sorted(files_map):
                    entry = files_map[rel]
                    if not isinstance(rel, str) or not is_safe_relative_posix(
                        rel
                    ):
                        errors.append(
                            f"{tree_label}: unsafe relative path {rel!r}"
                        )
                        continue
                    workspace_path = workspace_dir / rel
                    if not workspace_path.is_file() and _is_python_cache_rel(rel):
                        # Exporters intentionally omit __pycache__ / .pyc
                        # bytecode, which some source tree manifests list.
                        continue
                    expected_hash = (
                        entry.get("sha256") if isinstance(entry, dict) else None
                    )
                    if not isinstance(expected_hash, str):
                        errors.append(
                            f"{tree_label}: entry {rel} missing sha256"
                        )
                        continue
                    if not workspace_path.is_file():
                        errors.append(
                            f"{tree_label}: missing workspace file {rel}"
                        )
                        continue
                    actual_hash = sha256_file(workspace_path)
                    if actual_hash != expected_hash:
                        errors.append(
                            f"{tree_label}: sha256 mismatch for {rel}"
                        )

        judge_spec_path = judge_dir / "judge_spec.json"
        judge_spec_label = f"{task_prefix}/judge_pkg/judge_spec.json"
        judge_spec = _load_json_dict(
            judge_spec_path, judge_spec_label, errors
        )
        if judge_spec is not None:
            if judge_spec.get("task_id") != task_id:
                errors.append(
                    f"{judge_spec_label}: task_id expected {task_id!r}, "
                    f"got {judge_spec.get('task_id')!r}"
                )
            if prompt_path.is_file():
                actual_prompt = sha256_file(prompt_path)
                if judge_spec.get("prompt_r_sha256") != actual_prompt:
                    errors.append(
                        f"{judge_spec_label}: prompt_r_sha256 mismatch"
                    )

        receipt_label = f"{task_prefix}/judge_pkg/four_mock_receipt.json"
        receipt = _load_json_dict(
            judge_dir / "four_mock_receipt.json", receipt_label, errors
        )
        if receipt is not None:
            if receipt.get("task_id") != task_id:
                errors.append(
                    f"{receipt_label}: task_id expected {task_id!r}, "
                    f"got {receipt.get('task_id')!r}"
                )
            if receipt.get("passed") is not True:
                errors.append(f"{receipt_label}: passed must be true")
            if judge_spec_path.is_file():
                actual_spec = sha256_file(judge_spec_path)
                if receipt.get("judge_spec_sha256") != actual_spec:
                    errors.append(
                        f"{receipt_label}: judge_spec_sha256 mismatch"
                    )

        hidden_label = f"{task_prefix}/judge_pkg/hidden_tests"
        hidden_dir = judge_dir / "hidden_tests"
        if not hidden_dir.is_dir():
            errors.append(f"{hidden_label}: missing directory")
        elif not any(p.is_file() for p in hidden_dir.rglob("*")):
            errors.append(f"{hidden_label}: directory has no files")

        mocks_label = f"{task_prefix}/judge_pkg/mocks"
        mocks_dir = judge_dir / "mocks"
        if not mocks_dir.is_dir():
            errors.append(f"{mocks_label}: missing directory")
        else:
            for case in REQUIRED_MOCK_CASES:
                if not (mocks_dir / case).is_dir():
                    errors.append(f"{mocks_label}/{case}: missing directory")

        if len(errors) == before_errors:
            report["tasks_verified"].append(task_id)

    verified_count, sum_errors = verify_sha256sums(bundle_dir)
    report["sha256_files_verified"] = verified_count
    errors.extend(sum_errors)

    hits = scan_forbidden_paths(bundle_dir)
    report["path_scan_hits"] = hits
    errors.extend(hits)

    report["ok"] = not errors and not hits
    return report


def verify_bundle_zip(zip_path: Path) -> dict[str, Any]:
    """Verify a Canary-5 zip bundle by safe extraction into a temp dir."""
    zip_path = Path(zip_path)
    if not zip_path.is_file():
        return {
            "ok": False,
            "zip_path": str(zip_path),
            "errors": [f"zip_path: not a regular file: {zip_path}"],
        }
    try:
        with tempfile.TemporaryDirectory(prefix="canary5-verify-") as tmp:
            safe_extract_zip(zip_path, Path(tmp))
            report = verify_bundle_dir(Path(tmp))
    except (zipfile.BadZipFile, ValueError) as exc:
        return {
            "ok": False,
            "zip_path": str(zip_path),
            "zip_size_bytes": zip_path.stat().st_size,
            "zip_sha256": sha256_file(zip_path),
            "errors": [f"zip: {exc}"],
        }
    report["zip_path"] = str(zip_path)
    report["zip_size_bytes"] = zip_path.stat().st_size
    report["zip_sha256"] = sha256_file(zip_path)
    return report


def _emit(result: dict[str, Any], *, as_json: bool, export: bool) -> None:
    if as_json:
        print(
            json.dumps(
                result,
                ensure_ascii=False,
                separators=(",", ":"),
                sort_keys=True,
            )
        )
        return
    if result.get("ok"):
        if export:
            print(f"Export OK: {result['out_zip']}")
            print(f"  zip_sha256: {result['zip_sha256']}")
            print(f"  zip_size_bytes: {result['zip_size_bytes']}")
            print(f"  file_count: {result['file_count']}")
            print(f"  scrubbed_count: {result['scrubbed_count']}")
        else:
            location = result.get("zip_path") or result.get("bundle_dir")
            print(f"Bundle OK: {location}")
            if "zip_sha256" in result:
                print(f"  zip_sha256: {result['zip_sha256']}")
            print(
                f"  tasks_verified: "
                f"{len(result.get('tasks_verified', []))}"
            )
            print(
                f"  pricing_files_verified: "
                f"{len(result.get('pricing_files_verified', []))}"
            )
            print(
                f"  sha256_files_verified: "
                f"{result.get('sha256_files_verified', 0)}"
            )
        return
    print("Export FAILED" if export else "Verification FAILED")
    errors = result.get("errors", [])
    for err in errors:
        print(f"  - {err}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export or verify the Canary-5 evaluation bundle."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--bundle-dir",
        type=Path,
        help="Verify an extracted bundle directory.",
    )
    group.add_argument(
        "--zip",
        type=Path,
        help="Verify a bundle zip archive.",
    )
    group.add_argument(
        "--export",
        action="store_true",
        help="Export a bundle zip from source tasks and registry dirs.",
    )
    parser.add_argument(
        "--source-tasks-dir",
        type=Path,
        help="Source tasks directory (required with --export).",
    )
    parser.add_argument(
        "--source-registry-dir",
        type=Path,
        help="Source registry directory (required with --export).",
    )
    parser.add_argument(
        "--out-zip",
        type=Path,
        help="Output zip path (required with --export).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit compact JSON on stdout.",
    )
    args = parser.parse_args(argv)

    if args.export:
        missing = [
            flag
            for flag, value in (
                ("--source-tasks-dir", args.source_tasks_dir),
                ("--source-registry-dir", args.source_registry_dir),
                ("--out-zip", args.out_zip),
            )
            if value is None
        ]
        if missing:
            parser.error("--export requires " + ", ".join(missing))
        try:
            summary = export_canary5_bundle(
                args.source_tasks_dir,
                args.source_registry_dir,
                args.out_zip,
            )
        except (OSError, ValueError, zipfile.BadZipFile) as exc:
            payload = {"ok": False, "errors": [f"export failed: {exc}"]}
            _emit(payload, as_json=args.as_json, export=True)
            return 1
        payload = {"ok": True, **summary}
        _emit(payload, as_json=args.as_json, export=True)
        return 0

    if args.bundle_dir is not None:
        result = verify_bundle_dir(args.bundle_dir)
    else:
        assert args.zip is not None
        result = verify_bundle_zip(args.zip)
    _emit(result, as_json=args.as_json, export=False)
    return 0 if result.get("ok") is True else 1


if __name__ == "__main__":
    sys.exit(main())
