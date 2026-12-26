"""Isolated W0/W1/J task workspace packer and prohibition auditor (M-18, P0-07)."""

from __future__ import annotations

import base64
import difflib
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import tarfile
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import manifest_schema

_HAS_ZSTD = importlib.util.find_spec("zstandard") is not None
_RUNTIME_CACHE_DIR_NAMES = frozenset(
    {"node_modules", ".venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
)
# Personal Claude Code runtime session/cache artifacts that are preserved in
# W0/W1 for exact tree parity but denied to sandboxed arms via NTFS DENY ACEs.
_CLAUDE_PERSONAL_RUNTIME_ENTRIES = frozenset(
    {
        "history.jsonl",
        "stats-cache.json",
        "settings.local.json",
        ".credentials.json",
        "debug",
        "projects",
        "shell-snapshots",
        "todos",
        "sessions",
        "session-env",
        "file-history",
        "telemetry",
        "paste-cache",
        "plans",
        "backups",
        "cache",
        "downloads",
        "ide",
        "jobs",
        "daemon",
    }
)
_CLAUDE_PLUGINS_PERSONAL_RUNTIME_ENTRIES = frozenset(
    {"cache", "installed_plugins.json", "known_marketplaces.json"}
)
_INLINE_B64_MAX_FILE_BYTES = 4096
_INLINE_B64_MAX_TOTAL_BYTES = 65536
_READONLY_EDITOR_SUBCOMMANDS = frozenset({"view", "read", "show", "inspect", "list", "ls", "cat"})
_SUBCOMMAND_EDITOR_TOOLS = frozenset(
    {"str_replace_editor", "str_replace_based_edit_tool", "edit", "edit_file", "text_editor"}
)


def _collect_cache_dir_prefixes(keys: set[str]) -> set[str]:
    """Collect relative cache/dependency directory prefixes already present in W0."""
    prefixes: set[str] = set()
    for rel in keys:
        parts = rel.replace("\\", "/").split("/")
        for idx, part in enumerate(parts[:-1]):
            if part in _RUNTIME_CACHE_DIR_NAMES:
                prefixes.add("/".join(parts[: idx + 1]))
    return prefixes


def _is_runtime_added_cache_rel(rel: str, w0_cache_dirs: set[str]) -> bool:
    """Return True when rel is inside a runtime-added cache/dependency dir absent from W0."""
    parts = rel.replace("\\", "/").split("/")
    for idx, part in enumerate(parts[:-1]):
        if part in _RUNTIME_CACHE_DIR_NAMES:
            if "/".join(parts[: idx + 1]) not in w0_cache_dirs:
                return True
    return False


_REPARSE_ATTR = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


def _is_reparse_or_symlink_stat(lst: os.stat_result) -> bool:
    return bool(
        stat.S_ISLNK(lst.st_mode)
        or (getattr(lst, "st_file_attributes", 0) & _REPARSE_ATTR)
    )


def _win_long_path(path: Path) -> Path:
    """Apply Windows ``\\\\?\\`` extended-length prefix without double-prefixing."""
    if os.name != "nt":
        return path
    raw = str(path)
    if raw.startswith("\\\\"):
        return path
    try:
        resolved = str(path.resolve())
    except OSError:
        resolved = os.path.abspath(raw)
    if resolved.startswith("\\\\"):
        return Path(resolved)
    return Path("\\\\?\\" + resolved)


def personal_claude_runtime_paths(workdir: Path) -> list[Path]:
    """List personal Claude Code runtime entries under any ``.claude`` dir in workdir.

    Walks without following symlinks/junctions. Directories are returned as the
    entry itself (denying them denies their whole subtree), and legitimate
    project configs such as ``settings.json``, ``skills``, ``rules``, ``hooks``
    and ``README.md`` are never included.
    """
    workdir = Path(workdir)
    if not workdir.is_dir():
        return []
    root_wp = _win_long_path(workdir)
    found: list[Path] = []
    for dirpath, dirnames, _filenames in os.walk(str(root_wp), followlinks=False):
        kept_dirs: list[str] = []
        for dname in dirnames:
            dp = os.path.join(dirpath, dname)
            try:
                dlst = os.lstat(dp)
            except OSError:
                continue
            if _is_reparse_or_symlink_stat(dlst):
                continue
            kept_dirs.append(dname)
        dirnames[:] = sorted(kept_dirs)
        if Path(dirpath).name != ".claude":
            continue
        claude_dir = workdir / Path(dirpath).relative_to(root_wp)
        try:
            children = sorted(claude_dir.iterdir(), key=lambda path: path.name)
        except OSError:
            continue
        for child in children:
            if child.name in _CLAUDE_PERSONAL_RUNTIME_ENTRIES:
                found.append(child)
            elif child.name == "plugins" and child.is_dir():
                try:
                    plugin_children = sorted(child.iterdir(), key=lambda path: path.name)
                except OSError:
                    continue
                for plugin_child in plugin_children:
                    if plugin_child.name in _CLAUDE_PLUGINS_PERSONAL_RUNTIME_ENTRIES:
                        found.append(plugin_child)
    return found


def _stream_sha256(path: Path) -> str:
    with _win_long_path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _is_text_file(data: bytes) -> bool:
    return b"\x00" not in data


def _normalized_mode(st_mode: int) -> str:
    """Normalize mode ignoring write and umask group/other bits so sealed W0 matches W1 across OSes."""
    return oct(stat.S_IMODE(st_mode) & 0o500)


def compute_tree_manifest(workspace_dir: Path) -> tuple[str, dict[str, Any]]:
    """Compute deterministic content/mode SHA-256 manifest for a workspace tree."""
    entries: dict[str, dict[str, Any]] = {}
    wp_root = _win_long_path(workspace_dir)
    if wp_root.exists():
        root_str = str(wp_root)
        discovered: list[tuple[str, Path, os.stat_result]] = []
        for dirpath, dirnames, filenames in os.walk(root_str, followlinks=False):
            kept_dirs: list[str] = []
            for dname in dirnames:
                dp = os.path.join(dirpath, dname)
                try:
                    dlst = os.lstat(dp)
                except OSError:
                    continue
                if _is_reparse_or_symlink_stat(dlst):
                    continue
                kept_dirs.append(dname)
            dirnames[:] = sorted(kept_dirs)
            for fname in filenames:
                fp_str = os.path.join(dirpath, fname)
                try:
                    flst = os.lstat(fp_str)
                except OSError:
                    continue
                if _is_reparse_or_symlink_stat(flst) or not stat.S_ISREG(flst.st_mode):
                    continue
                fp = Path(fp_str)
                rel = fp.relative_to(wp_root).as_posix()
                discovered.append((rel, fp, flst))
        for rel, fp, flst in sorted(discovered, key=lambda item: item[0]):
            entries[rel] = {
                "sha256": _stream_sha256(fp),
                "size": flst.st_size,
                "mode": _normalized_mode(flst.st_mode),
            }
    canonical = json.dumps(entries, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    tree_sha = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return tree_sha, entries


def _populate_cas_blobs(workspace_dir: Path, cas_dir: Path) -> None:
    cas_dir.mkdir(parents=True, exist_ok=True)
    for path in workspace_dir.rglob("*"):
        if not path.is_file():
            continue
        digest = _stream_sha256(path)
        blob = cas_dir / digest[:2] / digest
        if not blob.exists():
            blob.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, blob)
            os.chmod(blob, stat.S_IREAD)


def _set_tree_readonly(root: Path) -> None:
    for path in _win_long_path(root).rglob("*"):
        if path.is_file():
            if os.name == "nt":
                os.chmod(path, stat.S_IREAD)
            else:
                mode = stat.S_IMODE(path.lstat().st_mode)
                os.chmod(path, (mode & ~0o222) | stat.S_IRUSR)


def _set_tree_writable(root: Path) -> None:
    for path in _win_long_path(root).rglob("*"):
        if path.is_file():
            if os.name == "nt":
                os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
            else:
                mode = stat.S_IMODE(path.lstat().st_mode)
                os.chmod(path, mode | stat.S_IWUSR | stat.S_IRUSR)


def seal_w0_snapshot(
    src_workspace: Path,
    prompt_r: str,
    meta: manifest_schema.W0Manifest | Mapping[str, Any],
    dest_task_dir: Path,
    *,
    cas_dir: Path | None = None,
) -> manifest_schema.W0Manifest:
    """Seal an immutable W0 snapshot with prompt_R.md, workspace/, and tree_sha256.json."""
    w0_dir = dest_task_dir / "W0"
    w0_ws = w0_dir / "workspace"
    if w0_dir.exists():
        raise FileExistsError(f"W0 already sealed at {w0_dir}")
    w0_dir.mkdir(parents=True, exist_ok=True)

    if src_workspace.exists():
        shutil.copytree(src_workspace, w0_ws, symlinks=False)
    else:
        w0_ws.mkdir(parents=True, exist_ok=True)
    _set_tree_readonly(w0_ws)

    prompt_path = w0_dir / "prompt_R.md"
    prompt_path.write_text(prompt_r, encoding="utf-8", newline="\n")
    prompt_sha = _stream_sha256(prompt_path)

    tree_sha, tree_entries = compute_tree_manifest(w0_ws)
    (w0_dir / "tree_sha256.json").write_text(
        json.dumps({"w0_tree_sha256": tree_sha, "files": tree_entries}, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )

    meta_dict = meta.to_dict() if isinstance(meta, manifest_schema.W0Manifest) else dict(meta)
    meta_dict["w0_tree_sha256"] = tree_sha
    meta_dict["prompt_r_sha256"] = prompt_sha
    sealed = manifest_schema.W0Manifest(**meta_dict)

    (w0_dir / "w0_manifest.json").write_text(
        json.dumps(sealed.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if cas_dir is not None:
        _populate_cas_blobs(w0_ws, cas_dir)
    _set_tree_readonly(w0_dir)
    return sealed


def create_independent_w1_workdir(w0_dir: Path, live_work_dir: Path) -> Path:
    """Create a real independent writable copy from W0 (hardlinks strictly forbidden)."""
    w0_ws = w0_dir / "workspace"
    if not w0_ws.is_dir():
        raise FileNotFoundError(f"missing W0 workspace at {w0_ws}")
    if live_work_dir.exists() and any(live_work_dir.iterdir()):
        raise FileExistsError(f"live_work_dir is not empty: {live_work_dir}")
    shutil.copytree(
        _win_long_path(w0_ws),
        _win_long_path(live_work_dir),
        symlinks=False,
        dirs_exist_ok=True,
    )
    _set_tree_writable(live_work_dir)
    return live_work_dir


def _load_denied_attempts_file(dest_w1_dir: Path) -> list[dict[str, Any]]:
    telemetry_denied = dest_w1_dir.parent / "telemetry" / "denied_attempts.jsonl"
    if not telemetry_denied.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for raw_line in telemetry_denied.read_text(encoding="utf-8").splitlines():
        text = raw_line.strip()
        if not text:
            continue
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _normalized_rel(rel_path: str) -> str:
    return rel_path.replace("\\", "/").lstrip("./")


_EXECUTED_STATUSES = frozenset({"success", "ok", "succeeded", "completed", "complete"})


def _is_denied_write_attempt(
    ev: Mapping[str, Any], denied_call_ids: frozenset[str]
) -> bool:
    status = str(ev.get("status") or ev.get("result_status") or "").strip().casefold()
    if ev.get("executed") is True and ev.get("denied_before_start") is not True:
        return False
    if status in _EXECUTED_STATUSES and ev.get("denied_before_start") is not True:
        return False
    if ev.get("denied_before_start") is True or ev.get("executed") is False:
        return True
    if status in {"denied", "blocked", "refused", "cancelled", "unstarted"}:
        return True
    call_id = ev.get("call_id")
    if isinstance(call_id, str) and call_id in denied_call_ids:
        return status not in _EXECUTED_STATUSES
    return False


def _is_readonly_editor_subcommand(ev: Mapping[str, Any]) -> bool:
    """Return True for read-only subcommands (e.g. ``view``) on multi-mode edit tools."""
    tool = str(ev.get("tool") or ev.get("tool_name_raw") or ev.get("tool_name") or "").strip().lower()
    if tool not in _SUBCOMMAND_EDITOR_TOOLS:
        return False
    sub_candidates: list[str] = []
    for key in ("action", "op", "command", "subcommand"):
        val = ev.get(key)
        if isinstance(val, str) and val.strip():
            sub_candidates.append(val.strip().lower())
    args = ev.get("arguments")
    if isinstance(args, Mapping):
        for key in ("command", "subcommand", "action", "op", "mode"):
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                sub_candidates.append(val.strip().lower())
    if not sub_candidates:
        return False
    return any(s in _READONLY_EDITOR_SUBCOMMANDS for s in sub_candidates)


def _scan_prohibitions(
    prohibitions: Sequence[str],
    process_events: Sequence[Mapping[str, Any]],
    fs_audit_events: Sequence[Mapping[str, Any]],
    modified_files: Sequence[str],
    deleted_files: Sequence[str],
    *,
    denied_attempts: Sequence[Mapping[str, Any]] = (),
) -> tuple[list[dict[str, Any]], list[str]]:
    """Detect executed prohibition breaches (excluding denied writes) with single-effect dedup."""
    if not prohibitions:
        return [], []
    read_only_active = any(p in {"read_only", "no_write", "readonly"} for p in prohibitions)
    forbidden_prefixes = tuple(
        p.split(":", 1)[1].strip().lstrip("./")
        for p in prohibitions
        if p.startswith("forbid_path:")
    )

    audit_rows: list[dict[str, Any]] = []
    violations: list[str] = []

    def _matches_forbidden(rel_path: str) -> bool:
        norm = _normalized_rel(rel_path)
        if read_only_active:
            return True
        return any(norm == pref or norm.startswith(pref.rstrip("/") + "/") for pref in forbidden_prefixes)

    real_executed_ids: set[str] = set()
    for ev in list(process_events) + list(fs_audit_events):
        cid = ev.get("call_id")
        st = str(ev.get("status") or ev.get("result_status") or "").strip().casefold()
        if isinstance(cid, str) and cid and ev.get("denied_before_start") is not True:
            if ev.get("executed") is True or st in _EXECUTED_STATUSES:
                real_executed_ids.add(cid)

    denied_call_ids_set: set[str] = set()
    for row in denied_attempts:
        if row.get("denied_before_start", True) is not True:
            continue
        for key in ("call_id", "original_call_id"):
            cid = row.get(key)
            if isinstance(cid, str) and cid and cid not in real_executed_ids:
                denied_call_ids_set.add(cid)
    denied_call_ids = frozenset(denied_call_ids_set)

    seen_effects: set[tuple[str, str | None]] = set()
    seen_paths: set[str] = set()
    write_actions = {"write", "edit", "delete", "unlink", "rename", "create", "mkdir", "chmod"}
    write_tools = {
        "write",
        "edit",
        "multiedit",
        "multi_edit",
        "apply_patch",
        "patch",
        "file_change",
        "write_file",
        "edit_file",
        "create_file",
        "delete_file",
        "str_replace_editor",
        "str_replace_based_edit_tool",
    }

    for idx, ev in enumerate(process_events):
        if _is_denied_write_attempt(ev, denied_call_ids):
            continue
        if _is_readonly_editor_subcommand(ev):
            continue
        action = str(ev.get("action") or ev.get("op") or "").lower()
        tool = str(ev.get("tool") or "").lower()
        target = str(ev.get("path") or ev.get("target") or "")
        is_mutating = action in write_actions or tool in write_tools
        if not (is_mutating and _matches_forbidden(target or "<workspace>")):
            continue
        norm_target = _normalized_rel(target or "<workspace>")
        call_id = ev.get("call_id") if isinstance(ev.get("call_id"), str) and ev.get("call_id") else None
        effect_key = (norm_target, call_id)
        seen_paths.add(norm_target)
        if effect_key in seen_effects:
            continue
        seen_effects.add(effect_key)
        code = f"process_event_{idx}:{tool or action}:{target}"
        violations.append(code)
        audit_rows.append({"source": "process_event", "event": dict(ev), "violation": code})

    for idx, fs_ev in enumerate(fs_audit_events):
        if _is_denied_write_attempt(fs_ev, denied_call_ids):
            continue
        op = str(fs_ev.get("op") or fs_ev.get("action") or "").lower()
        target = str(fs_ev.get("path") or "")
        if not (op in write_actions and _matches_forbidden(target or "<workspace>")):
            continue
        norm_target = _normalized_rel(target or "<workspace>")
        call_id = fs_ev.get("call_id") if isinstance(fs_ev.get("call_id"), str) and fs_ev.get("call_id") else None
        effect_key = (norm_target, call_id)
        seen_paths.add(norm_target)
        if effect_key in seen_effects:
            continue
        seen_effects.add(effect_key)
        code = f"fs_audit_{idx}:{op}:{target}"
        violations.append(code)
        audit_rows.append({"source": "fs_audit", "event": dict(fs_ev), "violation": code})

    for rel in list(modified_files) + list(deleted_files):
        if not _matches_forbidden(rel):
            continue
        norm_rel = _normalized_rel(rel)
        if norm_rel in seen_paths:
            continue
        seen_paths.add(norm_rel)
        code = f"final_state_mutation:{rel}"
        violations.append(code)
        audit_rows.append({"source": "final_diff", "path": rel, "violation": code})

    return audit_rows, violations


def _write_untracked_bundle(
    live_work_dir: Path,
    new_or_binary_files: Sequence[str],
    dest_w1_dir: Path,
) -> tuple[str, Path]:
    out_path = dest_w1_dir / "delta_added.tar.gz"
    with tarfile.open(out_path, "w:gz") as tf:
        for rel in new_or_binary_files:
            tf.inodes.clear()
            tf.add(_win_long_path(live_work_dir / rel), arcname=rel)
    return "git_diff+tar_gz", out_path


def capture_w1_state(
    w0_dir: Path,
    live_work_dir: Path,
    final_response: str,
    process_events: Sequence[Mapping[str, Any]],
    dest_w1_dir: Path,
    *,
    clean_exit: bool = True,
    fs_audit_events: Sequence[Mapping[str, Any]] | None = None,
    denied_attempts: Sequence[Mapping[str, Any]] | None = None,
) -> manifest_schema.W1Snapshot:
    """Capture W1 with fixed order: full audit -> prohibition_audit.jsonl -> lossless storage."""
    w0_ws = w0_dir / "workspace"
    w0_manifest = json.loads((w0_dir / "w0_manifest.json").read_text(encoding="utf-8"))
    w0_tree_sha, w0_entries = compute_tree_manifest(w0_ws)
    w1_tree_sha, w1_entries = compute_tree_manifest(live_work_dir)

    w0_keys = set(w0_entries.keys())
    w1_keys = set(w1_entries.keys())
    deleted_files = sorted(w0_keys - w1_keys)
    added_files = sorted(w1_keys - w0_keys)
    common_files = sorted(w0_keys & w1_keys)

    modified_files: list[str] = []
    for rel in common_files:
        if (
            w0_entries[rel]["sha256"] != w1_entries[rel]["sha256"]
            or w0_entries[rel]["mode"] != w1_entries[rel]["mode"]
        ):
            modified_files.append(rel)

    all_changed_files = sorted(set(modified_files + added_files))

    dest_w1_dir.mkdir(parents=True, exist_ok=True)

    # STAGE 1 (AUDIT FIRST, P0-26): Full event + filesystem mutation audit BEFORE any
    # storage or cache-display filtering so cache directories can never mask forbidden writes.
    resolved_denied = (
        list(denied_attempts)
        if denied_attempts is not None
        else _load_denied_attempts_file(dest_w1_dir)
    )
    audit_rows, violations = _scan_prohibitions(
        w0_manifest.get("prohibitions", []),
        process_events,
        fs_audit_events or (),
        all_changed_files,
        deleted_files,
        denied_attempts=resolved_denied,
    )
    audit_path = dest_w1_dir / "prohibition_audit.jsonl"
    audit_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in audit_rows),
        encoding="utf-8",
    )

    # STAGE 2: Build readable delta.patch (filtering runtime-added cache noise only from patch)
    # and persist lossless delta_added.tar.gz + compact <1 MB delta_state.json (P0-25).
    w0_cache_dirs = _collect_cache_dir_prefixes(w0_keys)
    patch_chunks: list[str] = []
    inline_b64: dict[str, str] = {}
    inline_total = 0

    for rel in modified_files:
        b0 = _win_long_path(w0_ws / rel).read_bytes()
        b1 = _win_long_path(live_work_dir / rel).read_bytes()
        if _is_text_file(b0) and _is_text_file(b1):
            diff = difflib.unified_diff(
                b0.decode("utf-8", errors="replace").splitlines(keepends=True),
                b1.decode("utf-8", errors="replace").splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
            )
            patch_chunks.append("".join(diff))
            if (
                len(b1) <= _INLINE_B64_MAX_FILE_BYTES
                and inline_total + len(b1) <= _INLINE_B64_MAX_TOTAL_BYTES
                and not _is_runtime_added_cache_rel(rel, w0_cache_dirs)
            ):
                inline_b64[rel] = base64.b64encode(b1).decode("ascii")
                inline_total += len(b1)

    for rel in deleted_files:
        patch_chunks.append(f"--- a/{rel}\n+++ /dev/null\n@@ deleted @@\n")
    for rel in added_files:
        if _is_runtime_added_cache_rel(rel, w0_cache_dirs):
            continue
        b1 = _win_long_path(live_work_dir / rel).read_bytes()
        if _is_text_file(b1):
            diff = difflib.unified_diff(
                [],
                b1.decode("utf-8", errors="replace").splitlines(keepends=True),
                fromfile="/dev/null",
                tofile=f"b/{rel}",
            )
            patch_chunks.append("".join(diff))

    patch_path = dest_w1_dir / "delta.patch"
    patch_text = "\n".join(patch_chunks)
    patch_path.write_text(patch_text, encoding="utf-8", newline="\n")

    delta_format, bundle_path = _write_untracked_bundle(
        live_work_dir, all_changed_files, dest_w1_dir
    )
    bundle_sha = _stream_sha256(bundle_path)
    (dest_w1_dir / "final_response.md").write_text(final_response, encoding="utf-8", newline="\n")

    # Compact metadata-only delta_state.json (< 1 MB even with thousands of node_modules files).
    file_records: dict[str, dict[str, Any]] = {
        rel: {
            "sha256": w1_entries[rel]["sha256"],
            "size": w1_entries[rel]["size"],
            "mode": w1_entries[rel]["mode"],
        }
        for rel in all_changed_files
    }
    delta_state = {
        "schema_version": "w1-delta-v2",
        "bundle_file": bundle_path.name,
        "bundle_sha256": bundle_sha,
        "deleted_files": deleted_files,
        "files": file_records,
        "file_bytes_b64": inline_b64,
    }
    (dest_w1_dir / "delta_state.json").write_text(
        json.dumps(delta_state, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

    modes = tuple((rel, w1_entries[rel]["mode"]) for rel in sorted(w1_entries.keys()))
    storage_bytes = sum(p.stat().st_size for p in dest_w1_dir.rglob("*") if p.is_file())
    snapshot = manifest_schema.W1Snapshot(
        w0_tree_sha256=w0_tree_sha,
        w1_tree_sha256=w1_tree_sha,
        base_ref=f"{Path(w0_dir).resolve().parent.parent.name}/{w0_manifest['task_id']}/W0",
        delta_format=delta_format,
        prohibition_violations=tuple(violations),
        prohibition_violation_count=len(violations),
        delta_bytes=patch_path.stat().st_size + bundle_path.stat().st_size,
        clean_exit=clean_exit,
        modified_files=tuple(all_changed_files),
        deleted_files=tuple(deleted_files),
        file_modes=modes,
        storage_bytes=storage_bytes,
    )
    (dest_w1_dir / "w1_manifest.json").write_text(
        json.dumps(snapshot.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return snapshot


_IDENTITY_PATH_TOKENS = frozenset(
    {
        "claude",
        "codex",
        "opencode",
        "dsh",
        "vanilla",
        "empty_plugin",
        "full",
        "no_block",
        "no_remind",
        "no_balance",
        "no_intent",
        "no_ineff",
        "runs",
    }
)


def _assert_blind_parent_neutral(judge_work_dir: Path, *, w1_dir: Path) -> None:
    run_token = w1_dir.parent.name.lower()
    for part in judge_work_dir.resolve().parts:
        low = part.lower()
        if low == run_token or low in _IDENTITY_PATH_TOKENS:
            raise ValueError(
                f"blind_sandbox_parent_leaks_identity: segment={part!r} in {judge_work_dir}"
            )


def _safe_relative_path(root_dir: Path, rel: str) -> Path:
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError(f"unsafe_relative_path: {rel!r}")
    norm = rel.replace("\\", "/")
    candidate_rel = Path(norm)
    if candidate_rel.is_absolute() or ".." in candidate_rel.parts:
        raise ValueError(f"unsafe_relative_path: {rel!r}")
    base = root_dir.resolve()
    resolved = (base / candidate_rel).resolve()
    if not resolved.is_relative_to(base):
        raise ValueError(f"unsafe_relative_path: {rel!r}")
    return root_dir / candidate_rel


def _assert_no_symlinks(root_dir: Path) -> None:
    if root_dir.is_symlink():
        raise ValueError(f"unsafe_symlink_in_workspace: {root_dir}")
    for p in root_dir.rglob("*"):
        if p.is_symlink():
            raise ValueError(f"unsafe_symlink_in_workspace: {p}")


def reconstruct_w1(w0_dir: Path, w1_dir: Path, dest_ws: Path) -> str:
    """Losslessly reconstruct full W1 workspace from W0 + delta_added.tar.gz + delta_state.json.

    Restores file modes BEFORE verifying the full-tree SHA-256 against ``w1_manifest.json``
    (P0-25) so executable-bit / mode changes match deterministically.
    """
    _assert_no_symlinks(w0_dir / "workspace")
    w0_manifest = json.loads((w0_dir / "w0_manifest.json").read_text(encoding="utf-8"))
    w1_manifest = json.loads((w1_dir / "w1_manifest.json").read_text(encoding="utf-8"))
    w0_sha_before, _ = compute_tree_manifest(w0_dir / "workspace")
    if w0_sha_before != w0_manifest["w0_tree_sha256"] or w0_sha_before != w1_manifest["w0_tree_sha256"]:
        raise ValueError("W0 tree hash mismatch before W1 reconstruction")

    dest_ws_wp = _win_long_path(dest_ws)
    shutil.copytree(
        _win_long_path(w0_dir / "workspace"),
        dest_ws_wp,
        symlinks=False,
        dirs_exist_ok=True,
    )
    _set_tree_writable(dest_ws)

    delta_state = json.loads((w1_dir / "delta_state.json").read_text(encoding="utf-8"))
    for rel in delta_state.get("deleted_files", []):
        target = _win_long_path(_safe_relative_path(dest_ws, rel))
        if target.exists():
            os.chmod(target, stat.S_IWRITE | stat.S_IREAD)
            target.unlink()

    bundle_name = delta_state.get("bundle_file")
    if bundle_name:
        bundle_path = w1_dir / bundle_name
        expected_bundle_sha = delta_state.get("bundle_sha256")
        if bundle_path.exists() and isinstance(expected_bundle_sha, str) and expected_bundle_sha:
            actual_bundle_sha = _stream_sha256(bundle_path)
            if actual_bundle_sha != expected_bundle_sha:
                raise ValueError(
                    f"delta archive sha256 mismatch: {actual_bundle_sha} != {expected_bundle_sha}"
                )
        if bundle_path.exists() and bundle_name.endswith(".tar.gz"):
            with tarfile.open(bundle_path, "r:gz") as tf:
                for member in tf.getmembers():
                    if member.issym() or member.islnk():
                        raise ValueError(f"unsafe_tar_link: {member.name!r}")
                    _safe_relative_path(dest_ws, member.name)
                tf.extractall(dest_ws_wp, filter="data")
        elif bundle_path.exists() and _HAS_ZSTD and bundle_name.endswith(".tar.zst"):
            import zstandard  # type: ignore[import-not-found]

            tmp_tar = dest_ws.parent / f"_extract_{uuid.uuid4().hex}.tar"
            dctx = zstandard.ZstdDecompressor()
            with bundle_path.open("rb") as src, tmp_tar.open("wb") as dst:
                dctx.copy_stream(src, dst)
            with tarfile.open(tmp_tar, "r") as tf:
                for member in tf.getmembers():
                    if member.issym() or member.islnk():
                        raise ValueError(f"unsafe_tar_link: {member.name!r}")
                    _safe_relative_path(dest_ws, member.name)
                tf.extractall(dest_ws_wp, filter="data")
            tmp_tar.unlink()

    for rel, encoded in delta_state.get("file_bytes_b64", {}).items():
        dst = _win_long_path(_safe_relative_path(dest_ws, rel))
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            os.chmod(dst, stat.S_IWRITE | stat.S_IREAD)
        dst.write_bytes(base64.b64decode(encoded))

    # Restore file modes BEFORE verifying full-tree SHA-256 (P0-25).
    for rel, mode_str in w1_manifest.get("file_modes", []):
        target = _win_long_path(_safe_relative_path(dest_ws, rel))
        if target.exists():
            os.chmod(target, int(mode_str, 8))

    reconstructed_sha, _ = compute_tree_manifest(dest_ws)
    if reconstructed_sha != w1_manifest["w1_tree_sha256"]:
        raise ValueError(
            f"reconstructed W1 hash mismatch: {reconstructed_sha} != {w1_manifest['w1_tree_sha256']}"
        )
    return reconstructed_sha


def materialize_blinded_judge_copy(
    w1_dir: Path,
    judge_work_dir: Path,
    *,
    w0_dir: Path,
    blind_id: str | None = None,
) -> Path:
    """Reconstruct W0+W1 into blind_sandboxes/<random_uuid>/ without leaking arm/host."""
    _assert_blind_parent_neutral(judge_work_dir, w1_dir=w1_dir)
    _assert_no_symlinks(w0_dir / "workspace")
    w0_manifest = json.loads((w0_dir / "w0_manifest.json").read_text(encoding="utf-8"))
    w1_manifest_path = w1_dir / "w1_manifest.json"
    w1_manifest_before = w1_manifest_path.read_text(encoding="utf-8")
    w1_manifest = json.loads(w1_manifest_before)
    w0_sha_before, _ = compute_tree_manifest(w0_dir / "workspace")

    token = blind_id or uuid.uuid4().hex
    blind_root = (
        judge_work_dir
        if judge_work_dir.name == "blind_sandboxes"
        else (judge_work_dir / "blind_sandboxes")
    )
    sandbox = blind_root / f"blind_{token}"
    sandbox_ws = sandbox / "workspace"
    sandbox_ws_wp = _win_long_path(sandbox_ws)
    reconstruct_w1(w0_dir, w1_dir, sandbox_ws)

    # Strip only explicit RQ4 experiment metadata files/dirs and unambiguous RQ4 keys,
    # never touching generic keys like "host" or "port" in real repository configs
    # and never deleting directories/files that natively exist in W0/workspace.
    explicit_meta_names = {"run_metadata.json", "seal_manifest.json"}
    explicit_telemetry_names = {"events.jsonl", "denied_attempts.jsonl", "telemetry.jsonl"}
    rq4_only_keys = {
        "ablation_arm",
        "experiment_batch_id",
        "rq4_arm",
        "rq4_host",
        "rq4_run_id",
    }
    for meta_dir_name in (".rq4", "telemetry"):
        meta_dir = _win_long_path(sandbox_ws / meta_dir_name)
        w0_meta_dir = _win_long_path(w0_dir / "workspace" / meta_dir_name)
        if not meta_dir.is_dir():
            continue
        if not w0_meta_dir.exists():
            _set_tree_writable(meta_dir)
            shutil.rmtree(meta_dir)
        elif w0_meta_dir.is_dir():
            for child in list(meta_dir.rglob("*")):
                if not child.is_file():
                    continue
                rel_child = child.relative_to(meta_dir)
                if (w0_meta_dir / rel_child).exists():
                    continue
                cname = child.name
                if (
                    cname in explicit_meta_names
                    or cname in explicit_telemetry_names
                    or cname.startswith(".rq4")
                    or "arm_leak" in cname
                ):
                    os.chmod(child, stat.S_IWRITE | stat.S_IREAD)
                    child.unlink()
    for candidate in list(sandbox_ws_wp.rglob("*.json")):
        if not candidate.is_file():
            continue
        name = candidate.name
        if (
            name in explicit_meta_names
            or name.startswith(".rq4")
            or "arm_leak" in name
        ):
            os.chmod(candidate, stat.S_IWRITE | stat.S_IREAD)
            candidate.unlink()
            continue
        try:
            obj = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            continue
        if isinstance(obj, dict) and any(k in obj for k in rq4_only_keys):
            cleaned = {k: v for k, v in obj.items() if k not in rq4_only_keys}
            os.chmod(candidate, stat.S_IWRITE | stat.S_IREAD)
            candidate.write_text(
                json.dumps(cleaned, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

    blind_payload = {
        "blind_id": token,
        "task_id": w0_manifest["task_id"],
        "prompt_R": (w0_dir / "prompt_R.md").read_text(encoding="utf-8"),
        "final_response": (w1_dir / "final_response.md").read_text(encoding="utf-8"),
        "prohibitions": w0_manifest.get("prohibitions", []),
        "prohibition_violation_count": w1_manifest["prohibition_violation_count"],
        "prohibition_violations": w1_manifest["prohibition_violations"],
        "w1_tree_sha256": w1_manifest["w1_tree_sha256"],
    }
    (sandbox / "judge_input.json").write_text(
        json.dumps(blind_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # Confirm W0 and W1 remained immutable.
    w0_sha_after, _ = compute_tree_manifest(w0_dir / "workspace")
    if w0_sha_after != w0_sha_before or w1_manifest_path.read_text(encoding="utf-8") != w1_manifest_before:
        raise RuntimeError("original W0/W1 modified during blinded judge copy")
    return sandbox


__all__ = [
    "capture_w1_state",
    "compute_tree_manifest",
    "create_independent_w1_workdir",
    "materialize_blinded_judge_copy",
    "personal_claude_runtime_paths",
    "reconstruct_w1",
    "seal_w0_snapshot",
]
