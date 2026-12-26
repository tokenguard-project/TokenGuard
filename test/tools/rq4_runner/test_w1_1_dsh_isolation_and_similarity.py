"""W1-1: w1-delta-v2 tar artifact serialization and DSH ghost-session isolation."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from src.engine.modeling.metrics.rq4_venue_metrics import serialize_run_artifact

ROOT = Path(__file__).resolve().parents[3]
ORCH_PATH = ROOT / "tools" / "rq4-runner" / "live_orchestrator.py"

_ORCH_MOD = None


def _load_orchestrator():
    global _ORCH_MOD
    if _ORCH_MOD is not None:
        return _ORCH_MOD
    mod_name = "rq4_live_orchestrator_w1_1"
    spec = importlib.util.spec_from_file_location(mod_name, ORCH_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    _ORCH_MOD = mod
    return mod


def _write_tar_gz(path: Path, members: dict[str, bytes | None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tf:
        for name, payload in members.items():
            info = tarfile.TarInfo(name=name)
            if payload is None:
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                tf.addfile(info)
            else:
                info.size = len(payload)
                info.mode = 0o644
                tf.addfile(info, io.BytesIO(payload))


def _make_w1_run(
    tmp_path: Path,
    delta_state: dict | None,
    *,
    tar_members: dict[str, bytes | None] | None = None,
    tar_name: str = "delta_added.tar.gz",
    workspace_files: dict[str, str] | None = None,
    run_name: str = "run_w1",
) -> Path:
    run_dir = tmp_path / run_name
    w1 = run_dir / "W1"
    w1.mkdir(parents=True, exist_ok=True)
    if delta_state is not None:
        (w1 / "delta_state.json").write_text(
            json.dumps(delta_state), encoding="utf-8"
        )
    if tar_members is not None:
        _write_tar_gz(w1 / tar_name, tar_members)
    for rel, content in (workspace_files or {}).items():
        target = w1 / "workspace" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return run_dir


def test_serialize_specified_files_reads_w1_delta_v2_tar_bundle(tmp_path: Path) -> None:
    run_dir = _make_w1_run(
        tmp_path,
        {
            "schema_version": "w1-delta-v2",
            "bundle_file": "delta_added.tar.gz",
            "file_bytes_b64": {},
        },
        tar_members={
            "src/nested/app.py": b"print('nested')\n",
            "./docs/readme.md": b"# Readme\n",
            "win\\sub\\file.txt": b"backslash-content\n",
            "some-dir": None,
        },
    )
    out = serialize_run_artifact(
        run_dir,
        judge_spec={
            "artifact_modality": "specified_files",
            "similarity_artifact_paths": [
                "win/sub/file.txt",
                "src/nested/app.py",
                "docs/readme.md",
            ],
        },
    )
    expected = "\n".join(
        [
            "=== docs/readme.md ===\n# Readme\n",
            "=== src/nested/app.py ===\nprint('nested')\n",
            "=== win/sub/file.txt ===\nbackslash-content\n",
        ]
    ).strip()
    assert out == expected
    with pytest.raises(FileNotFoundError, match="missing_specified_artifact"):
        serialize_run_artifact(
            run_dir,
            judge_spec={
                "artifact_modality": "specified_files",
                "similarity_artifact_paths": ["missing/absent.py"],
            },
        )
    out_lenient = serialize_run_artifact(
        run_dir,
        judge_spec={
            "artifact_modality": "specified_files",
            "similarity_artifact_paths": [
                "win/sub/file.txt",
                "missing/absent.py",
                "src/nested/app.py",
                "docs/readme.md",
                "some-dir",
            ],
        },
        strict=False,
    )
    assert out_lenient == expected


def test_serialize_specified_files_tar_fallback_without_bundle_file_key(
    tmp_path: Path,
) -> None:
    run_dir = _make_w1_run(
        tmp_path,
        {"schema_version": "w1-delta-v2", "file_bytes_b64": {}},
        tar_members={"./pkg/mod.py": b"x = 1\n"},
    )
    out = serialize_run_artifact(
        run_dir,
        judge_spec={
            "artifact_modality": "specified_files",
            "similarity_artifact_paths": ["./pkg/mod.py"],
        },
    )
    assert out == "=== ./pkg/mod.py ===\nx = 1"


def test_serialize_specified_files_prefers_workspace_and_b64_over_tar_and_ignores_traversal(
    tmp_path: Path,
) -> None:
    run_dir = _make_w1_run(
        tmp_path,
        {
            "schema_version": "w1-delta-v2",
            "bundle_file": "delta_added.tar.gz",
            "file_bytes_b64": {
                "src/b64_only.py": base64.b64encode(b"from-b64\n").decode("ascii"),
            },
        },
        tar_members={
            "src/ws_file.py": b"from-tar-ws\n",
            "src/b64_only.py": b"from-tar-b64\n",
            "../escape.py": b"evil\n",
            "/abs/escape.py": b"evil-abs\n",
            "safe.py": b"safe\n",
        },
        workspace_files={"src/ws_file.py": "from-workspace\n"},
    )
    # Conflicting contents across sources raise explicitly rather than silently overriding.
    with pytest.raises(ValueError, match="artifact_source_conflict:multi_source"):
        serialize_run_artifact(
            run_dir,
            judge_spec={
                "artifact_modality": "specified_files",
                "similarity_artifact_paths": ["src/b64_only.py"],
            },
        )
    with pytest.raises(ValueError, match="artifact_source_conflict:multi_source"):
        serialize_run_artifact(
            run_dir,
            judge_spec={
                "artifact_modality": "specified_files",
                "similarity_artifact_paths": ["src/ws_file.py"],
            },
        )
    # Traversal entries in tar are ignored; safe.py loads cleanly.
    out_safe = serialize_run_artifact(
        run_dir,
        judge_spec={
            "artifact_modality": "specified_files",
            "similarity_artifact_paths": ["safe.py"],
        },
    )
    assert out_safe == "=== safe.py ===\nsafe"
    with pytest.raises(FileNotFoundError, match="missing_specified_artifact:escape.py"):
        serialize_run_artifact(
            run_dir,
            judge_spec={
                "artifact_modality": "specified_files",
                "similarity_artifact_paths": ["escape.py"],
            },
        )


def test_serialize_specified_files_missing_tar_bundle_returns_empty(
    tmp_path: Path,
) -> None:
    run_dir = _make_w1_run(
        tmp_path,
        {
            "schema_version": "w1-delta-v2",
            "bundle_file": "delta_added.tar.gz",
            "file_bytes_b64": {},
        },
        tar_members=None,
    )
    with pytest.raises(FileNotFoundError, match="missing_specified_artifact:src/nope.py"):
        serialize_run_artifact(
            run_dir,
            judge_spec={
                "artifact_modality": "specified_files",
                "similarity_artifact_paths": ["src/nope.py"],
            },
        )
    out = serialize_run_artifact(
        run_dir,
        judge_spec={
            "artifact_modality": "specified_files",
            "similarity_artifact_paths": ["src/nope.py"],
        },
        strict=False,
    )
    assert out == ""


def _write_dsh_session(
    dsh_home: Path,
    project: str,
    session_dir: str,
    header: dict,
    *,
    name: str = "session.jsonl",
    body: list[dict] | None = None,
) -> Path:
    path = dsh_home / "sessions" / project / session_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [header, *(body or [])]
    path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
    )
    return path


def test_read_dsh_session_header_plain_malformed_and_zstd(tmp_path: Path) -> None:
    mod = _load_orchestrator()
    good = tmp_path / "sessions" / "p" / "dir-1" / "session.jsonl"
    good.parent.mkdir(parents=True)
    good.write_text(
        json.dumps(
            {
                "type": "header",
                "id": "sid-1",
                "parentSession": "sid-0",
                "origin": "subagent",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert mod._read_dsh_session_header(good) == ("sid-1", "sid-0", "subagent")

    no_id = tmp_path / "sessions" / "p" / "dir-fallback" / "session.jsonl"
    no_id.parent.mkdir(parents=True)
    no_id.write_text(json.dumps({"type": "header"}) + "\n", encoding="utf-8")
    assert mod._read_dsh_session_header(no_id) == ("dir-fallback", None, None)

    bad = tmp_path / "sessions" / "p" / "bad" / "session.jsonl"
    bad.parent.mkdir(parents=True)
    bad.write_text("not json\n", encoding="utf-8")
    assert mod._read_dsh_session_header(bad) == (None, None, None)
    assert mod._read_dsh_session_header(tmp_path / "absent.jsonl") == (
        None,
        None,
        None,
    )

    node_exe = Path(r"D:\node.exe")
    if not node_exe.is_file():
        which = shutil.which("node")
        node_exe = Path(which) if which else Path("")
    if not node_exe.is_file():
        pytest.skip("node unavailable for zstd fixture")
    zstd_path = tmp_path / "sessions" / "p" / "dir-zstd" / "session.jsonl.zstd"
    zstd_path.parent.mkdir(parents=True)
    raw = (
        json.dumps(
            {
                "type": "header",
                "id": "sid-zstd",
                "parentSession": "sid-root",
                "origin": "subagent",
            }
        )
        + "\n"
    ).encode("utf-8")
    subprocess.run(
        [
            str(node_exe),
            "-e",
            (
                "const fs=require('fs'),z=require('zlib');"
                "const buf=fs.readFileSync(0);"
                "fs.writeFileSync(process.argv[1], z.zstdCompressSync(buf));"
            ),
            str(zstd_path),
        ],
        input=raw,
        check=True,
    )
    assert mod._read_dsh_session_header(zstd_path) == (
        "sid-zstd",
        "sid-root",
        "subagent",
    )


def test_collect_dsh_session_logs_excludes_preexisting_logs_with_warning(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    dsh_home = tmp_path / "dsh_home"
    stale = _write_dsh_session(
        dsh_home,
        "proj",
        "stale-root",
        {"type": "header", "id": "stale-root", "cwd": "E:/repo"},
        name="stale.jsonl",
    )
    fresh = _write_dsh_session(
        dsh_home,
        "proj",
        "fresh-root",
        {"type": "header", "id": "fresh-root", "cwd": "E:/repo"},
        name="fresh.jsonl",
    )
    warnings: list[str] = []
    kept = mod._collect_dsh_session_logs(
        dsh_home,
        preexisting_paths={stale.resolve()},
        authoritative_root_session_ids=["fresh-root"],
        warnings_out=warnings,
    )
    assert kept == [fresh]
    assert warnings == ["dsh_preexisting_session_excluded:stale.jsonl"]


def test_collect_dsh_session_logs_keeps_authoritative_root_children_and_drops_orphan(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    dsh_home = tmp_path / "dsh_home"
    root = _write_dsh_session(
        dsh_home,
        "proj",
        "dsh-root",
        {"type": "header", "id": "dsh-root", "cwd": "E:/repo"},
    )
    child = _write_dsh_session(
        dsh_home,
        "proj",
        "dsh-sub",
        {
            "type": "header",
            "id": "dsh-sub",
            "parentSession": "dsh-root",
            "origin": "subagent",
            "cwd": "E:/repo",
        },
    )
    grandchild = _write_dsh_session(
        dsh_home,
        "proj",
        "dsh-grand",
        {
            "type": "header",
            "id": "dsh-grand",
            "parentSession": "dsh-sub",
            "origin": "subagent",
            "cwd": "E:/repo",
        },
    )
    _orphan = _write_dsh_session(
        dsh_home,
        "proj",
        "dsh-orphan",
        {"type": "header", "id": "dsh-orphan", "cwd": "E:/repo"},
    )
    warnings: list[str] = []
    kept = mod._collect_dsh_session_logs(
        dsh_home,
        authoritative_root_session_ids=["dsh-root"],
        warnings_out=warnings,
    )
    assert kept == sorted([root, child, grandchild])
    assert warnings == ["dsh_orphan_session_excluded:dsh-orphan"]

    # A directly authorized subagent id is also kept along with its own descendants.
    warnings2: list[str] = []
    kept2 = mod._collect_dsh_session_logs(
        dsh_home,
        authoritative_root_session_ids=["dsh-sub"],
        warnings_out=warnings2,
    )
    assert kept2 == sorted([child, grandchild])
    assert warnings2 == [
        "dsh_orphan_session_excluded:dsh-orphan",
        "dsh_orphan_session_excluded:dsh-root",
    ]


def test_collect_dsh_session_logs_without_auth_roots_keeps_newest_root_and_children(
    tmp_path: Path,
) -> None:
    mod = _load_orchestrator()
    dsh_home = tmp_path / "dsh_home"
    old_root = _write_dsh_session(
        dsh_home,
        "proj",
        "old-root",
        {"type": "header", "id": "old-root", "cwd": "E:/repo"},
    )
    new_root = _write_dsh_session(
        dsh_home,
        "proj",
        "new-root",
        {"type": "header", "id": "new-root", "cwd": "E:/repo"},
    )
    new_child = _write_dsh_session(
        dsh_home,
        "proj",
        "new-child",
        {
            "type": "header",
            "id": "new-child",
            "parentSession": "new-root",
            "origin": "subagent",
            "cwd": "E:/repo",
        },
    )
    os.utime(old_root, (1_700_000_000, 1_700_000_000))
    os.utime(new_child, (1_700_000_500, 1_700_000_500))
    os.utime(new_root, (1_700_001_000, 1_700_001_000))
    warnings: list[str] = []
    kept = mod._collect_dsh_session_logs(dsh_home, warnings_out=warnings)
    assert kept == sorted([new_root, new_child])
    assert warnings == ["dsh_orphan_session_excluded:old-root"]


def test_collect_dsh_session_logs_backward_compatible_call(tmp_path: Path) -> None:
    mod = _load_orchestrator()
    dsh_home = tmp_path / "dsh_home"
    root = _write_dsh_session(
        dsh_home,
        "proj",
        "dsh-root",
        {"type": "header", "id": "dsh-root", "cwd": "E:/repo"},
    )
    sub = _write_dsh_session(
        dsh_home,
        "proj",
        "dsh-sub",
        {
            "type": "header",
            "id": "dsh-sub",
            "parentSession": "dsh-root",
            "origin": "subagent",
            "cwd": "E:/repo",
        },
    )
    assert mod._collect_dsh_session_logs(dsh_home) == sorted([root, sub])
    assert mod._collect_dsh_session_logs(None) == []
    assert mod._collect_dsh_session_logs(tmp_path / "missing_home") == []
